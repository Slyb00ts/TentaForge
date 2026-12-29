// =============================================================================
// File: nano_chain.rs
// Description: One launch a card and pass for a Nano tensor group: a table of jobs that wait for each other on counters in card memory.
// Example: let kernel = nano_chain(target)?; let grid = nano_chain_grid(jobs)?;
// =============================================================================

//! **A block runs one job of a table.** It waits until the jobs that it names have ended, works, and adds one to a counter of
//! its own. The jobs stand in an order in which none waits for a later one, and a card starts its blocks in the order of
//! their numbers, so a waiting block never keeps the one it waits for from starting. The idea of one launch whose parts wait
//! on counters is QEngine's.
//!
//! **A pass is a list of jobs**, by their numbers in a table that the passes of a card share: most jobs are the same in a pass of
//! two rows and in one of twenty.
//!
//! **Cards tell each other in the same way.** The jobs of a part of a sum store it in the card's own memory. The last of them
//! copies it to one card after another, each time with a flag behind it ([`send`]), and every card reads all parts at home.
//! Many blocks that store into other cards, or one that stores into several by turns, take several times as long on RTX 3090s,
//! and so does reading the parts where they were made. A flag has the number of its pass and exchange, so nobody clears one.
//!
//! **Matrices are laid anew at the load** ([`arrange`], and [`super::nemochonk::int8::int8_threads`] for `Q8_0`): tiles of 16
//! rows and 32 columns in the order in which the integer matrix unit takes them, with their rows' scales. The values are the
//! file's.
//!
//! **Rows are multiplied as 16-bit codes**, two planes of signed bytes with one scale for 32 columns. A tile's sum is an
//! exact integer, so a row has the same bits in every pass, whatever its neighbours are.

use super::nano_prefill::activated;
use super::nemochonk::router::regs;
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// One line of a kernel.
macro_rules! put {
    ($k:expr, $($text:tt)*) => {
        $k.line(format!($($text)*))
    };
}

mod arrange;
mod experts;
mod heads;
pub mod jobs;
mod join;
mod product;
mod scores;
mod select;
mod sparse;
mod turn;
pub use arrange::{nano_chain_arrange, nano_chain_arrange_grid};
pub use heads::{CONSTANTS, HEAD, STATE};
pub use product::{TILE_FP4, TILE_Q8};
pub use scores::{nano_chain_scores, nano_chain_scores_grid};
pub use select::{CHOICE, SEEN, SHARES};
pub use turn::{READ, STREAMS, TURN_TILES};

/// The parts of every sum that crosses ranks, whoever computes them.
use tenta_tensor_parallel::nemochonk::group::SUM_PARTS as PARTS;
/// The bytes of a job.
pub const JOB: usize = 128;
/// The sparse layers of a pass.
pub const CUTS: usize = 8;
/// The threads of a block, two warps.
const THREADS: u32 = 64;
/// The most rows of a pass, and those that share a group of codes.
pub const MOST_ROWS: usize = 32;
pub const GROUP: usize = 8;
/// The rows that a turn of the streams or an activation takes in one job.
pub const BATCH: usize = 4;
/// The columns that share a scale, and the bytes of their codes for a group of rows and of the group's scales.
pub const TILE: usize = 32;
pub const TILE_CODES: usize = 64 * GROUP;
pub const TILE_SCALES: usize = 4 * GROUP;
/// The bytes of a row's codes in a tile.
const CELL: u32 = 64;
/// The width of the streams and its tiles.
const WIDTH: u32 = 3072;
const TILES: u32 = WIDTH / TILE as u32;
/// The picks of a row, and the bytes of a row's record of them: the experts, then their weights.
pub use tenta_schedule::nemochonk::PICKS;
pub const PICK_ROW: usize = 8 * PICKS;
/// The bytes of a row of the sparse layers' cache.
pub const CACHE_ROW: usize = 640;
/// The slices that the positions of a divided cache go round.
pub use tenta_tensor_parallel::nemochonk::group::SUM_PARTS as SLICES;
/// The positions of a job of the attention, and the bytes of its record for a head: the values, then the maximum and the mass.
pub const CHUNK: usize = 64;
pub const RECORD: usize = 4 * 256 + 16;
/// The heads of such a job.
pub const CHUNK_HEADS: usize = 4;
/// The positions of a block of the cache, and its bytes in a sparse layer: the keys of the positions, their values and the keys
/// of the selection.
pub const BLOCK_POSITIONS: usize = 16;
pub const LAYER_BLOCK: usize = BLOCK_POSITIONS * CACHE_ROW;
/// The bytes of a run in the pass's header: its first row and how many it has, and [`run::FROM`].
pub const RUN: usize = 32;
/// The bytes of a row there, behind [`MOST_ROWS`] runs.
pub const ROW: usize = 64;

/// Where the fields of a run lie.
pub mod run {
    /// The record that the first row goes on from.
    pub const FROM: usize = 16;
}

/// Where the fields of a row lie.
pub mod row {
    /// The blocks of its seat, a word each.
    pub const BLOCKS: usize = 0;
    /// The first block of the cache.
    pub const CACHE: usize = 8;
    /// The record that takes the state behind the row. The next row of the run goes on from it.
    pub const RECORD: usize = 16;
    /// The place of the row in its blocks, which takes its keys and values.
    pub const POSITION: usize = 24;
    /// How many rows it sees beside its own, and the place of the first of them.
    pub const LAST: usize = 28;
    pub const FIRST: usize = 48;
    /// Where the row leaves its readout, and for a row of the prediction head where the readout of the row before it lies. Zero
    /// is nowhere.
    pub const LEAVES: usize = 32;
    pub const BEFORE: usize = 40;
    /// How many [`LINE`](super::LINE)s of the scores of a slice lie before the row's, where the row chooses its positions.
    pub const SCORES: usize = 52;
}
/// The shared memory of a block, by its largest job.
const SHARED: u32 = {
    let most = if heads::SHARED > sparse::SHARED {
        heads::SHARED
    } else {
        sparse::SHARED
    };
    if most > select::SHARED {
        most
    } else {
        select::SHARED
    }
};

/// The bytes of a row's answer: its best score, the word, the factor that makes scores of the row's sums, and what all
/// candidates weigh beside the best one.
pub const ANSWER: usize = 16;

/// What a read of the streams leaves for the products: the codes of the rows, their scales, the energies of the rows by
/// tile and the rows themselves, not yet divided by their root mean square.
pub struct ReadPlaces;

impl ReadPlaces {
    pub const CODES: usize = 0;
    pub const SCALES: usize = MOST_ROWS / GROUP * TILES as usize * TILE_CODES;
    pub const ENERGIES: usize = Self::SCALES + MOST_ROWS / GROUP * TILES as usize * TILE_SCALES;
    pub const ROWS: usize = Self::ENERGIES + MOST_ROWS * TILES as usize * 4;
    pub const BYTES: usize = Self::ROWS + MOST_ROWS * WIDTH as usize * 4;
}

/// What a job does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Op {
    /// Writes the streams from an update and reads them for the next products.
    Turn = 0,
    /// Multiplies 32 rows of a `Q8_0` matrix.
    ProductQ8 = 1,
    /// Multiplies 32 rows of an `MXFP4` matrix.
    ProductFp4 = 2,
    /// Adds the pieces of 64 rows, activates them and rounds them to codes.
    Activate = 3,
    /// A head of the recurrence over the rows of a seat.
    Head = 4,
    /// The router's scores of two experts.
    Route = 5,
    /// The experts of a row.
    Pick = 6,
    /// The weighted sum of a row's experts.
    Weigh = 7,
    /// The latent row behind the ranks' sums.
    Latent = 8,
    /// The best word of a row.
    Best = 9,
    /// Takes a row into the cache of a sparse layer.
    Keep = 10,
    /// Attends to some positions.
    Attend = 11,
    /// Folds what [`Op::Attend`] left of a head, or the slices of it.
    Fold = 12,
    /// Makes a row's input to the queries of the selection.
    Ask = 13,
    /// Scores a share of a slice's positions.
    Scan = 14,
    /// Finds the bin of the last score that a row takes.
    Mark = 15,
    /// Finds the last score itself.
    Settle = 16,
    /// Writes the positions that a row takes.
    List = 17,
    /// Norms one side of what a row of the prediction head reads.
    Join = 18,
    /// Leaves a row's readout for the head.
    Leave = 19,
    /// Tells the other cards what this one has of a slice of the positions.
    Tell = 20,
    /// Counts the scores of a share of the positions.
    Count = 21,
    /// Lays the positions that a row takes apart by slices.
    Deal = 22,
}

impl Op {
    const ALL: [Self; 23] = [
        Self::Turn,
        Self::ProductQ8,
        Self::ProductFp4,
        Self::Activate,
        Self::Head,
        Self::Route,
        Self::Pick,
        Self::Weigh,
        Self::Latent,
        Self::Best,
        Self::Keep,
        Self::Attend,
        Self::Fold,
        Self::Ask,
        Self::Scan,
        Self::Mark,
        Self::Settle,
        Self::List,
        Self::Join,
        Self::Leave,
        Self::Tell,
        Self::Count,
        Self::Deal,
    ];
}

/// Where the fields of a job lie. The first 32 bytes mean the same in every job.
pub mod field {
    /// The [`super::Op`], then [`HEARS`] and [`CHOOSES`].
    pub const OP: usize = 0;
    /// The job waits for the flag of every part.
    pub const HEARS: u32 = 1 << 8;
    /// Its second counter is one of the jobs that a pass without a choice leaves out.
    pub const CHOOSES: u32 = 1 << 9;
    /// Two counters and what each must have reached. A need of zero waits for nothing.
    pub const WAITS: [usize; 2] = [4, 12];
    /// The counter that the job adds to.
    pub const DONE: usize = 20;
    /// The number of the exchange that the job sends or waits for.
    pub const EXCHANGE: usize = 24;
    /// Where the first part's flag lies in a card's work.
    pub const FLAGS: usize = 28;
    /// Six addresses.
    pub const A: [usize; 6] = [32, 40, 48, 56, 64, 72];
    /// Twelve numbers.
    pub const N: [usize; 12] = [80, 84, 88, 92, 96, 100, 104, 108, 112, 116, 120, 124];
}

/// How a product leaves its sums.
pub mod leave {
    /// As rows of numbers.
    pub const ROWS: u32 = 0;
    /// In a part of a sum, which the last job sends to every rank.
    pub const SENT: u32 = 1;
    /// Activated and rounded to codes, for one row of input.
    pub const CODES: u32 = 2;
    /// As rows of numbers, with the best of each row.
    pub const BEST: u32 = 3;
}

/// What a turn of the streams does.
pub mod turn_flag {
    /// The streams begin with the row behind [`super::field::A`]`[4]`.
    pub const BEGINS: u32 = 1;
    /// An update is taken in and the streams are written.
    pub const WRITES: u32 = 2;
    /// The second read runs too.
    pub const TWICE: u32 = 4;
    /// The streams have nothing yet: the update is all that they begin with.
    pub const FRESH: u32 = 8;
}

/// What a block knows whatever its job is.
struct Frame {
    job: Reg,
    lane: Reg,
    warp: Reg,
    thread: Reg,
    /// The card's number in its group, and how many there are.
    rank: Reg,
    ranks: Reg,
    /// How many jobs of every kind are done.
    counters: Reg,
    /// The addresses of the cards' work by rank, and the card's own.
    peers: Reg,
    area: Reg,
    /// The rows of the pass, and its header: the runs and where each row's cache stands.
    rows: Reg,
    header: Reg,
    /// The number of the pass's first exchange, and of the job's.
    stamp: Reg,
    number: Reg,
}

impl Frame {
    fn number(&self, k: &mut KernelBuilder, at: usize) -> Reg {
        let to = k.reg(RegClass::B32);
        put!(k, "ld.global.u32 {to}, [{}+{at}];", self.job);
        to
    }

    fn address(&self, k: &mut KernelBuilder, at: usize) -> Reg {
        let to = k.reg(RegClass::B64);
        put!(k, "ld.global.u64 {to}, [{}+{at}];", self.job);
        to
    }
}

/// `base + index * scale`.
fn place(k: &mut KernelBuilder, base: Reg, index: Reg, scale: usize) -> Reg {
    let to = k.reg(RegClass::B64);
    put!(k, "mad.wide.u32 {to}, {index}, {scale}, {base};");
    to
}

/// `base + index * scale` with a scale in a register.
fn step(k: &mut KernelBuilder, base: Reg, index: Reg, scale: Reg) -> Reg {
    let to = k.reg(RegClass::B64);
    put!(k, "mad.wide.u32 {to}, {index}, {scale}, {base};");
    to
}

const fn bits(value: f32) -> u32 {
    value.to_bits()
}

/// The sum of a warp's values, in lanes 1, 2, 4, 8 and 16 apart.
fn warp_sum(k: &mut KernelBuilder, value: Reg) {
    let other = k.reg(RegClass::F32);
    for distance in [1, 2, 4, 8, 16] {
        put!(
            k,
            "shfl.sync.bfly.b32 {other}, {value}, {distance}, 0x1f, 0xffffffff;"
        );
        put!(k, "add.rn.f32 {value}, {value}, {other};");
    }
}

/// The largest of a warp's values. One that is no number stays none.
fn warp_most(k: &mut KernelBuilder, value: Reg) {
    let other = k.reg(RegClass::F32);
    for distance in [1, 2, 4, 8, 16] {
        put!(
            k,
            "shfl.sync.bfly.b32 {other}, {value}, {distance}, 0x1f, 0xffffffff;"
        );
        put!(k, "max.NaN.f32 {value}, {value}, {other};");
    }
}

/// What the other warp has of values that each warp's lanes agree on. The block meets twice.
fn other_warp(k: &mut KernelBuilder, at: &Frame, values: &[Reg]) -> Vec<Reg> {
    let [own, theirs, base] = regs(k, RegClass::B32);
    let first = k.reg(RegClass::Pred);
    put!(k, "mov.u32 {base}, smem;");
    put!(k, "mad.lo.u32 {own}, {}, 64, {base};", at.warp);
    put!(k, "xor.b32 {theirs}, {}, 1;", at.warp);
    put!(k, "mad.lo.u32 {theirs}, {theirs}, 64, {base};");
    put!(k, "setp.eq.u32 {first}, {}, 0;", at.lane);
    for (i, value) in values.iter().enumerate() {
        put!(k, "@{first} st.shared.f32 [{own}+{}], {value};", 4 * i);
    }
    k.line("bar.sync 0;");
    let others = (0..values.len())
        .map(|i| {
            let other = k.reg(RegClass::F32);
            put!(k, "ld.shared.f32 {other}, [{theirs}+{}];", 4 * i);
            other
        })
        .collect();
    k.line("bar.sync 0;");
    others
}

/// A thread's part of the energies of a row's tiles. The tokens past the last tile give what lies there.
///
/// A job asks for all that it reads before it adds the first of it: beside the products a load takes microseconds, and one that
/// waits for another costs the block that time again.
fn energies(k: &mut KernelBuilder, at: &Frame, energies: Reg) -> [Reg; TILES as usize / 32] {
    let from = place(k, energies, at.lane, 4);
    let held = regs(k, RegClass::F32);
    for (i, own) in held.iter().enumerate() {
        put!(k, "ld.global.f32 {own}, [{from}+{}];", 128 * i);
    }
    held
}

/// The factor that divides a row by the root of its mean square, from its [`energies`].
fn factor(k: &mut KernelBuilder, energies: [Reg; TILES as usize / 32]) -> Reg {
    let sum = energies[0];
    for next in &energies[1..] {
        put!(k, "add.rn.f32 {sum}, {sum}, {next};");
    }
    warp_sum(k, sum);
    put!(
        k,
        "mul.rn.f32 {sum}, {sum}, 0f{:08X};",
        bits(1. / WIDTH as f32)
    );
    put!(k, "add.rn.f32 {sum}, {sum}, 0f{:08X};", bits(1e-5));
    put!(k, "sqrt.rn.f32 {sum}, {sum};");
    put!(k, "div.rn.f32 {sum}, 0f3f800000, {sum};");
    sum
}

/// The pieces of a product over the streams' columns.
pub const PIECES: usize = 4;

/// Where the pieces of the products of the row at `line` lie, `apart` bytes from each other.
fn piece_lines(k: &mut KernelBuilder, line: Reg, apart: Reg) -> [Reg; PIECES] {
    std::array::from_fn(|piece| {
        let from = k.reg(RegClass::B64);
        put!(k, "mad.wide.u32 {from}, {apart}, {piece}, {line};");
        from
    })
}

/// Ask for a value's pieces, `offset` bytes into each of the `lines`.
fn pieces(k: &mut KernelBuilder, lines: &[Reg; PIECES], offset: usize) -> [Reg; PIECES] {
    lines.map(|from| {
        let own = k.reg(RegClass::F32);
        put!(k, "ld.global.f32 {own}, [{from}+{offset}];");
        own
    })
}

/// The sum of a value's [`pieces`]: `(p0 + p1) + (p2 + p3)`.
fn pieces_sum(k: &mut KernelBuilder, [a, b, c, d]: [Reg; PIECES]) -> Reg {
    put!(k, "add.rn.f32 {a}, {a}, {b};");
    put!(k, "add.rn.f32 {c}, {c}, {d};");
    put!(k, "add.rn.f32 {a}, {a}, {c};");
    a
}

/// The largest code, 127 in the upper plane and as much in the lower.
const MOST_CODE: f32 = 32_639.;

/// The codes of a value whose tile has `most` as its largest size: the upper and the lower signed byte, and the tile's scale.
struct Rounding {
    turn: Reg,
    scale: Reg,
}

impl Rounding {
    fn of(k: &mut KernelBuilder, most: Reg) -> Self {
        let [turn, scale] = regs(k, RegClass::F32);
        // a tile of zeros has zero codes, whatever it is divided by
        put!(k, "max.NaN.f32 {turn}, {most}, 0f{:08X};", bits(1e-30));
        put!(k, "div.rn.f32 {turn}, 0f{:08X}, {turn};", bits(MOST_CODE));
        put!(
            k,
            "mul.rn.f32 {scale}, {most}, 0f{:08X};",
            bits(1. / MOST_CODE)
        );
        Self { turn, scale }
    }

    fn codes(&self, k: &mut KernelBuilder, value: Reg) -> [Reg; 2] {
        let turned = k.reg(RegClass::F32);
        let [whole, high, low] = regs(k, RegClass::B32);
        put!(k, "mul.rn.f32 {turned}, {value}, {};", self.turn);
        put!(k, "cvt.rni.s32.f32 {whole}, {turned};");
        put!(k, "add.s32 {high}, {whole}, 128;");
        put!(k, "shr.s32 {high}, {high}, 8;");
        put!(k, "shl.b32 {low}, {high}, 8;");
        put!(k, "sub.s32 {low}, {whole}, {low};");
        [high, low]
    }
}

/// Where the codes of column `column` of a tile (0 to 31, in a register) lie in the cell of a row: the matrix unit's lane takes
/// four neighbours of each half of the tile, the upper plane in front.
fn cell(k: &mut KernelBuilder, base: Reg, column: Reg) -> Reg {
    let [quarter, half, own] = regs(k, RegClass::B32);
    let to = k.reg(RegClass::B64);
    put!(k, "bfe.u32 {quarter}, {column}, 2, 2;");
    put!(k, "bfe.u32 {half}, {column}, 4, 1;");
    put!(k, "and.b32 {own}, {column}, 3;");
    put!(k, "mad.lo.u32 {own}, {quarter}, 16, {own};");
    put!(k, "mad.lo.u32 {own}, {half}, 4, {own};");
    put!(k, "mad.wide.u32 {to}, {own}, 1, {base};");
    to
}

fn store_codes(k: &mut KernelBuilder, guard: &str, [high, low]: [Reg; 2], to: Reg) {
    put!(k, "{guard}st.global.u8 [{to}], {high};");
    put!(k, "{guard}st.global.u8 [{to}+8], {low};");
}

/// Whether row `index` past the job's first is one of the pass's.
fn inside(k: &mut KernelBuilder, at: &Frame, first: Reg, index: usize) -> Reg {
    let own = k.reg(RegClass::B32);
    let test = k.reg(RegClass::Pred);
    put!(k, "add.u32 {own}, {first}, {index};");
    put!(k, "setp.lt.u32 {test}, {own}, {};", at.rows);
    test
}

/// The blocks that a streaming multiprocessor must hold at once. Without a word the assembler makes room for six and spills;
/// told four it takes 177 registers, with which five fit.
const BLOCKS: u32 = 4;

/// How often a block looks before it takes a card or a job for lost: some seconds.
const LOOKS: u32 = 1 << 24;

/// The launch of a pass of so many `jobs`.
#[must_use]
pub fn nano_chain_grid(jobs: usize) -> Option<LaunchConfig> {
    let jobs = u32::try_from(jobs).ok().filter(|&jobs| jobs > 0)?;
    Some(LaunchConfig {
        grid: [jobs, 1, 1],
        block: [THREADS, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The chain. Bind the table, the pass's list of its jobs in that, the counters, the word that a lost job raises, the header of the pass (its runs, then its rows),
/// the addresses of the cards' work by rank, the card's own, its rank, how many there are, the pass's rows, the first job and the
/// number of the pass's first exchange. Then how many jobs a sparse layer has for a choice, zero in a pass where a row makes one,
/// and where the first of them stands in the list for each of the [`CUTS`] layers.
///
/// # Errors
/// Invalid PTX program.
pub fn nano_chain(target: Target) -> Result<PtxKernel, EmitError> {
    chain(target, false, false)
}

/// A pass of at most four rows. A pair of columns holds each input row's two byte planes.
#[cfg(any(test, target_os = "linux", target_os = "windows"))]
pub(crate) fn nano_chain_few(target: Target, timed: bool) -> Result<PtxKernel, EmitError> {
    chain(target, timed, true)
}

/// The bytes of a job's times: when its block began, when what it waited for was there and when it ended, in nanoseconds.
#[cfg(test)]
pub const TIMES: usize = 32;

/// [`nano_chain`] that leaves the times of every job, [`TIMES`] bytes each, behind one more address: a diagnostic.
#[cfg(test)]
pub fn nano_chain_timed(target: Target) -> Result<PtxKernel, EmitError> {
    chain(target, true, false)
}

fn chain(target: Target, timed: bool, few: bool) -> Result<PtxKernel, EmitError> {
    let name = match (timed, few) {
        (false, false) => "nano_chain",
        (true, false) => "nano_chain_timed",
        (false, true) => "nano_chain_few",
        (true, true) => "nano_chain_few_timed",
    };
    let mut builder = KernelBuilder::new(target, name)?;
    let k = &mut builder;
    k.exact_block([THREADS, 1, 1])?;
    k.shared(SHARED, 0);
    k.min_ctas(BLOCKS);
    for name in [
        "table", "list", "counters", "lost", "header", "peers", "area",
    ] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["rank", "ranks", "rows", "first", "stamp"] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("cut", ArgKind::U32)?;
    for layer in 0..CUTS {
        k.param(&format!("cut_{layer}"), ArgKind::U32)?;
    }
    if timed {
        k.param("times", ArgKind::Ptr)?;
    }
    let [table, list, counters, lost, header, peers, area] = [
        "table", "list", "counters", "lost", "header", "peers", "area",
    ]
    .map(|name| k.ld_param(name));
    let (table, list, counters, lost) = (table?, list?, counters?, lost?);
    let [rank, ranks, rows, first, stamp] =
        ["rank", "ranks", "rows", "first", "stamp"].map(|name| k.ld_param(name));
    let first = first?;
    let [thread, lane, warp, index] = regs(k, RegClass::B32);
    put!(k, "mov.u32 {thread}, %tid.x;");
    put!(k, "and.b32 {lane}, {thread}, 31;");
    put!(k, "shr.u32 {warp}, {thread}, 5;");
    put!(k, "mov.u32 {index}, %ctaid.x;");
    put!(k, "add.u32 {index}, {index}, {first};");
    // a pass without a choice jumps over the jobs of one, which are as many in every sparse layer
    let cut = k.ld_param("cut")?;
    for layer in 0..CUTS {
        let start = k.ld_param(&format!("cut_{layer}"))?;
        let past = k.reg(RegClass::Pred);
        put!(k, "setp.ge.u32 {past}, {index}, {start};");
        put!(k, "@{past} add.u32 {index}, {index}, {cut};");
    }
    let stamp = stamp?;
    let own = k.reg(RegClass::B32);
    let listed = place(k, list, index, 4);
    put!(k, "ld.global.u32 {own}, [{listed}];");
    let job = place(k, table, own, JOB);
    let number = k.reg(RegClass::B32);
    let at = Frame {
        job,
        lane,
        warp,
        thread,
        rank: rank?,
        ranks: ranks?,
        counters,
        peers: peers?,
        area: area?,
        rows: rows?,
        header: header?,
        stamp,
        number,
    };
    let word = at.number(k, field::OP);
    let exchange = at.number(k, field::EXCHANGE);
    put!(k, "add.u32 {number}, {exchange}, {stamp};");
    let done = at.number(k, field::DONE);
    let times = if timed {
        let times = k.ld_param("times")?;
        Some(place(k, times, index, 32))
    } else {
        None
    };
    // the first thread notes the time
    let clock = |k: &mut KernelBuilder, which: usize| {
        if let Some(times) = times {
            let first = k.reg(RegClass::Pred);
            let now = k.reg(RegClass::B64);
            put!(k, "setp.eq.u32 {first}, {thread}, 0;");
            put!(k, "mov.u64 {now}, %globaltimer;");
            put!(k, "@{first} st.global.u64 [{times}+{}], {now};", 8 * which);
        }
    };
    clock(k, 0);
    let gave = waits(k, &at, word, lost, cut)?;
    // Nothing is there for a job that gave up. It does not count itself, so the jobs behind it wait, and give up as well.
    put!(k, "@{gave} ret;");
    clock(k, 1);

    let op = k.reg(RegClass::B32);
    put!(k, "and.b32 {op}, {word}, 255;");
    let test = k.reg(RegClass::Pred);
    for kind in Op::ALL {
        put!(k, "setp.eq.u32 {test}, {op}, {};", kind as u32);
        put!(k, "@{test} bra.uni op_{};", kind as u32);
    }
    k.line("bra.uni over;");
    for kind in Op::ALL {
        k.label(&format!("op_{}", kind as u32))?;
        match kind {
            Op::Turn => turn::turn(k, &at)?,
            Op::ProductQ8 => product::product(k, &at, false, few)?,
            Op::ProductFp4 => product::product(k, &at, true, few)?,
            Op::Activate => turn::activate(k, &at)?,
            Op::Head => heads::head(k, &at)?,
            Op::Route => experts::route(k, &at)?,
            Op::Pick => experts::pick(k, &at)?,
            Op::Weigh => experts::weigh(k, &at)?,
            Op::Latent => turn::latent(k, &at)?,
            Op::Best => product::best(k, &at)?,
            Op::Keep => sparse::keep(k, &at)?,
            Op::Attend => sparse::attend(k, &at)?,
            Op::Fold => sparse::fold(k, &at)?,
            Op::Ask => select::ask(k, &at)?,
            Op::Scan => select::scan(k, &at)?,
            Op::Mark => select::mark(k, &at)?,
            Op::Settle => select::settle(k, &at)?,
            Op::List => select::list(k, &at)?,
            Op::Join => join::join(k, &at)?,
            Op::Leave => join::leave(k, &at)?,
            Op::Tell => select::tell(k, &at)?,
            Op::Count => select::count(k, &at)?,
            Op::Deal => select::deal(k, &at)?,
        }
        k.line("bra.uni over;");
    }

    // everything that the block stored is there for whoever sees the counter
    k.label("over")?;
    k.line("bar.sync 0;");
    clock(k, 2);
    put!(k, "setp.ne.u32 {test}, {thread}, 0;");
    put!(k, "@{test} ret;");
    let own = place(k, at.counters, done, 4);
    let old = k.reg(RegClass::B32);
    k.line("fence.acq_rel.gpu;");
    put!(k, "atom.global.add.u32 {old}, [{own}], 1;");
    k.line("ret;");
    builder.finish()
}

/// Wait for the job's two counters and for the flag of every part. The first warp looks for the block. Its last look takes over
/// what the others stored, so a job that waits costs no fence. The answer, one for the whole block, is whether it gave up.
fn waits(
    k: &mut KernelBuilder,
    at: &Frame,
    word: Reg,
    lost: Reg,
    cut: Reg,
) -> Result<Reg, EmitError> {
    let [others, test, gave] = regs(k, RegClass::Pred);
    let [looks, gone, held, count] = regs(k, RegClass::B32);
    put!(k, "setp.ne.u32 {gave}, {}, {};", at.warp, at.warp);
    put!(k, "setp.ne.u32 {others}, {}, 0;", at.warp);
    put!(k, "@{others} bra.uni waited;");
    put!(k, "mov.u32 {looks}, 0;");
    for (i, wait) in field::WAITS.into_iter().enumerate() {
        let [index, need] = [wait, wait + 4].map(|at_byte| at.number(k, at_byte));
        put!(k, "setp.eq.u32 {test}, {need}, 0;");
        put!(k, "@{test} bra.uni ready_{i};");
        if i == 1 {
            // no job of a choice runs in this pass
            put!(k, "and.b32 {held}, {word}, {};", field::CHOOSES);
            put!(k, "setp.ne.u32 {test}, {held}, 0;");
            put!(k, "setp.ne.and.u32 {test}, {cut}, 0, {test};");
            put!(k, "@{test} bra.uni ready_{i};");
        }
        let own = place(k, at.counters, index, 4);
        k.label(&format!("look_{i}"))?;
        put!(k, "ld.volatile.global.u32 {held}, [{own}];");
        put!(k, "setp.ge.u32 {test}, {held}, {need};");
        put!(k, "@{test} bra.uni seen_{i};");
        lose(k, lost, [looks, gone, gave], "waited")?;
        put!(k, "bra.uni look_{i};");
        // Only this load takes over what the counted jobs stored. It empties the unit's cache, so no look before it does.
        k.label(&format!("seen_{i}"))?;
        put!(k, "ld.acquire.gpu.global.u32 {held}, [{own}];");
        k.label(&format!("ready_{i}"))?;
    }
    put!(k, "and.b32 {count}, {word}, {};", field::HEARS);
    put!(k, "setp.eq.u32 {test}, {count}, 0;");
    put!(k, "@{test} bra.uni waited;");
    // a lane looks at the flag of one part, all of them in the card's own memory
    let offset = at.number(k, field::FLAGS);
    let stride = at.number(k, field::N[11]);
    let part = k.reg(RegClass::B32);
    put!(k, "and.b32 {part}, {}, {};", at.lane, PARTS - 1);
    let flag = k.reg(RegClass::B64);
    put!(k, "mad.wide.u32 {flag}, {offset}, 1, {};", at.area);
    put!(k, "mad.wide.u32 {flag}, {part}, {stride}, {flag};");
    k.label("look_flags")?;
    put!(k, "ld.acquire.sys.global.u32 {held}, [{flag}];");
    put!(k, "sub.u32 {held}, {held}, {};", at.number);
    put!(k, "setp.ge.s32 {test}, {held}, 0;");
    put!(k, "vote.sync.all.pred {test}, {test}, 0xffffffff;");
    put!(k, "@{test} bra.uni waited;");
    lose(k, lost, [looks, gone, gave], "waited")?;
    k.line("bra.uni look_flags;");
    k.label("waited")?;
    put!(k, "bar.red.or.pred {gave}, 0, {gave};");
    Ok(gave)
}

/// A look found nothing. After too many of them, or once another job has, the pass is lost and nobody waits any more: `gave` is
/// true for a thread that leaves so.
fn lose(
    k: &mut KernelBuilder,
    lost: Reg,
    [looks, gone, gave]: [Reg; 3],
    out: &str,
) -> Result<(), EmitError> {
    let test = k.reg(RegClass::Pred);
    put!(k, "ld.volatile.global.u32 {gone}, [{lost}];");
    put!(k, "setp.ne.u32 {gave}, {gone}, 0;");
    put!(k, "@{gave} bra {out};");
    put!(k, "add.u32 {looks}, {looks}, 1;");
    put!(k, "setp.gt.u32 {test}, {looks}, {LOOKS};");
    put!(k, "@{test} st.volatile.global.u32 [{lost}], 1;");
    Ok(())
}

/// The bytes from the flag of a part to its first row.
pub const FLAG: usize = 256;
/// The bytes of a load or store of a whole block, 16 a thread.
pub const LINE: usize = 16 * THREADS as usize;
/// The [`LINE`]s that a sender has on their way at once: a row of the streams.
const TURN_LINES: usize = 12;

/// The jobs of a part have stored it in the card's own work, `lines` times [`LINE`] bytes a row. They count themselves (a counter, and how many
/// they are), and the last of them sends it: to one card after another, the one behind its own first, each time the rows, a
/// fence and the flag. The flag lies at `part`, the rows [`FLAG`] bytes behind it, at the same place in every card's work.
///
/// One block and one card at a time is what the links want: four RTX 3090s that all send have 14.8 GB/s each this way and 1 to 2
/// where a block stores to all of them by turns.
fn send(
    k: &mut KernelBuilder,
    at: &Frame,
    part: Reg,
    lines: usize,
    [counter, jobs]: [Reg; 2],
    name: &str,
) -> Result<(), EmitError> {
    let test = k.reg(RegClass::Pred);
    let [count, base, to, left] = regs(k, RegClass::B32);
    let [own, from, peer, out] = regs(k, RegClass::B64);
    k.line("bar.sync 0;");
    put!(k, "mov.u32 {base}, smem;");
    put!(k, "setp.ne.u32 {test}, {}, 0;", at.thread);
    put!(k, "@{test} bra counted_{name};");
    let done = place(k, at.counters, counter, 4);
    k.line("fence.acq_rel.gpu;");
    put!(k, "atom.global.add.u32 {count}, [{done}], 1;");
    // what the other jobs stored is there for the one that copies it
    k.line("fence.acq_rel.gpu;");
    put!(k, "st.shared.u32 [{base}], {count};");
    k.label(&format!("counted_{name}"))?;
    k.line("bar.sync 0;");
    put!(k, "ld.shared.u32 {count}, [{base}];");
    put!(k, "add.u32 {count}, {count}, 1;");
    put!(k, "setp.lt.u32 {test}, {count}, {jobs};");
    put!(k, "@{test} bra.uni sent_{name};");

    let leads = k.reg(RegClass::Pred);
    put!(k, "setp.eq.u32 {leads}, {}, 0;", at.thread);
    put!(k, "add.u64 {own}, {}, {part};", at.area);
    put!(k, "@{leads} st.volatile.global.u32 [{own}], {};", at.number);
    put!(k, "mad.wide.u32 {own}, {}, 16, {own};", at.thread);
    put!(k, "mov.u32 {to}, {};", at.rank);
    k.label(&format!("send_{name}"))?;
    put!(k, "add.u32 {to}, {to}, 1;");
    put!(k, "setp.ge.u32 {test}, {to}, {};", at.ranks);
    put!(k, "@{test} mov.u32 {to}, 0;");
    put!(k, "setp.eq.u32 {test}, {to}, {};", at.rank);
    put!(k, "@{test} bra.uni sent_{name};");
    let entry = place(k, at.peers, to, 8);
    put!(k, "ld.global.u64 {peer}, [{entry}];");
    put!(k, "add.u64 {peer}, {peer}, {part};");
    put!(k, "mad.wide.u32 {out}, {}, 16, {peer};", at.thread);
    put!(k, "mov.b64 {from}, {own};");
    put!(k, "mov.u32 {left}, {};", at.rows);
    // a turn waits for its loads once, so short rows go several at a time
    let several = (TURN_LINES / lines).max(1);
    let held: Vec<[Reg; 4]> = (0..lines * several)
        .map(|_| regs(k, RegClass::B32))
        .collect();
    let mut turns = vec![several, 1];
    turns.dedup();
    for rows in turns {
        k.label(&format!("copy_{name}_{rows}"))?;
        put!(k, "setp.lt.u32 {test}, {left}, {rows};");
        put!(k, "@{test} bra.uni copied_{name}_{rows};");
        let held = &held[..lines * rows];
        for (i, [a, b, c, d]) in held.iter().enumerate() {
            put!(
                k,
                "ld.global.v4.u32 {{{a}, {b}, {c}, {d}}}, [{from}+{}];",
                FLAG + LINE * i
            );
        }
        for (i, [a, b, c, d]) in held.iter().enumerate() {
            put!(
                k,
                "st.global.v4.u32 [{out}+{}], {{{a}, {b}, {c}, {d}}};",
                FLAG + LINE * i
            );
        }
        put!(k, "add.u64 {from}, {from}, {};", LINE * held.len());
        put!(k, "add.u64 {out}, {out}, {};", LINE * held.len());
        put!(k, "sub.u32 {left}, {left}, {rows};");
        put!(k, "bra.uni copy_{name}_{rows};");
        k.label(&format!("copied_{name}_{rows}"))?;
    }
    k.line("bar.sync 0;");
    put!(k, "@!{leads} bra flagged_{name};");
    k.line("fence.acq_rel.sys;");
    put!(k, "st.volatile.global.u32 [{peer}], {};", at.number);
    k.label(&format!("flagged_{name}"))?;
    k.line("bar.sync 0;");
    put!(k, "bra.uni send_{name};");
    k.label(&format!("sent_{name}"))?;
    Ok(())
}

#[cfg(test)]
mod tests;
