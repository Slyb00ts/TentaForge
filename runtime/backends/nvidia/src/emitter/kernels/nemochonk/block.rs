// =============================================================================
// File: block.rs
// Description: Nano GDP convolution, rates, delta corrections and output gate over the tokens of a prompt block.
// Example: let launch = nano_gate_rows_grid(16, [98304, 98304, 6144, 98304])?;
// =============================================================================

//! A coordinator product of a prompt block writes `[tokens, rows]`, so each projection is one plane of its
//! own and a token's values are no longer one contiguous row. These programs read the planes. Each token has
//! the products and sums of `nano_convolution`, `nano_delta_f32`, `nano_rates` or `nano_gate`, in their order,
//! so its values have the bits of that many one-token launches. The bits of a NaN are not part of this. Only
//! `nano_gate_single` has a definition of its own, and a row's values depend on that row alone there too.
//!
//! `nano_recurrence_rows` is the convolution and the delta rule in one program: the mixed rows of a block are
//! larger than the second cache of a unified-memory card, so they stay in shared memory. In `nano_delta_f32` a
//! row has 32 lanes that meet at distances 16, 8, 4, 2 and 1. Here it has eight, and a lane holds the cells of
//! four of those lanes, so the first two meetings are additions inside it. IEEE addition commutes, so both
//! ends of a meeting hold the same sum and either may keep it.
//!
//! **Waits.** A token's inputs are new to the card's caches, and a warp that asks for them token by token
//! waits for memory at each one, so every program here asks for a whole tile of tokens at once.

use super::{emit_exp, emit_sigmoid, emit_tenta_softplus};
use crate::emitter::kernels::elementwise::{emit_exp_of_number, exp_reference};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Most consecutive tokens of one block.
pub const MOST_TOKENS: usize = 2048;

/// Consecutive tokens whose inputs a warp or a block asks for together.
const TILE: u32 = 8;

/// Output columns of the query, key and value planes of one token.
const PLANES: [u32; 3] = [3072, 9216, 4608];
const COLUMNS: u32 = PLANES[0] + PLANES[1] + PLANES[2];
/// Warps of 128 columns that end the query plane and the key planes.
const QUERY_WARPS: u32 = PLANES[0] / 128;
const KEY_WARPS: u32 = QUERY_WARPS + PLANES[1] / 128;
/// Bytes of one token's mixed row.
const MIXED: u32 = 4 * COLUMNS;

/// Each GDP query head has 128 columns.
const HEADS: u32 = PLANES[0] / 128;
/// Warps of a recurrence block that hold its 32 state rows, eight each, and those that mix its tokens, a plane each.
const STEP_WARPS: u32 = 4;
const PLANE_WARPS: u32 = 4;
/// Shared bytes of one mixed token: the head's query and three keys, then four words for each of the block's rows, its
/// three values, and last the head's decay and its three betas.
const VALUES_AT: u32 = 4 * 512;
const RATES_AT: u32 = VALUES_AT + 16 * 32;
const HELD: u32 = RATES_AT + 16;
/// Bytes of the rates of one token: the decay and three betas of every head.
const RATE_ROW: usize = 384;

/// Bytes of one run in the table of a pass: where the record of its seat starts, the run's first row in the pass and its
/// rows.
pub const RUN: usize = 16;
/// Most runs of a pass, which are its rows where every row has a seat of its own.
pub const MOST_RUNS: usize = 32;

/// One entry of the table that [`nano_recurrence_rows`] and [`nano_history_rows`] read.
#[must_use]
pub fn nano_run(record: u64, [first, rows]: [u32; 2]) -> [u8; RUN] {
    let mut entry = [0; RUN];
    entry[..8].copy_from_slice(&record.to_le_bytes());
    entry[8..12].copy_from_slice(&first.to_le_bytes());
    entry[12..].copy_from_slice(&rows.to_le_bytes());
    entry
}

/// The block's run, by its first row in the pass and its rows, and where each named parameter lies in the record of the
/// run's seat.
fn run_of<const N: usize>(
    k: &mut KernelBuilder,
    places: [&str; N],
) -> Result<([Reg; 2], [Reg; N]), EmitError> {
    let runs = k.ld_param("runs")?;
    let index = k.reg(RegClass::B32);
    k.line(format!("mov.u32 {index}, %ctaid.y;"));
    k.line(format!("mad.wide.u32 {runs}, {index}, {RUN}, {runs};"));
    let [first, rows] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let record = k.reg(RegClass::B64);
    k.line(format!("ld.global.u64 {record}, [{runs}];"));
    k.line(format!("ld.global.u32 {first}, [{runs}+8];"));
    k.line(format!("ld.global.u32 {rows}, [{runs}+12];"));
    let mut found = [record; N];
    for (found, name) in found.iter_mut().zip(places) {
        let place = k.ld_param(name)?;
        k.line(format!("add.u64 {place}, {place}, {record};"));
        *found = place;
    }
    Ok(([first, rows], found))
}

fn launch(tokens: usize, grid: [u32; 2]) -> Option<LaunchConfig> {
    (1..=MOST_TOKENS).contains(&tokens).then_some(LaunchConfig {
        grid: [grid[0], grid[1], 1],
        block: [32, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Exact byte views of the projection planes, the filters, the table of the pass's runs, the rates and the results, in
/// binding order.
pub fn nano_recurrence_rows_grid(tokens: usize, bytes: [usize; 5]) -> Option<LaunchConfig> {
    let runs = bytes[2] / RUN;
    let mut shape = launch(tokens, [2 * HEADS, table_rows(tokens, runs)?])?;
    shape.block[1] = STEP_WARPS + PLANE_WARPS;
    let needs = [
        67584 * tokens,
        270336,
        RUN * runs,
        384 * tokens,
        6144 * tokens,
    ];
    (bytes == needs).then_some(shape)
}

/// [`nano_recurrence_rows_grid`] of [`nano_recurrence_halves`], whose planes have half of the bytes.
pub fn nano_recurrence_halves_grid(tokens: usize, bytes: [usize; 5]) -> Option<LaunchConfig> {
    let [planes, filters, runs, rates, results] = bytes;
    let planes = planes.checked_mul(2)?;
    nano_recurrence_rows_grid(tokens, [planes, filters, runs, rates, results])
}

/// The rows of a table that a pass of `tokens` may have.
fn table_rows(tokens: usize, runs: usize) -> Option<u32> {
    (1..=MOST_RUNS.min(tokens))
        .contains(&runs)
        .then_some(runs as u32)
}

/// Tokens before a token that its convolution reads.
const LAGS: usize = 3;
/// Columns of a normalized plane that a lane of a mixing warp holds. Its fifth column is a value's.
const STEPS: usize = 4;

/// Mix the GDP tokens of a pass and take them into the states of the 24 heads. Bind the FP32 planes Q [tokens,3072],
/// K [tokens,9216] and V [tokens,4608] back to back, weights [16896,4] oldest first, the pass's runs ([`nano_run`]),
/// rates [tokens,96] and results [tokens,24,64], then the token count and where the layer's mutable state [24,64,128] and
/// its history [3,16896], newest first, lie in the record of a seat. A run is consecutive tokens of one seat, and one of
/// no rows does nothing. The states and the results must not overlap the other views, and a state starts at a multiple of
/// 16 bytes. The histories stay as they are: [`nano_history_rows`] moves them on once this launch is queued.
///
/// A block belongs to one run. It owns 32 state rows of one head. Four of its warps mix a tile of tokens into shared memory while the other
/// four take the tile before it into the state, so neither the mixed rows nor the wait for the planes cost the state
/// rule a turn. Each side has a tile of its own, and they change places at one barrier.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_recurrence_rows(target: Target) -> Result<PtxKernel, EmitError> {
    recurrence(target, Planes::Kept)
}

/// [`nano_recurrence_rows`] over planes in FP16. A finite value past its range is an infinity there, so its row has no
/// number and no token.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_recurrence_halves(target: Target) -> Result<PtxKernel, EmitError> {
    recurrence(target, Planes::Halves)
}

/// The byte size of the room that [`nano_recurrence_unsure`] leaves the planes and the rates of `tokens` rows of a layer in.
#[must_use]
pub const fn nano_unsure_room(tokens: usize) -> usize {
    tokens * (MIXED as usize + RATE_ROW)
}

/// [`nano_recurrence_rows`] for rows that may be taken back: the results are the same and the states stay as they are. The
/// planes and behind them the rates go to a room of [`nano_unsure_room`] bytes, laid out as they came, from which
/// [`nano_recurrence_rows`] and [`nano_history_rows`] take the rows that are kept into the states later. Bind the arguments of
/// that program, then a word that holds the address of the pass's room and where the layer's part lies in it.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_recurrence_unsure(target: Target) -> Result<PtxKernel, EmitError> {
    recurrence(target, Planes::Unsure)
}

/// What a recurrence reads and leaves.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Planes {
    /// FP32 planes, and the states of their rows.
    Kept,
    /// The same planes in FP16.
    Halves,
    /// FP32 planes, which go to the pass's room, and no states.
    Unsure,
    /// The packets of some heads, over the constants and the records of a group's chain.
    Heads,
}

/// Load a value of a plane into an FP32 register: an FP32 value, or one in FP16 where the plane is `halved`.
fn load_plane(k: &mut KernelBuilder, halved: bool, guard: &str, value: Reg, from: &str) {
    if !halved {
        k.line(format!("{guard}ld.global.f32 {value}, [{from}];"));
        return;
    }
    let half = k.reg(RegClass::B16);
    k.line(format!("{guard}ld.global.b16 {half}, [{from}];"));
    k.line(format!("{guard}cvt.f32.f16 {value}, {half};"));
}

fn recurrence(target: Target, planes: Planes) -> Result<PtxKernel, EmitError> {
    let name = match planes {
        Planes::Kept => "nano_recurrence_rows",
        Planes::Halves => "nano_recurrence_halves",
        Planes::Unsure => "nano_recurrence_unsure",
        Planes::Heads => "nano_recurrence_heads",
    };
    let unsure = planes == Planes::Unsure;
    let packed = planes == Planes::Heads;
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([32, STEP_WARPS + PLANE_WARPS, 1])?;
    k.shared(2 * TILE * HELD, 0);
    for name in ["planes", "weights", "runs", "rates", "out"] {
        if name != "rates" || !packed {
            k.param(name, ArgKind::Ptr)?;
        }
    }
    k.param("tokens", ArgKind::U32)?;
    for name in ["state", "history"] {
        k.param(name, ArgKind::U64)?;
    }
    if unsure {
        k.param("room", ArgKind::Ptr)?;
        k.param("part", ArgKind::U64)?;
    }
    let rates = if packed { "planes" } else { "rates" };
    let [x, w, r, y] = ["planes", "weights", rates, "out"].map(|name| k.ld_param(name));
    let [x, w, r, y] = [x?, w?, r?, y?];
    let all = k.ld_param("tokens")?;
    let ([before, n], [s, h]) = run_of(&mut k, ["state", "history"])?;
    let [lane, warp, block, head, half] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [tiles, tile, base] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [test, steps] = std::array::from_fn(|_| k.reg(RegClass::Pred));
    k.line(format!("setp.eq.u32 {test}, {n}, 0;"));
    k.line(format!("@{test} ret;"));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {warp}, %tid.y;"));
    k.line(format!("mov.u32 {block}, %ctaid.x;"));
    k.line(format!("shr.u32 {head}, {block}, 1;"));
    k.line(format!("and.b32 {half}, {block}, 1;"));
    k.line(format!("add.u32 {tiles}, {n}, {};", TILE - 1));
    k.line(format!("div.u32 {tiles}, {tiles}, {TILE};"));
    k.line(format!("mov.u32 {tile}, 0;"));
    k.line(format!("mov.u32 {base}, smem;"));
    let room = match unsure {
        true => Some(room_of(&mut k, [x, r], all)?),
        false => None,
    };
    // The bytes of a row of the packets, of a row of the rates and of a row of the results.
    let [line, rate_line, result_line] = if packed {
        let [line, result_line] = std::array::from_fn(|_| k.reg(RegClass::B32));
        k.line(format!("mov.u32 {line}, %nctaid.x;"));
        k.line(format!("mul.lo.u32 {result_line}, {line}, 128;"));
        k.line(format!("mul.lo.u32 {line}, {line}, {};", heads::PACKET / 2));
        [line, line, result_line].map(|reg| reg.to_string())
    } else {
        [0, RATE_ROW as u32, HEADS * 256].map(|bytes| bytes.to_string())
    };
    k.line(format!("mad.wide.u32 {r}, {before}, {rate_line}, {r};"));
    k.line(format!("mad.wide.u32 {y}, {before}, {result_line}, {y};"));
    k.line(format!("setp.lt.u32 {steps}, {warp}, {STEP_WARPS};"));
    k.line(format!("@{steps} bra step_state;"));
    k.line(format!("sub.u32 {warp}, {warp}, {STEP_WARPS};"));
    let place = Place {
        lane,
        warp,
        head,
        half,
        tiles,
        tile,
        base,
        tokens: n,
        before,
        all,
        halved: planes == Planes::Halves || packed,
        packed: packed.then_some(line),
        rate_line,
        result_line,
    };
    mix_tiles(&mut k, &place, [x, w, h, r], room)?;
    k.label("step_state")?;
    step_tiles(&mut k, &place, [s, y], !unsure)?;
    k.finish()
}

/// How far behind the planes and the rates of a pass their places in its room lie.
fn room_of(k: &mut KernelBuilder, from: [Reg; 2], all: Reg) -> Result<[Reg; 2], EmitError> {
    let [room, part] = [k.ld_param("room")?, k.ld_param("part")?];
    k.line(format!("ld.global.u64 {room}, [{room}];"));
    k.line(format!("add.u64 {room}, {room}, {part};"));
    k.line(format!("mad.wide.u32 {part}, {all}, {MIXED}, {room};"));
    for (to, from) in [room, part].into_iter().zip(from) {
        k.line(format!("sub.u64 {to}, {to}, {from};"));
    }
    Ok([room, part])
}

/// Where a thread of [`nano_recurrence_rows`] stands: its lane, its warp among those of its side, the head and the
/// half of its rows, the block's tiles, the next of them, the shared memory, the tokens of its run, those of the pass
/// before them and those of the whole pass, whether the planes are in FP16, the bytes of a row of the packets where it reads
/// those, and the bytes of a row of the rates and of the results.
struct Place {
    lane: Reg,
    warp: Reg,
    head: Reg,
    half: Reg,
    tiles: Reg,
    tile: Reg,
    base: Reg,
    tokens: Reg,
    before: Reg,
    all: Reg,
    halved: bool,
    packed: Option<String>,
    rate_line: String,
    result_line: String,
}

/// Between these a mixed value and its norm divide with quotients and remainders that binary32 holds: the smallest
/// quotient is near `2^-87 / 2^34`.
const LEAST_MIX: f32 = 1. / (1_u64 << 60) as f32;
const LOWEST_MIX: f32 = -64.;
const MOST_MIX: f32 = (1_u64 << 30) as f32;

/// `1 / d` rounded to the nearest number, for `d` between `2^-20` and `2^100`. The square of the card's estimate is two
/// units off, so it takes two steps of Newton's rule. They leave one mantissa wrong, that with every bit set, where a
/// step meets a tie. Its reciprocal is the number behind a power of two.
pub(in super::super) fn reciprocal(k: &mut KernelBuilder, d: Reg) -> Reg {
    let [r, e, below] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let [bits, behind] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let full = k.reg(RegClass::Pred);
    k.line(format!("rsqrt.approx.ftz.f32 {r}, {d};"));
    k.line(format!("mul.rn.f32 {r}, {r}, {r};"));
    k.line(format!("neg.f32 {below}, {d};"));
    for _ in 0..2 {
        k.line(format!("fma.rn.f32 {e}, {below}, {r}, 0f3F800000;"));
        k.line(format!("fma.rn.f32 {r}, {r}, {e}, {r};"));
    }
    k.line(format!("mov.b32 {bits}, {d};"));
    k.line(format!("sub.u32 {behind}, 0x7F000000, {bits};"));
    k.line(format!("and.b32 {bits}, {bits}, 0x7FFFFF;"));
    k.line(format!("setp.eq.u32 {full}, {bits}, 0x7FFFFF;"));
    k.line(format!("@{full} mov.b32 {r}, {behind};"));
    r
}

/// `x / d` rounded to the nearest number, from the [`reciprocal`] of `d`: the steps that `div.rn.f32` takes where no
/// remainder leaves the range.
pub(in super::super) fn quotient(k: &mut KernelBuilder, x: Reg, d: Reg, r: Reg) -> Reg {
    let [q, rest] = std::array::from_fn(|_| k.reg(RegClass::F32));
    k.line(format!("mul.rn.f32 {q}, {x}, {r};"));
    k.line(format!("neg.f32 {rest}, {q};"));
    k.line(format!("fma.rn.f32 {rest}, {rest}, {d}, {x};"));
    k.line(format!("fma.rn.f32 {q}, {r}, {rest}, {q};"));
    q
}

/// The root of `x` rounded to the nearest number, in the steps of `sqrt.rn.f32` for a number well inside the range.
fn root(k: &mut KernelBuilder, x: Reg) -> Reg {
    let [turn, s, rest] = std::array::from_fn(|_| k.reg(RegClass::F32));
    k.line(format!("rsqrt.approx.ftz.f32 {turn}, {x};"));
    k.line(format!("mul.rn.f32 {s}, {x}, {turn};"));
    k.line(format!("mul.rn.f32 {turn}, {turn}, 0f3f000000;"));
    k.line(format!("neg.f32 {rest}, {s};"));
    k.line(format!("fma.rn.f32 {rest}, {rest}, {s}, {x};"));
    k.line(format!("fma.rn.f32 {s}, {rest}, {turn}, {s};"));
    s
}

/// The sums over a warp of eight values a lane, in lanes 16, 8, 4, 2 and 1 apart: at each of the first three distances
/// both ends finish a sum of their own, so a lane ends with the one sum whose [`halved_lane`] opens its four.
fn halved_sums(k: &mut KernelBuilder, lane: Reg, mut sums: Vec<Reg>) -> Reg {
    let exchange = |k: &mut KernelBuilder, value: Reg, distance: u32| {
        let other = k.reg(RegClass::F32);
        k.line(format!(
            "shfl.sync.bfly.b32 {other}, {value}, {distance}, 0x1f, 0xffffffff;"
        ));
        other
    };
    let bit = k.reg(RegClass::B32);
    for distance in [16, 8, 4] {
        let upper = k.reg(RegClass::Pred);
        k.line(format!("and.b32 {bit}, {lane}, {distance};"));
        k.line(format!("setp.ne.u32 {upper}, {bit}, 0;"));
        sums = sums
            .chunks(2)
            .map(|pair| {
                let [kept, given] = std::array::from_fn(|_| k.reg(RegClass::F32));
                k.line(format!(
                    "selp.f32 {kept}, {}, {}, {upper};",
                    pair[1], pair[0]
                ));
                k.line(format!(
                    "selp.f32 {given}, {}, {}, {upper};",
                    pair[0], pair[1]
                ));
                let other = exchange(k, given, distance);
                k.line(format!("add.rn.f32 {kept}, {kept}, {other};"));
                kept
            })
            .collect();
    }
    for distance in [2, 1] {
        let other = exchange(k, sums[0], distance);
        k.line(format!("add.rn.f32 {0}, {0}, {other};", sums[0]));
    }
    sums[0]
}

/// The first of the four lanes that [`halved_sums`] leaves with sum `i`.
const fn halved_lane(i: usize) -> usize {
    (i & 1) << 4 | (i & 2) << 2 | (i & 4)
}

/// The shared tile that `tile` stands in.
fn shared_tile(k: &mut KernelBuilder, base: Reg, tile: Reg) -> Reg {
    let to = k.reg(RegClass::B32);
    k.line(format!("and.b32 {to}, {tile}, 1;"));
    k.line(format!("mad.lo.u32 {to}, {to}, {}, {base};", TILE * HELD));
    to
}

/// The mixing side. A warp owns 128 columns of the query or of one key and 32 of one value. The last warp has no
/// value and brings the rates instead. With a `room` the planes and the rates are copied there, that far behind their places.
fn mix_tiles(
    k: &mut KernelBuilder,
    at: &Place,
    [x, w, h, r]: [Reg; 4],
    room: Option<[Reg; 2]>,
) -> Result<(), EmitError> {
    let [column, first, end] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [query, valued, test, last] = std::array::from_fn(|_| k.reg(RegClass::Pred));
    let (lane, warp, n) = (at.lane, at.warp, at.tokens);
    // bytes of a value of the planes
    let cell: u32 = if at.halved { 2 } else { 4 };
    let wide = |k: &mut KernelBuilder, index: Reg, bytes: u32, from: Reg| {
        let to = k.reg(RegClass::B64);
        k.line(format!("mad.wide.u32 {to}, {index}, {bytes}, {from};"));
        to
    };
    // The plane of a column starts behind the whole pass's rows of the columns before the plane, and the run's first row
    // `pitch` bytes behind that for each row before it.
    let plane = |k: &mut KernelBuilder, column: Reg, start: Reg, pitch: &str| {
        let place = k.reg(RegClass::B32);
        k.line(format!("sub.u32 {place}, {column}, {start};"));
        k.line(format!("mad.lo.u32 {place}, {start}, {}, {place};", at.all));
        let from = wide(k, place, cell, x);
        k.line(format!(
            "mad.wide.u32 {from}, {}, {pitch}, {from};",
            at.before
        ));
        from
    };
    k.line(format!(
        "mad.lo.u32 {column}, {warp}, {}, {lane};",
        if at.packed.is_some() { 128 } else { PLANES[0] }
    ));
    if at.packed.is_none() {
        k.line(format!("mad.lo.u32 {column}, {}, 128, {column};", at.head));
    }
    // What a head's packet, its constants and its record have for a column.
    let of_head = |k: &mut KernelBuilder, column: Reg| -> [Reg; 3] {
        [
            (x, heads::PACKET, cell),
            (w, heads::CONSTANTS, 16),
            (h, heads::RECORD, 4),
        ]
        .map(|(from, head, bytes)| {
            let own = wide(k, at.head, head, from);
            wide(k, column, bytes, own)
        })
    };
    k.line(format!("setp.eq.u32 {query}, {warp}, 0;"));
    let [start, pitch] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("selp.b32 {start}, 0, {}, {query};", PLANES[0]));
    k.line(format!(
        "selp.b32 {pitch}, {}, {}, {query};",
        cell * PLANES[0],
        cell * PLANES[1]
    ));
    let [normal, normal_taps, normal_lags] = if let Some(line) = &at.packed {
        k.line(format!("mov.u32 {pitch}, {line};"));
        let [from, taps, lags] = of_head(k, column);
        k.line(format!(
            "mad.wide.u32 {from}, {}, {line}, {from};",
            at.before
        ));
        [from, taps, lags]
    } else {
        let normal = plane(k, column, start, &pitch.to_string());
        let [taps, lags] = [(16, w), (4, h)].map(|(bytes, p)| wide(k, column, bytes, p));
        [normal, taps, lags]
    };
    // The warp without a value of its own mixes the one before it again and stores nothing of it.
    k.line(format!("setp.lt.u32 {valued}, {warp}, 3;"));
    k.line(format!("min.u32 {column}, {warp}, 2;"));
    k.line(format!(
        "mad.lo.u32 {column}, {column}, {}, {lane};",
        if at.packed.is_some() {
            64
        } else {
            PLANES[2] / 3
        }
    ));
    if at.packed.is_none() {
        k.line(format!("mad.lo.u32 {column}, {}, 64, {column};", at.head));
    }
    k.line(format!("mad.lo.u32 {column}, {}, 32, {column};", at.half));
    k.line(format!(
        "add.u32 {column}, {column}, {};",
        if at.packed.is_some() {
            512
        } else {
            PLANES[0] + PLANES[1]
        }
    ));
    let value_line = at.packed.clone().unwrap_or((cell * PLANES[2]).to_string());
    let [value, value_taps, value_lags] = if at.packed.is_some() {
        let [from, taps, lags] = of_head(k, column);
        k.line(format!(
            "mad.wide.u32 {from}, {}, {value_line}, {from};",
            at.before
        ));
        [from, taps, lags]
    } else {
        k.line(format!("mov.u32 {start}, {};", PLANES[0] + PLANES[1]));
        let value = plane(k, column, start, &value_line);
        let [taps, lags] = [(16, w), (4, h)].map(|(bytes, p)| wide(k, column, bytes, p));
        [value, taps, lags]
    };
    // The bytes from the inputs of a row to those of the row before it.
    let lag: usize = if at.packed.is_some() {
        4 * heads::INPUTS as usize
    } else {
        MIXED as usize
    };

    let four = |k: &mut KernelBuilder| -> [Reg; STEPS + 1] {
        std::array::from_fn(|_| k.reg(RegClass::F32))
    };
    let read =
        |k: &mut KernelBuilder, halved: bool, [normal, value]: [Reg; 2], row: &[Reg; STEPS + 1]| {
            let lanes = if halved { 64 } else { 128 };
            for (step, &cell) in row.iter().enumerate().take(STEPS) {
                load_plane(k, halved, "", cell, &format!("{normal}+{}", lanes * step));
            }
            load_plane(k, halved, "", row[STEPS], &value.to_string());
        };
    let taps: [[Reg; 4]; STEPS + 1] = std::array::from_fn(|step| {
        let from = if step < STEPS {
            normal_taps
        } else {
            value_taps
        };
        std::array::from_fn(|i| {
            let tap = k.reg(RegClass::F32);
            let at = step % STEPS * 512 + 12 - 4 * i;
            k.line(format!("ld.global.f32 {tap}, [{from}+{at}];"));
            tap
        })
    });
    let lags: [[Reg; STEPS + 1]; LAGS] = std::array::from_fn(|_| four(k));
    for (i, row) in lags.iter().rev().enumerate() {
        let planes = [normal_lags, value_lags].map(|from| {
            let to = k.reg(RegClass::B64);
            k.line(format!("add.u64 {to}, {from}, {};", lag * i));
            to
        });
        read(k, false, planes, row);
    }
    let asked: [[Reg; STEPS + 1]; TILE as usize] = std::array::from_fn(|_| four(k));
    let held: [[Reg; STEPS + 1]; TILE as usize] = std::array::from_fn(|_| four(k));
    // A lane brings one rate of one token.
    let [token, slot] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [asked_rate, rate, other] = std::array::from_fn(|_| k.reg(RegClass::F32));
    k.line(format!("sub.u32 {end}, {n}, 1;"));
    k.line(format!("shr.u32 {token}, {lane}, 2;"));
    k.line(format!("and.b32 {slot}, {lane}, 3;"));
    let decays = k.reg(RegClass::Pred);
    k.line(format!("setp.eq.u32 {decays}, {slot}, 0;"));
    let rate_place = k.reg(RegClass::B32);
    let rates_from = if at.packed.is_some() {
        k.line(format!(
            "mad.lo.u32 {rate_place}, {}, {}, {};",
            at.head,
            heads::PACKET,
            heads::RATES
        ));
        k.line(format!("mad.lo.u32 {rate_place}, {slot}, 4, {rate_place};"));
        wide(k, rate_place, 1, r)
    } else {
        k.line(format!(
            "mad.lo.u32 {rate_place}, {slot}, {HEADS}, {};",
            at.head
        ));
        wide(k, rate_place, 4, r)
    };
    // A tile that passes the end reads the block's last token there, and no warp looks at it.
    let ask = |k: &mut KernelBuilder| {
        let row = k.reg(RegClass::B32);
        for (i, cells) in asked.iter().enumerate() {
            k.line(format!("add.u32 {row}, {first}, {i};"));
            k.line(format!("min.u32 {row}, {row}, {end};"));
            let to: [Reg; 2] = std::array::from_fn(|_| k.reg(RegClass::B64));
            k.line(format!("mad.wide.u32 {}, {row}, {pitch}, {normal};", to[0]));
            k.line(format!(
                "mad.wide.u32 {}, {row}, {value_line}, {value};",
                to[1]
            ));
            read(k, at.halved, to, cells);
        }
        k.line(format!("add.u32 {row}, {first}, {token};"));
        k.line(format!("min.u32 {row}, {row}, {end};"));
        let from = k.reg(RegClass::B64);
        k.line(format!(
            "mad.wide.u32 {from}, {row}, {}, {rates_from};",
            at.rate_line
        ));
        k.line(format!("ld.global.f32 {asked_rate}, [{from}];"));
    };
    let [normal_to, value_to, rate_to] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("mov.u32 {first}, 0;"));
    ask(k);
    k.label("mix_tile")?;
    for (to, from) in held.iter().flatten().zip(asked.iter().flatten()) {
        k.line(format!("mov.f32 {to}, {from};"));
    }
    k.line(format!("mov.f32 {rate}, {asked_rate};"));
    let slot_at = shared_tile(k, at.base, at.tile);
    k.line(format!("add.u32 {0}, {0}, 1;", at.tile));
    k.line(format!("setp.ge.u32 {last}, {}, {};", at.tile, at.tiles));
    k.line(format!("add.u32 {first}, {first}, {TILE};"));
    k.line(format!("@{last} bra mix_asked;"));
    ask(k);
    k.label("mix_asked")?;
    if let Some([planes, rates]) = room {
        // The rows of this tile, whose values are here. Both halves of a head copy its query and its keys.
        let own = k.reg(RegClass::B32);
        k.line(format!("sub.u32 {own}, {first}, {TILE};"));
        let place = |k: &mut KernelBuilder, i: &str, bytes: &str, from: Reg, room: Reg| {
            let row = k.reg(RegClass::B32);
            let to = k.reg(RegClass::B64);
            k.line(format!("add.u32 {row}, {own}, {i};"));
            k.line(format!("min.u32 {row}, {row}, {end};"));
            k.line(format!("mad.wide.u32 {to}, {row}, {bytes}, {from};"));
            k.line(format!("add.u64 {to}, {to}, {room};"));
            to
        };
        for (i, cells) in held.iter().enumerate() {
            let i = i.to_string();
            let to = place(k, &i, &pitch.to_string(), normal, planes);
            for (step, cell) in cells.iter().enumerate().take(STEPS) {
                k.line(format!("st.global.f32 [{to}+{}], {cell};", 128 * step));
            }
            let to = place(k, &i, &(4 * PLANES[2]).to_string(), value, planes);
            k.line(format!("@{valued} st.global.f32 [{to}], {};", cells[STEPS]));
        }
        let to = place(
            k,
            &token.to_string(),
            &RATE_ROW.to_string(),
            rates_from,
            rates,
        );
        k.line(format!("@!{valued} st.global.f32 [{to}], {rate};"));
    }
    k.line(format!("mad.lo.u32 {normal_to}, {warp}, 512, {slot_at};"));
    k.line(format!("mad.lo.u32 {normal_to}, {lane}, 4, {normal_to};"));
    k.line(format!("mad.lo.u32 {value_to}, {warp}, 4, {slot_at};"));
    k.line(format!("mad.lo.u32 {value_to}, {lane}, 16, {value_to};"));
    let row = |t: usize| -> &[Reg; STEPS + 1] {
        // `t` counts from the oldest lag.
        if t < LAGS { &lags[t] } else { &held[t - LAGS] }
    };
    // The sums of the taps for the whole tile, and what the short road may not see: a value so far below zero or so
    // small that a quotient's remainder leaves the range of a binary32 number.
    let [least, lowest, most, size] = std::array::from_fn(|_| k.reg(RegClass::F32));
    k.line(format!("mov.f32 {least}, 0f7f800000;"));
    k.line(format!("mov.f32 {lowest}, 0f7f800000;"));
    k.line(format!("mov.f32 {most}, 0fff800000;"));
    let mixed: Vec<[Reg; STEPS + 1]> = (0..TILE as usize)
        .map(|t| {
            let mixed = four(k);
            for (step, dst) in mixed.iter().enumerate() {
                k.line(format!("mov.f32 {dst}, 0f00000000;"));
                for (i, tap) in taps[step].iter().enumerate() {
                    let from = row(t + LAGS - i)[step];
                    k.line(format!("fma.rn.f32 {dst}, {from}, {tap}, {dst};"));
                }
                k.line(format!("abs.f32 {size}, {dst};"));
                k.line(format!("min.f32 {least}, {least}, {size};"));
                k.line(format!("min.f32 {lowest}, {lowest}, {dst};"));
                k.line(format!("max.f32 {most}, {most}, {dst};"));
            }
            mixed
        })
        .collect();
    let long = k.reg(RegClass::Pred);
    let bound = |v: f32| format!("0f{:08X}", v.to_bits());
    k.line(format!(
        "setp.lt.f32 {long}, {least}, {};",
        bound(LEAST_MIX)
    ));
    k.line(format!(
        "setp.lt.or.f32 {long}, {lowest}, {}, {long};",
        bound(LOWEST_MIX)
    ));
    k.line(format!(
        "setp.gt.or.f32 {long}, {most}, {}, {long};",
        bound(MOST_MIX)
    ));
    k.line(format!("vote.sync.any.pred {long}, {long}, 0xffffffff;"));
    let store = |k: &mut KernelBuilder, t: usize, step: usize, cell: Reg| {
        let to = HELD as usize * t + 128 * step;
        k.line(format!("st.shared.f32 [{normal_to}+{to}], {cell};"));
    };
    let store_value = |k: &mut KernelBuilder, t: usize, cell: Reg| {
        let to = HELD as usize * t + VALUES_AT as usize;
        k.line(format!(
            "@{valued} st.shared.f32 [{value_to}+{to}], {cell};"
        ));
    };
    k.line(format!("@{long} bra mix_long;"));
    let mut sums = Vec::with_capacity(mixed.len());
    let mut short = Vec::with_capacity(mixed.len());
    for (t, mixed) in mixed.iter().enumerate() {
        let total = k.reg(RegClass::F32);
        let cells: [Reg; STEPS + 1] = std::array::from_fn(|step| {
            k.line(format!("neg.f32 {other}, {};", mixed[step]));
            let e = emit_exp_of_number(k, other);
            k.line(format!("add.rn.f32 {e}, {e}, 0f3f800000;"));
            let turn = reciprocal(k, e);
            quotient(k, mixed[step], e, turn)
        });
        k.line(format!("mul.rn.f32 {total}, {0}, {0};", cells[0]));
        for cell in &cells[1..STEPS] {
            k.line(format!("fma.rn.f32 {total}, {cell}, {cell}, {total};"));
        }
        store_value(k, t, cells[STEPS]);
        sums.push(total);
        short.push(cells);
    }
    // Each lane finishes the sum of one token and hands its root to the others.
    let total = halved_sums(k, lane, sums);
    k.line(format!("add.rn.f32 {total}, {total}, 0f358637bd;"));
    let root = root(k, total);
    let turn = reciprocal(k, root);
    for (t, cells) in short.iter().enumerate() {
        let from = halved_lane(t);
        let [root, turn] = [root, turn].map(|value| {
            let all = k.reg(RegClass::F32);
            k.line(format!(
                "shfl.sync.idx.b32 {all}, {value}, {from}, 0x1f, 0xffffffff;"
            ));
            all
        });
        for (step, cell) in cells.iter().enumerate().take(STEPS) {
            let cell = quotient(k, *cell, root, turn);
            store(k, t, step, cell);
        }
    }
    k.line("bra mix_held;");
    k.label("mix_long")?;
    for (t, mixed) in mixed.iter().enumerate() {
        let [total, scale] = std::array::from_fn(|_| k.reg(RegClass::F32));
        k.line(format!("mov.f32 {total}, 0f00000000;"));
        for (step, dst) in mixed.iter().enumerate() {
            k.line(format!("neg.f32 {other}, {dst};"));
            let e = emit_exp(k, other);
            k.line(format!("add.rn.f32 {e}, {e}, 0f3f800000;"));
            k.line(format!("div.rn.f32 {dst}, {dst}, {e};"));
            if step < STEPS {
                k.line(format!("fma.rn.f32 {total}, {dst}, {dst}, {total};"));
            }
        }
        for distance in [16, 8, 4, 2, 1] {
            k.line(format!(
                "shfl.sync.bfly.b32 {other}, {total}, {distance}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("add.rn.f32 {total}, {total}, {other};"));
        }
        k.line(format!("add.rn.f32 {total}, {total}, 0f358637bd;"));
        k.line(format!("sqrt.rn.f32 {scale}, {total};"));
        for (step, cell) in mixed.iter().enumerate().take(STEPS) {
            k.line(format!("div.rn.f32 {cell}, {cell}, {scale};"));
            store(k, t, step, *cell);
        }
        store_value(k, t, mixed[STEPS]);
    }
    k.label("mix_held")?;
    for (lag, from) in lags.iter().zip(&held[TILE as usize - LAGS..]) {
        for (to, from) in lag.iter().zip(from) {
            k.line(format!("mov.f32 {to}, {from};"));
        }
    }
    k.line(format!("@{valued} bra mix_done;"));
    // The decay of nano_delta_f32 with its halved tail, once for all rows of the head.
    k.line(format!(
        "setp.lt.f32 {test}, {rate}, 0f{:08X};",
        (-87.0_f32).to_bits()
    ));
    k.line(format!("mov.f32 {other}, {rate};"));
    k.line(format!("@{test} mul.rn.f32 {other}, {other}, 0f3F000000;"));
    let decay = emit_exp(k, other);
    k.line(format!("@{test} mul.rn.f32 {decay}, {decay}, {decay};"));
    k.line(format!("@{decays} mov.f32 {rate}, {decay};"));
    k.line(format!("mad.lo.u32 {rate_to}, {token}, {HELD}, {slot_at};"));
    k.line(format!("mad.lo.u32 {rate_to}, {slot}, 4, {rate_to};"));
    k.line(format!("st.shared.f32 [{rate_to}+{RATES_AT}], {rate};"));
    k.label("mix_done")?;
    k.line("bar.sync 0;");
    k.line(format!("@!{last} bra mix_tile;"));
    k.line("ret;");
    Ok(())
}

/// The state side: `nano_delta_f32` for eight rows a warp. A lane holds sixteen cells of two rows, those of four lanes
/// there, so the first two meetings are additions inside it. The result of a token is summed beside the first key of the
/// next one, which spares a turn of three meetings. The states are written where the pass `keeps` them.
fn step_tiles(
    k: &mut KernelBuilder,
    at: &Place,
    [s, y]: [Reg; 2],
    keeps: bool,
) -> Result<(), EmitError> {
    let [own, part, row, first, inside] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [left, count, tmp] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [leader, again, held] = std::array::from_fn(|_| k.reg(RegClass::Pred));
    let lane = at.lane;
    let result = k.reg(RegClass::B64);
    k.line(format!("and.b32 {part}, {lane}, 7;"));
    k.line(format!("and.b32 {tmp}, {lane}, 3;"));
    k.line(format!("setp.eq.u32 {leader}, {tmp}, 0;"));
    k.line(format!("shr.u32 {own}, {lane}, 2;"));
    // The first of the warp's rows, within the block and within the state.
    k.line(format!("shl.b32 {inside}, {}, 3;", at.warp));
    k.line(format!("mad.lo.u32 {first}, {}, 2, {};", at.head, at.half));
    k.line(format!("mad.lo.u32 {first}, {first}, 32, {inside};"));
    k.line(format!("add.u32 {inside}, {inside}, {own};"));
    k.line(format!("add.u32 {tmp}, {first}, {own};"));
    k.line(format!("mad.wide.u32 {result}, {tmp}, 4, {y};"));
    let quad = |k: &mut KernelBuilder| -> [[Reg; 4]; 4] {
        std::array::from_fn(|_| std::array::from_fn(|_| k.reg(RegClass::F32)))
    };
    let cells: [[[Reg; 4]; 4]; 2] = std::array::from_fn(|_| quad(k));
    let places: [Reg; 2] = std::array::from_fn(|slot| {
        let to = k.reg(RegClass::B64);
        k.line(format!("xor.b32 {row}, {own}, {slot};"));
        k.line(format!("add.u32 {row}, {row}, {first};"));
        if at.packed.is_some() {
            // A record has the 64 rows of a key's column side by side.
            k.line(format!("and.b32 {row}, {row}, 63;"));
            k.line(format!("mad.lo.u32 {row}, {part}, 256, {row};"));
            k.line(format!("mad.wide.u32 {to}, {row}, 4, {s};"));
            k.line(format!(
                "mad.wide.u32 {to}, {}, {}, {to};",
                at.head,
                heads::RECORD
            ));
            return to;
        }
        k.line(format!("mad.lo.u32 {row}, {row}, 32, {part};"));
        k.line(format!("mad.wide.u32 {to}, {row}, 16, {s};"));
        to
    });
    let column = |i: usize| 256 * (i / 4 * 32 + i % 4);
    for (cells, from) in cells.iter().zip(places) {
        for (i, cell) in cells.iter().flatten().enumerate() {
            if at.packed.is_some() {
                k.line(format!("ld.global.f32 {cell}, [{from}+{}];", column(i)));
            }
        }
        for (i, [a, b, c, d]) in cells.iter().enumerate() {
            if at.packed.is_some() {
                break;
            }
            k.line(format!(
                "ld.global.v4.f32 {{{a}, {b}, {c}, {d}}}, [{from}+{}];",
                128 * i
            ));
        }
    }
    k.line(format!("mov.u32 {left}, {};", at.tokens));
    let query = quad(k);
    for value in query.iter().flatten() {
        k.line(format!("mov.f32 {value}, 0f00000000;"));
    }
    // No result waits before the first token.
    k.line(format!("setp.ne.u32 {held}, {lane}, {lane};"));
    let [keys_at, own_at, other_at, head_at] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let values_at = [own_at, other_at];
    let load = |k: &mut KernelBuilder, guard: &str, [a, b, c, d]: [Reg; 4], from: Reg, at: u32| {
        k.line(format!(
            "{guard}ld.shared.v4.f32 {{{a}, {b}, {c}, {d}}}, [{from}+{at}];"
        ));
    };
    let load_plane = |k: &mut KernelBuilder, guard: &str, to: &[[Reg; 4]; 4], at: u32| {
        for (i, four) in (0..).zip(to) {
            load(k, guard, *four, keys_at, at + 128 * i);
        }
    };
    let exchange = |k: &mut KernelBuilder, value: Reg, distance: u32| {
        let other = k.reg(RegClass::F32);
        k.line(format!(
            "shfl.sync.bfly.b32 {other}, {value}, {distance}, 0x1f, 0xffffffff;"
        ));
        other
    };
    // The lane's own part of both rows' products with a key.
    let products = |k: &mut KernelBuilder, key: &[[Reg; 4]; 4]| -> [Reg; 2] {
        cells.each_ref().map(|cells| {
            let sums: [Reg; 4] = std::array::from_fn(|i| {
                let sum = k.reg(RegClass::F32);
                k.line(format!("mul.rn.f32 {sum}, {}, {};", cells[i][0], key[i][0]));
                for j in 1..4 {
                    k.line(format!(
                        "fma.rn.f32 {sum}, {}, {}, {sum};",
                        cells[i][j], key[i][j]
                    ));
                }
                sum
            });
            for (to, from) in [(0, 2), (1, 3), (0, 1)] {
                k.line(format!("add.rn.f32 {0}, {0}, {1};", sums[to], sums[from]));
            }
            sums[0]
        })
    };
    // Partial sums meet over the warp side by side. Four lanes away each row stands in the other place, so the first
    // meeting takes a sum's partner there.
    let meet = |k: &mut KernelBuilder, sums: &[(Reg, Reg)]| {
        for distance in [4, 2, 1] {
            let others: Vec<_> = sums
                .iter()
                .map(|(sum, cross)| {
                    exchange(k, if distance == 4 { *cross } else { *sum }, distance)
                })
                .collect();
            for ((sum, _), other) in sums.iter().zip(others) {
                k.line(format!("add.rn.f32 {sum}, {sum}, {other};"));
            }
        }
    };
    let answer = |k: &mut KernelBuilder, sum: Reg, held: Reg| {
        k.line(format!(
            "mul.rn.f32 {sum}, {sum}, 0f{:08X};",
            (1.0_f32 / 128.0_f32.sqrt()).to_bits()
        ));
        k.line(format!("@{held} st.global.f32 [{result}], {sum};"));
    };
    k.label("step_tile")?;
    k.line("bar.sync 0;");
    let slot_at = shared_tile(k, at.base, at.tile);
    k.line(format!("add.u32 {0}, {0}, 1;", at.tile));
    k.line(format!("min.u32 {count}, {left}, {TILE};"));
    k.line(format!("sub.u32 {left}, {left}, {count};"));
    k.line(format!("mad.lo.u32 {keys_at}, {part}, 16, {slot_at};"));
    for (slot, at) in values_at.iter().enumerate() {
        k.line(format!("xor.b32 {tmp}, {inside}, {slot};"));
        k.line(format!("mad.lo.u32 {at}, {tmp}, 16, {slot_at};"));
    }
    k.line(format!("mov.u32 {head_at}, {slot_at};"));
    let keys: [[[Reg; 4]; 4]; 3] = std::array::from_fn(|_| quad(k));
    let small = |k: &mut KernelBuilder| -> [[Reg; 4]; 3] {
        std::array::from_fn(|_| std::array::from_fn(|_| k.reg(RegClass::F32)))
    };
    // A token's rates and the values of both rows.
    let [given, next] = [small(k), small(k)];
    let load_given = |k: &mut KernelBuilder, guard: &str, at: u32| {
        load(k, guard, next[0], head_at, at + RATES_AT);
        for (four, from) in next[1..].iter().zip(values_at) {
            load(k, guard, *four, from, at + VALUES_AT);
        }
    };
    load_plane(k, "", &keys[0], 512);
    load_plane(k, "", &keys[1], 2 * 512);
    load_given(k, "", 0);
    k.label("step_token")?;
    let more = k.reg(RegClass::Pred);
    k.line(format!("setp.gt.u32 {more}, {count}, 1;"));
    let ahead = format!("@{more} ");
    let [waiting, cross] = products(k, &query);
    for (value, next) in given.iter().flatten().zip(next.iter().flatten()) {
        k.line(format!("mov.f32 {value}, {next};"));
    }
    let [rates, values @ ..] = &given;
    for c in cells.iter().flatten().flatten() {
        k.line(format!("mul.rn.f32 {c}, {c}, {};", rates[0]));
    }
    for (plane, key) in keys.iter().enumerate() {
        let sums = products(k, key);
        let pairs = [(sums[0], sums[1]), (sums[1], sums[0]), (waiting, cross)];
        meet(k, &pairs[..if plane == 0 { 3 } else { 2 }]);
        // Shuffles queue behind loads, so the loads of a plane go out where arithmetic follows.
        match plane {
            0 => load_plane(k, "", &keys[2], 3 * 512),
            1 => load_plane(k, "", &query, 0),
            _ => {
                load_plane(k, &ahead, &keys[0], HELD + 512);
                load_plane(k, &ahead, &keys[1], HELD + 2 * 512);
                load_given(k, &ahead, HELD);
            }
        }
        if plane == 0 {
            answer(k, waiting, held);
            k.line(if at.packed.is_some() {
                let line = &at.result_line;
                format!("@{held} mad.wide.u32 {result}, {line}, 1, {result};")
            } else {
                format!("@{held} add.u64 {result}, {result}, {};", at.result_line)
            });
        }
        for ((cells, sum), values) in cells.iter().zip(sums).zip(values) {
            k.line(format!("sub.rn.f32 {sum}, {}, {sum};", values[plane]));
            k.line(format!("mul.rn.f32 {sum}, {sum}, {};", rates[plane + 1]));
            for (c, key) in cells.iter().flatten().zip(key.iter().flatten()) {
                k.line(format!("fma.rn.f32 {c}, {key}, {sum}, {c};"));
            }
        }
    }
    k.line(format!("mov.pred {held}, {leader};"));
    for at in [keys_at, own_at, other_at, head_at] {
        k.line(format!("add.u32 {at}, {at}, {HELD};"));
    }
    k.line(format!("sub.u32 {count}, {count}, 1;"));
    k.line(format!("setp.ne.u32 {again}, {count}, 0;"));
    k.line(format!("@{again} bra step_token;"));
    k.line(format!("setp.ne.u32 {again}, {left}, 0;"));
    k.line(format!("@{again} bra step_tile;"));
    let [waiting, cross] = products(k, &query);
    meet(k, &[(waiting, cross)]);
    answer(k, waiting, leader);
    for (cells, to) in cells.iter().zip(places).filter(|_| keeps) {
        for (i, cell) in cells.iter().flatten().enumerate() {
            if at.packed.is_some() {
                k.line(format!("st.global.f32 [{to}+{}], {cell};", column(i)));
            }
        }
        for (i, [a, b, c, d]) in cells.iter().enumerate() {
            if at.packed.is_some() {
                break;
            }
            k.line(format!(
                "st.global.v4.f32 [{to}+{}], {{{a}, {b}, {c}, {d}}};",
                128 * i
            ));
        }
    }
    k.line("ret;");
    Ok(())
}

/// Exact byte views of the projection planes and the table of the pass's runs.
pub fn nano_history_rows_grid(tokens: usize, bytes: [usize; 2]) -> Option<LaunchConfig> {
    let runs = bytes[1] / RUN;
    let shape = launch(tokens, [COLUMNS / 128, table_rows(tokens, runs)?])?;
    (bytes == [67584 * tokens, RUN * runs]).then_some(shape)
}

/// [`nano_history_rows_grid`] of [`nano_history_halves`], whose planes have half of the bytes.
pub fn nano_history_halves_grid(tokens: usize, [planes, runs]: [usize; 2]) -> Option<LaunchConfig> {
    nano_history_rows_grid(tokens, [planes.checked_mul(2)?, runs])
}

/// Leave the last three rows of every run as the history of the layer in its seat, newest first. Bind the planes and the
/// runs of [`nano_recurrence_rows`], then the token count and where the layer's history lies in the record of a seat, and
/// launch it behind that program.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_history_rows(target: Target) -> Result<PtxKernel, EmitError> {
    history(target, false)
}

/// [`nano_history_rows`] over planes in FP16. The history keeps their values in FP32.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_history_halves(target: Target) -> Result<PtxKernel, EmitError> {
    history(target, true)
}

fn history(target: Target, halved: bool) -> Result<PtxKernel, EmitError> {
    let (name, cell) = if halved {
        ("nano_history_halves", 2)
    } else {
        ("nano_history_rows", 4)
    };
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([32, 1, 1])?;
    for name in ["planes", "runs"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("tokens", ArgKind::U32)?;
    k.param("history", ArgKind::U64)?;
    let x = k.ld_param("planes")?;
    let all = k.ld_param("tokens")?;
    let ([before, n], [h]) = run_of(&mut k, ["history"])?;
    let idle = k.reg(RegClass::Pred);
    k.line(format!("setp.eq.u32 {idle}, {n}, 0;"));
    k.line(format!("@{idle} ret;"));
    let [group, index, start, pitch, at, token] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let inside = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {group}, %ctaid.x;"));
    k.line(format!("mov.u32 {index}, %tid.x;"));
    k.line(format!("mad.lo.u32 {index}, {group}, 128, {index};"));
    // The first column of the warp's plane and the bytes of a token there.
    k.line(format!("mov.u32 {start}, {};", PLANES[0] + PLANES[1]));
    k.line(format!("mov.u32 {pitch}, {};", cell * PLANES[2]));
    for (warps, before, columns) in [
        (KEY_WARPS, PLANES[0], PLANES[1]),
        (QUERY_WARPS, 0, PLANES[0]),
    ] {
        k.line(format!("setp.lt.u32 {inside}, {group}, {warps};"));
        k.line(format!("@{inside} mov.u32 {start}, {before};"));
        k.line(format!("@{inside} mov.u32 {pitch}, {};", cell * columns));
    }
    k.line(format!("sub.u32 {at}, {index}, {start};"));
    k.line(format!("mad.lo.u32 {at}, {start}, {all}, {at};"));
    k.line(format!("mad.wide.u32 {x}, {at}, {cell}, {x};"));
    k.line(format!("mad.wide.u32 {x}, {before}, {pitch}, {x};"));
    k.line(format!("mad.wide.u32 {h}, {index}, 4, {h};"));
    // A block of one or two tokens keeps some old planes, so every read comes before the first store.
    let rows: [[Reg; 4]; LAGS] = std::array::from_fn(|i| {
        let back = k.reg(RegClass::B32);
        let [from, old] = std::array::from_fn(|_| k.reg(RegClass::B64));
        k.line(format!("sub.u32 {token}, {n}, {};", i + 1));
        k.line(format!("setp.lt.u32 {inside}, {token}, {n};"));
        k.line(format!("not.b32 {back}, {token};"));
        k.line(format!("mad.wide.u32 {old}, {back}, {MIXED}, {h};"));
        k.line(format!("mad.wide.u32 {from}, {token}, {pitch}, {x};"));
        let [new, kept] = ["@", "@!"].map(|on| format!("{on}{inside} "));
        if !halved {
            k.line(format!("selp.b64 {from}, {from}, {old}, {inside};"));
        }
        std::array::from_fn(|step| {
            let value = k.reg(RegClass::F32);
            if halved {
                load_plane(&mut k, true, &new, value, &format!("{from}+{}", 64 * step));
                load_plane(
                    &mut k,
                    false,
                    &kept,
                    value,
                    &format!("{old}+{}", 128 * step),
                );
            } else {
                load_plane(&mut k, false, "", value, &format!("{from}+{}", 128 * step));
            }
            value
        })
    });
    for (i, row) in rows.iter().enumerate() {
        for (step, value) in row.iter().enumerate() {
            let at = MIXED as usize * i + 128 * step;
            k.line(format!("st.global.f32 [{h}+{at}], {value};"));
        }
    }
    k.line("ret;");
    k.finish()
}

/// Exact byte views of the beta and alpha planes, the layer's 48 gains and the rate rows.
pub fn nano_rates_rows_grid(tokens: usize, bytes: [usize; 3]) -> Option<LaunchConfig> {
    let shape = launch(tokens, [3, tokens as u32])?;
    (bytes == [384 * tokens, 192, 384 * tokens]).then_some(shape)
}

/// `nano_rates` for every token of a block. Bind beta [tokens,72] and alpha [tokens,24] back to back, the
/// gains [48] and the rate rows [tokens,96], then the token count.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_rates_rows(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_rates_rows")?;
    k.exact_block([32, 1, 1])?;
    for name in ["projected", "gains", "rates"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("tokens", ArgKind::U32)?;
    let src = k.ld_param("projected")?;
    let gains = k.ld_param("gains")?;
    let out = k.ld_param("rates")?;
    let n = k.ld_param("tokens")?;
    let [lane, token, slot, at, to] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [raw, value] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let [x, y, z] = std::array::from_fn(|_| k.reg(RegClass::F64));
    let [decay, good, finite] = std::array::from_fn(|_| k.reg(RegClass::Pred));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {slot}, %ctaid.x;"));
    k.line(format!("mov.u32 {token}, %ctaid.y;"));
    k.line(format!("mad.lo.u32 {slot}, {slot}, 32, {lane};"));
    k.line(format!("mad.lo.u32 {to}, {token}, 96, {slot};"));
    k.line(format!("mad.wide.u32 {out}, {to}, 4, {out};"));
    k.line(format!("setp.lt.u32 {decay}, {slot}, 24;"));
    // Slots 0 to 23 read the token's alphas, which start after every beta.
    k.line(format!("mad.lo.u32 {at}, {token}, 24, {slot};"));
    k.line(format!("mad.lo.u32 {at}, {n}, 72, {at};"));
    k.line(format!("sub.u32 {to}, {slot}, 24;"));
    k.line(format!("@!{decay} mad.lo.u32 {at}, {token}, 72, {to};"));
    k.line(format!("mad.wide.u32 {src}, {at}, 4, {src};"));
    k.line(format!("ld.global.f32 {raw}, [{src}];"));
    k.line(format!("testp.finite.f32 {good}, {raw};"));
    k.line(format!("cvt.f64.f32 {x}, {raw};"));
    k.line(format!("@{decay} bra decay_row;"));
    emit_sigmoid(&mut k, x, y, "B")?;
    k.line("bra round_row;");
    k.label("decay_row")?;
    k.line(format!("mad.wide.u32 {gains}, {slot}, 4, {gains};"));
    k.line(format!("ld.global.f32 {raw}, [{gains}];"));
    k.line(format!("cvt.f64.f32 {z}, {raw};"));
    k.line(format!("add.rn.f64 {x}, {x}, {z};"));
    emit_tenta_softplus(&mut k, x, y)?;
    k.line(format!("ld.global.f32 {raw}, [{gains}+96];"));
    k.line(format!("cvt.f64.f32 {z}, {raw};"));
    k.line(format!("mul.rn.f64 {y}, {z}, {y};"));
    k.label("round_row")?;
    k.line(format!("cvt.rn.f32.f64 {value}, {y};"));
    k.line(format!("testp.finite.f32 {finite}, {value};"));
    k.line(format!("and.pred {good}, {good}, {finite};"));
    k.line(format!("@!{good} mov.f32 {value}, 0f7fc00000;"));
    k.line(format!("st.global.f32 [{out}], {value};"));
    k.line("ret;");
    k.finish()
}

/// Exact byte views of the GDP results, their gates, the norm gain and the gated rows.
pub fn nano_gate_rows_grid(tokens: usize, bytes: [usize; 4]) -> Option<LaunchConfig> {
    let shape = launch(tokens, [24, tokens as u32])?;
    (bytes == [6144 * tokens, 6144 * tokens, 6144, 6144 * tokens]).then_some(shape)
}

/// `nano_gate` for every token of a block. Bind result, gate and out as [tokens,24,64] and the gain as
/// [24,64]. The output must not overlap the other views.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_gate_rows(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_gate_rows")?;
    k.exact_block([32, 1, 1])?;
    for name in ["result", "gate", "gain", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    let src = k.ld_param("result")?;
    let gate = k.ld_param("gate")?;
    let gain = k.ld_param("gain")?;
    let out = k.ld_param("out")?;
    let [lane, slot, at, low, high] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let raw = k.reg(RegClass::F32);
    let [g, s, total, other] = std::array::from_fn(|_| k.reg(RegClass::F64));
    let cells: [Reg; 2] = std::array::from_fn(|_| k.reg(RegClass::F64));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {slot}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {slot}, {slot}, 64, {lane};"));
    k.line(format!("mov.u32 {at}, %ctaid.y;"));
    k.line(format!("mad.lo.u32 {at}, {at}, 1536, {slot};"));
    k.line(format!("mad.wide.u32 {gain}, {slot}, 4, {gain};"));
    for p in [src, gate, out] {
        k.line(format!("mad.wide.u32 {p}, {at}, 4, {p};"));
    }
    for (i, a) in cells.iter().enumerate() {
        k.line(format!("ld.global.f32 {raw}, [{gate}+{}];", 128 * i));
        k.line(format!("cvt.f64.f32 {g}, {raw};"));
        emit_sigmoid(&mut k, g, s, ["L", "H"][i])?;
        k.line(format!("ld.global.f32 {raw}, [{src}+{}];", 128 * i));
        k.line(format!("cvt.f64.f32 {a}, {raw};"));
        k.line(format!("mul.rn.f64 {a}, {a}, {g};"));
        k.line(format!("mul.rn.f64 {a}, {a}, {s};"));
    }
    k.line(format!("mul.rn.f64 {total}, {}, {};", cells[0], cells[0]));
    k.line(format!("mul.rn.f64 {other}, {}, {};", cells[1], cells[1]));
    k.line(format!("add.rn.f64 {total}, {total}, {other};"));
    for d in [16, 8, 4, 2, 1] {
        k.line(format!("mov.b64 {{{low}, {high}}}, {total};"));
        for part in [low, high] {
            k.line(format!(
                "shfl.sync.bfly.b32 {part}, {part}, {d}, 0x1f, 0xffffffff;"
            ));
        }
        k.line(format!("mov.b64 {other}, {{{low}, {high}}};"));
        k.line(format!("add.rn.f64 {total}, {total}, {other};"));
    }
    k.line(format!("mul.rn.f64 {total}, {total}, 0d3F90000000000000;"));
    k.line(format!(
        "add.rn.f64 {total}, {total}, 0d{:016X};",
        1e-5_f64.to_bits()
    ));
    k.line(format!("sqrt.rn.f64 {total}, {total};"));
    for (i, a) in cells.iter().enumerate() {
        k.line(format!("ld.global.f32 {raw}, [{gain}+{}];", 128 * i));
        k.line(format!("cvt.f64.f32 {g}, {raw};"));
        k.line(format!("div.rn.f64 {a}, {a}, {total};"));
        k.line(format!("mul.rn.f64 {a}, {a}, {g};"));
        k.line(format!("cvt.rn.f32.f64 {raw}, {a};"));
        k.line(format!("st.global.f32 [{out}+{}], {raw};", 128 * i));
    }
    k.line("ret;");
    k.finish()
}

/// Warps of one block of the binary32 gate, a head each.
const GATE_WARPS: u32 = 8;

/// The launch of [`nano_gate_single`], with the byte views of [`nano_gate_rows_grid`].
pub fn nano_gate_single_grid(tokens: usize, bytes: [usize; 4]) -> Option<LaunchConfig> {
    let mut shape = nano_gate_rows_grid(tokens, bytes)?;
    shape.grid = [HEADS / GATE_WARPS, (tokens as u32).div_ceil(TILE), 1];
    shape.block[1] = GATE_WARPS;
    Some(shape)
}

/// The gate of a block in binary32, under a plan that asked for coded prompt activations. The views are those of
/// [`nano_gate_rows`], and [`nano_gate_single_reference`] is its definition.
///
/// A warp owns one head of eight tokens and asks for all their values before the first sum.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_gate_single(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_gate_single")?;
    k.exact_block([32, GATE_WARPS, 1])?;
    for name in ["result", "gate", "gain", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("tokens", ArgKind::U32)?;
    let src = k.ld_param("result")?;
    let gate = k.ld_param("gate")?;
    let gain = k.ld_param("gain")?;
    let out = k.ld_param("out")?;
    let n = k.ld_param("tokens")?;
    let [slot, at, first, left, tmp] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [end, bad] = std::array::from_fn(|_| k.reg(RegClass::Pred));
    k.line(format!("mov.u32 {first}, %ctaid.y;"));
    k.line(format!("mul.lo.u32 {first}, {first}, {TILE};"));
    k.line(format!("setp.ge.u32 {end}, {first}, {n};"));
    k.line(format!("@{end} ret;"));
    k.line(format!("sub.u32 {left}, {n}, {first};"));
    k.line(format!("mov.u32 {slot}, %ctaid.x;"));
    k.line(format!("mov.u32 {tmp}, %tid.y;"));
    k.line(format!("mad.lo.u32 {slot}, {slot}, {GATE_WARPS}, {tmp};"));
    k.line(format!("mov.u32 {tmp}, %tid.x;"));
    k.line(format!("mad.lo.u32 {slot}, {slot}, 64, {tmp};"));
    k.line(format!("mad.wide.u32 {gain}, {slot}, 4, {gain};"));
    k.line(format!("mad.lo.u32 {at}, {first}, {}, {slot};", HEADS * 64));
    for p in [src, gate, out] {
        k.line(format!("mad.wide.u32 {p}, {at}, 4, {p};"));
    }
    let two = |k: &mut KernelBuilder, from: Reg, at: usize| -> [Reg; 2] {
        std::array::from_fn(|i| {
            let value = k.reg(RegClass::F32);
            k.line(format!("ld.global.f32 {value}, [{from}+{}];", at + 128 * i));
            value
        })
    };
    let gains = two(&mut k, gain, 0);
    let row = |t: usize| HEADS as usize * 256 * t;
    let rows: Vec<_> = (0..TILE as usize)
        .map(|t| {
            if t > 0 {
                k.line(format!("setp.le.u32 {end}, {left}, {t};"));
                k.line(format!("@{end} bra loaded;"));
            }
            [two(&mut k, src, row(t)), two(&mut k, gate, row(t))]
        })
        .collect();
    k.label("loaded")?;
    for (t, [values, gates]) in rows.into_iter().enumerate() {
        if t > 0 {
            k.line(format!("setp.le.u32 {end}, {left}, {t};"));
            k.line(format!("@{end} bra gated;"));
        }
        let [total, other, scale] = std::array::from_fn(|_| k.reg(RegClass::F32));
        for (value, gate) in values.into_iter().zip(gates) {
            k.line(format!("neg.f32 {other}, {gate};"));
            let e = emit_exp(&mut k, other);
            k.line(format!("add.rn.f32 {e}, {e}, 0f3f800000;"));
            k.line(format!("div.rn.f32 {gate}, {gate}, {e};"));
            k.line(format!("mul.rn.f32 {value}, {value}, {gate};"));
        }
        let [low, high] = values;
        k.line(format!("mul.rn.f32 {total}, {low}, {low};"));
        k.line(format!("fma.rn.f32 {total}, {high}, {high}, {total};"));
        for distance in [16, 8, 4, 2, 1] {
            k.line(format!(
                "shfl.sync.bfly.b32 {other}, {total}, {distance}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("add.rn.f32 {total}, {total}, {other};"));
        }
        k.line(format!(
            "fma.rn.f32 {total}, {total}, 0f3c800000, 0f{:08X};",
            GATE_FLOOR.to_bits()
        ));
        k.line(format!("sqrt.rn.f32 {total}, {total};"));
        k.line(format!("rcp.rn.f32 {scale}, {total};"));
        // Without this an overflow of the energy would leave a row of zeros.
        k.line(format!("testp.finite.f32 {bad}, {total};"));
        k.line(format!("@!{bad} mov.f32 {scale}, 0f7fc00000;"));
        for (i, (value, gain)) in values.into_iter().zip(gains).enumerate() {
            k.line(format!("mul.rn.f32 {value}, {value}, {scale};"));
            k.line(format!("mul.rn.f32 {value}, {value}, {gain};"));
            k.line(format!(
                "st.global.f32 [{out}+{}], {value};",
                row(t) + 128 * i
            ));
        }
    }
    k.label("gated")?;
    k.line("ret;");
    k.finish()
}

/// What the binary32 gate adds to a head's mean square.
const GATE_FLOOR: f32 = 1e-5;

/// The definition of [`nano_gate_single`] for one head, every step rounded to the nearest binary32 value. Value `i`
/// becomes `a = r * (g / (exp(-g) + 1))` with [`exp_reference`]. The energy is `a[i]^2 + a[i + 32]^2` in a lane, the
/// first square rounded and the second fused, and then the sums of lanes 16, 8, 4, 2 and 1 apart. One reciprocal of
/// `sqrt(energy / 64 + 1e-5)`, whose argument is fused, multiplies each `a`, and the gain the product. An energy that
/// is not finite makes the whole head NaN.
#[must_use]
pub fn nano_gate_single_reference(
    result: &[f32; 64],
    gate: &[f32; 64],
    gain: &[f32; 64],
) -> [f32; 64] {
    let cells: [f32; 64] =
        std::array::from_fn(|i| result[i] * (gate[i] / (exp_reference(-gate[i]) + 1.)));
    let mut lanes: [f32; 32] =
        std::array::from_fn(|i| cells[32 + i].mul_add(cells[32 + i], cells[i] * cells[i]));
    for d in [16, 8, 4, 2, 1] {
        lanes = std::array::from_fn(|i| lanes[i] + lanes[i ^ d]);
    }
    let root = lanes[0].mul_add(1. / 64., GATE_FLOOR).sqrt();
    let scale = if root.is_finite() {
        root.recip()
    } else {
        f32::NAN
    };
    std::array::from_fn(|i| cells[i] * scale * gain[i])
}

pub mod heads;
#[cfg(test)]
mod tests;
