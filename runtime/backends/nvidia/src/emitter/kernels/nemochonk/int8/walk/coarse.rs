// =============================================================================
// File: walk/coarse.rs
// Description: The token that a readout of the prediction head proposes, out of a few rows of the output matrix that a coarse
//              copy of it names: the copy, the readout's planes, the scan and the products of the rows that it names.
// Example: let kernel = coarse_scan(target, 3072)?; let (grid, turns) = coarse_scan_grid(3072, [262_144, 1], 82)?;
// =============================================================================

//! A proposal is checked by the target, so its token is the best of some candidates and not of the vocabulary. The copy, the
//! readout's codes and the rule of the candidates are `tenta_quant::coarse_rows`, bit for bit. A candidate's score has the bits
//! that the whole matrix gives it in 16-bit codes: the products are those of [`super`], whose rows a list names.

use super::*;
use crate::kernel::LaunchConfig;
use tenta_quant::coarse_rows::{self, BAND, KEPT, POOL};

/// Most tokens that no pick answers. A list of fewer ends with numbers past the vocabulary.
pub const COARSE_HUSHED: usize = 16;
/// Warps of a scan's block, each with a pool a turn.
const SCANS: u32 = 8;
/// Blocks of a scan that a unit of the card holds at once.
const SCANNED: u32 = 2;
/// Words of a row between two readings of a scan.
const READ: u32 = 8;
/// Bits of a code of the readout.
const PLANES: usize = 8;

const fn words_of(columns: u32) -> u32 {
    columns / 32
}

/// Whether the programs take a matrix of so many `[rows, columns]` in this encoding.
#[must_use]
pub fn coarse_takes(weights: Int8Weights, [rows, columns]: [u32; 2]) -> bool {
    let whole =
        rows > 0 && (rows as usize).is_multiple_of(POOL) && words_of(columns).is_multiple_of(32);
    let walk = listed(weights, columns);
    whole && walk.is_some_and(|walk| walk.stride.is_multiple_of(8) && walk.side as usize <= POOL)
}

/// Bytes that the planes of a readout take, and behind them the sum of its codes.
#[must_use]
pub const fn coarse_planes_bytes(columns: u32) -> usize {
    (words_of(columns) as usize * PLANES + 32) * 4
}

/// How a block has its rows: those of one turn, which its threads copy themselves.
fn listed(weights: Int8Weights, columns: u32) -> Option<Walk> {
    let walk = Walk::of(weights, columns, 1).filter(|_| reads(weights))?;
    Some(Walk { depth: 1, ..walk })
}

/// A thread's place in a block of rows side by side.
struct Own {
    thread: Reg,
    /// Its part of the row, and the row among those of the block.
    group: Reg,
    beside: Reg,
    /// Where the row lies in shared memory.
    at: Reg,
}

impl Own {
    fn of(k: &mut KernelBuilder, walk: Walk) -> Self {
        let [lane, thread, group, beside, at] = regs(k);
        k.line(format!("mov.u32 {lane}, %tid.x;"));
        k.line(format!("mov.u32 {thread}, %tid.y;"));
        k.line(format!("mad.lo.u32 {thread}, {thread}, 32, {lane};"));
        k.line(format!("rem.u32 {group}, {thread}, {};", walk.across));
        k.line(format!("div.u32 {beside}, {thread}, {};", walk.across));
        k.line(format!("mov.u32 {at}, smem;"));
        k.line(format!("mad.lo.u32 {at}, {beside}, {}, {at};", walk.stride));
        Self {
            thread,
            group,
            beside,
            at,
        }
    }

    /// Ask for the thread's pieces of the row `row` of the matrix at `weights`.
    fn ask(&self, k: &mut KernelBuilder, walk: Walk, [weights, row]: [Reg; 2]) -> Vec<Vec<Reg>> {
        let from = k.reg(RegClass::B64);
        let p = k.reg(RegClass::Pred);
        let piece = piece_of(walk);
        k.line(format!(
            "mad.wide.u32 {from}, {row}, {}, {weights};",
            walk.stride
        ));
        k.line(format!(
            "mad.wide.u32 {from}, {}, {piece}, {from};",
            self.group
        ));
        let asks = (0..walk.stride.div_ceil(piece * walk.across)).map(|turn| {
            let own = (0..piece / 4).map(|_| k.reg(RegClass::B32));
            let own: Vec<Reg> = own.collect();
            k.line(format!(
                "setp.lt.u32 {p}, {}, {};",
                self.group,
                (walk.stride / piece).saturating_sub(turn * walk.across)
            ));
            k.line(format!(
                "@{p} ld.global.v{}.b32 {}, [{from}+{}];",
                own.len(),
                list_of(&own),
                turn * walk.across * piece
            ));
            own
        });
        asks.collect()
    }

    /// Leave the pieces where the block's threads read the row.
    fn put(&self, k: &mut KernelBuilder, walk: Walk, pieces: &[Vec<Reg>]) {
        let to = k.reg(RegClass::B32);
        let p = k.reg(RegClass::Pred);
        let piece = piece_of(walk);
        k.line(format!(
            "mad.lo.u32 {to}, {}, {piece}, {};",
            self.group, self.at
        ));
        for (turn, own) in (0..).zip(pieces) {
            k.line(format!(
                "setp.lt.u32 {p}, {}, {};",
                self.group,
                (walk.stride / piece).saturating_sub(turn * walk.across)
            ));
            k.line(format!(
                "@{p} st.shared.v{}.b32 [{to}+{}], {};",
                own.len(),
                turn * walk.across * piece,
                list_of(own)
            ));
        }
    }
}

/// The bytes that a thread reads of a row at once.
const fn piece_of(walk: Walk) -> u32 {
    if walk.stride.is_multiple_of(16) {
        16
    } else {
        8
    }
}

fn list_of(own: &[Reg]) -> String {
    let own: Vec<String> = own.iter().map(ToString::to_string).collect();
    format!("{{{}}}", own.join(", "))
}

/// The launch of [`coarse_bands`] over a matrix of `[rows, columns]`.
#[must_use]
pub fn coarse_bands_grid(weights: Int8Weights, shape: [u32; 2]) -> Option<LaunchConfig> {
    let [rows, columns] = shape;
    let walk = listed(weights, columns).filter(|_| coarse_takes(weights, shape))?;
    Some(LaunchConfig {
        grid: [rows / walk.side, 1, 1],
        block: [32, walk.threads() / 32, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Lay the coarse copy of a matrix, the bytes of `tenta_quant::coarse_rows::lay`.
///
/// # Errors
/// Weights that a table spells, or invalid PTX.
pub fn coarse_bands(
    target: Target,
    weights: Int8Weights,
    columns: u32,
) -> Result<PtxKernel, EmitError> {
    let walk = listed(weights, columns).ok_or(EmitError::BadOperand("Nano coarse weights"))?;
    let name = format!("nano_coarse_bands_{}_{columns}", weights.name());
    let mut builder = KernelBuilder::new(target, &name)?;
    let k = &mut builder;
    k.exact_block([32, walk.threads() / 32, 1])?;
    let words = words_of(columns);
    let sums_at = (walk.side * walk.stride).next_multiple_of(16);
    k.shared(sums_at + walk.side * words * 8, 0);
    k.param("weights", ArgKind::Ptr)?;
    k.param("bands", ArgKind::Ptr)?;
    let from = k.ld_param("weights")?;
    let bands = k.ld_param("bands")?;
    let own = Own::of(k, walk);
    let [row, tmp, sums] = regs(k);
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!(
        "mad.lo.u32 {row}, {row}, {}, {};",
        walk.side, own.beside
    ));
    let pieces = own.ask(k, walk, [from, row]);
    own.put(k, walk, &pieces);
    k.line("bar.sync 0;");
    let spots = places(k, weights, own.group);
    let place = Place::of(k, weights, own.group);
    let tables = (weights == Int8Weights::Mxfp4).then(|| (int8_tables(k), mask_sources(k)));
    let read = blocks(k, weights, tables.as_ref(), own.at, &place);
    // the row's lane of its band
    let line = k.reg(RegClass::B64);
    k.line(format!("shr.u32 {tmp}, {row}, {};", BAND.ilog2()));
    k.line(format!(
        "mad.wide.u32 {bands}, {tmp}, {}, {bands};",
        coarse_rows::bytes(BAND, columns as usize)
    ));
    k.line(format!("and.b32 {tmp}, {row}, {};", BAND - 1));
    k.line(format!("mad.wide.u32 {bands}, {tmp}, 4, {bands};"));
    k.line(format!("mov.u32 {sums}, smem;"));
    k.line(format!(
        "mad.lo.u32 {sums}, {}, {}, {sums};",
        own.beside,
        words * 8
    ));
    let p = k.reg(RegClass::Pred);
    for (block, spot) in read.iter().zip(spots) {
        let mut at: Vec<(usize, [usize; 2])> = (0..8)
            .flat_map(|word| (0..4).map(move |byte| (column(weights, word, byte), [word, byte])))
            .collect();
        at.sort_unstable();
        let scales: Vec<Reg> = match block.halves {
            None => vec![block.scale; 2],
            Some(halves) => {
                let halves = halves.iter().map(|half| {
                    let scale = k.reg(RegClass::F32);
                    k.line(format!("cvt.rn.f32.s32 {scale}, {half};"));
                    k.line(format!("mul.rn.f32 {scale}, {scale}, {};", block.scale));
                    scale
                });
                halves.collect()
            }
        };
        let [bits, code] = regs(k);
        let value = k.reg(RegClass::F32);
        let [sum, wide] = [0; 2].map(|_| k.reg(RegClass::F64));
        k.line(format!("mov.b32 {bits}, 0;"));
        k.line(format!("mov.f64 {sum}, 0d0000000000000000;"));
        for (column, [word, byte]) in at {
            k.line(format!(
                "bfe.s32 {code}, {}, {}, 8;",
                block.codes[word],
                8 * byte
            ));
            k.line(format!("cvt.rn.f32.s32 {value}, {code};"));
            k.line(format!(
                "mul.rn.f32 {value}, {value}, {};",
                scales[column / 16]
            ));
            if let Some(least) = block.least {
                k.line(format!("add.rn.f32 {value}, {value}, {least};"));
            }
            k.line(format!("setp.lt.f32 {p}, {value}, 0f00000000;"));
            k.line(format!("@{p} or.b32 {bits}, {bits}, {};", 1_u32 << column));
            k.line(format!("abs.f32 {value}, {value};"));
            k.line(format!("cvt.f64.f32 {wide}, {value};"));
            k.line(format!("add.rn.f64 {sum}, {sum}, {wide};"));
        }
        k.line(format!(
            "mad.wide.u32 {line}, {spot}, {}, {bands};",
            4 * BAND
        ));
        k.line(format!("st.global.b32 [{line}], {bits};"));
        k.line(format!("mad.lo.u32 {tmp}, {spot}, 8, {sums};"));
        k.line(format!("st.shared.f64 [{tmp}+{sums_at}], {sum};"));
    }
    k.line("bar.sync 0;");
    k.line(format!("setp.ne.u32 {p}, {}, 0;", own.group));
    k.line(format!("@{p} ret;"));
    let [sum, part] = [0; 2].map(|_| k.reg(RegClass::F64));
    let mean = k.reg(RegClass::F32);
    k.line(format!("mov.f64 {sum}, 0d0000000000000000;"));
    for word in 0..words {
        k.line(format!(
            "ld.shared.f64 {part}, [{sums}+{}];",
            sums_at + 8 * word
        ));
        k.line(format!("add.rn.f64 {sum}, {sum}, {part};"));
    }
    k.line(format!(
        "div.rn.f64 {sum}, {sum}, 0d{:016x};",
        f64::from(columns).to_bits()
    ));
    k.line(format!("cvt.rn.f32.f64 {mean}, {sum};"));
    k.line(format!(
        "st.global.f32 [{bands}+{}], {mean};",
        words as usize * 4 * BAND
    ));
    k.line("ret;");
    builder.finish()
}

/// The launch of [`coarse_planes`] over so many readouts.
#[must_use]
pub fn coarse_planes_grid(columns: u32, readouts: u32) -> LaunchConfig {
    LaunchConfig {
        grid: [readouts, 1, 1],
        block: [32, words_of(columns) / 32, 1],
        dynamic_shared_bytes: 0,
    }
}

/// Code readouts in eight bits (`tenta_quant::coarse_rows::codes`) and leave each as its planes, eight words for every 32
/// columns, with the sum of the codes behind them. The place of the readout's pick starts at none.
///
/// # Errors
/// Invalid PTX.
pub fn coarse_planes(target: Target, columns: u32) -> Result<PtxKernel, EmitError> {
    let mut builder = KernelBuilder::new(target, &format!("nano_coarse_planes_{columns}"))?;
    let k = &mut builder;
    let warps = words_of(columns) / 32;
    k.exact_block([32, warps, 1])?;
    k.shared(8 * warps, 0);
    for name in ["readouts", "planes", "picks"] {
        k.param(name, ArgKind::Ptr)?;
    }
    let from = k.ld_param("readouts")?;
    let to = k.ld_param("planes")?;
    let picks = k.ld_param("picks")?;
    let [lane, warp, thread, readout, tmp] = regs(k);
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {warp}, %tid.y;"));
    k.line(format!("mad.lo.u32 {thread}, {warp}, 32, {lane};"));
    k.line(format!("mov.u32 {readout}, %ctaid.x;"));
    k.line(format!(
        "mad.wide.u32 {from}, {readout}, {}, {from};",
        4 * columns
    ));
    k.line(format!("mad.wide.u32 {from}, {thread}, 128, {from};"));
    k.line(format!(
        "mad.wide.u32 {to}, {readout}, {}, {to};",
        coarse_planes_bytes(columns)
    ));
    k.line(format!("mad.wide.u32 {picks}, {readout}, 8, {picks};"));
    let values: Vec<Reg> = (0..8)
        .flat_map(|i| {
            let four = floats::<4>(k);
            k.line(format!(
                "ld.global.v4.f32 {}, [{from}+{}];",
                list_of(&four),
                16 * i
            ));
            four
        })
        .collect();
    let [most, other] = floats(k);
    k.line(format!("mov.b32 {most}, 0f00000000;"));
    // a value that is no number does not count
    for value in &values {
        k.line(format!("abs.f32 {other}, {value};"));
        k.line(format!("max.f32 {most}, {most}, {other};"));
    }
    for distance in [16, 8, 4, 2, 1] {
        k.line(format!(
            "shfl.sync.bfly.b32 {other}, {most}, {distance}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("max.f32 {most}, {most}, {other};"));
    }
    let [leads, first] = [0; 2].map(|_| k.reg(RegClass::Pred));
    let place = k.reg(RegClass::B32);
    k.line(format!("setp.eq.u32 {leads}, {lane}, 0;"));
    k.line(format!("mov.u32 {place}, smem;"));
    k.line(format!("mad.lo.u32 {place}, {warp}, 8, {place};"));
    k.line(format!("@{leads} st.shared.f32 [{place}], {most};"));
    k.line("bar.sync 0;");
    let base = k.reg(RegClass::B32);
    k.line(format!("mov.u32 {base}, smem;"));
    for warp in 0..warps {
        k.line(format!("ld.shared.f32 {other}, [{base}+{}];", 8 * warp));
        k.line(format!("max.f32 {most}, {most}, {other};"));
    }
    k.line(format!(
        "max.f32 {most}, {most}, 0f{:08x};",
        1e-20_f32.to_bits()
    ));
    k.line(format!(
        "div.rn.f32 {most}, 0f{:08x}, {most};",
        127_f32.to_bits()
    ));
    let planes: [Reg; PLANES] = regs(k);
    let [code, bit, sum] = regs(k);
    for plane in planes {
        k.line(format!("mov.b32 {plane}, 0;"));
    }
    k.line(format!("mov.b32 {sum}, 0;"));
    for (column, value) in values.iter().enumerate() {
        k.line(format!("mul.rn.f32 {other}, {value}, {most};"));
        k.line(format!("cvt.rni.s32.f32 {code}, {other};"));
        k.line(format!("max.s32 {code}, {code}, -128;"));
        k.line(format!("min.s32 {code}, {code}, 127;"));
        k.line(format!("add.s32 {sum}, {sum}, {code};"));
        for (at, plane) in planes.iter().enumerate() {
            k.line(format!("shr.u32 {bit}, {code}, {at};"));
            k.line(format!("bfi.b32 {plane}, {bit}, {plane}, {column}, 1;"));
        }
    }
    let line = k.reg(RegClass::B64);
    k.line(format!(
        "mad.wide.u32 {line}, {thread}, {}, {to};",
        4 * PLANES
    ));
    for (i, four) in planes.chunks(4).enumerate() {
        k.line(format!(
            "st.global.v4.b32 [{line}+{}], {};",
            16 * i,
            list_of(four)
        ));
    }
    for distance in [16, 8, 4, 2, 1] {
        k.line(format!(
            "shfl.sync.bfly.b32 {tmp}, {sum}, {distance}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("add.s32 {sum}, {sum}, {tmp};"));
    }
    k.line(format!("@{leads} st.shared.b32 [{place}+4], {sum};"));
    k.line("bar.sync 0;");
    k.line(format!("setp.ne.u32 {first}, {thread}, 0;"));
    k.line(format!("@{first} ret;"));
    k.line(format!("mov.b32 {sum}, 0;"));
    for warp in 0..warps {
        k.line(format!("ld.shared.b32 {tmp}, [{base}+{}];", 8 * warp + 4));
        k.line(format!("add.s32 {sum}, {sum}, {tmp};"));
    }
    k.line(format!(
        "st.global.b32 [{to}+{}], {sum};",
        words_of(columns) as usize * PLANES * 4
    ));
    let none = k.reg(RegClass::B64);
    k.line(format!("mov.b64 {none}, 0;"));
    k.line(format!("st.global.b64 [{picks}], {none};"));
    k.line("ret;");
    builder.finish()
}

/// The launch of [`coarse_scan`] over so many `[rows, readouts]` on a card of `units`, and its blocks' turns.
#[must_use]
pub fn coarse_scan_grid([rows, readouts]: [u32; 2], units: u32) -> (LaunchConfig, u32) {
    coarse_scan_group_grid([rows, readouts], units, 1)
}

/// Supported batch sizes of [`coarse_scan_group`], sharing one pass over the 1-bit band copy across multiple readouts.
pub(crate) const COARSE_SCAN_GROUPS: [u32; 4] = [1, 2, 4, 8];

/// The launch of [`coarse_scan_group`] for `group` readouts per block over `[rows, readouts]`.
#[must_use]
pub(crate) fn coarse_scan_group_grid(
    [rows, readouts]: [u32; 2],
    units: u32,
    group: u32,
) -> (LaunchConfig, u32) {
    debug_assert!(COARSE_SCAN_GROUPS.contains(&group));
    let resident = if group <= 2 { SCANNED } else { 1 };
    let warps = (rows / POOL as u32).div_ceil(SCANS);
    let turns = warps.div_ceil(units * resident).max(1);
    let grid = LaunchConfig {
        grid: [warps.div_ceil(turns), readouts.div_ceil(group), 1],
        block: [32, SCANS, 1],
        dynamic_shared_bytes: 0,
    };
    (grid, turns)
}

/// The candidates of each readout (`tenta_quant::coarse_rows::candidates`), out of the copy's bands and the readout's planes.
///
/// # Errors
/// Invalid PTX.
pub fn coarse_scan(target: Target, columns: u32) -> Result<PtxKernel, EmitError> {
    coarse_scan_group(target, columns, 1)
}

/// Batched [`coarse_scan`] scoring up to `group` (`1`, `2`, `4`, or `8`) readouts against one pass over `bands`.
/// For `group > 1`, bind a trailing `u32` `readouts` count parameter behind `turns`.
///
/// # Errors
/// Invalid PTX or unsupported `group`.
#[allow(clippy::too_many_lines)]
pub(crate) fn coarse_scan_group(
    target: Target,
    columns: u32,
    group: u32,
) -> Result<PtxKernel, EmitError> {
    if !COARSE_SCAN_GROUPS.contains(&group) {
        return Err(EmitError::BadOperand("invalid Nano coarse scan group"));
    }
    let name = if group == 1 {
        format!("nano_coarse_scan_{columns}")
    } else {
        format!("nano_coarse_scan_{columns}_x{group}")
    };
    let mut builder = KernelBuilder::new(target, &name)?;
    let k = &mut builder;
    let words = words_of(columns);
    let resident = if group <= 2 { SCANNED } else { 1 };
    let read_words = if group == 1 { READ } else { 4 };
    k.exact_block([32, SCANS, 1])?;
    k.min_ctas(resident);
    let planes_bytes = coarse_planes_bytes(columns) as u32;
    k.shared(group * planes_bytes, 0);
    for name in ["bands", "planes", "candidates"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("pools", ArgKind::U32)?;
    k.param("turns", ArgKind::U32)?;
    if group > 1 {
        k.param("readouts", ArgKind::U32)?;
    }
    let bands = k.ld_param("bands")?;
    let planes = k.ld_param("planes")?;
    let out = k.ld_param("candidates")?;
    let pools = k.ld_param("pools")?;
    let turns = k.ld_param("turns")?;
    let readouts = if group > 1 {
        Some(k.ld_param("readouts")?)
    } else {
        None
    };
    let [lane, warp, thread, readout, pool, base, tmp] = regs(k);
    let p = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {warp}, %tid.y;"));
    k.line(format!("mad.lo.u32 {thread}, {warp}, 32, {lane};"));
    k.line(format!("mov.u32 {readout}, %ctaid.y;"));
    if group > 1 {
        k.line(format!("mul.lo.u32 {readout}, {readout}, {group};"));
    }
    k.line(format!("mov.u32 {base}, smem;"));
    k.line(format!(
        "mad.wide.u32 {planes}, {readout}, {planes_bytes}, {planes};"
    ));
    k.line(format!("mul.lo.u32 {tmp}, {readout}, {pools};"));
    k.line(format!("mad.wide.u32 {out}, {tmp}, {}, {out};", 4 * KEPT));
    let active = if let Some(total_readouts) = readouts {
        let count = k.reg(RegClass::B32);
        k.line(format!("sub.u32 {count}, {total_readouts}, {readout};"));
        k.line(format!("min.u32 {count}, {count}, {group};"));
        Some(count)
    } else {
        None
    };
    // Load each readout's planes and code sum into shared memory.
    {
        let [at, piece] = regs(k);
        let from = k.reg(RegClass::B64);
        let own = regs::<4>(k);
        let pieces = planes_bytes / 16;
        for r in 0..group {
            let live = active.map(|active| {
                let pr = k.reg(RegClass::Pred);
                k.line(format!("setp.lt.u32 {pr}, {r}, {active};"));
                pr
            });
            for turn in 0..pieces.div_ceil(32 * SCANS) {
                k.line(format!("add.u32 {piece}, {thread}, {};", turn * 32 * SCANS));
                match live {
                    Some(live) => {
                        k.line(format!("setp.lt.and.u32 {p}, {piece}, {pieces}, {live};"));
                    }
                    None => {
                        k.line(format!("setp.lt.u32 {p}, {piece}, {pieces};"));
                    }
                }
                k.line(format!("mad.wide.u32 {from}, {piece}, 16, {planes};"));
                k.line(format!("mad.lo.u32 {at}, {piece}, 16, {base};"));
                k.line(format!(
                    "@{p} ld.global.v4.b32 {}, [{from}+{}];",
                    list_of(&own),
                    r * planes_bytes
                ));
                k.line(format!(
                    "@{p} st.shared.v4.b32 [{at}+{}], {};",
                    r * planes_bytes,
                    list_of(&own)
                ));
            }
        }
        k.line("bar.sync 0;");
    }
    k.line(format!("mov.u32 {pool}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {pool}, {pool}, {turns}, 0;"));
    k.line(format!("mad.lo.u32 {pool}, {pool}, {SCANS}, {warp};"));
    k.label("a_pool")?;
    k.line(format!("setp.ge.u32 {p}, {pool}, {pools};"));
    k.line(format!("@{p} ret;"));
    let from = k.reg(RegClass::B64);
    let band = coarse_rows::bytes(BAND, columns as usize);
    k.line(format!(
        "mad.wide.u32 {from}, {pool}, {}, {bands};",
        2 * band
    ));
    k.line(format!("mad.wide.u32 {from}, {lane}, 4, {from};"));
    // The codes under the negative weights of either band's row, for every readout in the group.
    let counts: Vec<[[Reg; PLANES]; 2]> = (0..group).map(|_| [regs(k), regs(k)]).collect();
    for count in counts.iter().flat_map(|g| g.iter().flatten()) {
        k.line(format!("mov.b32 {count}, 0;"));
    }
    let scales = [0, 1].map(|own| {
        let scale = k.reg(RegClass::F32);
        k.line(format!(
            "ld.global.f32 {scale}, [{from}+{}];",
            own * band + words as usize * 4 * BAND
        ));
        scale
    });
    let [at, left] = regs(k);
    k.line(format!("mov.u32 {at}, {base};"));
    k.line(format!("mov.u32 {left}, {};", words / read_words));
    k.label("words_of_a_row")?;
    if group > 1 {
        k.line(".pragma \"nounroll\";");
    }
    let signs: Vec<[Reg; 2]> = (0..read_words as usize)
        .map(|word| {
            [0, 1].map(|own| {
                let bits = k.reg(RegClass::B32);
                k.line(format!(
                    "ld.global.b32 {bits}, [{from}+{}];",
                    own * band + word * 4 * BAND
                ));
                bits
            })
        })
        .collect();
    for (r, r_counts) in counts.iter().enumerate() {
        let r_off = r as u32 * planes_bytes;
        for (word, signs) in signs.iter().enumerate() {
            let own: [Reg; PLANES] = regs(k);
            for (i, four) in own.chunks(4).enumerate() {
                k.line(format!(
                    "ld.shared.v4.b32 {}, [{at}+{}];",
                    list_of(four),
                    r_off as usize + word * PLANES * 4 + 16 * i
                ));
            }
            for (bits, band_counts) in signs.iter().zip(r_counts) {
                for (plane, count) in own.iter().zip(band_counts) {
                    k.line(format!("and.b32 {tmp}, {bits}, {plane};"));
                    k.line(format!("popc.b32 {tmp}, {tmp};"));
                    k.line(format!("add.u32 {count}, {count}, {tmp};"));
                }
            }
        }
    }
    k.line(format!(
        "add.u32 {at}, {at}, {};",
        read_words as usize * PLANES * 4
    ));
    k.line(format!(
        "add.u64 {from}, {from}, {};",
        read_words as usize * 4 * BAND
    ));
    k.line(format!("sub.u32 {left}, {left}, 1;"));
    k.line(format!("setp.ne.u32 {p}, {left}, 0;"));
    k.line(format!("@{p} bra words_of_a_row;"));
    for (r, r_counts) in counts.iter().enumerate() {
        let skip_label = format!("skip_r_{r}");
        if let Some(active) = active {
            k.line(format!("setp.ge.u32 {p}, {r}, {active};"));
            k.line(format!("@{p} bra.uni {skip_label};"));
        }
        let total = k.reg(RegClass::B32);
        k.line(format!(
            "ld.shared.b32 {total}, [{base}+{}];",
            r as u32 * planes_bytes + words * PLANES as u32 * 4
        ));
        // a row's score in the order of floats above its complement, so that of two equal rows the lower stands
        let keys = [0, 1].map(|own| {
            let sum = k.reg(RegClass::B32);
            let score = k.reg(RegClass::F32);
            let [order, row] = regs(k);
            let key = k.reg(RegClass::B64);
            k.line(format!(
                "mul.lo.s32 {sum}, {}, -128;",
                r_counts[own][PLANES - 1]
            ));
            for (plane, count) in r_counts[own][..PLANES - 1].iter().enumerate() {
                k.line(format!("mad.lo.s32 {sum}, {count}, {}, {sum};", 1 << plane));
            }
            k.line(format!("mad.lo.s32 {sum}, {sum}, -2, {total};"));
            k.line(format!("cvt.rn.f32.s32 {score}, {sum};"));
            k.line(format!("mul.rn.f32 {score}, {}, {score};", scales[own]));
            ordered(k, score, order);
            k.line(format!("sub.u32 {row}, {}, {lane};", POOL - 1 - own * BAND));
            k.line(format!("mov.b64 {key}, {{{row}, {order}}};"));
            key
        });
        let [first, second, other, least, last] = [0; 5].map(|_| k.reg(RegClass::B64));
        k.line(format!("max.u64 {first}, {}, {};", keys[0], keys[1]));
        k.line(format!("min.u64 {second}, {}, {};", keys[0], keys[1]));
        for distance in [16, 8, 4, 2, 1] {
            shuffled(k, other, first, distance);
            shuffled(k, last, second, distance);
            k.line(format!("min.u64 {least}, {first}, {other};"));
            k.line(format!("max.u64 {first}, {first}, {other};"));
            k.line(format!("max.u64 {second}, {second}, {last};"));
            k.line(format!("max.u64 {second}, {second}, {least};"));
        }
        let [a, b, low, high] = regs(k);
        let none = k.reg(RegClass::B32);
        for (to, key) in [(a, first), (b, second)] {
            k.line(format!("mov.b64 {{{to}, {none}}}, {key};"));
            k.line(format!("mad.lo.u32 {tmp}, {pool}, {POOL}, {};", POOL - 1));
            k.line(format!("sub.u32 {to}, {tmp}, {to};"));
        }
        k.line(format!("min.u32 {low}, {a}, {b};"));
        k.line(format!("max.u32 {high}, {a}, {b};"));
        let to = k.reg(RegClass::B64);
        k.line(format!("mad.lo.u32 {tmp}, {r}, {pools}, {pool};"));
        k.line(format!("mad.wide.u32 {to}, {tmp}, {}, {out};", 4 * KEPT));
        k.line(format!("setp.eq.u32 {p}, {lane}, 0;"));
        k.line(format!("@{p} st.global.v2.b32 [{to}], {{{low}, {high}}};"));
        if active.is_some() {
            k.label(&skip_label)?;
        }
    }
    k.line(format!("add.u32 {pool}, {pool}, {SCANS};"));
    k.line(format!("sub.u32 {turns}, {turns}, 1;"));
    k.line(format!("setp.ne.u32 {p}, {turns}, 0;"));
    k.line(format!("@{p} bra a_pool;"));
    k.line("ret;");
    builder.finish()
}

/// The place of a value among all floats as an unsigned number.
fn ordered(k: &mut KernelBuilder, value: Reg, order: Reg) {
    let bits = k.reg(RegClass::B32);
    k.line(format!("mov.b32 {bits}, {value};"));
    k.line(format!("shr.s32 {order}, {bits}, 31;"));
    k.line(format!("or.b32 {order}, {order}, 0x80000000;"));
    k.line(format!("xor.b32 {order}, {order}, {bits};"));
}

fn shuffled(k: &mut KernelBuilder, to: Reg, from: Reg, distance: u32) {
    let [low, high] = regs(k);
    k.line(format!("mov.b64 {{{low}, {high}}}, {from};"));
    for half in [low, high] {
        k.line(format!(
            "shfl.sync.bfly.b32 {half}, {half}, {distance}, 0x1f, 0xffffffff;"
        ));
    }
    k.line(format!("mov.b64 {to}, {{{low}, {high}}};"));
}

/// The launch of [`coarse_picks`] over the candidates of a matrix of `shape` for so many readouts on a card of `units`, and its
/// blocks' turns.
#[must_use]
pub fn coarse_picks_grid(
    weights: Int8Weights,
    shape: [u32; 2],
    readouts: u32,
    units: u32,
) -> Option<(LaunchConfig, u32)> {
    let walk = listed(weights, shape[1]).filter(|_| coarse_takes(weights, shape))?;
    let sides = coarse_rows::count(shape[0] as usize) as u32 / walk.side;
    let turns = sides.div_ceil(units * walk.resident).max(1);
    let grid = LaunchConfig {
        grid: [sides.div_ceil(turns), readouts, 1],
        block: [32, walk.warps(), 1],
        dynamic_shared_bytes: 0,
    };
    Some((grid, turns))
}

/// The greatest score among each readout's candidates: its place in the order of floats above the token's complement, or zero
/// where no candidate has a number. `hushed` are [`COARSE_HUSHED`] tokens that none is. `scores` takes the score of every
/// candidate at its place in the list, negative infinity for one that has no number or is hushed.
///
/// # Errors
/// Weights that a table spells, or invalid PTX.
pub fn coarse_picks(
    target: Target,
    weights: Int8Weights,
    columns: u32,
) -> Result<PtxKernel, EmitError> {
    let walk = listed(weights, columns).ok_or(EmitError::BadOperand("Nano coarse weights"))?;
    let name = format!("nano_coarse_picks_{}_{columns}", weights.name());
    let mut builder = KernelBuilder::new(target, &name)?;
    let k = &mut builder;
    k.exact_block([32, walk.warps(), 1])?;
    k.min_ctas(walk.resident);
    k.shared(walk.shared(), 0);
    for name in [
        "weights",
        "readouts",
        "candidates",
        "hushed",
        "picks",
        "scores",
    ] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("count", ArgKind::U32)?;
    k.param("turns", ArgKind::U32)?;
    let from = k.ld_param("weights")?;
    let input = k.ld_param("readouts")?;
    let list = k.ld_param("candidates")?;
    let hushed = k.ld_param("hushed")?;
    let picks = k.ld_param("picks")?;
    let scores = k.ld_param("scores")?;
    let count = k.ld_param("count")?;
    let turns = k.ld_param("turns")?;
    let own = Own::of(k, walk);
    let [readout, first, tmp, room, turn] = regs(k);
    let p = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {readout}, %ctaid.y;"));
    k.line(format!(
        "mad.wide.u32 {input}, {readout}, {}, {input};",
        4 * columns
    ));
    k.line(format!("mad.wide.u32 {picks}, {readout}, 8, {picks};"));
    k.line(format!("mov.u32 {first}, %ctaid.x;"));
    k.line(format!("mul.lo.u32 {first}, {first}, {turns};"));
    // the last block has fewer turns
    k.line(format!("shr.u32 {tmp}, {count}, {};", walk.side.ilog2()));
    k.line(format!("sub.u32 {tmp}, {tmp}, {first};"));
    k.line(format!("min.u32 {turns}, {turns}, {tmp};"));
    k.line(format!("mul.lo.u32 {tmp}, {readout}, {count};"));
    k.line(format!("mad.lo.u32 {tmp}, {first}, {}, {tmp};", walk.side));
    k.line(format!("mad.wide.u32 {list}, {tmp}, 4, {list};"));
    k.line(format!("mad.wide.u32 {scores}, {tmp}, 4, {scores};"));
    k.line(format!("mov.u32 {room}, smem;"));
    k.line(format!("add.u32 {room}, {room}, {};", walk.room()[0]));
    k.line(format!("mov.u32 {turn}, 0;"));
    let threads = walk.threads();
    k.line(format!("setp.ge.u32 {p}, {}, {threads};", own.thread));
    k.line(format!("@{p} bra the_last_warp;"));

    // the number of the thread's row in a turn, asked for a turn ahead of the row
    let line = k.reg(RegClass::B64);
    k.line(format!("mad.wide.u32 {line}, {}, 4, {list};", own.beside));
    let [row, next] = regs(k);
    k.line(format!("ld.global.b32 {row}, [{line}];"));
    let number = |k: &mut KernelBuilder, to: Reg, ahead: u32| {
        let at = k.reg(RegClass::B64);
        let [turn_at, last] = regs(k);
        k.line(format!("sub.u32 {last}, {turns}, 1;"));
        k.line(format!("add.u32 {turn_at}, {turn}, {ahead};"));
        k.line(format!("min.u32 {turn_at}, {turn_at}, {last};"));
        k.line(format!(
            "mad.wide.u32 {at}, {turn_at}, {}, {line};",
            4 * walk.side
        ));
        k.line(format!("ld.global.b32 {to}, [{at}];"));
    };
    number(k, next, 1);
    let pieces = own.ask(k, walk, [from, row]);
    code_rows(k, weights, walk, [input, own.thread, room], (1, "coded"))?;
    own.put(k, walk, &pieces);
    k.line("bar.sync 0;");
    let spots = places(k, weights, own.group);
    let codes = spots.map(|spot| own_codes(k, weights, [spot, room], 0));
    let place = Place::of(k, weights, own.group);
    let tables = (weights == Int8Weights::Mxfp4).then(|| (int8_tables(k), mask_sources(k)));
    let pairs = k.reg(RegClass::B32);
    k.line(format!(
        "mad.lo.u32 {pairs}, {}, {}, {room};",
        own.beside,
        walk.line()
    ));
    k.line("bar.sync 0;");
    k.label("rows_of_a_turn")?;
    let pieces = own.ask(k, walk, [from, next]);
    number(k, next, 2);
    let own_pairs = k.reg(RegClass::B32);
    k.line(format!("and.b32 {own_pairs}, {turn}, 1;"));
    k.line(format!(
        "mad.lo.u32 {own_pairs}, {own_pairs}, {}, {pairs};",
        walk.sums() * walk.line()
    ));
    let read = blocks(k, weights, tables.as_ref(), own.at, &place);
    for ((block, codes), spot) in read.iter().zip(&codes).zip(spots) {
        let [value, by] = factors(k, block, codes);
        k.line(format!("mad.lo.u32 {tmp}, {spot}, 8, {own_pairs};"));
        k.line(format!("st.shared.v2.f32 [{tmp}], {{{value}, {by}}};"));
    }
    k.line("bar.sync 0;");
    k.line(format!("add.u32 {turn}, {turn}, 1;"));
    k.line(format!("setp.ge.u32 {p}, {turn}, {turns};"));
    k.line(format!("@{p} ret;"));
    own.put(k, walk, &pieces);
    k.line("bar.sync 0;");
    k.line("bra rows_of_a_turn;");

    k.label("the_last_warp")?;
    let thread = own.thread;
    k.line(format!("sub.u32 {thread}, {thread}, {threads};"));
    let sum = Sum::of(k, walk, [thread, room]);
    let silent: [Reg; COARSE_HUSHED] = regs(k);
    for (i, four) in silent.chunks(4).enumerate() {
        k.line(format!(
            "ld.global.v4.b32 {}, [{hushed}+{}];",
            list_of(four),
            16 * i
        ));
    }
    let best = k.reg(RegClass::B64);
    let token = k.reg(RegClass::B32);
    k.line(format!("mov.b64 {best}, 0;"));
    k.line(format!("mad.wide.u32 {list}, {}, 4, {list};", sum.side));
    k.line(format!("mad.wide.u32 {scores}, {}, 4, {scores};", sum.side));
    let first = k.reg(RegClass::Pred);
    k.line(format!("setp.lt.u32 {first}, {thread}, {};", walk.side));
    k.line("bar.sync 0;");
    k.line("bar.sync 0;");
    k.label("sums_of_a_turn")?;
    k.line("bar.sync 0;");
    k.line(format!("ld.global.b32 {token}, [{list}];"));
    k.line(format!("add.u64 {list}, {list}, {};", 4 * walk.side));
    sum.start(k, turn);
    sum.add(k, "first_half")?;
    k.line(format!("add.u32 {turn}, {turn}, 1;"));
    k.line(format!("setp.ge.u32 {p}, {turn}, {turns};"));
    k.line(format!("@{p} bra the_last_sums;"));
    k.line("bar.sync 0;");
    sum.add(k, "second_half")?;
    better(k, [token, sum.sum, best], &silent, [first, scores]);
    k.line(format!("add.u64 {scores}, {scores}, {};", 4 * walk.side));
    k.line("bra sums_of_a_turn;");
    k.label("the_last_sums")?;
    sum.add(k, "last_half")?;
    better(k, [token, sum.sum, best], &silent, [first, scores]);
    k.line(format!("@{first} red.global.max.u64 [{picks}], {best};"));
    k.line("ret;");
    builder.finish()
}

/// Let the token stand for `best` where its score is a greater number and the token is none of the silent. A thread that is the
/// `first` of its row leaves the score at `to`.
fn better(
    k: &mut KernelBuilder,
    [token, score, best]: [Reg; 3],
    silent: &[Reg],
    [first, to]: [Reg; 2],
) {
    let p = k.reg(RegClass::Pred);
    let [order, back] = regs(k);
    let key = k.reg(RegClass::B64);
    k.line(format!("testp.finite.f32 {p}, {score};"));
    for own in silent {
        k.line(format!("setp.ne.and.u32 {p}, {token}, {own}, {p};"));
    }
    ordered(k, score, order);
    k.line(format!("not.b32 {back}, {token};"));
    k.line(format!("mov.b64 {key}, {{{back}, {order}}};"));
    k.line(format!("@{p} max.u64 {best}, {best}, {key};"));
    let left = k.reg(RegClass::F32);
    k.line(format!("selp.f32 {left}, {score}, 0fff800000, {p};"));
    k.line(format!("@{first} st.global.f32 [{to}], {left};"));
}

/// Warps of a block of [`head_shares`], and the scores that each of its threads reads at once.
const SHARERS: u32 = 8;
const SHARED: u32 = 4;
/// The scores that a block of [`head_shares`] reads a turn. A row holds whole turns.
pub const SHARES_TURN: u32 = 32 * SHARERS * SHARED;

/// The launch of [`head_shares`] over so many rows of `scores` scores.
#[must_use]
pub fn head_shares_grid(scores: u32, rows: u32) -> Option<LaunchConfig> {
    let whole = rows > 0 && scores > 0 && scores.is_multiple_of(SHARES_TURN);
    whole.then_some(LaunchConfig {
        grid: [rows, 1, 1],
        block: [32, SHARERS, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The share of each row's greatest score in the row's softmax, one float a row: what the prediction head says of how sure it is.
/// A score of negative infinity has no part in it. A row is added up by one block in one order, so its share has the same bits
/// beside any others. A row without a number has a share without one.
///
/// # Errors
/// Invalid PTX.
pub fn head_shares(target: Target) -> Result<PtxKernel, EmitError> {
    let mut builder = KernelBuilder::new(target, "nano_head_shares")?;
    let k = &mut builder;
    k.exact_block([32, SHARERS, 1])?;
    k.shared(4 * SHARERS, 0);
    k.param("scores", ArgKind::Ptr)?;
    k.param("shares", ArgKind::Ptr)?;
    k.param("count", ArgKind::U32)?;
    let from = k.ld_param("scores")?;
    let to = k.ld_param("shares")?;
    let count = k.ld_param("count")?;
    let [lane, warp, row, thread, turns, left, base, tmp] = regs(k);
    let [at, line] = [0; 2].map(|_| k.reg(RegClass::B64));
    let [p, leads] = [0; 2].map(|_| k.reg(RegClass::Pred));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {warp}, %tid.y;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {thread}, {warp}, 32, {lane};"));
    k.line(format!("setp.eq.u32 {leads}, {lane}, 0;"));
    k.line(format!("mul.wide.u32 {line}, {row}, {count};"));
    k.line(format!("shl.b64 {line}, {line}, 2;"));
    k.line(format!("add.u64 {line}, {line}, {from};"));
    k.line(format!(
        "mad.wide.u32 {line}, {thread}, {}, {line};",
        4 * SHARED
    ));
    k.line(format!("div.u32 {turns}, {count}, {SHARES_TURN};"));
    k.line(format!("mov.u32 {base}, smem;"));
    let own = floats::<{ SHARED as usize }>(k);
    let [top, sum, other] = floats(k);
    let read = |k: &mut KernelBuilder| {
        k.line(format!("ld.global.v4.f32 {}, [{at}];", list_of(&own)));
    };
    let next = |k: &mut KernelBuilder, label: &str| {
        k.line(format!("add.u64 {at}, {at}, {};", 4 * SHARES_TURN));
        k.line(format!("sub.u32 {left}, {left}, 1;"));
        k.line(format!("setp.ne.u32 {p}, {left}, 0;"));
        k.line(format!("@{p} bra {label};"));
    };
    // each warp's part of a block's answer, joined over the lanes and then over the warps, in one order
    let join = |k: &mut KernelBuilder, value: Reg, by: &str| {
        for distance in [16, 8, 4, 2, 1] {
            k.line(format!(
                "shfl.sync.bfly.b32 {other}, {value}, {distance}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("{by} {value}, {value}, {other};"));
        }
        k.line(format!("mad.lo.u32 {tmp}, {warp}, 4, {base};"));
        k.line(format!("@{leads} st.shared.f32 [{tmp}], {value};"));
        k.line("bar.sync 0;");
        k.line(format!("ld.shared.f32 {value}, [{base}];"));
        for warp in 1..SHARERS {
            k.line(format!("ld.shared.f32 {other}, [{base}+{}];", 4 * warp));
            k.line(format!("{by} {value}, {value}, {other};"));
        }
        k.line("bar.sync 0;");
    };
    k.line(format!("mov.b32 {top}, 0fff800000;"));
    k.line(format!("mov.b64 {at}, {line};"));
    k.line(format!("mov.u32 {left}, {turns};"));
    k.label("greatest")?;
    read(k);
    for value in own {
        k.line(format!("max.f32 {top}, {top}, {value};"));
    }
    next(k, "greatest");
    join(k, top, "max.f32");
    k.line(format!("mov.b32 {sum}, 0f00000000;"));
    k.line(format!("mov.b64 {at}, {line};"));
    k.line(format!("mov.u32 {left}, {turns};"));
    k.label("parts")?;
    read(k);
    for value in own {
        k.line(format!("sub.rn.f32 {value}, {value}, {top};"));
        k.line(format!(
            "mul.rn.f32 {value}, {value}, 0f{:08x};",
            std::f32::consts::LOG2_E.to_bits()
        ));
        k.line(format!("ex2.approx.ftz.f32 {value}, {value};"));
        k.line(format!("add.rn.f32 {sum}, {sum}, {value};"));
    }
    next(k, "parts");
    join(k, sum, "add.rn.f32");
    k.line(format!("rcp.rn.f32 {sum}, {sum};"));
    k.line(format!("setp.eq.u32 {p}, {thread}, 0;"));
    k.line(format!("mad.wide.u32 {to}, {row}, 4, {to};"));
    k.line(format!("@{p} st.global.f32 [{to}], {sum};"));
    k.line("ret;");
    builder.finish()
}
