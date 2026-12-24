// =============================================================================
// File: whole.rs
// Description: The Nano sparse attention of a card that holds every position, whose sums fold as they are made.
// Example: let kernels = [nano_row_scores(target)?, nano_row_sums(target)?];
// =============================================================================

//! `nano_partial` leaves a record of 256 sums for each head and tile, and `fold` reads them back once the largest peak
//! of the row is known. A row of 2048 positions writes 16 MiB so, which a unified-memory card carries to its memory and
//! back. Here the scores come first, 32 numbers for the 256. One block then walks the tiles of a row in order, and folds
//! the sums of each under a peak that it already has. Every row has the bits of those two programs.

use super::super::{exp2, raise};
use super::*;
use crate::emitter::kernels::nemochonk::{HEADS_BYTES, cache_plane_bytes, cache_row, nano_group};

/// Bytes of the scores of a tile for the sixteen heads of a row, `[head][position]`, and of their peaks.
pub(crate) const TILE_SCORES: usize = 16 * 32 * 4;
pub(crate) const TILE_PEAKS: usize = 16 * 4;
/// Heads of one warp of [`nano_row_sums`], and its warps. Fewer heads leave more warps to fill a processor's waits, and a
/// group needs fewer rows to fill the card.
const SUM_HEADS: usize = 4;
const SUM_WARPS: u32 = 4;
/// Shared bytes of the weights of a tile's positions, and of the weights of a row's 64 tiles, for the heads of a warp.
const SUM_WEIGHTS: u32 = 32 * 8 * SUM_HEADS as u32;
const TILE_WEIGHTS: u32 = 64 * 4 * SUM_HEADS as u32;

/// The launches of [`nano_row_scores`] and [`nano_row_sums`] for a group of rows, whose query and output rows start at
/// row `first` and whose cache blocks lie `block` bytes apart. Pass byte lengths in key, value, query, list, lane, score, peak and output order, and the lanes of
/// `nano_partial_grid`.
#[must_use]
pub fn nano_row_grids(
    lanes: &[[u32; 4]],
    [first, block]: [u32; 2],
    buffers: [usize; 8],
) -> Option<[LaunchConfig; 2]> {
    let [tiles, records] = nano_group(lanes, first)?;
    let widest = lanes.iter().map(|lane| lane[1]).max()? as usize;
    let listed = lanes
        .iter()
        .map(|lane| u64::from(lane[2]) + u64::from(lane[0]));
    let rows = (first as usize + lanes.len()).checked_mul(HEADS_BYTES)?;
    let plane = cache_plane_bytes(widest, 256, block as usize);
    let needs = [
        plane,
        plane,
        rows,
        usize::try_from(listed.max()? * 4).ok()?,
        lanes.len() * 16,
        (records / 16).checked_mul(TILE_SCORES)?,
        records / 16 * TILE_PEAKS,
        rows,
    ];
    let fits = buffers
        .into_iter()
        .zip(needs)
        .all(|(has, needs)| has >= needs);
    let rows = u32::try_from(lanes.len()).ok()?;
    fits.then(|| {
        let launches = [
            ([tiles as u32, rows, 1], HEAD_WARPS),
            ([rows, 1, 1], SUM_WARPS),
        ];
        launches.map(|(grid, warps)| LaunchConfig {
            grid,
            block: [32, warps, 1],
            dynamic_shared_bytes: 0,
        })
    })
}

/// Score every position of a group's rows. Bind the FP8 keys, the queries `[rows,16,256]`, the lists and
/// the lanes of `nano_partial`, then the scores `[tiles,16,32]` and the peaks `[row][head][tile]` of the group. A place
/// behind a row's last position holds the lowest number, and a cache row that the row may not read one that is no number.
/// # Errors
/// Invalid PTX program.
pub fn nano_row_scores(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_row_scores")?;
    k.exact_block([32, HEAD_WARPS, 1])?;
    k.shared(PLANE, 0);
    let names = ["keys", "queries", "lists", "lanes", "scores", "peaks"];
    for name in names {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["first", "block"] {
        k.param(name, ArgKind::U32)?;
    }
    let block = k.ld_param("block")?;
    let [keys, queries, list, lanes, out, tops] = names.map(|name| k.ld_param(name));
    let [keys, queries, list, lanes, out, tops] = [keys?, queries?, list?, lanes?, out?, tops?];
    let query = k.ld_param("first")?;
    let [lane, warp, tile, column, tmp, last] = regs(&mut k, RegClass::B32);
    let [selected, cap, start, record, count, base] = regs(&mut k, RegClass::B32);
    let [tiles, head, place, limit] = regs(&mut k, RegClass::B32);
    let test = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {warp}, %tid.y;"));
    k.line(format!("mov.u32 {tile}, %ctaid.x;"));
    k.line(format!("mov.u32 {tmp}, %ctaid.y;"));
    k.line(format!("mov.u32 {base}, smem;"));
    k.line(format!("add.u32 {query}, {query}, {tmp};"));
    k.line(format!("mad.wide.u32 {lanes}, {tmp}, 16, {lanes};"));
    k.line(format!(
        "ld.global.v4.b32 {{{selected}, {cap}, {start}, {record}}}, [{lanes}];"
    ));
    // The grid is as wide as the longest row of the group.
    k.line(format!("shl.b32 {tmp}, {tile}, 5;"));
    k.line(format!("setp.ge.u32 {test}, {tmp}, {selected};"));
    k.line(format!("@{test} ret;"));
    k.line(format!("sub.u32 {count}, {selected}, {tmp};"));
    k.line(format!("min.u32 {count}, {count}, 32;"));
    k.line(format!("sub.u32 {last}, {count}, 1;"));
    k.line(format!("sub.u32 {limit}, {cap}, 1;"));
    k.line(format!("add.u32 {start}, {start}, {tmp};"));
    k.line(format!("mad.wide.u32 {list}, {start}, 4, {list};"));
    k.line(format!("brev.b32 {column}, {lane};"));
    k.line(format!("shr.u32 {column}, {column}, 27;"));
    k.line(format!("mul.lo.u32 {head}, {warp}, {WARP_HEADS};"));

    // Both warps turn the tile together: eight positions of sixteen columns a lane.
    let [quarter, columns, odd] = regs(&mut k, RegClass::B32);
    k.line(format!("shr.u32 {quarter}, {lane}, 4;"));
    k.line(format!("mad.lo.u32 {quarter}, {quarter}, 2, {warp};"));
    k.line(format!("and.b32 {columns}, {lane}, 15;"));
    k.line(format!("and.b32 {odd}, {lane}, 1;"));
    let to: [Reg; 4] = std::array::from_fn(|other| {
        let to = k.reg(RegClass::B32);
        // [lane][group][channel]
        k.line(format!("mad.lo.u32 {to}, {odd}, 256, {base};"));
        k.line(format!("xor.b32 {tmp}, {quarter}, {other};"));
        k.line(format!("mad.lo.u32 {to}, {tmp}, 64, {to};"));
        k.line(format!("shr.u32 {tmp}, {columns}, 1;"));
        k.line(format!("mad.lo.u32 {to}, {tmp}, 4, {to};"));
        to
    });
    let from = k.reg(RegClass::B64);
    k.line(format!("mad.wide.u32 {from}, {}, 16, {keys};", columns));
    let rows: [Reg; 8] = std::array::from_fn(|i| {
        let row = k.reg(RegClass::B64);
        k.line(format!("mad.lo.u32 {place}, {}, 8, {i};", quarter));
        k.line(format!("xor.b32 {place}, {place}, {};", odd));
        k.line(format!("min.u32 {place}, {place}, {last};"));
        k.line(format!("mad.wide.u32 {row}, {place}, 4, {list};"));
        k.line(format!("ld.global.u32 {place}, [{row}];"));
        k.line(format!("min.u32 {place}, {place}, {limit};"));
        cache_row(&mut k, from, place, 256, block)
    });
    k.line(format!("mad.lo.u32 {tmp}, {query}, 16, {head};"));
    k.line(format!("mad.lo.u32 {tmp}, {tmp}, 256, {column};"));
    k.line(format!("mad.wide.u32 {queries}, {tmp}, 4, {queries};"));
    let q: [[Reg; CHANNELS]; WARP_HEADS] = std::array::from_fn(|head| {
        std::array::from_fn(|i| {
            let q = k.reg(RegClass::F32);
            let at = 1024 * head + 128 * i;
            k.line(format!("ld.global.f32 {q}, [{queries}+{at}];"));
            q
        })
    });
    // Whether the lane has a position, and whether that stands in the row's prefix.
    let [absent, bad] = regs(&mut k, RegClass::Pred);
    let own = k.reg(RegClass::B64);
    k.line(format!("setp.ge.u32 {absent}, {lane}, {count};"));
    k.line(format!("mad.wide.u32 {own}, {lane}, 4, {list};"));
    k.line(format!("mov.u32 {place}, 0;"));
    k.line(format!("@!{absent} ld.global.u32 {place}, [{own}];"));
    k.line(format!("setp.ge.u32 {bad}, {place}, {cap};"));
    let codes = rows.map(|row| sixteen_codes(&mut k, "global", row, 0));
    turn(&mut k, &codes, &to, true);
    k.line("bar.sync 0;");

    let code_at = k.reg(RegClass::B32);
    k.line(format!("mad.lo.u32 {code_at}, {lane}, 256, {base};"));
    let scores = slot_scores(&mut k, &q, code_at)?;
    k.line(format!("shr.u32 {tmp}, {record}, 4;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {tile};"));
    k.line(format!("mad.lo.u32 {tmp}, {tmp}, 16, {head};"));
    k.line(format!("mad.lo.u32 {tmp}, {tmp}, 32, {lane};"));
    k.line(format!("mad.wide.u32 {out}, {tmp}, 4, {out};"));
    k.line(format!("add.u32 {tiles}, {selected}, 31;"));
    k.line(format!("shr.u32 {tiles}, {tiles}, 5;"));
    k.line(format!("mad.lo.u32 {tmp}, {head}, {tiles}, {tile};"));
    k.line(format!("add.u32 {record}, {record}, {tmp};"));
    k.line(format!("mad.wide.u32 {tops}, {record}, 4, {tops};"));
    let leads = k.reg(RegClass::Pred);
    k.line(format!("setp.eq.u32 {leads}, {lane}, 0;"));
    for (i, score) in scores.into_iter().enumerate() {
        k.line(format!("@{absent} mov.f32 {score}, {LOWEST};"));
        k.line(format!("@{bad} mov.f32 {score}, 0f7fc00000;"));
        k.line(format!("st.global.f32 [{out}+{}], {score};", 128 * i));
    }
    for distance in [16, 8, 4, 2, 1] {
        for score in scores {
            let other = k.reg(RegClass::F32);
            k.line(format!(
                "shfl.sync.bfly.b32 {other}, {score}, {distance}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("max.f32 {score}, {score}, {other};"));
        }
    }
    for score in scores {
        k.line(format!("@{leads} st.global.f32 [{tops}], {score};"));
        k.line(format!("mad.wide.u32 {tops}, {tiles}, 4, {tops};"));
    }
    k.finish()
}

/// Finish the rows whose scores [`nano_row_scores`] left. Bind the FP8 values, the lists, the lanes, the
/// scores and the peaks, the output `[rows,16,256]` and the words of the rows, which a score without a number raises.
///
/// A block owns a row and a warp four of its heads. The warps bring and turn a tile together, and ask for the next one
/// before they work on it.
/// # Errors
/// Invalid PTX program.
pub fn nano_row_sums(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_row_sums")?;
    k.exact_block([32, SUM_WARPS, 1])?;
    k.shared(2 * PLANE + SUM_WARPS * (SUM_WEIGHTS + TILE_WEIGHTS), 0);
    let names = [
        "values", "lists", "lanes", "scores", "peaks", "out", "raised",
    ];
    for name in names {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["first", "block"] {
        k.param(name, ArgKind::U32)?;
    }
    let block = k.ld_param("block")?;
    let [values, list, lanes, scores, tops, out, raised] = names.map(|name| k.ld_param(name));
    let [values, list, lanes, scores, tops, out, raised] =
        [values?, list?, lanes?, scores?, tops?, out?, raised?];
    let row = k.ld_param("first")?;
    let [lane, warp, head, tmp, base, turned] = regs(&mut k, RegClass::B32);
    let [selected, cap, start, record, tiles, left] = regs(&mut k, RegClass::B32);
    let [test, bad, more] = regs(&mut k, RegClass::Pred);
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {warp}, %tid.y;"));
    // The last row has the most tiles, so it goes first.
    k.line(format!("mov.u32 {tmp}, %nctaid.x;"));
    k.line(format!("mov.u32 {head}, %ctaid.x;"));
    k.line(format!("sub.u32 {tmp}, {tmp}, {head};"));
    k.line(format!("sub.u32 {tmp}, {tmp}, 1;"));
    k.line(format!("mov.u32 {base}, smem;"));
    k.line(format!("add.u32 {turned}, {base}, {PLANE};"));
    k.line(format!("add.u32 {row}, {row}, {tmp};"));
    k.line(format!("mad.wide.u32 {lanes}, {tmp}, 16, {lanes};"));
    k.line(format!("mad.wide.u32 {raised}, {tmp}, 4, {raised};"));
    k.line(format!(
        "ld.global.v4.b32 {{{selected}, {cap}, {start}, {record}}}, [{lanes}];"
    ));
    k.line(format!("setp.eq.u32 {test}, {selected}, 0;"));
    k.line(format!("@{test} ret;"));
    k.line(format!("add.u32 {tiles}, {selected}, 31;"));
    k.line(format!("shr.u32 {tiles}, {tiles}, 5;"));
    k.line(format!("mov.u32 {left}, {selected};"));
    k.line(format!("mul.lo.u32 {head}, {warp}, {SUM_HEADS};"));
    k.line(format!("sub.u32 {cap}, {cap}, 1;"));
    k.line(format!("brev.b32 {tmp}, {lane};"));
    k.line(format!("shr.u32 {tmp}, {tmp}, 27;"));
    k.line(format!("mad.lo.u32 {row}, {row}, 16, {head};"));
    k.line(format!("mad.lo.u32 {row}, {row}, 256, {tmp};"));
    k.line(format!("mad.wide.u32 {out}, {row}, 4, {out};"));
    // Behind both planes a warp has its position weights and its tile weights.
    let [weights_at, table] = regs(&mut k, RegClass::B32);
    k.line(format!(
        "mad.lo.u32 {weights_at}, {warp}, {}, {base};",
        SUM_WEIGHTS + TILE_WEIGHTS
    ));
    k.line(format!(
        "add.u32 {weights_at}, {weights_at}, {};",
        2 * PLANE
    ));
    k.line(format!("add.u32 {table}, {weights_at}, {SUM_WEIGHTS};"));

    // Each thread copies a quarter of the values of one position. The next tiles are asked for ahead of their turn.
    let [thread, part, copy_to, place, last] = regs(&mut k, RegClass::B32);
    k.line(format!("mad.lo.u32 {thread}, {warp}, 32, {lane};"));
    k.line(format!("mad.lo.u32 {copy_to}, {thread}, 64, {base};"));
    k.line(format!("and.b32 {part}, {thread}, 3;"));
    k.line(format!("shr.u32 {thread}, {thread}, 2;"));
    k.line(format!("mad.wide.u32 {values}, {part}, 64, {values};"));
    k.line(format!("mad.wide.u32 {list}, {start}, 4, {list};"));
    // The place in the list of the thread's position in the tile that `ahead` positions are left from.
    let ask = |k: &mut KernelBuilder, guard: &str, ahead: Reg| {
        let from = k.reg(RegClass::B64);
        k.line(format!("sub.u32 {last}, {ahead}, 1;"));
        k.line(format!("min.u32 {last}, {last}, {thread};"));
        k.line(format!("sub.u32 {last}, {last}, {ahead};"));
        k.line(format!("add.u32 {last}, {last}, {selected};"));
        k.line(format!("mad.wide.u32 {from}, {last}, 4, {list};"));
        k.line(format!("{guard}ld.global.u32 {place}, [{from}];"));
    };
    let copy = |k: &mut KernelBuilder, guard: &str| {
        let held = k.reg(RegClass::B32);
        k.line(format!("min.u32 {held}, {place}, {cap};"));
        let from = cache_row(k, values, held, 256, block);
        for at in [0, 16, 32, 48] {
            k.line(format!(
                "{guard}cp.async.cg.shared.global [{copy_to}+{at}], [{from}+{at}], 16;"
            ));
        }
        k.line("cp.async.commit_group;");
    };
    ask(&mut k, "", left);
    copy(&mut k, "");
    let ahead = k.reg(RegClass::B32);
    k.line(format!("sub.u32 {ahead}, {left}, 32;"));
    k.line(format!("setp.gt.u32 {more}, {left}, 32;"));
    ask(&mut k, &format!("@{more} "), ahead);

    k.line(format!("shr.u32 {tmp}, {record}, 4;"));
    k.line(format!("mad.lo.u32 {tmp}, {tmp}, 16, {head};"));
    k.line(format!("mad.lo.u32 {tmp}, {tmp}, 32, {lane};"));
    k.line(format!("mad.wide.u32 {scores}, {tmp}, 4, {scores};"));
    let next: [Reg; SUM_HEADS] = regs(&mut k, RegClass::F32);
    let ask_scores = |k: &mut KernelBuilder, guard: &str| {
        for (i, next) in next.iter().enumerate() {
            k.line(format!(
                "{guard}ld.global.f32 {next}, [{scores}+{}];",
                128 * i
            ));
        }
        k.line(format!("add.u64 {scores}, {scores}, {TILE_SCORES};"));
    };
    ask_scores(&mut k, "");

    k.line(format!("mad.lo.u32 {tmp}, {head}, {tiles}, {lane};"));
    k.line(format!("add.u32 {record}, {record}, {tmp};"));
    k.line(format!("mad.wide.u32 {tops}, {record}, 4, {tops};"));
    tile_weights(&mut k, tops, [lane, tiles, table]);

    // A single tile is a slice as it is, so its sums start at the zero that changes no sign.
    let zero = k.reg(RegClass::F32);
    k.line(format!("setp.eq.u32 {test}, {tiles}, 1;"));
    k.line(format!("selp.f32 {zero}, 0f80000000, 0f00000000, {test};"));
    let totals: [Reg; SUM_HEADS] = regs(&mut k, RegClass::F32);
    let folded: [[Reg; CHANNELS]; SUM_HEADS] = std::array::from_fn(|_| regs(&mut k, RegClass::F32));
    for total in totals {
        k.line(format!("mov.f32 {total}, 0f00000000;"));
    }
    for sum in folded.as_flattened() {
        k.line(format!("mov.f32 {sum}, {zero};"));
    }
    let masses: [Reg; SUM_HEADS] = regs(&mut k, RegClass::F32);
    let sums = std::array::from_fn(|_| regs(&mut k, RegClass::F32));
    // A lane turns four positions of sixteen columns, the first or the second half of those of a pair of lanes.
    let [raw, to, columns] = regs(&mut k, RegClass::B32);
    k.line(format!("shr.u32 {part}, {lane}, 4;"));
    k.line(format!("mad.lo.u32 {part}, {part}, {SUM_WARPS}, {warp};"));
    k.line(format!("and.b32 {columns}, {lane}, 15;"));
    k.line(format!("mad.lo.u32 {raw}, {part}, 1024, {base};"));
    k.line(format!("mad.lo.u32 {raw}, {columns}, 16, {raw};"));
    k.line(format!("mad.lo.u32 {to}, {part}, 32, {turned};"));
    k.line(format!("and.b32 {tmp}, {lane}, 1;"));
    k.line(format!("mad.lo.u32 {to}, {tmp}, 256, {to};"));
    k.line(format!("shr.u32 {tmp}, {columns}, 1;"));
    k.line(format!("mad.lo.u32 {to}, {tmp}, 4, {to};"));
    k.line(format!("setp.ne.u32 {bad}, {lane}, {lane};"));
    k.line(".pragma \"nounroll\";");
    k.label("next_tile")?;
    k.line("cp.async.wait_group 0;");
    k.line("bar.sync 0;");
    let codes: [[Reg; 4]; 4] =
        std::array::from_fn(|i| sixteen_codes(&mut k, "shared", raw, 256 * i));
    turn(&mut k, &codes, &[to], false);
    k.line("bar.sync 0;");
    let own = scores_of(&mut k, next, bad);
    k.line(format!("setp.gt.u32 {more}, {left}, 32;"));
    copy(&mut k, &format!("@{more} "));
    ask_scores(&mut k, &format!("@{more} "));
    k.line(format!("sub.u32 {ahead}, {left}, 64;"));
    k.line(format!("setp.gt.u32 {test}, {left}, 64;"));
    ask(&mut k, &format!("@{test} "), ahead);
    let [count, code_at, at] = regs(&mut k, RegClass::B32);
    k.line(format!("min.u32 {count}, {left}, 32;"));
    k.line(format!("mad.lo.u32 {code_at}, {lane}, 256, {turned};"));
    k.line(format!(
        "mad.lo.u32 {at}, {lane}, {}, {weights_at};",
        8 * SUM_HEADS
    ));
    let (_, weights) = position_weights(&mut k, lane, own);
    for (i, [a, b, c, d]) in weights.as_chunks::<4>().0.iter().enumerate() {
        k.line(format!(
            "st.shared.v4.f32 [{at}+{}], {{{a}, {b}, {c}, {d}}};",
            16 * i
        ));
    }
    k.line("bar.warp.sync 0xffffffff;");
    k.line(format!("mov.u32 {at}, {weights_at};"));
    weighted_sums(&mut k, [code_at, at, count], &masses, &sums)?;
    let weights: [Reg; SUM_HEADS] = regs(&mut k, RegClass::F32);
    let [a, b, c, d] = weights;
    k.line(format!(
        "ld.shared.v4.f32 {{{a}, {b}, {c}, {d}}}, [{table}];"
    ));
    k.line(format!("add.u32 {table}, {table}, 16;"));
    for (i, weight) in weights.into_iter().enumerate() {
        k.line(format!("mul.rn.f32 {0}, {0}, 0f03800000;", masses[i]));
        k.line(format!(
            "fma.rn.f32 {0}, {weight}, {1}, {0};",
            totals[i], masses[i]
        ));
        for (folded, sum) in folded[i].iter().zip(&sums[i]) {
            k.line(format!("fma.rn.f32 {folded}, {weight}, {sum}, {folded};"));
        }
    }
    k.line(format!("sub.u32 {left}, {left}, 32;"));
    k.line(format!("@{more} bra next_tile;"));

    // A finished row adds the positive zero of the last fold, whose only weight is one, and divides by its mass.
    for (i, (total, folded)) in totals.iter().zip(&folded).enumerate() {
        k.line(format!("rcp.rn.f32 {total}, {total};"));
        for (j, sum) in folded.iter().enumerate() {
            k.line(format!("add.rn.f32 {sum}, {sum}, 0f00000000;"));
            k.line(format!("mul.rn.f32 {sum}, {total}, {sum};"));
            k.line(format!(
                "st.global.f32 [{out}+{}], {sum};",
                1024 * i + 128 * j
            ));
        }
    }
    raise(&mut k, bad, raised);
    k.finish()
}

/// Leave the weight of every tile at `[tile][head]` of `table`, from the peaks at `tops`, as `fold` has it: a lane weighs
/// the tiles of its number in both runs of 32.
fn tile_weights(k: &mut KernelBuilder, tops: Reg, [lane, tiles, table]: [Reg; 3]) {
    let at = k.reg(RegClass::B32);
    let held = k.reg(RegClass::Pred);
    let weights: [[Reg; 2]; SUM_HEADS] = std::array::from_fn(|_| {
        let peaks = [0, 32].map(|run| {
            let peak = k.reg(RegClass::F32);
            k.line(format!("mov.f32 {peak}, {LOWEST};"));
            k.line(format!("add.u32 {at}, {lane}, {run};"));
            k.line(format!("setp.lt.u32 {held}, {at}, {tiles};"));
            k.line(format!(
                "@{held} ld.global.f32 {peak}, [{tops}+{}];",
                4 * run
            ));
            peak
        });
        k.line(format!("mad.wide.u32 {tops}, {tiles}, 4, {tops};"));
        let largest = k.reg(RegClass::F32);
        k.line(format!("max.f32 {largest}, {}, {};", peaks[0], peaks[1]));
        for step in [16, 8, 4, 2, 1] {
            let other = k.reg(RegClass::F32);
            k.line(format!(
                "shfl.sync.bfly.b32 {other}, {largest}, {step}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("max.f32 {largest}, {largest}, {other};"));
        }
        peaks.map(|peak| {
            let x = k.reg(RegClass::F32);
            let scale = std::f32::consts::LOG2_E.to_bits();
            k.line(format!("sub.rn.f32 {x}, {peak}, {largest};"));
            k.line(format!("mul.rn.f32 {x}, {x}, 0f{scale:08X};"));
            exp2(k, x)
        })
    });
    k.line(format!("mad.lo.u32 {at}, {lane}, 16, {table};"));
    for run in 0..2 {
        let [a, b, c, d] = weights.map(|weights| weights[run]);
        k.line(format!(
            "st.shared.v4.f32 [{at}+{}], {{{a}, {b}, {c}, {d}}};",
            512 * run
        ));
    }
}

/// The scores that a lane asked for, out of the way of the next ones. One that is no number is `bad`.
fn scores_of(k: &mut KernelBuilder, next: [Reg; SUM_HEADS], bad: Reg) -> [Reg; SUM_HEADS] {
    let finite = k.reg(RegClass::Pred);
    next.map(|next| {
        let score = k.reg(RegClass::F32);
        k.line(format!("mov.f32 {score}, {next};"));
        k.line(format!("testp.finite.f32 {finite}, {score};"));
        k.line(format!("not.pred {finite}, {finite};"));
        k.line(format!("or.pred {bad}, {bad}, {finite};"));
        score
    })
}
