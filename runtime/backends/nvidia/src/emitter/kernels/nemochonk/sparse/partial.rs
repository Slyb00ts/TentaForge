// =============================================================================
// File: partial.rs
// Description: The partial sums of the Nano sparse attention for the rows of a prompt block, eight heads a warp.
// Example: let kernel = nano_partial_rows(Target::Sm121a)?;
// =============================================================================

//! `nano_partial` takes the 32 positions of a tile one after another in one warp a head, and every position waits for
//! five shuffles and two exponentials. This program has its records and marks, bit for bit, in another order of work.
//!
//! **Codes.** The heads of a row read the same positions, so a block owns one tile of one row, and its warps eight heads
//! each. The two planes of the tile are turned once into shared memory, where one word holds four positions of a column.
//!
//! **Scores.** A lane has 32 partial sums a head, one a position, that meet over the warp at distances 16, 8, 4, 2 and 1
//! of `nano_partial`'s lanes. At each distance a lane finishes half of its sums and hands the other half away. So that
//! it never has to choose which, lane `l` here is lane `reversed(l)` there, and its slot `s` holds position `s ^ l`: the
//! slot that a lane keeps at any distance is the one its partner gives, and in the end lane `l` has position `l`.
//!
//! **Weights.** The peak before and at each position is a running maximum over the lanes, exact in any order, so all 32
//! positions take their exponentials at once.
//!
//! **Sums.** They run over the positions in order, as they must: a mass and a sum round at every step.

use super::super::nano_partial_grid;
use super::regs;
use crate::emitter::kernels::elementwise::emit_exp_of_number;
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

pub mod whole;

/// Heads of one warp, and warps of one block.
const WARP_HEADS: usize = 8;
const HEAD_WARPS: u32 = 2;
/// Channels of a head that a lane holds.
const CHANNELS: usize = 8;
/// Shared bytes of one plane of a tile.
const PLANE: u32 = 32 * 256;
/// Shared bytes of the two weights of 32 positions for the heads of a warp.
const WEIGHTS: u32 = 32 * 8 * WARP_HEADS as u32;
/// The five bits of a lane in reverse.
const fn reversed(lane: u32) -> u32 {
    lane.reverse_bits() >> 27
}

/// One launch for a group of rows, with the byte lengths of [`nano_partial_grid`].
pub fn nano_partial_rows_grid(
    lanes: &[[u32; 4]],
    first: u32,
    buffers: [usize; 7],
) -> Option<LaunchConfig> {
    let mut shape = nano_partial_grid(lanes, first, false, buffers)?;
    shape.grid = [shape.grid[0], shape.grid[2], 1];
    shape.block[1] = HEAD_WARPS;
    Some(shape)
}

/// Turn part of a plane of a tile into shared memory: sixteen columns of 16 or 8 positions a lane, whose words `codes`
/// holds. The word at `[lane][group][channel]` holds four positions of the column `reversed(lane) + 32 * channel`: those
/// of the group in order, or with `slots` those of the lane's slots. `to` has the first groups that a lane may write.
fn turn(k: &mut KernelBuilder, codes: &[[Reg; 4]], to: &[Reg], slots: bool) {
    let mix = |k: &mut KernelBuilder, [a, b]: [Reg; 2], order: u32| {
        let word = k.reg(RegClass::B32);
        k.line(format!("prmt.b32 {word}, {a}, {b}, 0x{order:04X};"));
        word
    };
    let groups = codes.len() as u32 / 4;
    for (group, rows) in (0..).zip(codes.as_chunks::<4>().0) {
        for quad in 0..4 {
            // The upper half of sixteen columns belongs to lanes whose second bit is set.
            let swap = if slots && quad >= 2 { 2 } else { 0 };
            let word = |i: usize| {
                let row = rows[i ^ swap];
                row[quad]
            };
            let pairs = [[word(0), word(1)], [word(2), word(3)]];
            for (half, order) in [0x5140, 0x7362].into_iter().enumerate() {
                let two = pairs.map(|pair| mix(k, pair, order));
                for (part, order) in [0x5410, 0x7632].into_iter().enumerate() {
                    let column = mix(k, two, order);
                    let own = reversed((4 * quad + 2 * half + part) as u32);
                    let slot = if slots { own >> 2 } else { 0 };
                    let at = own * 256 + ((slot % groups) ^ group) * 32;
                    let base = to[(slot / groups) as usize];
                    k.line(format!("st.shared.b32 [{base}+{at}], {column};"));
                }
            }
        }
    }
}

/// Load sixteen consecutive codes.
fn sixteen_codes(k: &mut KernelBuilder, space: &str, from: Reg, at: usize) -> [Reg; 4] {
    let words = regs(k, RegClass::B32);
    let [a, b, c, d] = words;
    k.line(format!(
        "ld.{space}.v4.b32 {{{a}, {b}, {c}, {d}}}, [{from}+{at}];"
    ));
    words
}

/// The four codes of a word of [`turn`], under an FP32 exponent field 120 too small.
fn low_codes(k: &mut KernelBuilder, word: Reg) -> [Reg; 4] {
    std::array::from_fn(|i| {
        let code = k.reg(RegClass::B32);
        let value = k.reg(RegClass::F32);
        let from = if i < 3 {
            k.line(format!("shl.b32 {code}, {word}, {};", 24 - 8 * i));
            code
        } else {
            word
        };
        k.line(format!("shr.s32 {code}, {from}, 4;"));
        k.line(format!("and.b32 {code}, {code}, 0x87f00000;"));
        k.line(format!("mov.b32 {value}, {code};"));
        value
    })
}

/// The lowest number, which every score passes.
const LOWEST: &str = "0fFF7FFFFF";

/// Load four positions of a lane's channels.
fn load_group(k: &mut KernelBuilder, from: Reg, at: usize) -> [Reg; CHANNELS] {
    let [a, b] = [0, 16].map(|part| sixteen_codes(k, "shared", from, at + part));
    std::array::from_fn(|i| if i < 4 { a[i] } else { b[i - 4] })
}

/// The scores of a warp's heads over the turned keys of a tile, from the queries of the lane's channels. Lane `l` ends
/// with those of position `l`. `code_at` is the lane's place in the keys, and moves behind them.
fn slot_scores<const HEADS: usize>(
    k: &mut KernelBuilder,
    q: &[[Reg; CHANNELS]; HEADS],
    code_at: Reg,
) -> Result<[Reg; HEADS], EmitError> {
    let exchange = |k: &mut KernelBuilder, value: Reg, distance: u32| {
        let other = k.reg(RegClass::F32);
        k.line(format!(
            "shfl.sync.bfly.b32 {other}, {value}, {distance}, 0x1f, 0xffffffff;"
        ));
        other
    };
    // Eight slots a turn, whose sums meet at three distances until one is left.
    let turns = k.reg(RegClass::B32);
    let test = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {turns}, 4;"));
    let kept: [[Reg; 4]; HEADS] = std::array::from_fn(|_| {
        let kept = regs(k, RegClass::F32);
        for kept in kept {
            k.line(format!("mov.f32 {kept}, 0f00000000;"));
        }
        kept
    });
    k.line(".pragma \"nounroll\";");
    k.label("eight_slots")?;
    let words = [0, 32].map(|at| load_group(k, code_at, at));
    let mut sums: [[Reg; 8]; HEADS] = std::array::from_fn(|_| {
        let sums = regs(k, RegClass::F32);
        for sum in sums {
            k.line(format!("mov.f32 {sum}, 0f00000000;"));
        }
        sums
    });
    for i in 0..CHANNELS {
        let codes = words.map(|group| low_codes(k, group[i]));
        for code in codes.as_flattened() {
            k.line(format!("mul.rn.f32 {code}, {code}, 0f7b800000;"));
        }
        for (q, sums) in q.iter().zip(&sums) {
            for (code, sum) in codes.as_flattened().iter().zip(sums) {
                k.line(format!("fma.rn.f32 {sum}, {}, {code}, {sum};", q[i]));
            }
        }
    }
    for (distance, left) in [(1, 4), (2, 2), (4, 1)] {
        for sums in &mut sums {
            for i in 0..left {
                let [own, given] = [sums[2 * i], sums[2 * i + 1]];
                let other = exchange(k, given, distance);
                k.line(format!("add.rn.f32 {own}, {own}, {other};"));
                sums[i] = own;
            }
        }
    }
    for (kept, sums) in kept.iter().zip(&sums) {
        for i in 0..3 {
            k.line(format!("mov.f32 {}, {};", kept[i], kept[i + 1]));
        }
        k.line(format!("mov.f32 {}, {};", kept[3], sums[0]));
    }
    k.line(format!("add.u32 {code_at}, {code_at}, 64;"));
    k.line(format!("sub.u32 {turns}, {turns}, 1;"));
    k.line(format!("setp.ne.u32 {test}, {turns}, 0;"));
    k.line(format!("@{test} bra eight_slots;"));
    Ok(kept.map(|[a, b, c, d]| {
        for (own, given, distance) in [(a, b, 8), (c, d, 8), (a, c, 16)] {
            let other = exchange(k, given, distance);
            k.line(format!("add.rn.f32 {own}, {own}, {other};"));
        }
        k.line(format!("mul.rn.f32 {a}, {a}, 0f3d800000;"));
        a
    }))
}

/// The peak of each head up to the lane's position, and two weights a head: the position's part of a sum, by 2^120
/// larger to meet the codes, and what it leaves of the sum before it.
fn position_weights<const HEADS: usize>(
    k: &mut KernelBuilder,
    lane: Reg,
    scores: [Reg; HEADS],
) -> ([Reg; HEADS], Vec<Reg>) {
    let up = |k: &mut KernelBuilder, value: Reg, distance: u32| {
        let below = k.reg(RegClass::F32);
        k.line(format!(
            "shfl.sync.up.b32 {below}, {value}, {distance}, 0, 0xffffffff;"
        ));
        below
    };
    let leads = k.reg(RegClass::Pred);
    k.line(format!("setp.eq.u32 {leads}, {lane}, 0;"));
    let peaks = scores.map(|score| {
        let peak = k.reg(RegClass::F32);
        k.line(format!("mov.f32 {peak}, {score};"));
        peak
    });
    for distance in [1, 2, 4, 8, 16] {
        for peak in peaks {
            let below = up(k, peak, distance);
            k.line(format!("max.f32 {peak}, {peak}, {below};"));
        }
    }
    let delta = k.reg(RegClass::F32);
    let weights = scores.into_iter().zip(peaks).flat_map(|(score, peak)| {
        let before = up(k, peak, 1);
        k.line(format!("@{leads} mov.f32 {before}, {LOWEST};"));
        k.line(format!("sub.rn.f32 {delta}, {score}, {peak};"));
        let add = emit_exp_of_number(k, delta);
        k.line(format!("mul.rn.f32 {add}, {add}, 0f7b800000;"));
        k.line(format!("sub.rn.f32 {delta}, {before}, {peak};"));
        let old = emit_exp_of_number(k, delta);
        [add, old]
    });
    let weights = weights.collect();
    (peaks, weights)
}

/// Run over `count` positions of a tile in order: `sums` takes the turned values of the lane at `code_at` and `masses`
/// their weights, by 2^120 larger, from the rows of [`position_weights`] at `weights_at`. All three registers move on.
fn weighted_sums<const HEADS: usize>(
    k: &mut KernelBuilder,
    [code_at, weights_at, count]: [Reg; 3],
    masses: &[Reg; HEADS],
    sums: &[[Reg; CHANNELS]; HEADS],
) -> Result<(), EmitError> {
    let test = k.reg(RegClass::Pred);
    for sum in masses.iter().chain(sums.as_flattened()) {
        k.line(format!("mov.f32 {sum}, 0f00000000;"));
    }
    k.line(".pragma \"nounroll\";");
    k.label("four_positions")?;
    let codes = load_group(k, code_at, 0).map(|word| low_codes(k, word));
    for i in 0..4 {
        if i > 0 {
            k.line(format!("setp.eq.u32 {test}, {count}, {i};"));
            k.line(format!("@{test} bra summed;"));
        }
        let weights: Vec<Reg> = (0..2 * HEADS).map(|_| k.reg(RegClass::F32)).collect();
        for (part, [a, b, c, d]) in weights.as_chunks::<4>().0.iter().enumerate() {
            k.line(format!(
                "ld.shared.v4.f32 {{{a}, {b}, {c}, {d}}}, [{weights_at}+{}];",
                8 * HEADS * i + 16 * part
            ));
        }
        let weights = weights.as_chunks::<2>().0;
        for (([add, old], mass), sums) in weights.iter().zip(masses).zip(sums) {
            k.line(format!("fma.rn.f32 {mass}, {old}, {mass}, {add};"));
            for sum in sums {
                k.line(format!("mul.rn.f32 {sum}, {old}, {sum};"));
            }
        }
        for ([add, _], sums) in weights.iter().zip(sums) {
            for (sum, codes) in sums.iter().zip(&codes) {
                k.line(format!("fma.rn.f32 {sum}, {add}, {}, {sum};", codes[i]));
            }
        }
    }
    k.line(format!("add.u32 {code_at}, {code_at}, 32;"));
    k.line(format!(
        "add.u32 {weights_at}, {weights_at}, {};",
        32 * HEADS
    ));
    k.line(format!("sub.u32 {count}, {count}, 4;"));
    k.line(format!("setp.ne.u32 {test}, {count}, 0;"));
    k.line(format!("@{test} bra four_positions;"));
    k.label("summed")?;
    Ok(())
}

/// [`nano_partial`](super::super::nano_partial) over FP8 planes for the rows of a prompt block: its parameters, its
/// records and its marks, bit for bit. A tile that it refuses has a mass that is no number here too, and other sums.
/// # Errors
/// Invalid PTX program.
pub fn nano_partial_rows(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_partial_rows")?;
    k.exact_block([32, HEAD_WARPS, 1])?;
    k.shared(2 * PLANE + HEAD_WARPS * WEIGHTS, 0);
    let names = [
        "keys", "values", "queries", "lists", "lanes", "records", "marks",
    ];
    for name in names {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("first", ArgKind::U32)?;
    let [keys, values, queries, list, lanes, out, marks] = names.map(|name| k.ld_param(name));
    let [keys, values, queries, list, lanes, out, marks] =
        [keys?, values?, queries?, list?, lanes?, out?, marks?];
    let query = k.ld_param("first")?;
    let [lane, warp, tile, column, tmp, last] = regs(&mut k, RegClass::B32);
    let [selected, cap, start, record, count, base] = regs(&mut k, RegClass::B32);
    let [test, bad] = regs(&mut k, RegClass::Pred);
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
    k.line(format!("add.u32 {start}, {start}, {tmp};"));
    k.line(format!("mad.wide.u32 {list}, {start}, 4, {list};"));
    k.line(format!("brev.b32 {column}, {lane};"));
    k.line(format!("shr.u32 {column}, {column}, 27;"));

    // Warp 0 turns the keys and warp 1 the values.
    let [half, group, odd, place] = regs(&mut k, RegClass::B32);
    let limit = k.reg(RegClass::B32);
    k.line(format!("shr.u32 {half}, {lane}, 4;"));
    k.line(format!("and.b32 {group}, {lane}, 15;"));
    k.line(format!("and.b32 {odd}, {lane}, 1;"));
    k.line(format!("sub.u32 {limit}, {cap}, 1;"));
    let to: [Reg; 2] = std::array::from_fn(|other| {
        let to = k.reg(RegClass::B32);
        // [lane][group][channel]: the lowest bit of the lane, the half of the groups and the channel.
        k.line(format!("mad.lo.u32 {to}, {warp}, {PLANE}, {base};"));
        k.line(format!("mad.lo.u32 {to}, {odd}, 256, {to};"));
        k.line(format!("xor.b32 {tmp}, {half}, {other};"));
        k.line(format!("mad.lo.u32 {to}, {tmp}, 128, {to};"));
        k.line(format!("shr.u32 {tmp}, {group}, 1;"));
        k.line(format!("mad.lo.u32 {to}, {tmp}, 4, {to};"));
        to
    });
    k.line(format!("setp.ne.u32 {test}, {warp}, 0;"));
    for (plane, slots) in [(keys, true), (values, false)] {
        if !slots {
            k.label("turn_values")?;
        } else {
            k.line(format!("@{test} bra turn_values;"));
        }
        let from = k.reg(RegClass::B64);
        k.line(format!("mad.wide.u32 {from}, {group}, 16, {plane};"));
        let rows: [Reg; 16] = std::array::from_fn(|i| {
            let row = k.reg(RegClass::B64);
            k.line(format!("mad.lo.u32 {place}, {half}, 16, {i};"));
            if slots {
                k.line(format!("xor.b32 {place}, {place}, {odd};"));
            }
            k.line(format!("min.u32 {place}, {place}, {last};"));
            k.line(format!("mad.wide.u32 {row}, {place}, 4, {list};"));
            k.line(format!("ld.global.u32 {place}, [{row}];"));
            k.line(format!("min.u32 {place}, {place}, {limit};"));
            k.line(format!("mad.wide.u32 {row}, {place}, 256, {from};"));
            row
        });
        let codes = rows.map(|row| sixteen_codes(&mut k, "global", row, 0));
        turn(&mut k, &codes, &to, slots);
        if slots {
            k.line("bra turned;");
        }
    }
    k.label("turned")?;
    k.line("bar.sync 0;");

    // The first record of the warp's heads.
    let [tiles, head] = regs(&mut k, RegClass::B32);
    k.line(format!("mul.lo.u32 {head}, {warp}, {WARP_HEADS};"));
    k.line(format!("add.u32 {tiles}, {selected}, 31;"));
    k.line(format!("shr.u32 {tiles}, {tiles}, 5;"));
    k.line(format!("mad.lo.u32 {tmp}, {head}, {tiles}, {tile};"));
    k.line(format!("add.u32 {record}, {record}, {tmp};"));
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
    let code_at = k.reg(RegClass::B32);
    k.line(format!("mad.lo.u32 {code_at}, {lane}, 256, {base};"));
    let scores = slot_scores(&mut k, &q, code_at)?;

    // The lane's position stands in the cache, or the lane has none and no part in the peaks.
    let [absent, finite] = regs(&mut k, RegClass::Pred);
    let own = k.reg(RegClass::B64);
    k.line(format!("setp.ge.u32 {absent}, {lane}, {count};"));
    k.line(format!("mad.wide.u32 {own}, {lane}, 4, {list};"));
    k.line(format!("mov.u32 {tmp}, 0;"));
    k.line(format!("@!{absent} ld.global.u32 {tmp}, [{own}];"));
    k.line(format!("setp.ge.u32 {bad}, {tmp}, {cap};"));
    for score in scores {
        k.line(format!("testp.finite.f32 {finite}, {score};"));
        k.line(format!("@{absent} mov.f32 {score}, {LOWEST};"));
        k.line(format!("not.pred {finite}, {finite};"));
        k.line(format!("@{absent} setp.ne.u32 {finite}, {lane}, {lane};"));
        k.line(format!("or.pred {bad}, {bad}, {finite};"));
    }
    k.line(format!("vote.sync.any.pred {bad}, {bad}, 0xffffffff;"));
    // A sum's part of a position, by 2^120 larger to meet the codes, and what it leaves of the sum before it.
    let weights_at = k.reg(RegClass::B32);
    k.line(format!(
        "mad.lo.u32 {weights_at}, {warp}, {WEIGHTS}, {base};"
    ));
    let own_weights = k.reg(RegClass::B32);
    k.line(format!(
        "mad.lo.u32 {own_weights}, {lane}, 64, {weights_at};"
    ));
    let (peaks, weights) = position_weights(&mut k, lane, scores);
    for (i, [a, b, c, d]) in weights.as_chunks::<4>().0.iter().enumerate() {
        k.line(format!(
            "st.shared.v4.f32 [{own_weights}+{}], {{{a}, {b}, {c}, {d}}};",
            2 * PLANE as usize + 16 * i
        ));
    }
    k.line("bar.warp.sync 0xffffffff;");

    let masses: [Reg; WARP_HEADS] = regs(&mut k, RegClass::F32);
    let sums = std::array::from_fn(|_| regs(&mut k, RegClass::F32));
    k.line(format!("mad.lo.u32 {code_at}, {lane}, 256, {base};"));
    k.line(format!("add.u32 {code_at}, {code_at}, {PLANE};"));
    k.line(format!(
        "add.u32 {weights_at}, {weights_at}, {};",
        2 * PLANE
    ));
    weighted_sums(&mut k, [code_at, weights_at, count], &masses, &sums)?;

    // The last lane has seen every position.
    let ends = k.reg(RegClass::Pred);
    k.line(format!("setp.eq.u32 {ends}, {lane}, 31;"));
    k.line(format!("mad.wide.u32 {marks}, {record}, 8, {marks};"));
    k.line(format!("mad.wide.u32 {out}, {record}, 1024, {out};"));
    k.line(format!("mad.wide.u32 {out}, {column}, 4, {out};"));
    for ((sums, mass), peak) in sums.iter().zip(masses).zip(peaks) {
        for (i, sum) in sums.iter().enumerate() {
            k.line(format!("st.global.f32 [{out}+{}], {sum};", 128 * i));
        }
        k.line(format!("mul.rn.f32 {mass}, {mass}, 0f03800000;"));
        k.line(format!("@{bad} mov.f32 {mass}, 0f7fc00000;"));
        k.line(format!(
            "@{ends} st.global.v2.f32 [{marks}], {{{peak}, {mass}}};"
        ));
        k.line(format!("mad.wide.u32 {marks}, {tiles}, 8, {marks};"));
        k.line(format!("mad.wide.u32 {out}, {tiles}, 1024, {out};"));
    }
    k.finish()
}

#[cfg(test)]
mod tests;
