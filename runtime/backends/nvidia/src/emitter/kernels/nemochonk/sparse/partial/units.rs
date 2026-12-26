// =============================================================================
// File: units.rs
// Description: The Nano sparse attention of a prompt row on the FP16 matrix units, its scores and its sums in one program.
// Example: let kernel = nano_row_attend(target)?;
// =============================================================================

//! A prompt row under the plan's coded prompt activations. A decode row and the exact plan keep the programs beside this one,
//! so the bits of a prompt row are its own in every pass, and not those of a decode row.
//!
//! **Definition.** The query is rounded to FP16. A cached E4M3 code is an FP16 value as it is. A head's score is their dot
//! product over 16, summed by the matrix unit in FP32. The positions of a row go in turns of [`TURN`]. After the scores of a
//! turn the head's best score so far may have grown: what was gathered is scaled by `2^((old - new) log2 e)`, and the share of
//! each position is that power of its own distance from the best, rounded to FP16. The unit adds the values under those shares,
//! and the mass is the sum of the shares. The answer is the sums over the mass. This is the order of `nano_attend_rows` on the
//! Apple GPU, in turns of 64 positions for its 32.
//!
//! **Work.** A block owns a row and has two warps. Each scores 32 positions of a turn for all sixteen heads, so a lane has two
//! heads and eight positions of each. The warps agree on the best scores, hand each other their shares and add half of the 256
//! columns each. No sum crosses rows.

use super::*;
use crate::emitter::kernels::nemochonk::sparse::raise;
use crate::emitter::kernels::nemochonk::{HEADS_BYTES, cache_plane_bytes, cache_row, nano_group};

/// Positions of a turn, half of them scored by each warp.
const TURN: u32 = 64;
const WARPS: u32 = 2;
/// Shared bytes of the best scores that each warp found, and of the shares, which lie as the values' product reads them.
const PEAKS: u32 = WARPS * 16 * 4;
const SHARES: u32 = WARPS * 32 * 32;

/// The launch of [`nano_row_attend`] for a group of rows, whose query and output rows start at row `first` and whose cache
/// blocks lie `block` bytes apart. Pass byte lengths in key, value, query, list, lane and output order, and the lanes of
/// `nano_partial_grid`.
#[must_use]
pub fn nano_row_attend_grid(
    lanes: &[[u32; 4]],
    [first, block]: [u32; 2],
    buffers: [usize; 6],
) -> Option<LaunchConfig> {
    nano_group(lanes, first)?;
    let widest = lanes.iter().map(|lane| lane[1]).max()? as usize;
    let listed = lanes
        .iter()
        .map(|lane| u64::from(lane[2]) + u64::from(lane[0]));
    let rows = (first as usize + lanes.len()).checked_mul(HEADS_BYTES)?;
    let plane = cache_plane_bytes(widest, 256, block as usize);
    let listed = usize::try_from(listed.max()? * 4).ok()?;
    let needs = [plane, plane, rows, listed, lanes.len() * 16, rows];
    let fits = buffers
        .into_iter()
        .zip(needs)
        .all(|(has, needs)| has >= needs);
    let rows = u32::try_from(lanes.len()).ok()?;
    fits.then_some(LaunchConfig {
        grid: [rows, 1, 1],
        block: [32, WARPS, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The scale of a code as [`Halves`] reads it.
const fn code_scale(target: Target) -> f32 {
    match target {
        Target::Sm121a => 1.,
        Target::Sm86 | Target::Sm89 => 1. / 256.,
    }
}

/// Two codes of `words` as two FP16 values, `at` their bytes in the two words. The GB10 has an instruction for them. Elsewhere
/// the sign and the seven bits below it are put where FP16 has them, which is the value by 2^-8, exact down to the smallest
/// code. No cache row holds a code that is no number.
fn halves(k: &mut KernelBuilder, words: [Reg; 2], at: [u32; 2]) -> Reg {
    let two = k.reg(RegClass::B32);
    let [a, b] = words;
    if k.target() == Target::Sm121a {
        let codes = k.reg(RegClass::B16);
        k.line(format!("prmt.b32 {two}, {a}, {b}, 0x00{}{};", at[1], at[0]));
        k.line(format!("cvt.u16.u32 {codes}, {two};"));
        k.line(format!("cvt.rn.f16x2.e4m3x2 {two}, {codes};"));
    } else {
        let sign = k.reg(RegClass::B32);
        k.line(format!("prmt.b32 {two}, {a}, {b}, 0x{}0{}0;", at[1], at[0]));
        k.line(format!("and.b32 {sign}, {two}, 0x80008000;"));
        k.line(format!("and.b32 {two}, {two}, 0x7f007f00;"));
        k.line(format!("shr.u32 {two}, {two}, 1;"));
        k.line(format!("or.b32 {two}, {two}, {sign};"));
    }
    two
}

/// Two FP32 values as two FP16 ones.
fn pack(k: &mut KernelBuilder, [low, high]: [Reg; 2]) -> Reg {
    let [a, b] = regs(k, RegClass::B16);
    let two = k.reg(RegClass::B32);
    k.line(format!("cvt.rn.f16.f32 {a}, {low};"));
    k.line(format!("cvt.rn.f16.f32 {b}, {high};"));
    k.line(format!("mov.b32 {two}, {{{a}, {b}}};"));
    two
}

/// `e^x` of an `x` that is not above zero.
fn share(k: &mut KernelBuilder, x: Reg) -> Reg {
    let y = k.reg(RegClass::F32);
    let scale = std::f32::consts::LOG2_E.to_bits();
    k.line(format!("mul.rn.f32 {y}, {x}, 0f{scale:08X};"));
    k.line(format!("ex2.approx.f32 {y}, {y};"));
    y
}

/// The largest over the four lanes that hold one head of a warp.
fn over_head(k: &mut KernelBuilder, value: Reg, op: &str) {
    for distance in [1, 2] {
        let other = k.reg(RegClass::F32);
        k.line(format!(
            "shfl.sync.bfly.b32 {other}, {value}, {distance}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("{op} {value}, {value}, {other};"));
    }
}

/// Attend with the rows of a group. Bind the FP8 keys and values, the queries `[rows,16,256]`, the lists and the lanes of
/// `nano_partial`, the output `[rows,16,256]` and the words of the rows. A score without a number, and a position that the
/// row may not read, raise the word.
/// # Errors
/// Invalid PTX program.
pub fn nano_row_attend(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_row_attend")?;
    k.exact_block([32, WARPS, 1])?;
    k.shared(PEAKS + SHARES, 0);
    let names = [
        "keys", "values", "queries", "lists", "lanes", "out", "raised",
    ];
    for name in names {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["first", "block"] {
        k.param(name, ArgKind::U32)?;
    }
    let block = k.ld_param("block")?;
    let [keys, values, queries, list, lanes, out, raised] = names.map(|name| k.ld_param(name));
    let [keys, values, queries, list, lanes, out, raised] =
        [keys?, values?, queries?, list?, lanes?, out?, raised?];
    let row = k.ld_param("first")?;
    // Two products' worth of codes, the query and the sums fill a warp's registers, so what the turns do not read is made
    // behind them.
    let [lane, warp, group, column, tmp, base] = regs(&mut k, RegClass::B32);
    let [selected, cap, start, record, last, from] = regs(&mut k, RegClass::B32);
    let [test, more, leads] = regs(&mut k, RegClass::Pred);
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {warp}, %tid.y;"));
    // The last row has the most positions, so it goes first.
    k.line(format!("mov.u32 {tmp}, %nctaid.x;"));
    k.line(format!("mov.u32 {group}, %ctaid.x;"));
    k.line(format!("sub.u32 {tmp}, {tmp}, {group};"));
    k.line(format!("sub.u32 {tmp}, {tmp}, 1;"));
    k.line(format!("mov.u32 {base}, smem;"));
    k.line(format!("add.u32 {row}, {row}, {tmp};"));
    k.line(format!("mad.wide.u32 {lanes}, {tmp}, 16, {lanes};"));
    k.line(format!(
        "ld.global.v4.b32 {{{selected}, {cap}, {start}, {record}}}, [{lanes}];"
    ));
    k.line(format!("setp.eq.u32 {test}, {selected}, 0;"));
    k.line(format!("@{test} ret;"));
    k.line(format!("sub.u32 {last}, {selected}, 1;"));
    k.line(format!("sub.u32 {cap}, {cap}, 1;"));
    k.line(format!("mad.wide.u32 {list}, {start}, 4, {list};"));
    k.line(format!("shr.u32 {group}, {lane}, 2;"));
    k.line(format!("and.b32 {column}, {lane}, 3;"));
    k.line(format!("setp.eq.u32 {leads}, {column}, 0;"));
    k.line(format!(
        "mad.wide.u32 {queries}, {row}, {HEADS_BYTES}, {queries};"
    ));

    // A lane has 64 columns of the heads `group` and `group + 8`.
    k.line(format!("mad.lo.u32 {tmp}, {group}, 4, {column};"));
    k.line(format!("mad.wide.u32 {queries}, {tmp}, 256, {queries};"));
    let q: [[Reg; 4]; 16] = std::array::from_fn(|step| {
        let [a, b] = [0, 8 * 1024].map(|head| four_floats(&mut k, queries, head + 16 * step));
        [[a[0], a[1]], [b[0], b[1]], [a[2], a[3]], [b[2], b[3]]].map(|two| pack(&mut k, two))
    });
    // Each plane's part of a row, and where the lane's positions lie in a turn.
    let value_at = k.reg(RegClass::B32);
    k.line(format!("mad.wide.u32 {keys}, {column}, 64, {keys};"));
    k.line(format!("mad.lo.u32 {value_at}, {warp}, 8, {group};"));
    k.line(format!("mad.wide.u32 {values}, {value_at}, 16, {values};"));
    // Both warps' best scores of the lane's heads, and the shares as the lane reads them.
    let [peaks, given] = regs(&mut k, RegClass::B32);
    k.line(format!("mad.lo.u32 {peaks}, {group}, 4, {base};"));
    k.line(format!("mad.lo.u32 {given}, {lane}, 32, {base};"));
    k.line(format!("add.u32 {given}, {given}, {PEAKS};"));

    // One lane of four leaves a value of the warp's head for both warps.
    let lead = |k: &mut KernelBuilder, at: usize, value: Reg| {
        let to = k.reg(RegClass::B32);
        k.line(format!("mad.lo.u32 {to}, {warp}, 64, {peaks};"));
        k.line(format!("@{leads} st.shared.f32 [{to}+{at}], {value};"));
    };

    let zero = k.reg(RegClass::F32);
    k.line(format!("mov.f32 {zero}, 0f00000000;"));
    let sums: [[Reg; 4]; 16] = std::array::from_fn(|_| regs(&mut k, RegClass::F32));
    let best: [Reg; 2] = regs(&mut k, RegClass::F32);
    let mass: [Reg; 2] = regs(&mut k, RegClass::F32);
    for value in sums.as_flattened().iter().chain(&mass) {
        k.line(format!("mov.f32 {value}, 0f00000000;"));
    }
    for best in best {
        k.line(format!("mov.f32 {best}, 0fFF800000;"));
    }
    // Stays zero as long as every score is a number, and every place one that the row may read.
    let check = k.reg(RegClass::F32);
    let bad = k.reg(RegClass::Pred);
    k.line(format!("mov.f32 {check}, 0f00000000;"));
    k.line(format!("setp.ne.u32 {bad}, {lane}, {lane};"));
    k.line(format!("mov.u32 {from}, 0;"));
    k.line(".pragma \"nounroll\";");
    k.label("next_turn")?;

    // The scores of 32 positions, eight a product.
    let codes: [[[Reg; 4]; 4]; 4] = std::array::from_fn(|eight| {
        let [at, place] = regs(&mut k, RegClass::B32);
        let to = k.reg(RegClass::B64);
        k.line(format!("mad.lo.u32 {at}, {warp}, 32, {group};"));
        k.line(format!("add.u32 {at}, {at}, {from};"));
        k.line(format!("add.u32 {at}, {at}, {};", 8 * eight));
        k.line(format!("min.u32 {at}, {at}, {last};"));
        k.line(format!("mad.wide.u32 {to}, {at}, 4, {list};"));
        k.line(format!("ld.global.u32 {place}, [{to}];"));
        k.line(format!("setp.gt.u32.or {bad}, {place}, {cap}, {bad};"));
        k.line(format!("min.u32 {place}, {place}, {cap};"));
        let row = cache_row(&mut k, keys, place, 256, block);
        std::array::from_fn(|i| sixteen_codes(&mut k, "global", row, 16 * i))
    });
    let mut scores = [[zero; 4]; 4];
    for (step, q) in q.iter().enumerate() {
        for (codes, scores) in codes.iter().zip(&mut scores) {
            let word = codes[step / 4][step % 4];
            let b = [[0, 1], [2, 3]].map(|at| halves(&mut k, [word, word], at));
            let next = regs(&mut k, RegClass::F32);
            k.mma_f16_m16n8k16_to(next, *q, b, *scores)?;
            *scores = next;
        }
    }
    // How many positions are left where the lane's two of the first product begin.
    let room: [Reg; 2] = std::array::from_fn(|side| {
        let room = k.reg(RegClass::B32);
        k.line(format!("mad.lo.u32 {room}, {warp}, 16, {column};"));
        k.line(format!("mad.lo.u32 {room}, {room}, 2, {from};"));
        k.line(format!("sub.s32 {room}, {selected}, {room};"));
        k.line(format!("sub.s32 {room}, {room}, {side};"));
        room
    });
    let scale = 1. / 16. / code_scale(target);
    let next: [Reg; 2] = regs(&mut k, RegClass::F32);
    for next in next {
        k.line(format!("mov.f32 {next}, 0fFF800000;"));
    }
    for (eight, scores) in scores.iter().enumerate() {
        for side in 0..2 {
            k.line(format!(
                "setp.le.s32 {test}, {}, {};",
                room[side],
                8 * eight
            ));
            for head in 0..2 {
                let score = scores[2 * head + side];
                k.line(format!(
                    "mul.rn.f32 {score}, {score}, 0f{:08X};",
                    f32::to_bits(scale)
                ));
                k.line(format!("fma.rn.f32 {check}, {score}, 0f00000000, {check};"));
                k.line(format!("@{test} mov.f32 {score}, 0fFF800000;"));
                k.line(format!("max.f32 {0}, {0}, {score};", next[head]));
            }
        }
    }
    for (head, next) in next.into_iter().enumerate() {
        over_head(&mut k, next, "max.f32");
        lead(&mut k, 32 * head, next);
    }
    k.line("bar.sync 0;");

    // The best score so far, and what its growth leaves of the sums.
    let grown = k.reg(RegClass::Pred);
    k.line(format!("setp.ne.u32 {grown}, {lane}, {lane};"));
    let shrink: [Reg; 2] = std::array::from_fn(|head| {
        let (best, next) = (best[head], next[head]);
        for warp in [0, 64] {
            let peak = k.reg(RegClass::F32);
            let at = warp + 32 * head;
            k.line(format!("ld.shared.f32 {peak}, [{peaks}+{at}];"));
            k.line(format!("max.f32 {next}, {next}, {peak};"));
        }
        k.line(format!("max.f32 {next}, {next}, {best};"));
        k.line(format!("setp.neu.f32.or {grown}, {next}, {best}, {grown};"));
        k.line(format!("sub.rn.f32 {best}, {best}, {next};"));
        let shrink = share(&mut k, best);
        k.line(format!("mov.f32 {best}, {next};"));
        k.line(format!("mul.rn.f32 {0}, {0}, {shrink};", mass[head]));
        shrink
    });
    // The shares lie as the product takes them: two of each head for the positions of two products of the keys.
    let shares = k.reg(RegClass::B32);
    k.line(format!("mad.lo.u32 {shares}, {warp}, 1024, {given};"));
    for (half, scores) in scores.as_chunks::<2>().0.iter().enumerate() {
        let mut words = [zero; 4];
        for (i, scores) in scores.iter().enumerate() {
            for head in 0..2 {
                let two = [0, 1].map(|side| {
                    let x = k.reg(RegClass::F32);
                    let score = scores[2 * head + side];
                    k.line(format!("sub.rn.f32 {x}, {score}, {};", best[head]));
                    share(&mut k, x)
                });
                let word = pack(&mut k, two);
                for part in parts(&mut k, word) {
                    k.line(format!("add.rn.f32 {0}, {0}, {part};", mass[head]));
                }
                words[2 * i + head] = word;
            }
        }
        let [a, b, c, d] = words;
        k.line(format!(
            "st.shared.v4.b32 [{shares}+{}], {{{a}, {b}, {c}, {d}}};",
            16 * half
        ));
    }

    // The values of all 64 positions, sixteen columns of four positions a product's lane, asked for before the shares are
    // waited for.
    let rows: [[Reg; 4]; 4] = std::array::from_fn(|sixteen| {
        let mut four = Vec::new();
        for eight in 0..2 {
            let [at, next] = regs(&mut k, RegClass::B32);
            let places: [Reg; 2] = regs(&mut k, RegClass::B32);
            let to = k.reg(RegClass::B64);
            k.line(format!("mad.lo.u32 {at}, {column}, 2, {from};"));
            k.line(format!("add.u32 {at}, {at}, {};", 16 * sixteen + 8 * eight));
            for (place, ahead) in places.into_iter().zip([0, 1]) {
                k.line(format!("add.u32 {next}, {at}, {ahead};"));
                k.line(format!("min.u32 {next}, {next}, {last};"));
                k.line(format!("mad.wide.u32 {to}, {next}, 4, {list};"));
                k.line(format!("ld.global.u32 {place}, [{to}];"));
                k.line(format!("min.u32 {place}, {place}, {cap};"));
                four.push(cache_row(&mut k, values, place, 256, block));
            }
        }
        std::array::from_fn(|i| four[i])
    });
    let codes = rows.map(|rows| rows.map(|row| sixteen_codes(&mut k, "global", row, 0)));
    k.line("bar.sync 0;");
    let weights: [[Reg; 4]; 4] = std::array::from_fn(|sixteen| {
        let at = 1024 * (sixteen / 2) + 16 * (sixteen % 2);
        sixteen_codes(&mut k, "shared", given, at)
    });
    k.line(format!("vote.sync.any.pred {grown}, {grown}, 0xffffffff;"));
    k.line(format!("@!{grown} bra gathered;"));
    for sums in &sums {
        for (side, sum) in sums.iter().enumerate() {
            k.line(format!("mul.rn.f32 {sum}, {sum}, {};", shrink[side / 2]));
        }
    }
    k.label("gathered")?;
    for (codes, weights) in codes.iter().zip(weights) {
        for (column, sums) in (0..).zip(&sums) {
            let word = |i: usize| codes[i][column / 4];
            let at = [column as u32 % 4, column as u32 % 4 + 4];
            let b = [[word(0), word(1)], [word(2), word(3)]].map(|two| halves(&mut k, two, at));
            k.mma_f16_m16n8k16_to(*sums, weights, b, *sums)?;
        }
    }
    k.line(format!("add.u32 {from}, {from}, {TURN};"));
    k.line(format!("setp.lt.u32 {more}, {from}, {selected};"));
    k.line(format!("@{more} bra next_turn;"));

    // Both warps' masses, in one order.
    for (head, mass) in mass.into_iter().enumerate() {
        over_head(&mut k, mass, "add.rn.f32");
        lead(&mut k, 32 * head, mass);
    }
    k.line("bar.sync 0;");
    for (head, mass) in mass.into_iter().enumerate() {
        let other = k.reg(RegClass::F32);
        k.line(format!("ld.shared.f32 {mass}, [{peaks}+{}];", 32 * head));
        let at = 64 + 32 * head;
        k.line(format!("ld.shared.f32 {other}, [{peaks}+{at}];"));
        k.line(format!("add.rn.f32 {mass}, {mass}, {other};"));
        k.line(format!(
            "mul.rn.f32 {mass}, {mass}, 0f{:08X};",
            f32::to_bits(code_scale(target))
        ));
        k.line(format!("rcp.rn.f32 {mass}, {mass};"));
    }
    let [index, line] = regs(&mut k, RegClass::B32);
    k.line(format!("mov.u32 {index}, %nctaid.x;"));
    k.line(format!("mov.u32 {line}, %ctaid.x;"));
    k.line(format!("sub.u32 {index}, {index}, {line};"));
    k.line(format!("sub.u32 {index}, {index}, 1;"));
    k.line(format!("mad.wide.u32 {raised}, {index}, 4, {raised};"));
    let first = k.ld_param("first")?;
    k.line(format!("add.u32 {line}, {index}, {first};"));
    k.line(format!("mad.wide.u32 {out}, {line}, {HEADS_BYTES}, {out};"));
    k.line(format!("mad.wide.u32 {out}, {group}, 1024, {out};"));
    k.line(format!("mad.wide.u32 {out}, {warp}, 512, {out};"));
    k.line(format!("mad.wide.u32 {out}, {column}, 128, {out};"));
    for (head, mass) in mass.into_iter().enumerate() {
        for side in 0..2 {
            for (quad, sums) in sums.as_chunks::<4>().0.iter().enumerate() {
                let four = sums.map(|sums| sums[2 * head + side]);
                for sum in four {
                    k.line(format!("mul.rn.f32 {sum}, {sum}, {mass};"));
                }
                let [a, b, c, d] = four;
                let at = 8 * 1024 * head + 64 * side + 16 * quad;
                k.line(format!(
                    "st.global.v4.f32 [{out}+{at}], {{{a}, {b}, {c}, {d}}};"
                ));
            }
        }
    }
    k.line(format!(
        "setp.neu.f32.or {bad}, {check}, 0f00000000, {bad};"
    ));
    raise(&mut k, bad, raised);
    k.finish()
}

/// Load four consecutive FP32 values.
fn four_floats(k: &mut KernelBuilder, from: Reg, at: usize) -> [Reg; 4] {
    let x: [Reg; 4] = regs(k, RegClass::F32);
    let [a, b, c, d] = x;
    k.line(format!(
        "ld.global.v4.f32 {{{a}, {b}, {c}, {d}}}, [{from}+{at}];"
    ));
    x
}

/// The FP32 values of two FP16 ones.
fn parts(k: &mut KernelBuilder, two: Reg) -> [Reg; 2] {
    let [a, b] = regs(k, RegClass::B16);
    k.line(format!("mov.b32 {{{a}, {b}}}, {two};"));
    [a, b].map(|half| {
        let value = k.reg(RegClass::F32);
        k.line(format!("cvt.f32.f16 {value}, {half};"));
        value
    })
}

#[cfg(test)]
mod tests;
