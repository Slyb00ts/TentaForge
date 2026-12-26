// =============================================================================
// File: partial.rs
// Description: How the Nano sparse attention takes a tile of positions for several heads of a row in one warp.
// Example: let scores = slot_scores(&mut k, &queries, codes)?;
// =============================================================================

//! `nano_partial` takes the 32 positions of a tile one after another in one warp a head, and every position waits for
//! five shuffles and two exponentials. The programs of [`whole`] have its bits in another order of work.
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

use super::regs;
use crate::emitter::kernels::elementwise::emit_exp_of_number;
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

pub mod units;
pub mod whole;

/// Heads of one warp, and warps of one block.
const WARP_HEADS: usize = 8;
const HEAD_WARPS: u32 = 2;
/// Channels of a head that a lane holds.
const CHANNELS: usize = 8;
/// Shared bytes of one plane of a tile.
const PLANE: u32 = 32 * 256;
/// The five bits of a lane in reverse.
const fn reversed(lane: u32) -> u32 {
    lane.reverse_bits() >> 27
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

#[cfg(test)]
mod tests;
