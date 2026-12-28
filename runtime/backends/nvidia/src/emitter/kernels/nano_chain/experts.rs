// =============================================================================
// File: experts.rs
// Description: The jobs of a Nano chain that score the experts, choose a row's ten and add what they answered.
// Example: route(k, &frame)?; pick(k, &frame)?; weigh(k, &frame)?;
// =============================================================================

use super::super::elementwise::emit_exp;
use super::*;

pub(super) const EXPERTS: u32 = 512;
/// The columns that a lane asks for at once, in pairs.
const AHEAD: usize = 8;

/// `1 / (1 + exp(-x))`.
pub(super) fn sigmoid(k: &mut KernelBuilder, x: Reg) -> Reg {
    let turned = k.reg(RegClass::F32);
    put!(k, "neg.f32 {turned}, {x};");
    let power = emit_exp(k, turned);
    put!(k, "add.rn.f32 {power}, {power}, 0f3f800000;");
    put!(k, "div.rn.f32 {power}, 0f3f800000, {power};");
    power
}

/// The products of two experts' router rows, a warp each, with up to [`BATCH`] rows, not yet divided by the rows' root mean
/// square.
///
/// `A`: the first expert's BF16 row, the first of the pass's rows of numbers and its scores for the first expert. `N`: the
/// first row.
pub(super) fn route(k: &mut KernelBuilder, at: &Frame) -> Result<(), EmitError> {
    const STEPS: usize = WIDTH as usize / 64 / AHEAD;
    let [weights, numbers, scores] = [0, 1, 2].map(|i| at.address(k, field::A[i]));
    let first = at.number(k, field::N[0]);
    let has: [Reg; BATCH] = std::array::from_fn(|i| inside(k, at, first, i));
    let own = place(k, weights, at.warp, 2 * WIDTH as usize);
    let own = place(k, own, at.lane, 4);
    let from = place(k, numbers, at.lane, 8);
    let sums: [Reg; BATCH] = regs(k, RegClass::F32);
    for sum in sums {
        put!(k, "mov.f32 {sum}, 0f00000000;");
    }
    let left = k.reg(RegClass::B32);
    let more = k.reg(RegClass::Pred);
    let words: [Reg; AHEAD] = regs(k, RegClass::B32);
    let values: [[[Reg; 2]; BATCH]; AHEAD] =
        std::array::from_fn(|_| std::array::from_fn(|_| regs(k, RegClass::F32)));
    for value in values.as_flattened().as_flattened() {
        put!(k, "mov.f32 {value}, 0f00000000;");
    }
    put!(k, "mov.u32 {left}, {STEPS};");
    k.label("route_next")?;
    for (i, (word, values)) in words.iter().zip(&values).enumerate() {
        put!(k, "ld.global.b32 {word}, [{own}+{}];", 128 * i);
        for (row, [a, b]) in values.iter().enumerate() {
            put!(
                k,
                "@{} ld.global.v2.f32 {{{a}, {b}}}, [{from}+{}];",
                has[row],
                row * 4 * WIDTH as usize + 256 * i
            );
        }
    }
    for (word, values) in words.iter().zip(&values) {
        let [low, high] = regs(k, RegClass::B32);
        let [a, b] = regs(k, RegClass::F32);
        put!(k, "shl.b32 {low}, {word}, 16;");
        put!(k, "and.b32 {high}, {word}, 0xffff0000;");
        put!(k, "mov.b32 {a}, {low};");
        put!(k, "mov.b32 {b}, {high};");
        for (sum, [x, y]) in sums.iter().zip(values) {
            put!(k, "fma.rn.f32 {sum}, {a}, {x}, {sum};");
            put!(k, "fma.rn.f32 {sum}, {b}, {y}, {sum};");
        }
    }
    put!(k, "add.u64 {own}, {own}, {};", 128 * AHEAD);
    put!(k, "add.u64 {from}, {from}, {};", 256 * AHEAD);
    put!(k, "sub.u32 {left}, {left}, 1;");
    put!(k, "setp.ne.u32 {more}, {left}, 0;");
    put!(k, "@{more} bra.uni route_next;");
    let to = place(k, scores, at.warp, 4);
    let leads = k.reg(RegClass::Pred);
    put!(k, "setp.eq.u32 {leads}, {}, 0;", at.lane);
    for (row, sum) in sums.into_iter().enumerate() {
        warp_sum(k, sum);
        let own = k.reg(RegClass::Pred);
        put!(k, "and.pred {own}, {leads}, {};", has[row]);
        put!(
            k,
            "@{own} st.global.f32 [{to}+{}], {sum};",
            row * 4 * EXPERTS as usize
        );
    }
    Ok(())
}

/// Choose the ten experts of a row, the lower one of equals first, and weigh them. The first warp does it. Where one of the scores is
/// no number, no weight is one.
///
/// `A`: the row's scores, its energies, the biases and the row's record. `N`: the row.
pub(super) fn pick(k: &mut KernelBuilder, at: &Frame) -> Result<(), EmitError> {
    const OWN: usize = EXPERTS as usize / 32;
    let [scores, energies, biases, record] = [0, 1, 2, 3].map(|i| at.address(k, field::A[i]));
    let row = at.number(k, field::N[0]);
    let rows = at.rows;
    let test = k.reg(RegClass::Pred);
    put!(k, "setp.ge.u32 {test}, {row}, {rows};");
    put!(k, "setp.ne.or.u32 {test}, {}, 0, {test};", at.warp);
    put!(k, "@{test} bra.uni over;");
    let energies = super::energies(k, at, energies);
    let scores = place(k, scores, at.lane, 4);
    let biases = place(k, biases, at.lane, 4);
    let chances: [Reg; OWN] = regs(k, RegClass::F32);
    let keys: [Reg; OWN] = regs(k, RegClass::F32);
    for i in 0..OWN {
        put!(k, "ld.global.f32 {}, [{scores}+{}];", chances[i], 128 * i);
        put!(k, "ld.global.f32 {}, [{biases}+{}];", keys[i], 128 * i);
    }
    let turn = factor(k, energies);
    for i in 0..OWN {
        put!(k, "mul.rn.f32 {0}, {0}, {turn};", chances[i]);
        let chance = sigmoid(k, chances[i]);
        // a score without a number has a chance without one
        put!(k, "mul.rn.f32 {0}, {0}, 0f00000000;", chances[i]);
        put!(k, "add.rn.f32 {0}, {chance}, {0};", chances[i]);
        put!(k, "add.rn.f32 {0}, {0}, {1};", keys[i], chances[i]);
    }
    let picked: [[Reg; 2]; PICKS] = std::array::from_fn(|_| {
        let id = k.reg(RegClass::B32);
        [id, k.reg(RegClass::F32)]
    });
    let total = k.reg(RegClass::F32);
    put!(k, "mov.f32 {total}, 0f00000000;");
    // One without a number is greater than nothing, so the choice passes it over. The row has no number for it all the same.
    let [none, own] = regs(k, RegClass::Pred);
    put!(k, "setp.nan.f32 {none}, {}, {};", keys[0], keys[0]);
    for key in &keys[1..] {
        put!(k, "setp.nan.f32 {own}, {key}, {key};");
        put!(k, "or.pred {none}, {none}, {own};");
    }
    put!(k, "vote.sync.any.pred {none}, {none}, 0xffffffff;");
    for (turn, [id, chance]) in picked.into_iter().enumerate() {
        let [best, other, held] = regs(k, RegClass::F32);
        let theirs = k.reg(RegClass::B32);
        let [above, equal] = regs(k, RegClass::Pred);
        put!(k, "mov.f32 {best}, 0fff800000;");
        put!(k, "mov.u32 {id}, {};", EXPERTS - 1);
        for (i, key) in keys.iter().enumerate() {
            put!(k, "setp.gt.f32 {above}, {key}, {best};");
            put!(k, "selp.f32 {best}, {key}, {best}, {above};");
            put!(k, "@{above} add.u32 {id}, {}, {};", at.lane, 32 * i);
        }
        for distance in [1, 2, 4, 8, 16] {
            for (to, from) in [(other, best), (theirs, id)] {
                put!(
                    k,
                    "shfl.sync.bfly.b32 {to}, {from}, {distance}, 0x1f, 0xffffffff;"
                );
            }
            put!(k, "setp.lt.u32 {equal}, {theirs}, {id};");
            put!(k, "setp.eq.and.f32 {equal}, {other}, {best}, {equal};");
            put!(k, "setp.gt.or.f32 {above}, {other}, {best}, {equal};");
            put!(k, "selp.f32 {best}, {other}, {best}, {above};");
            put!(k, "selp.b32 {id}, {theirs}, {id}, {above};");
        }
        // the lane that has the expert tells its chance and takes it out
        put!(k, "mov.f32 {held}, 0f00000000;");
        for i in 0..OWN {
            put!(k, "add.u32 {theirs}, {}, {};", at.lane, 32 * i);
            put!(k, "setp.eq.u32 {equal}, {theirs}, {id};");
            put!(k, "selp.f32 {held}, {}, {held}, {equal};", chances[i]);
            put!(k, "selp.f32 {0}, 0fff800000, {0}, {equal};", keys[i]);
        }
        put!(k, "and.b32 {theirs}, {id}, 31;");
        put!(
            k,
            "shfl.sync.idx.b32 {chance}, {held}, {theirs}, 0x1f, 0xffffffff;"
        );
        put!(k, "add.rn.f32 {total}, {total}, {chance};");
        put!(k, "setp.eq.u32 {equal}, {}, {turn};", at.lane);
        let to = place(k, record, at.lane, 4);
        put!(k, "@{equal} st.global.u32 [{to}], {id};");
    }
    put!(k, "@{none} mov.f32 {total}, 0f7fc00000;");
    put!(
        k,
        "max.NaN.f32 {total}, {total}, 0f{:08X};",
        bits(6.103_515_6e-5)
    );
    put!(k, "div.rn.f32 {total}, 0f{:08X}, {total};", bits(3.16));
    for (turn, [_, chance]) in picked.into_iter().enumerate() {
        let own = k.reg(RegClass::Pred);
        put!(k, "mul.rn.f32 {chance}, {chance}, {total};");
        put!(k, "setp.eq.u32 {own}, {}, {turn};", at.lane);
        put!(
            k,
            "@{own} st.global.f32 [{record}+{}], {chance};",
            4 * (PICKS + turn)
        );
    }
    Ok(())
}

/// The sum of a row's experts, each by its weight, for every rank.
///
/// `A`: the first expert's answer, the row's record, where the sum goes in a card's work and the part that it belongs to. `N`:
/// the row, the bytes between two experts' answers, the counter of the part's jobs and how many they are.
pub(super) fn weigh(k: &mut KernelBuilder, at: &Frame) -> Result<(), EmitError> {
    const HELD: usize = 768 / (4 * THREADS as usize);
    let [answers, record, out, part] = [0, 1, 2, 3].map(|i| at.address(k, field::A[i]));
    let [row, answer_step, counter, jobs] = [0, 1, 2, 3].map(|i| at.number(k, field::N[i]));
    let rows = at.rows;
    let test = k.reg(RegClass::Pred);
    put!(k, "setp.ge.u32 {test}, {row}, {rows};");
    put!(k, "@{test} bra.uni weighed;");
    let from = place(k, answers, at.thread, 16);
    let far = k.reg(RegClass::B64);
    put!(k, "cvt.u64.u32 {far}, {answer_step};");
    let sums: [[Reg; 4]; HELD] = std::array::from_fn(|_| regs(k, RegClass::F32));
    for sum in sums.as_flattened() {
        put!(k, "mov.f32 {sum}, 0f00000000;");
    }
    let held: [[[Reg; 4]; HELD]; PICKS] =
        std::array::from_fn(|_| std::array::from_fn(|_| regs(k, RegClass::F32)));
    let weights: [Reg; PICKS] = regs(k, RegClass::F32);
    for (i, (held, weight)) in held.iter().zip(weights).enumerate() {
        put!(k, "ld.global.f32 {weight}, [{record}+{}];", 4 * (PICKS + i));
        if i > 0 {
            put!(k, "add.u64 {from}, {from}, {far};");
        }
        for (t, [a, b, c, d]) in held.iter().enumerate() {
            put!(
                k,
                "ld.global.v4.f32 {{{a}, {b}, {c}, {d}}}, [{from}+{}];",
                16 * THREADS as usize * t
            );
        }
    }
    for (held, weight) in held.iter().zip(weights) {
        for (sum, value) in sums.as_flattened().iter().zip(held.as_flattened()) {
            put!(k, "fma.rn.f32 {sum}, {weight}, {value}, {sum};");
        }
    }
    let area = k.reg(RegClass::B64);
    put!(k, "add.u64 {area}, {}, {out};", at.area);
    let to = place(k, area, at.thread, 16);
    for (t, [a, b, c, d]) in sums.iter().enumerate() {
        put!(
            k,
            "st.global.v4.f32 [{to}+{}], {{{a}, {b}, {c}, {d}}};",
            16 * THREADS as usize * t
        );
    }
    k.label("weighed")?;
    send(k, at, part, 768 * 4 / LINE, [counter, jobs], "weigh")
}
