// =============================================================================
// File: heads.rs
// Description: The job of a Nano chain that runs a head of the recurrence over the rows of a seat.
// Example: head(k, &frame)?;
// =============================================================================

//! A thread has a value channel of the head's state and eleven of its 704 mixed inputs. The three corrections of a row
//! follow each other in the definition: here the state is multiplied by the query and the three keys at once, and what each
//! correction changes for the ones behind it comes from the products of the keys with each other. So the state is read once,
//! and written once with all three in it.

use super::super::elementwise::{emit_exp, emit_ln};
use super::experts::sigmoid;
use super::*;

/// The inputs of a head: the query, three keys and three values.
const INPUTS: usize = 128 + 3 * 128 + 3 * 64;
/// Those of a thread: two of the query and of each key, then one of each value.
const OWN: usize = INPUTS / THREADS as usize;
/// The bytes of a head's constants: four taps an input, 64 gains, then the bias and the decay of its rate.
pub const CONSTANTS: usize = 16 * INPUTS + 4 * 64 + 16;
/// The bytes of a head's record: its state by key channel, then the three inputs before the next, the last first.
pub const STATE: usize = 4 * 128 * 64;
pub const HEAD: usize = STATE + 3 * 4 * INPUTS;
/// Where the keys lie in the block's memory, behind what the warps tell each other.
const KEYS: u32 = 128;
pub(super) const SHARED: u32 = KEYS + 16 * 128;

/// Run a head over the rows of a run.
///
/// `A`: the first piece of the first row's products, the energies of the rows, the head's constants, the place of the head in a
/// seat's record, and the codes and scales of its first tile. `N`: the run, the bytes between two pieces and between two rows,
/// where the products of the head begin in a row: the query, the first key, the bytes to the next key, the first value, the
/// bytes to the next, the gate and the rate, behind which the three corrections' rates follow 24 apart; then the bytes
/// between two groups of codes, and in the place of the flags' stride those between two groups of scales.
pub(super) fn head(k: &mut KernelBuilder, at: &Frame) -> Result<(), EmitError> {
    let [raw, energies, constants, part, codes, scales] = field::A.map(|own| at.address(k, own));
    let n: [Reg; 12] = std::array::from_fn(|i| at.number(k, field::N[i]));
    let [
        run,
        piece_step,
        row_step,
        query,
        key,
        key_step,
        value,
        value_step,
        gate,
        rate,
        codes_step,
        scales_step,
    ] = n;
    let [test, leads] = regs(k, RegClass::Pred);
    let own = place(k, at.header, run, RUN);
    let [first, count] = regs(k, RegClass::B32);
    let [from, to] = regs(k, RegClass::B64);
    put!(k, "ld.global.v2.u32 {{{first}, {count}}}, [{own}];");
    put!(k, "ld.global.u64 {from}, [{own}+{}];", run::FROM);
    put!(k, "setp.eq.u32 {test}, {count}, 0;");
    put!(k, "@{test} bra.uni over;");
    put!(k, "add.u64 {from}, {from}, {part};");
    put!(k, "setp.eq.u32 {leads}, {}, 0;", at.lane);
    let taps = place(k, constants, at.thread, 16);
    let more = place(k, constants, at.thread, 4);
    let gain = k.reg(RegClass::F32);
    put!(k, "ld.global.f32 {gain}, [{more}+{}];", 16 * INPUTS);
    let [bias, decay] = regs(k, RegClass::F32);
    put!(
        k,
        "ld.global.v2.f32 {{{bias}, {decay}}}, [{constants}+{}];",
        16 * INPUTS + 256
    );
    let row = k.reg(RegClass::B32);
    put!(k, "mov.u32 {row}, {first};");
    put!(k, "add.u32 {count}, {count}, {first};");

    k.label("head_row")?;
    let line = place(k, at.header, row, ROW);
    put!(
        k,
        "ld.global.u64 {to}, [{line}+{}];",
        MOST_ROWS * RUN + row::RECORD
    );
    put!(k, "add.u64 {to}, {to}, {part};");
    // the inputs before the row: read again for each one, since the loops over the state need the registers
    let past: [[Reg; OWN]; 3] = std::array::from_fn(|_| regs(k, RegClass::F32));
    let history = place(k, from, at.thread, 4);
    for (lag, past) in past.iter().enumerate() {
        for (m, value) in past.iter().enumerate() {
            put!(
                k,
                "ld.global.f32 {value}, [{history}+{}];",
                STATE + 4 * (lag * INPUTS + 64 * m)
            );
        }
    }
    let rows_energy = place(k, energies, row, 4 * TILES as usize);
    let rows_energy = super::energies(k, at, rows_energy);
    let line = step(k, raw, row, row_step);
    // Every load of the row goes out before the first sum: a head is one block, and a load that waits for another costs it
    // most of a microsecond.
    let offsets: Vec<Reg> = (0..OWN + 5)
        .map(|m| {
            let offset = k.reg(RegClass::B32);
            match m {
                0 | 1 => put!(k, "add.u32 {offset}, {query}, {};", 256 * m),
                2..8 => {
                    put!(k, "mul.lo.u32 {offset}, {key_step}, {};", (m - 2) / 2);
                    put!(k, "add.u32 {offset}, {offset}, {key};");
                    put!(k, "add.u32 {offset}, {offset}, {};", 256 * (m % 2))
                }
                8..OWN => {
                    put!(k, "mul.lo.u32 {offset}, {value_step}, {};", m - 8);
                    put!(k, "add.u32 {offset}, {offset}, {value};")
                }
                OWN => put!(k, "mov.u32 {offset}, {gate};"),
                _ => put!(k, "add.u32 {offset}, {rate}, {};", 96 * (m - OWN - 1)),
            };
            if m <= OWN {
                put!(k, "mad.lo.u32 {offset}, {}, 4, {offset};", at.thread);
            }
            offset
        })
        .collect();
    let starts = piece_lines(k, line, piece_step);
    let pieces: Vec<[Reg; PIECES]> = offsets
        .iter()
        .map(|&offset| {
            starts.map(|start| {
                let from = place(k, start, offset, 1);
                let value = k.reg(RegClass::F32);
                put!(k, "ld.global.f32 {value}, [{from}];");
                value
            })
        })
        .collect();
    let turn = factor(k, rows_energy);
    let mut inputs: Vec<Reg> = pieces
        .iter()
        .map(|&value| {
            let sum = pieces_sum(k, value);
            put!(k, "mul.rn.f32 {sum}, {sum}, {turn};");
            sum
        })
        .collect();
    let rates = inputs.split_off(OWN + 1);
    let gated = inputs.remove(OWN);
    // the taps come behind the pieces: with both at once a unit has room for one block less
    let tap: [[Reg; 4]; OWN] = std::array::from_fn(|_| regs(k, RegClass::F32));
    for (m, [a, b, c, d]) in tap.iter().enumerate() {
        put!(
            k,
            "ld.global.v4.f32 {{{a}, {b}, {c}, {d}}}, [{taps}+{}];",
            16 * 64 * m
        );
    }
    let mixed: Vec<Reg> = inputs
        .iter()
        .zip(&tap)
        .enumerate()
        .map(|(m, (&input, tap))| {
            let sum = k.reg(RegClass::F32);
            put!(k, "mul.rn.f32 {sum}, {}, {input};", tap[3]);
            for (lag, past) in past.iter().enumerate() {
                put!(k, "fma.rn.f32 {sum}, {}, {}, {sum};", tap[2 - lag], past[m]);
            }
            let open = sigmoid(k, sum);
            put!(k, "mul.rn.f32 {sum}, {sum}, {open};");
            sum
        })
        .collect();
    // the row's inputs become the last ones
    for (m, &input) in inputs.iter().enumerate() {
        put!(k, "mov.f32 {}, {};", past[2][m], past[1][m]);
        put!(k, "mov.f32 {}, {};", past[1][m], past[0][m]);
        put!(k, "mov.f32 {}, {input};", past[0][m]);
    }
    let onward = place(k, to, at.thread, 4);
    for (lag, past) in past.iter().enumerate() {
        for (m, value) in past.iter().enumerate() {
            put!(
                k,
                "st.global.f32 [{onward}+{}], {value};",
                STATE + 4 * (lag * INPUTS + 64 * m)
            );
        }
    }
    let shared = k.reg(RegClass::B32);
    put!(k, "mov.u32 {shared}, smem;");
    let mine = k.reg(RegClass::B32);
    put!(k, "mad.lo.u32 {mine}, {}, 16, {shared};", at.thread);
    for half in 0..2 {
        let [q, a, b, c] = [0, 2, 4, 6].map(|m| mixed[m + half]);
        put!(
            k,
            "st.shared.v4.f32 [{mine}+{}], {{{q}, {a}, {b}, {c}}};",
            KEYS as usize + 1024 * half
        );
    }

    // The products of the query and the keys with each other: their squares first, then the pairs.
    let pairs = [
        (0, 0),
        (1, 1),
        (2, 2),
        (3, 3),
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 2),
        (1, 3),
        (2, 3),
    ];
    let grams: Vec<Reg> = pairs
        .iter()
        .map(|&(a, b)| {
            let sum = k.reg(RegClass::F32);
            put!(k, "mul.rn.f32 {sum}, {}, {};", mixed[2 * a], mixed[2 * b]);
            put!(
                k,
                "fma.rn.f32 {sum}, {}, {}, {sum};",
                mixed[2 * a + 1],
                mixed[2 * b + 1]
            );
            warp_sum(k, sum);
            sum
        })
        .collect();
    // the block meets here, so the keys are there for all
    let others = other_warp(k, at, &grams);
    for (sum, other) in grams.iter().zip(others) {
        put!(k, "add.rn.f32 {sum}, {sum}, {other};");
    }
    let lengths: Vec<Reg> = grams
        .iter()
        .take(4)
        .map(|sum| {
            let turned = k.reg(RegClass::F32);
            put!(k, "add.rn.f32 {turned}, {sum}, 0f{:08X};", bits(1e-6));
            put!(k, "sqrt.rn.f32 {turned}, {turned};");
            put!(k, "div.rn.f32 {turned}, 0f3f800000, {turned};");
            turned
        })
        .collect();
    for (sum, &(a, b)) in grams.iter().zip(&pairs).skip(4) {
        put!(k, "mul.rn.f32 {sum}, {sum}, {};", lengths[a]);
        put!(k, "mul.rn.f32 {sum}, {sum}, {};", lengths[b]);
    }
    let between = |a: usize, b: usize| {
        let at = pairs.iter().position(|&pair| pair == (a, b));
        at.map_or(grams[0], |at| grams[at])
    };

    // what is left of the state, and the rates of the corrections
    let kept = {
        let [z, size, log, soft] = regs(k, RegClass::F32);
        put!(k, "add.rn.f32 {z}, {}, {bias};", rates[0]);
        put!(k, "abs.f32 {size}, {z};");
        put!(k, "neg.f32 {size}, {size};");
        let small = emit_exp(k, size);
        put!(k, "add.rn.f32 {small}, {small}, 0f3f800000;");
        let more = emit_ln(k, small);
        put!(k, "max.NaN.f32 {soft}, {z}, 0f00000000;");
        put!(k, "add.rn.f32 {soft}, {soft}, {more};");
        put!(k, "mul.rn.f32 {log}, {decay}, {soft};");
        emit_exp(k, log)
    };
    let rates: Vec<Reg> = rates[1..].iter().map(|&rate| sigmoid(k, rate)).collect();

    // the state by the query and the keys
    let dots: [Reg; 4] = regs(k, RegClass::F32);
    for dot in dots {
        put!(k, "mov.f32 {dot}, 0f00000000;");
    }
    let column = place(k, from, at.thread, 4);
    let next = place(k, to, at.thread, 4);
    let i = k.reg(RegClass::B32);
    let [place_at, state_at, state_to] = [
        k.reg(RegClass::B32),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    ];
    // half of a channel's state at once, since the block waits for every read
    const STEP: usize = 64;
    let state: [Reg; STEP] = regs(k, RegClass::F32);
    let bring = |k: &mut KernelBuilder| {
        for (j, state) in state.iter().enumerate() {
            put!(k, "ld.global.f32 {state}, [{state_at}+{}];", 256 * j);
        }
    };
    let keys: [Reg; 4] = regs(k, RegClass::F32);
    let key_of = |k: &mut KernelBuilder, j: usize| {
        let [a, b, c, d] = keys;
        put!(
            k,
            "ld.shared.v4.f32 {{{a}, {b}, {c}, {d}}}, [{place_at}+{}];",
            KEYS as usize + 16 * j
        );
    };
    put!(k, "mov.u32 {i}, 0;");
    put!(k, "mov.u32 {place_at}, {shared};");
    put!(k, "mov.b64 {state_at}, {column};");
    k.label("head_reads")?;
    bring(k);
    for (j, state) in state.iter().enumerate() {
        key_of(k, j);
        for (dot, key) in dots.iter().zip(&keys) {
            put!(k, "fma.rn.f32 {dot}, {state}, {key}, {dot};");
        }
    }
    put!(k, "add.u32 {i}, {i}, {STEP};");
    put!(k, "add.u32 {place_at}, {place_at}, {};", 16 * STEP);
    put!(k, "add.u64 {state_at}, {state_at}, {};", 256 * STEP);
    put!(k, "setp.lt.u32 {test}, {i}, 128;");
    put!(k, "@{test} bra.uni head_reads;");
    for (dot, length) in dots.iter().zip(&lengths) {
        put!(k, "mul.rn.f32 {dot}, {dot}, {length};");
        put!(k, "mul.rn.f32 {dot}, {dot}, {kept};");
    }
    let changes: Vec<Reg> = {
        let mut changes: Vec<Reg> = Vec::with_capacity(3);
        for r in 0..3 {
            let [seen, change] = regs(k, RegClass::F32);
            put!(k, "mov.f32 {seen}, {};", dots[r + 1]);
            for (before, change) in changes.iter().enumerate() {
                put!(
                    k,
                    "fma.rn.f32 {seen}, {change}, {}, {seen};",
                    between(before + 1, r + 1)
                );
            }
            put!(k, "sub.rn.f32 {change}, {}, {seen};", mixed[8 + r]);
            put!(k, "mul.rn.f32 {change}, {change}, {};", rates[r]);
            changes.push(change);
        }
        changes
    };
    let answer = dots[0];
    for (r, change) in changes.iter().enumerate() {
        put!(
            k,
            "fma.rn.f32 {answer}, {change}, {}, {answer};",
            between(0, r + 1)
        );
    }
    for (change, length) in changes.iter().zip(&lengths[1..]) {
        put!(k, "mul.rn.f32 {change}, {change}, {length};");
    }
    put!(k, "mov.u32 {i}, 0;");
    put!(k, "mov.u32 {place_at}, {shared};");
    put!(k, "mov.b64 {state_at}, {column};");
    put!(k, "mov.b64 {state_to}, {next};");
    k.label("head_writes")?;
    bring(k);
    for (j, state) in state.iter().enumerate() {
        key_of(k, j);
        put!(k, "mul.rn.f32 {state}, {state}, {kept};");
        for (change, key) in changes.iter().zip(&keys[1..]) {
            put!(k, "fma.rn.f32 {state}, {change}, {key}, {state};");
        }
        put!(k, "st.global.f32 [{state_to}+{}], {state};", 256 * j);
    }
    put!(k, "add.u32 {i}, {i}, {STEP};");
    put!(k, "add.u32 {place_at}, {place_at}, {};", 16 * STEP);
    put!(k, "add.u64 {state_at}, {state_at}, {};", 256 * STEP);
    put!(k, "add.u64 {state_to}, {state_to}, {};", 256 * STEP);
    put!(k, "setp.lt.u32 {test}, {i}, 128;");
    put!(k, "@{test} bra.uni head_writes;");

    // the answer behind its gate, normed and rounded: a tile a warp
    put!(
        k,
        "mul.rn.f32 {answer}, {answer}, 0f{:08X};",
        bits(1. / (8. * std::f32::consts::SQRT_2))
    );
    let open = sigmoid(k, gated);
    put!(k, "mul.rn.f32 {open}, {open}, {gated};");
    put!(k, "mul.rn.f32 {answer}, {answer}, {open};");
    let energy = k.reg(RegClass::F32);
    put!(k, "mul.rn.f32 {energy}, {answer}, {answer};");
    warp_sum(k, energy);
    let other = other_warp(k, at, &[energy]);
    put!(k, "add.rn.f32 {energy}, {energy}, {};", other[0]);
    put!(
        k,
        "mul.rn.f32 {energy}, {energy}, 0f{:08X};",
        bits(1. / 64.)
    );
    put!(k, "add.rn.f32 {energy}, {energy}, 0f{:08X};", bits(1e-5));
    put!(k, "sqrt.rn.f32 {energy}, {energy};");
    put!(k, "div.rn.f32 {energy}, {gain}, {energy};");
    put!(k, "mul.rn.f32 {answer}, {answer}, {energy};");
    let most = k.reg(RegClass::F32);
    put!(k, "abs.f32 {most}, {answer};");
    warp_most(k, most);
    let rounding = Rounding::of(k, most);
    let [group, line_of] = regs(k, RegClass::B32);
    put!(k, "shr.u32 {group}, {row}, 3;");
    put!(k, "and.b32 {line_of}, {row}, 7;");
    let own = step(k, codes, group, codes_step);
    let own = place(k, own, at.warp, TILE_CODES);
    let own = place(k, own, line_of, CELL as usize);
    let own = cell(k, own, at.lane);
    let two = rounding.codes(k, answer);
    store_codes(k, "", two, own);
    let own = step(k, scales, group, scales_step);
    let own = place(k, own, at.warp, TILE_SCALES);
    let own = place(k, own, line_of, 4);
    put!(k, "@{leads} st.global.f32 [{own}], {};", rounding.scale);

    // the next row stands on what this one left
    put!(k, "mov.b64 {from}, {to};");
    put!(k, "add.u32 {row}, {row}, 1;");
    k.line("bar.sync 0;");
    put!(k, "setp.lt.u32 {test}, {row}, {count};");
    put!(k, "@{test} bra.uni head_row;");
    Ok(())
}
