// =============================================================================
// File: select.rs
// Description: The jobs of a Nano chain that find the positions which a row of a sparse layer attends to, where it sees more than it may.
// Example: ask(k, &frame)?; scan(k, &frame)?; mark(k, &frame)?; settle(k, &frame)?; list(k, &frame)?;
// =============================================================================

//! A row that sees more than [`SEEN`] positions attends to as many with the best scores: a larger score comes first, then the
//! earlier position, and both zeros are one. The host's definition is `tenta_tensor_parallel::nemochonk::selected_positions`.
//!
//! **How the last score that a row takes is found.** A score's bits, turned so that they order as whole numbers, are its key.
//! Every key is counted in one of [`BINS`] bins, a hundred and twenty-eight for each doubling
//! of the score on either side of zero: the weights of a row's queries may all be negative, and so are its scores then. The bins from the top down say in which of them the last score lies, and only its keys are looked at one by
//! one ([`settle`]). Where they are more than a block holds, the block reads all scores again, digit by digit: slow, and exact.
//!
//! **The cards of a group score the positions that they keep** ([`scan`]) and tell each other the scores ([`tell`]), a slice behind
//! another. Then every card finds the same positions, and lays those of its own slices apart ([`deal`]).
//!
//! **The list is in the order of the positions**, whoever writes it: each of [`SHARES`] shares of the positions knows how many
//! the ones before it take.

use super::super::kv_e4m3::emit_e4m3_decode_fast;
use super::sparse::{Line, TO_INDEX, slice_count};
use super::*;

/// The most positions that a row attends to.
pub const SEEN: usize = 2048;
/// The queries of a row, each with a weight, and the channels of one.
const QUERIES: usize = 4;
const INDEX: usize = 128;
/// The shares of the positions in [`mark`] and [`list`], a warp each.
pub const SHARES: usize = 64;
/// The scores that a warp of them asks for at once.
const ASKED: usize = 16;

/// The bins of the keys: those of the scores below zero, one for zero, then those of the scores above it.
const BINS: usize = 4096;
/// The bin of zero. A score is as many bins away as its size says, one at least and [`FAR`] at most, where the bins are open.
const MIDDLE: u32 = 2047;
const FAR: u32 = 2046;
/// The bits of a key below its bin, and the bits of the least score that has a bin of its own, 2^-8.
const BELOW: u32 = 16;
const LEAST: u32 = 119 << 7;
/// The key of zero.
const ZERO: u32 = 1 << 31;

/// What the jobs know of a row's choice: the weights of its queries, whether a score was no number, the keys in the last bin,
/// the bin and the last key.
const WEIGHTS: usize = 0;
pub(super) const BAD: usize = 16;
const COUNT: usize = 20;
const BIN: usize = 24;
const LAST: usize = 32;
/// By share: how many keys lie above the last bin, then where its part of the list begins and how many of the last key it takes.
const ABOVE: usize = 256;
const STARTS: usize = ABOVE + 4 * SHARES;
const COUNTS: usize = STARTS + 8 * SHARES;
/// The keys of the last bin with their positions, as many as a block holds.
const HELD: usize = 512;
const KEYS: usize = COUNTS + 4 * BINS;
/// The positions that the row attends to.
pub(super) const LIST: usize = KEYS + 8 * HELD;
/// The same positions, slice behind slice, and where a slice's begin with how many they are.
pub(super) const SLICED: usize = LIST + 4 * SEEN;
pub(super) const OF_SLICE: usize = SLICED + 4 * SEEN;
/// The bytes of a row's choice.
pub const CHOICE: usize = OF_SLICE + 8 * PARTS;

/// The block's memory of [`settle`]: what the warps tell each other, what one thread tells all, a count for each value of a
/// digit, two for each share, and the held keys with their positions.
const TOLD: usize = 128;
const DIGITS: usize = 192;
const OWNERS: usize = DIGITS + 4 * 64;
const HOLDS: usize = OWNERS + 8 * SHARES;
pub(super) const SHARED: u32 = (HOLDS + 8 * HELD) as u32;
const _: () = assert!(SHARES == THREADS as usize && BINS.is_multiple_of(8 * SHARES));

/// `score` as a key. Adding zero leaves one zero.
fn key_of(k: &mut KernelBuilder, score: Reg) -> Reg {
    let [key, sign] = regs(k, RegClass::B32);
    let own = k.reg(RegClass::F32);
    put!(k, "add.rn.f32 {own}, {score}, 0f00000000;");
    put!(k, "mov.b32 {key}, {own};");
    put!(k, "shr.s32 {sign}, {key}, 31;");
    put!(k, "or.b32 {sign}, {sign}, {ZERO};");
    put!(k, "xor.b32 {key}, {key}, {sign};");
    key
}

/// The bin of a key.
fn bin_of(k: &mut KernelBuilder, key: Reg) -> Reg {
    let [bin, size] = regs(k, RegClass::B32);
    let test = k.reg(RegClass::Pred);
    // the keys below zero are the larger the nearer they are to it
    put!(k, "setp.lt.u32 {test}, {key}, {ZERO};");
    put!(k, "not.b32 {size}, {key};");
    put!(k, "selp.b32 {size}, {size}, {key}, {test};");
    put!(k, "bfe.u32 {size}, {size}, {BELOW}, {};", 31 - BELOW);
    put!(k, "max.u32 {size}, {size}, {};", LEAST - 1);
    put!(k, "sub.u32 {size}, {size}, {};", LEAST - 2);
    put!(k, "min.u32 {size}, {size}, {FAR};");
    put!(k, "add.u32 {bin}, {size}, {MIDDLE};");
    put!(k, "sub.u32 {size}, {MIDDLE}, {size};");
    put!(k, "selp.b32 {bin}, {size}, {bin}, {test};");
    put!(k, "setp.eq.u32 {test}, {key}, {ZERO};");
    put!(k, "selp.b32 {bin}, {MIDDLE}, {bin}, {test};");
    bin
}

/// The sum of the threads' counts before the thread, and of all of the block.
fn counts_before(k: &mut KernelBuilder, at: &Frame, count: Reg) -> [Reg; 2] {
    let [before, all, other] = regs(k, RegClass::B32);
    let test = k.reg(RegClass::Pred);
    put!(k, "mov.u32 {before}, {count};");
    for distance in [1, 2, 4, 8, 16] {
        put!(
            k,
            "shfl.sync.up.b32 {other}, {before}, {distance}, 0, 0xffffffff;"
        );
        put!(k, "setp.ge.u32 {test}, {}, {distance};", at.lane);
        put!(k, "@{test} add.u32 {before}, {before}, {other};");
    }
    put!(
        k,
        "shfl.sync.idx.b32 {all}, {before}, 31, 0x1f, 0xffffffff;"
    );
    put!(k, "sub.u32 {before}, {before}, {count};");
    let told = k.reg(RegClass::F32);
    put!(k, "mov.b32 {told}, {all};");
    let theirs = other_warp(k, at, &[told]);
    put!(k, "mov.b32 {other}, {};", theirs[0]);
    put!(k, "add.u32 {all}, {all}, {other};");
    put!(k, "setp.eq.u32 {test}, {}, 1;", at.warp);
    put!(k, "@{test} add.u32 {before}, {before}, {other};");
    [before, all]
}

/// The thread where `found` holds tells the block two words.
fn tells_block(k: &mut KernelBuilder, found: Reg, words: [Reg; 2]) {
    let base = k.reg(RegClass::B32);
    let [a, b] = words;
    put!(k, "mov.u32 {base}, smem;");
    put!(
        k,
        "@{found} st.shared.v2.u32 [{base}+{TOLD}], {{{a}, {b}}};"
    );
    k.line("bar.sync 0;");
    put!(k, "ld.shared.v2.u32 {{{a}, {b}}}, [{base}+{TOLD}];");
    k.line("bar.sync 0;");
}

/// End the job unless `row` is one of the pass's and sees more than [`SEEN`] positions. The answer is its cache and how many
/// it sees.
fn sees(k: &mut KernelBuilder, at: &Frame, row: Reg) -> (Line, Reg) {
    let test = k.reg(RegClass::Pred);
    let visible = k.reg(RegClass::B32);
    put!(k, "setp.ge.u32 {test}, {row}, {};", at.rows);
    put!(k, "@{test} bra.uni over;");
    let line = Line::of(k, at, row);
    put!(k, "add.u32 {visible}, {}, 1;", line.position);
    put!(k, "setp.le.u32 {test}, {visible}, {SEEN};");
    put!(k, "@{test} bra.uni over;");
    (line, visible)
}

/// Where a row's scores of a slice lie, from where those of all rows begin.
fn scores_of(k: &mut KernelBuilder, at: &Frame, row: Reg, scores: Reg) -> Reg {
    let before = k.reg(RegClass::B32);
    let own = place(k, at.header, row, ROW);
    let far = MOST_ROWS * RUN + row::SCORES;
    put!(k, "ld.global.u32 {before}, [{own}+{far}];");
    place(k, scores, before, LINE)
}

/// The positions that every slice takes in one turn of all of them.
const TURN: usize = PARTS * BLOCK_POSITIONS;

/// The turns of the slices that each of `shares` shares of `visible` positions has.
fn turns_of(k: &mut KernelBuilder, visible: Reg, shares: impl std::fmt::Display) -> Reg {
    let each = k.reg(RegClass::B32);
    put!(k, "add.u32 {each}, {visible}, {};", TURN - 1);
    put!(k, "shr.u32 {each}, {each}, {};", TURN.trailing_zeros());
    put!(k, "add.u32 {each}, {each}, {shares};");
    put!(k, "sub.u32 {each}, {each}, 1;");
    put!(k, "div.u32 {each}, {each}, {shares};");
    each
}

/// Where the score of `position` lies: a slice's scores stand behind one another, `apart` bytes from the next slice's.
fn score_at(k: &mut KernelBuilder, scores: Reg, position: Reg, apart: Reg) -> Reg {
    let [slice, inside, turn] = regs(k, RegClass::B32);
    let bits = BLOCK_POSITIONS.trailing_zeros();
    put!(
        k,
        "bfe.u32 {slice}, {position}, {bits}, {};",
        PARTS.trailing_zeros()
    );
    put!(k, "and.b32 {inside}, {position}, {};", BLOCK_POSITIONS - 1);
    put!(k, "shr.u32 {turn}, {position}, {};", TURN.trailing_zeros());
    put!(
        k,
        "mad.lo.u32 {inside}, {turn}, {BLOCK_POSITIONS}, {inside};"
    );
    let line = step(k, scores, slice, apart);
    place(k, line, inside, 4)
}

/// Norm a row for the queries of the selection, round it to codes, and weigh its queries.
///
/// `A`: the row's numbers, its energies, the norm's gains and biases with the four rows of the weights behind them, the row's
/// choice, and its codes with their scales. `N`: the row.
pub(super) fn ask(k: &mut KernelBuilder, at: &Frame) -> Result<(), EmitError> {
    const OWN: usize = TILES as usize / 2;
    const STEP: usize = 12;
    let [numbers, energies, constants, choice, codes, scales] =
        field::A.map(|own| at.address(k, own));
    let row = at.number(k, field::N[0]);
    sees(k, at, row);
    let leads = k.reg(RegClass::Pred);
    put!(k, "setp.eq.u32 {leads}, {}, 0;", at.lane);
    let energies = super::energies(k, at, energies);
    let from = place(k, numbers, at.thread, 4);
    let values: [Reg; OWN] = regs(k, RegClass::F32);
    for (t, value) in values.iter().enumerate() {
        put!(k, "ld.global.f32 {value}, [{from}+{}];", 256 * t);
    }
    let turn = factor(k, energies);
    let [mean, spread] = regs(k, RegClass::F32);
    let share = bits(1. / WIDTH as f32);
    // the mean over the row, then what its values are away from it
    let whole = |k: &mut KernelBuilder, sum: Reg| {
        warp_sum(k, sum);
        let other = other_warp(k, at, &[sum]);
        put!(k, "add.rn.f32 {sum}, {sum}, {};", other[0]);
    };
    put!(k, "mov.f32 {mean}, 0f00000000;");
    for value in values {
        put!(k, "mul.rn.f32 {value}, {value}, {turn};");
        put!(k, "add.rn.f32 {mean}, {mean}, {value};");
    }
    whole(k, mean);
    put!(k, "mul.rn.f32 {mean}, {mean}, 0f{share:08X};");
    put!(k, "mov.f32 {spread}, 0f00000000;");
    for value in values {
        let away = k.reg(RegClass::F32);
        put!(k, "sub.rn.f32 {away}, {value}, {mean};");
        put!(k, "fma.rn.f32 {spread}, {away}, {away}, {spread};");
    }
    whole(k, spread);
    put!(k, "mul.rn.f32 {spread}, {spread}, 0f{share:08X};");
    put!(k, "add.rn.f32 {spread}, {spread}, 0f{:08X};", bits(1e-6));
    put!(k, "sqrt.rn.f32 {spread}, {spread};");
    put!(k, "div.rn.f32 {spread}, 0f3f800000, {spread};");

    let own = place(k, constants, at.thread, 4);
    let to = place(k, codes, at.warp, TILE_CODES);
    let to = cell(k, to, at.lane);
    let scale_at = place(k, scales, at.warp, TILE_SCALES);
    let weights: [Reg; QUERIES] = regs(k, RegClass::F32);
    for weight in weights {
        put!(k, "mov.f32 {weight}, 0f00000000;");
    }
    const PLANE: usize = 4 * WIDTH as usize;
    for (part, values) in values.chunks(STEP).enumerate() {
        let first = part * STEP;
        let held: Vec<[Reg; 2 + QUERIES]> = values.iter().map(|_| regs(k, RegClass::F32)).collect();
        for (t, held) in held.iter().enumerate() {
            for (plane, held) in held.iter().enumerate() {
                let far = plane * PLANE + 256 * (first + t);
                put!(k, "ld.global.f32 {held}, [{own}+{far}];");
            }
        }
        for (t, (&value, held)) in values.iter().zip(&held).enumerate() {
            let [gain, bias, wide @ ..] = held;
            for (weight, wide) in weights.iter().zip(wide) {
                put!(k, "fma.rn.f32 {weight}, {value}, {wide}, {weight};");
            }
            put!(k, "sub.rn.f32 {value}, {value}, {mean};");
            put!(k, "mul.rn.f32 {value}, {value}, {spread};");
            put!(k, "fma.rn.f32 {value}, {value}, {gain}, {bias};");
            let most = k.reg(RegClass::F32);
            put!(k, "abs.f32 {most}, {value};");
            warp_most(k, most);
            let rounding = Rounding::of(k, most);
            let two = rounding.codes(k, value);
            let own = k.reg(RegClass::B64);
            put!(k, "add.u64 {own}, {to}, {};", 2 * TILE_CODES * (first + t));
            store_codes(k, "", two, own);
            put!(
                k,
                "@{leads} st.global.f32 [{scale_at}+{}], {};",
                2 * TILE_SCALES * (first + t),
                rounding.scale
            );
        }
    }
    for weight in weights {
        warp_sum(k, weight);
    }
    let others = other_warp(k, at, &weights);
    for (weight, other) in weights.iter().zip(others) {
        put!(k, "add.rn.f32 {weight}, {weight}, {other};");
        // a dot is divided by the root of the queries' channels
        let root = bits(((QUERIES * INDEX) as f32).sqrt().recip());
        put!(k, "mul.rn.f32 {weight}, {weight}, 0f{root:08X};");
    }
    let first = k.reg(RegClass::Pred);
    put!(k, "setp.eq.u32 {first}, {}, 0;", at.thread);
    let [a, b, c, d] = weights;
    put!(
        k,
        "@{first} st.global.v4.f32 [{choice}+{WEIGHTS}], {{{a}, {b}, {c}, {d}}};"
    );
    Ok(())
}

/// Score a share of the positions of a slice.
///
/// `A`: the row's queries, its choice, the rows' scores of the slice and the place of the layer in a block of the cache. `N`: the row, the
/// bytes between two pieces, the share, how many there are, the bytes of a block, the slice and the bits of a position below its
/// block's number.
///
/// A warp has the 128 channels of one position after another, four a lane. The four dots of a position are summed in halves:
/// the lanes of a quarter end up with one dot, weigh it, and all lanes add the four.
pub(super) fn scan(k: &mut KernelBuilder, at: &Frame) -> Result<(), EmitError> {
    let [queries, choice, scores, part] = [0, 1, 2, 3].map(|i| at.address(k, field::A[i]));
    let n: [Reg; 7] = std::array::from_fn(|i| at.number(k, field::N[i]));
    let [
        row,
        piece_step,
        share,
        shares,
        block_step,
        slice,
        bits_of_block,
    ] = n;
    let (line, visible) = sees(k, at, row);
    let scores = scores_of(k, at, row, scores);
    let each = turns_of(k, visible, shares);
    let [block, end, quarter, tmp, position] = regs(k, RegClass::B32);
    let [test, high, second] = regs(k, RegClass::Pred);
    // the share's pieces by their number in the slice, every other one a warp's
    put!(k, "mul.lo.u32 {block}, {share}, {each};");
    put!(k, "add.u32 {end}, {block}, {each};");
    put!(k, "add.u32 {block}, {block}, {};", at.warp);
    let first_of = |k: &mut KernelBuilder| {
        put!(k, "mad.lo.u32 {position}, {block}, {PARTS}, {slice};");
        put!(
            k,
            "shl.b32 {position}, {position}, {};",
            BLOCK_POSITIONS.trailing_zeros()
        );
    };
    first_of(k);
    put!(k, "setp.ge.u32 {test}, {position}, {visible};");
    put!(k, "@{test} bra.uni scanned;");

    let own = place(k, queries, at.lane, 16);
    let lines = piece_lines(k, own, piece_step);
    let held: [[[Reg; 4]; PIECES]; QUERIES] =
        std::array::from_fn(|_| std::array::from_fn(|_| regs(k, RegClass::F32)));
    for (query, pieces) in held.iter().enumerate() {
        for (from, [a, b, c, d]) in lines.iter().zip(pieces) {
            put!(
                k,
                "ld.global.v4.f32 {{{a}, {b}, {c}, {d}}}, [{from}+{}];",
                4 * INDEX * query
            );
        }
    }
    put!(k, "shr.u32 {quarter}, {}, 3;", at.lane);
    let weight = k.reg(RegClass::F32);
    let from = place(k, choice, quarter, 4);
    put!(k, "ld.global.f32 {weight}, [{from}+{WEIGHTS}];");
    let queries: [[Reg; 4]; QUERIES] = std::array::from_fn(|query| {
        std::array::from_fn(|i| pieces_sum(k, std::array::from_fn(|piece| held[query][piece][i])))
    });
    put!(k, "setp.ge.u32 {high}, {}, 16;", at.lane);
    put!(k, "and.b32 {tmp}, {}, 8;", at.lane);
    put!(k, "setp.ne.u32 {second}, {tmp}, 0;");
    let score = k.reg(RegClass::F32);

    k.label("scan_next")?;
    put!(k, "setp.ge.u32 {test}, {block}, {end};");
    put!(k, "@{test} bra.uni scanned;");
    first_of(k);
    put!(k, "setp.ge.u32 {test}, {position}, {visible};");
    put!(k, "@{test} bra.uni scanned;");
    let words: [Reg; BLOCK_POSITIONS] = regs(k, RegClass::B32);
    {
        let [id, index] = regs(k, RegClass::B32);
        put!(k, "shr.u32 {index}, {position}, {bits_of_block};");
        let from = place(k, line.blocks, index, 4);
        put!(k, "ld.global.u32 {id}, [{from}];");
        let from = step(k, line.cache, id, block_step);
        put!(k, "add.u64 {from}, {from}, {part};");
        let from = place(k, from, at.lane, 4);
        for (i, word) in words.iter().enumerate() {
            put!(
                k,
                "ld.global.b32 {word}, [{from}+{}];",
                TO_INDEX + INDEX * i
            );
        }
    }
    let other_of = |k: &mut KernelBuilder, value: Reg, distance: u32| {
        let other = k.reg(RegClass::F32);
        put!(
            k,
            "shfl.sync.bfly.b32 {other}, {value}, {distance}, 0x1f, 0xffffffff;"
        );
        other
    };
    // the half of the lanes where `upper` holds goes on with the second sum, the other with the first
    let halve = |k: &mut KernelBuilder, [first, last]: [Reg; 2], upper: Reg, distance: u32| {
        let [kept, given] = regs(k, RegClass::F32);
        put!(k, "selp.f32 {kept}, {last}, {first}, {upper};");
        put!(k, "selp.f32 {given}, {first}, {last}, {upper};");
        let other = other_of(k, given, distance);
        put!(k, "add.rn.f32 {kept}, {kept}, {other};");
        kept
    };
    for (i, word) in words.into_iter().enumerate() {
        let keys: [Reg; 4] = std::array::from_fn(|byte| {
            let code = k.reg(RegClass::B32);
            let value = k.reg(RegClass::F32);
            put!(k, "shr.u32 {code}, {word}, {};", 8 * byte);
            emit_e4m3_decode_fast(k, value, code);
            value
        });
        let dots: [Reg; QUERIES] = std::array::from_fn(|query| {
            let sum = k.reg(RegClass::F32);
            put!(k, "mul.rn.f32 {sum}, {}, {};", queries[query][0], keys[0]);
            for i in 1..4 {
                put!(
                    k,
                    "fma.rn.f32 {sum}, {}, {}, {sum};",
                    queries[query][i],
                    keys[i]
                );
            }
            sum
        });
        let [a, b, c, d] = dots;
        let pair = [halve(k, [a, c], high, 16), halve(k, [b, d], high, 16)];
        let dot = halve(k, pair, second, 8);
        for distance in [4, 2, 1] {
            let other = other_of(k, dot, distance);
            put!(k, "add.rn.f32 {dot}, {dot}, {other};");
        }
        // a dot without a number stays none
        put!(k, "max.NaN.f32 {dot}, {dot}, 0f00000000;");
        put!(k, "mul.rn.f32 {dot}, {dot}, {weight};");
        for distance in [8, 16] {
            let other = other_of(k, dot, distance);
            put!(k, "add.rn.f32 {dot}, {dot}, {other};");
        }
        put!(k, "setp.eq.u32 {test}, {}, {i};", at.lane);
        put!(k, "selp.f32 {score}, {dot}, {score}, {test};");
    }
    // the first sixteen lanes have a position each
    put!(k, "add.u32 {position}, {position}, {};", at.lane);
    put!(k, "setp.lt.u32 {test}, {position}, {visible};");
    put!(
        k,
        "setp.lt.and.u32 {test}, {}, {BLOCK_POSITIONS}, {test};",
        at.lane
    );
    let to = place(k, scores, block, 4 * BLOCK_POSITIONS);
    let to = place(k, to, at.lane, 4);
    put!(k, "@{test} st.global.f32 [{to}], {score};");
    put!(k, "add.u32 {block}, {block}, 2;");
    k.line("bra.uni scan_next;");
    k.label("scanned")?;
    Ok(())
}

/// The first position of the warp's share and the first behind it.
struct Share {
    first: Reg,
    end: Reg,
    /// Which of [`SHARES`] it is.
    own: Reg,
}

impl Share {
    fn of(k: &mut KernelBuilder, at: &Frame, pair: Reg, visible: Reg) -> Self {
        let each = turns_of(k, visible, SHARES);
        let [first, end, own] = regs(k, RegClass::B32);
        let bits = TURN.trailing_zeros();
        put!(k, "mad.lo.u32 {own}, {pair}, 2, {};", at.warp);
        put!(k, "shl.b32 {each}, {each}, {bits};");
        put!(k, "mul.lo.u32 {first}, {own}, {each};");
        put!(k, "add.u32 {end}, {first}, {each};");
        put!(k, "min.u32 {end}, {end}, {visible};");
        Self { first, end, own }
    }

    /// Walk the share's positions, [`ASKED`] scores a lane at a time, in their order: `body` sees the key, the position and
    /// whether there is one.
    fn walk(
        &self,
        k: &mut KernelBuilder,
        at: &Frame,
        [scores, apart]: [Reg; 2],
        name: &str,
        mut body: impl FnMut(&mut KernelBuilder, Reg, Reg, Reg),
    ) -> Result<(), EmitError> {
        let position = k.reg(RegClass::B32);
        let done = k.reg(RegClass::Pred);
        // a lane reads the same place of a piece in two slices by turns
        let two = k.reg(RegClass::B32);
        put!(k, "shl.b32 {two}, {apart}, 1;");
        let near = score_at(k, scores, at.lane, apart);
        put!(k, "mov.u32 {position}, {};", self.first);
        k.label(&format!("{name}_next"))?;
        put!(k, "setp.ge.u32 {done}, {position}, {};", self.end);
        put!(k, "@{done} bra.uni {name}_done;");
        let near = place(k, near, position, 4 / PARTS);
        let from = [near, place(k, near, two, 1)];
        let held: [(Reg, Reg, Reg); ASKED] = std::array::from_fn(|i| {
            let own = k.reg(RegClass::B32);
            let there = k.reg(RegClass::Pred);
            let score = k.reg(RegClass::F32);
            put!(k, "add.u32 {own}, {position}, {};", 32 * i);
            put!(k, "add.u32 {own}, {own}, {};", at.lane);
            put!(k, "setp.lt.u32 {there}, {own}, {};", self.end);
            put!(k, "mov.f32 {score}, 0f00000000;");
            put!(
                k,
                "@{there} ld.global.f32 {score}, [{}+{}];",
                from[i % 2],
                4 * BLOCK_POSITIONS * (i / 2)
            );
            (score, own, there)
        });
        for (score, own, there) in held {
            let key = key_of(k, score);
            body(k, key, own, there);
        }
        put!(k, "add.u32 {position}, {position}, {};", 32 * ASKED);
        put!(k, "bra.uni {name}_next;");
        k.label(&format!("{name}_done"))?;
        Ok(())
    }
}

/// How many lanes of the warp hold `test`, and how many of them before this one.
fn ballot(k: &mut KernelBuilder, test: Reg) -> [Reg; 2] {
    let [all, before, below] = regs(k, RegClass::B32);
    put!(k, "vote.sync.ballot.b32 {all}, {test}, 0xffffffff;");
    put!(k, "mov.u32 {below}, %lanemask_lt;");
    put!(k, "and.b32 {before}, {all}, {below};");
    put!(k, "popc.b32 {before}, {before};");
    put!(k, "popc.b32 {all}, {all};");
    [all, before]
}

/// Count the keys of two shares of the positions by their bins, and spoil the row where a score is no number.
///
/// `A`: the row's choice and the rows' scores. `N`: the row, the pair of shares and the bytes between two slices' scores.
pub(super) fn count(k: &mut KernelBuilder, at: &Frame) -> Result<(), EmitError> {
    let [choice, scores] = [0, 1].map(|i| at.address(k, field::A[i]));
    let [row, pair, apart] = [0, 1, 2].map(|i| at.number(k, field::N[i]));
    let (_, visible) = sees(k, at, row);
    let scores = scores_of(k, at, row, scores);
    let share = Share::of(k, at, pair, visible);
    let old = k.reg(RegClass::B32);
    let spoils = k.reg(RegClass::Pred);
    put!(k, "setp.ne.u32 {spoils}, {}, {};", at.lane, at.lane);
    share.walk(k, at, [scores, apart], "count", |k, key, _, there| {
        let bin = bin_of(k, key);
        let to = place(k, choice, bin, 4);
        put!(k, "@{there} atom.global.add.u32 {old}, [{to}+{COUNTS}], 1;");
        // the keys of numbers lie between those of the two infinities
        const LOW: u32 = !f32::NEG_INFINITY.to_bits();
        const HIGH: u32 = f32::INFINITY.to_bits() | ZERO;
        let far = k.reg(RegClass::B32);
        let test = k.reg(RegClass::Pred);
        put!(k, "sub.u32 {far}, {key}, {};", LOW + 1);
        put!(k, "setp.ge.u32 {test}, {far}, {};", HIGH - LOW - 1);
        put!(k, "and.pred {test}, {test}, {there};");
        put!(k, "or.pred {spoils}, {spoils}, {test};");
    })?;
    put!(k, "@{spoils} st.global.u32 [{choice}+{BAD}], {};", at.stamp);
    Ok(())
}

/// Find the bin of the last score that the row takes, count the keys above it in two shares of the positions, and hold those
/// inside.
///
/// `A`: the row's choice and the rows' scores. `N`: the row, the pair of shares and the bytes between two slices' scores.
pub(super) fn mark(k: &mut KernelBuilder, at: &Frame) -> Result<(), EmitError> {
    const OWN: usize = BINS / THREADS as usize;
    let [choice, scores] = [0, 1].map(|i| at.address(k, field::A[i]));
    let [row, pair, apart] = [0, 1, 2].map(|i| at.number(k, field::N[i]));
    let (_, visible) = sees(k, at, row);
    let scores = scores_of(k, at, row, scores);
    // the bins from the top down, 32 a thread
    let [line, count, bin, need, tmp] = regs(k, RegClass::B32);
    let [found, test, first] = regs(k, RegClass::Pred);
    put!(k, "sub.u32 {line}, {}, {};", THREADS - 1, at.thread);
    let from = place(k, choice, line, 4 * OWN);
    let bins: [Reg; OWN] = regs(k, RegClass::B32);
    for (i, four) in bins.chunks(4).enumerate() {
        put!(
            k,
            "ld.global.v4.u32 {{{}, {}, {}, {}}}, [{from}+{}];",
            four[0],
            four[1],
            four[2],
            four[3],
            COUNTS + 16 * i
        );
    }
    put!(k, "mov.u32 {count}, 0;");
    for own in bins {
        put!(k, "add.u32 {count}, {count}, {own};");
    }
    let [before, _] = counts_before(k, at, count);
    put!(k, "add.u32 {tmp}, {before}, {count};");
    put!(k, "setp.lt.u32 {found}, {before}, {SEEN};");
    put!(k, "setp.ge.and.u32 {found}, {tmp}, {SEEN}, {found};");
    put!(k, "mov.u32 {bin}, 0;");
    put!(k, "mov.u32 {need}, 0;");
    for (i, own) in bins.into_iter().enumerate().rev() {
        // the keys above the bin are `before`
        put!(k, "add.u32 {tmp}, {before}, {own};");
        put!(k, "setp.lt.u32 {test}, {before}, {SEEN};");
        put!(k, "setp.ge.and.u32 {test}, {tmp}, {SEEN}, {test};");
        put!(k, "@{test} mad.lo.u32 {bin}, {line}, {OWN}, {i};");
        put!(k, "@{test} sub.u32 {need}, {SEEN}, {before};");
        put!(k, "mov.u32 {before}, {tmp};");
    }
    tells_block(k, found, [bin, need]);
    put!(k, "or.b32 {tmp}, {}, {pair};", at.thread);
    put!(k, "setp.eq.u32 {first}, {tmp}, 0;");
    put!(
        k,
        "@{first} st.global.v2.u32 [{choice}+{BIN}], {{{bin}, {need}}};"
    );

    let share = Share::of(k, at, pair, visible);
    let leads = k.reg(RegClass::Pred);
    put!(k, "setp.eq.u32 {leads}, {}, 0;", at.lane);
    let above = k.reg(RegClass::B32);
    put!(k, "mov.u32 {above}, 0;");
    share.walk(k, at, [scores, apart], "mark", |k, key, position, there| {
        let own = bin_of(k, key);
        let [over, inside] = regs(k, RegClass::Pred);
        put!(k, "setp.gt.and.u32 {over}, {own}, {bin}, {there};");
        put!(k, "setp.eq.and.u32 {inside}, {own}, {bin}, {there};");
        let [all, _] = ballot(k, over);
        put!(k, "add.u32 {above}, {above}, {all};");
        let [all, before] = ballot(k, inside);
        let [to, some] = [k.reg(RegClass::B32), k.reg(RegClass::Pred)];
        put!(k, "setp.ne.and.u32 {some}, {all}, 0, {leads};");
        put!(k, "mov.u32 {to}, 0;");
        put!(
            k,
            "@{some} atom.global.add.u32 {to}, [{choice}+{COUNT}], {all};"
        );
        put!(k, "shfl.sync.idx.b32 {to}, {to}, 0, 0x1f, 0xffffffff;");
        put!(k, "add.u32 {to}, {to}, {before};");
        put!(k, "setp.lt.and.u32 {inside}, {to}, {HELD}, {inside};");
        let to = place(k, choice, to, 8);
        put!(
            k,
            "@{inside} st.global.v2.u32 [{to}+{KEYS}], {{{key}, {position}}};"
        );
    })?;
    let to = place(k, choice, share.own, 4);
    put!(k, "@{leads} st.global.u32 [{to}+{ABOVE}], {above};");
    Ok(())
}

/// Find the last key that a row takes and how many like it, and tell every share where its part of the list begins. The bins
/// are empty again behind it.
///
/// `A`: the row's choice and the rows' scores. `N`: the row and the bytes between two slices' scores.
pub(super) fn settle(k: &mut KernelBuilder, at: &Frame) -> Result<(), EmitError> {
    let [choice, scores] = [0, 1].map(|i| at.address(k, field::A[i]));
    let [row, apart] = [0, 1].map(|i| at.number(k, field::N[i]));
    let (_, visible) = sees(k, at, row);
    let scores = scores_of(k, at, row, scores);
    let [count, bin, need, shared, own] = regs(k, RegClass::B32);
    let [held, shift, index, tmp] = regs(k, RegClass::B32);
    let [holds, test, first] = regs(k, RegClass::Pred);
    put!(k, "ld.global.u32 {count}, [{choice}+{COUNT}];");
    put!(k, "ld.global.v2.u32 {{{bin}, {need}}}, [{choice}+{BIN}];");
    put!(k, "mov.u32 {shared}, smem;");
    put!(k, "mad.lo.u32 {own}, {}, 4, {shared};", at.thread);
    put!(k, "setp.eq.u32 {first}, {}, 0;", at.thread);
    put!(k, "setp.le.u32 {holds}, {count}, {HELD};");
    put!(k, "@!{holds} mov.u32 {count}, {visible};");
    put!(k, "@!{holds} bra.uni settle_held;");
    {
        // eight for each thread, whether they are there or not
        const OWN: usize = HELD / THREADS as usize;
        let from = place(k, choice, at.thread, 8);
        let to = k.reg(RegClass::B32);
        put!(k, "mad.lo.u32 {to}, {}, 8, {shared};", at.thread);
        let pairs: [[Reg; 2]; OWN] = std::array::from_fn(|_| regs(k, RegClass::B32));
        for (i, [key, position]) in pairs.iter().enumerate() {
            put!(
                k,
                "ld.global.v2.u32 {{{key}, {position}}}, [{from}+{}];",
                KEYS + 512 * i
            );
        }
        for (i, [key, position]) in pairs.iter().enumerate() {
            put!(
                k,
                "st.shared.v2.u32 [{to}+{}], {{{key}, {position}}};",
                HOLDS + 512 * i
            );
        }
        k.line("bar.sync 0;");
    }
    k.label("settle_held")?;
    // every key of the last bin with its position: the held ones, or all that the row sees
    let every = |k: &mut KernelBuilder,
                 name: &str,
                 body: &mut dyn FnMut(&mut KernelBuilder, Reg, Reg, Reg)| {
        let [key, position] = regs(k, RegClass::B32);
        let score = k.reg(RegClass::F32);
        let [inside, more] = regs(k, RegClass::Pred);
        put!(k, "mov.u32 {index}, {};", at.thread);
        put!(k, "setp.ge.u32 {more}, {index}, {count};");
        put!(k, "@{more} bra {name}_done;");
        k.label(&format!("{name}_next"))?;
        let from = k.reg(RegClass::B32);
        put!(k, "mad.lo.u32 {from}, {index}, 8, {shared};");
        put!(
            k,
            "@{holds} ld.shared.v2.u32 {{{key}, {position}}}, [{from}+{HOLDS}];"
        );
        let from = score_at(k, scores, index, apart);
        put!(k, "@!{holds} ld.global.f32 {score}, [{from}];");
        let other = key_of(k, score);
        put!(k, "@!{holds} mov.u32 {key}, {other};");
        put!(k, "@!{holds} mov.u32 {position}, {index};");
        let its = bin_of(k, key);
        put!(k, "setp.eq.u32 {inside}, {its}, {bin};");
        body(k, key, position, inside);
        put!(k, "add.u32 {index}, {index}, {THREADS};");
        put!(k, "setp.lt.u32 {more}, {index}, {count};");
        put!(k, "@{more} bra {name}_next;");
        k.label(&format!("{name}_done"))?;
        k.line("bar.sync 0;");
        Ok::<_, EmitError>(())
    };

    // What the bin says of its keys: all of them, or their upper half, or nothing where it has whatever lies beyond the others.
    put!(k, "mov.u32 {held}, {ZERO};");
    put!(k, "mov.u32 {shift}, -6;");
    put!(k, "setp.eq.u32 {test}, {bin}, {MIDDLE};");
    put!(k, "@{test} bra.uni settle_found;");
    // the key of the first score of its size in the bin, above zero and below it
    let away = k.reg(RegClass::B32);
    let under = k.reg(RegClass::Pred);
    put!(k, "sub.s32 {away}, {bin}, {MIDDLE};");
    put!(k, "abs.s32 {away}, {away};");
    put!(k, "add.u32 {tmp}, {away}, {};", LEAST - 2);
    put!(k, "shl.b32 {tmp}, {tmp}, {BELOW};");
    put!(k, "or.b32 {held}, {held}, {tmp};");
    put!(k, "not.b32 {tmp}, {held};");
    put!(k, "setp.lt.u32 {under}, {bin}, {MIDDLE};");
    put!(k, "selp.b32 {held}, {tmp}, {held}, {under};");
    put!(k, "and.b32 {held}, {held}, {};", !((1_u32 << 18) - 1));
    put!(k, "mov.u32 {shift}, 12;");
    // the first bins on both sides of zero are open, and so are the last
    put!(k, "sub.u32 {tmp}, {away}, 2;");
    put!(k, "setp.lt.u32 {test}, {tmp}, {};", FAR - 2);
    put!(k, "@!{test} mov.u32 {held}, 0;");
    put!(k, "@!{test} mov.u32 {shift}, 30;");
    k.label("settle_digit")?;
    {
        let zero = k.reg(RegClass::B32);
        put!(k, "mov.u32 {zero}, 0;");
        put!(k, "st.shared.u32 [{own}+{DIGITS}], {zero};");
        k.line("bar.sync 0;");
        let [mask, known] = regs(k, RegClass::B32);
        put!(k, "add.u32 {tmp}, {shift}, 6;");
        put!(k, "mov.u32 {mask}, 0xffffffff;");
        put!(k, "shl.b32 {mask}, {mask}, {tmp};");
        every(k, "digit", &mut |k, key, _, inside| {
            let [digit, old] = regs(k, RegClass::B32);
            put!(k, "and.b32 {known}, {key}, {mask};");
            put!(k, "setp.eq.and.u32 {inside}, {known}, {held}, {inside};");
            put!(k, "shr.u32 {digit}, {key}, {shift};");
            put!(k, "and.b32 {digit}, {digit}, 63;");
            put!(k, "mad.lo.u32 {digit}, {digit}, 4, {shared};");
            put!(
                k,
                "@{inside} atom.shared.add.u32 {old}, [{digit}+{DIGITS}], 1;"
            );
        })?;
        // the values of the digit from the top down, one a thread
        let [digit, many] = regs(k, RegClass::B32);
        put!(k, "sub.u32 {digit}, 63, {};", at.thread);
        put!(k, "mad.lo.u32 {tmp}, {digit}, 4, {shared};");
        put!(k, "ld.shared.u32 {many}, [{tmp}+{DIGITS}];");
        let [before, _] = counts_before(k, at, many);
        put!(k, "add.u32 {tmp}, {before}, {many};");
        let found = k.reg(RegClass::Pred);
        put!(k, "setp.lt.u32 {found}, {before}, {need};");
        put!(k, "setp.ge.and.u32 {found}, {tmp}, {need}, {found};");
        tells_block(k, found, [digit, before]);
        put!(k, "sub.u32 {need}, {need}, {before};");
        put!(k, "shl.b32 {digit}, {digit}, {shift};");
        put!(k, "or.b32 {held}, {held}, {digit};");
        put!(k, "sub.s32 {shift}, {shift}, 6;");
        put!(k, "setp.ge.s32 {test}, {shift}, 0;");
        put!(k, "@{test} bra.uni settle_digit;");
    }
    k.label("settle_found")?;
    // by share: the bin's keys above the last one, and those like it
    let zero = k.reg(RegClass::B32);
    let pair = k.reg(RegClass::B32);
    put!(k, "mov.u32 {zero}, 0;");
    put!(k, "mad.lo.u32 {pair}, {}, 8, {shared};", at.thread);
    put!(k, "st.shared.v2.u32 [{pair}+{OWNERS}], {{{zero}, {zero}}};");
    k.line("bar.sync 0;");
    let each = turns_of(k, visible, SHARES);
    put!(k, "shl.b32 {each}, {each}, {};", TURN.trailing_zeros());
    every(k, "owner", &mut |k, key, position, inside| {
        let [owner, old] = regs(k, RegClass::B32);
        let [over, same] = regs(k, RegClass::Pred);
        put!(k, "div.u32 {owner}, {position}, {each};");
        put!(k, "mad.lo.u32 {owner}, {owner}, 8, {shared};");
        put!(k, "setp.gt.and.u32 {over}, {key}, {held}, {inside};");
        put!(k, "setp.eq.and.u32 {same}, {key}, {held}, {inside};");
        for (test, far) in [(over, 0), (same, 4)] {
            put!(
                k,
                "@{test} atom.shared.add.u32 {old}, [{owner}+{}], 1;",
                OWNERS + far
            );
        }
    })?;
    let [over, same, above] = regs(k, RegClass::B32);
    put!(k, "ld.shared.v2.u32 {{{over}, {same}}}, [{pair}+{OWNERS}];");
    let from = place(k, choice, at.thread, 4);
    put!(k, "ld.global.u32 {above}, [{from}+{ABOVE}];");
    let [before, _] = counts_before(k, at, same);
    put!(k, "min.u32 {before}, {before}, {need};");
    put!(k, "sub.u32 {before}, {need}, {before};");
    put!(k, "min.u32 {same}, {same}, {before};");
    put!(k, "add.u32 {over}, {over}, {above};");
    put!(k, "add.u32 {over}, {over}, {same};");
    let [start, _] = counts_before(k, at, over);
    let to = place(k, choice, at.thread, 8);
    put!(k, "st.global.v2.u32 [{to}+{STARTS}], {{{start}, {same}}};");
    put!(k, "@{first} st.global.u32 [{choice}+{LAST}], {held};");
    put!(k, "@{first} st.global.u32 [{choice}+{COUNT}], {zero};");
    let to = place(k, choice, at.thread, 16);
    for i in 0..BINS / (4 * THREADS as usize) {
        put!(
            k,
            "st.global.v4.u32 [{to}+{}], {{{zero}, {zero}, {zero}, {zero}}};",
            COUNTS + 16 * THREADS as usize * i
        );
    }
    Ok(())
}

/// Write the positions that a row takes from two shares into its list, in their order.
///
/// `A`: the row's choice and the rows' scores. `N`: the row, the pair of shares and the bytes between two slices' scores.
pub(super) fn list(k: &mut KernelBuilder, at: &Frame) -> Result<(), EmitError> {
    let [choice, scores] = [0, 1].map(|i| at.address(k, field::A[i]));
    let [row, pair, apart] = [0, 1, 2].map(|i| at.number(k, field::N[i]));
    let (_, visible) = sees(k, at, row);
    let scores = scores_of(k, at, row, scores);
    let share = Share::of(k, at, pair, visible);
    let [last, start, most, seen] = regs(k, RegClass::B32);
    put!(k, "ld.global.u32 {last}, [{choice}+{LAST}];");
    let from = place(k, choice, share.own, 8);
    put!(
        k,
        "ld.global.v2.u32 {{{start}, {most}}}, [{from}+{STARTS}];"
    );
    // `start` has the larger ones so far, `seen` those like the last one
    put!(k, "mov.u32 {seen}, 0;");
    share.walk(k, at, [scores, apart], "list", |k, key, position, there| {
        let [over, same] = regs(k, RegClass::Pred);
        put!(k, "setp.gt.and.u32 {over}, {key}, {last}, {there};");
        put!(k, "setp.eq.and.u32 {same}, {key}, {last}, {there};");
        let [larger, before] = ballot(k, over);
        let [equal, rank] = ballot(k, same);
        put!(k, "add.u32 {rank}, {rank}, {seen};");
        put!(k, "setp.lt.and.u32 {same}, {rank}, {most}, {same};");
        put!(k, "or.pred {over}, {over}, {same};");
        put!(k, "min.u32 {rank}, {rank}, {most};");
        put!(k, "add.u32 {before}, {before}, {rank};");
        put!(k, "add.u32 {before}, {before}, {start};");
        let to = place(k, choice, before, 4);
        put!(k, "@{over} st.global.u32 [{to}+{LIST}], {position};");
        put!(k, "add.u32 {start}, {start}, {larger};");
        put!(k, "add.u32 {seen}, {seen}, {equal};");
    })
}

/// Lay the positions of a row's list apart by the slices that the card keeps, each slice's in their order.
///
/// `A`: the row's choice. `N`: the row.
pub(super) fn deal(k: &mut KernelBuilder, at: &Frame) -> Result<(), EmitError> {
    const OWN: usize = SEEN / THREADS as usize;
    let choice = at.address(k, field::A[0]);
    let row = at.number(k, field::N[0]);
    sees(k, at, row);
    let from = place(k, choice, at.thread, 4 * OWN);
    let held: [Reg; OWN] = regs(k, RegClass::B32);
    for (i, four) in held.chunks(4).enumerate() {
        put!(
            k,
            "ld.global.v4.u32 {{{}, {}, {}, {}}}, [{from}+{}];",
            four[0],
            four[1],
            four[2],
            four[3],
            LIST + 16 * i
        );
    }
    let [slice, begins, count, to] = regs(k, RegClass::B32);
    let [first, test] = regs(k, RegClass::Pred);
    put!(k, "setp.eq.u32 {first}, {}, 0;", at.thread);
    put!(k, "mov.u32 {slice}, {};", at.rank);
    put!(k, "mov.u32 {begins}, 0;");
    k.label("deal_next")?;
    // whether a position is the slice's
    let own = |k: &mut KernelBuilder, position: Reg| {
        let bits = [BLOCK_POSITIONS, PARTS].map(usize::trailing_zeros);
        put!(k, "bfe.u32 {to}, {position}, {}, {};", bits[0], bits[1]);
        put!(k, "setp.eq.u32 {test}, {to}, {slice};");
    };
    put!(k, "mov.u32 {count}, 0;");
    for &position in &held {
        own(k, position);
        put!(k, "@{test} add.u32 {count}, {count}, 1;");
    }
    let [before, all] = counts_before(k, at, count);
    put!(k, "add.u32 {before}, {before}, {begins};");
    for &position in &held {
        own(k, position);
        let line = place(k, choice, before, 4);
        put!(k, "@{test} st.global.u32 [{line}+{SLICED}], {position};");
        put!(k, "@{test} add.u32 {before}, {before}, 1;");
    }
    let line = place(k, choice, slice, 8);
    put!(
        k,
        "@{first} st.global.v2.u32 [{line}+{OF_SLICE}], {{{begins}, {all}}};"
    );
    put!(k, "add.u32 {begins}, {begins}, {all};");
    put!(k, "add.u32 {slice}, {slice}, {};", at.ranks);
    put!(k, "setp.lt.u32 {test}, {slice}, {PARTS};");
    put!(k, "@{test} bra.uni deal_next;");
    Ok(())
}

/// Tell the other cards what this one has of a slice, one card after another: the rows' lines, a fence and the flag. A card's lines
/// lie in a region of its own, at the same place in every card's work, so the card that they are for reads them at home.
///
/// `A`: the first line and the flag of the slice in the first card's region. `N`: the bytes between two cards' regions, zero where
/// all cards take the same lines, the [`LINE`]s of a row, or zero for the scores that a row has of `slice`, and the slice.
pub(super) fn tell(k: &mut KernelBuilder, at: &Frame) -> Result<(), EmitError> {
    let places = [0, 1].map(|i| at.address(k, field::A[i]));
    let [regions, fixed, slice] = [0, 1, 2].map(|i| at.number(k, field::N[i]));
    let [to, row, lines, slices, before] = regs(k, RegClass::B32);
    let [test, leads] = regs(k, RegClass::Pred);
    let ([own, own_flag], [peer, flag]) = (regs(k, RegClass::B64), regs(k, RegClass::B64));
    put!(k, "mov.u32 {slices}, {PARTS};");
    put!(k, "setp.eq.u32 {leads}, {}, 0;", at.thread);
    let region = step(k, places[1], at.rank, regions);
    put!(k, "add.u64 {own_flag}, {}, {region};", at.area);
    k.line("fence.acq_rel.gpu;");
    put!(
        k,
        "@{leads} st.volatile.global.u32 [{own_flag}], {};",
        at.number
    );
    put!(k, "mov.u32 {to}, {};", at.rank);
    k.label("tell_card")?;
    put!(k, "add.u32 {to}, {to}, 1;");
    put!(k, "setp.ge.u32 {test}, {to}, {};", at.ranks);
    put!(k, "@{test} mov.u32 {to}, 0;");
    put!(k, "setp.eq.u32 {test}, {to}, {};", at.rank);
    put!(k, "@{test} bra.uni told;");
    let entry = place(k, at.peers, to, 8);
    put!(k, "ld.global.u64 {peer}, [{entry}];");
    let [lines_at, flag_at] = places.map(|own| step(k, own, to, regions));
    put!(k, "add.u64 {own}, {}, {lines_at};", at.area);
    put!(k, "add.u64 {flag}, {peer}, {flag_at};");
    put!(k, "add.u64 {peer}, {peer}, {lines_at};");
    put!(k, "mov.u32 {row}, 0;");
    put!(k, "mov.u32 {before}, 0;");
    // lines of one length lie behind one another, as if they were one row's
    put!(k, "mul.lo.u32 {lines}, {fixed}, {};", at.rows);
    put!(k, "setp.ne.u32 {test}, {fixed}, 0;");
    put!(k, "@{test} bra.uni tell_lines;");
    k.label("tell_row")?;
    put!(k, "setp.ge.u32 {test}, {row}, {};", at.rows);
    put!(k, "@{test} bra.uni tell_flag;");
    let line = Line::of(k, at, row);
    let header = place(k, at.header, row, ROW);
    let far = MOST_ROWS * RUN + row::SCORES;
    put!(k, "ld.global.u32 {before}, [{header}+{far}];");
    let count = slice_count(k, line.last, [slice, slices]);
    put!(k, "add.u32 {lines}, {count}, {};", LINE / 4 - 1);
    put!(
        k,
        "shr.u32 {lines}, {lines}, {};",
        (LINE / 4).trailing_zeros()
    );
    put!(k, "setp.lt.u32 {test}, {}, {SEEN};", line.last);
    put!(k, "@{test} mov.u32 {lines}, 0;");
    k.label("tell_lines")?;
    let [from, out] = [own, peer].map(|side| {
        let line = place(k, side, before, LINE);
        place(k, line, at.thread, 16)
    });
    carry(k, [from, out], lines)?;
    put!(k, "add.u32 {row}, {row}, 1;");
    put!(k, "setp.eq.u32 {test}, {fixed}, 0;");
    put!(k, "@{test} bra.uni tell_row;");
    k.label("tell_flag")?;
    k.line("bar.sync 0;");
    put!(k, "@!{leads} bra tell_flagged;");
    k.line("fence.acq_rel.sys;");
    put!(k, "st.volatile.global.u32 [{flag}], {};", at.number);
    k.label("tell_flagged")?;
    k.line("bar.sync 0;");
    k.line("bra.uni tell_card;");
    k.label("told")?;
    Ok(())
}

/// Copy `lines` [`LINE`]s from the first address to the second one, [`TURN_LINES`] of them on their way at once.
fn carry(k: &mut KernelBuilder, [from, to]: [Reg; 2], lines: Reg) -> Result<(), EmitError> {
    let test = k.reg(RegClass::Pred);
    let held: Vec<[Reg; 4]> = (0..TURN_LINES).map(|_| regs(k, RegClass::B32)).collect();
    let copy = |k: &mut KernelBuilder, guarded: bool| {
        for loads in [true, false] {
            for (i, [a, b, c, d]) in held.iter().enumerate() {
                let far = LINE * i;
                let there = if guarded {
                    put!(k, "setp.gt.u32 {test}, {lines}, {i};");
                    format!("@{test} ")
                } else {
                    String::new()
                };
                if loads {
                    put!(
                        k,
                        "{there}ld.global.v4.u32 {{{a}, {b}, {c}, {d}}}, [{from}+{far}];"
                    );
                } else {
                    put!(
                        k,
                        "{there}st.global.v4.u32 [{to}+{far}], {{{a}, {b}, {c}, {d}}};"
                    );
                }
            }
        }
    };
    k.label("carry_next")?;
    put!(k, "setp.lt.u32 {test}, {lines}, {TURN_LINES};");
    put!(k, "@{test} bra.uni carry_rest;");
    copy(k, false);
    put!(k, "add.u64 {from}, {from}, {};", LINE * TURN_LINES);
    put!(k, "add.u64 {to}, {to}, {};", LINE * TURN_LINES);
    put!(k, "sub.u32 {lines}, {lines}, {TURN_LINES};");
    k.line("bra.uni carry_next;");
    k.label("carry_rest")?;
    put!(k, "setp.eq.u32 {test}, {lines}, 0;");
    put!(k, "@{test} bra.uni carried;");
    copy(k, true);
    k.label("carried")?;
    Ok(())
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
pub(super) mod tests;
