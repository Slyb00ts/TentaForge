// =============================================================================
// File: sparse.rs
// Description: The jobs of a Nano chain for a sparse layer: a row's keys and values into the cache, the attention to some positions, a head's fold.
// Example: keep(k, &frame)?; attend(k, &frame)?; fold(k, &frame)?;
// =============================================================================

//! A position has 640 bytes in FP8: the key, the value, the key of the selection. **The cards of a group divide the positions**:
//! pieces of sixteen go round four slices ([`tenta_tensor_parallel::nemochonk::group::attention_slice`]), and a card keeps whole
//! slices. It attends with every head to the positions that it keeps, in runs of [`CHUNK`] by their order in the slice, and folds
//! a slice's runs into one record. The card that has a head's output takes the records of all four slices and folds them in the
//! slices' order. So a row has the same bits whether one, two or four cards keep its positions.
//!
//! A cache of one slice is whole on its card, which folds the runs of its own heads at once: the rings of the prediction head.

use super::super::elementwise::emit_exp_of_number;
use super::super::kv_e4m3::{emit_e4m3_decode_fast, emit_e4m3_encode};
use super::*;

/// The channels of a head, and of the selection's key.
const CHANNELS: usize = 256;
const INDEX: usize = 128;
const _: () = assert!(CACHE_ROW == 2 * CHANNELS + INDEX);
/// Where the scores lie in the block's memory behind the queries of its heads.
const SCORES: usize = 4 * CHUNK_HEADS * CHANNELS;
/// Behind them, where each position's key lies.
const PLACES: usize = SCORES + 16 * CHUNK;
pub(super) const SHARED: u32 = (PLACES + 8 * CHUNK) as u32;
/// The bytes from a position's key to its value, and from the start of a layer's block to the keys of the selection.
const TO_VALUE: usize = BLOCK_POSITIONS * CHANNELS;
pub(super) const TO_INDEX: usize = 2 * TO_VALUE;

/// Where a row's seat has its cache.
pub(super) struct Line {
    pub blocks: Reg,
    pub cache: Reg,
    pub position: Reg,
    /// How many rows the row sees beside its own, and the place of the first.
    pub last: Reg,
    pub first: Reg,
}

impl Line {
    /// From the pass's header behind the runs.
    pub fn of(k: &mut KernelBuilder, at: &Frame, row: Reg) -> Self {
        let own = place(k, at.header, row, ROW);
        let [blocks, cache] = regs(k, RegClass::B64);
        let [position, last, first] = regs(k, RegClass::B32);
        let far = MOST_ROWS * RUN;
        put!(
            k,
            "ld.global.v2.u64 {{{blocks}, {cache}}}, [{own}+{}];",
            far + row::BLOCKS
        );
        put!(
            k,
            "ld.global.v2.u32 {{{position}, {last}}}, [{own}+{}];",
            far + row::POSITION
        );
        put!(k, "ld.global.u32 {first}, [{own}+{}];", far + row::FIRST);
        Self {
            blocks,
            cache,
            position,
            last,
            first,
        }
    }

    /// The first byte of the block of `position` in the layer at `part`, and the position's number in it. A block has a piece on
    /// every card that keeps some of the seat's: its number is the position's without the lowest `bits`.
    fn block(
        &self,
        k: &mut KernelBuilder,
        position: Reg,
        part: Reg,
        [step, bits]: [Reg; 2],
    ) -> (Reg, Reg) {
        let [index, inside, block] = regs(k, RegClass::B32);
        let to = k.reg(RegClass::B64);
        put!(k, "shr.u32 {index}, {position}, {bits};");
        put!(k, "and.b32 {inside}, {position}, {};", BLOCK_POSITIONS - 1);
        let own = place(k, self.blocks, index, 4);
        put!(k, "ld.global.u32 {block}, [{own}];");
        put!(k, "mad.wide.u32 {to}, {block}, {step}, {};", self.cache);
        put!(k, "add.u64 {to}, {to}, {part};");
        (to, inside)
    }
}

/// How many of the positions up to the row's last one, the row's own among them, lie in `slice` of `slices`.
pub(super) fn slice_count(k: &mut KernelBuilder, last: Reg, [slice, slices]: [Reg; 2]) -> Reg {
    let [turn, whole, rest, skip, count] = regs(k, RegClass::B32);
    let bits = BLOCK_POSITIONS.trailing_zeros();
    put!(k, "add.u32 {count}, {last}, 1;");
    put!(k, "shl.b32 {turn}, {slices}, {bits};");
    put!(k, "div.u32 {whole}, {count}, {turn};");
    put!(k, "mul.lo.u32 {rest}, {whole}, {turn};");
    put!(k, "sub.u32 {rest}, {count}, {rest};");
    put!(k, "shl.b32 {skip}, {slice}, {bits};");
    put!(k, "sub.s32 {rest}, {rest}, {skip};");
    put!(k, "max.s32 {rest}, {rest}, 0;");
    put!(k, "min.s32 {rest}, {rest}, {BLOCK_POSITIONS};");
    put!(k, "mad.lo.u32 {count}, {whole}, {BLOCK_POSITIONS}, {rest};");
    count
}

/// The position that is number `index` of `slice`.
fn slice_position(k: &mut KernelBuilder, index: Reg, [slice, slices]: [Reg; 2]) -> Reg {
    let [piece, inside] = regs(k, RegClass::B32);
    let bits = BLOCK_POSITIONS.trailing_zeros();
    put!(k, "shr.u32 {piece}, {index}, {bits};");
    put!(k, "and.b32 {inside}, {index}, {};", BLOCK_POSITIONS - 1);
    put!(k, "mad.lo.u32 {piece}, {piece}, {slices}, {slice};");
    put!(
        k,
        "mad.lo.u32 {piece}, {piece}, {BLOCK_POSITIONS}, {inside};"
    );
    piece
}

/// Take a row's key, value and selection key into the cache. The cache's codes are read as numbers, all of them, so a row that
/// brings one that is not finite is spoilt here, as it is where a wide pass writes: [`fold`] leaves it no number. Every card has the
/// row and looks at it, and the one that keeps its position stores it.
///
/// `A`: the row's products, its energies, the gains and biases of the selection key's norm, the place of the layer in a block
/// of the cache, the row's choice. `N`: the row, the bytes between two pieces, those of a block and the bits of a position below
/// its block's number.
pub(super) fn keep(k: &mut KernelBuilder, at: &Frame) -> Result<(), EmitError> {
    const HELD: usize = CACHE_ROW / THREADS as usize;
    let [raw, energies, norm, part, choice] = [0, 1, 2, 3, 4].map(|i| at.address(k, field::A[i]));
    let n: [Reg; 4] = std::array::from_fn(|i| at.number(k, field::N[i]));
    let [row, piece_step, block_step, bits_of_block] = n;
    let rows = at.rows;
    let test = k.reg(RegClass::Pred);
    put!(k, "setp.ge.u32 {test}, {row}, {rows};");
    put!(k, "@{test} bra.uni over;");
    let line = Line::of(k, at, row);
    let energies = super::energies(k, at, energies);
    let (block, inside) = line.block(k, line.position, part, [block_step, bits_of_block]);
    // the position's piece is this card's where the bits between piece and block are the card's number
    let [piece, few] = regs(k, RegClass::B32);
    let keeps = k.reg(RegClass::Pred);
    let piece_bits = BLOCK_POSITIONS.trailing_zeros();
    put!(k, "shr.u32 {piece}, {}, {piece_bits};", line.position);
    put!(k, "xor.b32 {piece}, {piece}, {};", at.rank);
    put!(k, "sub.u32 {few}, {bits_of_block}, {piece_bits};");
    put!(k, "bfe.u32 {piece}, {piece}, 0, {few};");
    put!(k, "setp.eq.u32 {keeps}, {piece}, 0;");
    let own = place(k, raw, at.thread, 4);
    let lines = piece_lines(k, own, piece_step);
    let values: Vec<_> = (0..HELD).map(|m| pieces(k, &lines, 256 * m)).collect();
    let turn = factor(k, energies);
    let values: Vec<Reg> = values
        .into_iter()
        .map(|value| {
            let sum = pieces_sum(k, value);
            put!(k, "mul.rn.f32 {sum}, {sum}, {turn};");
            sum
        })
        .collect();
    // the selection's key is normed over its channels
    let [a, b] = [values[HELD - 2], values[HELD - 1]];
    let [mean, spread] = regs(k, RegClass::F32);
    put!(k, "add.rn.f32 {mean}, {a}, {b};");
    warp_sum(k, mean);
    let other = other_warp(k, at, &[mean]);
    put!(k, "add.rn.f32 {mean}, {mean}, {};", other[0]);
    put!(
        k,
        "mul.rn.f32 {mean}, {mean}, 0f{:08X};",
        bits(1. / INDEX as f32)
    );
    for value in [a, b] {
        put!(k, "sub.rn.f32 {value}, {value}, {mean};");
    }
    put!(k, "mul.rn.f32 {spread}, {a}, {a};");
    put!(k, "fma.rn.f32 {spread}, {b}, {b}, {spread};");
    warp_sum(k, spread);
    let other = other_warp(k, at, &[spread]);
    put!(k, "add.rn.f32 {spread}, {spread}, {};", other[0]);
    put!(
        k,
        "mul.rn.f32 {spread}, {spread}, 0f{:08X};",
        bits(1. / INDEX as f32)
    );
    put!(k, "add.rn.f32 {spread}, {spread}, 0f{:08X};", bits(1e-6));
    put!(k, "sqrt.rn.f32 {spread}, {spread};");
    put!(k, "div.rn.f32 {spread}, 0f3f800000, {spread};");
    let own = place(k, norm, at.thread, 4);
    for (i, value) in [a, b].into_iter().enumerate() {
        let [gain, bias] = regs(k, RegClass::F32);
        put!(k, "ld.global.f32 {gain}, [{own}+{}];", 256 * i);
        put!(k, "ld.global.f32 {bias}, [{own}+{}];", 4 * INDEX + 256 * i);
        put!(k, "mul.rn.f32 {value}, {value}, {spread};");
        put!(k, "fma.rn.f32 {value}, {value}, {gain}, {bias};");
    }
    let own = place(k, block, at.thread, 1);
    let to = place(k, own, inside, CHANNELS);
    let index = place(k, own, inside, INDEX);
    const PLANE: usize = CHANNELS / THREADS as usize;
    let [finite, one] = regs(k, RegClass::Pred);
    put!(k, "testp.finite.f32 {finite}, {};", values[0]);
    for value in &values[1..] {
        put!(k, "testp.finite.f32 {one}, {value};");
        put!(k, "and.pred {finite}, {finite}, {one};");
    }
    put!(
        k,
        "@!{finite} st.global.u32 [{choice}+{}], {};",
        select::BAD,
        at.stamp
    );
    for (m, value) in values.into_iter().enumerate() {
        let code = k.reg(RegClass::B32);
        emit_e4m3_encode(k, code, value);
        let (to, far) = match m / PLANE {
            0 => (to, 0),
            1 => (to, TO_VALUE),
            _ => (index, TO_INDEX),
        };
        let far = far + THREADS as usize * (m % PLANE);
        put!(k, "@{keeps} st.global.u8 [{to}+{far}], {code};");
    }
    Ok(())
}

/// How many positions of `slice` a row attends to: those that it sees, or those of its list, where the slice's begin at the second
/// number.
fn slice_seen(k: &mut KernelBuilder, choice: Reg, last: Reg, slice: [Reg; 2]) -> (Reg, Reg) {
    let count = slice_count(k, last, slice);
    let [begins, listed] = regs(k, RegClass::B32);
    let all = k.reg(RegClass::Pred);
    let own = place(k, choice, slice[0], 8);
    put!(
        k,
        "ld.global.v2.u32 {{{begins}, {listed}}}, [{own}+{}];",
        select::OF_SLICE
    );
    put!(k, "setp.lt.u32 {all}, {last}, {};", select::SEEN);
    put!(k, "selp.b32 {count}, {count}, {listed}, {all};");
    (count, begins)
}

/// Attend with [`CHUNK_HEADS`] heads to [`CHUNK`] positions of a slice, as far as they are the row's or come before it. A row that
/// sees more than [`select::SEEN`] attends to those of its list.
///
/// `A`: the queries of the first head, the row's energies, the place of the layer in a block of the cache, the record of the
/// first head, the row's choice. `N`: the row, the bytes between two pieces, the first position by its number in the slice, the
/// bytes between two heads' records and those of a block, the slice, how many there are, and the bits of a position below its
/// block's number.
pub(super) fn attend(k: &mut KernelBuilder, at: &Frame) -> Result<(), EmitError> {
    let [raw, energies, part, record, choice] = [0, 1, 2, 3, 4].map(|i| at.address(k, field::A[i]));
    let n: [Reg; 8] = std::array::from_fn(|i| at.number(k, field::N[i]));
    let [
        row,
        piece_step,
        first,
        head_step,
        block_step,
        slice,
        slices,
        bits_of_block,
    ] = n;
    let rows = at.rows;
    let [test, stands] = regs(k, RegClass::Pred);
    put!(k, "setp.ge.u32 {test}, {row}, {rows};");
    put!(k, "@{test} bra.uni over;");
    let line = Line::of(k, at, row);
    let (count, chosen) = slice_seen(k, choice, line.last, [slice, slices]);
    put!(k, "setp.ge.u32 {test}, {first}, {count};");
    put!(k, "@{test} bra.uni over;");
    // A thread scores a position. Behind the row's own lies what no pass has written, in blocks that may be another's.
    let own_position = k.reg(RegClass::B32);
    put!(k, "add.u32 {own_position}, {first}, {};", at.thread);
    put!(k, "setp.lt.u32 {stands}, {own_position}, {count};");
    put!(k, "@!{stands} sub.u32 {own_position}, {count}, 1;");
    let [chooses, listed] = [k.reg(RegClass::Pred), k.reg(RegClass::B32)];
    put!(
        k,
        "setp.gt.u32 {chooses}, {}, {};",
        line.last,
        select::SEEN - 1
    );
    put!(k, "add.u32 {listed}, {chosen}, {own_position};");
    let own = place(k, choice, listed, 4);
    let place_of = slice_position(k, own_position, [slice, slices]);
    put!(k, "add.u32 {own_position}, {place_of}, {};", line.first);
    put!(
        k,
        "@{chooses} ld.global.u32 {own_position}, [{own}+{}];",
        select::SLICED
    );
    let (block, inside) = line.block(k, own_position, part, [block_step, bits_of_block]);
    let energies = super::energies(k, at, energies);
    // the queries, sixteen values a thread
    let shared = k.reg(RegClass::B32);
    let mine = k.reg(RegClass::B32);
    put!(k, "mov.u32 {shared}, smem;");
    put!(k, "mad.lo.u32 {mine}, {}, 4, {shared};", at.thread);
    let own = place(k, raw, at.thread, 4);
    let lines = piece_lines(k, own, piece_step);
    let values: Vec<_> = (0..SCORES / 4 / THREADS as usize)
        .map(|m| pieces(k, &lines, 256 * m))
        .collect();
    let turn = factor(k, energies);
    for (m, value) in values.into_iter().enumerate() {
        let sum = pieces_sum(k, value);
        put!(k, "mul.rn.f32 {sum}, {sum}, {turn};");
        // the scores are divided by the root of the channels
        put!(k, "mul.rn.f32 {sum}, {sum}, 0f{:08X};", bits(1. / 16.));
        put!(k, "st.shared.f32 [{mine}+{}], {sum};", 256 * m);
    }
    let keys = place(k, block, inside, CHANNELS);
    let own = place_shared(k, at, shared);
    put!(k, "st.shared.u64 [{own}+{PLACES}], {keys};");
    k.line("bar.sync 0;");

    let scores: [Reg; CHUNK_HEADS] = regs(k, RegClass::F32);
    for score in scores {
        put!(k, "mov.f32 {score}, 0f00000000;");
    }
    let [channel, queries] = regs(k, RegClass::B32);
    put!(k, "@!{stands} bra scored;");
    put!(k, "mov.u32 {channel}, 0;");
    put!(k, "mov.u32 {queries}, {shared};");
    k.label("score_next")?;
    {
        let words: [Reg; 4] = regs(k, RegClass::B32);
        put!(
            k,
            "ld.global.v4.b32 {{{}, {}, {}, {}}}, [{keys}];",
            words[0],
            words[1],
            words[2],
            words[3]
        );
        for (w, word) in words.into_iter().enumerate() {
            let values: [Reg; 4] = std::array::from_fn(|byte| decoded(k, word, byte));
            for (head, score) in scores.iter().enumerate() {
                let query: [Reg; 4] = regs(k, RegClass::F32);
                put!(
                    k,
                    "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{queries}+{}];",
                    query[0],
                    query[1],
                    query[2],
                    query[3],
                    1024 * head + 16 * w
                );
                for (query, value) in query.iter().zip(&values) {
                    put!(k, "fma.rn.f32 {score}, {query}, {value}, {score};");
                }
            }
        }
        put!(k, "add.u64 {keys}, {keys}, 16;");
        put!(k, "add.u32 {queries}, {queries}, 64;");
        put!(k, "add.u32 {channel}, {channel}, 16;");
        put!(k, "setp.lt.u32 {test}, {channel}, {CHANNELS};");
        put!(k, "@{test} bra score_next;");
    }
    k.label("scored")?;
    // the largest score of a head, and how much each position weighs beside it
    let tops: [Reg; CHUNK_HEADS] = regs(k, RegClass::F32);
    for (top, score) in tops.iter().zip(scores) {
        put!(k, "selp.f32 {top}, {score}, 0fff800000, {stands};");
        warp_most(k, *top);
    }
    // what the warps tell each other takes the place of the queries
    k.line("bar.sync 0;");
    let others = other_warp(k, at, &tops);
    for (top, other) in tops.iter().zip(others) {
        put!(k, "max.NaN.f32 {top}, {top}, {other};");
    }
    for (top, score) in tops.iter().zip(scores) {
        put!(k, "sub.rn.f32 {score}, {score}, {top};");
        let power = emit_exp_of_number(k, score);
        // a score without a number weighs none
        put!(k, "mul.rn.f32 {score}, {score}, 0f00000000;");
        put!(k, "add.rn.f32 {score}, {score}, {power};");
        put!(k, "selp.f32 {score}, {score}, 0f00000000, {stands};");
    }
    let weights = k.reg(RegClass::B32);
    put!(k, "mad.lo.u32 {weights}, {}, 16, {shared};", at.thread);
    let [a, b, c, d] = scores;
    put!(
        k,
        "st.shared.v4.f32 [{weights}+{SCORES}], {{{a}, {b}, {c}, {d}}};"
    );
    k.line("bar.sync 0;");

    // A thread adds four channels of the values over the positions, and what they weigh.
    let spots = k.reg(RegClass::B32);
    put!(k, "mov.u32 {spots}, {shared};");
    let sums: [[Reg; 4]; CHUNK_HEADS] = std::array::from_fn(|_| regs(k, RegClass::F32));
    let mass: [Reg; CHUNK_HEADS] = regs(k, RegClass::F32);
    for sum in sums.as_flattened().iter().chain(&mass) {
        put!(k, "mov.f32 {sum}, 0f00000000;");
    }
    const STEP: usize = 8;
    let word: [Reg; STEP] = regs(k, RegClass::B32);
    let held: [[Reg; CHUNK_HEADS]; STEP] = std::array::from_fn(|_| regs(k, RegClass::F32));
    put!(k, "mov.u32 {channel}, 0;");
    put!(k, "add.u32 {queries}, {shared}, {SCORES};");
    k.label("attend_next")?;
    for i in 0..STEP {
        // a position behind the row's own weighs none, and its thread named the row's
        let key = k.reg(RegClass::B64);
        put!(k, "ld.shared.u64 {key}, [{spots}+{}];", PLACES + 8 * i);
        let value = place(k, key, at.thread, 4);
        put!(k, "ld.global.b32 {}, [{value}+{TO_VALUE}];", word[i]);
        let [a, b, c, d] = held[i];
        put!(
            k,
            "ld.shared.v4.f32 {{{a}, {b}, {c}, {d}}}, [{queries}+{}];",
            16 * i
        );
    }
    for i in 0..STEP {
        let four: [Reg; 4] = std::array::from_fn(|byte| decoded(k, word[i], byte));
        for (head, weight) in held[i].iter().enumerate() {
            for (sum, value) in sums[head].iter().zip(&four) {
                put!(k, "fma.rn.f32 {sum}, {weight}, {value}, {sum};");
            }
            put!(k, "add.rn.f32 {0}, {0}, {weight};", mass[head]);
        }
    }
    put!(k, "add.u32 {spots}, {spots}, {};", 8 * STEP);
    put!(k, "add.u32 {queries}, {queries}, {};", 16 * STEP);
    put!(k, "add.u32 {channel}, {channel}, {STEP};");
    put!(k, "setp.lt.u32 {test}, {channel}, {CHUNK};");
    put!(k, "@{test} bra.uni attend_next;");
    let leads = k.reg(RegClass::Pred);
    put!(k, "setp.eq.u32 {leads}, {}, 0;", at.thread);
    let to = k.reg(RegClass::B64);
    let far = k.reg(RegClass::B64);
    put!(k, "mov.b64 {to}, {record};");
    put!(k, "cvt.u64.u32 {far}, {head_step};");
    for head in 0..CHUNK_HEADS {
        let own = place(k, to, at.thread, 16);
        let [a, b, c, d] = sums[head];
        put!(k, "st.global.v4.f32 [{own}], {{{a}, {b}, {c}, {d}}};");
        put!(
            k,
            "@{leads} st.global.v2.f32 [{to}+{}], {{{}, {}}};",
            4 * CHANNELS,
            tops[head],
            mass[head]
        );
        put!(k, "add.u64 {to}, {to}, {far};");
    }
    Ok(())
}

/// Where the thread's eight bytes lie behind an address of the block's memory.
fn place_shared(k: &mut KernelBuilder, at: &Frame, base: Reg) -> Reg {
    let own = k.reg(RegClass::B32);
    put!(k, "mad.lo.u32 {own}, {}, 8, {base};", at.thread);
    own
}

/// The value of one of the four codes of a word.
fn decoded(k: &mut KernelBuilder, word: Reg, byte: usize) -> Reg {
    let code = k.reg(RegClass::B32);
    let value = k.reg(RegClass::F32);
    put!(k, "shr.u32 {code}, {word}, {};", 8 * byte);
    emit_e4m3_decode_fast(k, value, code);
    value
}

/// Fold the records of a head: what [`attend`] left of a slice into the slice's one, or those of all slices, whose head is rounded
/// to codes, eight tiles.
///
/// `A`: the values of the first record, its maximum with its mass, the codes and the scales of the head's first tile or the values
/// and the maximum of the one record, and the row's choice. `N`: the row, the bytes between two groups of codes and of scales, or
/// zero for one record, the bytes between two records, how many there are, or zero where the row says how many runs `slice` of
/// `slices` has.
pub(super) fn fold(k: &mut KernelBuilder, at: &Frame) -> Result<(), EmitError> {
    const HELD: usize = CHANNELS / THREADS as usize;
    let [record, heads, codes, scales, choice] =
        [0, 1, 2, 3, 4].map(|i| at.address(k, field::A[i]));
    let n: [Reg; 7] = std::array::from_fn(|i| at.number(k, field::N[i]));
    let [row, codes_step, scales_step, step_of, fixed, slice, slices] = n;
    let rows = at.rows;
    let [test, leads] = regs(k, RegClass::Pred);
    put!(k, "setp.ge.u32 {test}, {row}, {rows};");
    put!(k, "@{test} bra.uni over;");
    put!(k, "setp.eq.u32 {leads}, {}, 0;", at.lane);
    let [chunks, index] = regs(k, RegClass::B32);
    put!(k, "mov.u32 {chunks}, {fixed};");
    put!(k, "setp.ne.u32 {test}, {fixed}, 0;");
    put!(k, "@{test} bra.uni fold_counted;");
    let Line { last, .. } = Line::of(k, at, row);
    let (count, _) = slice_seen(k, choice, last, [slice, slices]);
    put!(k, "add.u32 {chunks}, {count}, {};", CHUNK - 1);
    put!(k, "shr.u32 {chunks}, {chunks}, {};", CHUNK.trailing_zeros());
    k.label("fold_counted")?;
    // a row has no number where one of its scores was none or it took none to the cache
    let bad = k.reg(RegClass::B32);
    let spoilt = k.reg(RegClass::Pred);
    put!(k, "ld.global.u32 {bad}, [{choice}+{}];", select::BAD);
    put!(k, "setp.eq.u32 {spoilt}, {bad}, {};", at.stamp);
    let [own, line, far] = regs(k, RegClass::B64);
    put!(k, "cvt.u64.u32 {far}, {step_of};");
    let [top, other, mass] = regs(k, RegClass::F32);
    put!(k, "mov.f32 {top}, 0fff800000;");
    put!(k, "mov.u32 {index}, 0;");
    put!(k, "mov.b64 {line}, {heads};");
    k.label("fold_top")?;
    put!(k, "setp.ge.u32 {test}, {index}, {chunks};");
    put!(k, "@{test} bra.uni fold_topped;");
    put!(k, "ld.global.f32 {other}, [{line}];");
    put!(k, "max.NaN.f32 {top}, {top}, {other};");
    put!(k, "add.u64 {line}, {line}, {far};");
    put!(k, "add.u32 {index}, {index}, 1;");
    put!(k, "bra.uni fold_top;");
    k.label("fold_topped")?;
    // the lane's column of the warp's tiles, which are every other one
    let column = k.reg(RegClass::B32);
    put!(k, "mov.u32 {column}, {};", at.thread);
    let sums: [Reg; HELD] = regs(k, RegClass::F32);
    for sum in sums {
        put!(k, "mov.f32 {sum}, 0f00000000;");
    }
    put!(k, "mov.f32 {mass}, 0f00000000;");
    put!(k, "mov.u32 {index}, 0;");
    put!(k, "mov.b64 {own}, {record};");
    put!(k, "mov.b64 {line}, {heads};");
    k.label("fold_next")?;
    put!(k, "setp.ge.u32 {test}, {index}, {chunks};");
    put!(k, "@{test} bra.uni folded;");
    {
        let from = place(k, own, column, 4);
        let values: [Reg; HELD] = regs(k, RegClass::F32);
        for (t, value) in values.iter().enumerate() {
            put!(k, "ld.global.f32 {value}, [{from}+{}];", 256 * t);
        }
        let [behind, weight] = regs(k, RegClass::F32);
        put!(k, "ld.global.v2.f32 {{{behind}, {weight}}}, [{line}];");
        put!(k, "sub.rn.f32 {behind}, {behind}, {top};");
        let power = emit_exp_of_number(k, behind);
        put!(k, "fma.rn.f32 {mass}, {power}, {weight}, {mass};");
        for (sum, value) in sums.iter().zip(values) {
            put!(k, "fma.rn.f32 {sum}, {power}, {value}, {sum};");
        }
    }
    put!(k, "add.u64 {own}, {own}, {far};");
    put!(k, "add.u64 {line}, {line}, {far};");
    put!(k, "add.u32 {index}, {index}, 1;");
    put!(k, "bra.uni fold_next;");
    k.label("folded")?;
    // one record goes on as it is: a slice without a position has the least of all maxima and weighs nothing
    put!(k, "setp.ne.u32 {test}, {codes_step}, 0;");
    put!(k, "@{test} bra.uni fold_codes;");
    let to = place(k, codes, column, 4);
    for (t, sum) in sums.iter().enumerate() {
        put!(k, "st.global.f32 [{to}+{}], {sum};", 256 * t);
    }
    let first = k.reg(RegClass::Pred);
    put!(k, "setp.eq.u32 {first}, {}, 0;", at.thread);
    put!(
        k,
        "@{first} st.global.v2.f32 [{scales}], {{{top}, {mass}}};"
    );
    put!(k, "bra.uni over;");
    k.label("fold_codes")?;
    put!(k, "div.rn.f32 {mass}, 0f3f800000, {mass};");
    put!(k, "@{spoilt} mov.f32 {mass}, 0f7fc00000;");
    let [group, line_of] = regs(k, RegClass::B32);
    put!(k, "shr.u32 {group}, {row}, 3;");
    put!(k, "and.b32 {line_of}, {row}, 7;");
    let to = step(k, codes, group, codes_step);
    let to = place(k, to, at.warp, TILE_CODES);
    let to = place(k, to, line_of, CELL as usize);
    let to = cell(k, to, at.lane);
    let scale_at = step(k, scales, group, scales_step);
    let scale_at = place(k, scale_at, at.warp, TILE_SCALES);
    let scale_at = place(k, scale_at, line_of, 4);
    for (t, sum) in sums.into_iter().enumerate() {
        put!(k, "mul.rn.f32 {sum}, {sum}, {mass};");
        let most = k.reg(RegClass::F32);
        put!(k, "abs.f32 {most}, {sum};");
        warp_most(k, most);
        let rounding = Rounding::of(k, most);
        let two = rounding.codes(k, sum);
        let own = k.reg(RegClass::B64);
        put!(k, "add.u64 {own}, {to}, {};", 2 * TILE_CODES * t);
        store_codes(k, "", two, own);
        put!(
            k,
            "@{leads} st.global.f32 [{scale_at}+{}], {};",
            2 * TILE_SCALES * t,
            rounding.scale
        );
    }
    Ok(())
}
