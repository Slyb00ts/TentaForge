// =============================================================================
// File: nibbles.rs
// Description: `Q4_K`, `Q5_K` and `IQ4_XS` rows as the INT8 tile multiplies them: 128 columns a stage, a scale every 32.
// Example: let held = read(k, weights, &fields, [t, odd], down); let pair = blocks(k, weights, &held, 0);
// =============================================================================

//! A code of the `K` types stands for itself and its block has a minimum, which the tile takes off by the sum of the
//! activation codes. 64 columns share 32 bytes, so the two blocks of a pair are woven in one step. A code of `IQ4_XS`
//! names one of sixteen literal levels, and its byte `i` holds columns `i` and `i + 16`, the order of a row of codes.

use super::{Block, Int8Weights, woven};
use crate::emitter::{KernelBuilder, Reg, RegClass};

/// The levels of `IQ4_XS` (`ggml-iq4-literal-codebook`), four signed bytes a word: the eight below zero, then the others.
const LEVELS: [u32; 4] = [0xbfad_9881, 0xf6ea_ddcf, 0x2619_0d01, 0x7159_4535];

/// One row in a stage.
struct Row {
    /// The unit's factor of the scales, and the negated one of the minimums.
    factor: Reg,
    least: Reg,
    /// The six-bit scales of the stage's four blocks and their minimums, a byte each. For `IQ4_XS` the scales' low four
    /// bits, a nibble each, and their top two.
    scales: Reg,
    others: Reg,
    /// The fifth bits of `Q5_K` codes, woven: bits 0 to 3 of a byte are those of the stage's four blocks.
    tops: Option<[Reg; 2]>,
}

/// What a lane keeps of a stage between its two pairs of blocks: its two rows, and where its codes start in the first.
pub(super) struct Held {
    rows: [Row; 2],
    codes: Reg,
    down: u32,
}

fn regs<const N: usize>(k: &mut KernelBuilder) -> [Reg; N] {
    [0; N].map(|_| k.reg(RegClass::B32))
}

fn read_word(k: &mut KernelBuilder, at: Reg, behind: u32) -> Reg {
    let word = k.reg(RegClass::B32);
    k.line(format!("ld.shared.b32 {word}, [{at}+{behind}];"));
    word
}

fn half(k: &mut KernelBuilder, at: Reg, behind: u32) -> Reg {
    let half = k.reg(RegClass::B16);
    let value = k.reg(RegClass::F32);
    k.line(format!("ld.shared.b16 {half}, [{at}+{behind}];"));
    k.line(format!("cvt.f32.f16 {value}, {half};"));
    value
}

/// The byte `i` of `word` less `bias`, times `factor`.
pub(super) fn scaled(k: &mut KernelBuilder, word: Reg, i: usize, bias: u32, factor: Reg) -> Reg {
    let scale = k.reg(RegClass::F32);
    let select = 0x7650 + i;
    k.line(format!(
        "prmt.b32 {scale}, {word}, 0x4b000000, 0x{select:04x};"
    ));
    k.line(format!(
        "sub.rn.f32 {scale}, {scale}, 0f{:08x};",
        0x4b00_0000 + bias
    ));
    k.line(format!("mul.rn.f32 {scale}, {scale}, {factor};"));
    scale
}

/// The six-bit numbers of blocks 0 to 3 are the low bits of `low`'s bytes. Those of blocks 4 to 7 have their low four
/// bits in `rest`, moved down by `shift`, and their top two in `low`'s. `second` says which four a stage has.
pub(super) fn sixes(k: &mut KernelBuilder, [low, rest]: [Reg; 2], shift: u32, second: Reg) -> Reg {
    let [last, tops, own] = regs(k);
    k.line(format!("shr.u32 {tops}, {low}, 2;"));
    k.line(format!("shr.u32 {last}, {rest}, {shift};"));
    // the first operand where the mask has ones, the second elsewhere
    k.line(format!(
        "lop3.b32 {last}, {last}, {tops}, 0x0f0f0f0f, 0xe4;"
    ));
    k.line(format!("selp.b32 {own}, {last}, {low}, {second};"));
    k.line(format!("and.b32 {own}, {own}, 0x3f3f3f3f;"));
    own
}

/// Read what both pairs of a stage share. `fields` are the row's fields in shared memory, rows eight apart lie `down`
/// bytes apart, and `odd` is one in the second stage of a unit.
pub(super) fn read(
    k: &mut KernelBuilder,
    weights: Int8Weights,
    fields: &[Reg],
    [t, odd]: [Reg; 2],
    down: u32,
) -> Held {
    let head = fields[0];
    let [codes, from, shift] = regs(k);
    let last = fields[fields.len() - 1];
    k.line(format!("mad.lo.u32 {codes}, {t}, 4, {last};"));
    let second = k.reg(RegClass::Pred);
    k.line(format!("setp.ne.u32 {second}, {odd}, 0;"));
    let rows = [0, down].map(|down| {
        let factor = half(k, head, down);
        if weights == Int8Weights::Iq4Xs {
            let [scales, others] = regs(k);
            k.line(format!("mad.lo.u32 {from}, {odd}, 2, {head};"));
            k.line(format!("ld.shared.u16 {scales}, [{from}+{}];", down + 4));
            k.line(format!("add.u32 {from}, {head}, {odd};"));
            k.line(format!("ld.shared.u8 {others}, [{from}+{}];", down + 2));
            return Row {
                factor,
                least: factor,
                scales,
                others,
                tops: None,
            };
        }
        let least = half(k, head, down + 2);
        k.line(format!("neg.f32 {least}, {least};"));
        let [first, middle, rest] = [4, 8, 12].map(|at| read_word(k, head, down + at));
        let tops = (weights == Int8Weights::Q5K).then(|| {
            k.line(format!("shl.b32 {shift}, {odd}, 2;"));
            k.line(format!("mad.lo.u32 {from}, {t}, 4, {};", fields[1]));
            let halves = [0, 16].map(|at| read_word(k, from, down + at));
            woven(k, halves).map(|word| {
                k.line(format!("shr.u32 {word}, {word}, {shift};"));
                word
            })
        });
        Row {
            factor,
            least,
            scales: sixes(k, [first, rest], 0, second),
            others: sixes(k, [middle, rest], 4, second),
            tops,
        }
    });
    Held { rows, codes, down }
}

/// The levels that the four nibbles in the lowest bits of `picks` name.
pub(super) fn levels(k: &mut KernelBuilder, picks: Reg) -> Reg {
    let [others, low, high, mask, levels] = regs(k);
    // the third bit of a selector would answer a byte's sign: the lower table's turn it into ones that the mask drops
    k.line(format!("xor.b32 {others}, {picks}, 0x8888;"));
    for (to, by, [a, b]) in [
        (low, picks, [LEVELS[0], LEVELS[1]]),
        (high, others, [LEVELS[2], LEVELS[3]]),
    ] {
        k.line(format!("prmt.b32 {to}, 0x{a:08x}, 0x{b:08x}, {by};"));
    }
    k.line(format!("shr.u32 {mask}, {picks}, 3;"));
    k.line(format!("and.b32 {mask}, {mask}, 0x1111;"));
    k.line(format!("prmt.b32 {mask}, 0x0000ff00, 0, {mask};"));
    k.line(format!("lop3.b32 {levels}, {high}, {low}, {mask}, 0xe4;"));
    levels
}

/// The codes of a row's two blocks of `pair`, woven.
fn codes(
    k: &mut KernelBuilder,
    weights: Int8Weights,
    (row, own): (&Row, Reg),
    behind: u32,
    pair: u32,
) -> [[Reg; 2]; 2] {
    if weights == Int8Weights::Iq4Xs {
        return [0, 1].map(|b| {
            let picks = read_word(k, own, behind + 16 * (2 * pair + b));
            let others = k.reg(RegClass::B32);
            k.line(format!("shr.u32 {others}, {picks}, 16;"));
            [picks, others].map(|picks| levels(k, picks))
        });
    }
    let halves = [0, 16].map(|half| read_word(k, own, behind + 32 * pair + half));
    let both = woven(k, halves);
    [0, 1].map(|b| {
        [0, 1].map(|i: usize| {
            let codes = k.reg(RegClass::B32);
            let from = if b == 0 {
                both[i]
            } else {
                k.line(format!("shr.u32 {codes}, {}, 4;", both[i]));
                codes
            };
            k.line(format!("and.b32 {codes}, {from}, 0x0f0f0f0f;"));
            if let Some(tops) = row.tops {
                let top = k.reg(RegClass::B32);
                k.line(format!("shl.b32 {top}, {}, {};", tops[i], 4 - 2 * pair - b));
                k.line(format!(
                    "lop3.b32 {codes}, {top}, 0x10101010, {codes}, 0xea;"
                ));
            }
            codes
        })
    })
}

/// Blocks `2 pair` and `2 pair + 1` of the stage.
pub(super) fn blocks(
    k: &mut KernelBuilder,
    weights: Int8Weights,
    held: &Held,
    pair: u32,
) -> [Block; 2] {
    let [first, last] = [0, 1].map(|i: usize| {
        codes(
            k,
            weights,
            (&held.rows[i], held.codes),
            i as u32 * held.down,
            pair,
        )
    });
    [0, 1].map(|side: usize| {
        let b = 2 * pair as usize + side;
        let (first, last) = (first[side], last[side]);
        let scales = held.rows.each_ref().map(|row| {
            if weights != Int8Weights::Iq4Xs {
                return scaled(k, row.scales, b, 0, row.factor);
            }
            let [level, top] = regs(k);
            k.line(format!("bfe.u32 {level}, {}, {}, 4;", row.scales, 4 * b));
            k.line(format!("bfe.u32 {top}, {}, {}, 2;", row.others, 2 * b));
            k.line(format!("mad.lo.u32 {level}, {top}, 16, {level};"));
            scaled(k, level, 0, 32, row.factor)
        });
        let least = (weights != Int8Weights::Iq4Xs).then(|| {
            // Ones, whatever the codes are. The assembler cannot know it: products with a constant hang on the tokens
            // alone, and it would run a whole stage's first and hold every sum in registers.
            let ones = k.reg(RegClass::B32);
            k.line(format!("or.b32 {ones}, {}, 0x01010101;", first[0]));
            k.line(format!("min.u32 {ones}, {ones}, 0x01010101;"));
            let rows = held.rows.each_ref();
            (ones, rows.map(|row| scaled(k, row.others, b, 0, row.least)))
        });
        Block {
            codes: [first[0], last[0], first[1], last[1]],
            scales: vec![scales],
            factor: None,
            least,
        }
    })
}
