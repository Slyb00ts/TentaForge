// =============================================================================
// File: six.rs
// Description: `Q6_K` rows as the INT8 tile multiplies them: 128 columns a stage, a scale every sixteen.
// Example: let blocks = blocks(k, rows, lane, pitch, pair, &mut held);
// =============================================================================

//! A unit of 256 columns holds the low nibbles of its codes, their top two bits, sixteen signed scales and an FP16
//! factor. A code `q` stands for `q - 32`. The program multiplies `4 q - 128`, which is one shift and two selects from
//! the file's bits, and takes a quarter of the factor, so the product is the same number.

use super::{Block, Int8Codes};
use crate::emitter::{KernelBuilder, Reg, RegClass};

/// Registers of one row in a stage: four words of low nibbles, two of top bits and a quarter of the factor.
struct Row {
    low: [Reg; 4],
    tops: [Reg; 2],
    factor: Reg,
}

/// What a lane keeps of a stage between its two pairs of blocks: its two rows and where the stage's scales start.
pub(super) struct Held {
    rows: [Row; 2],
    scales: Reg,
}

/// The word `at` bytes behind the place `from`, a multiple of four, that starts `skew` bits behind a word.
fn word(k: &mut KernelBuilder, [from, skew]: [Reg; 2], at: u32) -> Reg {
    let [low, high, word] = [0; 3].map(|_| k.reg(RegClass::B32));
    k.line(format!("ld.shared.b32 {low}, [{from}+{at}];"));
    k.line(format!("ld.shared.b32 {high}, [{from}+{}];", at + 4));
    k.line(format!("shf.r.wrap.b32 {word}, {low}, {high}, {skew};"));
    word
}

/// The lane's first word of a field that starts at any halfword, and the bits that it starts behind that word.
fn aligned(k: &mut KernelBuilder, field: Reg, t: Reg) -> [Reg; 2] {
    let [from, skew] = [0; 2].map(|_| k.reg(RegClass::B32));
    k.line(format!("and.b32 {from}, {field}, 0xfffffffc;"));
    k.line(format!("mad.lo.u32 {from}, {t}, 4, {from};"));
    k.line(format!("and.b32 {skew}, {field}, 2;"));
    k.line(format!("shl.b32 {skew}, {skew}, 3;"));
    [from, skew]
}

/// Read what both pairs of a stage share. `fields` are the row's fields in shared memory, rows eight apart lie `down`
/// bytes apart, and `odd` is one in the second stage of a unit.
pub(super) fn read(k: &mut KernelBuilder, fields: &[Reg], [t, odd]: [Reg; 2], down: u32) -> Held {
    let nibbles = aligned(k, fields[0], t);
    let bits = aligned(k, fields[1], t);
    let rows = [0, down].map(|down| {
        let low = [0, 16, 32, 48].map(|at| word(k, nibbles, down + at));
        let tops = [0, 16].map(|at| word(k, bits, down + at));
        let half = k.reg(RegClass::B16);
        let factor = k.reg(RegClass::F32);
        k.line(format!(
            "ld.shared.b16 {half}, [{}+{}];",
            fields[2],
            down + 16
        ));
        k.line(format!("cvt.f32.f16 {factor}, {half};"));
        k.line(format!("mul.rn.f32 {factor}, {factor}, 0f3e800000;"));
        Row { low, tops, factor }
    });
    let scales = k.reg(RegClass::B32);
    k.line(format!("mad.lo.u32 {scales}, {odd}, 8, {};", fields[2]));
    Held { rows, scales }
}

/// Four codes less 32, times four, a byte each: the nibbles of `low` at the height that block `b` of the stage has them
/// and its two bits of `tops`.
pub(super) fn codes(k: &mut KernelBuilder, low: Reg, tops: Reg, b: u32) -> Reg {
    let [nibbles, bits, codes] = [0; 3].map(|_| k.reg(RegClass::B32));
    let shift = if b < 2 { "shl.b32" } else { "shr.u32" };
    k.line(format!("{shift} {nibbles}, {low}, 2;"));
    k.line(format!("shl.b32 {bits}, {tops}, {};", 6 - 2 * b));
    // the top bits' upper one is the sign once 128 is taken off
    k.line(format!(
        "lop3.b32 {bits}, {bits}, 0xc0c0c0c0, 0x80808080, 0x6a;"
    ));
    k.line(format!(
        "lop3.b32 {codes}, {nibbles}, 0x3c3c3c3c, {bits}, 0xea;"
    ));
    codes
}

/// Blocks `2 pair` and `2 pair + 1` of the stage, for activations in codes `by`.
pub(super) fn blocks(
    k: &mut KernelBuilder,
    by: Int8Codes,
    held: &Held,
    (down, pair): (u32, u32),
) -> [Block; 2] {
    let factors = held.rows.each_ref().map(|row| row.factor);
    let whole = by == Int8Codes::Eight;
    // a row's four scales of the pair, two for each block
    let scales = [0, 1].map(|row: usize| {
        let halves = [0, 2].map(|at| {
            let half = k.reg(RegClass::B16);
            let at = down * row as u32 + 4 * pair + at;
            k.line(format!("ld.shared.b16 {half}, [{}+{at}];", held.scales));
            half
        });
        let word = k.reg(RegClass::B32);
        k.line(format!("mov.b32 {word}, {{{}, {}}};", halves[0], halves[1]));
        k.line(format!("xor.b32 {word}, {word}, 0x80808080;"));
        [0, 1, 2, 3].map(|byte| {
            let scale = k.reg(RegClass::F32);
            k.line(format!(
                "prmt.b32 {scale}, {word}, 0x4b000000, 0x{:04x};",
                0x7650 + byte
            ));
            k.line(format!("sub.rn.f32 {scale}, {scale}, 0f4b000080;"));
            if whole {
                k.line(format!("mul.rn.f32 {scale}, {scale}, {};", factors[row]));
            }
            scale
        })
    });
    [0, 1].map(|side: usize| {
        let b = 2 * pair + side as u32;
        let [first, last] = held
            .rows
            .each_ref()
            .map(|row| [0, 1].map(|half| codes(k, row.low[2 * side + half], row.tops[half], b)));
        Block {
            codes: [first[0], last[0], first[1], last[1]],
            scales: [0, 1]
                .map(|half| scales.map(|row| row[2 * side + half]))
                .to_vec(),
            factor: (!whole).then_some(factors),
            least: None,
        }
    })
}
