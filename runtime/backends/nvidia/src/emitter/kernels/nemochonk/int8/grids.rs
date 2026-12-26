// =============================================================================
// File: grids.rs
// Description: The `IQ1`, `IQ2` and `IQ3` rows as the INT8 tile multiplies them: grid levels looked up in shared memory.
// Example: let blocks = grids.blocks(k, weights, (row, down), t, 0);
// =============================================================================

//! A lane's word of a half block is four columns: one grid index of `IQ3`, or one side of an index over eight columns.
//! The grid lies in shared memory, because a lookup there costs one read, and so do the masks of the types whose seven
//! bits stand for eight signs of even parity.
//!
//! A level of `IQ3_S` is odd, so its negation is the level with every bit but the lowest turned. A level of the others
//! is never zero, so its negation is all bits turned plus one, and no byte carries into the next. `IQ1_S` has the levels
//! -1, 0 and 1, all moved up or all down by an eighth over a block: its codes are `8 v + 1` or `8 v - 1`, and shared
//! memory holds the first.

use super::{Block, Int8Codes, Int8Matrix, Int8Weights, woven};
use crate::emitter::{KernelBuilder, Reg, RegClass};

/// Bytes of the lane table before the masks of seven bits, and before the grid.
const SIGNS: u32 = 4096;
const GRID: u32 = 4224;
/// Bits 0 to 3 of a word times this are the top bits of the product's bytes.
const SPREAD: u32 = 0x1020_4080;

/// A row's two halves of a block, four neighbours a word, and its scales: one, or one a half with the factor that they
/// leave out for codes of sixteen bits.
type Coded = ([Reg; 2], Vec<Reg>, Option<Reg>);

/// Where a lane looks up, and its share of a row's fields.
#[derive(Clone, Copy)]
pub(super) struct Grids {
    /// The lane's side of the first index, and the bytes from one index to the next.
    grid: Reg,
    entry: u32,
    /// The masks of the lane's four of eight signs.
    masks: Reg,
    /// The lane's eight columns of a half's sixteen, and the shift to its signs among those of the half.
    side: Reg,
    shift: Reg,
}

fn regs<const N: usize>(k: &mut KernelBuilder) -> [Reg; N] {
    [0; N].map(|_| k.reg(RegClass::B32))
}

/// A byte of ones for each of the lowest four bits of `signs`, which holds nothing else.
fn mask(k: &mut KernelBuilder, signs: Reg) -> Reg {
    let mask = k.reg(RegClass::B32);
    k.line(format!("mul.lo.u32 {mask}, {signs}, 0x{SPREAD:08x};"));
    k.line(format!("prmt.b32 {mask}, {mask}, 0, 0xba98;"));
    mask
}

/// The bytes of `levels`, none of them zero, negated where `mask` has ones.
fn negated(k: &mut KernelBuilder, levels: Reg, mask: Reg) -> Reg {
    let [ones, codes] = regs(k);
    k.line(format!("and.b32 {ones}, {mask}, 0x01010101;"));
    k.line(format!("xor.b32 {codes}, {levels}, {mask};"));
    k.line(format!("add.u32 {codes}, {codes}, {ones};"));
    codes
}

impl Grids {
    /// Copy the encoding's part of the lane table `from` to `at` bytes behind the start of shared memory. A thread of
    /// the block's 128 takes its share, so the block must meet before anyone looks up.
    pub(super) fn new(
        k: &mut KernelBuilder,
        weights: Int8Weights,
        [from, thread, t]: [Reg; 3],
        at: u32,
    ) -> Self {
        let bytes = weights.grid()[0];
        let share = bytes / 128;
        let [grid, masks, side, shift, to, own] = regs(k);
        // a second group of warps writes the same bytes again
        k.line(format!("and.b32 {own}, {thread}, 127;"));
        let thread = own;
        let source = k.reg(RegClass::B64);
        k.line(format!("mov.u32 {grid}, smem;"));
        k.line(format!("add.u32 {grid}, {grid}, {at};"));
        k.line(format!("mad.lo.u32 {to}, {thread}, {share}, {grid};"));
        k.line(format!("mad.wide.u32 {source}, {thread}, {share}, {from};"));
        let many = (share / 4).min(4);
        for at in (0..share).step_by(16) {
            let words: Vec<Reg> = (0..many).map(|_| k.reg(RegClass::B32)).collect();
            let names: Vec<_> = words.iter().map(ToString::to_string).collect();
            let names = names.join(", ");
            k.line(format!(
                "ld.global.v{many}.b32 {{{names}}}, [{source}+{}];",
                GRID + at
            ));
            for word in words.iter().filter(|_| weights == Int8Weights::Iq1S) {
                k.line(format!("shl.b32 {word}, {word}, 3;"));
                k.line(format!(
                    "lop3.b32 {word}, {word}, 0xf8f8f8f8, 0x01010101, 0xea;"
                ));
            }
            k.line(format!("st.shared.v{many}.b32 [{to}+{at}], {{{names}}};"));
        }
        k.line(format!("shr.u32 {side}, {t}, 1;"));
        k.line(format!("and.b32 {shift}, {t}, 1;"));
        k.line(format!("mad.lo.u32 {masks}, {shift}, 512, {grid};"));
        k.line(format!("add.u32 {masks}, {masks}, {bytes};"));
        k.line(format!("shl.b32 {shift}, {shift}, 2;"));
        if weights.grid()[1] > bytes {
            let [signs, four] = regs(k);
            k.line(format!("mad.wide.u32 {source}, {thread}, 1, {from};"));
            k.line(format!("ld.global.u8 {signs}, [{source}+{SIGNS}];"));
            k.line(format!("mad.lo.u32 {to}, {thread}, 4, {grid};"));
            for half in 0..2 {
                k.line(format!("bfe.u32 {four}, {signs}, {}, 4;", 4 * half));
                let mask = mask(k, four);
                k.line(format!(
                    "st.shared.b32 [{to}+{}], {mask};",
                    bytes + 512 * half
                ));
            }
            // from here on the shift to the lane's seven bits of fourteen
            k.line(format!("mul.lo.u32 {shift}, {side}, 7;"));
        }
        let entry = match weights {
            Int8Weights::Iq3S | Int8Weights::Iq3Xxs => 4,
            _ => 8,
        };
        if entry == 8 {
            let own = k.reg(RegClass::B32);
            k.line(format!("and.b32 {own}, {t}, 1;"));
            k.line(format!("mad.lo.u32 {grid}, {own}, 4, {grid};"));
        }
        Self {
            grid,
            entry,
            masks,
            side,
            shift,
        }
    }

    /// The levels of a grid index.
    fn levels(&self, k: &mut KernelBuilder, index: Reg) -> Reg {
        let [at, levels] = regs(k);
        k.line(format!(
            "mad.lo.u32 {at}, {index}, {}, {};",
            self.entry, self.grid
        ));
        k.line(format!("ld.shared.b32 {levels}, [{at}];"));
        levels
    }

    /// The levels of `index` under the signs that the lowest seven bits of `signs` stand for.
    fn signed(&self, k: &mut KernelBuilder, index: Reg, signs: Reg) -> Reg {
        let levels = self.levels(k, index);
        let [at, mask] = regs(k);
        k.line(format!("mad.lo.u32 {at}, {signs}, 4, {};", self.masks));
        k.line(format!("ld.shared.b32 {mask}, [{at}];"));
        negated(k, levels, mask)
    }

    /// Blocks `2 pair` and `2 pair + 1` of a unit whose row `g` starts at `row` in shared memory, with `g + 8` behind it
    /// by `down` bytes.
    pub(super) fn blocks(
        &self,
        k: &mut KernelBuilder,
        matrix: Int8Matrix,
        (row, down): (Reg, u32),
        t: Reg,
        pair: u32,
    ) -> [Block; 2] {
        let weights = matrix.weights;
        let [own, near] = regs(k);
        k.line(format!("add.u32 {own}, {row}, {t};"));
        k.line(format!("add.u32 {near}, {row}, {};", self.side));
        let rows = [0, down].map(|down| match weights {
            Int8Weights::Iq3S => self.iq3_s(k, [row, own, near, t], down, pair),
            Int8Weights::Iq2S => self.iq2_s(k, matrix.codes, [row, near], down, pair),
            Int8Weights::Iq2Xs => self.iq2_xs(k, matrix.codes, row, down, pair),
            Int8Weights::Iq1S => self.iq1_s(k, [row, near], down, pair),
            _ => self.sevens(k, weights, [row, own, near], down, pair),
        });
        [0, 1].map(|b: usize| {
            let [(first, w, factor), (last, v, other)] = [&rows[0][b], &rows[1][b]];
            let scales: Vec<_> = w.iter().zip(v).map(|(&w, &v)| [w, v]).collect();
            // under a scale a half its columns stay together
            let [first, last] = [first, last].map(|halves| match scales.len() {
                1 => woven(k, *halves),
                _ => *halves,
            });
            Block {
                codes: [first[0], last[0], first[1], last[1]],
                scales,
                factor: factor.zip(*other).map(|(first, last)| [first, last]),
                least: None,
            }
        })
    }

    /// The scale of a block: the odd multiplier that `level` counts, times the unit's `factor` where it is given.
    fn scale(k: &mut KernelBuilder, level: Reg, factor: Option<Reg>) -> Reg {
        let bits = k.reg(RegClass::B32);
        let scale = k.reg(RegClass::F32);
        k.line(format!("mad.lo.u32 {bits}, {level}, 2, 0x4b000001;"));
        k.line(format!("mov.b32 {scale}, {bits};"));
        k.line(format!("sub.rn.f32 {scale}, {scale}, 0f4b000000;"));
        if let Some(factor) = factor {
            k.line(format!("mul.rn.f32 {scale}, {scale}, {factor};"));
        }
        scale
    }

    /// The unit's factor over `part`, a power of two.
    fn factor(k: &mut KernelBuilder, row: Reg, down: u32, part: u32) -> Reg {
        let half = k.reg(RegClass::B16);
        let factor = k.reg(RegClass::F32);
        k.line(format!("ld.shared.b16 {half}, [{row}+{down}];"));
        k.line(format!("cvt.f32.f16 {factor}, {half};"));
        if part > 1 {
            let part = (1. / part as f32).to_bits();
            k.line(format!("mul.rn.f32 {factor}, {factor}, 0f{part:08x};"));
        }
        factor
    }

    /// Two blocks of an `IQ3_S` row: eight index bytes a block, a byte of their ninth bits, a bit a sign and four bits of
    /// the scale.
    fn iq3_s(
        &self,
        k: &mut KernelBuilder,
        [row, own, near, t]: [Reg; 4],
        down: u32,
        pair: u32,
    ) -> [Coded; 2] {
        let factor = Self::factor(k, row, down, 1);
        let [tops, levels] = regs(k);
        k.line(format!(
            "ld.shared.u16 {tops}, [{row}+{}];",
            down + 66 + 2 * pair
        ));
        k.line(format!("shr.u32 {tops}, {tops}, {t};"));
        k.line(format!(
            "ld.shared.u8 {levels}, [{row}+{}];",
            down + 106 + pair
        ));
        [0, 1].map(|b| {
            let codes = [0, 1].map(|half| {
                let [index, top, signs] = regs(k);
                let block = 2 * pair + b;
                k.line(format!(
                    "ld.shared.u8 {index}, [{own}+{}];",
                    down + 2 + 8 * block + 4 * half
                ));
                k.line(format!(
                    "ld.shared.u8 {signs}, [{near}+{}];",
                    down + 74 + 4 * block + 2 * half
                ));
                let bit = 8 * b + 4 * half;
                let (shift, by) = if bit < 8 {
                    ("shl.b32", 8 - bit)
                } else {
                    ("shr.u32", bit - 8)
                };
                k.line(format!("{shift} {top}, {tops}, {by};"));
                k.line(format!("lop3.b32 {index}, {index}, {top}, 256, 0xf8;"));
                let levels = self.levels(k, index);
                k.line(format!("bfe.u32 {signs}, {signs}, {}, 4;", self.shift));
                let mask = mask(k, signs);
                let codes = k.reg(RegClass::B32);
                k.line(format!(
                    "lop3.b32 {codes}, {levels}, {mask}, 0xfefefefe, 0x78;"
                ));
                codes
            });
            let level = k.reg(RegClass::B32);
            k.line(format!("bfe.u32 {level}, {levels}, {}, 4;", 4 * b));
            (codes, vec![Self::scale(k, level, Some(factor))], None)
        })
    }

    /// Two blocks of an `IQ3_XXS` or `IQ2_XXS` row: eight index bytes a block or four, and a word of four times seven bits
    /// of signs under four bits of the scale. A level is a quarter of its grid value, or an eighth.
    fn sevens(
        &self,
        k: &mut KernelBuilder,
        weights: Int8Weights,
        [row, own, near]: [Reg; 3],
        down: u32,
        pair: u32,
    ) -> [Coded; 2] {
        // the bytes of a half's indices and where the lane's lies, where the words lie, and what a level is a part of
        let (indices, from, [word_at, word_step], part) = match weights {
            Int8Weights::Iq3Xxs => (4, own, [66, 4], 4),
            _ => (2, near, [6, 8], 8),
        };
        let factor = Self::factor(k, row, down, part);
        [0, 1].map(|b| {
            let block = 2 * pair + b;
            let halves = [0, 2].map(|at| {
                let half = k.reg(RegClass::B16);
                k.line(format!(
                    "ld.shared.b16 {half}, [{row}+{}];",
                    down + word_at + word_step * block + at
                ));
                half
            });
            let [word, own_signs] = regs(k);
            k.line(format!("mov.b32 {word}, {{{}, {}}};", halves[0], halves[1]));
            k.line(format!("shr.u32 {own_signs}, {word}, {};", self.shift));
            let codes = [0, 1].map(|half| {
                let [index, signs] = regs(k);
                k.line(format!(
                    "ld.shared.u8 {index}, [{from}+{}];",
                    down + 2 + 8 * block + indices * half
                ));
                k.line(format!("bfe.u32 {signs}, {own_signs}, {}, 7;", 14 * half));
                self.signed(k, index, signs)
            });
            let level = k.reg(RegClass::B32);
            k.line(format!("shr.u32 {level}, {word}, 28;"));
            (codes, vec![Self::scale(k, level, Some(factor))], None)
        })
    }

    /// The scales of a block's halves, four bits each of the byte `at` bytes behind `row`, and `factor` where `by` leaves
    /// it out of them.
    fn halves(
        k: &mut KernelBuilder,
        by: Int8Codes,
        row: Reg,
        at: u32,
        factor: Reg,
    ) -> (Vec<Reg>, Option<Reg>) {
        let (within, behind) = match by {
            Int8Codes::Eight => (Some(factor), None),
            Int8Codes::Sixteen => (None, Some(factor)),
        };
        let both = k.reg(RegClass::B32);
        k.line(format!("ld.shared.u8 {both}, [{row}+{at}];"));
        let scales = [0, 4].map(|from| {
            let level = k.reg(RegClass::B32);
            k.line(format!("bfe.u32 {level}, {both}, {from}, 4;"));
            Self::scale(k, level, within)
        });
        (scales.to_vec(), behind)
    }

    /// Two blocks of an `IQ2_XS` row: a halfword for eight columns, nine bits of index under seven of signs. A level is an
    /// eighth of its grid value.
    fn iq2_xs(
        &self,
        k: &mut KernelBuilder,
        by: Int8Codes,
        row: Reg,
        down: u32,
        pair: u32,
    ) -> [Coded; 2] {
        let factor = Self::factor(k, row, down, 8);
        let own = k.reg(RegClass::B32);
        k.line(format!("mad.lo.u32 {own}, {}, 2, {row};", self.side));
        [0, 1].map(|b| {
            let block = 2 * pair + b;
            let codes = [0, 1].map(|half| {
                let [both, index, signs] = regs(k);
                let at = down + 2 + 8 * block + 4 * half;
                k.line(format!("ld.shared.u16 {both}, [{own}+{at}];"));
                k.line(format!("and.b32 {index}, {both}, 511;"));
                k.line(format!("shr.u32 {signs}, {both}, 9;"));
                self.signed(k, index, signs)
            });
            let (scales, factor) = Self::halves(k, by, row, down + 66 + block, factor);
            (codes, scales, factor)
        })
    }

    /// The grid index of the lane's eight columns: the byte `at` bytes behind `from`, and above it `bits` of `tops` that
    /// the lane has moved to its lowest ones.
    fn index(k: &mut KernelBuilder, from: Reg, at: u32, tops: Reg, [bit, bits]: [u32; 2]) -> Reg {
        let [index, top] = regs(k);
        k.line(format!("ld.shared.u8 {index}, [{from}+{at}];"));
        k.line(format!("bfe.u32 {top}, {tops}, {bit}, {bits};"));
        k.line(format!("mad.lo.u32 {index}, {top}, 256, {index};"));
        index
    }

    /// Two blocks of an `IQ2_S` row: four index bytes a block, a bit a sign, and a byte with two more bits of each index.
    /// A level is an eighth of its grid value.
    fn iq2_s(
        &self,
        k: &mut KernelBuilder,
        by: Int8Codes,
        [row, near]: [Reg; 2],
        down: u32,
        pair: u32,
    ) -> [Coded; 2] {
        let factor = Self::factor(k, row, down, 8);
        let skip = k.reg(RegClass::B32);
        k.line(format!("shl.b32 {skip}, {}, 1;", self.side));
        [0, 1].map(|b| {
            let block = 2 * pair + b;
            let tops = k.reg(RegClass::B32);
            k.line(format!(
                "ld.shared.u8 {tops}, [{row}+{}];",
                down + 66 + block
            ));
            k.line(format!("shr.u32 {tops}, {tops}, {skip};"));
            let codes = [0, 1].map(|half| {
                let at = down + 2 + 4 * block + 2 * half;
                let index = Self::index(k, near, at, tops, [4 * half, 2]);
                let levels = self.levels(k, index);
                let signs = k.reg(RegClass::B32);
                k.line(format!("ld.shared.u8 {signs}, [{near}+{}];", at + 32));
                k.line(format!("bfe.u32 {signs}, {signs}, {}, 4;", self.shift));
                let mask = mask(k, signs);
                negated(k, levels, mask)
            });
            let (scales, factor) = Self::halves(k, by, row, down + 74 + block, factor);
            (codes, scales, factor)
        })
    }

    /// Two blocks of an `IQ1_S` row: four index bytes a block and a halfword with three more bits of each index, three
    /// bits of the scale and the direction in which the levels are moved. A code is eight times a moved level.
    fn iq1_s(
        &self,
        k: &mut KernelBuilder,
        [row, near]: [Reg; 2],
        down: u32,
        pair: u32,
    ) -> [Coded; 2] {
        let factor = Self::factor(k, row, down, 8);
        let skip = k.reg(RegClass::B32);
        k.line(format!("mul.lo.u32 {skip}, {}, 3;", self.side));
        [0, 1].map(|b| {
            let block = 2 * pair + b;
            let [half_word, tops, less, level] = regs(k);
            k.line(format!(
                "ld.shared.u16 {half_word}, [{row}+{}];",
                down + 34 + 2 * block
            ));
            k.line(format!("shr.u32 {tops}, {half_word}, {skip};"));
            // two in every byte where the levels are moved down
            k.line(format!("shr.u32 {less}, {half_word}, 15;"));
            k.line(format!("mul.lo.u32 {less}, {less}, 0x02020202;"));
            let codes = [0, 1].map(|half| {
                let at = down + 2 + 4 * block + 2 * half;
                let index = Self::index(k, near, at, tops, [6 * half, 3]);
                let up = self.levels(k, index);
                let codes = k.reg(RegClass::B32);
                // no byte borrows from the next while its top bit is set, which is put right behind
                k.line(format!("or.b32 {codes}, {up}, 0x80808080;"));
                k.line(format!("sub.u32 {codes}, {codes}, {less};"));
                k.line(format!(
                    "lop3.b32 {codes}, {codes}, {up}, 0x80808080, 0xd2;"
                ));
                codes
            });
            k.line(format!("bfe.u32 {level}, {half_word}, 12, 3;"));
            (codes, vec![Self::scale(k, level, Some(factor))], None)
        })
    }
}
