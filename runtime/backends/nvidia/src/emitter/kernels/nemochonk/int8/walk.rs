// =============================================================================
// File: walk.rs
// Description: A few decode rows over whole matrices where every thread keeps its columns and goes down the rows.
// Example: let kernel = program(target, matrix, 3072, Int8Out::Plain)?;
// =============================================================================

//! A lone row leaves the matrix units nothing to share: its product is as fast as the weights come, and so is that of up to
//! four rows. This program asks for them in the largest pieces. The threads of a block code the row together. Then each has the codes of 64 columns in its
//! registers, two blocks of 32, and takes the exact integer sums of its columns in one row after the other. The block queues
//! copies of whole rows of a matrix, the bytes behind one another, into a ring in shared memory, the first ones before it
//! codes and the next ones before it multiplies. The sums of a row's blocks meet in shared memory, where a lane of the block's last warp enters them into the
//! running sum in ascending order of the columns, while the other warps have the next rows.
//!
//! **Numerics.** Those of the lone tile (`int8`): the integers are exact and join in FP32 with one rounding, and the running
//! sum has the same operands in the same order. So a row's bits do not depend on which of the two programs ran.

use super::super::super::mxfp4_gemm_s8::{decode_paired, int8_tables, mask_sources, scale_factor};
use super::{
    Int8Codes, Int8Form, Int8Matrix, Int8Out, Int8Weights, MOST_PARTS, MOST_WALKED, ROWS,
    block_scale, code, larger, member, nibbles, six,
};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, Target};

pub(super) mod coarse;

/// Columns of a thread, two blocks of 32.
const OWN: u32 = 64;
/// Most blocks that a unit of the card holds at once. A launch has no more, so that no matrix waits for a second wave of
/// blocks, and its blocks are as high as that takes.
const RESIDENT: u32 = 2;
/// Most rows side by side: no matrix has fewer.
const MOST_SIDE: u32 = ROWS;
/// Threads that a block has at least, over as many rows side by side as that takes.
const LEAST: u32 = 128;
/// Pairs of factors that a turn of the running sum adds.
const JOIN: u32 = 16;
/// Bytes of a block's codes in shared memory: its eight words of low bytes and of high ones, and its scale.
const CODED: u32 = 80;
/// Bytes of shared memory that a block keeps to where it holds the codes of several tokens at once, so that a unit has two
/// blocks. The tokens past it are coded behind the others.
const ROOM: u32 = 48 << 10;

/// How the threads of a block share its rows.
#[derive(Clone, Copy)]
pub(super) struct Walk {
    stride: u32,
    columns: u32,
    /// Threads of a row.
    across: u32,
    /// Rows side by side.
    pub(super) side: u32,
    tokens: u32,
    /// Blocks that a unit holds at once.
    resident: u32,
    /// Turns whose rows the ring holds, the one that the block multiplies and those on their way. A power of two.
    depth: u32,
}

/// Whether a warp's registers have room for the codes of so many tokens beside so many other warps on a unit. Each of the
/// unit's four parts holds 512 registers of a warp, and a warp takes 255 of them at most.
const fn holds(warps: u32, tokens: u32) -> bool {
    48 + 40 * tokens <= 512 / warps.div_ceil(4)
}

impl Walk {
    pub(super) const fn of(weights: Int8Weights, columns: u32, tokens: u32) -> Option<Self> {
        let Some(stride) = weights.stride(columns) else {
            return None;
        };
        let across = columns / OWN;
        let mut side = 1;
        while side < MOST_SIDE && (across * side < LEAST || !(across * side).is_multiple_of(32)) {
            side *= 2;
        }
        let alone = Self {
            stride,
            columns,
            across,
            side,
            tokens,
            resident: RESIDENT,
            depth: 2,
        };
        // more tokens take fewer rows side by side and as many on their way, or a whole unit
        let mut walk = alone;
        while !holds(walk.resident * walk.warps(), tokens) {
            if !(across * walk.side).is_multiple_of(64) || walk.side == 1 {
                return Some(Self {
                    resident: 1,
                    ..alone
                });
            }
            walk.side /= 2;
            walk.depth *= 2;
        }
        Some(walk)
    }

    /// The blocks' turns, one height for all, where matrices of so many `rows` run on a card of `units`.
    pub(super) fn turns(self, rows: &[u32], units: u32) -> u32 {
        let sides: u32 = rows.iter().map(|rows| rows.div_ceil(self.side)).sum();
        sides.div_ceil(units * self.resident).max(1)
    }

    /// Threads that multiply.
    const fn threads(self) -> u32 {
        self.across * self.side
    }

    /// Running sums of a turn, a row's of every token.
    const fn sums(self) -> u32 {
        self.side * self.tokens
    }

    /// Warps of a block: those that multiply and those that add up.
    pub(super) const fn warps(self) -> u32 {
        self.threads().div_ceil(32) + self.sums().div_ceil(32)
    }

    /// Bytes of a token's codes.
    const fn coded(self) -> u32 {
        self.columns / 32 * CODED
    }

    /// Tokens whose codes a block keeps at once.
    const fn at_once(self) -> u32 {
        let most = ROOM.saturating_sub(self.ring()) / self.coded();
        if most >= self.tokens {
            self.tokens
        } else if most == 0 {
            1
        } else {
            most
        }
    }

    /// Threads that code a block of 32 columns together where there are so many of them, one, two or four.
    const fn coders(self, blocks: u32) -> u32 {
        let mut coders = 1;
        while coders < 4 && 2 * coders * blocks <= self.threads() {
            coders *= 2;
        }
        coders
    }

    /// Most 16-byte pieces that hold the rows side by side, wherever the first begins.
    const fn pieces(self) -> u32 {
        (self.side * self.stride + 30) / 16
    }

    /// Bytes of the rows of all turns that are there at once.
    const fn ring(self) -> u32 {
        16 * self.pieces() * self.depth
    }

    /// Where the pairs of factors lie behind the rows, and the bytes of both. Those of one turn stay while the next one's
    /// come. Before the first the row's codes lie there.
    const fn room(self) -> [u32; 2] {
        let rows = self.ring();
        let [pairs, codes] = [2 * self.sums() * self.line(), self.at_once() * self.coded()];
        [rows, rows + if pairs > codes { pairs } else { codes }]
    }

    /// Bytes of the pairs of factors of a row and a token.
    const fn line(self) -> u32 {
        self.columns / 32 * 8
    }

    /// Shared memory of a block.
    pub(super) const fn shared(self) -> u32 {
        self.room()[1]
    }
}

/// Whether the program reads these weights: those that a table spells take the tile.
pub(super) const fn reads(weights: Int8Weights) -> bool {
    !weights.tabled()
}

fn regs<const N: usize>(k: &mut KernelBuilder) -> [Reg; N] {
    [0; N].map(|_| k.reg(RegClass::B32))
}

fn floats<const N: usize>(k: &mut KernelBuilder) -> [Reg; N] {
    [0; N].map(|_| k.reg(RegClass::F32))
}

/// A thread's codes of a block of 32 columns: eight words of four columns, low bytes and high ones, and the block's scale.
struct Codes {
    words: [[Reg; 2]; 8],
    step: Reg,
    /// The sum of the codes, where the weights have a minimum.
    count: Option<Reg>,
}

/// The block column of byte `byte` of word `word` of the weights' codes as [`dots`] reads them.
const fn column(weights: Int8Weights, word: usize, byte: usize) -> usize {
    match weights {
        // a byte holds two columns sixteen apart, and four neighbouring nibbles are a word of codes
        Int8Weights::Mxfp4 | Int8Weights::Iq4Xs => 2 * word + byte / 2 + 16 * (byte % 2),
        _ => 4 * word + byte,
    }
}

/// Code so many tokens from the row at `input` on together with the other threads, for [`own_codes`] behind the next
/// meeting.
fn code_rows(
    k: &mut KernelBuilder,
    weights: Int8Weights,
    walk: Walk,
    [input, thread, room]: [Reg; 3],
    (tokens, coded): (u32, &str),
) -> Result<(), EmitError> {
    let blocks = tokens * walk.columns / 32;
    let coders = walk.coders(blocks);
    let [block, part] = regs(k);
    let p = k.reg(RegClass::Pred);
    // lanes beside one another have a block's parts, so whole warps code or none of their lanes
    k.line(format!("shr.u32 {block}, {thread}, {};", coders.ilog2()));
    k.line(format!("and.b32 {part}, {thread}, {};", coders - 1));
    let warps = (blocks * coders).div_ceil(32).min(walk.threads() / 32);
    k.line(format!("setp.ge.u32 {p}, {thread}, {};", 32 * warps));
    k.line(format!("@{p} bra {coded};"));
    // a thread codes more than one where there are fewer threads
    for turn in 0..blocks.div_ceil(walk.threads()) {
        if turn > 0 {
            k.line(format!("add.u32 {block}, {block}, {};", walk.threads()));
        }
        code_block(k, weights, [blocks, coders], [input, block, part, room]);
    }
    k.label(coded)?;
    Ok(())
}

/// Code the thread's part of the block `block` of so many, or of the last one behind them.
fn code_block(
    k: &mut KernelBuilder,
    weights: Int8Weights,
    [blocks, coders]: [u32; 2],
    [input, block, part, room]: [Reg; 4],
) {
    let [to, tmp] = regs(k);
    let from = k.reg(RegClass::B64);
    let p = k.reg(RegClass::Pred);
    k.line(format!("min.u32 {block}, {block}, {};", blocks - 1));
    k.line(format!("mad.lo.u32 {to}, {block}, {CODED}, {room};"));
    let half = 16 / coders as usize;
    k.line(format!("mul.lo.u32 {tmp}, {block}, 128;"));
    k.line(format!("mad.lo.u32 {tmp}, {part}, {}, {tmp};", 4 * half));
    k.line(format!("mad.wide.u32 {from}, {tmp}, 1, {input};"));
    // the part's columns of either half of the block
    let values = [0, 64].map(|at| {
        let values = (0..half as u32 / 4).flat_map(|i| {
            let four = floats::<4>(k);
            let [a, b, c, d] = four;
            k.line(format!(
                "ld.global.v4.f32 {{{a}, {b}, {c}, {d}}}, [{from}+{}];",
                at + 16 * i
            ));
            four
        });
        values.collect::<Vec<Reg>>()
    });
    let [most, other] = floats(k);
    k.line(format!("abs.f32 {most}, {};", values[0][0]));
    for value in values.iter().flatten().skip(1) {
        k.line(format!("abs.f32 {other}, {value};"));
        k.line(format!("max.NaN.f32 {most}, {most}, {other};"));
    }
    let steps: Vec<u32> = (0..coders.ilog2()).map(|bit| 1 << bit).collect();
    larger(k, most, &steps);
    let [step, by] = block_scale(k, Int8Codes::Sixteen, most);
    for word in 0..8 {
        // a word of the part, whose columns are the block's where there is one
        let columns = [0, 1, 2, 3].map(|byte| column(weights, word, byte));
        if columns.iter().any(|column| column % 16 >= half) {
            continue;
        }
        let four = columns.map(|column| {
            let value = values[column / 16][column % 16];
            code(k, Int8Codes::Sixteen, value, by)
        });
        for (half_at, pick) in [(0, 0x40), (1, 0x51)] {
            let [first, last, codes] = regs(k);
            for (pair, two) in [(first, 0), (last, 2)] {
                let [a, b] = [&four[two], &four[two + 1]].map(|code| code[half_at]);
                k.line(format!("prmt.b32 {pair}, {a}, {b}, 0x{pick:x};"));
            }
            k.line(format!("prmt.b32 {codes}, {first}, {last}, 0x5410;"));
            // the parts' words follow one another by the bytes of a part's first word
            k.line(format!(
                "mad.lo.u32 {tmp}, {part}, {}, {to};",
                4 * words_apart(weights, half)
            ));
            k.line(format!(
                "st.shared.b32 [{tmp}+{}], {codes};",
                4 * word + 32 * half_at
            ));
        }
    }
    k.line(format!("setp.eq.u32 {p}, {part}, 0;"));
    k.line(format!("@{p} st.shared.f32 [{to}+64], {step};"));
}

/// How many words behind a part's own the next one's lie, for parts of `half` columns of either half of a block.
const fn words_apart(weights: Int8Weights, half: usize) -> usize {
    match weights {
        Int8Weights::Mxfp4 | Int8Weights::Iq4Xs => half / 2,
        _ => half / 4,
    }
}

/// The thread's codes of the block `spot` of the row that [`code_rows`] has coded `behind` bytes behind the first.
fn own_codes(
    k: &mut KernelBuilder,
    weights: Int8Weights,
    [spot, room]: [Reg; 2],
    behind: u32,
) -> Codes {
    let at = k.reg(RegClass::B32);
    k.line(format!("mad.lo.u32 {at}, {spot}, {CODED}, {room};"));
    let read: Vec<Reg> = (0..4)
        .flat_map(|i| {
            let four = regs::<4>(k);
            let [a, b, c, d] = four;
            k.line(format!(
                "ld.shared.v4.b32 {{{a}, {b}, {c}, {d}}}, [{at}+{}];",
                behind + 16 * i
            ));
            four
        })
        .collect();
    let words = std::array::from_fn(|word| [read[word], read[word + 8]]);
    let step = k.reg(RegClass::F32);
    k.line(format!("ld.shared.f32 {step}, [{at}+{}];", behind + 64));
    let count = matches!(weights, Int8Weights::Q5K | Int8Weights::Q4K).then(|| {
        let ones = k.reg(RegClass::B32);
        k.line(format!("mov.b32 {ones}, 0x01010101;"));
        let sums =
            [0, 1].map(|half| dot(k, words.iter().map(|word: &[Reg; 2]| (ones, word[half]))));
        joined(k, sums)
    });
    Codes { words, step, count }
}

/// The exact sum of the products of the words' signed bytes.
fn dot(k: &mut KernelBuilder, words: impl Iterator<Item = (Reg, Reg)>) -> Reg {
    let sum = k.reg(RegClass::B32);
    k.line(format!("mov.b32 {sum}, 0;"));
    for (a, b) in words {
        k.line(format!("dp4a.s32.s32 {sum}, {a}, {b}, {sum};"));
    }
    sum
}

/// `256 high + low` in FP32, rounded once.
fn joined(k: &mut KernelBuilder, [low, high]: [Reg; 2]) -> Reg {
    let whole = k.reg(RegClass::B32);
    let value = k.reg(RegClass::F32);
    k.line(format!("mad.lo.s32 {whole}, {high}, 256, {low};"));
    k.line(format!("cvt.rn.f32.s32 {value}, {whole};"));
    value
}

/// `count` words out of shared memory from byte `at + behind` on, whichever byte of a word that is.
fn words(k: &mut KernelBuilder, at: Reg, behind: u32, count: u32) -> Vec<Reg> {
    let [from, skew] = regs(k);
    k.line(format!("add.u32 {skew}, {at}, {behind};"));
    k.line(format!("and.b32 {from}, {skew}, 0xfffffffc;"));
    k.line(format!("shl.b32 {skew}, {skew}, 3;"));
    let read: Vec<Reg> = (0..=count).map(|i| word(k, from, 4 * i)).collect();
    read.windows(2)
        .map(|two| {
            let word = k.reg(RegClass::B32);
            // the shift takes the lowest five bits
            k.line(format!(
                "shf.r.wrap.b32 {word}, {}, {}, {skew};",
                two[0], two[1]
            ));
            word
        })
        .collect()
}

fn word(k: &mut KernelBuilder, at: Reg, behind: u32) -> Reg {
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

/// A thread's block of a row: its codes as [`column`] orders them and what the integer counts for.
struct Block {
    codes: Vec<Reg>,
    /// The integer scales of either sixteen columns, where they have their own.
    halves: Option<[Reg; 2]>,
    scale: Reg,
    /// The negated minimum.
    least: Option<Reg>,
}

/// The parts of a thread's place in a unit of 256 columns, whichever its weights have.
struct Place {
    /// The bytes of the thread's part, or of its unit, behind a row's first one.
    offset: Reg,
    /// Which quarter of the unit the thread has.
    quarter: Reg,
}

impl Place {
    fn of(k: &mut KernelBuilder, weights: Int8Weights, group: Reg) -> Self {
        let [offset, quarter] = regs(k);
        let [columns, bytes] = weights.unit();
        k.line(format!("and.b32 {quarter}, {group}, 3;"));
        if columns == 256 {
            k.line(format!("shr.u32 {offset}, {group}, 2;"));
            k.line(format!("mul.lo.u32 {offset}, {offset}, {bytes};"));
        } else {
            k.line(format!("mul.lo.u32 {offset}, {group}, {};", bytes / 2));
        }
        Self { offset, quarter }
    }
}

/// The thread's blocks among a row's: neighbours, or of `Q6_K`, whose bytes hold two columns 64 apart, two blocks apart.
fn places(k: &mut KernelBuilder, weights: Int8Weights, group: Reg) -> [Reg; 2] {
    let [first, last, tmp] = regs(k);
    if weights == Int8Weights::Q6K {
        k.line(format!("and.b32 {tmp}, {group}, 1;"));
        k.line(format!("sub.u32 {first}, {group}, {tmp};"));
        k.line(format!("mad.lo.u32 {first}, {first}, 2, {tmp};"));
        k.line(format!("add.u32 {last}, {first}, 2;"));
    } else {
        k.line(format!("shl.b32 {first}, {group}, 1;"));
        k.line(format!("add.u32 {last}, {first}, 1;"));
    }
    [first, last]
}

/// The registers that turn MXFP4 nibbles into bytes.
type Tables = ([Reg; 4], [Reg; 2]);

/// The thread's two blocks of the row whose first byte lies at `row` in shared memory.
fn blocks(
    k: &mut KernelBuilder,
    weights: Int8Weights,
    tables: Option<&Tables>,
    row: Reg,
    place: &Place,
) -> [Block; 2] {
    let at = k.reg(RegClass::B32);
    k.line(format!("add.u32 {at}, {row}, {};", place.offset));
    match weights {
        Int8Weights::Q8_0 => [0, 34].map(|behind| Block {
            codes: words(k, at, behind + 2, 8),
            halves: None,
            scale: half(k, at, behind),
            least: None,
        }),
        Int8Weights::Mxfp4 => [0, 17].map(|behind| {
            let (table, masks) = tables.expect("the tables of the nibbles");
            let codes = words(k, at, behind + 1, 4)
                .into_iter()
                .flat_map(|word| {
                    let (first, last) = decode_paired(k, word, table, *masks);
                    [first, last]
                })
                .collect();
            let byte = k.reg(RegClass::B32);
            k.line(format!("ld.shared.u8 {byte}, [{at}+{behind}];"));
            let scale = scale_factor(k, byte);
            k.line(format!("mul.rn.f32 {scale}, {scale}, 0f3f000000;"));
            Block {
                codes,
                halves: None,
                scale,
                least: None,
            }
        }),
        Int8Weights::Q6K => sixes(k, at, place.quarter),
        _ => fours(k, weights, at, place.quarter),
    }
}

/// `Q6_K`: blocks `a` and `a + 2` of a half of the unit at `at`.
fn sixes(k: &mut KernelBuilder, at: Reg, quarter: Reg) -> [Block; 2] {
    let [second, upper, from, shift] = regs(k);
    k.line(format!("and.b32 {second}, {quarter}, 1;"));
    k.line(format!("shr.u32 {upper}, {quarter}, 1;"));
    k.line(format!("mad.lo.u32 {from}, {quarter}, 32, {at};"));
    let low = words(k, from, 0, 8);
    k.line(format!("mad.lo.u32 {from}, {upper}, 32, {at};"));
    let tops = words(k, from, 128, 8);
    // the bits of the later block as those of a unit's third block lie
    k.line(format!("mul.lo.u32 {shift}, {second}, 2;"));
    let tops = tops.into_iter().map(|word| {
        let own = k.reg(RegClass::B32);
        k.line(format!("shr.u32 {own}, {word}, {shift};"));
        own
    });
    let tops: Vec<Reg> = tops.collect();
    k.line(format!("mad.lo.u32 {from}, {upper}, 8, {at};"));
    k.line(format!("mad.lo.u32 {from}, {second}, 2, {from};"));
    let factor = half(k, at, 208);
    k.line(format!("mul.rn.f32 {factor}, {factor}, 0f3e800000;"));
    [0, 2].map(|b| {
        let codes = low.iter().zip(&tops);
        let codes = codes.map(|(&low, &tops)| six::codes(k, low, tops, b));
        let codes = codes.collect();
        let halves = [0, 1].map(|half| {
            let scale = k.reg(RegClass::B32);
            k.line(format!(
                "ld.shared.s8 {scale}, [{from}+{}];",
                192 + 2 * b + half
            ));
            scale
        });
        Block {
            codes,
            halves: Some(halves),
            scale: factor,
            least: None,
        }
    })
}

/// `Q4_K`, `Q5_K` and `IQ4_XS`: blocks `2 quarter` and `2 quarter + 1` of the unit at `at`.
fn fours(k: &mut KernelBuilder, weights: Int8Weights, at: Reg, quarter: Reg) -> [Block; 2] {
    let [from, shift] = regs(k);
    let codes_at = match weights {
        Int8Weights::Iq4Xs => 8,
        Int8Weights::Q4K => 16,
        _ => 48,
    };
    k.line(format!("mad.lo.u32 {from}, {quarter}, 32, {at};"));
    let read: Vec<Reg> = (0..8).map(|i| word(k, from, codes_at + 4 * i)).collect();
    let factor = half(k, at, 0);
    if weights == Int8Weights::Iq4Xs {
        let [scales, others] = regs(k);
        k.line(format!("ld.shared.b32 {scales}, [{at}+4];"));
        k.line(format!("ld.shared.u16 {others}, [{at}+2];"));
        k.line(format!("shl.b32 {shift}, {quarter}, 3;"));
        k.line(format!("shr.u32 {scales}, {scales}, {shift};"));
        k.line(format!("shl.b32 {shift}, {quarter}, 2;"));
        k.line(format!("shr.u32 {others}, {others}, {shift};"));
        return [0, 1].map(|b| {
            let codes = read[4 * b..][..4].iter().flat_map(|&picks| {
                let last = k.reg(RegClass::B32);
                k.line(format!("shr.u32 {last}, {picks}, 16;"));
                [picks, last].map(|picks| nibbles::levels(k, picks))
            });
            let codes = codes.collect();
            let [level, top] = regs(k);
            k.line(format!("bfe.u32 {level}, {scales}, {}, 4;", 4 * b));
            k.line(format!("bfe.u32 {top}, {others}, {}, 2;", 2 * b));
            k.line(format!("mad.lo.u32 {level}, {top}, 16, {level};"));
            Block {
                codes,
                halves: None,
                scale: nibbles::scaled(k, level, 0, 32, factor),
                least: None,
            }
        });
    }
    let least = half(k, at, 2);
    k.line(format!("neg.f32 {least}, {least};"));
    let second = k.reg(RegClass::Pred);
    k.line(format!("setp.ge.u32 {second}, {quarter}, 2;"));
    let [first, middle, rest] = [4, 8, 12].map(|behind| word(k, at, behind));
    let scales = nibbles::sixes(k, [first, rest], 0, second);
    let leasts = nibbles::sixes(k, [middle, rest], 4, second);
    k.line(format!("and.b32 {shift}, {quarter}, 1;"));
    k.line(format!("shl.b32 {shift}, {shift}, 4;"));
    for word in [scales, leasts] {
        k.line(format!("shr.u32 {word}, {word}, {shift};"));
    }
    let tops: Option<Vec<Reg>> = (weights == Int8Weights::Q5K).then(|| {
        k.line(format!("shl.b32 {shift}, {quarter}, 1;"));
        let tops = (0..8).map(|i| {
            let top = word(k, at, 16 + 4 * i);
            k.line(format!("shr.u32 {top}, {top}, {shift};"));
            top
        });
        tops.collect()
    });
    [0, 1].map(|b| {
        let codes = (0..8).map(|i| {
            let [codes, top] = regs(k);
            k.line(format!("shr.u32 {codes}, {}, {};", read[i], 4 * b));
            k.line(format!("and.b32 {codes}, {codes}, 0x0f0f0f0f;"));
            if let Some(tops) = &tops {
                k.line(format!("shl.b32 {top}, {}, {};", tops[i], 4 - b));
                k.line(format!(
                    "lop3.b32 {codes}, {top}, 0x10101010, {codes}, 0xea;"
                ));
            }
            codes
        });
        let codes = codes.collect();
        Block {
            codes,
            halves: None,
            scale: nibbles::scaled(k, scales, b, 0, factor),
            least: Some(nibbles::scaled(k, leasts, b, 0, least)),
        }
    })
}

/// The factors that enter the running sum for a block of the row: `sum = fma(first, second, sum)`.
fn factors(k: &mut KernelBuilder, block: &Block, own: &Codes) -> [Reg; 2] {
    let sums = |k: &mut KernelBuilder, from: usize, to: usize| {
        [0, 1].map(|half| {
            let words = (from..to).map(|i| (block.codes[i], own.words[i][half]));
            dot(k, words)
        })
    };
    let value = match block.halves {
        None => {
            let sums = sums(k, 0, 8);
            joined(k, sums)
        }
        Some(scales) => {
            let both = [sums(k, 0, 4), sums(k, 4, 8)];
            // either half's integer is exact in FP32
            let [low, high] = [0, 1].map(|half| {
                let whole = k.reg(RegClass::B32);
                let value = k.reg(RegClass::F32);
                k.line(format!(
                    "mul.lo.s32 {whole}, {}, {};",
                    both[0][half], scales[0]
                ));
                k.line(format!(
                    "mad.lo.s32 {whole}, {}, {}, {whole};",
                    both[1][half], scales[1]
                ));
                k.line(format!("cvt.rn.f32.s32 {value}, {whole};"));
                value
            });
            k.line(format!("fma.rn.f32 {low}, {high}, 0f43800000, {low};"));
            low
        }
    };
    let step = own.step;
    let Some((least, count)) = block.least.zip(own.count) else {
        k.line(format!("mul.rn.f32 {value}, {value}, {step};"));
        return [value, block.scale];
    };
    k.line(format!("mul.rn.f32 {value}, {value}, {};", block.scale));
    k.line(format!("fma.rn.f32 {value}, {count}, {least}, {value};"));
    [value, step]
}

/// The 16-byte pieces of the rows side by side that a thread copies.
struct Pieces {
    /// Which of a turn's pieces is the thread's.
    thread: Reg,
    threads: u32,
    base: Reg,
    /// The matrix, the block's first row and the last one that a side starts at.
    weights: Reg,
    rows: [Reg; 2],
}

impl Pieces {
    /// The rows of `turn`: their first byte in the matrix, how far that lies behind a piece's start, and the ring's place
    /// for them.
    fn place(&self, k: &mut KernelBuilder, walk: Walk, turn: Reg) -> (Reg, [Reg; 2]) {
        let first = side_at(k, walk, turn, self.rows)[1];
        let from = k.reg(RegClass::B64);
        let [phase, slot] = regs(k);
        k.line(format!(
            "mad.wide.u32 {from}, {first}, {}, {};",
            walk.stride, self.weights
        ));
        k.line(format!("cvt.u32.u64 {phase}, {from};"));
        k.line(format!("and.b32 {phase}, {phase}, 15;"));
        k.line(format!("and.b32 {slot}, {turn}, {};", walk.depth - 1));
        k.line(format!(
            "mad.lo.u32 {slot}, {slot}, {}, {};",
            16 * walk.pieces(),
            self.base
        ));
        (from, [phase, slot])
    }

    /// Queue the rows of `turn`, where the block has one.
    fn ask(&self, k: &mut KernelBuilder, walk: Walk, [turn, turns]: [Reg; 2]) {
        let (from, [phase, slot]) = self.place(k, walk, turn);
        let [count, piece] = regs(k);
        let [more, p] = [0; 2].map(|_| k.reg(RegClass::Pred));
        k.line(format!("setp.lt.u32 {more}, {turn}, {turns};"));
        k.line(format!(
            "add.u32 {count}, {phase}, {};",
            walk.side * walk.stride + 15
        ));
        k.line(format!("shr.u32 {count}, {count}, 4;"));
        k.line(format!("and.b64 {from}, {from}, 0xfffffffffffffff0;"));
        k.line(format!("mad.wide.u32 {from}, {}, 16, {from};", self.thread));
        k.line(format!("mad.lo.u32 {slot}, {}, 16, {slot};", self.thread));
        for i in 0..walk.pieces().div_ceil(self.threads) {
            let at = 16 * i * self.threads;
            k.line(format!("add.u32 {piece}, {}, {};", self.thread, at / 16));
            k.line(format!("setp.lt.and.u32 {p}, {piece}, {count}, {more};"));
            k.line(format!(
                "@{p} cp.async.ca.shared.global [{slot}+{at}], [{from}+{at}], 16;"
            ));
        }
        k.line("cp.async.commit_group;");
    }
}

/// The row that the block's side of `turn` starts at by count, and the one that it does: a matrix's last side ends with it.
fn side_at(k: &mut KernelBuilder, walk: Walk, turn: Reg, [own, last]: [Reg; 2]) -> [Reg; 2] {
    let [at, first] = regs(k);
    k.line(format!("mad.lo.u32 {at}, {turn}, {}, {own};", walk.side));
    k.line(format!("min.u32 {first}, {at}, {last};"));
    [at, first]
}

/// The program of a few tokens over so many matrices of `columns`. Launch [`super::int8_lone_grid`].
pub(super) fn program(
    target: Target,
    matrix: Int8Matrix,
    columns: u32,
    out: Int8Out,
) -> Result<PtxKernel, EmitError> {
    let refused = EmitError::BadOperand("Nano integer product of a lone row");
    let Int8Matrix {
        weights,
        form: Int8Form::Walk { parts, tokens },
        codes: Int8Codes::Sixteen,
    } = matrix
    else {
        return Err(refused);
    };
    let Some(walk) = Walk::of(weights, columns, tokens).filter(|_| reads(weights)) else {
        return Err(refused);
    };
    if !(1..=MOST_PARTS as u32).contains(&parts)
        || !(1..=MOST_WALKED).contains(&tokens)
        || out == Int8Out::Halves
    {
        return Err(refused);
    }
    let up = out.suffix();
    let several = if tokens > 1 {
        format!("_{tokens}rows")
    } else {
        String::new()
    };
    let name = format!(
        "nano_int16_{}_walk_{parts}{up}_{columns}{several}",
        weights.name()
    );
    let mut builder = KernelBuilder::new(target, &name)?;
    let k = &mut builder;
    k.exact_block([32, walk.warps(), 1])?;
    k.min_ctas(walk.resident);
    let [fixed, asked] = matrix.shared(columns, out);
    k.shared(fixed, asked);
    for name in ["weights", "input", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("rows", ArgKind::U32)?;
    for part in 1..parts {
        k.param(&format!("weights{part}"), ArgKind::Ptr)?;
        k.param(&format!("out{part}"), ArgKind::Ptr)?;
        k.param(&format!("rows{part}"), ArgKind::U32)?;
        k.param(&format!("first{part}"), ArgKind::U32)?;
    }
    k.param("turns", ArgKind::U32)?;
    let from = k.ld_param("weights")?;
    let input = k.ld_param("input")?;
    let to = k.ld_param("out")?;
    let [rows, block] = member(k, parts, [from, to])?;

    let [lane, warp, thread, group, beside, base] = regs(k);
    let [own, last, turn, tmp] = regs(k);
    let turns = k.ld_param("turns")?;
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {warp}, %tid.y;"));
    k.line(format!("mad.lo.u32 {thread}, {warp}, 32, {lane};"));
    k.line(format!("rem.u32 {group}, {thread}, {};", walk.across));
    k.line(format!("div.u32 {beside}, {thread}, {};", walk.across));
    k.line(format!("mov.u32 {base}, smem;"));
    k.line(format!("mul.lo.u32 {own}, {block}, {turns};"));
    k.line(format!("mul.lo.u32 {own}, {own}, {};", walk.side));
    k.line(format!("sub.u32 {last}, {rows}, {};", walk.side));
    // the matrix's last block has fewer turns
    k.line(format!("sub.u32 {tmp}, {rows}, {own};"));
    k.line(format!("add.u32 {tmp}, {tmp}, {};", walk.side - 1));
    k.line(format!("shr.u32 {tmp}, {tmp}, {};", walk.side.ilog2()));
    k.line(format!("min.u32 {turns}, {turns}, {tmp};"));
    k.line(format!("mov.u32 {turn}, 0;"));
    let threads = walk.threads();
    let room = k.reg(RegClass::B32);
    k.line(format!("add.u32 {room}, {base}, {};", walk.room()[0]));
    let p = k.reg(RegClass::Pred);
    k.line(format!("setp.ge.u32 {p}, {thread}, {threads};"));
    k.line(format!("@{p} bra the_last_warps;"));
    let pieces = Pieces {
        thread,
        threads,
        base,
        weights: from,
        rows: [own, last],
    };
    let next = k.reg(RegClass::B32);
    for ahead in 0..walk.depth - 1 {
        k.line(format!("mov.u32 {next}, {ahead};"));
        pieces.ask(k, walk, [next, turns]);
    }
    let mut spots = None;
    let mut codes = Vec::with_capacity(tokens as usize);
    for first in (0..tokens).step_by(walk.at_once() as usize) {
        if first > 0 {
            // every thread has its codes of the tokens before
            k.line("bar.sync 0;");
            k.line(format!(
                "add.u64 {input}, {input}, {};",
                4 * columns * walk.at_once()
            ));
        }
        let count = walk.at_once().min(tokens - first);
        let coded = format!("coded_{first}");
        code_rows(k, weights, walk, [input, thread, room], (count, &coded))?;
        k.line("bar.sync 0;");
        let spots = *spots.get_or_insert_with(|| places(k, weights, group));
        codes.extend((0..count).map(|token| {
            spots.map(|spot| own_codes(k, weights, [spot, room], token * walk.coded()))
        }));
    }
    let spots = spots.ok_or(refused)?;
    let place = Place::of(k, weights, group);
    let tables = (weights == Int8Weights::Mxfp4).then(|| (int8_tables(k), mask_sources(k)));
    // where the thread's row lies behind the first of its side, and its pairs of factors
    let [line, pairs] = regs(k);
    k.line(format!("mul.lo.u32 {line}, {beside}, {};", walk.stride));
    k.line(format!(
        "mad.lo.u32 {pairs}, {beside}, {}, {room};",
        walk.line()
    ));

    let other = walk.sums() * walk.line();
    k.label("rows_of_a_side")?;
    k.line(format!("cp.async.wait_group {};", walk.depth - 2));
    k.line(format!("add.u32 {next}, {turn}, {};", walk.depth - 1));
    pieces.ask(k, walk, [next, turns]);
    k.line("bar.sync 0;");
    let (_, [phase, at]) = pieces.place(k, walk, turn);
    let own_pairs = k.reg(RegClass::B32);
    k.line(format!("add.u32 {at}, {at}, {phase};"));
    k.line(format!("add.u32 {at}, {at}, {line};"));
    k.line(format!("and.b32 {own_pairs}, {turn}, 1;"));
    k.line(format!(
        "mad.lo.u32 {own_pairs}, {own_pairs}, {other}, {pairs};"
    ));
    let read = blocks(k, weights, tables.as_ref(), at, &place);
    let places = spots.map(|spot| {
        let to = k.reg(RegClass::B32);
        k.line(format!("mad.lo.u32 {to}, {spot}, 8, {own_pairs};"));
        to
    });
    for (token, own) in codes.iter().enumerate() {
        let behind = token as u32 * walk.side * walk.line();
        for ((block, own), to) in read.iter().zip(own).zip(places) {
            let [value, by] = factors(k, block, own);
            k.line(format!(
                "st.shared.v2.f32 [{to}+{behind}], {{{value}, {by}}};"
            ));
        }
    }
    k.line("bar.sync 0;");
    k.line(format!("add.u32 {turn}, {turn}, 1;"));
    k.line(format!("setp.lt.u32 {p}, {turn}, {turns};"));
    k.line(format!("@{p} bra rows_of_a_side;"));
    k.line("ret;");

    k.label("the_last_warps")?;
    for _ in 1..2 * tokens.div_ceil(walk.at_once()) {
        k.line("bar.sync 0;");
    }
    k.line(format!("sub.u32 {thread}, {thread}, {threads};"));
    let sum = Sum::of(k, walk, [thread, room]);
    k.line("bar.sync 0;");
    k.line("bar.sync 0;");
    k.label("sums_of_a_side")?;
    // the other warps lay down the rows behind the next ones meanwhile, then they multiply them
    sum.start(k, turn);
    sum.add(k, "first_half")?;
    k.line(format!("add.u32 {turn}, {turn}, 1;"));
    k.line(format!("setp.ge.u32 {p}, {turn}, {turns};"));
    k.line(format!("@{p} bra the_last_sums;"));
    k.line("bar.sync 0;");
    sum.add(k, "second_half")?;
    sum.store(k, (turn, [own, last]), (to, rows), out);
    k.line("bar.sync 0;");
    k.line("bra sums_of_a_side;");
    k.label("the_last_sums")?;
    sum.add(k, "last_half")?;
    sum.store(k, (turn, [own, last]), (to, rows), out);
    k.line("ret;");
    builder.finish()
}

/// The running sums of the rows side by side for every token, a lane of the last warps each.
struct Sum {
    walk: Walk,
    /// The thread among those of the last warps, its row among those side by side and its token.
    thread: Reg,
    side: Reg,
    token: Reg,
    /// Where the lane's pairs of factors start in either turn's, and where the next ones lie.
    pairs: Reg,
    at: Reg,
    sum: Reg,
}

impl Sum {
    fn of(k: &mut KernelBuilder, walk: Walk, [thread, room]: [Reg; 2]) -> Self {
        let [side, token, pairs, at] = regs(k);
        let sum = k.reg(RegClass::F32);
        // the lanes behind the last row and token add up another's again
        k.line(format!("and.b32 {side}, {thread}, {};", walk.side - 1));
        k.line(format!("shr.u32 {token}, {thread}, {};", walk.side.ilog2()));
        k.line(format!("min.u32 {token}, {token}, {};", walk.tokens - 1));
        k.line(format!(
            "mad.lo.u32 {pairs}, {token}, {}, {side};",
            walk.side
        ));
        k.line(format!(
            "mad.lo.u32 {pairs}, {pairs}, {}, {room};",
            walk.line()
        ));
        Self {
            walk,
            thread,
            side,
            token,
            pairs,
            at,
            sum,
        }
    }

    fn start(&self, k: &mut KernelBuilder, turn: Reg) {
        let Self { at, pairs, sum, .. } = self;
        k.line(format!("and.b32 {at}, {turn}, 1;"));
        k.line(format!(
            "mad.lo.u32 {at}, {at}, {}, {pairs};",
            self.walk.sums() * self.walk.line()
        ));
        k.line(format!("mov.b32 {sum}, 0f00000000;"));
    }

    /// Add half of the row's pairs, those behind the ones before.
    fn add(&self, k: &mut KernelBuilder, label: &str) -> Result<(), EmitError> {
        let Self { at, sum, .. } = self;
        let half = self.walk.columns / 64;
        let join = if half.is_multiple_of(JOIN) { JOIN } else { 4 };
        let left = k.reg(RegClass::B32);
        let p = k.reg(RegClass::Pred);
        k.line(format!("mov.u32 {left}, {};", half / join));
        k.label(label)?;
        let pairs: Vec<[Reg; 4]> = (0..join / 2)
            .map(|i| {
                let four = floats(k);
                let [a, b, c, d] = four;
                k.line(format!(
                    "ld.shared.v4.f32 {{{a}, {b}, {c}, {d}}}, [{at}+{}];",
                    16 * i
                ));
                four
            })
            .collect();
        for [a, b, c, d] in pairs {
            k.line(format!("fma.rn.f32 {sum}, {a}, {b}, {sum};"));
            k.line(format!("fma.rn.f32 {sum}, {c}, {d}, {sum};"));
        }
        k.line(format!("add.u32 {at}, {at}, {};", 8 * join));
        k.line(format!("sub.u32 {left}, {left}, 1;"));
        k.line(format!("setp.ne.u32 {p}, {left}, 0;"));
        k.line(format!("@{p} bra {label};"));
        Ok(())
    }

    /// Store the sums of the turn before `turn` in the lines at `to`, each of so many rows.
    fn store(
        &self,
        k: &mut KernelBuilder,
        (turn, rows): (Reg, [Reg; 2]),
        (to, height): (Reg, Reg),
        out: Int8Out,
    ) {
        let Self {
            thread,
            side,
            token,
            sum,
            ..
        } = self;
        let before = k.reg(RegClass::B32);
        let p = k.reg(RegClass::Pred);
        if out == Int8Out::Activated {
            super::super::super::nano_prefill::activated(k, *sum);
        }
        k.line(format!("sub.u32 {before}, {turn}, 1;"));
        let [own, row] = side_at(k, self.walk, before, rows);
        k.line(format!("add.u32 {row}, {row}, {side};"));
        k.line(format!("setp.lt.u32 {p}, {thread}, {};", self.walk.sums()));
        k.line(format!("setp.ge.and.u32 {p}, {row}, {own}, {p};"));
        if self.walk.tokens > 1 {
            k.line(format!("mad.lo.u32 {row}, {token}, {height}, {row};"));
        }
        let line = k.reg(RegClass::B64);
        k.line(format!("mad.wide.u32 {line}, {row}, 4, {to};"));
        k.line(format!("@{p} st.global.f32 [{line}], {sum};"));
    }
}
