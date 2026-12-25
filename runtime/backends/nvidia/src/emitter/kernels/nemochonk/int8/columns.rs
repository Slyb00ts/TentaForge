// =============================================================================
// File: columns.rs
// Description: MXFP4 matrices turned by columns, as the INT8 tile multiplies them.
// Example: columns.turn(k, buffer); let block = columns.block(k, 0);
// =============================================================================

//! A turned matrix keeps the codes of a column together, so that a product can leave out the columns whose activations are
//! zero. This tile reads every column. Of a line of 128 bytes, a stage holds the 64 that its two blocks of rows need.
//!
//! An `mma` wants four columns of one row in a register and a line has one column of many rows, so a warp turns its part of
//! a stage first, in place. It rotates the words of four columns that share a register against each other by a code each,
//! and every step behind that is one selection by a mask.

use super::super::super::mxfp4_gemm_s8::decode_paired;
use super::{Block, Copy, ROWS, SPAN, Tables, WARPS};
use crate::emitter::{KernelBuilder, Reg, RegClass};
use tenta_execution_artifact::{TURNED_LINE, TURNED_ROWS};

/// Rows of a turned tile and the bytes of its lines, each the codes of one column.
const TILE_ROWS: u32 = TURNED_ROWS as u32;
const LINE: u32 = TURNED_LINE as u32;
/// Blocks of rows whose weights a stage holds together. A block that takes them one after the other reads every line twice.
pub(super) const HEIGHTS: u32 = 2;
/// Bytes of a column that a block of rows takes.
const PART: u32 = ROWS * WARPS / 2;
const _: () = assert!(HEIGHTS * PART == 64);
/// Rows of a block, which has a lane for each column of a stage, and the blocks of a tile, which are the shares of a line.
const BLOCK: u32 = HEIGHTS * ROWS * WARPS;
const SHARES: u32 = LINE / (HEIGHTS * PART);
const _: () = assert!(SPAN == 32 * WARPS && SHARES * BLOCK == TILE_ROWS);
/// Bytes a row of a stage takes in shared memory: its codes and four scales.
pub(super) const PITCH: u32 = SPAN / 2 + SPAN / 32;
/// How far the four columns of a register lie behind the first.
const MEMBERS: [u32; 4] = [0, 16, 1, 17];

/// Where a lane turns a stage and reads it.
pub(super) struct TurnedReader {
    /// The four columns' words that the lane turns, the word that it reads of the first register, and the rotation of that.
    turn: Reg,
    own: Reg,
    rotation: Reg,
    /// Its row's first scale.
    scale: Reg,
    tables: Tables,
}

fn regs<const N: usize>(k: &mut KernelBuilder) -> [Reg; N] {
    [0; N].map(|_| k.reg(RegClass::B32))
}

/// `mask` picks the bits of `a`, the others are `b`'s.
fn select(k: &mut KernelBuilder, a: Reg, b: Reg, mask: u32) -> Reg {
    let to = k.reg(RegClass::B32);
    k.line(format!("lop3.b32 {to}, {a}, {b}, 0x{mask:08x}, 0xe4;"));
    to
}

impl TurnedReader {
    /// The place of a lane whose stage of weights lies `at` bytes into the shared memory of it.
    pub(super) fn new(
        k: &mut KernelBuilder,
        [lane, g, t, warp]: [Reg; 4],
        at: u32,
        tables: Tables,
    ) -> Self {
        let [turn, own, rotation, scale, tmp] = regs(k);
        // the lane turns columns `32 b + 2 i` and the three beside them
        k.line(format!("shr.u32 {turn}, {lane}, 3;"));
        k.line(format!("and.b32 {tmp}, {lane}, 7;"));
        k.line(format!("mul.lo.u32 {turn}, {turn}, {};", 32 * PART));
        k.line(format!("mad.lo.u32 {turn}, {tmp}, {}, {turn};", 2 * PART));
        k.line(format!("mad.lo.u32 {turn}, {warp}, {}, {turn};", ROWS / 2));
        k.line(format!("add.u32 {turn}, {turn}, {at};"));
        // register `g` of eight goes back to the place of a member's word: bit 1 is 16 columns and bit 2 one
        k.line(format!("mul.lo.u32 {own}, {t}, {};", 4 * PART));
        for (bit, bytes) in [(0, 4), (1, 16 * PART), (2, PART)] {
            k.line(format!("bfe.u32 {tmp}, {g}, {bit}, 1;"));
            k.line(format!("mad.lo.u32 {own}, {tmp}, {bytes}, {own};"));
        }
        k.line(format!("mad.lo.u32 {own}, {warp}, {}, {own};", ROWS / 2));
        k.line(format!("add.u32 {own}, {own}, {at};"));
        k.line(format!("and.b32 {rotation}, {g}, 3;"));
        k.line(format!("shl.b32 {rotation}, {rotation}, 2;"));
        k.line(format!("mad.lo.u32 {scale}, {warp}, {ROWS}, {g};"));
        k.line(format!("add.u32 {scale}, {scale}, {};", at + SPAN * PART));
        Self {
            turn,
            own,
            rotation,
            scale,
            tables,
        }
    }

    /// Turn the warp's part of the stage at `buffer`.
    pub(super) fn turn(&self, k: &mut KernelBuilder, buffer: Reg) {
        let [at] = regs(k);
        k.line(format!("add.u32 {at}, {buffer}, {};", self.turn));
        let read = MEMBERS.map(|column| {
            let two: [Reg; 2] = regs(k);
            k.line(format!(
                "ld.shared.v2.b32 {{{}, {}}}, [{at}+{}];",
                two[0],
                two[1],
                column * PART
            ));
            two
        });
        let read: [[Reg; 2]; 4] = std::array::from_fn(|member| {
            // the rows whose codes share a register, each member's a code further
            let [a, b] = read[member];
            ["0x5410", "0x7632"].map(|pick| {
                let [to] = regs(k);
                k.line(format!("prmt.b32 {to}, {a}, {b}, {pick};"));
                if member > 0 {
                    let by = 32 - 4 * member;
                    k.line(format!("shf.r.wrap.b32 {to}, {to}, {to}, {by};"));
                }
                to
            })
        });
        let turned = [0, 1].map(|half| {
            let [a, b, c, d] = read.map(|two| two[half]);
            let even = [select(k, a, c, 0x00ff_00ff), select(k, a, c, 0xff00_ff00)];
            let odd = [select(k, b, d, 0x0ff0_0ff0), select(k, b, d, 0xf00f_f00f)];
            [
                select(k, even[0], odd[0], 0x0f0f_0f0f),
                select(k, even[0], odd[0], 0xf0f0_f0f0),
                select(k, even[1], odd[1], 0x0f0f_0f0f),
                select(k, even[1], odd[1], 0xf0f0_f0f0),
            ]
        });
        let words = turned.as_flattened();
        for (two, column) in words.as_chunks::<2>().0.iter().zip([0, 16, 1, 17]) {
            k.line(format!(
                "st.shared.v2.b32 [{at}+{}], {{{}, {}}};",
                column * PART,
                two[0],
                two[1]
            ));
        }
    }

    /// Block `b` of the stage at `buffer`, which the warp has turned.
    pub(super) fn block(&self, k: &mut KernelBuilder, buffer: Reg, b: u32) -> Block {
        let [own, scale] = regs(k);
        k.line(format!("add.u32 {own}, {buffer}, {};", self.own));
        k.line(format!("add.u32 {scale}, {buffer}, {};", self.scale));
        let [first, last] = [0, 2].map(|column| {
            let [word] = regs(k);
            k.line(format!(
                "ld.shared.b32 {word}, [{own}+{}];",
                (32 * b + column) * PART
            ));
            k.line(format!(
                "shf.r.wrap.b32 {word}, {word}, {word}, {};",
                self.rotation
            ));
            decode_paired(k, word, &self.tables.0, self.tables.1)
        });
        let scales = [0, ROWS / 2].map(|down| {
            let [byte] = regs(k);
            let value = k.reg(RegClass::F32);
            k.line(format!(
                "ld.shared.u8 {byte}, [{scale}+{}];",
                b * ROWS * WARPS + down
            ));
            // half the scale: the codes are twice the values. Zero is the subnormal 2^-127.
            k.line(format!("shl.b32 {byte}, {byte}, 23;"));
            k.line(format!("max.u32 {byte}, {byte}, 0x00400000;"));
            k.line(format!("mov.b32 {value}, {byte};"));
            k.line(format!("mul.rn.f32 {value}, {value}, 0f3f000000;"));
            value
        });
        Block {
            codes: [first.0, first.1, last.0, last.1],
            scales: vec![scales],
            factor: None,
            least: None,
        }
    }
}

/// The copies of a stage of a matrix of `columns`: four lanes side by side take the 64 bytes of a column, so that one
/// instruction reads both of its sectors whole, and the first sixteen lanes the scales. `first` is the block's first row, `thread` the lane's number in the block and `at` the stage's place.
pub(super) fn copies(
    k: &mut KernelBuilder,
    [weights, first, thread]: [Reg; 3],
    columns: u32,
    at: u32,
) -> Vec<Copy> {
    let [tile, part, tmp, to, scales_to] = regs(k);
    let [from, scales] = [0; 2].map(|_| k.reg(RegClass::B64));
    k.line(format!("div.u32 {tile}, {first}, {TILE_ROWS};"));
    k.line(format!("rem.u32 {part}, {first}, {TILE_ROWS};"));
    k.line(format!(
        "mad.wide.u32 {from}, {tile}, {}, {weights};",
        TILE_ROWS * columns / 32 * 17
    ));
    k.line(format!("mad.wide.u32 {scales}, {part}, 1, {from};"));
    k.line(format!("shr.u32 {part}, {part}, 1;"));
    k.line(format!("mad.wide.u32 {from}, {part}, 1, {from};"));
    let [column, piece] = regs(k);
    // lane 4 c + i of warp w: piece i of column 32 w + c, and of those eight, sixteen and 24 behind it
    k.line(format!("shr.u32 {column}, {thread}, 5;"));
    k.line(format!("shl.b32 {column}, {column}, 5;"));
    k.line(format!("bfe.u32 {tmp}, {thread}, 2, 3;"));
    k.line(format!("add.u32 {column}, {column}, {tmp};"));
    k.line(format!("and.b32 {piece}, {thread}, 3;"));
    k.line(format!("mad.wide.u32 {from}, {column}, {LINE}, {from};"));
    k.line(format!("mad.wide.u32 {from}, {piece}, 16, {from};"));
    k.line(format!("mad.lo.u32 {to}, {column}, {PART}, {at};"));
    k.line(format!("bfe.u32 {tmp}, {piece}, 1, 1;"));
    k.line(format!(
        "mad.lo.u32 {to}, {tmp}, {}, {to};",
        ROWS * WARPS * PITCH
    ));
    k.line(format!("bfe.u32 {tmp}, {piece}, 0, 1;"));
    k.line(format!("mad.lo.u32 {to}, {tmp}, 16, {to};"));
    k.line(format!("shr.u32 {tmp}, {thread}, 2;"));
    k.line(format!(
        "mad.wide.u32 {scales}, {tmp}, {TILE_ROWS}, {scales};"
    ));
    k.line(format!("and.b32 {tmp}, {thread}, 3;"));
    k.line(format!("mad.wide.u32 {scales}, {tmp}, 16, {scales};"));
    k.line(format!("add.u64 {scales}, {scales}, {};", columns * LINE));
    k.line(format!(
        "mad.lo.u32 {scales_to}, {thread}, 16, {};",
        at + SPAN * PART
    ));
    let asks = k.reg(RegClass::Pred);
    k.line(format!("setp.lt.u32 {asks}, {thread}, 16;"));
    let next = i64::from(ROWS * WARPS);
    vec![
        Copy {
            from,
            to,
            asks: None,
            spare: None,
            behind: (0..4)
                .map(|eight| [eight * 8 * LINE, eight * 8 * PART])
                .collect(),
            step: [SPAN * LINE; 2],
            back: next / 2 - i64::from(columns * LINE),
            ahead: None,
        },
        Copy {
            from: scales,
            to: scales_to,
            asks: Some(asks),
            spare: None,
            behind: (0..HEIGHTS)
                .map(|own| [own * ROWS * WARPS, own * ROWS * WARPS * PITCH])
                .collect(),
            step: [SPAN / 32 * TILE_ROWS; 2],
            back: next - i64::from(columns / 32 * TILE_ROWS),
            ahead: None,
        },
    ]
}

/// Where a lane asks the second cache for its share of a tile's codes: 64 bytes of a stage, `first` the block's first row and
/// `thread` the lane's number in the block. Every block of a tile reads other rows of the same lines, so the blocks divide the
/// lines between them. What one of them asks for is what all of them wait for.
pub(super) fn ahead(
    k: &mut KernelBuilder,
    [weights, first, thread]: [Reg; 3],
    columns: u32,
) -> Reg {
    let far = k.reg(RegClass::B64);
    let [tile, share, tmp] = regs(k);
    k.line(format!("div.u32 {tile}, {first}, {TILE_ROWS};"));
    k.line(format!(
        "mad.wide.u32 {far}, {tile}, {}, {weights};",
        TILE_ROWS * columns / 32 * 17
    ));
    k.line(format!("rem.u32 {share}, {first}, {TILE_ROWS};"));
    k.line(format!("div.u32 {share}, {share}, {BLOCK};"));
    k.line(format!("mad.lo.u32 {share}, {share}, {SPAN}, {thread};"));
    k.line(format!("div.u32 {tmp}, {share}, {SHARES};"));
    k.line(format!("mad.wide.u32 {far}, {tmp}, {LINE}, {far};"));
    k.line(format!("rem.u32 {tmp}, {share}, {SHARES};"));
    k.line(format!(
        "mad.wide.u32 {far}, {tmp}, {}, {far};",
        HEIGHTS * PART
    ));
    far
}

/// Ask the second cache for so many `stages` from the lane's place on, where `asks` holds, and go behind them.
pub(super) fn burst(k: &mut KernelBuilder, asks: Reg, far: Reg, stages: u32) {
    for stage in 0..stages {
        for sector in 0..HEIGHTS * PART / 32 {
            let at = stage * SPAN * LINE + 32 * sector;
            k.line(format!("@{asks} prefetch.global.L2 [{far}+{at}];"));
        }
    }
    k.line(format!("add.u64 {far}, {far}, {};", stages * SPAN * LINE));
}
