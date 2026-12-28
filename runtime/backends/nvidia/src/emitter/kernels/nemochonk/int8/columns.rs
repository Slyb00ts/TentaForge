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
//!
//! **Where a column lies in the stage.** Sixteen bytes of a column, the rows of two warps, are a slot. The lanes of a warp
//! read slots that are two columns apart to turn them, and columns of either parity to multiply them. [`slot`] spreads both
//! over the banks of the shared memory: in the order of the columns 32 lanes met on four banks of 32.

use super::super::super::mxfp4_gemm_s8::decode_paired;
use super::{Block, Copy, ROWS, SPAN, Tables, WARPS};
use crate::emitter::{KernelBuilder, Reg, RegClass};
use tenta_execution_artifact::{TURNED_LINE, TURNED_ROWS};

/// Rows of a turned tile and the bytes of its lines, each the codes of one column.
const TILE_ROWS: u32 = TURNED_ROWS as u32;
const LINE: u32 = TURNED_LINE as u32;
/// Groups of warps whose rows a stage holds, so that a block reads both sectors of its half lines together.
const GROUPS: u32 = 2;
/// Bytes of a column that a group's rows take.
const PART: u32 = ROWS * WARPS / 2;
const _: () = assert!(GROUPS * PART == 64);
/// Rows of a group, and their bytes in a stage.
const GROUP: u32 = ROWS * WARPS;
const GROUP_BYTES: u32 = GROUP * PITCH;
/// Rows of a block, which has a lane for each sector of a stage's codes, and the blocks of a tile, which are the shares of a
/// line.
const BLOCK: u32 = GROUPS * GROUP;
const LANES: u32 = 32 * WARPS * GROUPS;
const SHARES: u32 = LINE / (GROUPS * PART);
const _: () = assert!(LANES * 32 == SPAN * GROUPS * PART && SHARES * BLOCK == TILE_ROWS);
/// Bytes a row of a stage takes in shared memory: its codes and four scales.
pub(super) const PITCH: u32 = SPAN / 2 + SPAN / 32;
/// Bytes of a slot.
const SLOT: u32 = 16;
/// Bytes of the slots of a stage that hold the same rows. A group's rows are two such runs, [`PART`] bytes a column.
const RUN: u32 = SPAN * SLOT;
const _: () = assert!(2 * RUN == SPAN * PART);

/// The slot of a column of a stage: the columns `2 i` of each sixteen come first and then the ones beside them, whose
/// pairs are swapped.
const fn slot(column: u32) -> u32 {
    let (odd, pair) = (column % 2, column / 2 % 8);
    column / 16 * 16 + 8 * odd + (pair ^ odd)
}

/// `to` gets the place of the column in `column`, one of a stage, with a multiple of eight that is known behind it.
fn slot_of(k: &mut KernelBuilder, column: Reg) -> Reg {
    let [to, odd, pair] = regs(k);
    k.line(format!("and.b32 {odd}, {column}, 1;"));
    k.line(format!("bfe.u32 {pair}, {column}, 1, 3;"));
    k.line(format!("xor.b32 {pair}, {pair}, {odd};"));
    k.line(format!("and.b32 {to}, {column}, -16;"));
    k.line(format!("mad.lo.u32 {to}, {odd}, 8, {to};"));
    k.line(format!("add.u32 {to}, {to}, {pair};"));
    k.line(format!("mul.lo.u32 {to}, {to}, {SLOT};"));
    to
}

/// Where a lane turns a stage and reads it.
pub(super) struct TurnedReader {
    /// The words of the even columns that the lane turns and of the odd ones, the word that it reads of a block's first
    /// register and of the last one, and the rotation of both.
    turn: [Reg; 2],
    own: [Reg; 2],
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
        let [rotation, scale, tmp, column, half, group] = regs(k);
        // where the rows of the warp's group begin, and of them its half of a slot in the run that has its rows
        k.line(format!("shr.u32 {group}, {warp}, {};", WARPS.ilog2()));
        k.line(format!("mad.lo.u32 {group}, {group}, {GROUP_BYTES}, {at};"));
        k.line(format!("bfe.u32 {tmp}, {warp}, 1, 1;"));
        k.line(format!("mad.lo.u32 {half}, {tmp}, {RUN}, {group};"));
        k.line(format!("and.b32 {tmp}, {warp}, 1;"));
        k.line(format!("mad.lo.u32 {half}, {tmp}, {}, {half};", ROWS / 2));
        // the lane turns columns `32 b + 2 i` and the three beside them
        let turn = [0, 1].map(|odd| {
            k.line(format!("shr.u32 {tmp}, {lane}, 3;"));
            k.line(format!("shl.b32 {column}, {tmp}, 5;"));
            k.line(format!("and.b32 {tmp}, {lane}, 7;"));
            k.line(format!("mad.lo.u32 {column}, {tmp}, 2, {column};"));
            k.line(format!("add.u32 {column}, {column}, {odd};"));
            let at = slot_of(k, column);
            k.line(format!("add.u32 {at}, {at}, {half};"));
            at
        });
        // register `g` of eight goes back to the place of a member's word: bit 1 is 16 columns and bit 2 one
        let own = [0, 2].map(|first| {
            k.line(format!("mul.lo.u32 {column}, {t}, 4;"));
            for (bit, columns) in [(1, 16), (2, 1)] {
                k.line(format!("bfe.u32 {tmp}, {g}, {bit}, 1;"));
                k.line(format!("mad.lo.u32 {column}, {tmp}, {columns}, {column};"));
            }
            k.line(format!("add.u32 {column}, {column}, {first};"));
            let at = slot_of(k, column);
            k.line(format!("and.b32 {tmp}, {g}, 1;"));
            k.line(format!("mad.lo.u32 {at}, {tmp}, 4, {at};"));
            k.line(format!("add.u32 {at}, {at}, {half};"));
            at
        });
        k.line(format!("and.b32 {rotation}, {g}, 3;"));
        k.line(format!("shl.b32 {rotation}, {rotation}, 2;"));
        k.line(format!("and.b32 {tmp}, {warp}, {};", WARPS - 1));
        k.line(format!("mad.lo.u32 {scale}, {tmp}, {ROWS}, {g};"));
        k.line(format!("add.u32 {scale}, {scale}, {group};"));
        k.line(format!("add.u32 {scale}, {scale}, {};", SPAN * PART));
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
        let at = self.turn.map(|turn| {
            let [at] = regs(k);
            k.line(format!("add.u32 {at}, {buffer}, {turn};"));
            at
        });
        // the four columns of a register: the first, the one sixteen behind it, and those beside both
        let members = [
            (at[0], 0),
            (at[0], 16 * SLOT),
            (at[1], 0),
            (at[1], 16 * SLOT),
        ];
        let read = members.map(|(at, behind)| {
            let two: [Reg; 2] = regs(k);
            k.line(format!(
                "ld.shared.v2.b32 {{{}, {}}}, [{at}+{behind}];",
                two[0], two[1],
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
        for (two, (at, behind)) in words.as_chunks::<2>().0.iter().zip(members) {
            k.line(format!(
                "st.shared.v2.b32 [{at}+{behind}], {{{}, {}}};",
                two[0], two[1]
            ));
        }
    }

    /// Block `b` of the stage at `buffer`, which the warp has turned.
    pub(super) fn block(&self, k: &mut KernelBuilder, buffer: Reg, b: u32) -> Block {
        let [scale] = regs(k);
        k.line(format!("add.u32 {scale}, {buffer}, {};", self.scale));
        let [first, last] = self.own.map(|own| {
            let [at, word] = regs(k);
            k.line(format!("add.u32 {at}, {buffer}, {own};"));
            k.line(format!("ld.shared.b32 {word}, [{at}+{}];", 32 * b * SLOT));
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

/// The codes and the scales of a block's rows in the first line of its run: `first` is the block's first row.
fn begin(k: &mut KernelBuilder, [weights, first]: [Reg; 2], columns: u32) -> [Reg; 2] {
    let [tile, part] = regs(k);
    let [codes, scales] = [0; 2].map(|_| k.reg(RegClass::B64));
    k.line(format!("div.u32 {tile}, {first}, {TILE_ROWS};"));
    k.line(format!("rem.u32 {part}, {first}, {TILE_ROWS};"));
    k.line(format!(
        "mad.wide.u32 {codes}, {tile}, {}, {weights};",
        TILE_ROWS * columns / 32 * 17
    ));
    k.line(format!("mad.wide.u32 {scales}, {part}, 1, {codes};"));
    k.line(format!("add.u64 {scales}, {scales}, {};", columns * LINE));
    k.line(format!("shr.u32 {part}, {part}, 1;"));
    k.line(format!("mad.wide.u32 {codes}, {part}, 1, {codes};"));
    [codes, scales]
}

/// The copies of a stage of a matrix of `columns`: four lanes side by side take the 64 bytes of a column, so that one
/// instruction reads both of its sectors whole, and the first sixteen lanes the scales. `first` is the block's first row,
/// `thread` the lane's number in the block and `at` the stage's place.
pub(super) fn copies(
    k: &mut KernelBuilder,
    [weights, first, thread]: [Reg; 3],
    columns: u32,
    at: u32,
) -> Vec<Copy> {
    let [tmp, to, scales_to] = regs(k);
    let [from, scales] = begin(k, [weights, first], columns);
    let [column, piece] = regs(k);
    // lane 4 c + i of warp w of a group: piece i of column 32 w + c, or 16 behind it for the second group, and of the one
    // eight behind that
    k.line(format!("bfe.u32 {column}, {thread}, 5, {};", WARPS.ilog2()));
    k.line(format!("shl.b32 {column}, {column}, 5;"));
    k.line(format!(
        "shr.u32 {tmp}, {thread}, {};",
        (32 * WARPS).ilog2()
    ));
    k.line(format!("mad.lo.u32 {column}, {tmp}, 16, {column};"));
    k.line(format!("bfe.u32 {tmp}, {thread}, 2, 3;"));
    k.line(format!("add.u32 {column}, {column}, {tmp};"));
    k.line(format!("and.b32 {piece}, {thread}, 3;"));
    k.line(format!("mad.wide.u32 {from}, {column}, {LINE}, {from};"));
    k.line(format!("mad.wide.u32 {from}, {piece}, 16, {from};"));
    let place = slot_of(k, column);
    k.line(format!("add.u32 {to}, {place}, {at};"));
    k.line(format!("bfe.u32 {tmp}, {piece}, 1, 1;"));
    k.line(format!("mad.lo.u32 {to}, {tmp}, {GROUP_BYTES}, {to};"));
    k.line(format!("bfe.u32 {tmp}, {piece}, 0, 1;"));
    k.line(format!("mad.lo.u32 {to}, {tmp}, {RUN}, {to};"));
    k.line(format!("shr.u32 {tmp}, {thread}, 2;"));
    k.line(format!(
        "mad.wide.u32 {scales}, {tmp}, {TILE_ROWS}, {scales};"
    ));
    k.line(format!("and.b32 {tmp}, {thread}, 3;"));
    k.line(format!("mad.wide.u32 {scales}, {tmp}, 16, {scales};"));
    k.line(format!(
        "mad.lo.u32 {scales_to}, {thread}, 16, {};",
        at + SPAN * PART
    ));
    let asks = k.reg(RegClass::Pred);
    k.line(format!("setp.lt.u32 {asks}, {thread}, 16;"));
    vec![
        Copy {
            from,
            to,
            asks: None,
            spare: None,
            behind: (0..32 / (8 * GROUPS))
                .map(|eight| [eight * 8 * LINE, slot(8 * eight) * SLOT])
                .collect(),
            step: [SPAN * LINE; 2],
            back: 0,
            ahead: None,
        },
        Copy {
            from: scales,
            to: scales_to,
            asks: Some(asks),
            spare: None,
            behind: (0..GROUPS)
                .map(|own| [own * GROUP, own * GROUP_BYTES])
                .collect(),
            step: [SPAN / 32 * TILE_ROWS; 2],
            back: 0,
            ahead: None,
        },
    ]
}

/// Rows of a block whose lanes [`share`] a stage: those of 128 bytes of a line.
const SHARED: u32 = 256;
const _: () = assert!(TILE_ROWS.is_multiple_of(SHARED));

/// Queue a lane's share of `stage` of a block over [`SHARED`] rows, whose weights lie at `to` in shared memory: a sixteenth
/// of the rows' codes in two columns eight apart, and the first sixteen lanes the scales. The bank's matrix begins `matrix` bytes into it,
/// `first` is the block's first row and `thread` the lane's number.
pub(super) fn share(
    k: &mut KernelBuilder,
    [bank, matrix, first, thread]: [Reg; 4],
    (columns, stage): (u32, Reg),
    to: Reg,
) {
    let [at, column, piece, here, tmp, part] = regs(k);
    let [from, scales] = [0; 2].map(|_| k.reg(RegClass::B64));
    k.line(format!("div.u32 {at}, {first}, {TILE_ROWS};"));
    let bytes = TILE_ROWS * columns / 32 * 17;
    k.line(format!("mad.lo.u32 {at}, {at}, {bytes}, {matrix};"));
    k.line(format!("rem.u32 {part}, {first}, {TILE_ROWS};"));
    // lane 8 c + i: piece i of column c, or of that one of the next sixteen columns
    k.line(format!("shr.u32 {tmp}, {thread}, 3;"));
    k.line(format!("and.b32 {column}, {tmp}, 7;"));
    k.line(format!("shr.u32 {tmp}, {tmp}, 3;"));
    k.line(format!("mad.lo.u32 {column}, {tmp}, 16, {column};"));
    k.line(format!("and.b32 {piece}, {thread}, 7;"));
    let place = slot_of(k, column);
    k.line(format!("mad.lo.u32 {tmp}, {stage}, {SPAN}, {column};"));
    k.line(format!("mad.lo.u32 {tmp}, {tmp}, {LINE}, {at};"));
    k.line(format!("mad.lo.u32 {tmp}, {piece}, {SLOT}, {tmp};"));
    k.line(format!("mad.wide.u32 {from}, {tmp}, 1, {bank};"));
    // two rows a byte
    k.line(format!("shr.u32 {tmp}, {part}, 1;"));
    k.line(format!("mad.wide.u32 {from}, {tmp}, 1, {from};"));
    k.line(format!("shr.u32 {tmp}, {piece}, 1;"));
    k.line(format!("mad.lo.u32 {here}, {tmp}, {GROUP_BYTES}, {place};"));
    k.line(format!("and.b32 {tmp}, {piece}, 1;"));
    k.line(format!("mad.lo.u32 {here}, {tmp}, {RUN}, {here};"));
    k.line(format!("add.u32 {here}, {here}, {to};"));
    for eight in [0, 8] {
        let (here_on, there) = (slot(eight) * SLOT, eight * LINE);
        k.line(format!(
            "cp.async.cg.shared.global [{here}+{here_on}], [{from}+{there}], 16;"
        ));
    }
    let asks = k.reg(RegClass::Pred);
    k.line(format!("setp.lt.u32 {asks}, {thread}, 16;"));
    k.line(format!("shr.u32 {tmp}, {thread}, 2;"));
    k.line(format!("mad.lo.u32 {tmp}, {tmp}, {TILE_ROWS}, {at};"));
    k.line(format!(
        "mad.lo.u32 {tmp}, {stage}, {}, {tmp};",
        SPAN / 32 * TILE_ROWS
    ));
    k.line(format!("add.u32 {tmp}, {tmp}, {};", columns * LINE));
    k.line(format!("and.b32 {here}, {thread}, 3;"));
    k.line(format!("mad.lo.u32 {tmp}, {here}, 16, {tmp};"));
    k.line(format!("add.u32 {tmp}, {tmp}, {part};"));
    k.line(format!("mad.wide.u32 {scales}, {tmp}, 1, {bank};"));
    k.line(format!("mad.lo.u32 {here}, {thread}, 16, {to};"));
    for group in 0..SHARED / GROUP {
        k.line(format!(
            "@{asks} cp.async.cg.shared.global [{here}+{}], [{scales}+{}], 16;",
            SPAN * PART + group * GROUP_BYTES,
            group * GROUP
        ));
    }
}

/// Where a lane asks the second cache for its share of a tile's codes: a sector of a stage, `first` the block's first row and
/// `thread` the lane's number in the block. Every block of a tile reads other rows of the same lines, so the blocks divide the
/// lines between them. What one of them asks for is what all of them wait for.
pub(super) fn ahead(
    k: &mut KernelBuilder,
    [weights, first, thread]: [Reg; 3],
    columns: u32,
) -> Reg {
    const SECTORS: u32 = LINE / 32;
    let far = k.reg(RegClass::B64);
    let [tile, share, tmp] = regs(k);
    k.line(format!("div.u32 {tile}, {first}, {TILE_ROWS};"));
    k.line(format!(
        "mad.wide.u32 {far}, {tile}, {}, {weights};",
        TILE_ROWS * columns / 32 * 17
    ));
    k.line(format!("rem.u32 {share}, {first}, {TILE_ROWS};"));
    k.line(format!("div.u32 {share}, {share}, {BLOCK};"));
    k.line(format!("mad.lo.u32 {share}, {share}, {LANES}, {thread};"));
    k.line(format!("div.u32 {tmp}, {share}, {SECTORS};"));
    k.line(format!("mad.wide.u32 {far}, {tmp}, {LINE}, {far};"));
    k.line(format!("rem.u32 {tmp}, {share}, {SECTORS};"));
    k.line(format!("mad.wide.u32 {far}, {tmp}, 32, {far};"));
    far
}

/// Ask the second cache for so many `stages` from the lane's place on, where `asks` holds, and go behind them.
pub(super) fn burst(k: &mut KernelBuilder, asks: Reg, far: Reg, stages: u32) {
    for stage in 0..stages {
        let at = stage * SPAN * LINE;
        k.line(format!("@{asks} prefetch.global.L2 [{far}+{at}];"));
    }
    k.line(format!("add.u64 {far}, {far}, {};", stages * SPAN * LINE));
}
