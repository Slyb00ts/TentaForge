// =============================================================================
// File: threads.rs
// Description: A Q8_0 matrix in the order that the lanes of a warp take it, how a card lays it and how the INT8 tile reads it.
// Example: let kernel = int8_threads(target)?;
// =============================================================================

//! A tile that copies its weights into shared memory writes every byte of them there and reads it again, once for each
//! 128 rows of a matrix, though only the warp that copied them needs them. Here the file's bytes lie so that each lane loads
//! its own words of the matrix instruction from the card's memory into registers, a stage or more ahead of their product, and
//! shared memory holds the tokens' codes alone. The idea is QEngine's (its prompt tile reads its weights so).
//!
//! **Layout.** A piece is 16 rows by 128 columns, as many bytes as the file has for them. First the codes of its four blocks of
//! 32 columns, 512 bytes each: 16 bytes a lane, the four words that `mma.sync.m16n8k32` takes of it. Behind them the FP16
//! scales, 16 bytes for the rows `g` and `g + 8` of each four lanes: the two of each block. The pieces of a row of them follow
//! each other, so sixteen rows begin where the file's do.
//!
//! **Numerics.** The codes and scales are the file's, and so are a product's bits.

use super::{Block, ROWS, SPAN};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Bytes of the codes of a block of 32 columns in a piece, and of a whole one.
const BLOCK: u32 = 512;
const PIECE: u32 = ROWS * SPAN / 32 * 34;
/// Stages of weights in registers behind the one that is multiplied. A block that alone reads its matrix waits for the memory
/// and asks for more, where its few tokens leave registers for them.
const AHEAD: [usize; 2] = [1, 3];

/// The launch of [`int8_threads`] over a matrix of `columns` and `rows`, whole pieces of either.
#[must_use]
pub fn int8_threads_grid([columns, rows]: [u32; 2]) -> Option<LaunchConfig> {
    (columns > 0 && columns.is_multiple_of(2 * SPAN) && rows > 0 && rows.is_multiple_of(ROWS))
        .then_some(LaunchConfig {
            grid: [columns / SPAN, rows / ROWS, 1],
            block: [32, 1, 1],
            dynamic_shared_bytes: 0,
        })
}

/// Lay a `Q8_0` matrix anew. Bind `weights`, the file's rows, and `out`, as many bytes elsewhere at a multiple of 16, then the
/// columns of a row.
/// # Errors
/// Invalid PTX.
pub fn int8_threads(target: Target) -> Result<PtxKernel, EmitError> {
    let mut builder = KernelBuilder::new(target, "nano_int8_threads")?;
    let k = &mut builder;
    k.exact_block([32, 1, 1])?;
    for name in ["weights", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("columns", ArgKind::U32)?;
    let weights = k.ld_param("weights")?;
    let out = k.ld_param("out")?;
    let columns = k.ld_param("columns")?;
    let [lane, g, t, stride, piece, tmp] = [0; 6].map(|_| k.reg(RegClass::B32));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("shr.u32 {g}, {lane}, 2;"));
    k.line(format!("and.b32 {t}, {lane}, 3;"));
    k.line(format!("shr.u32 {stride}, {columns}, 5;"));
    k.line(format!("mul.lo.u32 {stride}, {stride}, 34;"));
    // the block's piece, there and here
    k.line(format!("mov.u32 {piece}, %ctaid.x;"));
    k.line(format!("mov.u32 {tmp}, %ctaid.y;"));
    k.line(format!("mul.lo.u32 {tmp}, {tmp}, {ROWS};"));
    for at in [weights, out] {
        k.line(format!("mad.wide.u32 {at}, {tmp}, {stride}, {at};"));
    }
    k.line(format!(
        "mad.wide.u32 {weights}, {piece}, {}, {weights};",
        PIECE / ROWS
    ));
    k.line(format!("mad.wide.u32 {out}, {piece}, {PIECE}, {out};"));
    // the rows `g` and `g + 8`
    let above = k.reg(RegClass::B64);
    k.line(format!("mad.wide.u32 {above}, {g}, {stride}, {weights};"));
    let below = k.reg(RegClass::B64);
    k.line(format!("mad.wide.u32 {below}, {stride}, 8, {above};"));
    let [codes, codes_below] = [above, below].map(|row| {
        let at = k.reg(RegClass::B64);
        k.line(format!("mad.wide.u32 {at}, {t}, 4, {row};"));
        at
    });
    let to = k.reg(RegClass::B64);
    k.line(format!("mad.wide.u32 {to}, {lane}, 16, {out};"));
    for block in 0..SPAN / 32 {
        let words =
            [(0, codes), (0, codes_below), (2, codes), (2, codes_below)].map(|(half, at)| {
                let two = [0, 16].map(|behind| {
                    let two = k.reg(RegClass::B32);
                    k.line(format!(
                        "ld.global.u16 {two}, [{at}+{}];",
                        34 * block + 2 + half + behind
                    ));
                    two
                });
                let word = k.reg(RegClass::B32);
                k.line(format!("prmt.b32 {word}, {}, {}, 0x5140;", two[0], two[1]));
                word
            });
        let [a, b, c, d] = words;
        k.line(format!(
            "st.global.v4.b32 [{to}+{}], {{{a}, {b}, {c}, {d}}};",
            BLOCK * block
        ));
    }
    // a lane has both scales of block `t`
    let scales = [above, below].map(|row| {
        let (at, scale) = (k.reg(RegClass::B64), k.reg(RegClass::B32));
        k.line(format!("mad.wide.u32 {at}, {t}, 34, {row};"));
        k.line(format!("ld.global.u16 {scale}, [{at}];"));
        scale
    });
    k.line(format!("shl.b32 {tmp}, {}, 16;", scales[1]));
    k.line(format!("or.b32 {tmp}, {tmp}, {};", scales[0]));
    k.line(format!("mad.wide.u32 {to}, {lane}, 4, {out};"));
    k.line(format!(
        "st.global.b32 [{to}+{}], {tmp};",
        BLOCK * SPAN / 32
    ));
    k.line("ret;");
    builder.finish()
}

/// What a lane has of a stage: the words of its four blocks and the scales of its two rows.
type Stage = [[Reg; 4]; 5];

fn stage(k: &mut KernelBuilder) -> Stage {
    [[0; 4]; 5].map(|four| four.map(|_| k.reg(RegClass::B32)))
}

/// The weights of a lane on their way: of the stage that is multiplied and of those behind it.
pub(super) struct ThreadReader {
    /// Where its codes of the next stage lie, and its scales of it.
    codes: Reg,
    scales: Reg,
    held: Vec<Stage>,
}

impl ThreadReader {
    /// The reader of a lane, `g` its row, whose warp's sixteen rows begin at `first` of a matrix with rows of `stride` bytes.
    pub(super) fn new(
        k: &mut KernelBuilder,
        weights: Reg,
        [lane, g, first]: [Reg; 3],
        stride: u32,
        ahead: bool,
    ) -> Self {
        let [codes, scales] = [0; 2].map(|_| k.reg(RegClass::B64));
        k.line(format!(
            "mad.wide.u32 {codes}, {first}, {stride}, {weights};"
        ));
        k.line(format!("mad.wide.u32 {scales}, {g}, 16, {codes};"));
        k.line(format!("mad.wide.u32 {codes}, {lane}, 16, {codes};"));
        let held = (0..=AHEAD[usize::from(ahead)]).map(|_| stage(k)).collect();
        Self {
            codes,
            scales,
            held,
        }
    }

    /// Load the next stage, where `guard` holds.
    fn load(&self, k: &mut KernelBuilder, into: &Stage, guard: Option<Reg>) {
        let guard = guard.map_or(String::new(), |guard| format!("@{guard} "));
        for (block, [a, b, c, d]) in (0..).zip(into) {
            let from = if block < SPAN / 32 {
                self.codes
            } else {
                self.scales
            };
            k.line(format!(
                "{guard}ld.global.v4.b32 {{{a}, {b}, {c}, {d}}}, [{from}+{}];",
                BLOCK * block
            ));
        }
        for from in [self.codes, self.scales] {
            k.line(format!("add.u64 {from}, {from}, {PIECE};"));
        }
    }

    /// No weights, which nobody multiplies: a register is never read before it is written.
    fn none(k: &mut KernelBuilder, into: &Stage) {
        for reg in into.iter().flatten() {
            k.line(format!("mov.b32 {reg}, 0;"));
        }
    }

    /// Load the first stages of a matrix of `count`.
    pub(super) fn start(&self, k: &mut KernelBuilder, count: u32) {
        for (number, held) in (0..count.max(self.held.len() as u32)).zip(&self.held) {
            if number < count {
                self.load(k, held, None);
            } else {
                Self::none(k, held);
            }
        }
    }

    /// Load the stage behind those on their way, where so many are `left` with the one that is multiplied.
    pub(super) fn next(&self, k: &mut KernelBuilder, left: Reg) -> Stage {
        let (next, more) = (stage(k), k.reg(RegClass::Pred));
        Self::none(k, &next);
        k.line(format!("setp.gt.u32 {more}, {left}, {};", self.held.len()));
        self.load(k, &next, Some(more));
        next
    }

    /// Go on to the next stage, whose product comes now, with `last` behind the others.
    pub(super) fn turn(&self, k: &mut KernelBuilder, last: &Stage) {
        for (i, held) in self.held.iter().enumerate() {
            let behind = self.held.get(i + 1).unwrap_or(last);
            for (to, from) in held.iter().flatten().zip(behind.iter().flatten()) {
                k.line(format!("mov.b32 {to}, {from};"));
            }
        }
    }

    /// Block `b` of the stage that is multiplied.
    pub(super) fn block(&self, k: &mut KernelBuilder, b: u32) -> Block {
        let b = b as usize;
        let word = self.held[0][4][b];
        let scales = [0, 16].map(|bits| {
            let (one, half) = (k.reg(RegClass::B32), k.reg(RegClass::B16));
            let scale = k.reg(RegClass::F32);
            k.line(format!("shr.u32 {one}, {word}, {bits};"));
            k.line(format!("cvt.u16.u32 {half}, {one};"));
            k.line(format!("cvt.f32.f16 {scale}, {half};"));
            scale
        });
        Block {
            codes: self.held[0][b],
            scales: vec![scales],
            factor: None,
            least: None,
        }
    }
}
