// =============================================================================
// File: tiles.rs
// Description: MXFP4 matrices in the tiles of a tensor group's chain, as the INT8 tile multiplies them.
// Example: copies.extend(tiles::copies(k, place, stride, weights_at)); let block = reader.block(k, buffer, 0);
// =============================================================================

//! A tensor group's card holds its share of the experts once, in the tiles that `nano_chain` reads: 16 rows of 32 columns
//! each, their codes as the lanes of the matrix unit take them and the rows' scales behind them. The tiles of 16 rows follow
//! each other over the columns, so what a warp reads of a stage lies together, and 16 rows have the bytes that the file
//! gives them. A lane's four neighbours of each half block stand side by side there, where a row of activation codes weaves
//! them, so they are woven here behind their decoding.

use super::super::super::mxfp4_gemm_s8::{decode_paired, scale_factor};
use super::{Block, Copy, ROWS, SPAN, Tables, woven};
use crate::emitter::{KernelBuilder, Reg, RegClass};

/// Bytes of a tile's codes and of the tile.
const CODES: u32 = 256;
const TILE: u32 = CODES + ROWS;
/// Bytes of a warp's part of a stage, and what a row counts for of them.
const PART: u32 = SPAN / 32 * TILE;
pub(super) const PITCH: u32 = PART / ROWS;
const _: () = assert!(PART.is_multiple_of(16) && PITCH * ROWS == PART);

/// Where a lane reads a stage.
pub(super) struct TileReader {
    /// Its two words of the first tile, and the scale of its row `g` there.
    own: Reg,
    scale: Reg,
    tables: Tables,
}

impl TileReader {
    /// The place of a lane whose stage of weights lies `at` bytes into the shared memory of it.
    pub(super) fn new(
        k: &mut KernelBuilder,
        [lane, g, warp]: [Reg; 3],
        at: u32,
        tables: Tables,
    ) -> Self {
        let [own, scale] = [0; 2].map(|_| k.reg(RegClass::B32));
        k.line(format!("mad.lo.u32 {scale}, {warp}, {PART}, {at};"));
        k.line(format!("mad.lo.u32 {own}, {lane}, 8, {scale};"));
        k.line(format!("add.u32 {scale}, {scale}, {g};"));
        Self { own, scale, tables }
    }

    /// Block `b` of the stage at `buffer`.
    pub(super) fn block(&self, k: &mut KernelBuilder, buffer: Reg, b: u32) -> Block {
        let [own, scale, low, high] = [0; 4].map(|_| k.reg(RegClass::B32));
        k.line(format!("add.u32 {own}, {buffer}, {};", self.own));
        k.line(format!("add.u32 {scale}, {buffer}, {};", self.scale));
        k.line(format!(
            "ld.shared.v2.b32 {{{low}, {high}}}, [{own}+{}];",
            b * TILE
        ));
        // a word has the neighbours of row `g` and of row `g + 8`, the first half's and then the second's
        let [first, last] =
            [low, high].map(|word| decode_paired(k, word, &self.tables.0, self.tables.1));
        let above = woven(k, [first.0, last.0]);
        let below = woven(k, [first.1, last.1]);
        let scales = [0, ROWS / 2].map(|down| {
            let byte = k.reg(RegClass::B32);
            k.line(format!(
                "ld.shared.u8 {byte}, [{scale}+{}];",
                b * TILE + CODES + down
            ));
            // the codes are twice the values
            let value = scale_factor(k, byte);
            k.line(format!("mul.rn.f32 {value}, {value}, 0f3f000000;"));
            value
        });
        Block {
            codes: [above[0], below[0], above[1], below[1]],
            scales: vec![scales],
            factor: None,
            least: None,
        }
    }
}

/// The copies of a stage: the lanes of a warp take its bytes in order, two pieces each and the first four a third. `first` is
/// the warp's first row, `at` the stage's place and `back` how far the next block of rows lies behind the end of this one.
pub(super) fn copies(
    k: &mut KernelBuilder,
    [weights, first, lane, warp]: [Reg; 4],
    [stride, at]: [u32; 2],
    back: i64,
) -> Vec<Copy> {
    let from = k.reg(RegClass::B64);
    let to = k.reg(RegClass::B32);
    k.line(format!(
        "mad.wide.u32 {from}, {first}, {stride}, {weights};"
    ));
    k.line(format!("mad.wide.u32 {from}, {lane}, 16, {from};"));
    k.line(format!("mad.lo.u32 {to}, {warp}, {PART}, {at};"));
    k.line(format!("mad.lo.u32 {to}, {lane}, 16, {to};"));
    let (last, last_to) = (k.reg(RegClass::B64), k.reg(RegClass::B32));
    let asks = k.reg(RegClass::Pred);
    k.line(format!("add.u64 {last}, {from}, 1024;"));
    k.line(format!("add.u32 {last_to}, {to}, 1024;"));
    k.line(format!(
        "setp.lt.u32 {asks}, {lane}, {};",
        (PART - 1024) / 16
    ));
    let copy = |from, to, asks, behind| Copy {
        from,
        to,
        asks,
        spare: None,
        behind,
        step: [PART; 2],
        back,
        ahead: None,
    };
    vec![
        copy(from, to, None, vec![[0, 0], [512, 512]]),
        copy(last, last_to, Some(asks), vec![[0, 0]]),
    ]
}

/// Where a lane asks the second cache for its warp's rows: a sector of every 1,024 bytes.
pub(super) fn ahead(k: &mut KernelBuilder, [weights, first, lane]: [Reg; 3], stride: u32) -> Reg {
    let far = k.reg(RegClass::B64);
    k.line(format!("mad.wide.u32 {far}, {first}, {stride}, {weights};"));
    k.line(format!("mad.wide.u32 {far}, {lane}, 32, {far};"));
    far
}

/// Ask the second cache for so many `stages` from the lane's place on, where `asks` holds, and go behind them.
pub(super) fn burst(k: &mut KernelBuilder, asks: Reg, [far, lane]: [Reg; 2], stages: u32) {
    let bytes = stages * PART;
    for at in (0..bytes / 1024).map(|i| i * 1024) {
        k.line(format!("@{asks} prefetch.global.L2 [{far}+{at}];"));
    }
    let rest = bytes % 1024;
    if rest > 0 {
        let own = k.reg(RegClass::Pred);
        k.line(format!(
            "setp.lt.and.u32 {own}, {lane}, {}, {asks};",
            rest.div_ceil(32)
        ));
        k.line(format!(
            "@{own} prefetch.global.L2 [{far}+{}];",
            bytes - rest
        ));
    }
    k.line(format!("add.u64 {far}, {far}, {bytes};"));
}
