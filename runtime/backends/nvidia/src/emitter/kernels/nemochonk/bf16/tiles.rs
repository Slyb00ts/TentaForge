// =============================================================================
// File: tiles.rs
// Description: The BF16 products of a Nano prompt over the tiles that a tensor group's chain has for its decode rows: one copy for both.
// Example: let kernel = nano_bf16_tiles(target, Stored::Sums, Lift::Exponents)?; let launch = share.launch(tokens, tiles, rows, bytes, stored)?;
// =============================================================================

//! The chain lays a matrix as tiles of 16 rows and 32 columns ([`nano_chain_arrange_bf16`]). Lane `4g + t` has 32 bytes of a tile: columns
//! `4t` to `4t + 3` of row `g`, the same of row `g + 8`, then both sixteen columns further on. A unit is all tiles of 16 rows.
//!
//! **The bits are those of [`nano_bf16_product`].** A thread copies four columns of one row at a time to where the lines of the file have them in the
//! shared memory. Everything behind that is the same program, so each register of the matrix unit holds the two weights that it holds there. A lane
//! that took its own 32 bytes as they lie would have columns 2 and 3 in the second eight of an instruction, and on `sm_86` that is another sum.
//!
//! Copies of 16 bytes, which take four columns of two rows as they lie, and loads of their words took about 30 % longer than the order of the
//! file on an RTX 3090, where these take about 5 %.
//!
//! Tests alone use this.
//!
//! [`nano_chain_arrange_bf16`]: crate::emitter::kernels::nano_chain::nano_chain_arrange_bf16

use super::columns::{Lines, QUARTERS, QuarterLaunch, READ, spread};
use super::*;

/// Rows, columns and bytes of a tile.
pub const ROWS: u32 = 16;
pub const COLUMNS: u32 = 32;
pub const BYTES: u32 = 2 * ROWS * COLUMNS;
/// Tiles of a unit that a stage holds, and units of a block.
const ACROSS: u32 = STAGE / COLUMNS;
const DOWN: u32 = ROWS_A_BLOCK / ROWS;
/// Bytes that a thread copies at a time.
const PIECE: u32 = 8;
/// The word of a launch that has the bytes from a unit to the next.
pub(super) const UNIT: &str = "weight_unit";

/// Where the tiles of a matrix, or of a part of its columns, lie in a buffer: the byte of the first one, and the bytes from a unit to the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Tiles {
    pub at: usize,
    pub unit: usize,
}

/// A matrix or a share of its rows, and whether the launch takes all its columns or a quarter of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TileShare {
    pub whole: MatrixShare,
    pub quarter: bool,
}

impl TileShare {
    /// Columns of the launch and of a part of its sums, which the whole matrix says.
    fn cut(self) -> Option<[u32; 2]> {
        let part = self.whole.part()?;
        let columns = self.whole.columns;
        if !self.quarter {
            return Some([columns, part]);
        }
        let width = columns / QUARTERS;
        let even = columns.is_multiple_of(QUARTERS)
            && width.is_multiple_of(2 * STAGE)
            && width.is_multiple_of(part);
        even.then_some([width, part])
    }

    /// The launch over so many tokens. `tiles` and `rows` begin with the first column of the launch. Pass the byte lengths of both buffers
    /// and of the outputs. `None` for everything that a product could not read or store as it lies.
    #[must_use]
    pub fn launch(
        self,
        tokens: usize,
        tiles: Tiles,
        rows: Lines,
        buffers: [usize; 3],
        stored: Stored,
    ) -> Option<QuarterLaunch> {
        let [width, part] = self.cut()?;
        let count = launched(u32::try_from(tokens).ok()?)?;
        if self.quarter && stored != Stored::Sums {
            return None;
        }
        let pitch = rows.stride.checked_mul(2)?;
        let across = (width / COLUMNS * BYTES) as usize;
        let down = (self.whole.rows / ROWS) as usize;
        let lie = tiles.unit.is_multiple_of(BYTES as usize)
            && tiles.unit >= across
            && pitch.is_multiple_of(READ)
            && rows.stride >= width as usize
            && tiles.at.is_multiple_of(READ)
            && rows.at.is_multiple_of(READ);
        let weights = (down - 1).checked_mul(tiles.unit)?.checked_add(across)?;
        let given = (tokens - 1)
            .checked_mul(pitch)?
            .checked_add(2 * width as usize)?;
        let out = tokens.checked_mul(self.whole.rows as usize * stored.bytes())?;
        let fits = tiles.at.checked_add(weights)? <= buffers[0]
            && rows.at.checked_add(given)? <= buffers[1]
            && out <= buffers[2];
        let [unit, stride] = [tiles.unit, rows.stride].map(|n| u32::try_from(n).ok());
        let grid = spread([self.whole.rows, width], count)?;
        (lie && fits).then_some(QuarterLaunch {
            views: [[tiles.at, weights], [rows.at, given]],
            words: [self.whole.rows, width, count, part, unit?, stride?],
            grid,
        })
    }
}

/// Multiply BF16 tiles by rounded rows. Bind the tiles, the BF16 rows and the outputs `[tokens,rows]`, then the words of [`TileShare::launch`].
/// A kept lift stores the sums of a quarter.
/// # Errors
/// Invalid PTX program, or a form that no plan asks for.
pub(crate) fn nano_bf16_tiles(
    target: Target,
    stored: Stored,
    lift: Lift,
) -> Result<PtxKernel, EmitError> {
    product(target, stored, lift, Bank::Tiles)
}

pub(super) fn name(stored: Stored, lift: Lift) -> Result<&'static str, EmitError> {
    Ok(match (stored, lift) {
        (Stored::Sums, Lift::Exponents) => "nano_bf16_tiles",
        (Stored::Activated, Lift::Exponents) => "nano_bf16_tiles_up",
        (Stored::Sums, Lift::Kept) => "nano_bf16_tiles_quarter",
        _ => return Err(EmitError::BadOperand("a form of the tiles without a plan")),
    })
}

/// The copies of a stage's weights: every thread of a block takes eight bytes of each tile.
pub(super) fn pieces(
    k: &mut KernelBuilder,
    [row, thread, held]: [Reg; 3],
    weights: Reg,
) -> Result<Vec<Piece>, EmitError> {
    let unit = k.ld_param(UNIT)?;
    let [own, line, place, eight, tmp] = [(); 5].map(|()| k.reg(RegClass::B32));
    k.line(format!("shr.u32 {own}, {row}, {};", ROWS.ilog2()));
    let from: [Reg; DOWN as usize] = std::array::from_fn(|down| {
        let from = k.reg(RegClass::B64);
        k.line(format!("add.u32 {tmp}, {own}, {down};"));
        k.line(format!("mad.wide.u32 {from}, {tmp}, {unit}, {weights};"));
        k.line(format!("mad.wide.u32 {from}, {thread}, {PIECE}, {from};"));
        from
    });
    // thread `16g + 4t + 2s + h` has row `g + 8h` of the tile, and its columns from `16s + 4t` on
    k.line(format!("shr.u32 {line}, {thread}, 4;"));
    k.line(format!("bfe.u32 {eight}, {thread}, 1, 1;"));
    k.line(format!("shl.b32 {eight}, {eight}, 1;"));
    k.line(format!("bfe.u32 {tmp}, {thread}, 3, 1;"));
    k.line(format!("or.b32 {eight}, {eight}, {tmp};"));
    // the place of an eight is the exclusive or of itself and its line, as in the order of the file
    k.line(format!("xor.b32 {eight}, {eight}, {line};"));
    k.line(format!("bfe.u32 {place}, {thread}, 2, 1;"));
    k.line(format!("shl.b32 {place}, {place}, 3;"));
    k.line(format!("and.b32 {tmp}, {thread}, 1;"));
    k.line(format!("mad.lo.u32 {line}, {tmp}, 8, {line};"));
    k.line(format!("mad.lo.u32 {place}, {line}, {LINE}, {place};"));
    k.line(format!("add.u32 {place}, {place}, {held};"));
    let mut pieces = Vec::new();
    for across in 0..ACROSS {
        let to = k.reg(RegClass::B32);
        k.line(format!("xor.b32 {tmp}, {eight}, {};", 4 * across));
        k.line(format!("mad.lo.u32 {to}, {tmp}, 16, {place};"));
        for (down, from) in (0..).zip(from) {
            pieces.push(Piece {
                from,
                to,
                at: down * ROWS * LINE,
                far: across * BYTES,
                stage: ACROSS * BYTES,
                // the other level takes pieces of 16 bytes alone
                copy: "cp.async.ca.shared.global",
                bytes: PIECE,
            });
        }
    }
    Ok(pieces)
}
