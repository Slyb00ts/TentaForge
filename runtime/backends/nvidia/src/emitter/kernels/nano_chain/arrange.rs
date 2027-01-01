// =============================================================================
// File: arrange.rs
// Description: Lays a Nano matrix of the file's `MXFP4` blocks or `BF16` rows anew as the tiles that the chain's products read.
// Example: let kernel = nano_chain_arrange(target, RowForm::Codes)?; let grid = nano_chain_arrange_grid(rows, tiles)?;
// =============================================================================

//! A tile has 16 rows of 32 columns, a block of the file each. Its codes lie as the lanes of the integer matrix unit take
//! them: lane `4g + t` has columns `4t` to `4t + 3` of rows `g` and `g + 8`, then the same sixteen columns further on. The rows'
//! scales follow. A unit is all tiles of 16 rows. A tile of `BF16` has its numbers by the same lanes and in the same order, and
//! no scales. A `Q8_0` matrix lies as the prompts' tiles read it
//! ([`super::super::nemochonk::int8::int8_threads`]), and both roads read the one copy.

use super::*;

/// The blocks of the file that a launch's block lays.
const LAID: u32 = 256;

/// The launch over a matrix of `rows` rows, whole units, and `tiles` tiles each.
#[must_use]
pub fn nano_chain_arrange_grid(rows: usize, tiles: usize) -> Option<LaunchConfig> {
    let blocks = rows.is_multiple_of(16).then(|| rows.checked_mul(tiles))??;
    let count = u32::try_from(blocks).ok().filter(|&count| count > 0)?;
    Some(LaunchConfig {
        grid: [count.div_ceil(LAID), 1, 1],
        block: [LAID, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Where a thread of an arrangement reads its row of a block of the file, and the tile that the row goes to.
struct Placed {
    from: Reg,
    to: Reg,
    /// The row of the matrix, among eight of them, and whether it is of the tile's second eight.
    #[cfg(any(test, target_os = "linux", target_os = "windows"))]
    row: Reg,
    side: Reg,
    half: Reg,
}

fn placed(
    k: &mut KernelBuilder,
    block_bytes: usize,
    tile_bytes: usize,
) -> Result<Placed, EmitError> {
    k.exact_block([LAID, 1, 1])?;
    k.param("source", ArgKind::Ptr)?;
    k.param("out", ArgKind::Ptr)?;
    for name in ["stride", "tiles", "rows"] {
        k.param(name, ArgKind::U32)?;
    }
    let source = k.ld_param("source")?;
    let out = k.ld_param("out")?;
    let [stride, tiles, rows] = ["stride", "tiles", "rows"].map(|name| k.ld_param(name));
    let (stride, tiles, rows) = (stride?, tiles?, rows?);
    let [index, tmp, row, tile, unit, side, half] = regs(k, RegClass::B32);
    let past = k.reg(RegClass::Pred);
    put!(k, "mov.u32 {index}, %ctaid.x;");
    put!(k, "mov.u32 {tmp}, %tid.x;");
    put!(k, "mad.lo.u32 {index}, {index}, {LAID}, {tmp};");
    put!(k, "div.u32 {row}, {index}, {tiles};");
    put!(k, "setp.ge.u32 {past}, {row}, {rows};");
    put!(k, "@{past} ret;");
    put!(k, "mul.lo.u32 {tmp}, {row}, {tiles};");
    put!(k, "sub.u32 {tile}, {index}, {tmp};");
    put!(k, "shr.u32 {unit}, {row}, 4;");
    put!(k, "and.b32 {side}, {row}, 7;");
    put!(k, "bfe.u32 {half}, {row}, 3, 1;");
    let from = step(k, source, row, stride);
    let from = place(k, from, tile, block_bytes);
    put!(k, "mad.lo.u32 {tmp}, {unit}, {tiles}, {tile};");
    let to = place(k, out, tmp, tile_bytes);
    Ok(Placed {
        from,
        to,
        #[cfg(any(test, target_os = "linux", target_os = "windows"))]
        row,
        side,
        half,
    })
}

/// Lay a matrix of `MXFP4` anew for rows of `form`. Bind the file's rows and the tiles, then the bytes of a row of the file, the
/// tiles of a row and the rows.
///
/// # Errors
/// Invalid PTX program.
#[cfg(any(test, target_os = "linux", target_os = "windows"))]
pub(crate) fn nano_chain_arrange(target: Target, form: RowForm) -> Result<PtxKernel, EmitError> {
    let name = match form {
        RowForm::Codes => "nano_chain_arrange_fp4",
        RowForm::Numbers => "nano_chain_arrange_fp4_numbers",
    };
    let mut builder = KernelBuilder::new(target, name)?;
    let k = &mut builder;
    let Placed {
        from,
        to,
        row,
        side,
        half,
    } = placed(k, 1 + TILE / 2, product::TILE_FP4)?;
    // byte `j` of a block has column `j` low and column `j + 16` high
    let own = place(k, to, side, 32);
    let own = place(k, own, half, 2);
    let codes: [Reg; 16] = regs(k, RegClass::B32);
    for (i, code) in codes.iter().enumerate() {
        put!(k, "ld.global.u8 {code}, [{from}+{}];", 1 + i);
    }
    for quarter in 0..4 {
        for second in 0..2 {
            for pair in 0..2 {
                let [low, high] = [
                    codes[4 * quarter + 2 * pair],
                    codes[4 * quarter + 2 * pair + 1],
                ];
                let [a, b] = regs(k, RegClass::B32);
                put!(k, "bfe.u32 {a}, {low}, {}, 4;", 4 * second);
                put!(k, "bfe.u32 {b}, {high}, {}, 4;", 4 * second);
                put!(k, "shl.b32 {b}, {b}, 4;");
                put!(k, "or.b32 {a}, {a}, {b};");
                put!(
                    k,
                    "st.global.u8 [{own}+{}], {a};",
                    8 * quarter + 4 * second + pair
                );
            }
        }
    }
    let scale = k.reg(RegClass::B32);
    let tmp = k.reg(RegClass::B32);
    put!(k, "ld.global.u8 {scale}, [{from}];");
    if form == RowForm::Codes {
        // these products take one from the exponent. A block with the smallest is as good as zero
        put!(k, "max.u32 {scale}, {scale}, 1;");
    }
    put!(k, "and.b32 {tmp}, {row}, 15;");
    let own = place(k, to, tmp, 1);
    put!(k, "st.global.u8 [{own}+256], {scale};");
    k.line("ret;");
    builder.finish()
}

/// Lay a BF16 matrix into tiles with the same five arguments as the MXFP4 program.
///
/// # Errors
/// Invalid PTX program.
pub fn nano_chain_arrange_bf16(target: Target) -> Result<PtxKernel, EmitError> {
    let mut builder = KernelBuilder::new(target, "nano_chain_arrange_bf16")?;
    let k = &mut builder;
    let Placed {
        from,
        to,
        side,
        half,
        ..
    } = placed(k, 2 * TILE, TileKind::Bf16.bytes())?;
    // a lane has four neighbours of its row, those of the row eight further on, then the same of the tile's second half
    let own = place(k, to, side, 4 * numbers::LANE_BF16);
    let own = place(k, own, half, 8);
    for quarter in 0..4 {
        for second in 0..2 {
            let [a, b] = regs(k, RegClass::B32);
            put!(
                k,
                "ld.global.v2.b32 {{{a}, {b}}}, [{from}+{}];",
                2 * (16 * second + 4 * quarter)
            );
            put!(
                k,
                "st.global.v2.b32 [{own}+{}], {{{a}, {b}}};",
                numbers::LANE_BF16 * quarter + 16 * second
            );
        }
    }
    k.line("ret;");
    builder.finish()
}
