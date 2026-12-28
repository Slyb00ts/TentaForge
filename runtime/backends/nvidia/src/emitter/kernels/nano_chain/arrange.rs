// =============================================================================
// File: arrange.rs
// Description: Lays a Nano matrix of the file's blocks anew as the tiles that the chain's products read.
// Example: let kernel = nano_chain_arrange(target, true)?; let grid = nano_chain_arrange_grid(rows, tiles)?;
// =============================================================================

//! A tile has 16 rows of 32 columns, a block of the file each. Its codes lie as the lanes of the integer matrix unit take
//! them: lane `4g + t` has columns `4t` to `4t + 3` of rows `g` and `g + 8`, then the same sixteen columns further on. The rows'
//! scales follow. A unit is all tiles of 16 rows.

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

/// Lay a matrix anew. Bind the file's rows and the tiles, then the bytes of a row of the file, the tiles of a row and the
/// rows.
///
/// # Errors
/// Invalid PTX program.
pub fn nano_chain_arrange(target: Target, fp4: bool) -> Result<PtxKernel, EmitError> {
    let (name, tile_bytes, block_bytes) = if fp4 {
        ("nano_chain_arrange_fp4", product::TILE_FP4, 17)
    } else {
        ("nano_chain_arrange_q8", product::TILE_Q8, 34)
    };
    let mut builder = KernelBuilder::new(target, name)?;
    let k = &mut builder;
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
    if fp4 {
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
        // The products take one from the exponent. A block with the smallest is as good as zero.
        let scale = k.reg(RegClass::B32);
        put!(k, "ld.global.u8 {scale}, [{from}];");
        put!(k, "max.u32 {scale}, {scale}, 1;");
        put!(k, "and.b32 {tmp}, {row}, 15;");
        let own = place(k, to, tmp, 1);
        put!(k, "st.global.u8 [{own}+256], {scale};");
    } else {
        let own = place(k, to, side, 64);
        let own = place(k, own, half, 4);
        let word = k.reg(RegClass::B32);
        for column in 0..32 {
            let (quarter, second, last) = (column % 16 / 4, column / 16, column % 4);
            put!(k, "ld.global.u8 {word}, [{from}+{}];", 2 + column);
            put!(
                k,
                "st.global.u8 [{own}+{}], {word};",
                16 * quarter + 8 * second + last
            );
        }
        put!(k, "ld.global.u16 {word}, [{from}];");
        put!(k, "and.b32 {tmp}, {row}, 15;");
        let own = place(k, to, tmp, 2);
        put!(k, "st.global.u16 [{own}+512], {word};");
    }
    k.line("ret;");
    builder.finish()
}
