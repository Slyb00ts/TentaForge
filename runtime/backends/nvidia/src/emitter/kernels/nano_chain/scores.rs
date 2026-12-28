// =============================================================================
// File: scores.rs
// Description: Makes scores of the output sums of a Nano group's rows, once their parts lie on one card.
// Example: let kernel = nano_chain_scores(target)?; let grid = nano_chain_scores_grid(rows, 262_144)?;
// =============================================================================

use super::*;

const SCALED: u32 = 256;

/// The launch over `rows` rows of `width` sums, a multiple of 1,024.
#[must_use]
pub fn nano_chain_scores_grid(rows: usize, width: usize) -> Option<LaunchConfig> {
    let whole = width.is_multiple_of(4 * SCALED as usize);
    let rows = u32::try_from(rows).ok().filter(|&rows| rows > 0 && whole)?;
    let blocks = u32::try_from(width / (4 * SCALED as usize)).ok()?;
    (blocks > 0).then_some(LaunchConfig {
        grid: [blocks, rows, 1],
        block: [SCALED, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Multiply every row of sums by its factor, in its place. Bind the sums, a factor a row, how many bytes they are apart, and the
/// width.
///
/// # Errors
/// Invalid PTX program.
pub fn nano_chain_scores(target: Target) -> Result<PtxKernel, EmitError> {
    let mut builder = KernelBuilder::new(target, "nano_chain_scores")?;
    let k = &mut builder;
    k.exact_block([SCALED, 1, 1])?;
    k.param("sums", ArgKind::Ptr)?;
    k.param("factors", ArgKind::Ptr)?;
    k.param("step", ArgKind::U32)?;
    k.param("width", ArgKind::U32)?;
    let (sums, factors) = (k.ld_param("sums")?, k.ld_param("factors")?);
    let (apart, width) = (k.ld_param("step")?, k.ld_param("width")?);
    let [row, index, tmp] = regs(k, RegClass::B32);
    put!(k, "mov.u32 {row}, %ctaid.y;");
    put!(k, "mov.u32 {index}, %ctaid.x;");
    put!(k, "mov.u32 {tmp}, %tid.x;");
    put!(k, "mad.lo.u32 {index}, {index}, {SCALED}, {tmp};");
    let own = step(k, factors, row, apart);
    let factor = k.reg(RegClass::F32);
    put!(k, "ld.global.f32 {factor}, [{own}];");
    put!(k, "mul.lo.u32 {tmp}, {row}, {width};");
    let own = place(k, sums, tmp, 4);
    let own = place(k, own, index, 16);
    let four: [Reg; 4] = regs(k, RegClass::F32);
    let [a, b, c, d] = four;
    put!(k, "ld.global.v4.f32 {{{a}, {b}, {c}, {d}}}, [{own}];");
    for value in four {
        put!(k, "mul.rn.f32 {value}, {value}, {factor};");
    }
    put!(k, "st.global.v4.f32 [{own}], {{{a}, {b}, {c}, {d}}};");
    k.line("ret;");
    builder.finish()
}
