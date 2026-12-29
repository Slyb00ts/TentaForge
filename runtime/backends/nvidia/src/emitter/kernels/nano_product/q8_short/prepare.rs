// =============================================================================
// File: q8_short/prepare.rs
// Description: Prepare the shared nibbles, original scales and outward row bounds.
// Example: let kernel = bounds(Target::Sm121a)?;
// =============================================================================

use super::{
    B16, B32, B64, BLOCKS, BOUNDS, EmitError, F32, FLAG, KernelBuilder, Place, Pred, PtxKernel,
    Reg, SCALES, STRIDE, TILE, Target, WIDTH, at, program, regs, sum_warp,
};

/// One warp owns eight complete rows. Lane i reads column i in each Q8_0
/// block. The first eight lanes also copy the eight scales without rounding.
pub(crate) fn pack(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = program(target, "nano_pack_screen", &["matrix", "brief"])?;
    let matrix = k.ld_param("matrix")?;
    let brief = k.ld_param("brief")?;
    let loc = Place::new(&mut k);
    let tile = loc.tile(&mut k);
    let lane = loc.lane;
    let base = at(&mut k, matrix, 0, tile, STRIDE * TILE);
    let codes = at(&mut k, base, 2, lane, 1);
    let line = at(&mut k, brief, 0, tile, 4 * WIDTH);
    let out = at(&mut k, line, 0, lane, 4);
    let scale = at(&mut k, base, 0, lane, STRIDE);
    let group = at(&mut k, brief, SCALES, tile, 2 * BLOCKS * TILE);
    let dest = at(&mut k, group, 0, lane, 2);
    let [copy, more] = regs(&mut k, Pred);
    let [packed, byte, left] = regs(&mut k, B32);
    let half = k.reg(B16);
    k.line(format!("setp.lt.u32 {copy}, {lane}, {TILE};"));
    k.line(format!("mov.u32 {left}, {BLOCKS};"));
    k.label("pack_group")?;
    k.line(format!("mov.b32 {packed}, 0;"));
    for row in 0..TILE {
        k.line(format!("ld.global.u8 {byte}, [{codes}+{}];", STRIDE * row));
        k.line(format!("shr.u32 {byte}, {byte}, 4;"));
        k.line(format!(
            "bfi.b32 {packed}, {byte}, {packed}, {}, 4;",
            4 * row
        ));
    }
    // Rotate signed order after packing, once per word.
    k.line(format!("xor.b32 {packed}, {packed}, 0x88888888;"));
    k.line(format!("st.global.b32 [{out}], {packed};"));
    k.line(format!("@{copy} ld.global.b16 {half}, [{scale}];"));
    k.line(format!("@{copy} st.global.b16 [{dest}], {half};"));
    for (ptr, bytes) in [(codes, 34), (scale, 34), (out, 128), (dest, TILE * 2)] {
        k.line(format!("add.u64 {ptr}, {ptr}, {bytes};"));
    }
    k.line(format!("sub.u32 {left}, {left}, 1;"));
    k.line(format!("setp.ne.u32 {more}, {left}, 0;"));
    k.line(format!("@{more} bra pack_group;"));
    k.line("ret;");
    k.finish()
}

/// The centres of the intervals [-128,-113] through [112,127].
/// A code, its centre, and the difference times a binary16 scale are
/// exactly representable in binary32.
pub(super) fn centre(k: &mut KernelBuilder, word: Reg, shift: usize) -> Reg {
    let nibble = k.reg(B32);
    let value = k.reg(F32);
    k.line(format!("bfe.u32 {nibble}, {word}, {shift}, 4;"));
    k.line(format!("cvt.rn.f32.u32 {value}, {nibble};"));
    k.line(format!(
        "fma.rn.f32 {value}, {value}, 0f41800000, 0fC2F10000;"
    ));
    value
}

/// One warp per row. All three sums of squares, roots and the final bound
/// round up. A single invalid row requests an exact scan of all unmasked
/// rows, including that row. The negative bound is reserved for masking.
pub(crate) fn bounds(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = program(target, "nano_screen_bounds", &["matrix", "brief"])?;
    let matrix = k.ld_param("matrix")?;
    let brief = k.ld_param("brief")?;
    let loc = Place::new(&mut k);
    let row = loc.tile(&mut k);
    let base = at(&mut k, matrix, 0, row, STRIDE);
    let codes = at(&mut k, base, 2, loc.lane, 1);
    let [gap, native, short, w, scale, delta] = regs(&mut k, F32);
    let [code, biased, left] = regs(&mut k, B32);
    let [more, bad] = regs(&mut k, Pred);
    let half = k.reg(B16);
    for value in [gap, native, short] {
        k.line(format!("mov.b32 {value}, 0;"));
    }
    k.line(format!("mov.u32 {left}, {BLOCKS};"));
    k.label("bound_group")?;
    k.line(format!("ld.global.s8 {code}, [{codes}];"));
    k.line(format!("ld.global.b16 {half}, [{base}];"));
    k.line(format!("add.s32 {biased}, {code}, 128;"));
    k.line(format!("cvt.f32.f16 {scale}, {half};"));
    k.line(format!("cvt.rn.f32.s32 {w}, {code};"));
    let q = centre(&mut k, biased, 4);
    k.line(format!("sub.rn.f32 {delta}, {w}, {q};"));
    for (value, sum) in [(w, native), (q, short), (delta, gap)] {
        k.line(format!("mul.rn.f32 {value}, {value}, {scale};"));
        k.line(format!("fma.rp.f32 {sum}, {value}, {value}, {sum};"));
    }
    for ptr in [base, codes] {
        k.line(format!("add.u64 {ptr}, {ptr}, 34;"));
    }
    k.line(format!("sub.u32 {left}, {left}, 1;"));
    k.line(format!("setp.ne.u32 {more}, {left}, 0;"));
    k.line(format!("@{more} bra bound_group;"));
    for sum in [gap, native, short] {
        sum_warp(&mut k, sum, "rp.f32");
        k.line(format!("sqrt.rp.f32 {sum}, {sum};"));
    }
    k.line(format!("add.rp.f32 {native}, {native}, {short};"));
    k.line(format!("fma.rp.f32 {gap}, {native}, 0f38000000, {gap};"));
    let first = loc.first;
    k.line(format!(
        "setp.geu.and.f32 {bad}, {gap}, 0f7F800000, {first};"
    ));
    let flag = k.reg(B64);
    k.line(format!("add.u64 {flag}, {brief}, {FLAG};"));
    k.line(format!("@{bad} red.global.or.b32 [{flag}], 1;"));
    k.line(format!("@{bad} mov.b32 {gap}, 0;"));
    let out = at(&mut k, brief, BOUNDS, row, 4);
    k.line(format!("@{first} st.global.f32 [{out}], {gap};"));
    k.line("ret;");
    k.finish()
}
