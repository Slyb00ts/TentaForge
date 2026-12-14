// =============================================================================
// File: mxfp4_quantize.rs
// Description: Quark's dynamic MXFP4 activation quantiser on the device (the Quark W4A4 profile): per
//              32-element block the E8M0 scale of `even_round` and the E2M1 codes rounded half to even,
//              written in the resident layout `mxfp4_gemm` reads. One warp a block, no shared memory.
// Example: mxfp4_quantize_f32(Target::Sm121a)?
// =============================================================================

//! **Per block** (the reference is `tenta_reference::mxfp4`, Quark's `even_round` and
//! `fake_quantize_element`): the block's largest magnitude `amax` (NaN-propagating, by a butterfly of
//! `shfl.sync`) is rounded to one mantissa bit with ties away from zero (`+ 2^21`, masked to sign and
//! exponent), the scale is `2^clamp(floor(log2(rounded)) - 2, -127, 127)` (E8M0 byte `unbiased + 127`;
//! byte 0 is `2^-127`), each element `x / scale` (an exact division by a power of two) is rounded to E2M1
//! by seven thresholds that encode ties-to-even on the code (`0.25 0.75 1.25 1.75 2.5 3.5 5`, a tie going
//! to the even code, so the lower side at 0.25, 1.25, 2.5 and 5 and the upper at 0.75, 1.75 and 3.5)
//! with saturation at 6, and a zero magnitude is `+0`.
//!
//! **Non-finite input** (not representable in E2M1): a block whose `amax` is NaN or infinite gets the E8M0
//! NaN scale (byte `0xff`) and zero codes, so every product that reads it is NaN rather than a silent number.
//!
//! **Layout** (as in `mxfp4_gemm`): code bytes `x_data`, `K / 2` a row, block `b` of a row the sixteen
//! bytes `b * 16 ..`, byte `j` holding element `j` in its low and element `j + 16` in its high nibble;
//! scale bytes `x_scale`, `K / 32` a row. Launch: block `(128, 1, 1)` (four warps, one block of 32 elements
//! each), grid `(ceil(M * K / 32 / 4), 1, 1)`; `K` a multiple of 32, `M * K <= 2^32`.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// The seven thresholds `(value, inclusive)`: the code is the number of thresholds the magnitude passes,
/// a magnitude equal to a threshold passing it only where the tie goes up.
pub(crate) const THRESHOLDS: [(&str, bool); 7] = [
    ("0f3E800000", false), // 0.25: a tie goes down to 0
    ("0f3F400000", true),  // 0.75: up to 1.0 (the even code)
    ("0f3FA00000", false), // 1.25: down to 1.0
    ("0f3FE00000", true),  // 1.75: up to 2.0
    ("0f40200000", false), // 2.5: down to 2.0
    ("0f40600000", true),  // 3.5: up to 4.0
    ("0f40A00000", false), // 5.0: down to 4.0
];

/// Builds `mxfp4_quantize_f32` (`f32` activations) for `target`.
///
/// # Errors
/// Only a builder error; the kernel uses no block-scaled `mma`, so it builds for every target.
pub fn mxfp4_quantize_f32(target: Target) -> Result<PtxKernel, EmitError> {
    quantize_f32(target, false, false)
}

/// Builds `mxfp4_quantize_decode_f32`: [`mxfp4_quantize_f32`] that also stores the operands
/// `mxfp4_decode_activations_paired` makes of its codes and scales (parameters `xb`, `xsf` after `x_scale`), the
/// bytes of the two kernels one after another.
///
/// # Errors
/// Only a builder error.
pub fn mxfp4_quantize_decode_f32(target: Target) -> Result<PtxKernel, EmitError> {
    quantize_f32(target, false, true)
}

/// Builds `mxfp4_silu_quantize_f32`: [`mxfp4_quantize_f32`] of `silu(gate) * up` (the instructions of
/// `silu_gate_f32`, so every value is the bits that kernel stores), without the f32 round trip through memory.
/// Parameters `gate`, `up`, `x_data`, `x_scale`, `k`, `m`; the launch of [`launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn mxfp4_silu_quantize_f32(target: Target) -> Result<PtxKernel, EmitError> {
    quantize_f32(target, true, false)
}

/// Builds `mxfp4_silu_quantize_decode_f32`: [`mxfp4_silu_quantize_f32`] that also stores the operands
/// `mxfp4_decode_activations_paired` makes of its codes and scales (parameters `xb`, `xsf` after `x_scale`).
///
/// # Errors
/// Only a builder error.
pub fn mxfp4_silu_quantize_decode_f32(target: Target) -> Result<PtxKernel, EmitError> {
    quantize_f32(target, true, true)
}

fn quantize_f32(target: Target, silu: bool, decode: bool) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(
        target,
        match (silu, decode) {
            (false, false) => "mxfp4_quantize_f32",
            (true, false) => "mxfp4_silu_quantize_f32",
            (false, true) => "mxfp4_quantize_decode_f32",
            (true, true) => "mxfp4_silu_quantize_decode_f32",
        },
    )?;
    k.exact_block([128, 1, 1])?;
    let inputs: &[&str] = if silu { &["gate", "up"] } else { &["x"] };
    for name in inputs.iter().chain(&["x_data", "x_scale"]) {
        k.param(name, ArgKind::Ptr)?;
    }
    if decode {
        for name in ["xb", "xsf"] {
            k.param(name, ArgKind::Ptr)?;
        }
    }
    for name in ["k", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let x = k.ld_param(inputs[0])?;
    let up = if silu { Some(k.ld_param("up")?) } else { None };
    let (x_data, x_scale) = (k.ld_param("x_data")?, k.ld_param("x_scale")?);
    let (kk, m) = (k.ld_param("k")?, k.ld_param("m")?);
    let operands = if decode {
        Some([k.ld_param("xb")?, k.ld_param("xsf")?])
    } else {
        None
    };
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);

    let (tid, lane, wid, w, blocks, total, row, blk, idx) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let done = p(&mut k);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("mov.u32 {w}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {w}, {w}, 4, {wid};"));
    k.line(format!("shr.u32 {blocks}, {kk}, 5;"));
    k.line(format!("mul.lo.u32 {total}, {m}, {blocks};"));
    // A whole warp leaves together, so the full-mask shuffles below always see all 32 lanes.
    k.line(format!("setp.ge.u32 {done}, {w}, {total};"));
    k.line(format!("@{done} ret;"));
    k.line(format!("div.u32 {row}, {w}, {blocks};"));
    k.line(format!("mul.lo.u32 {blk}, {row}, {blocks};"));
    k.line(format!("sub.u32 {blk}, {w}, {blk};"));
    k.line(format!("mad.lo.u32 {idx}, {row}, {kk}, {lane};"));
    k.line(format!("shl.b32 {blk}, {blk}, 5;"));
    k.line(format!("add.u32 {idx}, {idx}, {blk};"));
    let addr = rd(&mut k);
    k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {x};"));
    let mut v = f(&mut k);
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    if let Some(up) = up {
        let (gate_value, up_value) = (v, f(&mut k));
        k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {up};"));
        k.line(format!("ld.global.f32 {up_value}, [{addr}];"));
        v = super::elementwise::emit_silu_gate(&mut k, gate_value, up_value);
    }

    emit_block_quantize(&mut k, v, lane, w, x_data, x_scale, operands)?;
    k.line("ret;");
    k.finish()
}

/// Emits the quantisation of one 32-element block, one element a lane of the warp (`v` this lane's value, `lane` its
/// index in the block, `w` the block's index in the output): the amax over the warp, the E8M0 scale and the E2M1 codes,
/// stored as `mxfp4_quantize_f32` stores them, and with `operands` (`xb`, `xsf`) the decoded operands of
/// `mxfp4_decode_activations_paired` besides. Every lane of the warp must call it.
pub(crate) fn emit_block_quantize(
    k: &mut KernelBuilder,
    v: Reg,
    lane: Reg,
    w: Reg,
    x_data: Reg,
    x_scale: Reg,
    operands: Option<[Reg; 2]>,
) -> Result<(), EmitError> {
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (av, addr) = (f(k), rd(k));
    k.line(format!("abs.f32 {av}, {v};"));
    // amax over the warp, NaN-propagating.
    let (bits, other_bits, other) = (r(k), r(k), f(k));
    for offset in [16, 8, 4, 2, 1] {
        k.line(format!("mov.b32 {bits}, {av};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {other}, {other_bits};"));
        k.line(format!("max.NaN.f32 {av}, {av}, {other};"));
    }
    let block = emit_block_scale(k, av);
    let code = emit_e2m1_code(k, v, &block);
    let eb = block.eb;

    // Byte j = code j | code j + 16 << 4, written by lanes 0..16.
    let (high, byte, store) = (r(k), r(k), p(k));
    let (out, h) = (rd(k), k.reg(RegClass::B16));
    k.line(format!(
        "shfl.sync.down.b32 {high}, {code}, 16, 0x1f, 0xffffffff;"
    ));
    k.line(format!("shl.b32 {high}, {high}, 4;"));
    k.line(format!("or.b32 {byte}, {code}, {high};"));
    k.line(format!("setp.lt.u32 {store}, {lane}, 16;"));
    k.line(format!("mad.wide.u32 {out}, {w}, 16, {x_data};"));
    k.line(format!("cvt.u64.u32 {addr}, {lane};"));
    k.line(format!("add.u64 {out}, {out}, {addr};"));
    k.line(format!("cvt.u16.u32 {h}, {byte};"));
    k.line(format!("@{store} st.global.u8 [{out}], {h};"));
    let first = p(k);
    k.line(format!("setp.eq.u32 {first}, {lane}, 0;"));
    k.line(format!("mad.wide.u32 {out}, {w}, 1, {x_scale};"));
    k.line(format!("cvt.u16.u32 {h}, {eb};"));
    k.line(format!("@{first} st.global.u8 [{out}], {h};"));
    if let Some([xb, xsf]) = operands {
        super::mxfp4_gemm_s8::emit_block_decode(k, byte, eb, lane, w, xb, xsf)?;
    }
    Ok(())
}

/// A 32-element block's E8M0 scale, as [`emit_block_quantize`] derives it from the block's largest magnitude.
pub(crate) struct BlockScale {
    /// The scale byte (`255` for a non-finite block).
    pub(crate) eb: Reg,
    /// The scale as an `f32` (a power of two).
    pub(crate) scale: Reg,
    /// The block's largest magnitude is NaN or infinite.
    pub(crate) nonfinite: Reg,
}

/// Emits Quark's `even_round` of the block's largest magnitude `av` (NaN-propagated over the block) into the E8M0
/// scale: the instructions of [`emit_block_quantize`], so a block's scale is the same bits wherever it is formed.
pub(crate) fn emit_block_scale(k: &mut KernelBuilder, av: Reg) -> BlockScale {
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    // Quark's even_round: amax + 2^21 masked to sign and exponent (zero: 2^-126), then the scale exponent.
    let (ab, field, rounded, unbiased, eb, scale_bits) = (r(k), r(k), r(k), r(k), r(k), r(k));
    let (nonfinite, zero, rounded_inf, byte_zero) = (p(k), p(k), p(k), p(k));
    k.line(format!("mov.b32 {ab}, {av};"));
    k.line(format!("shr.u32 {field}, {ab}, 23;"));
    k.line(format!("and.b32 {field}, {field}, 255;"));
    k.line(format!("setp.eq.u32 {nonfinite}, {field}, 255;"));
    k.line(format!("setp.eq.u32 {zero}, {ab}, 0;"));
    k.line(format!("add.u32 {rounded}, {ab}, 2097152;"));
    k.line(format!("and.b32 {rounded}, {rounded}, 0xff800000;"));
    k.line(format!("@{zero} mov.b32 {rounded}, 0x00800000;"));
    k.line(format!("shr.u32 {field}, {rounded}, 23;"));
    k.line(format!("setp.eq.u32 {rounded_inf}, {field}, 255;"));
    k.line(format!("sub.s32 {unbiased}, {field}, 129;"));
    k.line(format!("max.s32 {unbiased}, {unbiased}, -127;"));
    k.line(format!("@{rounded_inf} mov.b32 {unbiased}, 127;"));
    k.line(format!("add.s32 {eb}, {unbiased}, 127;"));
    k.line(format!("@{nonfinite} mov.b32 {eb}, 255;"));
    k.line(format!("shl.b32 {scale_bits}, {eb}, 23;"));
    k.line(format!("setp.eq.u32 {byte_zero}, {eb}, 0;"));
    k.line(format!("@{byte_zero} mov.b32 {scale_bits}, 0x00400000;")); // 2^-127, the subnormal
    let scale = f(k);
    k.line(format!("mov.b32 {scale}, {scale_bits};"));
    BlockScale {
        eb,
        scale,
        nonfinite,
    }
}

/// Emits the E2M1 code of the element `v` of a block under `block`'s scale (sign in bit 3, `+0` for zero, `0` in a
/// non-finite block), the instructions of [`emit_block_quantize`].
pub(crate) fn emit_e2m1_code(k: &mut KernelBuilder, v: Reg, block: &BlockScale) -> Reg {
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (scale, nonfinite) = (block.scale, block.nonfinite);
    let (y, a) = (f(k), f(k));
    k.line(format!("div.rn.f32 {y}, {v}, {scale};"));
    k.line(format!("abs.f32 {a}, {y};"));

    // The E2M1 code: the number of thresholds the magnitude passes.
    let (code, passed) = (r(k), p(k));
    k.line(format!("mov.b32 {code}, 0;"));
    for (threshold, inclusive) in THRESHOLDS {
        let cmp = if inclusive { "ge" } else { "gt" };
        k.line(format!("setp.{cmp}.f32 {passed}, {a}, {threshold};"));
        k.line(format!("@{passed} add.u32 {code}, {code}, 1;"));
    }
    let (negative, nonzero) = (p(k), p(k));
    k.line(format!("setp.lt.f32 {negative}, {y}, 0f00000000;"));
    k.line(format!("setp.ne.u32 {nonzero}, {code}, 0;"));
    k.line(format!("and.pred {negative}, {negative}, {nonzero};"));
    k.line(format!("@{negative} or.b32 {code}, {code}, 8;"));
    k.line(format!("@{nonfinite} mov.b32 {code}, 0;"));

    code
}

/// Builds `nvfp4_quantize_f32` (`f32` activations) for `target`: the NVFP4 activation quantiser of the W4A4 product over
/// `scale_vec::4X` operands. Per **sixteen**-element block the scale is the block's largest magnitude over 6 rounded
/// to an unsigned E4M3 (`cvt.rn.satfinite.e4m3x2`, so a block past 448 * 6 saturates), each element `x / scale` is
/// rounded to E2M1 by the thresholds of [`mxfp4_quantize_f32`] (ties to even, saturated at 6) with the sign kept
/// for a nonzero code, and a block whose scale is zero (its maximum under the least E4M3) has all codes zero.
/// A block with a non-finite element gets scale byte `0x7f` (the E4M3 NaN) and zero codes.
///
/// **Layout**: code bytes `x_data`, `K / 2` a row, block `b` of a row the eight bytes `8 b ..`, byte `j` holding
/// element `j` in its low and element `j + 8` in its high nibble; scale bytes `x_scale`, `K / 16` a row. Launch:
/// block `(128, 1, 1)`, grid `(ceil(M * K / 32 / 4), 1, 1)` ([`launch_config`]); `K` a multiple of 32.
///
/// # Errors
/// Only a builder error.
pub fn nvfp4_quantize_f32(target: Target) -> Result<PtxKernel, EmitError> {
    nvfp4_quantize(target, false, false, false)
}

/// Builds `nvfp4_quantize_global_f32(x, x_data, x_scale, k, m, global)`: [`nvfp4_quantize_f32`] of `x / global`, each value
/// divided by a release's static global scale (ModelOpt's `input_scale`) before its block is formed, one `div.rn.f32`, as
/// `tenta_numerics::nvfp4::quantise` defines it (ADR-0012 amendment of 2026-12-11). At `global` 1.0 the division is exact
/// and the bytes are [`nvfp4_quantize_f32`]'s. Launch: [`launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn nvfp4_quantize_global_f32(target: Target) -> Result<PtxKernel, EmitError> {
    nvfp4_quantize(target, false, true, false)
}

/// Builds `nvfp4_quantize_global_bf16`: [`nvfp4_quantize_global_f32`] reading BF16 rows (`x`, 2 bytes an element,
/// widened exactly to `f32` before dividing by `global`). Launch: [`launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn nvfp4_quantize_global_bf16(target: Target) -> Result<PtxKernel, EmitError> {
    nvfp4_quantize(target, false, true, true)
}

/// Builds `nvfp4_silu_quantize_f32`: [`nvfp4_quantize_f32`] of `silu(gate) * up`, as [`mxfp4_silu_quantize_f32`].
///
/// # Errors
/// Only a builder error.
pub fn nvfp4_silu_quantize_f32(target: Target) -> Result<PtxKernel, EmitError> {
    nvfp4_quantize(target, true, false, false)
}

fn nvfp4_quantize(
    target: Target,
    silu: bool,
    global: bool,
    bf16_in: bool,
) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(
        target,
        match (silu, global, bf16_in) {
            (true, _, _) => "nvfp4_silu_quantize_f32",
            (false, true, true) => "nvfp4_quantize_global_bf16",
            (false, true, false) => "nvfp4_quantize_global_f32",
            (false, false, _) => "nvfp4_quantize_f32",
        },
    )?;
    k.exact_block([128, 1, 1])?;
    let inputs: &[&str] = if silu { &["gate", "up"] } else { &["x"] };
    for name in inputs.iter().chain(&["x_data", "x_scale"]) {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    if global {
        k.param("global", ArgKind::F32)?;
    }
    let x = k.ld_param(inputs[0])?;
    let up = if silu { Some(k.ld_param("up")?) } else { None };
    let divisor = if global {
        Some(k.ld_param("global")?)
    } else {
        None
    };
    let (x_data, x_scale) = (k.ld_param("x_data")?, k.ld_param("x_scale")?);
    let (kk, m) = (k.ld_param("k")?, k.ld_param("m")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);

    let (tid, lane, wid, w, blocks, total, row, blk, idx) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let done = p(&mut k);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("mov.u32 {w}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {w}, {w}, 4, {wid};"));
    // a warp covers 32 elements: two sixteen-element blocks
    k.line(format!("shr.u32 {blocks}, {kk}, 5;"));
    k.line(format!("mul.lo.u32 {total}, {m}, {blocks};"));
    k.line(format!("setp.ge.u32 {done}, {w}, {total};"));
    k.line(format!("@{done} ret;"));
    k.line(format!("div.u32 {row}, {w}, {blocks};"));
    k.line(format!("mul.lo.u32 {blk}, {row}, {blocks};"));
    k.line(format!("sub.u32 {blk}, {w}, {blk};"));
    k.line(format!("mad.lo.u32 {idx}, {row}, {kk}, {lane};"));
    k.line(format!("shl.b32 {blk}, {blk}, 5;"));
    k.line(format!("add.u32 {idx}, {idx}, {blk};"));
    let addr = rd(&mut k);
    let mut v = f(&mut k);
    if bf16_in {
        let half = k.reg(RegClass::B16);
        let bits = r(&mut k);
        k.line(format!("mad.wide.u32 {addr}, {idx}, 2, {x};"));
        k.line(format!("ld.global.u16 {half}, [{addr}];"));
        k.line(format!("cvt.u32.u16 {bits}, {half};"));
        k.line(format!("shl.b32 {bits}, {bits}, 16;"));
        k.line(format!("mov.b32 {v}, {bits};"));
    } else {
        k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {x};"));
        k.line(format!("ld.global.f32 {v}, [{addr}];"));
    }
    if let Some(up) = up {
        let (gate_value, up_value) = (v, f(&mut k));
        k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {up};"));
        k.line(format!("ld.global.f32 {up_value}, [{addr}];"));
        v = super::elementwise::emit_silu_gate(&mut k, gate_value, up_value);
    }
    if let Some(divisor) = divisor {
        k.line(format!("div.rn.f32 {v}, {v}, {divisor};"));
    }

    emit_block_quantize_nv(&mut k, v, lane, w, x_data, x_scale);
    k.line("ret;");
    k.finish()
}

/// Emits the quantisation of one NVFP4 block pair of a warp (two blocks of sixteen elements, one element a lane; `v`
/// this lane's value, `lane` its index in the warp, `w` the warp's index in the output): the block amax, the E4M3 scale
/// and the E2M1 codes, stored as `nvfp4_quantize_f32` stores them. Every lane of the warp must call it.
pub(crate) fn emit_block_quantize_nv(
    k: &mut KernelBuilder,
    v: Reg,
    lane: Reg,
    w: Reg,
    x_data: Reg,
    x_scale: Reg,
) {
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (av, idx, addr) = (f(k), r(k), rd(k));
    k.line(format!("abs.f32 {av}, {v};"));

    // amax over the sixteen lanes of the block, NaN-propagating
    let (bits, other_bits, other) = (r(k), r(k), f(k));
    for offset in [8, 4, 2, 1] {
        k.line(format!("mov.b32 {bits}, {av};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {other}, {other_bits};"));
        k.line(format!("max.NaN.f32 {av}, {av}, {other};"));
    }
    // the scale: amax / 6 rounded to E4M3, and its value back in f32
    let (ab, field, nonfinite) = (r(k), r(k), p(k));
    k.line(format!("mov.b32 {ab}, {av};"));
    k.line(format!("shr.u32 {field}, {ab}, 23;"));
    k.line(format!("and.b32 {field}, {field}, 255;"));
    k.line(format!("setp.eq.u32 {nonfinite}, {field}, 255;"));
    let (raw, byte16, scale_byte, half2, lo_half, scale) = (
        f(k),
        k.reg(RegClass::B16),
        r(k),
        r(k),
        k.reg(RegClass::B16),
        f(k),
    );
    let hi_half = k.reg(RegClass::B16);
    k.line(format!("div.rn.f32 {raw}, {av}, 0f40C00000;"));
    k.line(format!("@{nonfinite} mov.b32 {raw}, 0;"));
    k.line(format!(
        "cvt.rn.satfinite.e4m3x2.f32 {byte16}, 0f00000000, {raw};"
    ));
    k.line(format!("cvt.u32.u16 {scale_byte}, {byte16};"));
    k.line(format!("and.b32 {scale_byte}, {scale_byte}, 255;"));
    k.line(format!("cvt.rn.f16x2.e4m3x2 {half2}, {byte16};"));
    k.line(format!("mov.b32 {{{lo_half}, {hi_half}}}, {half2};"));
    k.line(format!("cvt.f32.f16 {scale}, {lo_half};"));
    let (zero_scale, y, a) = (p(k), f(k), f(k));
    k.line(format!("setp.eq.f32 {zero_scale}, {scale}, 0f00000000;"));
    k.line(format!("div.rn.f32 {y}, {v}, {scale};"));
    k.line(format!("@{zero_scale} mov.b32 {y}, 0;"));
    k.line(format!("@{nonfinite} mov.b32 {y}, 0;"));
    k.line(format!("abs.f32 {a}, {y};"));
    k.line(format!("@{nonfinite} mov.b32 {scale_byte}, 127;"));

    let (code, passed) = (r(k), p(k));
    k.line(format!("mov.b32 {code}, 0;"));
    for (threshold, inclusive) in THRESHOLDS {
        let cmp = if inclusive { "ge" } else { "gt" };
        k.line(format!("setp.{cmp}.f32 {passed}, {a}, {threshold};"));
        k.line(format!("@{passed} add.u32 {code}, {code}, 1;"));
    }
    let (negative, nonzero) = (p(k), p(k));
    k.line(format!("setp.lt.f32 {negative}, {y}, 0f00000000;"));
    k.line(format!("setp.ne.u32 {nonzero}, {code}, 0;"));
    k.line(format!("and.pred {negative}, {negative}, {nonzero};"));
    k.line(format!("@{negative} or.b32 {code}, {code}, 8;"));

    // Byte j of a block = code j | code j + 8 << 4, written by the block's lanes 0..8 (global block index 2w + lane/16).
    let (high, byte, store, sub, half_index) = (r(k), r(k), p(k), r(k), r(k));
    let (out, h) = (rd(k), k.reg(RegClass::B16));
    k.line(format!(
        "shfl.sync.down.b32 {high}, {code}, 8, 0x1f, 0xffffffff;"
    ));
    k.line(format!("shl.b32 {high}, {high}, 4;"));
    k.line(format!("or.b32 {byte}, {code}, {high};"));
    k.line(format!("and.b32 {sub}, {lane}, 15;"));
    k.line(format!("setp.lt.u32 {store}, {sub}, 8;"));
    k.line(format!("shr.u32 {half_index}, {lane}, 4;"));
    // code byte address: (2w + half) * 8 + (lane & 7)
    k.line(format!("mad.lo.u32 {idx}, {w}, 2, {half_index};"));
    k.line(format!("mad.wide.u32 {out}, {idx}, 8, {x_data};"));
    k.line(format!("and.b32 {sub}, {lane}, 7;"));
    k.line(format!("cvt.u64.u32 {addr}, {sub};"));
    k.line(format!("add.u64 {out}, {out}, {addr};"));
    k.line(format!("cvt.u16.u32 {h}, {byte};"));
    k.line(format!("@{store} st.global.u8 [{out}], {h};"));
    let first = p(k);
    k.line(format!("and.b32 {sub}, {lane}, 15;"));
    k.line(format!("setp.eq.u32 {first}, {sub}, 0;"));
    k.line(format!("mad.wide.u32 {out}, {idx}, 1, {x_scale};"));
    k.line(format!("cvt.u16.u32 {h}, {scale_byte};"));
    k.line(format!("@{first} st.global.u8 [{out}], {h};"));
}

/// Why a quantiser shape is refused before any driver call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantizeShapeRefusal {
    /// `K` is zero or not a multiple of 32.
    KNotAMultipleOf32(u32),
    NoRows,
    /// `M * K` elements overflow the kernel's 32-bit element index.
    ElementIndexOverflow,
}

/// The launch of `mxfp4_quantize_f32` for `M` rows of `K` elements, or the reason the shape is refused.
///
/// # Errors
/// [`QuantizeShapeRefusal`] naming the violated part of the kernel's contract.
pub fn launch_config(k: u32, m: u32) -> Result<LaunchConfig, QuantizeShapeRefusal> {
    if k == 0 || !k.is_multiple_of(32) {
        return Err(QuantizeShapeRefusal::KNotAMultipleOf32(k));
    }
    if m == 0 {
        return Err(QuantizeShapeRefusal::NoRows);
    }
    if u64::from(m) * u64::from(k) > 1 << 32 {
        return Err(QuantizeShapeRefusal::ElementIndexOverflow);
    }
    let warps = m * (k / 32);
    Ok(LaunchConfig {
        grid: [warps.div_ceil(4), 1, 1],
        block: [128, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

#[cfg(test)]
mod decode_tests {
    use super::*;

    #[test]
    fn the_decoding_quantisers_add_the_operand_pointers_and_the_decode() {
        for target in [Target::Sm86, Target::Sm121a] {
            for (plain, decoding, inputs) in [
                (
                    mxfp4_quantize_f32(target),
                    mxfp4_quantize_decode_f32(target),
                    1,
                ),
                (
                    mxfp4_silu_quantize_f32(target),
                    mxfp4_silu_quantize_decode_f32(target),
                    2,
                ),
            ] {
                let (plain, decoding) = (plain.unwrap(), decoding.unwrap());
                assert_eq!(plain.descriptor.args.len(), inputs + 4);
                assert_eq!(decoding.descriptor.args.len(), inputs + 6);
                assert!(!plain.image.text().contains("prmt.b32"));
                assert!(decoding.image.text().contains("prmt.b32"));
                assert_eq!(
                    decoding.descriptor.bounds.exact_block,
                    plain.descriptor.bounds.exact_block
                );
            }
        }
    }
}
