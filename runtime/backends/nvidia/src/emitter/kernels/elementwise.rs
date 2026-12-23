// =============================================================================
// File: elementwise.rs
// Description: The element-wise steps of the decode: the SiLU gate product `silu(gate) * up` and the residual
//              add, `f32`. Every output element depends on its own inputs alone, so a row's bits cannot depend
//              on the other rows. `exp` is not the hardware's approximation: it is a fixed sequence of IEEE
//              operations (range reduction, a degree-7 Horner polynomial of explicit `fma.rn`, a power of two
//              by the exponent field) that the CPU reference repeats operation for operation.
// Example: silu_gate_f32(Target::Sm121a)?
// =============================================================================

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

const LOG2E: u32 = 0x3FB8_AA3B;
const LN2_HI: u32 = 0x3F31_7200;
const LN2_LO: u32 = 0x35BF_BE8E;
const CLAMP_HIGH: u32 = 0x42B0_0000; // 88.0
const CLAMP_LOW: u32 = 0xC2AE_0000; // -87.0
const ONE: u32 = 0x3F80_0000;
/// Taylor coefficients 1/7! .. 1/0! of the polynomial, highest degree first.
const TAYLOR: [u32; 8] = [
    0x3900_0D01, // 1/5040
    0x3AB6_0B61, // 1/720
    0x3C08_8889, // 1/120
    0x3D2A_AAAB, // 1/24
    0x3E2A_AAAB, // 1/6
    0x3F00_0000, // 1/2
    0x3F80_0000, // 1
    0x3F80_0000, // 1
];

/// `exp(t)` for `t` clamped to `[-87, 88]`, in the kernel's exact sequence; **a NaN answers itself** (the clamp's
/// `min` and `max` answer the number beside a NaN, so a NaN would come out finite: the rule that a NaN reaches the
/// no-token pick on every road).
#[must_use]
pub fn exp_reference(t: f32) -> f32 {
    if t.is_nan() {
        return t;
    }
    let t = t
        .min(f32::from_bits(CLAMP_HIGH))
        .max(f32::from_bits(CLAMP_LOW));
    let kf = (t * f32::from_bits(LOG2E)).round_ties_even();
    let r = (-kf).mul_add(f32::from_bits(LN2_HI), t);
    let r = (-kf).mul_add(f32::from_bits(LN2_LO), r);
    let mut p = f32::from_bits(TAYLOR[0]);
    for c in &TAYLOR[1..] {
        p = p.mul_add(r, f32::from_bits(*c));
    }
    let scale = f32::from_bits(((kf as i32 + 127) as u32) << 23);
    p * scale
}

/// Emits the instructions of [`exp_reference`] for the value in `t`, returning the register of the result.
pub(crate) fn emit_exp(k: &mut KernelBuilder, t: crate::emitter::Reg) -> crate::emitter::Reg {
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (c, kf, r, e, p, scale) = (f(k), f(k), f(k), f(k), f(k), f(k));
    let (ki, bits) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    k.line(format!("min.f32 {c}, {t}, 0f{CLAMP_HIGH:08X};"));
    k.line(format!("max.f32 {c}, {c}, 0f{CLAMP_LOW:08X};"));
    k.line(format!("mul.rn.f32 {kf}, {c}, 0f{LOG2E:08X};"));
    k.line(format!("cvt.rni.f32.f32 {kf}, {kf};"));
    k.line(format!("neg.f32 {e}, {kf};"));
    k.line(format!("fma.rn.f32 {r}, {e}, 0f{LN2_HI:08X}, {c};"));
    k.line(format!("fma.rn.f32 {r}, {e}, 0f{LN2_LO:08X}, {r};"));
    k.line(format!("mov.b32 {p}, 0f{:08X};", TAYLOR[0]));
    for coefficient in &TAYLOR[1..] {
        k.line(format!("fma.rn.f32 {p}, {p}, {r}, 0f{coefficient:08X};"));
    }
    k.line(format!("cvt.rzi.s32.f32 {ki}, {kf};"));
    k.line(format!("add.s32 {ki}, {ki}, 127;"));
    k.line(format!("shl.b32 {bits}, {ki}, 23;"));
    k.line(format!("mov.b32 {scale}, {bits};"));
    k.line(format!("mul.rn.f32 {e}, {p}, {scale};"));
    // a NaN answers itself (`exp_reference`): the clamp alone would make it finite; a finite input's bits are untouched
    let nan = k.reg(RegClass::Pred);
    k.line(format!("testp.notanumber.f32 {nan}, {t};"));
    k.line(format!("@{nan} mov.b32 {e}, {t};"));
    e
}

/// [`emit_exp`] of a number, in plain additions and products: the turns come out of the sum with `3 * 2^22`, whose last
/// bits they are, so no conversion runs. A number has the bits of [`exp_reference`]. A NaN does not stay one, so only a
/// caller whose next product keeps it may ask here.
pub(crate) fn emit_exp_of_number(
    k: &mut KernelBuilder,
    t: crate::emitter::Reg,
) -> crate::emitter::Reg {
    let [c, turns, r, p, e] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let bits = k.reg(RegClass::B32);
    let shift = 12_582_912_f32.to_bits();
    k.line(format!("min.f32 {c}, {t}, 0f{CLAMP_HIGH:08X};"));
    k.line(format!("max.f32 {c}, {c}, 0f{CLAMP_LOW:08X};"));
    k.line(format!("mul.rn.f32 {turns}, {c}, 0f{LOG2E:08X};"));
    k.line(format!("add.rn.f32 {turns}, {turns}, 0f{shift:08X};"));
    k.line(format!("mov.b32 {bits}, {turns};"));
    k.line(format!("sub.rn.f32 {turns}, {turns}, 0f{shift:08X};"));
    k.line(format!("neg.f32 {e}, {turns};"));
    k.line(format!("fma.rn.f32 {r}, {e}, 0f{LN2_HI:08X}, {c};"));
    k.line(format!("fma.rn.f32 {r}, {e}, 0f{LN2_LO:08X}, {r};"));
    k.line(format!("mov.b32 {p}, 0f{:08X};", TAYLOR[0]));
    for coefficient in &TAYLOR[1..] {
        k.line(format!("fma.rn.f32 {p}, {p}, {r}, 0f{coefficient:08X};"));
    }
    k.line(format!("add.u32 {bits}, {bits}, 127;"));
    k.line(format!("shl.b32 {bits}, {bits}, 23;"));
    k.line(format!("mov.b32 {e}, {bits};"));
    k.line(format!("mul.rn.f32 {e}, {p}, {e};"));
    e
}

/// Taylor-like series coefficients of `ln(1 + f) = 2 s (1 + z/3 + z^2/5 + ...)`, `s = f / (2 + f)`, `z = s^2`,
/// highest degree first: 1/11, 1/9, 1/7, 1/5, 1/3, 1.
const LN_SERIES: [u32; 6] = [
    0x3DBA_2E8C, // 1/11
    0x3DE3_8E39, // 1/9
    0x3E12_4925, // 1/7
    0x3E4C_CCCD, // 1/5
    0x3EAA_AAAB, // 1/3
    0x3F80_0000, // 1
];
const SQRT_HALF_BITS: u32 = 0x3F35_04F3;

/// `ln(y)` for finite `y >= 1` (a normal number), in the kernel's exact sequence: the exponent and a mantissa in
/// `[sqrt(1/2), sqrt(2))` from the bit pattern, then the series in `s = f / (2 + f)`; **a NaN answers itself** (the
/// bit pattern's exponent and mantissa would rebuild a finite number from it, and a softplus would then pick that
/// finite logarithm as a decay).
#[must_use]
pub fn ln_reference(y: f32) -> f32 {
    if y.is_nan() {
        return y;
    }
    let i = (y.to_bits().wrapping_sub(SQRT_HALF_BITS)) as i32;
    let n = (i >> 23) as f32;
    let m = f32::from_bits(((i as u32) & 0x007f_ffff).wrapping_add(SQRT_HALF_BITS));
    let f = m - 1.0;
    let s = f / (f + 2.0);
    let z = s * s;
    let mut p = f32::from_bits(LN_SERIES[0]);
    for c in &LN_SERIES[1..] {
        p = p.mul_add(z, f32::from_bits(*c));
    }
    let r = (s * p) * 2.0;
    let r = n.mul_add(f32::from_bits(LN2_HI), r);
    n.mul_add(f32::from_bits(LN2_LO), r)
}

/// Emits [`ln_reference`] for the value in `y`, returning the result register.
pub(crate) fn emit_ln(k: &mut KernelBuilder, y: crate::emitter::Reg) -> crate::emitter::Reg {
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (m, fr, s, z, p, r, nf, two) = (f(k), f(k), f(k), f(k), f(k), f(k), f(k), f(k));
    let (bits, i, mb) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    k.line(format!("mov.b32 {bits}, {y};"));
    k.line(format!("sub.s32 {i}, {bits}, {SQRT_HALF_BITS};"));
    k.line(format!("shr.s32 {mb}, {i}, 23;"));
    k.line(format!("cvt.rn.f32.s32 {nf}, {mb};"));
    k.line(format!("and.b32 {mb}, {i}, 0x007fffff;"));
    k.line(format!("add.u32 {mb}, {mb}, {SQRT_HALF_BITS};"));
    k.line(format!("mov.b32 {m}, {mb};"));
    k.line(format!("sub.rn.f32 {fr}, {m}, 0f{ONE:08X};"));
    k.line(format!("add.rn.f32 {two}, {fr}, 0f40000000;"));
    k.line(format!("div.rn.f32 {s}, {fr}, {two};"));
    k.line(format!("mul.rn.f32 {z}, {s}, {s};"));
    k.line(format!("mov.b32 {p}, 0f{:08X};", LN_SERIES[0]));
    for c in &LN_SERIES[1..] {
        k.line(format!("fma.rn.f32 {p}, {p}, {z}, 0f{c:08X};"));
    }
    k.line(format!("mul.rn.f32 {r}, {s}, {p};"));
    k.line(format!("mul.rn.f32 {r}, {r}, 0f40000000;"));
    k.line(format!("fma.rn.f32 {r}, {nf}, 0f{LN2_HI:08X}, {r};"));
    k.line(format!("fma.rn.f32 {r}, {nf}, 0f{LN2_LO:08X}, {r};"));
    // a NaN answers itself (`ln_reference`); a number's bits are untouched
    let nan = k.reg(RegClass::Pred);
    k.line(format!("testp.notanumber.f32 {nan}, {y};"));
    k.line(format!("@{nan} mov.b32 {r}, {y};"));
    r
}

/// `silu(gate) * up` as the kernel computes it.
#[must_use]
pub fn silu_gate_reference(gate: f32, up: f32) -> f32 {
    let e = exp_reference(-gate);
    let sigmoid = f32::from_bits(ONE) / (f32::from_bits(ONE) + e);
    (gate * sigmoid) * up
}

fn setup(name: &str, target: Target, params: &[&str]) -> Result<KernelBuilder, EmitError> {
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([256, 1, 1])?;
    for p in params {
        k.param(p, ArgKind::Ptr)?;
    }
    k.param("n", ArgKind::U32)?;
    Ok(k)
}

/// Common prologue: the global element index in `idx`, `ret` past `n`; the byte offset in the returned `B64`.
fn index(k: &mut KernelBuilder) -> Result<crate::emitter::Reg, EmitError> {
    let n = k.ld_param("n")?;
    let (tid, idx) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    let (past, off) = (k.reg(RegClass::Pred), k.reg(RegClass::B64));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, 256, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {n};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mul.wide.u32 {off}, {idx}, 4;"));
    Ok(off)
}

/// Emits the denominator of `silu(x)`'s sigmoid, `1 + exp(-x)` (the instructions of `silu_gate_f32` up to its
/// division), returning its register.
pub(crate) fn emit_silu_denominator(
    k: &mut KernelBuilder,
    x: crate::emitter::Reg,
) -> crate::emitter::Reg {
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (t, kf, r, p, e) = (f(k), f(k), f(k), f(k), f(k));
    let (ki, bits) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    let scale = f(k);
    k.line(format!("neg.f32 {t}, {x};"));
    k.line(format!("min.f32 {t}, {t}, 0f{CLAMP_HIGH:08X};"));
    k.line(format!("max.f32 {t}, {t}, 0f{CLAMP_LOW:08X};"));
    k.line(format!("mul.rn.f32 {kf}, {t}, 0f{LOG2E:08X};"));
    k.line(format!("cvt.rni.f32.f32 {kf}, {kf};"));
    k.line(format!("neg.f32 {r}, {kf};"));
    k.line(format!("fma.rn.f32 {r}, {r}, 0f{LN2_HI:08X}, {t};"));
    k.line(format!("neg.f32 {e}, {kf};"));
    k.line(format!("fma.rn.f32 {r}, {e}, 0f{LN2_LO:08X}, {r};"));
    k.line(format!("mov.b32 {p}, 0f{:08X};", TAYLOR[0]));
    for c in &TAYLOR[1..] {
        k.line(format!("fma.rn.f32 {p}, {p}, {r}, 0f{c:08X};"));
    }
    k.line(format!("cvt.rzi.s32.f32 {ki}, {kf};"));
    k.line(format!("add.s32 {ki}, {ki}, 127;"));
    k.line(format!("shl.b32 {bits}, {ki}, 23;"));
    k.line(format!("mov.b32 {scale}, {bits};"));
    k.line(format!("mul.rn.f32 {e}, {p}, {scale};"));
    k.line(format!("add.rn.f32 {e}, {e}, 0f{ONE:08X};"));
    e
}

/// Emits `silu(x) * u` (the instructions of `silu_gate_f32`), returning the register of the result.
pub(crate) fn emit_silu_gate(
    k: &mut KernelBuilder,
    x: crate::emitter::Reg,
    u: crate::emitter::Reg,
) -> crate::emitter::Reg {
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (t, kf, r, p, e, sig, res) = (f(k), f(k), f(k), f(k), f(k), f(k), f(k));
    let (ki, bits) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    let scale = f(k);
    k.line(format!("neg.f32 {t}, {x};"));
    k.line(format!("min.f32 {t}, {t}, 0f{CLAMP_HIGH:08X};"));
    k.line(format!("max.f32 {t}, {t}, 0f{CLAMP_LOW:08X};"));
    k.line(format!("mul.rn.f32 {kf}, {t}, 0f{LOG2E:08X};"));
    k.line(format!("cvt.rni.f32.f32 {kf}, {kf};"));
    k.line(format!("neg.f32 {r}, {kf};"));
    k.line(format!("fma.rn.f32 {r}, {r}, 0f{LN2_HI:08X}, {t};"));
    k.line(format!("neg.f32 {e}, {kf};"));
    k.line(format!("fma.rn.f32 {r}, {e}, 0f{LN2_LO:08X}, {r};"));
    k.line(format!("mov.b32 {p}, 0f{:08X};", TAYLOR[0]));
    for c in &TAYLOR[1..] {
        k.line(format!("fma.rn.f32 {p}, {p}, {r}, 0f{c:08X};"));
    }
    k.line(format!("cvt.rzi.s32.f32 {ki}, {kf};"));
    k.line(format!("add.s32 {ki}, {ki}, 127;"));
    k.line(format!("shl.b32 {bits}, {ki}, 23;"));
    k.line(format!("mov.b32 {scale}, {bits};"));
    k.line(format!("mul.rn.f32 {e}, {p}, {scale};"));
    k.line(format!("add.rn.f32 {e}, {e}, 0f{ONE:08X};"));
    k.line(format!("div.rn.f32 {sig}, 0f{ONE:08X}, {e};"));
    k.line(format!("mul.rn.f32 {res}, {x}, {sig};"));
    k.line(format!("mul.rn.f32 {res}, {res}, {u};"));
    res
}

/// Builds `silu_gate_f32`: `out[i] = silu(gate[i]) * up[i]`.
///
/// # Errors
/// Only a builder error.
pub fn silu_gate_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = setup("silu_gate_f32", target, &["gate", "up", "out"])?;
    let (gate, up, out) = (k.ld_param("gate")?, k.ld_param("up")?, k.ld_param("out")?);
    let off = index(&mut k)?;
    let a = k.reg(RegClass::B64);
    let (x, u) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    k.line(format!("add.u64 {a}, {gate}, {off};"));
    k.line(format!("ld.global.f32 {x}, [{a}];"));
    k.line(format!("add.u64 {a}, {up}, {off};"));
    k.line(format!("ld.global.f32 {u}, [{a}];"));
    let res = emit_silu_gate(&mut k, x, u);
    k.line(format!("add.u64 {a}, {out}, {off};"));
    k.line(format!("st.global.f32 [{a}], {res};"));
    k.line("ret;");
    k.finish()
}

/// Builds `sigmoid_mul_f32`: `out[i] = x[i] * (1 / (1 + exp(-gate[i])))` (the attention output gate).
///
/// # Errors
/// Only a builder error.
pub fn sigmoid_mul_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = setup("sigmoid_mul_f32", target, &["x", "gate", "out"])?;
    let (x_ptr, gate, out) = (k.ld_param("x")?, k.ld_param("gate")?, k.ld_param("out")?);
    let off = index(&mut k)?;
    let a = k.reg(RegClass::B64);
    let (x, g, t) = (
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
    );
    k.line(format!("add.u64 {a}, {x_ptr}, {off};"));
    k.line(format!("ld.global.f32 {x}, [{a}];"));
    k.line(format!("add.u64 {a}, {gate}, {off};"));
    k.line(format!("ld.global.f32 {g}, [{a}];"));
    k.line(format!("neg.f32 {t}, {g};"));
    let e = emit_exp(&mut k, t);
    k.line(format!("add.rn.f32 {e}, {e}, 0f{ONE:08X};"));
    k.line(format!("div.rn.f32 {e}, 0f{ONE:08X}, {e};"));
    k.line(format!("mul.rn.f32 {x}, {x}, {e};"));
    k.line(format!("add.u64 {a}, {out}, {off};"));
    k.line(format!("st.global.f32 [{a}], {x};"));
    k.line("ret;");
    k.finish()
}

/// `x * sigmoid(gate)` as `sigmoid_mul_f32` computes it.
#[must_use]
pub fn sigmoid_mul_reference(x: f32, gate: f32) -> f32 {
    x * (f32::from_bits(ONE) / (f32::from_bits(ONE) + exp_reference(-gate)))
}

/// Builds `split_query_gate_f32`: `mixed` is `[rows * heads][2][width]` (a head's query then its output gate);
/// `query` and `gate` receive `[rows * heads][width]` each.
///
/// # Errors
/// Only a builder error.
pub fn split_query_gate_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "split_query_gate_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["mixed", "query", "gate"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["width", "n"] {
        k.param(name, ArgKind::U32)?;
    }
    let (mixed, query, gate) = (
        k.ld_param("mixed")?,
        k.ld_param("query")?,
        k.ld_param("gate")?,
    );
    let (width, n) = (k.ld_param("width")?, k.ld_param("n")?);
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let rd = |b: &mut KernelBuilder| b.reg(RegClass::B64);
    let (tid, idx, head, d, src) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (a, off) = (rd(&mut k), rd(&mut k));
    let past = k.reg(RegClass::Pred);
    let v = k.reg(RegClass::F32);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, 256, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {n};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("div.u32 {head}, {idx}, {width};"));
    k.line(format!("mul.lo.u32 {d}, {head}, {width};"));
    k.line(format!("sub.u32 {d}, {idx}, {d};"));
    k.line(format!("mul.lo.u32 {src}, {head}, {width};"));
    k.line(format!("shl.b32 {src}, {src}, 1;"));
    k.line(format!("add.u32 {src}, {src}, {d};"));
    k.line(format!("mul.wide.u32 {off}, {idx}, 4;"));
    k.line(format!("mad.wide.u32 {a}, {src}, 4, {mixed};"));
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    k.line(format!("add.u64 {a}, {query}, {off};"));
    k.line(format!("st.global.f32 [{a}], {v};"));
    k.line(format!("add.u32 {src}, {src}, {width};"));
    k.line(format!("mad.wide.u32 {a}, {src}, 4, {mixed};"));
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    k.line(format!("add.u64 {a}, {gate}, {off};"));
    k.line(format!("st.global.f32 [{a}], {v};"));
    k.line("ret;");
    k.finish()
}

/// Builds `gather_last_rows_f32`: `dst` row `s` (of `width` values) is `src` row `s * per_seat + per_seat - 1`, for
/// `seats` rows - the last row of each seat's chunk, which is the only one a prompt pass needs the head of.
///
/// # Errors
/// Only a builder error.
pub fn gather_last_rows_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "gather_last_rows_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["src", "dst"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["per_seat", "width", "n"] {
        k.param(name, ArgKind::U32)?;
    }
    let (src, dst) = (k.ld_param("src")?, k.ld_param("dst")?);
    let (per_seat, width, n) = (
        k.ld_param("per_seat")?,
        k.ld_param("width")?,
        k.ld_param("n")?,
    );
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let (tid, idx, seat, col, row) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (a, off) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let past = k.reg(RegClass::Pred);
    let v = k.reg(RegClass::F32);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, 256, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {n};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("div.u32 {seat}, {idx}, {width};"));
    k.line(format!("mul.lo.u32 {col}, {seat}, {width};"));
    k.line(format!("sub.u32 {col}, {idx}, {col};"));
    k.line(format!("mad.lo.u32 {row}, {seat}, {per_seat}, {per_seat};"));
    k.line(format!("sub.u32 {row}, {row}, 1;"));
    k.line(format!("mad.lo.u32 {row}, {row}, {width}, {col};"));
    k.line(format!("mad.wide.u32 {a}, {row}, 4, {src};"));
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    k.line(format!("mul.wide.u32 {off}, {idx}, 4;"));
    k.line(format!("add.u64 {a}, {dst}, {off};"));
    k.line(format!("st.global.f32 [{a}], {v};"));
    k.line("ret;");
    k.finish()
}

/// The `src` entry of a row that keeps the token the host uploaded.
pub const CHAIN_SOURCE_NONE: u32 = u32::MAX;

/// Builds `chain_ids_u32`: for each of `rows` rows, `ids[r]` becomes the token word of `previous[src[r]]` (the first word of
/// a 16-byte `GreedyPickRepr` the pick kernel wrote), unless `src[r]` is [`CHAIN_SOURCE_NONE`], which keeps the token already
/// in `ids[r]`. A source pick that is no token (`u32::MAX`, a row of nothing but `NaN`) feeds the token 0, so the id is always
/// in range of the embedding table. An exact copy: no arithmetic.
///
/// # Errors
/// Only a builder error.
pub fn chain_ids_u32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "chain_ids_u32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["ids", "src", "previous"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("rows", ArgKind::U32)?;
    let (ids, src, previous) = (
        k.ld_param("ids")?,
        k.ld_param("src")?,
        k.ld_param("previous")?,
    );
    let rows = k.ld_param("rows")?;
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let (tid, idx, source, token) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let a = k.reg(RegClass::B64);
    let (past, kept, none) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, 256, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {rows};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 4, {src};"));
    k.line(format!("ld.global.u32 {source}, [{a}];"));
    k.line(format!(
        "setp.eq.u32 {kept}, {source}, {CHAIN_SOURCE_NONE};"
    ));
    k.line(format!("@{kept} ret;"));
    k.line(format!("mad.wide.u32 {a}, {source}, 16, {previous};"));
    k.line(format!("ld.global.u32 {token}, [{a}];"));
    k.line(format!("setp.eq.u32 {none}, {token}, {CHAIN_SOURCE_NONE};"));
    k.line(format!("selp.u32 {token}, 0, {token}, {none};"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 4, {ids};"));
    k.line(format!("st.global.u32 [{a}], {token};"));
    k.line("ret;");
    k.finish()
}

/// The launch of [`chain_ids_u32`] over `rows` rows; `None` for no rows.
#[must_use]
pub fn chain_ids_launch(rows: u32) -> Option<LaunchConfig> {
    (rows > 0).then_some(LaunchConfig {
        grid: [rows.div_ceil(256), 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The CPU rule of [`chain_ids_u32`]: the ids after the kernel, given the ids before, the sources and the previous picks'
/// token words.
#[must_use]
pub fn chain_ids_reference(ids: &[u32], sources: &[u32], previous_tokens: &[u32]) -> Vec<u32> {
    ids.iter()
        .zip(sources)
        .map(|(&id, &source)| {
            if source == CHAIN_SOURCE_NONE {
                id
            } else {
                match previous_tokens[source as usize] {
                    u32::MAX => 0,
                    token => token,
                }
            }
        })
        .collect()
}

/// Builds `gather_indexed_rows_f32`: `dst` row `s` (of `width` values) is `src` row `rows[s]`, for `n / width` rows -
/// the rows of a mixed pass whose logits are wanted (decode rows and a deciding chunk's last row).
///
/// # Errors
/// Only a builder error.
pub fn gather_indexed_rows_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "gather_indexed_rows_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["src", "rows", "dst"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["width", "n"] {
        k.param(name, ArgKind::U32)?;
    }
    let (src, rows, dst) = (k.ld_param("src")?, k.ld_param("rows")?, k.ld_param("dst")?);
    let (width, n) = (k.ld_param("width")?, k.ld_param("n")?);
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let (tid, idx, seat, col, row) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (a, off) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let past = k.reg(RegClass::Pred);
    let v = k.reg(RegClass::F32);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, 256, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {n};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("div.u32 {seat}, {idx}, {width};"));
    k.line(format!("mul.lo.u32 {col}, {seat}, {width};"));
    k.line(format!("sub.u32 {col}, {idx}, {col};"));
    k.line(format!("mad.wide.u32 {a}, {seat}, 4, {rows};"));
    k.line(format!("ld.global.u32 {row}, [{a}];"));
    k.line(format!("mad.lo.u32 {row}, {row}, {width}, {col};"));
    k.line(format!("mad.wide.u32 {a}, {row}, 4, {src};"));
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    k.line(format!("mul.wide.u32 {off}, {idx}, 4;"));
    k.line(format!("add.u64 {a}, {dst}, {off};"));
    k.line(format!("st.global.f32 [{a}], {v};"));
    k.line("ret;");
    k.finish()
}

/// Builds `residual_add_f32`: `out[i] = a[i] + b[i]` (`out` may be `a`).
///
/// # Errors
/// Only a builder error.
pub fn residual_add_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = setup("residual_add_f32", target, &["a", "b", "out"])?;
    let (a_ptr, b_ptr, out) = (k.ld_param("a")?, k.ld_param("b")?, k.ld_param("out")?);
    let off = index(&mut k)?;
    let addr = k.reg(RegClass::B64);
    let (x, y) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    k.line(format!("add.u64 {addr}, {a_ptr}, {off};"));
    k.line(format!("ld.global.f32 {x}, [{addr}];"));
    k.line(format!("add.u64 {addr}, {b_ptr}, {off};"));
    k.line(format!("ld.global.f32 {y}, [{addr}];"));
    k.line(format!("add.rn.f32 {x}, {x}, {y};"));
    k.line(format!("add.u64 {addr}, {out}, {off};"));
    k.line(format!("st.global.f32 [{addr}], {x};"));
    k.line("ret;");
    k.finish()
}

/// The launch for `n` elements.
#[must_use]
pub fn launch_config(n: u32) -> Option<LaunchConfig> {
    (n > 0).then_some(LaunchConfig {
        grid: [n.div_ceil(256), 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Builds `copy_words16`: `dst[i] = src[i]` for `n` 16-byte words, the bytes as they are (no conversion): a run of a
/// one-depth tier's blocks copied by the card from the tier's mapped file into its ring slots (`engine::kv_stream`), at
/// the card's own read rate. `src` may be any address the card reads (host pages it reads through the host's page
/// tables), `dst` the card's memory; both 16-byte aligned.
///
/// Launch: [`copy_words16_launch`].
///
/// # Errors
/// Only a builder error.
pub fn copy_words16(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "copy_words16")?;
    k.exact_block([256, 1, 1])?;
    for name in ["src", "dst"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("n", ArgKind::U32)?;
    let (src, dst, n) = (k.ld_param("src")?, k.ld_param("dst")?, k.ld_param("n")?);
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let (tid, index) = (r(&mut k), r(&mut k));
    let words = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
    let (a, b) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let past = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {index}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {index}, {index}, 256, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {index}, {n};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mad.wide.u32 {a}, {index}, 16, {src};"));
    k.line(format!(
        "ld.global.nc.v4.u32 {{{}, {}, {}, {}}}, [{a}];",
        words[0], words[1], words[2], words[3]
    ));
    k.line(format!("mad.wide.u32 {b}, {index}, 16, {dst};"));
    k.line(format!(
        "st.global.v4.u32 [{b}], {{{}, {}, {}, {}}};",
        words[0], words[1], words[2], words[3]
    ));
    k.line("ret;");
    k.finish()
}

/// The launch of [`copy_words16`] over `words` 16-byte words; `None` for none.
#[must_use]
pub fn copy_words16_launch(words: u32) -> Option<LaunchConfig> {
    (words > 0).then_some(LaunchConfig {
        grid: [words.div_ceil(256), 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_is_close_to_the_true_value() {
        for i in -78..=78 {
            let t = i as f32 * 1.1;
            let want = f64::from(t).exp();
            let got = f64::from(exp_reference(t));
            assert!(((got - want) / want).abs() < 4e-7, "{t}: {got} vs {want}");
        }
    }

    #[test]
    fn ln_is_close_to_the_true_value() {
        let mut y = 1.0f32;
        while y < 6.0e8 {
            let want = f64::from(y).ln();
            let got = f64::from(ln_reference(y));
            assert!(
                (got - want).abs() <= 3e-7 * want.abs().max(1.0),
                "{y}: {got} vs {want}"
            );
            y = y * 1.37 + 0.001;
        }
        assert_eq!(ln_reference(1.0), 0.0);
    }

    /// **A NaN answers itself and every other input keeps its bits**: `exp` of a NaN is that NaN (and so is a sigmoid
    /// of it), past the clamp's top an input still answers the top's value, and the emitted kernel tests for a NaN.
    ///
    /// **Mutation caught:** the NaN guard dropped (`exp` of a NaN answers `exp(88)`).
    #[test]
    fn a_nan_answers_itself_and_a_finite_input_keeps_its_bits() {
        assert_eq!(exp_reference(f32::NAN).to_bits(), f32::NAN.to_bits());
        assert!(ln_reference(f32::NAN).is_nan());
        assert!(ln_reference(-f32::NAN).is_nan());
        assert_eq!(ln_reference(1.0).to_bits(), 0.0_f32.to_bits());
        assert!(super::super::stream_residual::sigmoid_reference(f32::NAN).is_nan());
        assert!(super::super::stream_residual::silu_reference(f32::NAN).is_nan());
        assert_eq!(
            exp_reference(100.0).to_bits(),
            exp_reference(88.0).to_bits()
        );
        assert_eq!(
            exp_reference(f32::INFINITY).to_bits(),
            exp_reference(88.0).to_bits()
        );
        assert_eq!(
            exp_reference(-1_000.0).to_bits(),
            exp_reference(-87.0).to_bits()
        );
        assert!(
            sigmoid_mul_f32(Target::Sm86)
                .unwrap()
                .image
                .text()
                .contains("testp.notanumber.f32")
        );
    }

    #[test]
    fn both_kernels_build() {
        silu_gate_f32(Target::Sm121a).unwrap();
        residual_add_f32(Target::Sm121a).unwrap();
        sigmoid_mul_f32(Target::Sm121a).unwrap();
        gather_last_rows_f32(Target::Sm121a).unwrap();
        chain_ids_u32(Target::Sm121a).unwrap();
        assert!(chain_ids_launch(0).is_none());
        split_query_gate_f32(Target::Sm121a).unwrap();
        assert!(launch_config(0).is_none());
    }
}
