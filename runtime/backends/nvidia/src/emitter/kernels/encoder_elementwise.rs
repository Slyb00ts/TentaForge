// =============================================================================
// File: encoder_elementwise.rs
// Description: The elementwise kernels of the Gemma encoder: `gelu_tanh(a) * b` (the feed-forward and per-layer
//              gates), the same with `b` read from a strided per-layer slice, and a scalar scale.
// Example: gelu_tanh_mul_f32(Target::Sm121a)?
// =============================================================================

//! `gelu_tanh(x) = 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))` with `tanh(u) = 1 - 2 / (exp(2u) + 1)` and
//! `exp` by `ex2.approx` of `u * 2 log2(e)` (a few ulps; the result is held to [`gelu_tanh_reference`] by a
//! tolerance, not to its bits).

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// `sqrt(2 / pi)`.
const SQRT_2_OVER_PI: f32 = 0.797_884_6;

/// The CPU definition of `gelu_tanh`.
#[must_use]
pub fn gelu_tanh_reference(x: f32) -> f32 {
    let u = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + u.tanh())
}

/// Emits `gelu_tanh(x)`, returning the register of the result.
fn emit_gelu_tanh(k: &mut KernelBuilder, x: Reg) -> Reg {
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (cube, u, t, e, d, tanh, one_plus, res) = (f(k), f(k), f(k), f(k), f(k), f(k), f(k), f(k));
    k.line(format!("mul.rn.f32 {cube}, {x}, {x};"));
    k.line(format!("mul.rn.f32 {cube}, {cube}, {x};"));
    k.line(format!("fma.rn.f32 {u}, {cube}, 0f3D372713, {x};"));
    k.line(format!("mul.rn.f32 {u}, {u}, 0f3F4C422A;"));
    // 2u * log2(e), clamped so ex2 stays finite
    k.line(format!("mul.rn.f32 {t}, {u}, 0f4038AA3B;"));
    k.line(format!("min.f32 {t}, {t}, 0f42800000;"));
    k.line(format!("max.f32 {t}, {t}, 0fC2800000;"));
    k.line(format!("ex2.approx.ftz.f32 {e}, {t};"));
    k.line(format!("add.rn.f32 {d}, {e}, 0f3F800000;"));
    k.line(format!("div.rn.f32 {tanh}, 0f40000000, {d};"));
    k.line(format!("sub.rn.f32 {tanh}, 0f3F800000, {tanh};"));
    k.line(format!("add.rn.f32 {one_plus}, {tanh}, 0f3F800000;"));
    k.line(format!("mul.rn.f32 {res}, {x}, {one_plus};"));
    k.line(format!("mul.rn.f32 {res}, {res}, 0f3F000000;"));
    res
}

fn setup(
    name: &str,
    target: Target,
    pointers: &[&str],
    words: &[&str],
) -> Result<KernelBuilder, EmitError> {
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([256, 1, 1])?;
    for p in pointers {
        k.param(p, ArgKind::Ptr)?;
    }
    for w in words {
        k.param(w, ArgKind::U32)?;
    }
    Ok(k)
}

/// The global element index of a thread in `idx`; `ret` past `n`.
fn thread_index(k: &mut KernelBuilder, n: Reg) -> Reg {
    let (tid, idx, past) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::Pred),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, 256, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {n};"));
    k.line(format!("@{past} ret;"));
    idx
}

/// Builds `gelu_tanh_mul_f32`: `out[i] = gelu_tanh(a[i]) * b[i]` for `n` elements. Parameters `a, b, out, n`; launch
/// [`launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn gelu_tanh_mul_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = setup("gelu_tanh_mul_f32", target, &["a", "b", "out"], &["n"])?;
    let (a, b, out, n) = (
        k.ld_param("a")?,
        k.ld_param("b")?,
        k.ld_param("out")?,
        k.ld_param("n")?,
    );
    let idx = thread_index(&mut k, n);
    let addr = k.reg(RegClass::B64);
    let (x, y) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {a};"));
    k.line(format!("ld.global.f32 {x}, [{addr}];"));
    k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {b};"));
    k.line(format!("ld.global.f32 {y}, [{addr}];"));
    let g = emit_gelu_tanh(&mut k, x);
    k.line(format!("mul.rn.f32 {g}, {g}, {y};"));
    k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
    k.line(format!("st.global.f32 [{addr}], {g};"));
    k.line("ret;");
    k.finish()
}

/// Builds `gelu_tanh_mul_strided_f32`: `out[r * width + i] = gelu_tanh(a[r * width + i]) * b[r * stride + offset + i]`
/// for `rows` rows of `width`. Parameters `a, b, out, n` (= `rows * width`), `width`, `stride`, `offset`.
///
/// # Errors
/// Only a builder error.
pub fn gelu_tanh_mul_strided_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = setup(
        "gelu_tanh_mul_strided_f32",
        target,
        &["a", "b", "out"],
        &["n", "width", "stride", "offset"],
    )?;
    let (a, b, out) = (k.ld_param("a")?, k.ld_param("b")?, k.ld_param("out")?);
    let (n, width, stride, offset) = (
        k.ld_param("n")?,
        k.ld_param("width")?,
        k.ld_param("stride")?,
        k.ld_param("offset")?,
    );
    let idx = thread_index(&mut k, n);
    let (row, col, boff) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    let addr = k.reg(RegClass::B64);
    let (x, y) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    k.line(format!("div.u32 {row}, {idx}, {width};"));
    k.line(format!("mul.lo.u32 {col}, {row}, {width};"));
    k.line(format!("sub.u32 {col}, {idx}, {col};"));
    k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {a};"));
    k.line(format!("ld.global.f32 {x}, [{addr}];"));
    k.line(format!("mad.lo.u32 {boff}, {row}, {stride}, {offset};"));
    k.line(format!("add.u32 {boff}, {boff}, {col};"));
    k.line(format!("mad.wide.u32 {addr}, {boff}, 4, {b};"));
    k.line(format!("ld.global.f32 {y}, [{addr}];"));
    let g = emit_gelu_tanh(&mut k, x);
    k.line(format!("mul.rn.f32 {g}, {g}, {y};"));
    k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
    k.line(format!("st.global.f32 [{addr}], {g};"));
    k.line("ret;");
    k.finish()
}

/// Builds `scale_f32`: `x[i] *= s` for `n` elements, in place (`mul.rn`). Parameters `x, n, s`.
///
/// # Errors
/// Only a builder error.
pub fn scale_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = setup("scale_f32", target, &["x"], &["n"])?;
    k.param("s", ArgKind::F32)?;
    let (x, n, s) = (k.ld_param("x")?, k.ld_param("n")?, k.ld_param("s")?);
    let idx = thread_index(&mut k, n);
    let (addr, v) = (k.reg(RegClass::B64), k.reg(RegClass::F32));
    k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {x};"));
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    k.line(format!("mul.rn.f32 {v}, {v}, {s};"));
    k.line(format!("st.global.f32 [{addr}], {v};"));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gelu_reference_is_the_tanh_form() {
        assert_eq!(gelu_tanh_reference(0.0), 0.0);
        assert!((gelu_tanh_reference(1.0) - 0.841_192).abs() < 1e-5);
        assert!((gelu_tanh_reference(-1.0) + 0.158_808).abs() < 1e-5);
        assert!((gelu_tanh_reference(10.0) - 10.0).abs() < 1e-4);
        assert!(gelu_tanh_reference(-10.0).abs() < 1e-4);
    }

    #[test]
    fn the_kernels_build_and_launch_over_every_element() {
        for kernel in [
            gelu_tanh_mul_f32(Target::Sm121a),
            gelu_tanh_mul_strided_f32(Target::Sm121a),
            scale_f32(Target::Sm121a),
        ] {
            assert_eq!(
                kernel.expect("builds").descriptor.bounds.exact_block,
                Some([256, 1, 1])
            );
        }
        assert_eq!(launch_config(257).expect("a launch").grid, [2, 1, 1]);
        assert!(launch_config(0).is_none());
    }
}
