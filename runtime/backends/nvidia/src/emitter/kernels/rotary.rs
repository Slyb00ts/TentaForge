// =============================================================================
// File: rotary.rs
// Description: Partial rotary embedding in place on `f32` heads, in two pairings: rotate-half (element `i` of the
//              first `rotary_dim` elements of a head pairs with element `i + rotary_dim / 2`, the rest of the head
//              passes through) and interleaved (element `2i` pairs with `2i + 1`, the llama GGUF convention). The
//              cosine and sine come from a table the host builds once (in `f64`, rounded to `f32`) and the driver
//              uploads, so the kernel needs no `sin`/`cos` and a position's rotation is the same bits whatever else
//              is in the step.
// Example: rotary_f32(Target::Sm121a)?; rotary_interleaved_f32(Target::Sm86)?
// =============================================================================

//! Rotate-half: `x[i] = lo * cos - hi * sin`, `x[i + half] = lo * sin + hi * cos` with `lo = x[i]`, `hi = x[i +
//! half]`; interleaved the same with `lo = x[2i]`, `hi = x[2i + 1]` written back there. Each product a `mul.rn`
//! and each sum a `sub.rn` / `add.rn` (never fused). Layout: `x[token][head][head_dim]`; `cos` and `sin` are
//! `[position][half]` (entry `i` the frequency `base^(-2i / rotary_dim)` in both pairings);
//! `positions[token]` indexes them (the host guarantees it is inside the table).
//!
//! Launch: block `(256, 1, 1)`, grid `(ceil(M * heads * half / 256), 1, 1)`, one thread a rotated pair.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Builds `rotary_f32` (rotate-half pairs).
///
/// # Errors
/// Only a builder error.
pub fn rotary_f32(target: Target) -> Result<PtxKernel, EmitError> {
    rotary(target, false)
}

/// Builds `rotary_interleaved_f32` (adjacent pairs `2i`, `2i + 1`); the parameters and launch of [`rotary_f32`].
///
/// # Errors
/// Only a builder error.
pub fn rotary_interleaved_f32(target: Target) -> Result<PtxKernel, EmitError> {
    rotary(target, true)
}

fn rotary(target: Target, interleaved: bool) -> Result<PtxKernel, EmitError> {
    let name = if interleaved {
        "rotary_interleaved_f32"
    } else {
        "rotary_f32"
    };
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([256, 1, 1])?;
    for name in ["x", "cos", "sin", "positions"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["heads", "head_dim", "half", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, cos, sin, positions) = (
        k.ld_param("x")?,
        k.ld_param("cos")?,
        k.ld_param("sin")?,
        k.ld_param("positions")?,
    );
    let (heads, head_dim, half, m) = (
        k.ld_param("heads")?,
        k.ld_param("head_dim")?,
        k.ld_param("half")?,
        k.ld_param("m")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (tid, gid, per_token, token, rest, head, i, pos, tab, base) = (
        r(&mut k),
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
    let past = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {gid}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {gid}, {gid}, 256, {tid};"));
    k.line(format!("mul.lo.u32 {per_token}, {heads}, {half};"));
    k.line(format!("mul.lo.u32 {rest}, {per_token}, {m};"));
    k.line(format!("setp.ge.u32 {past}, {gid}, {rest};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("div.u32 {token}, {gid}, {per_token};"));
    k.line(format!("mul.lo.u32 {rest}, {token}, {per_token};"));
    k.line(format!("sub.u32 {rest}, {gid}, {rest};"));
    k.line(format!("div.u32 {head}, {rest}, {half};"));
    k.line(format!("mul.lo.u32 {i}, {head}, {half};"));
    k.line(format!("sub.u32 {i}, {rest}, {i};"));
    let (a, b) = (rd(&mut k), rd(&mut k));
    k.line(format!("mad.wide.u32 {a}, {token}, 4, {positions};"));
    k.line(format!("ld.global.u32 {pos}, [{a}];"));
    k.line(format!("mad.lo.u32 {tab}, {pos}, {half}, {i};"));
    let (c, s, lo, hi) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k));
    k.line(format!("mad.wide.u32 {a}, {tab}, 4, {cos};"));
    k.line(format!("ld.global.f32 {c}, [{a}];"));
    k.line(format!("mad.wide.u32 {a}, {tab}, 4, {sin};"));
    k.line(format!("ld.global.f32 {s}, [{a}];"));
    // x offset (elements) = (token * heads + head) * head_dim + i (rotate-half) or + 2i (interleaved)
    k.line(format!("mad.lo.u32 {base}, {token}, {heads}, {head};"));
    if interleaved {
        k.line(format!("shl.b32 {tab}, {i}, 1;"));
        k.line(format!("mad.lo.u32 {base}, {base}, {head_dim}, {tab};"));
    } else {
        k.line(format!("mad.lo.u32 {base}, {base}, {head_dim}, {i};"));
    }
    k.line(format!("mad.wide.u32 {a}, {base}, 4, {x};"));
    if interleaved {
        k.line(format!("add.u64 {b}, {a}, 4;"));
    } else {
        k.line(format!("mul.wide.u32 {b}, {half}, 4;"));
        k.line(format!("add.u64 {b}, {a}, {b};"));
    }
    k.line(format!("ld.global.f32 {lo}, [{a}];"));
    k.line(format!("ld.global.f32 {hi}, [{b}];"));
    let (o_lo, o_hi) = emit_rotate(&mut k, lo, hi, c, s);
    k.line(format!("st.global.f32 [{a}], {o_lo};"));
    k.line(format!("st.global.f32 [{b}], {o_hi};"));
    k.line("ret;");
    k.finish()
}

/// Emits the rotation of the pair `(lo, hi)` by `(c, s)`: `(lo c - hi s, lo s + hi c)`, each product a `mul.rn`.
fn emit_rotate(k: &mut KernelBuilder, lo: Reg, hi: Reg, c: Reg, s: Reg) -> (Reg, Reg) {
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (t0, t1, o_lo, o_hi) = (f(k), f(k), f(k), f(k));
    k.line(format!("mul.rn.f32 {t0}, {lo}, {c};"));
    k.line(format!("mul.rn.f32 {t1}, {hi}, {s};"));
    k.line(format!("sub.rn.f32 {o_lo}, {t0}, {t1};"));
    k.line(format!("mul.rn.f32 {t0}, {lo}, {s};"));
    k.line(format!("mul.rn.f32 {t1}, {hi}, {c};"));
    k.line(format!("add.rn.f32 {o_hi}, {t0}, {t1};"));
    (o_lo, o_hi)
}

/// The launch for `m` tokens of `heads` heads with `half` rotated pairs.
#[must_use]
pub fn launch_config(m: u32, heads: u32, half: u32) -> Option<LaunchConfig> {
    let threads = u64::from(m) * u64::from(heads) * u64::from(half);
    (threads > 0 && threads <= u64::from(u32::MAX)).then(|| LaunchConfig {
        grid: [
            u32::try_from(threads.div_ceil(256)).unwrap_or(u32::MAX),
            1,
            1,
        ],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The cosine and sine table for positions `0..positions`: `base^(-2i/rotary_dim)` times the position, in `f64`,
/// rounded to `f32`. `[position][i]`, `i < rotary_dim / 2`.
#[must_use]
pub fn rotary_table(base: f32, rotary_dim: usize, positions: usize) -> (Vec<f32>, Vec<f32>) {
    let half = rotary_dim / 2;
    let mut cos = Vec::with_capacity(positions * half);
    let mut sin = Vec::with_capacity(positions * half);
    for p in 0..positions {
        for i in 0..half {
            let frequency = f64::from(base).powf(-2.0 * i as f64 / rotary_dim as f64);
            let (s, c) = (p as f64 * frequency).sin_cos();
            cos.push(c as f32);
            sin.push(s as f32);
        }
    }
    (cos, sin)
}

/// The CPU reference for one head (`head.len() >= 2 * half`): the kernel's operations in `f32`.
pub fn rotary_reference(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    for i in 0..half {
        let (lo, hi) = (head[i], head[i + half]);
        head[i] = lo * cos[i] - hi * sin[i];
        head[i + half] = lo * sin[i] + hi * cos[i];
    }
}

/// The CPU reference of the interleaved pairing for one head (`head.len() >= 2 * half`).
pub fn rotary_interleaved_reference(head: &mut [f32], cos: &[f32], sin: &[f32]) {
    for i in 0..cos.len() {
        let (lo, hi) = (head[2 * i], head[2 * i + 1]);
        head[2 * i] = lo * cos[i] - hi * sin[i];
        head[2 * i + 1] = lo * sin[i] + hi * cos[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_and_the_table_starts_at_identity() {
        rotary_f32(Target::Sm121a).unwrap();
        rotary_interleaved_f32(Target::Sm86).unwrap();
        let (cos, sin) = rotary_table(10_000.0, 8, 3);
        assert_eq!(&cos[..4], &[1.0; 4]);
        assert_eq!(&sin[..4], &[0.0; 4]);
        assert!(launch_config(0, 4, 2).is_none());
    }

    #[test]
    fn a_rotation_keeps_the_pair_norm() {
        let (cos, sin) = rotary_table(10_000.0, 4, 50);
        let mut head = [3.0f32, 4.0, 5.0, 12.0, 7.0];
        rotary_reference(&mut head, &cos[49 * 2..50 * 2], &sin[49 * 2..50 * 2]);
        assert!((head[0].hypot(head[2]) - 3f32.hypot(5.0)).abs() < 1e-5);
        assert_eq!(head[4], 7.0);
    }
}
