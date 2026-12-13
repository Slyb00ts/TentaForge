// =============================================================================
// File: vits_kernels.rs
// Description: The kernels of a Piper VITS voice on NVIDIA (TF-P02-082, ADR-0013 amendment of 2026-11-01): the 1-D
//              convolutions (register-tiled and grouped, with a leaky ReLU on the input and a residual on the output),
//              the transposed convolution, the channel LayerNorm, the elementwise steps, the windowed relative-position
//              attention, the inverse rational-quadratic spline and the prior's expansion to frames. Every tensor is
//              `f32`, `[channels][time]` row-major.
// Example: vits_conv1d_tiled_f32(Target::Sm121a)?
// =============================================================================

//! **Arithmetic.** A convolution output is `bias + sum over (ci ascending, k ascending) of w * x` by fused multiply-adds
//! starting from zero, a tap outside the input adding `w * 0`; the tiled and the grouped kernels add in that one order, so
//! they answer the same bits and [`conv1d_reference`] repeats them on the CPU exactly. The leaky ReLU applied on the
//! input (`x >= 0 ? x : x * slope`) and the residual added after the bias are the separate steps' own roundings, so a
//! fused convolution answers the unfused chain's bits. The transposed convolution sums `k` ascending, then `ci`
//! ascending ([`conv_t1d_reference`]). LayerNorm, the elementwise steps without a transcendental, the embedding, the flip
//! and the GELU (Abramowitz and Stegun 7.1.28, polynomial and reciprocal only) are IEEE operations the CPU repeats bit
//! for bit. `exp`, `log` and `tanh` use the multifunction unit (`ex2.approx`, `lg2.approx`, a few ulp): the attention,
//! the gate, the spline, `tanh` and the expansion are held to their references by a tolerance, not to their bits.

use crate::emitter::kernels::whisper_kernels::emit_gelu;
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Output channels one block of the tiled convolution computes (four warps of four channels).
pub const VITS_CONV_TILE_CHANNELS: u32 = 16;
/// Time steps one block of the tiled convolution computes (a warp's 32 lanes times four).
pub const VITS_CONV_TILE_STEPS: u32 = 128;
/// The longest token sequence the attention kernel holds scores for.
pub const VITS_MAX_TOKENS: u32 = 1024;

/// `unary` operation codes.
pub const VITS_RELU: u32 = 0;
pub const VITS_GELU: u32 = 1;
pub const VITS_LEAKY: u32 = 2;
pub const VITS_TANH: u32 = 3;
pub const VITS_SCALE: u32 = 4;
pub const VITS_COPY: u32 = 5;
pub const VITS_AFFINE: u32 = 6;
pub const VITS_DIVIDE: u32 = 7;

/// `log2(e)` and `ln(2)` as the PTX immediates the transcendentals use.
const LOG2_E: &str = "0f3FB8AA3B";
const LN_2: &str = "0f3F317218";

fn imm(value: f32) -> String {
    format!("0f{:08X}", value.to_bits())
}

fn r32(k: &mut KernelBuilder) -> Reg {
    k.reg(RegClass::B32)
}
fn r64(k: &mut KernelBuilder) -> Reg {
    k.reg(RegClass::B64)
}
fn rf(k: &mut KernelBuilder) -> Reg {
    k.reg(RegClass::F32)
}
fn rp(k: &mut KernelBuilder) -> Reg {
    k.reg(RegClass::Pred)
}

/// `dst = exp(src)` by `ex2.approx` of `src * log2 e`.
fn emit_exp(k: &mut KernelBuilder, dst: Reg, src: Reg) {
    k.line(format!("mul.rn.f32 {dst}, {src}, {LOG2_E};"));
    k.line(format!("ex2.approx.ftz.f32 {dst}, {dst};"));
}

/// `dst = ln(src)` by `lg2.approx` times `ln 2`.
fn emit_log(k: &mut KernelBuilder, dst: Reg, src: Reg) {
    k.line(format!("lg2.approx.ftz.f32 {dst}, {src};"));
    k.line(format!("mul.rn.f32 {dst}, {dst}, {LN_2};"));
}

/// `dst = tanh(src)`: `sign(x) (1 - 2 / (exp(2 |x|) + 1))`, the exponent clamped so it stays finite; a NaN answers
/// itself (the clamp's `min` answers the number beside it).
fn emit_tanh(k: &mut KernelBuilder, dst: Reg, src: Reg) {
    let (a, e, nan) = (rf(k), rf(k), rp(k));
    k.line(format!("testp.notanumber.f32 {nan}, {src};"));
    k.line(format!("abs.f32 {a}, {src};"));
    k.line(format!("mul.rn.f32 {a}, {a}, 0f40000000;"));
    k.line(format!("min.f32 {a}, {a}, 0f42B00000;"));
    emit_exp(k, e, a);
    k.line(format!("add.rn.f32 {e}, {e}, 0f3F800000;"));
    k.line(format!("div.rn.f32 {e}, 0f40000000, {e};"));
    k.line(format!("sub.rn.f32 {e}, 0f3F800000, {e};"));
    k.line(format!("copysign.f32 {dst}, {src}, {e};"));
    k.line(format!("@{nan} mov.b32 {dst}, {src};"));
}

/// `dst = 1 / (1 + exp(-src))`; a NaN answers itself (the clamp's `min` answers the number beside it).
fn emit_sigmoid(k: &mut KernelBuilder, dst: Reg, src: Reg) {
    let (n, nan) = (rf(k), rp(k));
    k.line(format!("testp.notanumber.f32 {nan}, {src};"));
    k.line(format!("neg.f32 {n}, {src};"));
    k.line(format!("min.f32 {n}, {n}, 0f42B00000;"));
    emit_exp(k, dst, n);
    k.line(format!("add.rn.f32 {dst}, {dst}, 0f3F800000;"));
    k.line(format!("rcp.rn.f32 {dst}, {dst};"));
    k.line(format!("@{nan} mov.b32 {dst}, {src};"));
}

/// `x >= 0 ? x : x * slope` in place.
fn emit_leaky(k: &mut KernelBuilder, x: Reg, slope: Reg) {
    let (scaled, negative) = (rf(k), rp(k));
    k.line(format!("mul.rn.f32 {scaled}, {x}, {slope};"));
    k.line(format!("setp.lt.f32 {negative}, {x}, 0f00000000;"));
    k.line(format!("selp.f32 {x}, {scaled}, {x}, {negative};"));
}

/// The global index of a thread of a 256-thread block; `ret` at or past `n`.
fn index_256(k: &mut KernelBuilder, n: Reg) -> Reg {
    let (tid, idx, past) = (r32(k), r32(k), rp(k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, 256, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {n};"));
    k.line(format!("@{past} ret;"));
    idx
}

/// `base + 4 * index` in a new 64-bit register.
fn at(k: &mut KernelBuilder, base: Reg, index: Reg) -> Reg {
    let a = r64(k);
    k.line(format!("mad.wide.u32 {a}, {index}, 4, {base};"));
    a
}

/// The flag bits of the convolutions' `flags` word.
pub const VITS_CONV_BIAS: u32 = 1;
pub const VITS_CONV_RESIDUAL: u32 = 2;

/// Builds `vits_conv1d_tiled_f32`, a convolution of one group: `y[co][t] = (bias[co] + sum_{ci, k} w[co][ci][k] *
/// leaky(x[ci][t + k dil - pad])) + residual[co][t]`. Parameters `x, w, bias, residual, y` (a pointer not named by
/// `flags` is not read), `cin, cout, tin, tout, kernel, dilation, pad, flags` and the input's `slope` (`1.0`: none). Block
/// `(128, 1, 1)`: warp `w` computes channels `16 blockIdx.y + 4w ..+4`, lane `l` steps `128 blockIdx.x + l + 32j`; grid
/// [`conv_tiled_launch_config`].
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn vits_conv1d_tiled_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vits_conv1d_tiled_f32")?;
    k.exact_block([128, 1, 1])?;
    for name in ["x", "w", "bias", "residual", "y"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in [
        "cin", "cout", "tin", "tout", "kernel", "dilation", "pad", "flags",
    ] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("slope", ArgKind::F32)?;
    let (x, w, bias, residual, y) = (
        k.ld_param("x")?,
        k.ld_param("w")?,
        k.ld_param("bias")?,
        k.ld_param("residual")?,
        k.ld_param("y")?,
    );
    let (cin, cout, tin, tout, kernel, dilation, pad, flags) = (
        k.ld_param("cin")?,
        k.ld_param("cout")?,
        k.ld_param("tin")?,
        k.ld_param("tout")?,
        k.ld_param("kernel")?,
        k.ld_param("dilation")?,
        k.ld_param("pad")?,
        k.ld_param("flags")?,
    );
    let slope = k.ld_param("slope")?;
    let (tid, lane, warp, co0, tbase, last) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    k.line(format!("mov.u32 {co0}, %ctaid.y;"));
    k.line(format!("shl.b32 {co0}, {co0}, 4;"));
    k.line(format!("mad.lo.u32 {co0}, {warp}, 4, {co0};"));
    k.line(format!("mov.u32 {tbase}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {tbase}, {tbase}, 128, {lane};"));
    k.line(format!("sub.u32 {last}, {cout}, 1;"));
    let ts: Vec<Reg> = (0..4).map(|_| r32(&mut k)).collect();
    for (j, t) in ts.iter().enumerate() {
        k.line(format!("add.u32 {t}, {tbase}, {};", 32 * j));
    }
    // the weight rows of the four channels (a channel past the last reads the last one's, and stores nothing)
    let row_len = r32(&mut k);
    k.line(format!("mul.lo.u32 {row_len}, {cin}, {kernel};"));
    let wps: Vec<Reg> = (0..4).map(|_| r64(&mut k)).collect();
    let co = r32(&mut k);
    for (c, wp) in wps.iter().enumerate() {
        k.line(format!("add.u32 {co}, {co0}, {c};"));
        k.line(format!("min.u32 {co}, {co}, {last};"));
        k.line(format!("mul.lo.u32 {co}, {co}, {row_len};"));
        k.line(format!("mad.wide.u32 {wp}, {co}, 4, {w};"));
    }
    let acc: Vec<Vec<Reg>> = (0..4)
        .map(|_| (0..4).map(|_| rf(&mut k)).collect())
        .collect();
    for row in &acc {
        for a in row {
            k.line(format!("mov.b32 {a}, 0f00000000;"));
        }
    }
    let (ci, kk, off, xrow, done) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r64(&mut k),
        rp(&mut k),
    );
    let xs: Vec<Reg> = (0..4).map(|_| rf(&mut k)).collect();
    let ws: Vec<Reg> = (0..4).map(|_| rf(&mut k)).collect();
    let pos = r32(&mut k);
    let inside = rp(&mut k);
    let addr = r64(&mut k);
    let row_bytes = r32(&mut k);
    k.line(format!("mov.u32 {ci}, 0;"));
    k.line(format!("mov.u64 {xrow}, {x};"));
    k.line(format!("shl.b32 {row_bytes}, {tin}, 2;"));
    k.label("ci_loop")?;
    k.line(format!("setp.ge.u32 {done}, {ci}, {cin};"));
    k.line(format!("@{done} bra ci_done;"));
    k.line(format!("mov.u32 {kk}, 0;"));
    k.line(format!("neg.s32 {off}, {pad};"));
    k.label("k_loop")?;
    k.line(format!("setp.ge.u32 {done}, {kk}, {kernel};"));
    k.line(format!("@{done} bra k_done;"));
    for (t, xv) in ts.iter().zip(&xs) {
        k.line(format!("add.u32 {pos}, {t}, {off};"));
        k.line(format!("setp.lt.u32 {inside}, {pos}, {tin};"));
        k.line(format!("mov.b32 {xv}, 0f00000000;"));
        k.line(format!("mad.wide.u32 {addr}, {pos}, 4, {xrow};"));
        k.line(format!("@{inside} ld.global.f32 {xv}, [{addr}];"));
        emit_leaky(&mut k, *xv, slope);
    }
    for (wp, wv) in wps.iter().zip(&ws) {
        k.line(format!("ld.global.nc.f32 {wv}, [{wp}];"));
        k.line(format!("add.u64 {wp}, {wp}, 4;"));
    }
    for (row, wv) in acc.iter().zip(&ws) {
        for (a, xv) in row.iter().zip(&xs) {
            k.line(format!("fma.rn.f32 {a}, {wv}, {xv}, {a};"));
        }
    }
    k.line(format!("add.u32 {off}, {off}, {dilation};"));
    k.line(format!("add.u32 {kk}, {kk}, 1;"));
    k.line("bra k_loop;");
    k.label("k_done")?;
    k.line(format!("cvt.u64.u32 {addr}, {row_bytes};"));
    k.line(format!("add.u64 {xrow}, {xrow}, {addr};"));
    k.line(format!("add.u32 {ci}, {ci}, 1;"));
    k.line("bra ci_loop;");
    k.label("ci_done")?;
    // bias, residual and the stores
    let (has_bias, has_res, flag, store) = (rp(&mut k), rp(&mut k), r32(&mut k), rp(&mut k));
    k.line(format!("and.b32 {flag}, {flags}, {VITS_CONV_BIAS};"));
    k.line(format!("setp.ne.u32 {has_bias}, {flag}, 0;"));
    k.line(format!("and.b32 {flag}, {flags}, {VITS_CONV_RESIDUAL};"));
    k.line(format!("setp.ne.u32 {has_res}, {flag}, 0;"));
    let (b, rv, index, ok) = (rf(&mut k), rf(&mut k), r32(&mut k), rp(&mut k));
    for (c, row) in acc.iter().enumerate() {
        k.line(format!("add.u32 {co}, {co0}, {c};"));
        k.line(format!("setp.lt.u32 {ok}, {co}, {cout};"));
        k.line(format!("min.u32 {index}, {co}, {last};"));
        k.line(format!("mad.wide.u32 {addr}, {index}, 4, {bias};"));
        k.line(format!("mov.b32 {b}, 0f00000000;"));
        k.line(format!("@{has_bias} ld.global.nc.f32 {b}, [{addr}];"));
        for (a, t) in row.iter().zip(&ts) {
            k.line(format!("@{has_bias} add.rn.f32 {a}, {a}, {b};"));
            k.line(format!("setp.lt.and.u32 {store}, {t}, {tout}, {ok};"));
            k.line(format!("mad.lo.u32 {index}, {co}, {tout}, {t};"));
            k.line(format!("mad.wide.u32 {addr}, {index}, 4, {residual};"));
            k.line(format!("mov.b32 {rv}, 0f00000000;"));
            k.line(format!("@{has_res} ld.global.f32 {rv}, [{addr}];"));
            k.line(format!("@{has_res} add.rn.f32 {a}, {a}, {rv};"));
            k.line(format!("mad.wide.u32 {addr}, {index}, 4, {y};"));
            k.line(format!("@{store} st.global.f32 [{addr}], {a};"));
        }
    }
    k.line("ret;");
    k.finish()
}

/// The grid of the tiled convolution for `cout` channels and `tout` steps.
#[must_use]
pub fn conv_tiled_launch_config(cout: u32, tout: u32) -> Option<LaunchConfig> {
    (cout > 0 && tout > 0).then_some(LaunchConfig {
        grid: [
            tout.div_ceil(VITS_CONV_TILE_STEPS),
            cout.div_ceil(VITS_CONV_TILE_CHANNELS),
            1,
        ],
        block: [128, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Builds `vits_conv1d_grouped_f32`: the convolution of [`vits_conv1d_tiled_f32`] over `groups` groups, one output a
/// thread. Parameters `x, w, bias, residual, y`, `cin, cout, tin, tout, kernel, dilation, pad, flags, groups`, `slope`.
/// Block 256, grid `(ceil(tout / 256), cout, 1)`.
///
/// # Errors
/// Only a builder error.
pub fn vits_conv1d_grouped_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vits_conv1d_grouped_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["x", "w", "bias", "residual", "y"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in [
        "cin", "cout", "tin", "tout", "kernel", "dilation", "pad", "flags", "groups",
    ] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("slope", ArgKind::F32)?;
    let (x, w, bias, residual, y) = (
        k.ld_param("x")?,
        k.ld_param("w")?,
        k.ld_param("bias")?,
        k.ld_param("residual")?,
        k.ld_param("y")?,
    );
    let (cin, cout, tin, tout, kernel, dilation, pad, flags, groups) = (
        k.ld_param("cin")?,
        k.ld_param("cout")?,
        k.ld_param("tin")?,
        k.ld_param("tout")?,
        k.ld_param("kernel")?,
        k.ld_param("dilation")?,
        k.ld_param("pad")?,
        k.ld_param("flags")?,
        k.ld_param("groups")?,
    );
    let slope = k.ld_param("slope")?;
    let t = index_256(&mut k, tout);
    let (co, per_in, per_out, first, ci, kk, off, pos) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    let (wp, xrow, addr) = (r64(&mut k), r64(&mut k), r64(&mut k));
    let (acc, xv, wv) = (rf(&mut k), rf(&mut k), rf(&mut k));
    let (done, inside) = (rp(&mut k), rp(&mut k));
    k.line(format!("mov.u32 {co}, %ctaid.y;"));
    k.line(format!("div.u32 {per_in}, {cin}, {groups};"));
    k.line(format!("div.u32 {per_out}, {cout}, {groups};"));
    k.line(format!("div.u32 {first}, {co}, {per_out};"));
    k.line(format!("mul.lo.u32 {first}, {first}, {per_in};"));
    // the weight row of `co`: per_in * kernel taps
    k.line(format!("mul.lo.u32 {pos}, {per_in}, {kernel};"));
    k.line(format!("mul.lo.u32 {pos}, {pos}, {co};"));
    k.line(format!("mad.wide.u32 {wp}, {pos}, 4, {w};"));
    k.line(format!("mul.lo.u32 {pos}, {first}, {tin};"));
    k.line(format!("mad.wide.u32 {xrow}, {pos}, 4, {x};"));
    k.line(format!("mov.b32 {acc}, 0f00000000;"));
    k.line(format!("mov.u32 {ci}, 0;"));
    k.label("ci_loop")?;
    k.line(format!("setp.ge.u32 {done}, {ci}, {per_in};"));
    k.line(format!("@{done} bra ci_done;"));
    k.line(format!("mov.u32 {kk}, 0;"));
    k.line(format!("neg.s32 {off}, {pad};"));
    k.label("k_loop")?;
    k.line(format!("setp.ge.u32 {done}, {kk}, {kernel};"));
    k.line(format!("@{done} bra k_done;"));
    k.line(format!("add.u32 {pos}, {t}, {off};"));
    k.line(format!("setp.lt.u32 {inside}, {pos}, {tin};"));
    k.line(format!("mov.b32 {xv}, 0f00000000;"));
    k.line(format!("mad.wide.u32 {addr}, {pos}, 4, {xrow};"));
    k.line(format!("@{inside} ld.global.f32 {xv}, [{addr}];"));
    emit_leaky(&mut k, xv, slope);
    k.line(format!("ld.global.nc.f32 {wv}, [{wp}];"));
    k.line(format!("add.u64 {wp}, {wp}, 4;"));
    k.line(format!("fma.rn.f32 {acc}, {wv}, {xv}, {acc};"));
    k.line(format!("add.u32 {off}, {off}, {dilation};"));
    k.line(format!("add.u32 {kk}, {kk}, 1;"));
    k.line("bra k_loop;");
    k.label("k_done")?;
    k.line(format!("mul.wide.u32 {addr}, {tin}, 4;"));
    k.line(format!("add.u64 {xrow}, {xrow}, {addr};"));
    k.line(format!("add.u32 {ci}, {ci}, 1;"));
    k.line("bra ci_loop;");
    k.label("ci_done")?;
    let (flag, has) = (r32(&mut k), rp(&mut k));
    k.line(format!("and.b32 {flag}, {flags}, {VITS_CONV_BIAS};"));
    k.line(format!("setp.ne.u32 {has}, {flag}, 0;"));
    k.line(format!("mad.wide.u32 {addr}, {co}, 4, {bias};"));
    k.line(format!("@{has} ld.global.nc.f32 {xv}, [{addr}];"));
    k.line(format!("@{has} add.rn.f32 {acc}, {acc}, {xv};"));
    k.line(format!("mad.lo.u32 {pos}, {co}, {tout}, {t};"));
    k.line(format!("and.b32 {flag}, {flags}, {VITS_CONV_RESIDUAL};"));
    k.line(format!("setp.ne.u32 {has}, {flag}, 0;"));
    k.line(format!("mad.wide.u32 {addr}, {pos}, 4, {residual};"));
    k.line(format!("@{has} ld.global.f32 {xv}, [{addr}];"));
    k.line(format!("@{has} add.rn.f32 {acc}, {acc}, {xv};"));
    k.line(format!("mad.wide.u32 {addr}, {pos}, 4, {y};"));
    k.line(format!("st.global.f32 [{addr}], {acc};"));
    k.line("ret;");
    k.finish()
}

/// Builds `vits_conv_t1d_tiled_f32`, a transposed convolution by phases: `y[co][to]` is `bias[co]` plus the sum of
/// `w[ci][co][k] leaky(x[ci][(to + pad - k) / stride])` over the taps `k` of the output's phase (`k` congruent to `to +
/// pad` modulo the stride) in ascending order, and `ci` ascending within each; an input step outside `0..tin` adds `w
/// 0`. Block `z` is the phase `r`; lane `l` of warp `w` takes the quotients `128 blockIdx.x + l + 32j` (the outputs
/// `q stride + r - pad`) for the four channels from `16 blockIdx.y + 4w`, so a weight is one value for the warp and an
/// input row is read coalesced. Parameters `x, w, bias, y`, `cin, cout, tin, tout, kernel, stride, pad, flags` (bit 0:
/// a bias), `slope`; grid [`conv_t_launch_config`].
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn vits_conv_t1d_tiled_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vits_conv_t1d_tiled_f32")?;
    k.exact_block([128, 1, 1])?;
    for name in ["x", "w", "bias", "y"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in [
        "cin", "cout", "tin", "tout", "kernel", "stride", "pad", "flags",
    ] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("slope", ArgKind::F32)?;
    let (x, w, bias, y) = (
        k.ld_param("x")?,
        k.ld_param("w")?,
        k.ld_param("bias")?,
        k.ld_param("y")?,
    );
    let (cin, cout, tin, tout, kernel, stride, pad, flags) = (
        k.ld_param("cin")?,
        k.ld_param("cout")?,
        k.ld_param("tin")?,
        k.ld_param("tout")?,
        k.ld_param("kernel")?,
        k.ld_param("stride")?,
        k.ld_param("pad")?,
        k.ld_param("flags")?,
    );
    let slope = k.ld_param("slope")?;
    let (tid, lane, warp, co0, qbase, last, phase, co) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    k.line(format!("mov.u32 {co0}, %ctaid.y;"));
    k.line(format!("shl.b32 {co0}, {co0}, 4;"));
    k.line(format!("mad.lo.u32 {co0}, {warp}, 4, {co0};"));
    k.line(format!("mov.u32 {qbase}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {qbase}, {qbase}, 128, {lane};"));
    k.line(format!("mov.u32 {phase}, %ctaid.z;"));
    k.line(format!("sub.u32 {last}, {cout}, 1;"));
    let qs: Vec<Reg> = (0..4).map(|_| r32(&mut k)).collect();
    for (j, q) in qs.iter().enumerate() {
        k.line(format!("add.u32 {q}, {qbase}, {};", 32 * j));
    }
    // w[0][co][phase] of the four channels; a step of cout * kernel floats a ci, of stride floats a tap
    let wbase: Vec<Reg> = (0..4).map(|_| r64(&mut k)).collect();
    for (c, wb) in wbase.iter().enumerate() {
        k.line(format!("add.u32 {co}, {co0}, {c};"));
        k.line(format!("min.u32 {co}, {co}, {last};"));
        k.line(format!("mad.lo.u32 {co}, {co}, {kernel}, {phase};"));
        k.line(format!("mad.wide.u32 {wb}, {co}, 4, {w};"));
    }
    let (wstep, xstep, tap_bytes) = (r64(&mut k), r64(&mut k), r64(&mut k));
    let scratch = r32(&mut k);
    k.line(format!("mul.lo.u32 {scratch}, {cout}, {kernel};"));
    k.line(format!("mul.wide.u32 {wstep}, {scratch}, 4;"));
    k.line(format!("mul.wide.u32 {xstep}, {tin}, 4;"));
    k.line(format!("mul.wide.u32 {tap_bytes}, {stride}, 4;"));
    let acc: Vec<Vec<Reg>> = (0..4)
        .map(|_| (0..4).map(|_| rf(&mut k)).collect())
        .collect();
    for row in &acc {
        for a in row {
            k.line(format!("mov.b32 {a}, 0f00000000;"));
        }
    }
    let (m, kk, ci, done) = (r32(&mut k), r32(&mut k), r32(&mut k), rp(&mut k));
    let tis: Vec<Reg> = (0..4).map(|_| r32(&mut k)).collect();
    let inside: Vec<Reg> = (0..4).map(|_| rp(&mut k)).collect();
    let xas: Vec<Reg> = (0..4).map(|_| r64(&mut k)).collect();
    let wps: Vec<Reg> = (0..4).map(|_| r64(&mut k)).collect();
    let xs: Vec<Reg> = (0..4).map(|_| rf(&mut k)).collect();
    let ws: Vec<Reg> = (0..4).map(|_| rf(&mut k)).collect();
    k.line(format!("mov.u32 {m}, 0;"));
    k.line(format!("mov.u32 {kk}, {phase};"));
    k.label("m_loop")?;
    k.line(format!("setp.ge.u32 {done}, {kk}, {kernel};"));
    k.line(format!("@{done} bra m_done;"));
    for (((q, ti), p), xa) in qs.iter().zip(&tis).zip(&inside).zip(&xas) {
        k.line(format!("sub.u32 {ti}, {q}, {m};"));
        k.line(format!("setp.lt.u32 {p}, {ti}, {tin};"));
        k.line(format!("mad.wide.u32 {xa}, {ti}, 4, {x};"));
    }
    for (wb, wp) in wbase.iter().zip(&wps) {
        k.line(format!("mov.u64 {wp}, {wb};"));
    }
    k.line(format!("mov.u32 {ci}, 0;"));
    k.label("ci_loop")?;
    k.line(format!("setp.ge.u32 {done}, {ci}, {cin};"));
    k.line(format!("@{done} bra ci_done;"));
    for ((xa, p), xv) in xas.iter().zip(&inside).zip(&xs) {
        k.line(format!("mov.b32 {xv}, 0f00000000;"));
        k.line(format!("@{p} ld.global.f32 {xv}, [{xa}];"));
        emit_leaky(&mut k, *xv, slope);
        k.line(format!("add.u64 {xa}, {xa}, {xstep};"));
    }
    for (wp, wv) in wps.iter().zip(&ws) {
        k.line(format!("ld.global.nc.f32 {wv}, [{wp}];"));
        k.line(format!("add.u64 {wp}, {wp}, {wstep};"));
    }
    for (row, wv) in acc.iter().zip(&ws) {
        for (a, xv) in row.iter().zip(&xs) {
            k.line(format!("fma.rn.f32 {a}, {wv}, {xv}, {a};"));
        }
    }
    k.line(format!("add.u32 {ci}, {ci}, 1;"));
    k.line("bra ci_loop;");
    k.label("ci_done")?;
    for wb in &wbase {
        k.line(format!("add.u64 {wb}, {wb}, {tap_bytes};"));
    }
    k.line(format!("add.u32 {m}, {m}, 1;"));
    k.line(format!("add.u32 {kk}, {kk}, {stride};"));
    k.line("bra m_loop;");
    k.label("m_done")?;
    // bias and the stores: to = q stride + phase - pad, kept when 0 <= to < tout
    let (has_bias, flag, ok, store) = (rp(&mut k), r32(&mut k), rp(&mut k), rp(&mut k));
    k.line(format!("and.b32 {flag}, {flags}, {VITS_CONV_BIAS};"));
    k.line(format!("setp.ne.u32 {has_bias}, {flag}, 0;"));
    let (b, index, to, addr) = (rf(&mut k), r32(&mut k), r32(&mut k), r64(&mut k));
    let low = rp(&mut k);
    for (c, row) in acc.iter().enumerate() {
        k.line(format!("add.u32 {co}, {co0}, {c};"));
        k.line(format!("setp.lt.u32 {ok}, {co}, {cout};"));
        k.line(format!("min.u32 {index}, {co}, {last};"));
        k.line(format!("mad.wide.u32 {addr}, {index}, 4, {bias};"));
        k.line(format!("mov.b32 {b}, 0f00000000;"));
        k.line(format!("@{has_bias} ld.global.nc.f32 {b}, [{addr}];"));
        for (a, q) in row.iter().zip(&qs) {
            k.line(format!("@{has_bias} add.rn.f32 {a}, {a}, {b};"));
            k.line(format!("mad.lo.u32 {to}, {q}, {stride}, {phase};"));
            k.line(format!("setp.ge.u32 {low}, {to}, {pad};"));
            k.line(format!("sub.u32 {to}, {to}, {pad};"));
            k.line(format!("setp.lt.and.u32 {store}, {to}, {tout}, {ok};"));
            k.line(format!("and.pred {store}, {store}, {low};"));
            k.line(format!("mad.lo.u32 {index}, {co}, {tout}, {to};"));
            k.line(format!("mad.wide.u32 {addr}, {index}, 4, {y};"));
            k.line(format!("@{store} st.global.f32 [{addr}], {a};"));
        }
    }
    k.line("ret;");
    k.finish()
}

/// The grid of the transposed convolution for `cout` channels, `tout` steps, `stride` and `pad`: one block row a phase.
#[must_use]
pub fn conv_t_launch_config(cout: u32, tout: u32, stride: u32, pad: u32) -> Option<LaunchConfig> {
    let quotients = (tout.checked_add(pad)?.checked_sub(1)? / stride.max(1)).checked_add(1)?;
    (cout > 0 && tout > 0 && stride > 0).then_some(LaunchConfig {
        grid: [
            quotients.div_ceil(VITS_CONV_TILE_STEPS),
            cout.div_ceil(VITS_CONV_TILE_CHANNELS),
            stride,
        ],
        block: [128, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The grid of the grouped convolution.
#[must_use]
pub fn per_channel_launch_config(cout: u32, tout: u32) -> Option<LaunchConfig> {
    (cout > 0 && tout > 0).then_some(LaunchConfig {
        grid: [tout.div_ceil(256), cout, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Builds `vits_layer_norm_f32`: over the channels of every step, `y[c][t] = ((x[c][t] - mean) * inv) * gamma[c] +
/// beta[c]` (`fma`), `mean = (sum_c x) / C`, `var = (sum_c fma(d, d, .)) / C`, `inv = 1 / sqrt(var + 1e-5)`, every sum
/// in ascending channel order. Parameters `x, gamma, beta, y`, `channels, time`; block 256, grid `(ceil(time / 256))`.
///
/// # Errors
/// Only a builder error.
pub fn vits_layer_norm_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vits_layer_norm_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["x", "gamma", "beta", "y"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["channels", "time"] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, gamma, beta, y) = (
        k.ld_param("x")?,
        k.ld_param("gamma")?,
        k.ld_param("beta")?,
        k.ld_param("y")?,
    );
    let (channels, time) = (k.ld_param("channels")?, k.ld_param("time")?);
    let t = index_256(&mut k, time);
    let (c, idx) = (r32(&mut k), r32(&mut k));
    let (xa, ga) = (r64(&mut k), r64(&mut k));
    let (sum, v, mean, inv, count, g, b) = (
        rf(&mut k),
        rf(&mut k),
        rf(&mut k),
        rf(&mut k),
        rf(&mut k),
        rf(&mut k),
        rf(&mut k),
    );
    let done = rp(&mut k);
    k.line(format!("cvt.rn.f32.u32 {count}, {channels};"));
    for (pass, label) in ["sum", "var", "out"].iter().enumerate() {
        k.line(format!("mov.b32 {sum}, 0f00000000;"));
        k.line(format!("mov.u32 {c}, 0;"));
        k.label(&format!("{label}_loop"))?;
        k.line(format!("setp.ge.u32 {done}, {c}, {channels};"));
        k.line(format!("@{done} bra {label}_done;"));
        k.line(format!("mad.lo.u32 {idx}, {c}, {time}, {t};"));
        k.line(format!("mad.wide.u32 {xa}, {idx}, 4, {x};"));
        k.line(format!("ld.global.f32 {v}, [{xa}];"));
        match pass {
            0 => {
                k.line(format!("add.rn.f32 {sum}, {sum}, {v};"));
            }
            1 => {
                k.line(format!("sub.rn.f32 {v}, {v}, {mean};"));
                k.line(format!("fma.rn.f32 {sum}, {v}, {v}, {sum};"));
            }
            _ => {
                k.line(format!("mad.wide.u32 {ga}, {c}, 4, {gamma};"));
                k.line(format!("ld.global.nc.f32 {g}, [{ga}];"));
                k.line(format!("mad.wide.u32 {ga}, {c}, 4, {beta};"));
                k.line(format!("ld.global.nc.f32 {b}, [{ga}];"));
                k.line(format!("sub.rn.f32 {v}, {v}, {mean};"));
                k.line(format!("mul.rn.f32 {v}, {v}, {inv};"));
                k.line(format!("fma.rn.f32 {v}, {v}, {g}, {b};"));
                k.line(format!("mad.wide.u32 {xa}, {idx}, 4, {y};"));
                k.line(format!("st.global.f32 [{xa}], {v};"));
            }
        }
        k.line(format!("add.u32 {c}, {c}, 1;"));
        k.line(format!("bra {label}_loop;"));
        k.label(&format!("{label}_done"))?;
        match pass {
            0 => {
                k.line(format!("div.rn.f32 {mean}, {sum}, {count};"));
            }
            1 => {
                k.line(format!("div.rn.f32 {inv}, {sum}, {count};"));
                k.line(format!("add.rn.f32 {inv}, {inv}, {};", imm(1.0e-5)));
                k.line(format!("sqrt.rn.f32 {inv}, {inv};"));
                k.line(format!("rcp.rn.f32 {inv}, {inv};"));
            }
            _ => {}
        }
    }
    k.line("ret;");
    k.finish()
}

/// Builds `vits_unary_f32`: `y[i] = op(x[i])` for `n` elements (in place when `x == y`); `op` one of the `VITS_*` codes,
/// `a` and `b` its constants (the leaky slope, the scale, the affine's `(x - a) * b`, the divisor). Block 256.
///
/// # Errors
/// Only a builder error.
pub fn vits_unary_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vits_unary_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["x", "y"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["n", "op"] {
        k.param(name, ArgKind::U32)?;
    }
    for name in ["a", "b"] {
        k.param(name, ArgKind::F32)?;
    }
    let (x, y, n, op) = (
        k.ld_param("x")?,
        k.ld_param("y")?,
        k.ld_param("n")?,
        k.ld_param("op")?,
    );
    let (a, b) = (k.ld_param("a")?, k.ld_param("b")?);
    let idx = index_256(&mut k, n);
    let (xa, ya) = (at(&mut k, x, idx), at(&mut k, y, idx));
    let (v, o) = (rf(&mut k), rf(&mut k));
    let is = rp(&mut k);
    k.line(format!("ld.global.f32 {v}, [{xa}];"));
    k.line(format!("mov.f32 {o}, {v};"));
    let cases: [(u32, &str); 7] = [
        (VITS_RELU, "relu"),
        (VITS_GELU, "gelu"),
        (VITS_LEAKY, "leaky"),
        (VITS_TANH, "tanh"),
        (VITS_SCALE, "scale"),
        (VITS_AFFINE, "affine"),
        (VITS_DIVIDE, "divide"),
    ];
    for (code, label) in cases {
        k.line(format!("setp.eq.u32 {is}, {op}, {code};"));
        k.line(format!("@{is} bra {label};"));
    }
    k.line("bra store;");
    k.label("relu")?;
    // a NaN answers itself: `max` answers the zero beside it
    k.line(format!("testp.notanumber.f32 {is}, {v};"));
    k.line(format!("max.f32 {o}, {v}, 0f00000000;"));
    k.line(format!("@{is} mov.b32 {o}, {v};"));
    k.line("bra store;");
    k.label("gelu")?;
    let t = [rf(&mut k), rf(&mut k), rf(&mut k), rf(&mut k)];
    let neg = rp(&mut k);
    emit_gelu(&mut k, v, o, t, neg);
    k.line("bra store;");
    k.label("leaky")?;
    emit_leaky(&mut k, o, a);
    k.line("bra store;");
    k.label("tanh")?;
    emit_tanh(&mut k, o, v);
    k.line("bra store;");
    k.label("scale")?;
    k.line(format!("mul.rn.f32 {o}, {v}, {a};"));
    k.line("bra store;");
    k.label("affine")?;
    k.line(format!("sub.rn.f32 {o}, {v}, {a};"));
    k.line(format!("mul.rn.f32 {o}, {o}, {b};"));
    k.line("bra store;");
    k.label("divide")?;
    k.line(format!("div.rn.f32 {o}, {v}, {a};"));
    k.label("store")?;
    k.line(format!("st.global.f32 [{ya}], {o};"));
    k.line("ret;");
    k.finish()
}

/// Builds `vits_binary_f32`: `y[i] = x[i] + z[i]` (`op` 0) or `x[i] - z[i]` (1) for `n` elements. Block 256.
///
/// # Errors
/// Only a builder error.
pub fn vits_binary_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vits_binary_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["x", "z", "y"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["n", "op"] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, z, y, n, op) = (
        k.ld_param("x")?,
        k.ld_param("z")?,
        k.ld_param("y")?,
        k.ld_param("n")?,
        k.ld_param("op")?,
    );
    let idx = index_256(&mut k, n);
    let (xa, za, ya) = (at(&mut k, x, idx), at(&mut k, z, idx), at(&mut k, y, idx));
    let (v, w, s, d) = (rf(&mut k), rf(&mut k), rf(&mut k), rf(&mut k));
    let sub = rp(&mut k);
    k.line(format!("ld.global.f32 {v}, [{xa}];"));
    k.line(format!("ld.global.f32 {w}, [{za}];"));
    k.line(format!("add.rn.f32 {s}, {v}, {w};"));
    k.line(format!("sub.rn.f32 {d}, {v}, {w};"));
    k.line(format!("setp.ne.u32 {sub}, {op}, 0;"));
    k.line(format!("selp.f32 {s}, {d}, {s}, {sub};"));
    k.line(format!("st.global.f32 [{ya}], {s};"));
    k.line("ret;");
    k.finish()
}

/// Builds `vits_embed_f32`: `y[c][t] = table[ids[t]][c] * scale` over `channels * time` elements. Parameters `table,
/// ids, y`, `channels, time`, `scale`. Block 256.
///
/// # Errors
/// Only a builder error.
pub fn vits_embed_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vits_embed_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["table", "ids", "y"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["channels", "time"] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("scale", ArgKind::F32)?;
    let (table, ids, y) = (k.ld_param("table")?, k.ld_param("ids")?, k.ld_param("y")?);
    let (channels, time, scale) = (
        k.ld_param("channels")?,
        k.ld_param("time")?,
        k.ld_param("scale")?,
    );
    let n = r32(&mut k);
    k.line(format!("mul.lo.u32 {n}, {channels}, {time};"));
    let idx = index_256(&mut k, n);
    let (c, t, id) = (r32(&mut k), r32(&mut k), r32(&mut k));
    let v = rf(&mut k);
    k.line(format!("div.u32 {c}, {idx}, {time};"));
    k.line(format!("mul.lo.u32 {t}, {c}, {time};"));
    k.line(format!("sub.u32 {t}, {idx}, {t};"));
    let ia = at(&mut k, ids, t);
    k.line(format!("ld.global.u32 {id}, [{ia}];"));
    k.line(format!("mad.lo.u32 {id}, {id}, {channels}, {c};"));
    let ta = at(&mut k, table, id);
    k.line(format!("ld.global.nc.f32 {v}, [{ta}];"));
    k.line(format!("mul.rn.f32 {v}, {v}, {scale};"));
    let ya = at(&mut k, y, idx);
    k.line(format!("st.global.f32 [{ya}], {v};"));
    k.line("ret;");
    k.finish()
}

/// Builds `vits_gate_f32`: `y[i] = tanh(x[i]) * sigmoid(x[n + i])` for the `n = channels * time` elements of the first
/// half. Parameters `x, y`, `n`. Block 256.
///
/// # Errors
/// Only a builder error.
pub fn vits_gate_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vits_gate_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["x", "y"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("n", ArgKind::U32)?;
    let (x, y, n) = (k.ld_param("x")?, k.ld_param("y")?, k.ld_param("n")?);
    let idx = index_256(&mut k, n);
    let other = r32(&mut k);
    k.line(format!("add.u32 {other}, {idx}, {n};"));
    let (xa, xb, ya) = (at(&mut k, x, idx), at(&mut k, x, other), at(&mut k, y, idx));
    let (a, b, ta, sb) = (rf(&mut k), rf(&mut k), rf(&mut k), rf(&mut k));
    k.line(format!("ld.global.f32 {a}, [{xa}];"));
    k.line(format!("ld.global.f32 {b}, [{xb}];"));
    emit_tanh(&mut k, ta, a);
    emit_sigmoid(&mut k, sb, b);
    k.line(format!("mul.rn.f32 {ta}, {ta}, {sb};"));
    k.line(format!("st.global.f32 [{ya}], {ta};"));
    k.line("ret;");
    k.finish()
}

/// Builds `vits_flip_f32`: `y[c][t] = x[rows - 1 - c][t]` over `rows * time` elements. Parameters `x, y`, `rows,
/// time`. Block 256.
///
/// # Errors
/// Only a builder error.
pub fn vits_flip_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vits_flip_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["x", "y"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["rows", "time"] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, y, rows, time) = (
        k.ld_param("x")?,
        k.ld_param("y")?,
        k.ld_param("rows")?,
        k.ld_param("time")?,
    );
    let n = r32(&mut k);
    k.line(format!("mul.lo.u32 {n}, {rows}, {time};"));
    let idx = index_256(&mut k, n);
    let (c, t, src) = (r32(&mut k), r32(&mut k), r32(&mut k));
    k.line(format!("div.u32 {c}, {idx}, {time};"));
    k.line(format!("mul.lo.u32 {t}, {c}, {time};"));
    k.line(format!("sub.u32 {t}, {idx}, {t};"));
    k.line(format!("sub.u32 {src}, {rows}, 1;"));
    k.line(format!("sub.u32 {src}, {src}, {c};"));
    k.line(format!("mad.lo.u32 {src}, {src}, {time}, {t};"));
    let (xa, ya) = (at(&mut k, x, src), at(&mut k, y, idx));
    let v = rf(&mut k);
    k.line(format!("ld.global.f32 {v}, [{xa}];"));
    k.line(format!("st.global.f32 [{ya}], {v};"));
    k.line("ret;");
    k.finish()
}

/// Builds `vits_attention_f32`: the windowed relative-position attention of one query position `i` (block x) of one head
/// (block y). `q, k, v, out` are `[heads * kc][time]`, `rel_k, rel_v` `[2 window + 1][kc]`. A score is `sum_c (q[c][i] *
/// scale) * (k[c][j] + [near] rel_k[j - i + window][c])` by fused multiply-adds in ascending `c`; the softmax subtracts
/// the block's maximum and divides the output once by the sum of the exponentials; an output channel is `sum_j p_j (v[c][j]
/// + [near] rel_v[j - i + window][c])` in ascending `j`. Parameters `q, k, v, rel_k, rel_v, out`, `time, kc, window`,
/// `scale`. Block 128, grid `(time, heads, 1)`; `time` at most [`VITS_MAX_TOKENS`].
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn vits_attention_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vits_attention_f32")?;
    k.exact_block([128, 1, 1])?;
    k.shared(VITS_MAX_TOKENS * 4 + 32, 0);
    for name in ["q", "k", "v", "rel_k", "rel_v", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["time", "kc", "window"] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("scale", ArgKind::F32)?;
    let (q, kp, v, rel_k, rel_v, out) = (
        k.ld_param("q")?,
        k.ld_param("k")?,
        k.ld_param("v")?,
        k.ld_param("rel_k")?,
        k.ld_param("rel_v")?,
        k.ld_param("out")?,
    );
    let (time, kc, window) = (
        k.ld_param("time")?,
        k.ld_param("kc")?,
        k.ld_param("window")?,
    );
    let scale = k.ld_param("scale")?;
    let (tid, lane, warp, i, head, j, c, offset, span, idx, smem, red, tmp) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    let (addr, raddr) = (r64(&mut k), r64(&mut k));
    let (s, qc, kj, rv, best, total, other, e) = (
        rf(&mut k),
        rf(&mut k),
        rf(&mut k),
        rf(&mut k),
        rf(&mut k),
        rf(&mut k),
        rf(&mut k),
        rf(&mut k),
    );
    let (done, near, leader) = (rp(&mut k), rp(&mut k), rp(&mut k));
    let (bits, obits) = (r32(&mut k), r32(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    k.line(format!("mov.u32 {i}, %ctaid.x;"));
    k.line(format!("mov.u32 {head}, %ctaid.y;"));
    k.line(format!("mov.u32 {smem}, smem;"));
    k.line(format!("add.u32 {red}, {smem}, {};", VITS_MAX_TOKENS * 4));
    k.line(format!("setp.eq.u32 {leader}, {lane}, 0;"));
    k.line(format!("shl.b32 {span}, {window}, 1;"));
    // head * kc: the first row of the head
    let hrow = r32(&mut k);
    k.line(format!("mul.lo.u32 {hrow}, {head}, {kc};"));
    k.line(format!("mov.b32 {best}, 0fFF800000;"));
    // scores
    k.line(format!("mov.u32 {j}, {tid};"));
    k.label("score_loop")?;
    k.line(format!("setp.ge.u32 {done}, {j}, {time};"));
    k.line(format!("@{done} bra score_done;"));
    k.line(format!("add.u32 {offset}, {j}, {window};"));
    k.line(format!("sub.u32 {offset}, {offset}, {i};"));
    k.line(format!("setp.le.u32 {near}, {offset}, {span};"));
    k.line(format!("mov.b32 {s}, 0f00000000;"));
    k.line(format!("mov.u32 {c}, 0;"));
    k.label("score_c")?;
    k.line(format!("setp.ge.u32 {done}, {c}, {kc};"));
    k.line(format!("@{done} bra score_c_done;"));
    k.line(format!("add.u32 {idx}, {hrow}, {c};"));
    k.line(format!("mul.lo.u32 {idx}, {idx}, {time};"));
    k.line(format!("add.u32 {tmp}, {idx}, {i};"));
    k.line(format!("mad.wide.u32 {addr}, {tmp}, 4, {q};"));
    k.line(format!("ld.global.f32 {qc}, [{addr}];"));
    k.line(format!("mul.rn.f32 {qc}, {qc}, {scale};"));
    k.line(format!("add.u32 {tmp}, {idx}, {j};"));
    k.line(format!("mad.wide.u32 {addr}, {tmp}, 4, {kp};"));
    k.line(format!("ld.global.f32 {kj}, [{addr}];"));
    k.line(format!("mad.lo.u32 {tmp}, {offset}, {kc}, {c};"));
    k.line(format!("mad.wide.u32 {raddr}, {tmp}, 4, {rel_k};"));
    k.line(format!("@{near} ld.global.nc.f32 {rv}, [{raddr}];"));
    k.line(format!("@{near} add.rn.f32 {kj}, {kj}, {rv};"));
    k.line(format!("fma.rn.f32 {s}, {qc}, {kj}, {s};"));
    k.line(format!("add.u32 {c}, {c}, 1;"));
    k.line("bra score_c;");
    k.label("score_c_done")?;
    k.line(format!("shl.b32 {tmp}, {j}, 2;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {smem};"));
    k.line(format!("st.shared.f32 [{tmp}], {s};"));
    k.line(format!("max.f32 {best}, {best}, {s};"));
    k.line(format!("add.u32 {j}, {j}, 128;"));
    k.line("bra score_loop;");
    k.label("score_done")?;
    // a block reduction of `value` by `op` (`max` or `add.rn`), left in `value` on every thread
    let reduce = |k: &mut KernelBuilder, value: Reg, op: &str| {
        for o in [16u32, 8, 4, 2, 1] {
            k.line(format!("mov.b32 {bits}, {value};"));
            k.line(format!(
                "shfl.sync.bfly.b32 {obits}, {bits}, {o}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("mov.b32 {other}, {obits};"));
            k.line(format!("{op}.f32 {value}, {value}, {other};"));
        }
        k.line("bar.sync 0;");
        k.line(format!("shl.b32 {tmp}, {warp}, 2;"));
        k.line(format!("add.u32 {tmp}, {tmp}, {red};"));
        k.line(format!("@{leader} st.shared.f32 [{tmp}], {value};"));
        k.line("bar.sync 0;");
        k.line(format!("ld.shared.f32 {value}, [{red}];"));
        for w in 1..4u32 {
            k.line(format!("ld.shared.f32 {other}, [{red}+{}];", 4 * w));
            k.line(format!("{op}.f32 {value}, {value}, {other};"));
        }
        k.line("bar.sync 0;");
    };
    reduce(&mut k, best, "max");
    // the exponentials and their sum
    k.line(format!("mov.b32 {total}, 0f00000000;"));
    k.line(format!("mov.u32 {j}, {tid};"));
    k.label("exp_loop")?;
    k.line(format!("setp.ge.u32 {done}, {j}, {time};"));
    k.line(format!("@{done} bra exp_done;"));
    k.line(format!("shl.b32 {tmp}, {j}, 2;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {smem};"));
    k.line(format!("ld.shared.f32 {s}, [{tmp}];"));
    k.line(format!("sub.rn.f32 {s}, {s}, {best};"));
    emit_exp(&mut k, e, s);
    k.line(format!("st.shared.f32 [{tmp}], {e};"));
    k.line(format!("add.rn.f32 {total}, {total}, {e};"));
    k.line(format!("add.u32 {j}, {j}, 128;"));
    k.line("bra exp_loop;");
    k.label("exp_done")?;
    reduce(&mut k, total, "add.rn");
    // the outputs: a thread a channel
    k.line(format!("mov.u32 {c}, {tid};"));
    k.label("out_loop")?;
    k.line(format!("setp.ge.u32 {done}, {c}, {kc};"));
    k.line(format!("@{done} bra out_done;"));
    k.line(format!("add.u32 {idx}, {hrow}, {c};"));
    k.line(format!("mul.lo.u32 {idx}, {idx}, {time};"));
    k.line(format!("mov.b32 {s}, 0f00000000;"));
    k.line(format!("mov.u32 {j}, 0;"));
    k.label("out_j")?;
    k.line(format!("setp.ge.u32 {done}, {j}, {time};"));
    k.line(format!("@{done} bra out_j_done;"));
    k.line(format!("add.u32 {offset}, {j}, {window};"));
    k.line(format!("sub.u32 {offset}, {offset}, {i};"));
    k.line(format!("setp.le.u32 {near}, {offset}, {span};"));
    k.line(format!("add.u32 {tmp}, {idx}, {j};"));
    k.line(format!("mad.wide.u32 {addr}, {tmp}, 4, {v};"));
    k.line(format!("ld.global.f32 {kj}, [{addr}];"));
    k.line(format!("mad.lo.u32 {tmp}, {offset}, {kc}, {c};"));
    k.line(format!("mad.wide.u32 {raddr}, {tmp}, 4, {rel_v};"));
    k.line(format!("@{near} ld.global.nc.f32 {rv}, [{raddr}];"));
    k.line(format!("@{near} add.rn.f32 {kj}, {kj}, {rv};"));
    k.line(format!("shl.b32 {tmp}, {j}, 2;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {smem};"));
    k.line(format!("ld.shared.f32 {e}, [{tmp}];"));
    k.line(format!("fma.rn.f32 {s}, {e}, {kj}, {s};"));
    k.line(format!("add.u32 {j}, {j}, 1;"));
    k.line("bra out_j;");
    k.label("out_j_done")?;
    k.line(format!("div.rn.f32 {s}, {s}, {total};"));
    k.line(format!("add.u32 {tmp}, {idx}, {i};"));
    k.line(format!("mad.wide.u32 {addr}, {tmp}, 4, {out};"));
    k.line(format!("st.global.f32 [{addr}], {s};"));
    k.line(format!("add.u32 {c}, {c}, 128;"));
    k.line("bra out_loop;");
    k.label("out_done")?;
    k.line("ret;");
    k.finish()
}

/// The spline's constants: the bound, the bins and the least width and derivative.
const SPLINE_BOUND: f32 = 5.0;
const SPLINE_BINS: usize = 10;
const SPLINE_MIN: f32 = 1.0e-3;

/// The softplus argument that makes the tails' derivative 1: `ln(e^(1 - min) - 1)`.
fn spline_tail_slope() -> f32 {
    ((1.0_f32 - SPLINE_MIN).exp() - 1.0).ln()
}

/// Builds `vits_spline_f32`: the inverse of the monotone rational-quadratic spline with linear tails (bound 5, ten bins)
/// at every step: `y[t]` from `z[t]` and the 29 projected rows `hh[0..29][t]` (widths, heights, interior derivatives, the
/// first two scaled by `scale`, `1 / sqrt` of the flow's filter channels). Parameters `z, hh, y`, `time`, `scale`. Block
/// 256.
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn vits_spline_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vits_spline_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["z", "hh", "y"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("time", ArgKind::U32)?;
    k.param("scale", ArgKind::F32)?;
    let (z, hh, y, time) = (
        k.ld_param("z")?,
        k.ld_param("hh")?,
        k.ld_param("y")?,
        k.ld_param("time")?,
    );
    let inv = k.ld_param("scale")?;
    let t = index_256(&mut k, time);
    let (za, ya) = (at(&mut k, z, t), at(&mut k, y, t));
    let x = rf(&mut k);
    let outside = rp(&mut k);
    k.line(format!("ld.global.f32 {x}, [{za}];"));
    let bound = imm(SPLINE_BOUND);
    let neg_bound = imm(-SPLINE_BOUND);
    k.line(format!("setp.lt.f32 {outside}, {x}, {neg_bound};"));
    k.line(format!(
        "setp.gt.or.f32 {outside}, {x}, {bound}, {outside};"
    ));
    k.line(format!("@{outside} st.global.f32 [{ya}], {x};"));
    k.line(format!("@{outside} ret;"));
    let bins = SPLINE_BINS;
    let row = |k: &mut KernelBuilder, r: usize| -> Reg {
        let (idx, a, v) = (r32(k), r64(k), rf(k));
        k.line(format!("mad.lo.u32 {idx}, {time}, {r}, {t};"));
        k.line(format!("mad.wide.u32 {a}, {idx}, 4, {hh};"));
        k.line(format!("ld.global.f32 {v}, [{a}];"));
        v
    };
    let mut widths = Vec::new();
    let mut heights = Vec::new();
    for i in 0..bins {
        let w = row(&mut k, i);
        k.line(format!("mul.rn.f32 {w}, {w}, {inv};"));
        widths.push(w);
    }
    for i in 0..bins {
        let h = row(&mut k, bins + i);
        k.line(format!("mul.rn.f32 {h}, {h}, {inv};"));
        heights.push(h);
    }
    // softmax, the least width, and the knots
    let scale_rest = imm(1.0 - SPLINE_MIN * bins as f32);
    let knots = |k: &mut KernelBuilder, values: &[Reg]| -> Vec<Reg> {
        let (top, sum) = (rf(k), rf(k));
        k.line(format!("mov.f32 {top}, {};", values[0]));
        for v in &values[1..] {
            k.line(format!("max.f32 {top}, {top}, {v};"));
        }
        k.line(format!("mov.b32 {sum}, 0f00000000;"));
        for v in values {
            k.line(format!("sub.rn.f32 {v}, {v}, {top};"));
            emit_exp(k, *v, *v);
            k.line(format!("add.rn.f32 {sum}, {sum}, {v};"));
        }
        let mut cum = vec![rf(k)];
        k.line(format!("mov.b32 {}, 0f00000000;", cum[0]));
        for v in values {
            k.line(format!("div.rn.f32 {v}, {v}, {sum};"));
            k.line(format!("mul.rn.f32 {v}, {v}, {scale_rest};"));
            k.line(format!("add.rn.f32 {v}, {v}, {};", imm(SPLINE_MIN)));
            let next = rf(k);
            k.line(format!("add.rn.f32 {next}, {}, {v};", cum[cum.len() - 1]));
            cum.push(next);
        }
        for c in &cum {
            k.line(format!("mul.rn.f32 {c}, {c}, {};", imm(2.0 * SPLINE_BOUND)));
            k.line(format!("sub.rn.f32 {c}, {c}, {bound};"));
        }
        k.line(format!("mov.b32 {}, {neg_bound};", cum[0]));
        k.line(format!("mov.b32 {}, {bound};", cum[bins]));
        cum
    };
    let cum_w = knots(&mut k, &widths);
    let cum_h = knots(&mut k, &heights);
    // derivatives: min + softplus, the tails' constant
    let tail = imm(spline_tail_slope());
    let mut derivatives = Vec::new();
    for i in 0..=bins {
        let d = if i == 0 || i == bins {
            let d = rf(&mut k);
            k.line(format!("mov.b32 {d}, {tail};"));
            d
        } else {
            row(&mut k, 2 * bins + i - 1)
        };
        let e = rf(&mut k);
        emit_exp(&mut k, e, d);
        k.line(format!("add.rn.f32 {e}, {e}, 0f3F800000;"));
        emit_log(&mut k, d, e);
        k.line(format!("add.rn.f32 {d}, {d}, {};", imm(SPLINE_MIN)));
        derivatives.push(d);
    }
    // the bin: the count of knots at or below x, less one, kept in 0..bins
    let (bin, edge, le) = (r32(&mut k), rf(&mut k), rp(&mut k));
    k.line(format!("mov.u32 {bin}, 0xFFFFFFFF;"));
    for (i, c) in cum_h.iter().enumerate() {
        if i == bins {
            k.line(format!("add.rn.f32 {edge}, {c}, {};", imm(1.0e-6)));
        } else {
            k.line(format!("mov.f32 {edge}, {c};"));
        }
        k.line(format!("setp.le.f32 {le}, {edge}, {x};"));
        k.line(format!("@{le} add.s32 {bin}, {bin}, 1;"));
    }
    k.line(format!("max.s32 {bin}, {bin}, 0;"));
    k.line(format!("min.s32 {bin}, {bin}, {};", bins - 1));
    let pick = |k: &mut KernelBuilder, values: &[Reg], shift: usize| -> Reg {
        let (out, is) = (rf(k), rp(k));
        k.line(format!("mov.f32 {out}, {};", values[shift]));
        for b in 1..bins {
            k.line(format!("setp.eq.u32 {is}, {bin}, {b};"));
            k.line(format!("@{is} mov.f32 {out}, {};", values[b + shift]));
        }
        out
    };
    let (w0, w1) = (pick(&mut k, &cum_w, 0), pick(&mut k, &cum_w, 1));
    let (h0, h1) = (pick(&mut k, &cum_h, 0), pick(&mut k, &cum_h, 1));
    let (d0, d1) = (pick(&mut k, &derivatives, 0), pick(&mut k, &derivatives, 1));
    let (bw, bh, delta, dx, sum2, a, b, c, disc, root) = (
        rf(&mut k),
        rf(&mut k),
        rf(&mut k),
        rf(&mut k),
        rf(&mut k),
        rf(&mut k),
        rf(&mut k),
        rf(&mut k),
        rf(&mut k),
        rf(&mut k),
    );
    let tmp = rf(&mut k);
    k.line(format!("sub.rn.f32 {bw}, {w1}, {w0};"));
    k.line(format!("sub.rn.f32 {bh}, {h1}, {h0};"));
    k.line(format!("div.rn.f32 {delta}, {bh}, {bw};"));
    k.line(format!("sub.rn.f32 {dx}, {x}, {h0};"));
    // sum2 = d0 + d1 - 2 delta
    k.line(format!("add.rn.f32 {sum2}, {d0}, {d1};"));
    k.line(format!("mul.rn.f32 {tmp}, {delta}, 0f40000000;"));
    k.line(format!("sub.rn.f32 {sum2}, {sum2}, {tmp};"));
    // a = dx sum2 + bh (delta - d0)
    k.line(format!("sub.rn.f32 {tmp}, {delta}, {d0};"));
    k.line(format!("mul.rn.f32 {tmp}, {bh}, {tmp};"));
    k.line(format!("mul.rn.f32 {a}, {dx}, {sum2};"));
    k.line(format!("add.rn.f32 {a}, {a}, {tmp};"));
    // b = bh d0 - dx sum2
    k.line(format!("mul.rn.f32 {b}, {bh}, {d0};"));
    k.line(format!("mul.rn.f32 {tmp}, {dx}, {sum2};"));
    k.line(format!("sub.rn.f32 {b}, {b}, {tmp};"));
    // c = -delta dx
    k.line(format!("mul.rn.f32 {c}, {delta}, {dx};"));
    k.line(format!("neg.f32 {c}, {c};"));
    let is_nan = rp(&mut k);
    // disc = max(b b - 4 a c, 0), a NaN kept (`max` answers the zero beside it)
    k.line(format!("mul.rn.f32 {disc}, {b}, {b};"));
    k.line(format!("mul.rn.f32 {tmp}, {a}, {c};"));
    k.line(format!("mul.rn.f32 {tmp}, {tmp}, 0f40800000;"));
    k.line(format!("sub.rn.f32 {disc}, {disc}, {tmp};"));
    k.line(format!("testp.notanumber.f32 {is_nan}, {disc};"));
    k.line(format!("@!{is_nan} max.f32 {disc}, {disc}, 0f00000000;"));
    // root = 2c / (-b - sqrt(disc)); y = root bw + w0
    k.line(format!("sqrt.rn.f32 {disc}, {disc};"));
    k.line(format!("neg.f32 {tmp}, {b};"));
    k.line(format!("sub.rn.f32 {tmp}, {tmp}, {disc};"));
    k.line(format!("mul.rn.f32 {root}, {c}, 0f40000000;"));
    k.line(format!("div.rn.f32 {root}, {root}, {tmp};"));
    k.line(format!("mul.rn.f32 {root}, {root}, {bw};"));
    k.line(format!("add.rn.f32 {root}, {root}, {w0};"));
    k.line(format!("st.global.f32 [{ya}], {root};"));
    k.line("ret;");
    k.finish()
}

/// Builds `vits_expand_f32`: the prior sample at frames, `y[c][f] = mean[c][index[f]] + (draw[c][f] *
/// exp(logs[c][index[f]])) * noise`, with `mean` and `logs` the two halves of the encoder's statistics `[2 channels][time]`.
/// Parameters `stats, index, draws, y`, `channels, time, frames`, `noise`. Block 256 over `channels * frames`.
///
/// # Errors
/// Only a builder error.
pub fn vits_expand_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vits_expand_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["stats", "index", "draws", "y"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["channels", "time", "frames"] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("noise", ArgKind::F32)?;
    let (stats, index, draws, y) = (
        k.ld_param("stats")?,
        k.ld_param("index")?,
        k.ld_param("draws")?,
        k.ld_param("y")?,
    );
    let (channels, time, frames, noise) = (
        k.ld_param("channels")?,
        k.ld_param("time")?,
        k.ld_param("frames")?,
        k.ld_param("noise")?,
    );
    let n = r32(&mut k);
    k.line(format!("mul.lo.u32 {n}, {channels}, {frames};"));
    let idx = index_256(&mut k, n);
    let (c, f, token, src) = (r32(&mut k), r32(&mut k), r32(&mut k), r32(&mut k));
    k.line(format!("div.u32 {c}, {idx}, {frames};"));
    k.line(format!("mul.lo.u32 {f}, {c}, {frames};"));
    k.line(format!("sub.u32 {f}, {idx}, {f};"));
    let ia = at(&mut k, index, f);
    k.line(format!("ld.global.u32 {token}, [{ia}];"));
    let (mean, logs, draw) = (rf(&mut k), rf(&mut k), rf(&mut k));
    k.line(format!("mad.lo.u32 {src}, {c}, {time}, {token};"));
    let ma = at(&mut k, stats, src);
    k.line(format!("ld.global.f32 {mean}, [{ma}];"));
    k.line(format!("add.u32 {src}, {c}, {channels};"));
    k.line(format!("mad.lo.u32 {src}, {src}, {time}, {token};"));
    let la = at(&mut k, stats, src);
    k.line(format!("ld.global.f32 {logs}, [{la}];"));
    let da = at(&mut k, draws, idx);
    k.line(format!("ld.global.f32 {draw}, [{da}];"));
    emit_exp(&mut k, logs, logs);
    k.line(format!("mul.rn.f32 {draw}, {draw}, {logs};"));
    k.line(format!("mul.rn.f32 {draw}, {draw}, {noise};"));
    k.line(format!("add.rn.f32 {draw}, {mean}, {draw};"));
    let ya = at(&mut k, y, idx);
    k.line(format!("st.global.f32 [{ya}], {draw};"));
    k.line("ret;");
    k.finish()
}

/// The launch of a 256-thread elementwise kernel over `n` elements.
#[must_use]
pub fn elementwise_launch_config(n: u32) -> Option<LaunchConfig> {
    (n > 0).then_some(LaunchConfig {
        grid: [n.div_ceil(256), 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// **The CPU definitions the kernels are held to**: the same operations in the same order (bit for bit where the kernel
/// uses no transcendental).
pub mod reference {
    use super::{SPLINE_BINS, SPLINE_BOUND, SPLINE_MIN, spline_tail_slope};

    fn leaky(x: f32, slope: f32) -> f32 {
        if x < 0.0 { x * slope } else { x }
    }

    /// A convolution: see [`super::vits_conv1d_tiled_f32`]. `w` is `[cout][cin / groups][kernel]`.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn conv1d(
        x: &[f32],
        w: &[f32],
        bias: Option<&[f32]>,
        residual: Option<&[f32]>,
        (cin, cout, tin): (usize, usize, usize),
        (kernel, dilation, pad, groups): (usize, usize, usize, usize),
        slope: f32,
    ) -> Vec<f32> {
        let tout = tin + 2 * pad - dilation * (kernel - 1);
        let (per_in, per_out) = (cin / groups, cout / groups);
        let mut y = vec![0.0_f32; cout * tout];
        for co in 0..cout {
            let first = (co / per_out) * per_in;
            for t in 0..tout {
                let mut acc = 0.0_f32;
                for ci in 0..per_in {
                    for k in 0..kernel {
                        let at = (t + k * dilation).wrapping_sub(pad);
                        let xv = if at < tin {
                            leaky(x[(first + ci) * tin + at], slope)
                        } else {
                            leaky(0.0, slope)
                        };
                        acc = w[(co * per_in + ci) * kernel + k].mul_add(xv, acc);
                    }
                }
                if let Some(b) = bias {
                    acc += b[co];
                }
                if let Some(r) = residual {
                    acc += r[co * tout + t];
                }
                y[co * tout + t] = acc;
            }
        }
        y
    }

    /// A transposed convolution: see [`super::vits_conv_t1d_tiled_f32`]. `w` is `[cin][cout][kernel]`.
    #[must_use]
    pub fn conv_t1d(
        x: &[f32],
        w: &[f32],
        bias: Option<&[f32]>,
        (cin, cout, tin): (usize, usize, usize),
        (kernel, stride, pad): (usize, usize, usize),
        slope: f32,
    ) -> Vec<f32> {
        let tout = (tin - 1) * stride + kernel - 2 * pad;
        let mut y = vec![0.0_f32; cout * tout];
        for co in 0..cout {
            for to in 0..tout {
                let mut acc = 0.0_f32;
                let num = to + pad;
                for k in 0..kernel {
                    if k % stride != num % stride {
                        continue;
                    }
                    let ti = num
                        .checked_sub(k)
                        .map(|d| d / stride)
                        .filter(|ti| *ti < tin);
                    for ci in 0..cin {
                        let xv = ti.map_or(0.0, |ti| leaky(x[ci * tin + ti], slope));
                        acc = w[(ci * cout + co) * kernel + k].mul_add(xv, acc);
                    }
                }
                if let Some(b) = bias {
                    acc += b[co];
                }
                y[co * tout + to] = acc;
            }
        }
        y
    }

    /// The channel LayerNorm: see [`super::vits_layer_norm_f32`].
    #[must_use]
    pub fn layer_norm(
        x: &[f32],
        gamma: &[f32],
        beta: &[f32],
        channels: usize,
        time: usize,
    ) -> Vec<f32> {
        let mut y = vec![0.0_f32; x.len()];
        let count = channels as f32;
        for t in 0..time {
            let mut sum = 0.0_f32;
            for c in 0..channels {
                sum += x[c * time + t];
            }
            let mean = sum / count;
            let mut var = 0.0_f32;
            for c in 0..channels {
                let d = x[c * time + t] - mean;
                var = d.mul_add(d, var);
            }
            let inv = 1.0 / (var / count + 1.0e-5).sqrt();
            for c in 0..channels {
                let d = (x[c * time + t] - mean) * inv;
                y[c * time + t] = d.mul_add(gamma[c], beta[c]);
            }
        }
        y
    }

    /// The A&S 7.1.28 GELU of the kernels (`whisper_kernels::emit_gelu`), bit for bit.
    #[must_use]
    pub fn gelu(x: f32) -> f32 {
        #[allow(clippy::excessive_precision)]
        const A: [f32; 6] = [
            0.070_523_078_4,
            0.042_282_012_3,
            0.009_270_527_2,
            0.000_152_014_3,
            0.000_276_567_2,
            0.000_043_063_8,
        ];
        let ax = x.abs() * f32::from_bits(0x3F35_04F3);
        let mut p = A[5];
        for a in A[..5].iter().rev() {
            p = p.mul_add(ax, *a);
        }
        p = p.mul_add(ax, 1.0);
        let mut p16 = p * p;
        p16 *= p16;
        p16 *= p16;
        p16 *= p16;
        let q = 1.0 / p16;
        let factor = if x < 0.0 { q } else { 2.0 - q };
        (x * factor) * 0.5
    }

    /// `unary` with the kernel's codes; `tanh` is `f32::tanh` (the kernel's is held by a tolerance).
    #[must_use]
    pub fn unary(x: f32, op: u32, a: f32, b: f32) -> f32 {
        match op {
            super::VITS_RELU if x.is_nan() => x,
            super::VITS_RELU => x.max(0.0),
            super::VITS_GELU => gelu(x),
            super::VITS_LEAKY => leaky(x, a),
            super::VITS_TANH => x.tanh(),
            super::VITS_SCALE => x * a,
            super::VITS_AFFINE => (x - a) * b,
            super::VITS_DIVIDE => x / a,
            _ => x,
        }
    }

    /// The windowed relative-position attention of every query and head: see [`super::vits_attention_f32`].
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn attention(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        rel_k: &[f32],
        rel_v: &[f32],
        (time, heads, kc, window): (usize, usize, usize, usize),
        scale: f32,
    ) -> Vec<f32> {
        let mut out = vec![0.0_f32; heads * kc * time];
        for head in 0..heads {
            for i in 0..time {
                let mut scores = vec![0.0_f32; time];
                for (j, score) in scores.iter_mut().enumerate() {
                    let offset = (j + window).wrapping_sub(i);
                    let near = offset <= 2 * window;
                    let mut s = 0.0_f32;
                    for c in 0..kc {
                        let qc = q[(head * kc + c) * time + i] * scale;
                        let mut kj = k[(head * kc + c) * time + j];
                        if near {
                            kj += rel_k[offset * kc + c];
                        }
                        s = qc.mul_add(kj, s);
                    }
                    *score = s;
                }
                let best = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut total = 0.0_f32;
                for s in &mut scores {
                    *s = (*s - best).exp();
                    total += *s;
                }
                for c in 0..kc {
                    let mut acc = 0.0_f32;
                    for (j, p) in scores.iter().enumerate() {
                        let offset = (j + window).wrapping_sub(i);
                        let mut vj = v[(head * kc + c) * time + j];
                        if offset <= 2 * window {
                            vj += rel_v[offset * kc + c];
                        }
                        acc = p.mul_add(vj, acc);
                    }
                    out[(head * kc + c) * time + i] = acc / total;
                }
            }
        }
        out
    }

    /// The inverse spline at one step: see [`super::vits_spline_f32`]; `hh` the step's 29 projected values, `inv` the
    /// widths' and heights' scale.
    #[must_use]
    pub fn spline(x: f32, hh: &[f32], inv: f32) -> f32 {
        let bins = SPLINE_BINS;
        if !(-SPLINE_BOUND..=SPLINE_BOUND).contains(&x) {
            return x;
        }
        let knots = |values: Vec<f32>| -> Vec<f32> {
            let top = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = values.iter().map(|v| (v - top).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let mut cum = vec![0.0_f32];
            for e in exps {
                let width = (e / sum) * (1.0 - SPLINE_MIN * bins as f32) + SPLINE_MIN;
                cum.push(cum[cum.len() - 1] + width);
            }
            let mut cum: Vec<f32> = cum
                .iter()
                .map(|c| c * (2.0 * SPLINE_BOUND) - SPLINE_BOUND)
                .collect();
            cum[0] = -SPLINE_BOUND;
            cum[bins] = SPLINE_BOUND;
            cum
        };
        let cum_w = knots((0..bins).map(|i| hh[i] * inv).collect());
        let cum_h = knots((0..bins).map(|i| hh[bins + i] * inv).collect());
        let derivatives: Vec<f32> = (0..=bins)
            .map(|i| {
                let d = if i == 0 || i == bins {
                    spline_tail_slope()
                } else {
                    hh[2 * bins + i - 1]
                };
                (d.exp() + 1.0).ln() + SPLINE_MIN
            })
            .collect();
        let mut bin = -1_i32;
        for (i, c) in cum_h.iter().enumerate() {
            let edge = if i == bins { c + 1.0e-6 } else { *c };
            if edge <= x {
                bin += 1;
            }
        }
        let bin = bin.clamp(0, bins as i32 - 1) as usize;
        let (w0, bw) = (cum_w[bin], cum_w[bin + 1] - cum_w[bin]);
        let (h0, bh) = (cum_h[bin], cum_h[bin + 1] - cum_h[bin]);
        let delta = bh / bw;
        let (d0, d1) = (derivatives[bin], derivatives[bin + 1]);
        let dx = x - h0;
        let sum2 = (d0 + d1) - delta * 2.0;
        let a = dx * sum2 + bh * (delta - d0);
        let b = bh * d0 - dx * sum2;
        let c = -(delta * dx);
        let disc = b * b - (a * c) * 4.0;
        let disc = if disc.is_nan() { disc } else { disc.max(0.0) };
        let root = (c * 2.0) / (-b - disc.sqrt());
        root * bw + w0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kernel_builds_for_both_targets() {
        for target in [Target::Sm121a, Target::Sm86] {
            for kernel in [
                vits_conv1d_tiled_f32(target),
                vits_conv1d_grouped_f32(target),
                vits_conv_t1d_tiled_f32(target),
                vits_layer_norm_f32(target),
                vits_unary_f32(target),
                vits_binary_f32(target),
                vits_embed_f32(target),
                vits_gate_f32(target),
                vits_flip_f32(target),
                vits_attention_f32(target),
                vits_spline_f32(target),
                vits_expand_f32(target),
            ] {
                kernel.expect("builds");
            }
        }
    }

    #[test]
    fn the_reference_gelu_is_the_exact_gelu_within_the_handbooks_bound() {
        for i in -400..=400 {
            let x = i as f32 / 50.0;
            let exact = 0.5 * f64::from(x) * (1.0 + libm_erf(f64::from(x) / 2.0_f64.sqrt()));
            assert!(
                (f64::from(reference::gelu(x)) - exact).abs() < 3e-6 * (1.0 + f64::from(x).abs()),
                "{x}"
            );
        }
    }

    /// `erf` by its series and continued fraction, enough for the comparison above.
    fn libm_erf(x: f64) -> f64 {
        let z = x.abs();
        let t = 1.0 / (1.0 + 0.5 * z);
        let poly = -z * z - 1.265_512_23
            + t * (1.000_023_68
                + t * (0.374_091_96
                    + t * (0.096_784_18
                        + t * (-0.186_288_06
                            + t * (0.278_868_07
                                + t * (-1.135_203_98
                                    + t * (1.488_515_87
                                        + t * (-0.822_152_23 + t * 0.170_872_77))))))));
        let value = 1.0 - t * poly.exp();
        if x >= 0.0 { value } else { -value }
    }

    #[test]
    fn the_launches_cover_every_output() {
        let tiled = conv_tiled_launch_config(17, 129).expect("a launch");
        assert_eq!(tiled.grid, [2, 2, 1]);
        assert!(conv_tiled_launch_config(0, 5).is_none());
        assert_eq!(
            per_channel_launch_config(3, 257).expect("a launch").grid,
            [2, 3, 1]
        );
        // 1,031 steps at stride 8 and pad 4: quotients 0..=129, eight phases
        assert_eq!(
            conv_t_launch_config(256, 1031, 8, 4)
                .expect("a launch")
                .grid,
            [2, 16, 8]
        );
        assert_eq!(
            elementwise_launch_config(1).expect("a launch").grid,
            [1, 1, 1]
        );
    }
}
