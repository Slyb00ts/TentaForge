// =============================================================================
// File: whisper_kernels.rs
// Description: The small kernels of the Whisper engine on NVIDIA (ADR-0060): LayerNorm with a bias, the exact GELU
//              (an `erf` of 3e-7 absolute error), a bias add, the three-tap im2col of the encoder's convolutions, the
//              half-precision embedding gather, and the decoder's attention of one query row over a seat's half-precision
//              keys and values (its self cache and its cross region).
// Example: layer_norm_f32(Target::Sm121a, false)?
// =============================================================================

//! **Arithmetic.** Every value is `f32`; a half-precision weight or cached value is converted exactly. LayerNorm:
//! thread `t` of 256 sums `x[i]` over `i = t, t + 256, ...` ascending, each warp folds its 32 partials by the
//! butterfly (offsets 16, 8, 4, 2, 1), the eight warp sums are added in ascending warp order, the mean is a `div.rn`
//! by the width; the same order sums `(x - mean)^2`; `y = (x - mean) * (1 / sqrt(var + eps)) * gain + bias`. A row's
//! bits do not depend on the other rows. GELU is `0.5 x (1 + erf(x / sqrt 2))` with Abramowitz and Stegun 7.1.28
//! (`erf x = 1 - 1 / (1 + a1 x + ... + a6 x^6)^16`, `x >= 0`, absolute error at most 3e-7): below zero
//! `1 + erf = 1 / (...)^16`, so nothing cancels. Attention: a score is `scale * sum_i q[i] k[pos][i]` by fused
//! multiply-adds in ascending `i`; the softmax subtracts the maximum, sums the exponentials (`ex2.approx` of `x log2 e`)
//! in ascending position order from the block's thread partials and divides once; an output element is
//! `sum_pos p[pos] v[pos][i]` in ascending position order, divided by the sum.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Most positions the attention kernel holds scores for (the encoder's 1,500 positions and the decoder's 448).
pub const WHISPER_MAX_KEYS: u32 = 2048;

/// The A&S 7.1.28 coefficients, as the handbook prints them.
#[allow(clippy::excessive_precision)]
const ERF_A: [f32; 6] = [
    0.070_523_078_4,
    0.042_282_012_3,
    0.009_270_527_2,
    0.000_152_014_3,
    0.000_276_567_2,
    0.000_043_063_8,
];

/// Emits `y = gelu(x)` on `f32` registers (`x` is kept); `t` are four scratch registers.
pub(crate) fn emit_gelu(k: &mut KernelBuilder, x: Reg, y: Reg, t: [Reg; 4], neg: Reg) {
    emit_gelu_lockstep(k, &[(x, y, t, neg)]);
}

/// [`emit_gelu`] of several values at once, `(x, y, temporaries, predicate)` each, written step by step across them (every
/// value's first operation, then every value's second, ...) so their dependency chains overlap. Each value goes through
/// exactly [`emit_gelu`]'s operations in its order, so the bits are the same.
pub(crate) fn emit_gelu_lockstep(k: &mut KernelBuilder, values: &[(Reg, Reg, [Reg; 4], Reg)]) {
    let step = |k: &mut KernelBuilder, op: &dyn Fn(Reg, Reg, [Reg; 4], Reg) -> String| {
        for &(x, y, t, neg) in values {
            k.line(op(x, y, t, neg));
        }
    };
    // ax = |x| / sqrt(2)
    step(k, &|x, _, [ax, ..], _| format!("abs.f32 {ax}, {x};"));
    step(k, &|_, _, [ax, ..], _| {
        format!("mul.rn.f32 {ax}, {ax}, 0f3F3504F3;")
    });
    // p = 1 + a1 ax + ... + a6 ax^6 by Horner
    step(k, &|_, _, [_, p, ..], _| {
        format!("mov.b32 {p}, 0f{:08X};", ERF_A[5].to_bits())
    });
    for a in ERF_A[..5].iter().rev() {
        step(k, &|_, _, [ax, p, ..], _| {
            format!("fma.rn.f32 {p}, {p}, {ax}, 0f{:08X};", a.to_bits())
        });
    }
    step(k, &|_, _, [ax, p, ..], _| {
        format!("fma.rn.f32 {p}, {p}, {ax}, 0f3F800000;")
    });
    // p16 = p^16, q = 1 / p16 = 1 - erf(|x| / sqrt 2)
    step(k, &|_, _, [_, p, p2, _], _| {
        format!("mul.rn.f32 {p2}, {p}, {p};")
    });
    for _ in 0..3 {
        step(k, &|_, _, [_, _, p2, _], _| {
            format!("mul.rn.f32 {p2}, {p2}, {p2};")
        });
    }
    step(k, &|_, _, [_, _, p2, q], _| {
        format!("rcp.rn.f32 {q}, {p2};")
    });
    // x >= 0: 0.5 x (2 - q); x < 0: 0.5 x q
    step(k, &|_, _, [_, p, _, q], _| {
        format!("sub.rn.f32 {p}, 0f40000000, {q};")
    });
    step(k, &|x, _, _, neg| {
        format!("setp.lt.f32 {neg}, {x}, 0f00000000;")
    });
    step(k, &|_, _, [_, p, _, q], neg| {
        format!("selp.f32 {p}, {q}, {p}, {neg};")
    });
    step(k, &|x, y, [_, p, ..], _| {
        format!("mul.rn.f32 {y}, {x}, {p};")
    });
    step(k, &|_, y, _, _| format!("mul.rn.f32 {y}, {y}, 0f3F000000;"));
}

/// Builds `layer_norm_f32`: `y[row] = (x[row] - mean) * rsqrt(var + eps) * gain + bias`. Parameters `x, gain, bias, y`
/// (`f32`), `w`, `eps`; block `(256, 1, 1)`, grid `(rows, 1, 1)`. With `half_out` the kernel is `layer_norm_f16_out` and
/// `y` is the result rounded to `f16` (what a product's input conversion would make of it).
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn layer_norm_f32(target: Target, half_out: bool) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(
        target,
        if half_out {
            "layer_norm_f16_out"
        } else {
            "layer_norm_f32"
        },
    )?;
    k.exact_block([256, 1, 1])?;
    k.shared(32, 0);
    for name in ["x", "gain", "bias", "y"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("w", ArgKind::U32)?;
    k.param("eps", ArgKind::F32)?;
    let (x, gain, bias, y) = (
        k.ld_param("x")?,
        k.ld_param("gain")?,
        k.ld_param("bias")?,
        k.ld_param("y")?,
    );
    let (w, eps) = (k.ld_param("w")?, k.ld_param("eps")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (tid, lane, wid, row, i) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (base, ybase, addr, gaddr) = (rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k));
    let (acc, v, other, mean, inv, g, b) = (
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
    );
    let (bits, other_bits, shared_at, tmp) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (more, leader) = (p(&mut k), p(&mut k));
    let half = k.reg(RegClass::B16);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mul.wide.u32 {base}, {row}, {w};"));
    k.line(format!(
        "shl.b64 {ybase}, {base}, {};",
        if half_out { 1 } else { 2 }
    ));
    k.line(format!("add.u64 {ybase}, {ybase}, {y};"));
    k.line(format!("shl.b64 {base}, {base}, 2;"));
    k.line(format!("add.u64 {base}, {base}, {x};"));
    k.line(format!("mov.u32 {shared_at}, smem;"));
    k.line(format!("setp.eq.u32 {leader}, {lane}, 0;"));

    // A block-wide sum of `acc`, left in `acc` on every thread (ascending warp order).
    let block_sum = |k: &mut KernelBuilder| -> Result<(), EmitError> {
        for offset in [16u32, 8, 4, 2, 1] {
            k.line(format!("mov.b32 {bits}, {acc};"));
            k.line(format!(
                "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("mov.b32 {other}, {other_bits};"));
            k.line(format!("add.rn.f32 {acc}, {acc}, {other};"));
        }
        k.line("bar.sync 0;");
        k.line(format!("shl.b32 {tmp}, {wid}, 2;"));
        k.line(format!("add.u32 {tmp}, {tmp}, {shared_at};"));
        k.line(format!("@{leader} st.shared.f32 [{tmp}], {acc};"));
        k.line("bar.sync 0;");
        k.line(format!("ld.shared.f32 {acc}, [{shared_at}];"));
        for warp in 1..8u32 {
            k.line(format!(
                "ld.shared.f32 {other}, [{shared_at}+{}];",
                4 * warp
            ));
            k.line(format!("add.rn.f32 {acc}, {acc}, {other};"));
        }
        Ok(())
    };
    let width_f = f(&mut k);
    k.line(format!("cvt.rn.f32.u32 {width_f}, {w};"));

    // mean
    k.line(format!("mov.b32 {acc}, 0f00000000;"));
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("sum_loop")?;
    k.line(format!("setp.ge.u32 {more}, {i}, {w};"));
    k.line(format!("@{more} bra sum_done;"));
    k.line(format!("mad.wide.u32 {addr}, {i}, 4, {base};"));
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    k.line(format!("add.rn.f32 {acc}, {acc}, {v};"));
    k.line(format!("add.u32 {i}, {i}, 256;"));
    k.line("bra sum_loop;");
    k.label("sum_done")?;
    block_sum(&mut k)?;
    k.line(format!("div.rn.f32 {mean}, {acc}, {width_f};"));
    // the biased variance of the deviations
    k.line("bar.sync 0;");
    k.line(format!("mov.b32 {acc}, 0f00000000;"));
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("var_loop")?;
    k.line(format!("setp.ge.u32 {more}, {i}, {w};"));
    k.line(format!("@{more} bra var_done;"));
    k.line(format!("mad.wide.u32 {addr}, {i}, 4, {base};"));
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    k.line(format!("sub.rn.f32 {v}, {v}, {mean};"));
    k.line(format!("mul.rn.f32 {v}, {v}, {v};"));
    k.line(format!("add.rn.f32 {acc}, {acc}, {v};"));
    k.line(format!("add.u32 {i}, {i}, 256;"));
    k.line("bra var_loop;");
    k.label("var_done")?;
    block_sum(&mut k)?;
    k.line(format!("div.rn.f32 {acc}, {acc}, {width_f};"));
    k.line(format!("add.rn.f32 {acc}, {acc}, {eps};"));
    k.line(format!("sqrt.rn.f32 {acc}, {acc};"));
    k.line(format!("rcp.rn.f32 {inv}, {acc};"));
    // y = (x - mean) * inv * gain + bias
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("out_loop")?;
    k.line(format!("setp.ge.u32 {more}, {i}, {w};"));
    k.line(format!("@{more} bra out_done;"));
    k.line(format!("mad.wide.u32 {addr}, {i}, 4, {base};"));
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    k.line(format!("mad.wide.u32 {gaddr}, {i}, 4, {gain};"));
    k.line(format!("ld.global.nc.f32 {g}, [{gaddr}];"));
    k.line(format!("mad.wide.u32 {gaddr}, {i}, 4, {bias};"));
    k.line(format!("ld.global.nc.f32 {b}, [{gaddr}];"));
    k.line(format!("sub.rn.f32 {v}, {v}, {mean};"));
    k.line(format!("mul.rn.f32 {v}, {v}, {inv};"));
    k.line(format!("fma.rn.f32 {v}, {v}, {g}, {b};"));
    if half_out {
        k.line(format!("cvt.rn.f16.f32 {half}, {v};"));
        k.line(format!("mad.wide.u32 {addr}, {i}, 2, {ybase};"));
        k.line(format!("st.global.b16 [{addr}], {half};"));
    } else {
        k.line(format!("mad.wide.u32 {addr}, {i}, 4, {ybase};"));
        k.line(format!("st.global.f32 [{addr}], {v};"));
    }
    k.line(format!("add.u32 {i}, {i}, 256;"));
    k.line("bra out_loop;");
    k.label("out_done")?;
    k.line("ret;");
    k.finish()
}

/// The launch of `layer_norm_f32` for `rows` rows.
#[must_use]
pub fn layer_norm_launch_config(rows: u32) -> Option<LaunchConfig> {
    (rows > 0).then_some(LaunchConfig {
        grid: [rows, 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Builds `gelu_erf_f32`: `y[i] = gelu(x[i])` for `n` elements, in place when `x == y`. Block 256.
///
/// # Errors
/// Only a builder error.
pub fn gelu_erf_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "gelu_erf_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["x", "y"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("n", ArgKind::U32)?;
    let (x, y, n) = (k.ld_param("x")?, k.ld_param("y")?, k.ld_param("n")?);
    let (tid, idx) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    let (past, neg) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    let (a, b) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let (v, o) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    let t = [
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
    ];
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, 256, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {n};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 4, {x};"));
    k.line(format!("mad.wide.u32 {b}, {idx}, 4, {y};"));
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    emit_gelu(&mut k, v, o, t, neg);
    k.line(format!("st.global.f32 [{b}], {o};"));
    k.line("ret;");
    k.finish()
}

/// Builds `bias_add_f32`: `y[row][col] += bias[col]` over `rows x w` (in place). Block 256, grid `(ceil(rows * w / 256))`.
///
/// # Errors
/// Only a builder error.
pub fn bias_add_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "bias_add_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["y", "bias"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["w", "n"] {
        k.param(name, ArgKind::U32)?;
    }
    let (y, bias) = (k.ld_param("y")?, k.ld_param("bias")?);
    let (w, n) = (k.ld_param("w")?, k.ld_param("n")?);
    let (tid, idx, col) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    let past = k.reg(RegClass::Pred);
    let (a, b) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let (v, o) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, 256, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {n};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("rem.u32 {col}, {idx}, {w};"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 4, {y};"));
    k.line(format!("mad.wide.u32 {b}, {col}, 4, {bias};"));
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    k.line(format!("ld.global.nc.f32 {o}, [{b}];"));
    k.line(format!("add.rn.f32 {v}, {v}, {o};"));
    k.line(format!("st.global.f32 [{a}], {v};"));
    k.line("ret;");
    k.finish()
}

/// Builds `im2col3_f32`: the rows of a three-tap convolution as a product's input. Output `out[t][c * 3 + k]` is
/// `in[c * channel_stride + (t * stride - 1 + k) * position_stride]`, or zero when the position is outside
/// `0..positions` (padding 1). Parameters `x, out` (`f32`), `channels`, `steps` (output rows), `stride`,
/// `positions` (the input's), `channel_stride`, `position_stride`, `real_channels` (channels at or past it are zero:
/// the padding that makes a row a multiple of 32 columns); block 256, grid `(ceil(steps * channels * 3 / 256))`.
///
/// # Errors
/// Only a builder error.
pub fn im2col3_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "im2col3_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["x", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in [
        "channels",
        "steps",
        "stride",
        "positions",
        "channel_stride",
        "position_stride",
        "real_channels",
    ] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, out) = (k.ld_param("x")?, k.ld_param("out")?);
    let (channels, steps, stride, positions, cs, ps, real) = (
        k.ld_param("channels")?,
        k.ld_param("steps")?,
        k.ld_param("stride")?,
        k.ld_param("positions")?,
        k.ld_param("channel_stride")?,
        k.ld_param("position_stride")?,
        k.ld_param("real_channels")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (tid, idx, total, width, t, rem, c, tap, pos, offset) = (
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
    let (past, outside) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    let (a, b) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let v = k.reg(RegClass::F32);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, 256, {tid};"));
    k.line(format!("mul.lo.u32 {width}, {channels}, 3;"));
    k.line(format!("mul.lo.u32 {total}, {steps}, {width};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {total};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("div.u32 {t}, {idx}, {width};"));
    k.line(format!("rem.u32 {rem}, {idx}, {width};"));
    k.line(format!("div.u32 {c}, {rem}, 3;"));
    k.line(format!("rem.u32 {tap}, {rem}, 3;"));
    // pos = t * stride + tap - 1 (signed); outside when negative or >= positions
    k.line(format!("mad.lo.u32 {pos}, {t}, {stride}, {tap};"));
    k.line(format!("sub.s32 {pos}, {pos}, 1;"));
    k.line(format!("setp.ge.u32 {outside}, {pos}, {positions};"));
    k.line(format!("setp.ge.or.u32 {outside}, {c}, {real}, {outside};"));
    k.line(format!("mov.b32 {v}, 0f00000000;"));
    k.line(format!("@{outside} bra store;"));
    k.line(format!("mul.lo.u32 {offset}, {c}, {cs};"));
    k.line(format!("mad.lo.u32 {offset}, {pos}, {ps}, {offset};"));
    k.line(format!("mad.wide.u32 {a}, {offset}, 4, {x};"));
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    k.label("store")?;
    k.line(format!("mad.wide.u32 {b}, {idx}, 4, {out};"));
    k.line(format!("st.global.f32 [{b}], {v};"));
    k.line("ret;");
    k.finish()
}

/// Builds `embedding_gather_f16_f32`: rows `ids[row]` of a half-precision table (`w` a row) as `f32`; an id past the
/// table is NaN. Block `(256, 1, 1)`, grid `(ceil(w / 256), rows, 1)`.
///
/// # Errors
/// Only a builder error.
pub fn embedding_gather_f16_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "embedding_gather_f16_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["table", "ids", "y"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["w", "vocab"] {
        k.param(name, ArgKind::U32)?;
    }
    let (table, ids, y) = (k.ld_param("table")?, k.ld_param("ids")?, k.ld_param("y")?);
    let (w, vocab) = (k.ld_param("w")?, k.ld_param("vocab")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (tid, col, row, id, bits) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (outside, bad) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    let (a, off, o) = (
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    let (h, v) = (k.reg(RegClass::B16), k.reg(RegClass::F32));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {col}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {col}, {col}, 256, {tid};"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    k.line(format!("setp.ge.u32 {outside}, {col}, {w};"));
    k.line(format!("@{outside} ret;"));
    k.line(format!("mad.wide.u32 {a}, {row}, 4, {ids};"));
    k.line(format!("ld.global.u32 {id}, [{a}];"));
    k.line(format!("setp.ge.u32 {bad}, {id}, {vocab};"));
    k.line(format!("mov.b32 {bits}, 0x7fc00000;"));
    k.line(format!("@{bad} bra store;"));
    k.line(format!("mad.lo.u32 {col}, {id}, {w}, {col};"));
    k.line(format!("mad.wide.u32 {off}, {col}, 2, {table};"));
    k.line(format!("ld.global.b16 {h}, [{off}];"));
    k.line(format!("cvt.f32.f16 {v}, {h};"));
    k.line(format!("mov.b32 {bits}, {v};"));
    k.label("store")?;
    // restore the column: id * w + col above overwrote it
    k.line(format!("mov.u32 {col}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {col}, {col}, 256, {tid};"));
    k.line(format!("mad.lo.u32 {col}, {row}, {w}, {col};"));
    k.line(format!("mad.wide.u32 {o}, {col}, 4, {y};"));
    k.line(format!("st.global.u32 [{o}], {bits};"));
    k.line("ret;");
    k.finish()
}

/// The launch of `embedding_gather_f16_f32` for `rows` rows of `width`.
#[must_use]
pub fn gather_launch_config(rows: u32, width: u32) -> Option<LaunchConfig> {
    (rows > 0 && width > 0 && rows <= 65_535).then_some(LaunchConfig {
        grid: [width.div_ceil(256), rows, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The registers [`emit_block_reduce`] works in.
struct ReduceRegs {
    bits: Reg,
    other_bits: Reg,
    other: Reg,
    tmp: Reg,
    wid: Reg,
    red: Reg,
    leader: Reg,
}

/// Reduces `value` over a block of 128 threads in the fused attention kernel's order: the butterfly inside a warp
/// (offsets 16, 8, 4, 2, 1), then the four warp results added in ascending warp order, the result in every thread.
/// `slot_offset` is the byte offset of the four partials at `red`.
fn emit_block_reduce(
    k: &mut KernelBuilder,
    regs: &ReduceRegs,
    value: Reg,
    is_max: bool,
    slot_offset: u32,
) {
    let ReduceRegs {
        bits,
        other_bits,
        other,
        tmp,
        wid,
        red,
        leader,
    } = regs;
    for offset in [16u32, 8, 4, 2, 1] {
        k.line(format!("mov.b32 {bits}, {value};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {other}, {other_bits};"));
        k.line(format!(
            "{}.f32 {value}, {value}, {other};",
            if is_max { "max" } else { "add.rn" }
        ));
    }
    k.line("bar.sync 0;");
    k.line(format!("shl.b32 {tmp}, {wid}, 2;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {red};"));
    k.line(format!(
        "@{leader} st.shared.f32 [{tmp}+{slot_offset}], {value};"
    ));
    k.line("bar.sync 0;");
    k.line(format!("ld.shared.f32 {value}, [{red}+{slot_offset}];"));
    for warp in 1..4u32 {
        k.line(format!(
            "ld.shared.f32 {other}, [{red}+{}];",
            slot_offset + 4 * warp
        ));
        k.line(format!(
            "{}.f32 {value}, {value}, {other};",
            if is_max { "max" } else { "add.rn" }
        ));
    }
}

/// Builds `kv_attention_f16`: for each (query row, head), the attention of the row's query over `row_len[row]`
/// positions of the half-precision keys and values of seat `row_slot[row]`. Parameters `q` (`f32`,
/// `[row][heads * head_dim]`), `k`, `v` (`f16`: position `p` of seat `s` is at element
/// `s * slot_stride + p * heads * head_dim + head * head_dim`), `row_slot`, `row_len` (`u32` a row), `out` (`f16`,
/// laid out as `q`: the next product's input), `heads`, `head_dim` (64), `slot_stride`, `scale` (`f32`). Block `(128, 1, 1)`, grid `(rows, heads, 1)`.
///
/// # Errors
/// [`EmitError::BadOperand`] for a head width other than 64, or a builder error.
#[allow(clippy::too_many_lines)]
pub fn kv_attention_f16(target: Target, head_dim: u32) -> Result<PtxKernel, EmitError> {
    if head_dim != 64 {
        return Err(EmitError::BadOperand("head_dim must be 64"));
    }
    let mut k = KernelBuilder::new(target, "kv_attention_f16")?;
    k.exact_block([128, 1, 1])?;
    // scores, then the eight warp partials of a reduction
    k.shared(4 * WHISPER_MAX_KEYS + 64, 0);
    for name in ["q", "k", "v", "row_slot", "row_len", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["heads", "slot_stride"] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("scale", ArgKind::F32)?;
    let (q, kp, vp, row_slot, row_len, out) = (
        k.ld_param("q")?,
        k.ld_param("k")?,
        k.ld_param("v")?,
        k.ld_param("row_slot")?,
        k.ld_param("row_len")?,
        k.ld_param("out")?,
    );
    let (heads, slot_stride) = (k.ld_param("heads")?, k.ld_param("slot_stride")?);
    let scale = k.ld_param("scale")?;
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (tid, lane, wid, row, head, slot, len, width) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (qbase, kbase, vbase, addr, saddr) =
        (rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k));
    let (sbase, red, tmp, bits, other_bits, pos) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (acc, vv, other, maxv, sum, qv, kv) = (
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
    );
    let (more, leader, lane_active) = (p(&mut k), p(&mut k), p(&mut k));
    let half = k.reg(RegClass::B16);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mov.u32 {head}, %ctaid.y;"));
    k.line(format!("mul.lo.u32 {width}, {heads}, 64;"));
    k.line(format!("mad.wide.u32 {addr}, {row}, 4, {row_slot};"));
    k.line(format!("ld.global.u32 {slot}, [{addr}];"));
    k.line(format!("mad.wide.u32 {addr}, {row}, 4, {row_len};"));
    k.line(format!("ld.global.u32 {len}, [{addr}];"));
    // q row base: q + (row * width + head * 64) * 4
    k.line(format!("mul.lo.u32 {tmp}, {row}, {width};"));
    k.line(format!("mad.lo.u32 {tmp}, {head}, 64, {tmp};"));
    k.line(format!("mad.wide.u32 {qbase}, {tmp}, 4, {q};"));
    // k/v seat base: (slot * slot_stride + head * 64) * 2
    k.line(format!("mul.lo.u32 {tmp}, {slot}, {slot_stride};"));
    k.line(format!("mad.lo.u32 {tmp}, {head}, 64, {tmp};"));
    k.line(format!("mad.wide.u32 {kbase}, {tmp}, 2, {kp};"));
    k.line(format!("mad.wide.u32 {vbase}, {tmp}, 2, {vp};"));
    k.line(format!("mov.u32 {sbase}, smem;"));
    k.line(format!("add.u32 {red}, {sbase}, {};", 4 * WHISPER_MAX_KEYS));
    k.line(format!("setp.eq.u32 {leader}, {lane}, 0;"));

    // scores: thread t takes positions t, t + 128, ...
    k.line(format!("mov.u32 {pos}, {tid};"));
    k.line(format!("mov.b32 {maxv}, 0fFF800000;"));
    k.label("score_loop")?;
    k.line(format!("setp.ge.u32 {more}, {pos}, {len};"));
    k.line(format!("@{more} bra score_done;"));
    k.line(format!("mul.lo.u32 {tmp}, {pos}, {width};"));
    k.line(format!("mad.wide.u32 {saddr}, {tmp}, 2, {kbase};"));
    k.line(format!("mov.b32 {acc}, 0f00000000;"));
    for e in 0..64u32 {
        k.line(format!("ld.global.b16 {half}, [{saddr}+{}];", 2 * e));
        k.line(format!("cvt.f32.f16 {kv}, {half};"));
        k.line(format!("ld.global.f32 {qv}, [{qbase}+{}];", 4 * e));
        k.line(format!("fma.rn.f32 {acc}, {qv}, {kv}, {acc};"));
    }
    k.line(format!("mul.rn.f32 {acc}, {acc}, {scale};"));
    k.line(format!("shl.b32 {tmp}, {pos}, 2;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {sbase};"));
    k.line(format!("st.shared.f32 [{tmp}], {acc};"));
    k.line(format!("max.f32 {maxv}, {maxv}, {acc};"));
    k.line(format!("add.u32 {pos}, {pos}, 128;"));
    k.line("bra score_loop;");
    k.label("score_done")?;
    // block maximum
    let regs = ReduceRegs {
        bits,
        other_bits,
        other,
        tmp,
        wid,
        red,
        leader,
    };
    emit_block_reduce(&mut k, &regs, maxv, true, 0);
    // exp(score - max) in place, thread partial sums (ex2 of x log2 e)
    k.line("bar.sync 0;");
    k.line(format!("mov.b32 {sum}, 0f00000000;"));
    k.line(format!("mov.u32 {pos}, {tid};"));
    k.label("exp_loop")?;
    k.line(format!("setp.ge.u32 {more}, {pos}, {len};"));
    k.line(format!("@{more} bra exp_done;"));
    k.line(format!("shl.b32 {tmp}, {pos}, 2;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {sbase};"));
    k.line(format!("ld.shared.f32 {acc}, [{tmp}];"));
    k.line(format!("sub.rn.f32 {acc}, {acc}, {maxv};"));
    k.line(format!("mul.rn.f32 {acc}, {acc}, 0f3FB8AA3B;"));
    k.line(format!("ex2.approx.ftz.f32 {acc}, {acc};"));
    k.line(format!("st.shared.f32 [{tmp}], {acc};"));
    k.line(format!("add.rn.f32 {sum}, {sum}, {acc};"));
    k.line(format!("add.u32 {pos}, {pos}, 128;"));
    k.line("bra exp_loop;");
    k.label("exp_done")?;
    emit_block_reduce(&mut k, &regs, sum, false, 16);
    k.line("bar.sync 0;");
    // output: thread `i < 64` takes dimension i over the positions in order
    k.line(format!("setp.lt.u32 {lane_active}, {tid}, 64;"));
    k.line(format!("@!{lane_active} bra finish;"));
    k.line(format!("mov.b32 {acc}, 0f00000000;"));
    k.line(format!("mov.u32 {pos}, 0;"));
    k.label("out_loop")?;
    k.line(format!("setp.ge.u32 {more}, {pos}, {len};"));
    k.line(format!("@{more} bra out_done;"));
    k.line(format!("shl.b32 {tmp}, {pos}, 2;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {sbase};"));
    k.line(format!("ld.shared.f32 {vv}, [{tmp}];"));
    k.line(format!("mul.lo.u32 {tmp}, {pos}, {width};"));
    k.line(format!("add.u32 {tmp}, {tmp}, {tid};"));
    k.line(format!("mad.wide.u32 {saddr}, {tmp}, 2, {vbase};"));
    k.line(format!("ld.global.b16 {half}, [{saddr}];"));
    k.line(format!("cvt.f32.f16 {kv}, {half};"));
    k.line(format!("fma.rn.f32 {acc}, {vv}, {kv}, {acc};"));
    k.line(format!("add.u32 {pos}, {pos}, 1;"));
    k.line("bra out_loop;");
    k.label("out_done")?;
    k.line(format!("div.rn.f32 {acc}, {acc}, {sum};"));
    k.line(format!("mul.lo.u32 {tmp}, {row}, {width};"));
    k.line(format!("mad.lo.u32 {tmp}, {head}, 64, {tmp};"));
    k.line(format!("add.u32 {tmp}, {tmp}, {tid};"));
    k.line(format!("cvt.rn.f16.f32 {half}, {acc};"));
    k.line(format!("mad.wide.u32 {addr}, {tmp}, 2, {out};"));
    k.line(format!("st.global.b16 [{addr}], {half};"));
    k.label("finish")?;
    k.line("ret;");
    k.finish()
}

/// The launch of `kv_attention_f16` for `rows` rows of `heads` heads.
#[must_use]
pub fn kv_attention_launch_config(rows: u32, heads: u32) -> Option<LaunchConfig> {
    (rows > 0 && heads > 0).then_some(LaunchConfig {
        grid: [rows, heads, 1],
        block: [128, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Keys a block of `kv_scores_f16` covers: one thread a key.
pub const SCORE_KEYS_PER_BLOCK: u32 = 128;
/// Positions of a value tile of `kv_attend_f16`.
const VALUE_TILE: u32 = 64;
/// Bytes of a value tile: a position is the head's 64 half-precision values.
const VALUE_TILE_BYTES: u32 = VALUE_TILE * 128;
/// Value tiles in flight in `kv_attend_f16`'s ring.
const VALUE_STAGES: u32 = 4;

/// Builds `kv_scores_f16`: the scores of [`kv_attention_f16`] spread over blocks of 128 keys. For each (query row, head,
/// key) it writes `scale * sum_i q[i] k[pos][i]` (fused multiply-adds in ascending `i`, as the fused kernel computes
/// it) to `scores[(row * heads + head) * stride + pos]`. Parameters `q`, `k`, `row_slot`, `row_len`, `scores`, `heads`,
/// `slot_stride`, `stride`, `scale`; block `(128, 1, 1)`, launch [`kv_scores_launch_config`]. Every `row_len` must be at
/// most `stride`, and the launch's `max_len`.
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn kv_scores_f16(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "kv_scores_f16")?;
    k.exact_block([128, 1, 1])?;
    for name in ["q", "k", "row_slot", "row_len", "scores"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["heads", "slot_stride", "stride"] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("scale", ArgKind::F32)?;
    let (q, kp, row_slot, row_len, scores) = (
        k.ld_param("q")?,
        k.ld_param("k")?,
        k.ld_param("row_slot")?,
        k.ld_param("row_len")?,
        k.ld_param("scores")?,
    );
    let (heads, slot_stride, stride) = (
        k.ld_param("heads")?,
        k.ld_param("slot_stride")?,
        k.ld_param("stride")?,
    );
    let scale = k.ld_param("scale")?;
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (tid, row, head, slot, len, width, pos, tmp) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (addr, qbase, kaddr) = (rd(&mut k), rd(&mut k), rd(&mut k));
    let outside = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {pos}, %ctaid.x;"));
    k.line(format!(
        "mad.lo.u32 {pos}, {pos}, {SCORE_KEYS_PER_BLOCK}, {tid};"
    ));
    k.line(format!("mov.u32 {head}, %ctaid.y;"));
    k.line(format!("mov.u32 {row}, %ctaid.z;"));
    k.line(format!("mad.wide.u32 {addr}, {row}, 4, {row_len};"));
    k.line(format!("ld.global.u32 {len}, [{addr}];"));
    k.line(format!("setp.ge.u32 {outside}, {pos}, {len};"));
    k.line(format!("@{outside} ret;"));
    k.line(format!("mad.wide.u32 {addr}, {row}, 4, {row_slot};"));
    k.line(format!("ld.global.u32 {slot}, [{addr}];"));
    k.line(format!("mul.lo.u32 {width}, {heads}, 64;"));
    // the query's 64 values in registers
    k.line(format!("mul.lo.u32 {tmp}, {row}, {width};"));
    k.line(format!("mad.lo.u32 {tmp}, {head}, 64, {tmp};"));
    k.line(format!("mad.wide.u32 {qbase}, {tmp}, 4, {q};"));
    let qv: Vec<Reg> = (0..64).map(|_| f(&mut k)).collect();
    for c in 0..16usize {
        k.line(format!(
            "ld.global.nc.v4.f32 {{{},{},{},{}}}, [{qbase}+{}];",
            qv[4 * c],
            qv[4 * c + 1],
            qv[4 * c + 2],
            qv[4 * c + 3],
            16 * c
        ));
    }
    // key address: ((slot * slot_stride + head * 64) + pos * width) * 2
    k.line(format!("mul.lo.u32 {tmp}, {slot}, {slot_stride};"));
    k.line(format!("mad.lo.u32 {tmp}, {head}, 64, {tmp};"));
    k.line(format!("mad.wide.u32 {kaddr}, {tmp}, 2, {kp};"));
    k.line(format!("mul.lo.u32 {tmp}, {pos}, {width};"));
    k.line(format!("mad.wide.u32 {kaddr}, {tmp}, 2, {kaddr};"));
    let acc = f(&mut k);
    let words: Vec<Reg> = (0..4).map(|_| r(&mut k)).collect();
    let halves = [k.reg(RegClass::B16), k.reg(RegClass::B16)];
    let values = [f(&mut k), f(&mut k)];
    k.line(format!("mov.b32 {acc}, 0f00000000;"));
    for c in 0..8usize {
        k.line(format!(
            "ld.global.v4.u32 {{{},{},{},{}}}, [{kaddr}+{}];",
            words[0],
            words[1],
            words[2],
            words[3],
            16 * c
        ));
        for (w, word) in words.iter().enumerate() {
            k.line(format!("mov.b32 {{{}, {}}}, {word};", halves[0], halves[1]));
            for (h, half) in halves.iter().enumerate() {
                k.line(format!("cvt.f32.f16 {}, {half};", values[h]));
                k.line(format!(
                    "fma.rn.f32 {acc}, {}, {}, {acc};",
                    qv[8 * c + 2 * w + h],
                    values[h]
                ));
            }
        }
    }
    k.line(format!("mul.rn.f32 {acc}, {acc}, {scale};"));
    k.line(format!("mad.lo.u32 {tmp}, {row}, {heads}, {head};"));
    k.line(format!("mad.lo.u32 {tmp}, {tmp}, {stride}, {pos};"));
    k.line(format!("mad.wide.u32 {addr}, {tmp}, 4, {scores};"));
    k.line(format!("st.global.f32 [{addr}], {acc};"));
    k.line("ret;");
    k.finish()
}

/// The launch of `kv_scores_f16` for `rows` rows of `heads` heads over at most `max_len` positions.
#[must_use]
pub fn kv_scores_launch_config(rows: u32, heads: u32, max_len: u32) -> Option<LaunchConfig> {
    (rows > 0 && heads > 0 && max_len > 0).then_some(LaunchConfig {
        grid: [max_len.div_ceil(SCORE_KEYS_PER_BLOCK), heads, rows],
        block: [128, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Builds `kv_attend_f16`: the rest of [`kv_attention_f16`] over the scores `kv_scores_f16` wrote. For each (query row,
/// head) it takes the maximum, the exponentials, their sum and the weighted sum of the values with the fused kernel's
/// arithmetic and its order (thread partials of positions `t, t + 128, ...`, the butterfly, the four warp sums in order;
/// the values in ascending position by fused multiply-adds, divided by the sum), so the output bits are the fused
/// kernel's, rounded once to `f16` as the fused kernel's are. The values come through a ring of four 64-position tiles loaded by `cp.async` while the scores are being
/// reduced and the first threads sum. Parameters `v`, `row_slot`, `row_len`, `scores`, `out`, `heads`, `slot_stride`,
/// `stride`; block `(128, 1, 1)`, grid `(rows, heads, 1)`. `row_len` at most `stride` and [`WHISPER_MAX_KEYS`].
///
/// # Errors
/// Only a builder error.
pub fn kv_attend_f16(target: Target) -> Result<PtxKernel, EmitError> {
    attend_kernel(target, false)
}

/// Builds `kv_attention_ring_f16`: [`kv_attention_f16`] in one launch with the loads of the split pair. Each thread
/// scores its positions `t, t + 128, ...` as `kv_scores_f16` does (the query's 64 values in registers, a key's 64 halves
/// in eight 16-byte loads, fused multiply-adds in ascending `i`, times `scale`), and the rest is `kv_attend_f16`'s (the
/// same reductions, the values through the `cp.async` ring in ascending position), so the output bits are the fused
/// kernel's. Parameters `q`, `k`, `v`, `row_slot`, `row_len`, `out`, `heads`, `slot_stride`, `scale`, as
/// [`kv_attention_f16`]'s; block `(128, 1, 1)`, launch [`kv_attention_launch_config`]. `row_len` at most
/// [`WHISPER_MAX_KEYS`].
///
/// # Errors
/// Only a builder error.
pub fn kv_attention_ring_f16(target: Target) -> Result<PtxKernel, EmitError> {
    attend_kernel(target, true)
}

/// [`kv_attend_f16`] (`own_scores` false: the scores are read from the buffer `kv_scores_f16` wrote) or
/// [`kv_attention_ring_f16`] (`own_scores` true: every thread computes the scores of its own positions).
#[allow(clippy::too_many_lines)]
fn attend_kernel(target: Target, own_scores: bool) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(
        target,
        if own_scores {
            "kv_attention_ring_f16"
        } else {
            "kv_attend_f16"
        },
    )?;
    k.exact_block([128, 1, 1])?;
    // the probabilities, the warp partials of a reduction, the value tiles
    let tiles_at = 4 * WHISPER_MAX_KEYS + 64;
    k.shared(tiles_at + VALUE_STAGES * VALUE_TILE_BYTES, 0);
    let pointers: &[&str] = if own_scores {
        &["q", "k", "v", "row_slot", "row_len", "out"]
    } else {
        &["v", "row_slot", "row_len", "scores", "out"]
    };
    for name in pointers {
        k.param(name, ArgKind::Ptr)?;
    }
    let words: &[&str] = if own_scores {
        &["heads", "slot_stride"]
    } else {
        &["heads", "slot_stride", "stride"]
    };
    for name in words {
        k.param(name, ArgKind::U32)?;
    }
    if own_scores {
        k.param("scale", ArgKind::F32)?;
    }
    let (vp, row_slot, row_len, out) = (
        k.ld_param("v")?,
        k.ld_param("row_slot")?,
        k.ld_param("row_len")?,
        k.ld_param("out")?,
    );
    let (heads, slot_stride) = (k.ld_param("heads")?, k.ld_param("slot_stride")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (tid, lane, wid, row, head, slot, len, width) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (vbase, addr, sc_addr, copy_src) = (rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k));
    let (sbase, red, tmp, pos, tiles, tile, stage_off, dst, copy_dst) = (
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
    let (acc, vv, maxv, sum, score) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k), f(&mut k));
    let (more, leader, computes, ahead) = (p(&mut k), p(&mut k), p(&mut k), p(&mut k));
    let half = k.reg(RegClass::B16);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mov.u32 {head}, %ctaid.y;"));
    k.line(format!("mul.lo.u32 {width}, {heads}, 64;"));
    k.line(format!("mad.wide.u32 {addr}, {row}, 4, {row_slot};"));
    k.line(format!("ld.global.u32 {slot}, [{addr}];"));
    k.line(format!("mad.wide.u32 {addr}, {row}, 4, {row_len};"));
    k.line(format!("ld.global.u32 {len}, [{addr}];"));
    k.line(format!("mul.lo.u32 {tmp}, {slot}, {slot_stride};"));
    k.line(format!("mad.lo.u32 {tmp}, {head}, 64, {tmp};"));
    k.line(format!("mad.wide.u32 {vbase}, {tmp}, 2, {vp};"));
    k.line(format!("mov.u32 {sbase}, smem;"));
    k.line(format!("add.u32 {red}, {sbase}, {};", 4 * WHISPER_MAX_KEYS));
    k.line(format!("setp.eq.u32 {leader}, {lane}, 0;"));
    k.line(format!("setp.lt.u32 {computes}, {tid}, 64;"));
    k.line(format!("add.u32 {tiles}, {len}, {};", VALUE_TILE - 1));
    k.line(format!("shr.u32 {tiles}, {tiles}, 6;"));
    // the copy of tile `tile` into its stage: four 16-byte pieces a thread
    let issue = |k: &mut KernelBuilder, tile: Reg, stage_off: Reg| {
        k.line(format!("mul.lo.u32 {tmp}, {tile}, {VALUE_TILE};"));
        for c in 0..4u32 {
            // piece `tid + 128 c`: position `piece / 8` of the tile, 16-byte part `piece % 8`
            k.line(format!("add.u32 {copy_dst}, {tid}, {};", 128 * c));
            k.line(format!("shr.u32 {dst}, {copy_dst}, 3;"));
            k.line(format!("add.u32 {dst}, {dst}, {tmp};"));
            k.line(format!("setp.lt.u32 {ahead}, {dst}, {len};"));
            k.line(format!("mul.lo.u32 {dst}, {dst}, {width};"));
            k.line(format!("and.b32 {copy_dst}, {copy_dst}, 7;"));
            k.line(format!("shl.b32 {copy_dst}, {copy_dst}, 4;"));
            k.line(format!("mad.wide.u32 {copy_src}, {dst}, 2, {vbase};"));
            k.line(format!("cvt.u64.u32 {sc_addr}, {copy_dst};"));
            k.line(format!("add.u64 {copy_src}, {copy_src}, {sc_addr};"));
            k.line(format!("add.u32 {dst}, {tid}, {};", 128 * c));
            k.line(format!("shl.b32 {dst}, {dst}, 4;"));
            k.line(format!("add.u32 {dst}, {dst}, {stage_off};"));
            k.line(format!("add.u32 {dst}, {dst}, {sbase};"));
            k.line(format!("add.u32 {dst}, {dst}, {tiles_at};"));
            k.line(format!(
                "@{ahead} cp.async.cg.shared.global [{dst}], [{copy_src}], 16;"
            ));
        }
        k.line("cp.async.commit_group;");
    };
    // the first VALUE_STAGES - 1 tiles fly while the scores are reduced
    for s in 0..VALUE_STAGES - 1 {
        k.line(format!("mov.u32 {tile}, {s};"));
        k.line(format!("mov.u32 {stage_off}, {};", s * VALUE_TILE_BYTES));
        issue(&mut k, tile, stage_off);
    }

    // the scores into shared memory and the maximum: thread t takes positions t, t + 128, ...
    k.line(format!("mov.u32 {pos}, {tid};"));
    k.line(format!("mov.b32 {maxv}, 0fFF800000;"));
    if own_scores {
        let (q, kp, scale) = (k.ld_param("q")?, k.ld_param("k")?, k.ld_param("scale")?);
        let (qbase, kbase, kaddr) = (rd(&mut k), rd(&mut k), rd(&mut k));
        // the query's 64 values in registers
        k.line(format!("mul.lo.u32 {tmp}, {row}, {width};"));
        k.line(format!("mad.lo.u32 {tmp}, {head}, 64, {tmp};"));
        k.line(format!("mad.wide.u32 {qbase}, {tmp}, 4, {q};"));
        let qv: Vec<Reg> = (0..64).map(|_| f(&mut k)).collect();
        for c in 0..16usize {
            k.line(format!(
                "ld.global.nc.v4.f32 {{{},{},{},{}}}, [{qbase}+{}];",
                qv[4 * c],
                qv[4 * c + 1],
                qv[4 * c + 2],
                qv[4 * c + 3],
                16 * c
            ));
        }
        // the head's keys of the seat: ((slot * slot_stride + head * 64) + pos * width) * 2
        k.line(format!("mul.lo.u32 {tmp}, {slot}, {slot_stride};"));
        k.line(format!("mad.lo.u32 {tmp}, {head}, 64, {tmp};"));
        k.line(format!("mad.wide.u32 {kbase}, {tmp}, 2, {kp};"));
        let key_words: Vec<Reg> = (0..4).map(|_| r(&mut k)).collect();
        let key_halves = [k.reg(RegClass::B16), k.reg(RegClass::B16)];
        let key_values = [f(&mut k), f(&mut k)];
        k.label("score_loop")?;
        k.line(format!("setp.ge.u32 {more}, {pos}, {len};"));
        k.line(format!("@{more} bra score_done;"));
        k.line(format!("mul.lo.u32 {tmp}, {pos}, {width};"));
        k.line(format!("mad.wide.u32 {kaddr}, {tmp}, 2, {kbase};"));
        k.line(format!("mov.b32 {score}, 0f00000000;"));
        for c in 0..8usize {
            k.line(format!(
                "ld.global.v4.u32 {{{},{},{},{}}}, [{kaddr}+{}];",
                key_words[0],
                key_words[1],
                key_words[2],
                key_words[3],
                16 * c
            ));
            for (w, word) in key_words.iter().enumerate() {
                k.line(format!(
                    "mov.b32 {{{}, {}}}, {word};",
                    key_halves[0], key_halves[1]
                ));
                for (h, half) in key_halves.iter().enumerate() {
                    k.line(format!("cvt.f32.f16 {}, {half};", key_values[h]));
                    k.line(format!(
                        "fma.rn.f32 {score}, {}, {}, {score};",
                        qv[8 * c + 2 * w + h],
                        key_values[h]
                    ));
                }
            }
        }
        k.line(format!("mul.rn.f32 {score}, {score}, {scale};"));
    } else {
        let (scores, stride) = (k.ld_param("scores")?, k.ld_param("stride")?);
        k.line(format!("mad.lo.u32 {tmp}, {row}, {heads}, {head};"));
        k.line(format!("mul.lo.u32 {tmp}, {tmp}, {stride};"));
        k.line(format!("mad.wide.u32 {sc_addr}, {tmp}, 4, {scores};"));
        k.label("score_loop")?;
        k.line(format!("setp.ge.u32 {more}, {pos}, {len};"));
        k.line(format!("@{more} bra score_done;"));
        k.line(format!("mad.wide.u32 {addr}, {pos}, 4, {sc_addr};"));
        k.line(format!("ld.global.f32 {score}, [{addr}];"));
    }
    k.line(format!("shl.b32 {tmp}, {pos}, 2;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {sbase};"));
    k.line(format!("st.shared.f32 [{tmp}], {score};"));
    k.line(format!("max.f32 {maxv}, {maxv}, {score};"));
    k.line(format!("add.u32 {pos}, {pos}, 128;"));
    k.line("bra score_loop;");
    k.label("score_done")?;
    let regs = ReduceRegs {
        bits: r(&mut k),
        other_bits: r(&mut k),
        other: f(&mut k),
        tmp,
        wid,
        red,
        leader,
    };
    emit_block_reduce(&mut k, &regs, maxv, true, 0);
    // exp(score - max) in place, thread partial sums (ex2 of x log2 e)
    k.line("bar.sync 0;");
    k.line(format!("mov.b32 {sum}, 0f00000000;"));
    k.line(format!("mov.u32 {pos}, {tid};"));
    k.label("exp_loop")?;
    k.line(format!("setp.ge.u32 {more}, {pos}, {len};"));
    k.line(format!("@{more} bra exp_done;"));
    k.line(format!("shl.b32 {tmp}, {pos}, 2;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {sbase};"));
    k.line(format!("ld.shared.f32 {acc}, [{tmp}];"));
    k.line(format!("sub.rn.f32 {acc}, {acc}, {maxv};"));
    k.line(format!("mul.rn.f32 {acc}, {acc}, 0f3FB8AA3B;"));
    k.line(format!("ex2.approx.ftz.f32 {acc}, {acc};"));
    k.line(format!("st.shared.f32 [{tmp}], {acc};"));
    k.line(format!("add.rn.f32 {sum}, {sum}, {acc};"));
    k.line(format!("add.u32 {pos}, {pos}, 128;"));
    k.line("bra exp_loop;");
    k.label("exp_done")?;
    emit_block_reduce(&mut k, &regs, sum, false, 16);

    // output: thread `i < 64` takes dimension i over the positions in order, tile by tile
    k.line("bar.sync 0;");
    k.line(format!("mov.b32 {acc}, 0f00000000;"));
    k.line(format!("mov.u32 {tile}, 0;"));
    let (read_off, write_off) = (r(&mut k), r(&mut k));
    k.line(format!("mov.u32 {read_off}, 0;"));
    k.line(format!(
        "mov.u32 {write_off}, {};",
        (VALUE_STAGES - 1) * VALUE_TILE_BYTES
    ));
    let (count, index, probability_at, value_at) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let wrap = p(&mut k);
    k.label("tile_loop")?;
    k.line(format!("setp.ge.u32 {more}, {tile}, {tiles};"));
    k.line(format!("@{more} bra tile_done;"));
    k.line(format!("cp.async.wait_group {};", VALUE_STAGES - 2));
    k.line("bar.sync 0;");
    // the tile VALUE_STAGES - 1 ahead (an empty group past the last)
    k.line(format!("add.u32 {index}, {tile}, {};", VALUE_STAGES - 1));
    issue(&mut k, index, write_off);
    k.line(format!("@!{computes} bra tile_next;"));
    k.line(format!("mul.lo.u32 {index}, {tile}, {VALUE_TILE};"));
    k.line(format!("sub.u32 {count}, {len}, {index};"));
    k.line(format!("min.u32 {count}, {count}, {VALUE_TILE};"));
    k.line(format!("shl.b32 {probability_at}, {index}, 2;"));
    k.line(format!(
        "add.u32 {probability_at}, {probability_at}, {sbase};"
    ));
    k.line(format!("shl.b32 {value_at}, {tid}, 1;"));
    k.line(format!("add.u32 {value_at}, {value_at}, {read_off};"));
    k.line(format!("add.u32 {value_at}, {value_at}, {sbase};"));
    k.line(format!("add.u32 {value_at}, {value_at}, {tiles_at};"));
    // four positions a round: the loads of the round are issued together, the products still fold into `acc` one
    // position after another in ascending order
    let probabilities: Vec<_> = (0..4).map(|_| f(&mut k)).collect();
    let values: Vec<_> = (0..4).map(|_| f(&mut k)).collect();
    let halves: Vec<_> = (0..4).map(|_| k.reg(RegClass::B16)).collect();
    k.label("pos_loop4")?;
    k.line(format!("setp.lt.u32 {more}, {count}, 4;"));
    k.line(format!("@{more} bra pos_loop;"));
    k.line(format!(
        "ld.shared.v4.f32 {{{},{},{},{}}}, [{probability_at}];",
        probabilities[0], probabilities[1], probabilities[2], probabilities[3]
    ));
    for j in 0..4usize {
        k.line(format!(
            "ld.shared.b16 {}, [{value_at}+{}];",
            halves[j],
            128 * j
        ));
        k.line(format!("cvt.f32.f16 {}, {};", values[j], halves[j]));
    }
    for j in 0..4usize {
        k.line(format!(
            "fma.rn.f32 {acc}, {}, {}, {acc};",
            probabilities[j], values[j]
        ));
    }
    k.line(format!("add.u32 {probability_at}, {probability_at}, 16;"));
    k.line(format!("add.u32 {value_at}, {value_at}, 512;"));
    k.line(format!("sub.u32 {count}, {count}, 4;"));
    k.line("bra pos_loop4;");
    k.label("pos_loop")?;
    k.line(format!("setp.eq.u32 {more}, {count}, 0;"));
    k.line(format!("@{more} bra tile_next;"));
    k.line(format!("ld.shared.f32 {vv}, [{probability_at}];"));
    k.line(format!("ld.shared.b16 {half}, [{value_at}];"));
    k.line(format!("cvt.f32.f16 {score}, {half};"));
    k.line(format!("fma.rn.f32 {acc}, {vv}, {score}, {acc};"));
    k.line(format!("add.u32 {probability_at}, {probability_at}, 4;"));
    k.line(format!("add.u32 {value_at}, {value_at}, 128;"));
    k.line(format!("sub.u32 {count}, {count}, 1;"));
    k.line("bra pos_loop;");
    k.label("tile_next")?;
    k.line(format!(
        "add.u32 {read_off}, {read_off}, {VALUE_TILE_BYTES};"
    ));
    k.line(format!(
        "setp.eq.u32 {wrap}, {read_off}, {};",
        VALUE_STAGES * VALUE_TILE_BYTES
    ));
    k.line(format!("@{wrap} mov.u32 {read_off}, 0;"));
    k.line(format!(
        "add.u32 {write_off}, {write_off}, {VALUE_TILE_BYTES};"
    ));
    k.line(format!(
        "setp.eq.u32 {wrap}, {write_off}, {};",
        VALUE_STAGES * VALUE_TILE_BYTES
    ));
    k.line(format!("@{wrap} mov.u32 {write_off}, 0;"));
    k.line(format!("add.u32 {tile}, {tile}, 1;"));
    k.line("bra tile_loop;");
    k.label("tile_done")?;
    k.line("cp.async.wait_group 0;");
    k.line(format!("@!{computes} ret;"));
    k.line(format!("div.rn.f32 {acc}, {acc}, {sum};"));
    k.line(format!("mul.lo.u32 {tmp}, {row}, {width};"));
    k.line(format!("mad.lo.u32 {tmp}, {head}, 64, {tmp};"));
    k.line(format!("add.u32 {tmp}, {tmp}, {tid};"));
    k.line(format!("cvt.rn.f16.f32 {half}, {acc};"));
    k.line(format!("mad.wide.u32 {addr}, {tmp}, 2, {out};"));
    k.line(format!("st.global.b16 [{addr}], {half};"));
    k.line("ret;");
    k.finish()
}

/// The launch of `kv_attend_f16` for `rows` rows of `heads` heads.
#[must_use]
pub fn kv_attend_launch_config(rows: u32, heads: u32) -> Option<LaunchConfig> {
    kv_attention_launch_config(rows, heads)
}

/// Builds `kv_store_f16`: row `r` of an `f32` matrix (`w` columns) rounded to `f16` into position `row_pos[r]` of seat
/// `row_slot[r]` of a cache (element `slot * slot_stride + pos * w + col`), for the keys (`ctaid.z` 0) and the values
/// (`ctaid.z` 1) in one launch. Parameters `src_keys, src_values, dst_keys, dst_values, row_slot, row_pos`, `w`,
/// `slot_stride`; block 256, grid `(ceil(w / 256), rows, 2)`.
///
/// # Errors
/// Only a builder error.
pub fn kv_store_f16(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "kv_store_f16")?;
    k.exact_block([256, 1, 1])?;
    for name in [
        "src_keys",
        "src_values",
        "dst_keys",
        "dst_values",
        "row_slot",
        "row_pos",
    ] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["w", "slot_stride"] {
        k.param(name, ArgKind::U32)?;
    }
    let (src_keys, src_values, dst_keys, dst_values, row_slot, row_pos) = (
        k.ld_param("src_keys")?,
        k.ld_param("src_values")?,
        k.ld_param("dst_keys")?,
        k.ld_param("dst_values")?,
        k.ld_param("row_slot")?,
        k.ld_param("row_pos")?,
    );
    let (w, slot_stride) = (k.ld_param("w")?, k.ld_param("slot_stride")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (tid, col, row, slot, pos, off, which) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (outside, values) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    let (a, o, src, dst) = (
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    let (v, h) = (k.reg(RegClass::F32), k.reg(RegClass::B16));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {col}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {col}, {col}, 256, {tid};"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    k.line(format!("mov.u32 {which}, %ctaid.z;"));
    k.line(format!("setp.ge.u32 {outside}, {col}, {w};"));
    k.line(format!("@{outside} ret;"));
    k.line(format!("setp.ne.u32 {values}, {which}, 0;"));
    k.line(format!(
        "selp.b64 {src}, {src_values}, {src_keys}, {values};"
    ));
    k.line(format!(
        "selp.b64 {dst}, {dst_values}, {dst_keys}, {values};"
    ));
    k.line(format!("mad.wide.u32 {a}, {row}, 4, {row_slot};"));
    k.line(format!("ld.global.u32 {slot}, [{a}];"));
    k.line(format!("mad.wide.u32 {a}, {row}, 4, {row_pos};"));
    k.line(format!("ld.global.u32 {pos}, [{a}];"));
    k.line(format!("mad.lo.u32 {off}, {row}, {w}, {col};"));
    k.line(format!("mad.wide.u32 {a}, {off}, 4, {src};"));
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    k.line(format!("cvt.rn.f16.f32 {h}, {v};"));
    k.line(format!("mul.lo.u32 {off}, {slot}, {slot_stride};"));
    k.line(format!("mad.lo.u32 {off}, {pos}, {w}, {off};"));
    k.line(format!("add.u32 {off}, {off}, {col};"));
    k.line(format!("mad.wide.u32 {o}, {off}, 2, {dst};"));
    k.line(format!("st.global.b16 [{o}], {h};"));
    k.line("ret;");
    k.finish()
}

/// Builds `rows_gather_f32`: `dst[i] = src[ids[i]]` for rows of `w` `f32`. Parameters `src, dst, ids`, `w`; block 256,
/// grid `(ceil(w / 256), rows, 1)`.
///
/// # Errors
/// Only a builder error.
pub fn rows_gather_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "rows_gather_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["src", "dst", "ids"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("w", ArgKind::U32)?;
    let (src, dst, ids, w) = (
        k.ld_param("src")?,
        k.ld_param("dst")?,
        k.ld_param("ids")?,
        k.ld_param("w")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (tid, col, row, id, off) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let outside = k.reg(RegClass::Pred);
    let (a, o) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let v = k.reg(RegClass::F32);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {col}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {col}, {col}, 256, {tid};"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    k.line(format!("setp.ge.u32 {outside}, {col}, {w};"));
    k.line(format!("@{outside} ret;"));
    k.line(format!("mad.wide.u32 {a}, {row}, 4, {ids};"));
    k.line(format!("ld.global.u32 {id}, [{a}];"));
    k.line(format!("mad.lo.u32 {off}, {id}, {w}, {col};"));
    k.line(format!("mad.wide.u32 {a}, {off}, 4, {src};"));
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    k.line(format!("mad.lo.u32 {off}, {row}, {w}, {col};"));
    k.line(format!("mad.wide.u32 {o}, {off}, 4, {dst};"));
    k.line(format!("st.global.f32 [{o}], {v};"));
    k.line("ret;");
    k.finish()
}

/// The CPU definition of `gelu_erf_f32` in `f64` (the exact `0.5 x (1 + erf(x / sqrt 2))`).
#[must_use]
pub fn gelu_reference(x: f64) -> f64 {
    // erf by its Taylor series for small arguments and the continued complement beyond: accurate to 1e-15
    fn erf(x: f64) -> f64 {
        let a = x.abs();
        let value = if a < 3.0 {
            let mut term = a;
            let mut sum = a;
            for n in 1..80 {
                term *= -a * a / f64::from(n);
                sum += term / f64::from(2 * n + 1);
            }
            sum * 2.0 / std::f64::consts::PI.sqrt()
        } else {
            // erfc by the Laplace continued fraction
            let mut f = 0.0;
            for n in (1..60).rev() {
                f = f64::from(n) / 2.0 / (a + f);
            }
            1.0 - (-a * a).exp() / (std::f64::consts::PI.sqrt() * (a + f))
        };
        if x < 0.0 { -value } else { value }
    }
    0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_whisper_kernels_build() {
        for kernel in [
            layer_norm_f32(Target::Sm121a, false),
            layer_norm_f32(Target::Sm121a, true),
            gelu_erf_f32(Target::Sm121a),
            bias_add_f32(Target::Sm121a),
            im2col3_f32(Target::Sm121a),
            embedding_gather_f16_f32(Target::Sm121a),
            kv_attention_f16(Target::Sm121a, 64),
            kv_scores_f16(Target::Sm121a),
            kv_attend_f16(Target::Sm121a),
            kv_scores_f16(Target::Sm86),
            kv_attend_f16(Target::Sm86),
        ] {
            assert!(kernel.is_ok());
        }
        assert!(kv_attention_f16(Target::Sm121a, 128).is_err());
    }

    #[test]
    fn the_gelu_reference_is_the_exact_function() {
        assert!((gelu_reference(0.0)).abs() < 1e-15);
        // gelu(1) = 0.5 (1 + erf(1 / sqrt 2)) = 0.841344746...
        assert!((gelu_reference(1.0) - 0.841_344_746_068_543).abs() < 1e-12);
        assert!((gelu_reference(-1.0) + 0.158_655_253_931_457).abs() < 1e-12);
        assert!(gelu_reference(-40.0).abs() < 1e-300 || gelu_reference(-40.0) == 0.0);
    }

    #[test]
    fn the_launches_cover_their_rows() {
        assert_eq!(
            layer_norm_launch_config(7).expect("a launch").grid,
            [7, 1, 1]
        );
        assert_eq!(
            gather_launch_config(3, 513).expect("a launch").grid,
            [3, 3, 1]
        );
        assert_eq!(
            kv_attention_launch_config(4, 8).expect("a launch").grid,
            [4, 8, 1]
        );
        assert!(layer_norm_launch_config(0).is_none());
        assert_eq!(
            kv_scores_launch_config(2, 20, 1500).expect("a launch").grid,
            [12, 20, 2]
        );
        assert_eq!(
            kv_attend_launch_config(4, 8).expect("a launch").grid,
            [4, 8, 1]
        );
        assert!(kv_scores_launch_config(1, 20, 0).is_none());
    }
}
