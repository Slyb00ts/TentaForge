// =============================================================================
// File: vision_kernels.rs
// Description: The element-wise kernels of the Qwen3-VL vision tower on NVIDIA (ADR-0065): the learned position table
//              interpolated bilinearly into the patch embeddings, the two-section vision rotary fused with the split of
//              the fused product into padded half-precision query, key and value planes, the tanh-form GELU, and the
//              compaction of the padded attention output.
// Example: let kernel = vision_kernels::rotary_split_f16(Target::Sm86)?;
// =============================================================================

//! **Arithmetic.** Every kernel computes in `f32`; a value is rounded to `f16` once, at the store that feeds the next
//! product. The position blend is `a (1 - dx)(1 - dy) + b dx (1 - dy) + c (1 - dx) dy + d dx dy` over the four table
//! rows the host names for each patch; the rotary takes its cosines and sines from a host table built in binary64; the
//! GELU is `x / (1 + exp(-2 u))` with `u = sqrt(2 / pi) (x + 0.044715 x^3)`, which is `0.5 x (1 + tanh u)` written so
//! that neither tail overflows. A row's result depends on its own input alone.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Threads a block of the one-dimensional kernels.
const BLOCK: u32 = 256;

/// The launch of a one-dimensional kernel over `n` elements.
#[must_use]
pub fn elements_launch_config(n: u32) -> Option<LaunchConfig> {
    (n > 0).then_some(LaunchConfig {
        grid: [n.div_ceil(BLOCK), 1, 1],
        block: [BLOCK, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The launch of [`pos_add_f32`]: one block row per patch, `hidden` columns.
#[must_use]
pub fn pos_add_launch_config(patches: u32, hidden: u32) -> Option<LaunchConfig> {
    (patches > 0 && hidden > 0).then_some(LaunchConfig {
        grid: [hidden.div_ceil(BLOCK), patches, 1],
        block: [BLOCK, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Builds `vision_pos_add_f32`: `x[t][c] += blend of four table rows` for `patches` rows of `hidden` columns. Parameters
/// `x` (`f32`, in place), `table` (`f32`, `side * side` rows of `hidden`), `coords` (24 bytes a patch: `y0, y1, x0, x1`
/// as `u32`, then `dy, dx` as `f32`), `hidden`, `side`. Block 256, launch [`pos_add_launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn pos_add_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vision_pos_add_f32")?;
    k.exact_block([BLOCK, 1, 1])?;
    for name in ["x", "table", "coords"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["hidden", "side"] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, table, coords) = (
        k.ld_param("x")?,
        k.ld_param("table")?,
        k.ld_param("coords")?,
    );
    let (hidden, side) = (k.ld_param("hidden")?, k.ld_param("side")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (tid, c, t, past) = (r(&mut k), r(&mut k), r(&mut k), k.reg(RegClass::Pred));
    let (y0, y1, x0, x1) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (dy, dx, wy0, wx0) = (fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k));
    let (rec, a) = (rd(&mut k), rd(&mut k));
    let (idx, row) = (r(&mut k), r(&mut k));
    let (va, vb, vc, vd, acc, term) = (
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {c}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {c}, {c}, {BLOCK}, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {c}, {hidden};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mov.u32 {t}, %ctaid.y;"));
    k.line(format!("mad.wide.u32 {rec}, {t}, 24, {coords};"));
    k.line(format!("ld.global.u32 {y0}, [{rec}];"));
    k.line(format!("ld.global.u32 {y1}, [{rec}+4];"));
    k.line(format!("ld.global.u32 {x0}, [{rec}+8];"));
    k.line(format!("ld.global.u32 {x1}, [{rec}+12];"));
    k.line(format!("ld.global.f32 {dy}, [{rec}+16];"));
    k.line(format!("ld.global.f32 {dx}, [{rec}+20];"));
    k.line(format!("sub.rn.f32 {wy0}, 0f3F800000, {dy};"));
    k.line(format!("sub.rn.f32 {wx0}, 0f3F800000, {dx};"));
    // the four rows: (y, x) -> table[(y * side + x) * hidden + c]
    for (yr, xr, value) in [(y0, x0, va), (y0, x1, vb), (y1, x0, vc), (y1, x1, vd)] {
        k.line(format!("mad.lo.u32 {row}, {yr}, {side}, {xr};"));
        k.line(format!("mad.lo.u32 {idx}, {row}, {hidden}, {c};"));
        k.line(format!("mad.wide.u32 {a}, {idx}, 4, {table};"));
        k.line(format!("ld.global.f32 {value}, [{a}];"));
    }
    k.line(format!("mul.rn.f32 {term}, {wx0}, {wy0};"));
    k.line(format!("mul.rn.f32 {acc}, {va}, {term};"));
    k.line(format!("mul.rn.f32 {term}, {dx}, {wy0};"));
    k.line(format!("fma.rn.f32 {acc}, {vb}, {term}, {acc};"));
    k.line(format!("mul.rn.f32 {term}, {wx0}, {dy};"));
    k.line(format!("fma.rn.f32 {acc}, {vc}, {term}, {acc};"));
    k.line(format!("mul.rn.f32 {term}, {dx}, {dy};"));
    k.line(format!("fma.rn.f32 {acc}, {vd}, {term}, {acc};"));
    k.line(format!("mad.lo.u32 {idx}, {t}, {hidden}, {c};"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 4, {x};"));
    k.line(format!("ld.global.f32 {term}, [{a}];"));
    k.line(format!("add.rn.f32 {term}, {term}, {acc};"));
    k.line(format!("st.global.f32 [{a}], {term};"));
    k.line("ret;");
    k.finish()
}

/// Builds `vision_rotary_split_f16`: the fused product `qkv` (`f32`, `[patch][3 * heads * head_dim]`, queries then keys
/// then values) split into the half-precision planes `q`, `k`, `v` (`[patch][heads][padded]`, the columns from
/// `head_dim` to `padded` zero). Queries and keys are rotated in pairs `(j, j + head_dim / 2)`: pair `j` below
/// `head_dim / 4` takes the patch's grid row as its position and index `j`, the others the grid column and index
/// `j - head_dim / 4`, the angle's cosine and sine read from `cs` (`[position][head_dim / 4]` of `(cos, sin)`).
/// Parameters `qkv, cs, coords` (`u32` row and column a patch), `q, k, v`, `total` (`patches * heads * padded`),
/// `heads`, `head_dim`, `padded`. Block 256, launch [`elements_launch_config`] over `total`.
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn rotary_split_f16(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vision_rotary_split_f16")?;
    k.exact_block([BLOCK, 1, 1])?;
    for name in ["qkv", "cs", "coords", "q", "k", "v"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["total", "heads", "head_dim", "padded"] {
        k.param(name, ArgKind::U32)?;
    }
    let (qkv, cs, coords) = (k.ld_param("qkv")?, k.ld_param("cs")?, k.ld_param("coords")?);
    let (qo, ko, vo) = (k.ld_param("q")?, k.ld_param("k")?, k.ld_param("v")?);
    let (total, heads, head_dim, padded) = (
        k.ld_param("total")?,
        k.ld_param("heads")?,
        k.ld_param("head_dim")?,
        k.ld_param("padded")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (tid, idx, per_tok, tok, rem, h, d) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (past, pad_col, low_half, in_rows) = (p(&mut k), p(&mut k), p(&mut k), p(&mut k));
    let (hidden, base, half, sec, j, pos, kk, row, col, tmp) = (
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
    let (a, dst, rec, csa) = (rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k));
    let (cosv, sinv, xa, xb, o1, o2, vv) = (
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
    );
    let hv = k.reg(RegClass::B16);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, {BLOCK}, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {total};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mul.lo.u32 {per_tok}, {heads}, {padded};"));
    k.line(format!("div.u32 {tok}, {idx}, {per_tok};"));
    k.line(format!("mul.lo.u32 {rem}, {tok}, {per_tok};"));
    k.line(format!("sub.u32 {rem}, {idx}, {rem};"));
    k.line(format!("div.u32 {h}, {rem}, {padded};"));
    k.line(format!("mul.lo.u32 {d}, {h}, {padded};"));
    k.line(format!("sub.u32 {d}, {rem}, {d};"));
    // the three output addresses of this element
    k.line(format!("setp.ge.u32 {pad_col}, {d}, {head_dim};"));
    k.line(format!("mov.b16 {hv}, 0;"));
    k.line(format!("mad.wide.u32 {dst}, {idx}, 2, {qo};"));
    k.line(format!("@{pad_col} st.global.b16 [{dst}], {hv};"));
    k.line(format!("mad.wide.u32 {dst}, {idx}, 2, {ko};"));
    k.line(format!("@{pad_col} st.global.b16 [{dst}], {hv};"));
    k.line(format!("mad.wide.u32 {dst}, {idx}, 2, {vo};"));
    k.line(format!("@{pad_col} st.global.b16 [{dst}], {hv};"));
    k.line(format!("@{pad_col} ret;"));
    // value: a plain copy
    k.line(format!("mul.lo.u32 {hidden}, {heads}, {head_dim};"));
    k.line(format!("mul.lo.u32 {base}, {tok}, {hidden};"));
    k.line(format!("mul.lo.u32 {base}, {base}, 3;"));
    k.line(format!("mad.lo.u32 {base}, {h}, {head_dim}, {base};"));
    k.line(format!("shl.b32 {tmp}, {hidden}, 1;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {base};"));
    k.line(format!("add.u32 {tmp}, {tmp}, {d};"));
    k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {qkv};"));
    k.line(format!("ld.global.f32 {vv}, [{a}];"));
    k.line(format!("cvt.rn.f16.f32 {hv}, {vv};"));
    k.line(format!("st.global.b16 [{dst}], {hv};"));
    // rotary index and position
    k.line(format!("shr.u32 {half}, {head_dim}, 1;"));
    k.line(format!("shr.u32 {sec}, {head_dim}, 2;"));
    k.line(format!("setp.lt.u32 {low_half}, {d}, {half};"));
    k.line(format!("sub.u32 {j}, {d}, {half};"));
    k.line(format!("selp.u32 {j}, {d}, {j}, {low_half};"));
    k.line(format!("mad.wide.u32 {rec}, {tok}, 8, {coords};"));
    k.line(format!("ld.global.u32 {row}, [{rec}];"));
    k.line(format!("ld.global.u32 {col}, [{rec}+4];"));
    k.line(format!("setp.lt.u32 {in_rows}, {j}, {sec};"));
    k.line(format!("selp.u32 {pos}, {row}, {col}, {in_rows};"));
    k.line(format!("sub.u32 {kk}, {j}, {sec};"));
    k.line(format!("selp.u32 {kk}, {j}, {kk}, {in_rows};"));
    k.line(format!("mad.lo.u32 {tmp}, {pos}, {sec}, {kk};"));
    k.line(format!("mad.wide.u32 {csa}, {tmp}, 8, {cs};"));
    k.line(format!("ld.global.f32 {cosv}, [{csa}];"));
    k.line(format!("ld.global.f32 {sinv}, [{csa}+4];"));
    for (source_offset_hidden, out) in [(false, qo), (true, ko)] {
        // the pair's two inputs: positions j and j + half of the head
        k.line(format!("add.u32 {tmp}, {base}, {j};"));
        if source_offset_hidden {
            k.line(format!("add.u32 {tmp}, {tmp}, {hidden};"));
        }
        k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {qkv};"));
        k.line(format!("ld.global.f32 {xa}, [{a}];"));
        k.line(format!("mad.wide.u32 {a}, {half}, 4, {a};"));
        k.line(format!("ld.global.f32 {xb}, [{a}];"));
        // low half: a cos - b sin; high half: a sin + b cos
        k.line(format!("mul.rn.f32 {o1}, {xa}, {cosv};"));
        k.line(format!("mul.rn.f32 {o2}, {xb}, {sinv};"));
        k.line(format!("sub.rn.f32 {o1}, {o1}, {o2};"));
        k.line(format!("mul.rn.f32 {o2}, {xa}, {sinv};"));
        k.line(format!("fma.rn.f32 {o2}, {xb}, {cosv}, {o2};"));
        k.line(format!("selp.f32 {o1}, {o1}, {o2}, {low_half};"));
        k.line(format!("cvt.rn.f16.f32 {hv}, {o1};"));
        k.line(format!("mad.wide.u32 {dst}, {idx}, 2, {out};"));
        k.line(format!("st.global.b16 [{dst}], {hv};"));
    }
    k.line("ret;");
    k.finish()
}

/// Builds `vision_gelu_tanh_f16`: `y[i] = f16(gelu_tanh(x[i]))` for `n` elements. Parameters `x` (`f32`), `y` (`f16`),
/// `n`. Block 256, launch [`elements_launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn gelu_tanh_f16(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vision_gelu_tanh_f16")?;
    k.exact_block([BLOCK, 1, 1])?;
    for name in ["x", "y"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("n", ArgKind::U32)?;
    let (x, y, n) = (k.ld_param("x")?, k.ld_param("y")?, k.ld_param("n")?);
    let (tid, idx) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    let (past, a) = (k.reg(RegClass::Pred), k.reg(RegClass::B64));
    let (v, u, e) = (
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
    );
    let h = k.reg(RegClass::B16);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, {BLOCK}, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {n};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 4, {x};"));
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    // u = sqrt(2/pi) (x + 0.044715 x^3); the result is x / (1 + exp(-2u))
    k.line(format!("mul.rn.f32 {u}, {v}, {v};"));
    k.line(format!("fma.rn.f32 {u}, {u}, 0f3D372713, 0f3F800000;"));
    k.line(format!("mul.rn.f32 {u}, {u}, {v};"));
    k.line(format!("mul.rn.f32 {u}, {u}, 0f3F4C422A;"));
    // the exponent of the base-2 power: -2 u log2(e)
    k.line(format!("mul.rn.f32 {u}, {u}, 0fC038AA3B;"));
    k.line(format!("ex2.approx.ftz.f32 {e}, {u};"));
    k.line(format!("add.rn.f32 {e}, {e}, 0f3F800000;"));
    k.line(format!("rcp.rn.f32 {e}, {e};"));
    k.line(format!("mul.rn.f32 {e}, {e}, {v};"));
    k.line(format!("cvt.rn.f16.f32 {h}, {e};"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 2, {y};"));
    k.line(format!("st.global.b16 [{a}], {h};"));
    k.line("ret;");
    k.finish()
}

/// Builds `vision_compact_f16`: the attention output `x` (`f32`, `[patch][heads][padded]`) to `y` (`f16`,
/// `[patch][heads * head_dim]`), the padding columns dropped. Parameters `x`, `y`, `total` (`patches * heads *
/// head_dim`), `heads`, `head_dim`, `padded`. Block 256, launch [`elements_launch_config`] over `total`.
///
/// # Errors
/// Only a builder error.
pub fn compact_f16(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vision_compact_f16")?;
    k.exact_block([BLOCK, 1, 1])?;
    for name in ["x", "y"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["total", "heads", "head_dim", "padded"] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, y) = (k.ld_param("x")?, k.ld_param("y")?);
    let (total, heads, head_dim, padded) = (
        k.ld_param("total")?,
        k.ld_param("heads")?,
        k.ld_param("head_dim")?,
        k.ld_param("padded")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (tid, idx, hidden, tok, rem, h, d, src) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (past, a) = (k.reg(RegClass::Pred), k.reg(RegClass::B64));
    let v = k.reg(RegClass::F32);
    let hv = k.reg(RegClass::B16);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, {BLOCK}, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {total};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mul.lo.u32 {hidden}, {heads}, {head_dim};"));
    k.line(format!("div.u32 {tok}, {idx}, {hidden};"));
    k.line(format!("mul.lo.u32 {rem}, {tok}, {hidden};"));
    k.line(format!("sub.u32 {rem}, {idx}, {rem};"));
    k.line(format!("div.u32 {h}, {rem}, {head_dim};"));
    k.line(format!("mul.lo.u32 {d}, {h}, {head_dim};"));
    k.line(format!("sub.u32 {d}, {rem}, {d};"));
    k.line(format!("mad.lo.u32 {src}, {tok}, {heads}, {h};"));
    k.line(format!("mad.lo.u32 {src}, {src}, {padded}, {d};"));
    k.line(format!("mad.wide.u32 {a}, {src}, 4, {x};"));
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    k.line(format!("cvt.rn.f16.f32 {hv}, {v};"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 2, {y};"));
    k.line(format!("st.global.b16 [{a}], {hv};"));
    k.line("ret;");
    k.finish()
}

/// Builds `vision_region_scatter_f16`: `total` half values of `rows` consecutive rows (`width` values each, from `src`) laid into
/// the region pool's blocks of 16 rows: row `r` is logical row `offset + r` of the run, in block `table[(offset + r) / 16]` at row
/// `(offset + r) % 16` of it, so the pool is `[block][16][width]`. Parameters `src` (`f16`), `pool` (`f16`), `table` (`u32`), `offset`,
/// `total`, `width`. Block 256, launch [`elements_launch_config`] over `total`.
///
/// # Errors
/// Only a builder error.
pub fn region_scatter_f16(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vision_region_scatter_f16")?;
    k.exact_block([BLOCK, 1, 1])?;
    for name in ["src", "pool", "table"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["offset", "total", "width"] {
        k.param(name, ArgKind::U32)?;
    }
    let (src, pool, table) = (
        k.ld_param("src")?,
        k.ld_param("pool")?,
        k.ld_param("table")?,
    );
    let (offset, total, width) = (
        k.ld_param("offset")?,
        k.ld_param("total")?,
        k.ld_param("width")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (tid, idx, row, col, logical, slot, block, within) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (past, a, d, element) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    let h = k.reg(RegClass::B16);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, {BLOCK}, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {total};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("div.u32 {row}, {idx}, {width};"));
    k.line(format!("mul.lo.u32 {col}, {row}, {width};"));
    k.line(format!("sub.u32 {col}, {idx}, {col};"));
    k.line(format!("add.u32 {logical}, {offset}, {row};"));
    k.line(format!("shr.u32 {slot}, {logical}, 4;"));
    k.line(format!("and.b32 {within}, {logical}, 15;"));
    k.line(format!("mad.wide.u32 {a}, {slot}, 4, {table};"));
    k.line(format!("ld.global.u32 {block}, [{a}];"));
    k.line(format!("shl.b32 {block}, {block}, 4;"));
    k.line(format!("add.u32 {block}, {block}, {within};"));
    k.line(format!("mul.wide.u32 {element}, {block}, {width};"));
    k.line(format!("cvt.u64.u32 {a}, {col};"));
    k.line(format!("add.u64 {element}, {element}, {a};"));
    k.line(format!("shl.b64 {element}, {element}, 1;"));
    k.line(format!("add.u64 {d}, {element}, {pool};"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 2, {src};"));
    k.line(format!("ld.global.b16 {h}, [{a}];"));
    k.line(format!("st.global.b16 [{d}], {h};"));
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_vision_kernels_build_for_both_targets() {
        for target in [Target::Sm86, Target::Sm121a] {
            for kernel in [
                pos_add_f32(target),
                rotary_split_f16(target),
                gelu_tanh_f16(target),
                compact_f16(target),
                region_scatter_f16(target),
            ] {
                let kernel = kernel.expect("builds");
                assert_eq!(kernel.descriptor.bounds.exact_block, Some([BLOCK, 1, 1]));
            }
        }
    }

    #[test]
    fn the_launches_cover_every_element() {
        assert_eq!(
            elements_launch_config(257).expect("a launch").grid,
            [2, 1, 1]
        );
        assert_eq!(
            pos_add_launch_config(100, 1152).expect("a launch").grid,
            [5, 100, 1]
        );
        assert!(elements_launch_config(0).is_none());
        assert!(pos_add_launch_config(0, 8).is_none());
    }
}
