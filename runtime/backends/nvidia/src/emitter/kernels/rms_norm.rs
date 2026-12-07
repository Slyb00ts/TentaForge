// =============================================================================
// File: rms_norm.rs
// Description: Row-wise RMS normalisation, `y = x * (1 / sqrt(mean(x^2) + eps)) * gain`, `f32` in and out, one
//              block a row. The gain is the `f32` vector the loader hands over (a zero-centred checkpoint has
//              its `1 +` folded in there). The reduction order is fixed by the kernel alone, so a row's bits do
//              not depend on the other rows, on `M` or on the grid.
// Example: rms_norm_f32(Target::Sm121a)?
// =============================================================================

//! **Order** (the CPU reference [`rms_norm_reference`] repeats it step for step): thread `t` of 256 sums
//! `x[i]^2` over `i = t, t + 256, ...` in ascending order (a `mul.rn` then an `add.rn`, never a fused
//! multiply-add); each warp folds its 32 partials by the butterfly `shfl.sync.bfly` with offsets 16, 8, 4, 2,
//! 1; the eight warp sums are added in ascending warp order; the mean is a `div.rn` by `float(W)`, then
//! `add.rn eps`, `sqrt.rn`, `div.rn 1 / root`; each element is `(x * inverse) * gain` by two `mul.rn`.
//! No atomics, no split of a row over blocks, no dependence on `M`.
//!
//! **Launch**: block `(256, 1, 1)`, grid `(M, 1, 1)`; `W >= 1`, rows contiguous (`W` elements apart).

use crate::emitter::{EmitError, KernelBuilder, KernelPrelude, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Threads a row uses; the reference's order depends on it.
pub const RMS_THREADS: usize = 256;

/// Elements a thread loads before it uses them (the order of the sums does not depend on it), in every norm but the one after a residual add.
const RMS_UNROLL: usize = 4;

/// Elements a thread of the norm after a residual add loads before it uses them: the 20 of a 5,120-wide row in one batch.
const RMS_ADD_UNROLL: usize = 24;

/// Builds `rms_norm_f32` for `target`.
///
/// # Errors
/// Only a builder error.
pub fn rms_norm_f32(target: Target) -> Result<PtxKernel, EmitError> {
    rms_kernel(target, None, Block::None, false, false, false, None)
}

/// Builds `add_rms_norm_f32` for `target`: `rms_norm_f32` of the row after `x += add` (the instructions of
/// `residual_add_f32`), the sum written back to `x`. Parameters `x, add, gain, y, w, eps`; launch [`launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn add_rms_norm_f32(target: Target) -> Result<PtxKernel, EmitError> {
    rms_kernel(target, None, Block::None, true, false, false, None)
}

/// Builds `rms_mxfp4_quantize_f32` (`residual` false) or `add_rms_mxfp4_quantize_f32` (true) for `target`: the row's
/// `rms_norm_f32` (after `x += add`, written back, when `residual`) quantised for the MXFP4 products as
/// `mxfp4_quantize_f32` quantises it (a warp holds the 32 elements of a block), the normed row never stored: the bits
/// of those kernels one after another. Parameters `x, [add,] gain, x_data, x_scale, w, eps`; `W` a multiple of 32;
/// launch [`launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn rms_mxfp4_quantize_f32(target: Target, residual: bool) -> Result<PtxKernel, EmitError> {
    rms_kernel(target, Some(residual), Block::Mx, false, false, false, None)
}

/// Builds `rms_nvfp4_quantize_f32` / `add_rms_nvfp4_quantize_f32`: as [`rms_mxfp4_quantize_f32`] for the NVFP4
/// products (two blocks of sixteen a warp, E4M3 scales as `nvfp4_quantize_f32` forms them).
///
/// # Errors
/// Only a builder error.
pub fn rms_nvfp4_quantize_f32(target: Target, residual: bool) -> Result<PtxKernel, EmitError> {
    rms_kernel(target, Some(residual), Block::Nv, false, false, false, None)
}

/// Builds `rms_q8_quantize_f32` / `add_rms_q8_quantize_f32`: as [`rms_mxfp4_quantize_f32`] for the Q8_0 products (a warp
/// holds the 32 elements of a block, codes and `f32` scales as `q8_quantize_f32` forms them), the normed row never
/// stored. Parameters `x, [add,] gain, x_codes, x_scale, w, eps`; `W` a multiple of 32; launch [`launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn rms_q8_quantize_f32(target: Target, residual: bool) -> Result<PtxKernel, EmitError> {
    rms_kernel(target, Some(residual), Block::Q8, false, false, false, None)
}

/// Builds `rms_fp8_quantize_f32` (`residual` false) or `add_rms_fp8_quantize_f32` (true) for `target`: the row's
/// `rms_norm_f32` (after `x += add`, written back, when `residual`) quantised for the E4M3 products as
/// [`super::q8_gemm::fp8_quantize_f32`] quantises it (one `f32` scale a row, `s = max(max|y| / 448, 1 / (448 * 512))`,
/// codes `y / s` through the saturating nearest-even encoder), the normed row never stored: the bits of those two
/// kernels one after another. Parameters `x, [add,] gain, x_codes, x_scale, w, eps`; `W` a multiple of 4 (at most
/// `256 * 4 * 1024`); launch [`launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn rms_fp8_quantize_f32(target: Target, residual: bool) -> Result<PtxKernel, EmitError> {
    rms_kernel(
        target,
        Some(residual),
        Block::Fp8,
        false,
        false,
        false,
        None,
    )
}

/// Builds `rms_fp8_quantize_bf16_f32` (`residual` false) or `add_rms_fp8_quantize_bf16_f32` (true) for `target`:
/// [`rms_fp8_quantize_f32`] **with the normed row written in BF16 too**, for a mixer whose products read both: E4M3
/// codes and, a BF16 product, the normed row rounded to BF16. One kernel in place of `residual_add_f32`,
/// `rms_norm_f32`, [`super::q8_gemm::fp8_quantize_f32`] and [`super::bf16_gemm::round_rows_bf16`] one after another,
/// and their bits: the sum is written back to `x`, each normed element is formed by the instructions of
/// `rms_norm_f32` (`x * (1 / sqrt(mean + eps))`, then `* gain`), rounded to nearest even (`cvt.rn.bf16.f32`, the
/// rounding `round_rows_bf16`'s `cvt.rn.bf16x2.f32` makes of each half) and stored to `y`, two bytes an element in
/// row order; the same `f32` value is what the row's peak is taken over and what is divided by the row's scale and
/// encoded. The normed `f32` row is never stored. Parameters `x, [add,] gain, x_codes, x_scale, y, w, eps`; `W` a
/// multiple of 4; launch [`launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn rms_fp8_quantize_bf16_f32(target: Target, residual: bool) -> Result<PtxKernel, EmitError> {
    rms_kernel(target, Some(residual), Block::Fp8, false, false, true, None)
}

/// The activation quantiser a fused norm feeds.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Block {
    None,
    Mx,
    Nv,
    Q8,
    Fp8,
}

/// Builds `rms_quantize_f32` (`residual` false) or `add_rms_quantize_f32` (true) for `target`: the row's
/// `rms_norm_f32` (after `x += add`, written back, the instructions of `residual_add_f32`, when `residual`)
/// quantised for the K-quant products as `kquant_quantize_f32` quantises it, the normed row never stored: the bits
/// of those kernels one after another. Parameters `x, [add,] gain, xq, xd, xa, w, eps`; `W` a multiple of 256;
/// launch [`launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn rms_quantize_f32(target: Target, residual: bool) -> Result<PtxKernel, EmitError> {
    rms_kernel(
        target,
        Some(residual),
        Block::None,
        false,
        false,
        false,
        None,
    )
}

/// Builds `rms_quantize_q8_f32` (`residual` false) or `add_rms_quantize_q8_f32` (true) for `target`: [`rms_quantize_f32`]
/// with the Q8_0 quantisation of the same normed row (`q8_quantize_f32`'s codes and scales) written beside the K-quant
/// one, for a layer whose products read both. Parameters `x, [add,] gain, xq, xd, xa, x_codes, x_scale, w, eps`; `W` a
/// multiple of 256; launch [`launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn rms_quantize_q8_f32(target: Target, residual: bool) -> Result<PtxKernel, EmitError> {
    rms_kernel(
        target,
        Some(residual),
        Block::None,
        false,
        true,
        false,
        None,
    )
}

/// Builds `all_reduce_add_rms_quantize_f32` for `target`: [`rms_quantize_f32`]'s residual form behind `exchange`, a
/// pair's all-reduce of the `add` rows run by the kernel's own blocks (each its row, `crate::tp::exchange`), so the sums
/// are the separate all-reduce's and the rows the separate kernel's, bit for bit. Parameters `x, add, gain, xq, xd, xa, w,
/// eps` and the prelude's; launch [`launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn add_rms_quantize_after_f32(
    target: Target,
    exchange: &KernelPrelude,
) -> Result<PtxKernel, EmitError> {
    rms_kernel(
        target,
        Some(true),
        Block::None,
        false,
        false,
        false,
        Some(exchange),
    )
}

/// `quantise` `None` for the plain norm, `Some(residual)` for the quantising one; `add_plain` the plain norm after a
/// residual add; `bf16` (the E4M3 quantiser alone) the normed row stored in BF16 beside its codes; `prelude` run ahead
/// of the norm ([`KernelPrelude`]).
#[allow(clippy::too_many_lines, clippy::fn_params_excessive_bools)]
fn rms_kernel(
    target: Target,
    quantise: Option<bool>,
    block: Block,
    add_plain: bool,
    q8: bool,
    bf16: bool,
    prelude: Option<&KernelPrelude>,
) -> Result<PtxKernel, EmitError> {
    let mx = block != Block::None;
    let name = match (quantise, block) {
        (Some(false), Block::Fp8) if bf16 => "rms_fp8_quantize_bf16_f32",
        (Some(true), Block::Fp8) if bf16 => "add_rms_fp8_quantize_bf16_f32",
        (Some(false), Block::None) if q8 => "rms_quantize_q8_f32",
        (Some(true), Block::None) if q8 => "add_rms_quantize_q8_f32",
        (None, _) if add_plain => "add_rms_norm_f32",
        (None, _) => "rms_norm_f32",
        (Some(false), Block::None) => "rms_quantize_f32",
        (Some(true), Block::None) => "add_rms_quantize_f32",
        (Some(false), Block::Mx) => "rms_mxfp4_quantize_f32",
        (Some(true), Block::Mx) => "add_rms_mxfp4_quantize_f32",
        (Some(false), Block::Nv) => "rms_nvfp4_quantize_f32",
        (Some(true), Block::Nv) => "add_rms_nvfp4_quantize_f32",
        (Some(false), Block::Q8) => "rms_q8_quantize_f32",
        (Some(true), Block::Q8) => "add_rms_q8_quantize_f32",
        (Some(false), Block::Fp8) => "rms_fp8_quantize_f32",
        (Some(true), Block::Fp8) => "add_rms_fp8_quantize_f32",
    };
    let residual = quantise == Some(true) || add_plain;
    let unroll = if add_plain {
        RMS_ADD_UNROLL
    } else {
        RMS_UNROLL
    };
    let name = match prelude {
        Some(_) => format!("all_reduce_{name}"),
        None => name.to_owned(),
    };
    let mut k = KernelBuilder::new(target, &name)?;
    k.exact_block([256, 1, 1])?;
    k.shared(if block == Block::Fp8 { 64 } else { 32 }, 0);
    let pointers: &[&str] = match (quantise, mx) {
        (None, _) if add_plain => &["x", "add", "gain", "y"],
        (None, _) => &["x", "gain", "y"],
        (Some(false), false) => &["x", "gain", "xq", "xd", "xa"],
        (Some(true), false) => &["x", "add", "gain", "xq", "xd", "xa"],
        (Some(false), true) => &["x", "gain", "xq", "xd"],
        (Some(true), true) => &["x", "add", "gain", "xq", "xd"],
    };
    for name in pointers {
        k.param(name, ArgKind::Ptr)?;
    }
    if q8 {
        k.param("x_codes", ArgKind::Ptr)?;
        k.param("x_scale", ArgKind::Ptr)?;
    }
    if bf16 {
        k.param("y", ArgKind::Ptr)?;
    }
    k.param("w", ArgKind::U32)?;
    k.param("eps", ArgKind::F32)?;
    let x = k.ld_param("x")?;
    let add = if residual {
        Some(k.ld_param("add")?)
    } else {
        None
    };
    let gain = k.ld_param("gain")?;
    let outputs = if mx {
        let (data, scale) = (k.ld_param("xq")?, k.ld_param("xd")?);
        [data, scale, scale]
    } else if quantise.is_some() {
        [k.ld_param("xq")?, k.ld_param("xd")?, k.ld_param("xa")?]
    } else {
        let y = k.ld_param("y")?;
        [y, y, y]
    };
    let y = outputs[0];
    let q8_outputs = if q8 {
        Some((k.ld_param("x_codes")?, k.ld_param("x_scale")?))
    } else {
        None
    };
    let bf16_row = if bf16 { Some(k.ld_param("y")?) } else { None };
    let (w, eps) = (k.ld_param("w")?, k.ld_param("eps")?);
    if let Some(prelude) = prelude {
        k.prelude(prelude)?;
    }
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);

    let (tid, lane, wid, row, i) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (base, addr, gaddr) = (rd(&mut k), rd(&mut k), rd(&mut k));
    let (acc, v, sq) = (f(&mut k), f(&mut k), f(&mut k));
    let (more, leader) = (p(&mut k), p(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    // base = x + row * w * 4
    k.line(format!("mul.wide.u32 {base}, {row}, {w};"));
    k.line(format!("shl.b64 {base}, {base}, 2;"));
    k.line(format!("add.u64 {base}, {base}, {x};"));
    k.line(format!("mov.b32 {acc}, 0f00000000;"));
    // A turn's elements of a thread (`unroll`) are loaded before any is added, so their loads overlap; an element past the row
    // is a zero, whose square adds nothing to the non-negative sum, so the order and bits are the one-at-a-time
    // loop's.
    let (idx, vs, gs, inside): (Vec<_>, Vec<_>, Vec<_>, Vec<_>) = (
        (0..unroll).map(|_| r(&mut k)).collect(),
        (0..unroll).map(|_| f(&mut k)).collect(),
        (0..unroll).map(|_| f(&mut k)).collect(),
        (0..unroll).map(|_| p(&mut k)).collect(),
    );
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("sum_loop")?;
    k.line(format!("setp.ge.u32 {more}, {i}, {w};"));
    k.line(format!("@{more} bra sum_done;"));
    let abase = rd(&mut k);
    if let Some(add) = add {
        k.line(format!("sub.u64 {abase}, {base}, {x};"));
        k.line(format!("add.u64 {abase}, {abase}, {add};"));
    }
    for u in 0..unroll {
        k.line(format!("add.u32 {}, {i}, {};", idx[u], 256 * u));
        k.line(format!("setp.lt.u32 {}, {}, {w};", inside[u], idx[u]));
        k.line(format!("mov.b32 {}, 0f00000000;", vs[u]));
        k.line(format!("mad.wide.u32 {addr}, {}, 4, {base};", idx[u]));
        k.line(format!("@{} ld.global.f32 {}, [{addr}];", inside[u], vs[u]));
        if residual {
            // x += add, as residual_add_f32, written back
            k.line(format!("mov.b32 {}, 0f00000000;", gs[u]));
            k.line(format!("mad.wide.u32 {gaddr}, {}, 4, {abase};", idx[u]));
            k.line(format!(
                "@{} ld.global.f32 {}, [{gaddr}];",
                inside[u], gs[u]
            ));
        }
    }
    if residual {
        for u in 0..unroll {
            k.line(format!("add.rn.f32 {}, {}, {};", vs[u], vs[u], gs[u]));
            k.line(format!("mad.wide.u32 {addr}, {}, 4, {base};", idx[u]));
            k.line(format!("@{} st.global.f32 [{addr}], {};", inside[u], vs[u]));
        }
    }
    for value in &vs {
        k.line(format!("mul.rn.f32 {sq}, {value}, {value};"));
        k.line(format!("add.rn.f32 {acc}, {acc}, {sq};"));
    }
    k.line(format!("add.u32 {i}, {i}, {};", 256 * unroll));
    k.line("bra sum_loop;");
    k.label("sum_done")?;

    let (bits, other_bits, other) = (r(&mut k), r(&mut k), f(&mut k));
    for offset in [16, 8, 4, 2, 1] {
        k.line(format!("mov.b32 {bits}, {acc};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {other}, {other_bits};"));
        k.line(format!("add.rn.f32 {acc}, {acc}, {other};"));
    }
    // Warp sums to shared memory, then every thread adds the eight in ascending order.
    let (saddr, soff) = (rd(&mut k), r(&mut k));
    k.line(format!("setp.eq.u32 {leader}, {lane}, 0;"));
    k.line(format!("shl.b32 {soff}, {wid}, 2;"));
    k.line(format!("mov.u64 {saddr}, smem;"));
    k.line(format!("cvt.u64.u32 {gaddr}, {soff};"));
    k.line(format!("add.u64 {saddr}, {saddr}, {gaddr};"));
    k.line(format!("@{leader} st.shared.f32 [{saddr}], {acc};"));
    k.line("bar.sync 0;");
    let total = f(&mut k);
    k.line(format!("mov.u64 {saddr}, smem;"));
    k.line(format!("mov.b32 {total}, 0f00000000;"));
    for word in 0..8 {
        k.line(format!("ld.shared.f32 {v}, [{saddr}+{}];", word * 4));
        k.line(format!("add.rn.f32 {total}, {total}, {v};"));
    }
    let (wf, mean, root, inverse) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k));
    k.line(format!("cvt.rn.f32.u32 {wf}, {w};"));
    k.line(format!("div.rn.f32 {mean}, {total}, {wf};"));
    k.line(format!("add.rn.f32 {mean}, {mean}, {eps};"));
    k.line(format!("sqrt.rn.f32 {root}, {mean};"));
    k.line(format!("div.rn.f32 {inverse}, 0f3F800000, {root};"));

    if block == Block::Fp8 {
        // pass two: the row's peak of |y| (y as `rms_norm_f32` forms it, the elements this thread wrote or read),
        // pass three: the codes. A thread's elements are `tid + 256 j`, the ones it summed, so a written-back sum is its own.
        let (peak, av, y, scale) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k));
        let (sbase, slot, first) = (r(&mut k), r(&mut k), p(&mut k));
        let (code, half, out_row, out_addr) =
            (r(&mut k), k.reg(RegClass::B16), rd(&mut k), rd(&mut k));
        k.line(format!("mov.b32 {peak}, 0f00000000;"));
        k.line(format!("mov.u32 {i}, {tid};"));
        k.label("fp8_peak_loop")?;
        k.line(format!("setp.ge.u32 {more}, {i}, {w};"));
        k.line(format!("@{more} bra fp8_peak_done;"));
        k.line(format!("mad.wide.u32 {addr}, {i}, 4, {base};"));
        k.line(format!("ld.global.f32 {v}, [{addr}];"));
        k.line(format!("mad.wide.u32 {gaddr}, {i}, 4, {gain};"));
        k.line(format!("ld.global.f32 {sq}, [{gaddr}];"));
        k.line(format!("mul.rn.f32 {y}, {v}, {inverse};"));
        k.line(format!("mul.rn.f32 {y}, {y}, {sq};"));
        k.line(format!("abs.f32 {av}, {y};"));
        k.line(format!("max.NaN.f32 {peak}, {peak}, {av};"));
        k.line(format!("add.u32 {i}, {i}, 256;"));
        k.line("bra fp8_peak_loop;");
        k.label("fp8_peak_done")?;
        for offset in [16, 8, 4, 2, 1] {
            k.line(format!("mov.b32 {bits}, {peak};"));
            k.line(format!(
                "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("mov.b32 {other}, {other_bits};"));
            k.line(format!("max.NaN.f32 {peak}, {peak}, {other};"));
        }
        // the sum's slots (bytes 0..32) are all read before any warp writes the peaks (bytes 32..64)
        k.line("bar.sync 0;");
        k.line(format!("mov.u32 {sbase}, smem;"));
        k.line(format!("shl.b32 {slot}, {wid}, 2;"));
        k.line(format!("add.u32 {slot}, {slot}, {sbase};"));
        k.line(format!("setp.eq.u32 {first}, {lane}, 0;"));
        k.line(format!("@{first} st.shared.f32 [{slot}+32], {peak};"));
        k.line("bar.sync 0;");
        k.line(format!("mov.b32 {peak}, 0f00000000;"));
        for word in 0..8u32 {
            k.line(format!(
                "ld.shared.f32 {other}, [{sbase}+{}];",
                32 + 4 * word
            ));
            k.line(format!("max.NaN.f32 {peak}, {peak}, {other};"));
        }
        k.line(format!("div.rn.f32 {scale}, {peak}, 0f43E00000;")); // 448
        k.line(format!(
            "max.NaN.f32 {scale}, {scale}, 0f{:08X};",
            super::q8_gemm::FP8_ROW_FLOOR.to_bits()
        ));
        k.line(format!("setp.eq.u32 {first}, {tid}, 0;"));
        k.line(format!(
            "mad.wide.u32 {out_addr}, {row}, 4, {};",
            outputs[1]
        ));
        k.line(format!("@{first} st.global.f32 [{out_addr}], {scale};"));
        k.line(format!(
            "mad.wide.u32 {out_row}, {row}, {w}, {};",
            outputs[0]
        ));
        // the BF16 row's base, once a row (two bytes an element)
        let bf16_base = bf16_row.map(|bf16_row| {
            let (bf16_base, bf16_addr) = (rd(&mut k), rd(&mut k));
            k.line(format!("mul.wide.u32 {bf16_base}, {row}, {w};"));
            k.line(format!("shl.b64 {bf16_base}, {bf16_base}, 1;"));
            k.line(format!("add.u64 {bf16_base}, {bf16_base}, {bf16_row};"));
            (bf16_base, bf16_addr)
        });
        k.line(format!("mov.u32 {i}, {tid};"));
        k.label("fp8_code_loop")?;
        k.line(format!("setp.ge.u32 {more}, {i}, {w};"));
        k.line(format!("@{more} bra fp8_code_done;"));
        k.line(format!("mad.wide.u32 {addr}, {i}, 4, {base};"));
        k.line(format!("ld.global.f32 {v}, [{addr}];"));
        k.line(format!("mad.wide.u32 {gaddr}, {i}, 4, {gain};"));
        k.line(format!("ld.global.f32 {sq}, [{gaddr}];"));
        k.line(format!("mul.rn.f32 {y}, {v}, {inverse};"));
        k.line(format!("mul.rn.f32 {y}, {y}, {sq};"));
        if let Some((bf16_base, bf16_addr)) = bf16_base {
            // the normed element as `rms_norm_f32` forms it, rounded as `round_rows_bf16` rounds it, before it is
            // scaled for its code
            k.line(format!("mad.wide.u32 {bf16_addr}, {i}, 2, {bf16_base};"));
            k.line(format!("cvt.rn.bf16.f32 {half}, {y};"));
            k.line(format!("st.global.b16 [{bf16_addr}], {half};"));
        }
        k.line(format!("div.rn.f32 {y}, {y}, {scale};"));
        super::kv_e4m3::emit_e4m3_encode(&mut k, code, y);
        k.line(format!("cvt.u64.u32 {addr}, {i};"));
        k.line(format!("add.u64 {addr}, {addr}, {out_row};"));
        k.line(format!("cvt.u16.u32 {half}, {code};"));
        k.line(format!("st.global.u8 [{addr}], {half};"));
        k.line(format!("add.u32 {i}, {i}, 256;"));
        k.line("bra fp8_code_loop;");
        k.label("fp8_code_done")?;
        k.line("ret;");
        return k.finish();
    }

    if mx {
        // the normed elements a lane at a time, a warp holding a block of 32: quantised as they are formed
        let (blocks_per_row, block_id, out) = (r(&mut k), r(&mut k), f(&mut k));
        k.line(format!("shr.u32 {blocks_per_row}, {w}, 5;"));
        k.line(format!("mov.u32 {i}, {tid};"));
        k.label("mx_loop")?;
        k.line(format!("setp.ge.u32 {more}, {i}, {w};"));
        k.line(format!("@{more} bra mx_done;"));
        for u in 0..unroll {
            k.line(format!("add.u32 {}, {i}, {};", idx[u], 256 * u));
            k.line(format!("setp.lt.u32 {}, {}, {w};", inside[u], idx[u]));
            k.line(format!("mad.wide.u32 {addr}, {}, 4, {base};", idx[u]));
            k.line(format!("mov.b32 {}, 0f00000000;", vs[u]));
            k.line(format!("@{} ld.global.f32 {}, [{addr}];", inside[u], vs[u]));
            k.line(format!("mad.wide.u32 {gaddr}, {}, 4, {gain};", idx[u]));
            k.line(format!("mov.b32 {}, 0f00000000;", gs[u]));
            k.line(format!(
                "@{} ld.global.f32 {}, [{gaddr}];",
                inside[u], gs[u]
            ));
        }
        for u in 0..unroll {
            // a block past the row's end is wholly past it (W a multiple of 32): the warp skips it together
            k.line(format!("@!{} bra mx_skip{u};", inside[u]));
            k.line(format!("mul.rn.f32 {out}, {}, {inverse};", vs[u]));
            k.line(format!("mul.rn.f32 {out}, {out}, {};", gs[u]));
            k.line(format!("shr.u32 {block_id}, {}, 5;", idx[u]));
            k.line(format!(
                "mad.lo.u32 {block_id}, {row}, {blocks_per_row}, {block_id};"
            ));
            if block == Block::Q8 {
                // the codes and the scale of `q8_quantize_f32`, the warp holding the block
                let (av, d, yy, q) = (f(&mut k), f(&mut k), f(&mut k), r(&mut k));
                let (ab, field, global) = (r(&mut k), r(&mut k), r(&mut k));
                let (nonfinite, zero, first) = (p(&mut k), p(&mut k), p(&mut k));
                let (bits, other_bits, other) = (r(&mut k), r(&mut k), f(&mut k));
                let (cptr, sptr, half) = (rd(&mut k), rd(&mut k), k.reg(RegClass::B16));
                k.line(format!("setp.eq.u32 {first}, {lane}, 0;"));
                k.line(format!("abs.f32 {av}, {out};"));
                for offset in [16, 8, 4, 2, 1] {
                    k.line(format!("mov.b32 {bits}, {av};"));
                    k.line(format!(
                        "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
                    ));
                    k.line(format!("mov.b32 {other}, {other_bits};"));
                    k.line(format!("max.NaN.f32 {av}, {av}, {other};"));
                }
                k.line(format!("mov.b32 {ab}, {av};"));
                k.line(format!("shr.u32 {field}, {ab}, 23;"));
                k.line(format!("and.b32 {field}, {field}, 255;"));
                k.line(format!("setp.eq.u32 {nonfinite}, {field}, 255;"));
                k.line(format!("setp.eq.f32 {zero}, {av}, 0f00000000;"));
                k.line(format!("div.rn.f32 {d}, {av}, 0f42FE0000;"));
                k.line(format!("div.rn.f32 {yy}, {out}, {d};"));
                k.line(format!("@{zero} mov.b32 {yy}, 0;"));
                k.line(format!("@{nonfinite} mov.b32 {yy}, 0;"));
                k.line(format!("cvt.rni.s32.f32 {q}, {yy};"));
                k.line(format!("max.s32 {q}, {q}, -127;"));
                k.line(format!("min.s32 {q}, {q}, 127;"));
                k.line(format!("mad.lo.u32 {global}, {row}, {w}, {};", idx[u]));
                k.line(format!("cvt.u64.u32 {cptr}, {global};"));
                k.line(format!("add.u64 {cptr}, {cptr}, {};", outputs[0]));
                k.line(format!("cvt.u16.u32 {half}, {q};"));
                k.line(format!("st.global.u8 [{cptr}], {half};"));
                k.line(format!("@{nonfinite} mov.b32 {d}, 0x7fc00000;"));
                k.line(format!(
                    "mad.wide.u32 {sptr}, {block_id}, 4, {};",
                    outputs[1]
                ));
                k.line(format!("@{first} st.global.f32 [{sptr}], {d};"));
            } else if block == Block::Nv {
                super::mxfp4_quantize::emit_block_quantize_nv(
                    &mut k, out, lane, block_id, outputs[0], outputs[1],
                );
            } else {
                super::mxfp4_quantize::emit_block_quantize(
                    &mut k, out, lane, block_id, outputs[0], outputs[1], None,
                )?;
            }
            k.label(&format!("mx_skip{u}"))?;
        }
        k.line(format!("add.u32 {i}, {i}, {};", 256 * unroll));
        k.line("bra mx_loop;");
        k.label("mx_done")?;
        k.line("ret;");
        return k.finish();
    }
    if quantise.is_some() {
        quantise_row(
            &mut k,
            [tid, row, w],
            [base, gain],
            inverse,
            outputs,
            q8_outputs.is_none(),
        )?;
        let Some((codes, scales)) = q8_outputs else {
            return k.finish();
        };
        // the same normed elements a lane at a time, a warp holding a block of 32 (W a multiple of 32), as
        // `q8_quantize_f32` quantises them
        let (blocks_per_row, block_id, out, global) = (r(&mut k), r(&mut k), f(&mut k), r(&mut k));
        let (av, d, yy, q) = (f(&mut k), f(&mut k), f(&mut k), r(&mut k));
        let (ab, field) = (r(&mut k), r(&mut k));
        let (nonfinite, zero, first) = (p(&mut k), p(&mut k), p(&mut k));
        let (bits, other_bits, other) = (r(&mut k), r(&mut k), f(&mut k));
        let (cptr, sptr, half) = (rd(&mut k), rd(&mut k), k.reg(RegClass::B16));
        k.line(format!("shr.u32 {blocks_per_row}, {w}, 5;"));
        k.line(format!("setp.eq.u32 {first}, {lane}, 0;"));
        k.line(format!("mov.u32 {i}, {tid};"));
        k.label("q8_loop")?;
        k.line(format!("setp.ge.u32 {more}, {i}, {w};"));
        k.line(format!("@{more} bra q8_done;"));
        for u in 0..unroll {
            k.line(format!("add.u32 {}, {i}, {};", idx[u], 256 * u));
            k.line(format!("setp.lt.u32 {}, {}, {w};", inside[u], idx[u]));
            k.line(format!("mad.wide.u32 {addr}, {}, 4, {base};", idx[u]));
            k.line(format!("mov.b32 {}, 0f00000000;", vs[u]));
            k.line(format!("@{} ld.global.f32 {}, [{addr}];", inside[u], vs[u]));
            k.line(format!("mad.wide.u32 {gaddr}, {}, 4, {gain};", idx[u]));
            k.line(format!("mov.b32 {}, 0f00000000;", gs[u]));
            k.line(format!(
                "@{} ld.global.f32 {}, [{gaddr}];",
                inside[u], gs[u]
            ));
        }
        for u in 0..unroll {
            k.line(format!("@!{} bra q8_skip{u};", inside[u]));
            k.line(format!("mul.rn.f32 {out}, {}, {inverse};", vs[u]));
            k.line(format!("mul.rn.f32 {out}, {out}, {};", gs[u]));
            k.line(format!("abs.f32 {av}, {out};"));
            for offset in [16, 8, 4, 2, 1] {
                k.line(format!("mov.b32 {bits}, {av};"));
                k.line(format!(
                    "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
                ));
                k.line(format!("mov.b32 {other}, {other_bits};"));
                k.line(format!("max.NaN.f32 {av}, {av}, {other};"));
            }
            k.line(format!("mov.b32 {ab}, {av};"));
            k.line(format!("shr.u32 {field}, {ab}, 23;"));
            k.line(format!("and.b32 {field}, {field}, 255;"));
            k.line(format!("setp.eq.u32 {nonfinite}, {field}, 255;"));
            k.line(format!("setp.eq.f32 {zero}, {av}, 0f00000000;"));
            k.line(format!("div.rn.f32 {d}, {av}, 0f42FE0000;"));
            k.line(format!("div.rn.f32 {yy}, {out}, {d};"));
            k.line(format!("@{zero} mov.b32 {yy}, 0;"));
            k.line(format!("@{nonfinite} mov.b32 {yy}, 0;"));
            k.line(format!("cvt.rni.s32.f32 {q}, {yy};"));
            k.line(format!("max.s32 {q}, {q}, -127;"));
            k.line(format!("min.s32 {q}, {q}, 127;"));
            k.line(format!("mad.lo.u32 {global}, {row}, {w}, {};", idx[u]));
            k.line(format!("cvt.u64.u32 {cptr}, {global};"));
            k.line(format!("add.u64 {cptr}, {cptr}, {codes};"));
            k.line(format!("cvt.u16.u32 {half}, {q};"));
            k.line(format!("st.global.u8 [{cptr}], {half};"));
            k.line(format!("@{nonfinite} mov.b32 {d}, 0x7fc00000;"));
            k.line(format!("shr.u32 {block_id}, {}, 5;", idx[u]));
            k.line(format!(
                "mad.lo.u32 {block_id}, {row}, {blocks_per_row}, {block_id};"
            ));
            k.line(format!("mad.wide.u32 {sptr}, {block_id}, 4, {scales};"));
            k.line(format!("@{first} st.global.f32 [{sptr}], {d};"));
            k.label(&format!("q8_skip{u}"))?;
        }
        k.line(format!("add.u32 {i}, {i}, {};", 256 * unroll));
        k.line("bra q8_loop;");
        k.label("q8_done")?;
        k.line("ret;");
        return k.finish();
    }
    k.line(format!("mov.u32 {i}, {tid};"));
    let out = f(&mut k);
    let (yo, yi, ybase) = (rd(&mut k), rd(&mut k), rd(&mut k));
    // y + row * w * 4
    k.line(format!("mul.wide.u32 {ybase}, {row}, {w};"));
    k.line(format!("shl.b64 {ybase}, {ybase}, 2;"));
    k.line(format!("add.u64 {ybase}, {ybase}, {y};"));
    k.label("write_loop")?;
    k.line(format!("setp.ge.u32 {more}, {i}, {w};"));
    k.line(format!("@{more} bra write_done;"));
    for u in 0..unroll {
        k.line(format!("add.u32 {}, {i}, {};", idx[u], 256 * u));
        k.line(format!("setp.lt.u32 {}, {}, {w};", inside[u], idx[u]));
        k.line(format!("mad.wide.u32 {addr}, {}, 4, {base};", idx[u]));
        k.line(format!("@{} ld.global.f32 {}, [{addr}];", inside[u], vs[u]));
        k.line(format!("mad.wide.u32 {gaddr}, {}, 4, {gain};", idx[u]));
        k.line(format!(
            "@{} ld.global.f32 {}, [{gaddr}];",
            inside[u], gs[u]
        ));
    }
    for u in 0..unroll {
        k.line(format!("mul.rn.f32 {out}, {}, {inverse};", vs[u]));
        k.line(format!("mul.rn.f32 {out}, {out}, {};", gs[u]));
        k.line(format!("cvt.u64.u32 {yi}, {};", idx[u]));
        k.line(format!("shl.b64 {yi}, {yi}, 2;"));
        k.line(format!("add.u64 {yo}, {ybase}, {yi};"));
        k.line(format!("@{} st.global.f32 [{yo}], {out};", inside[u]));
    }
    k.line(format!("add.u32 {i}, {i}, {};", 256 * unroll));
    k.line("bra write_loop;");
    k.label("write_done")?;
    k.line("ret;");
    k.finish()
}

/// The normed row `(x * inverse) * gain` (`rms_norm_f32`'s two `mul.rn`) quantised a 32-element block a quad:
/// thread `t` of 256 is lane `t % 4` of quad `t / 4`, which takes blocks `t / 4, t / 4 + 64, ...` (a quad past the
/// row's last block works on it and stores nothing, so every quad shuffles whole).
fn quantise_row(
    k: &mut KernelBuilder,
    [tid, row, w]: [Reg; 3],
    [base, gain]: [Reg; 2],
    inverse: Reg,
    outputs: [Reg; 3],
    finish: bool,
) -> Result<(), EmitError> {
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (quad, t, kb, start, j, jc, blk, last, element) =
        (r(k), r(k), r(k), r(k), r(k), r(k), r(k), r(k), r(k));
    let (more, valid) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    let (src, gsrc, off) = (
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    k.line(format!("shr.u32 {quad}, {tid}, 2;"));
    k.line(format!("and.b32 {t}, {tid}, 3;"));
    k.line(format!("shr.u32 {kb}, {w}, 5;"));
    k.line(format!("sub.u32 {last}, {kb}, 1;"));
    k.line(format!("mov.u32 {start}, 0;"));
    k.label("quant_loop")?;
    k.line(format!("setp.ge.u32 {more}, {start}, {kb};"));
    k.line(format!("@{more} bra quant_done;"));
    k.line(format!("add.u32 {j}, {start}, {quad};"));
    k.line(format!("setp.lt.u32 {valid}, {j}, {kb};"));
    k.line(format!("min.u32 {jc}, {j}, {last};"));
    k.line(format!("mad.lo.u32 {blk}, {row}, {kb}, {jc};"));
    // elements jc * 32 + 4t .. + 3 and + 16 ..
    k.line(format!("shl.b32 {element}, {jc}, 5;"));
    k.line(format!("mad.lo.u32 {element}, {t}, 4, {element};"));
    k.line(format!("mul.wide.u32 {off}, {element}, 4;"));
    k.line(format!("add.u64 {src}, {base}, {off};"));
    k.line(format!("add.u64 {gsrc}, {gain}, {off};"));
    let load = |k: &mut KernelBuilder, src: Reg| -> Vec<Reg> {
        let xs: Vec<Reg> = (0..8).map(|_| k.reg(RegClass::F32)).collect();
        for (half, four) in xs.chunks(4).enumerate() {
            k.line(format!(
                "ld.global.v4.f32 {{{}, {}, {}, {}}}, [{src}+{}];",
                four[0],
                four[1],
                four[2],
                four[3],
                64 * half
            ));
        }
        xs
    };
    let (xs, gs) = (load(k, src), load(k, gsrc));
    let ys: Vec<Reg> = xs
        .iter()
        .zip(&gs)
        .map(|(&x, &g)| {
            let out = k.reg(RegClass::F32);
            k.line(format!("mul.rn.f32 {out}, {x}, {inverse};"));
            k.line(format!("mul.rn.f32 {out}, {out}, {g};"));
            out
        })
        .collect();
    super::kquant_gemm::emit_quantize_quad(k, &ys, [t, row, jc, blk, w], outputs, valid);
    k.line(format!("add.u32 {start}, {start}, 64;"));
    k.line("bra quant_loop;");
    k.label("quant_done")?;
    if finish {
        k.line("ret;");
    }
    Ok(())
}

/// The launch of `rms_norm_f32` for `rows` rows.
///
/// # Errors
/// `None` for zero rows.
#[must_use]
pub fn launch_config(rows: u32) -> Option<LaunchConfig> {
    (rows > 0).then_some(LaunchConfig {
        grid: [rows, 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The CPU reference: the kernel's own order in `f32` (see the module text).
#[must_use]
pub fn rms_norm_reference(row: &[f32], gain: &[f32], epsilon: f32) -> Vec<f32> {
    let mut partial = [0f32; RMS_THREADS];
    for (t, slot) in partial.iter_mut().enumerate() {
        let mut acc = 0f32;
        let mut i = t;
        while i < row.len() {
            acc += row[i] * row[i];
            i += RMS_THREADS;
        }
        *slot = acc;
    }
    let mut warp = [0f32; RMS_THREADS / 32];
    for (w, sum) in warp.iter_mut().enumerate() {
        let mut lanes: [f32; 32] = std::array::from_fn(|l| partial[w * 32 + l]);
        for offset in [16usize, 8, 4, 2, 1] {
            let before = lanes;
            for (l, lane) in lanes.iter_mut().enumerate() {
                *lane = before[l] + before[l ^ offset];
            }
        }
        *sum = lanes[0];
    }
    let total = warp.iter().fold(0f32, |a, v| a + v);
    let inverse = 1.0 / (total / row.len() as f32 + epsilon).sqrt();
    row.iter()
        .zip(gain)
        .map(|(v, g)| (v * inverse) * g)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kernel_builds_with_exact_block_and_checked_rounding() {
        let kernel = rms_norm_f32(Target::Sm121a).unwrap();
        assert_eq!(kernel.descriptor.bounds.exact_block, Some([256, 1, 1]));
        assert!(kernel.image.text().contains("sqrt.rn.f32"));
        assert!(!kernel.image.text().contains("fma"));
        assert!(launch_config(0).is_none());
        for residual in [false, true] {
            let fused = rms_quantize_f32(Target::Sm86, residual).unwrap();
            assert_eq!(fused.descriptor.args.len(), 7 + usize::from(residual));
            assert!(fused.image.text().contains("cvt.rni.s32.f32"));
            assert!(!fused.image.text().contains("fma"));
        }
    }

    #[test]
    fn the_norm_after_a_residual_add_takes_the_add_and_writes_the_sum_back() {
        for target in [Target::Sm86, Target::Sm121a] {
            let kernel = add_rms_norm_f32(target).unwrap();
            assert_eq!(kernel.descriptor.name, "add_rms_norm_f32");
            assert_eq!(kernel.descriptor.args.len(), 6);
            assert_eq!(kernel.descriptor.bounds.exact_block, Some([256, 1, 1]));
            assert!(kernel.image.text().contains("add.rn.f32"));
            assert!(kernel.image.text().contains("st.global.f32"));
            assert!(!kernel.image.text().contains("fma"));
        }
    }

    #[test]
    fn the_reference_of_a_constant_row_is_its_gain() {
        let row = vec![2.0f32; 300];
        let gain: Vec<f32> = (0..300).map(|i| i as f32).collect();
        let out = rms_norm_reference(&row, &gain, 0.0);
        assert!(
            out.iter()
                .zip(&gain)
                .all(|(o, g)| (o - g).abs() <= g * 1e-6)
        );
    }
}
