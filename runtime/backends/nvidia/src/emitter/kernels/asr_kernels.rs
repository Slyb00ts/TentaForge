// =============================================================================
// File: asr_kernels.rs
// Description: The small kernels of the Qwen3-ASR audio tower on NVIDIA (ADR-0016 amendment of 2026-11-05): the 3x3 stride-2 im2col of its three convolutions (the first reading the log-mel window with its chunk and frame bounds, the other two a half-precision position-major activation), the gather that lays the last convolution's output out as `conv_out`'s input rows, and the add of the per-chunk position table.
// Example: asr_im2col_mel_f16(Target::Sm121a)?
// =============================================================================

//! **Layout.** A convolution's activation is position-major: row `(chunk, ho, wo)` holds its `channels`
//! values, so the next convolution's im2col reads `x[((chunk * H + h) * W + w) * C + ci]`. An im2col row
//! is `ci * 9 + kh * 3 + kw`, the order the release stores a `[out, in, 3, 3]` weight's row in. Padding is
//! one zero on each side; a chunk is independent of every other (a position outside its `0..W` is a zero,
//! never the neighbour chunk's frame), and a frame at or past the window's valid frames is a zero.
//! Every kernel is one thread an output element and does no arithmetic but a copy, a conversion of the
//! mel value to half precision, or one `f32` add, so a row's bits do not depend on any other row.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, RegClass};
use crate::kernel::{ArgKind, Target};

/// Builds `asr_im2col_mel_f16`: the first convolution's rows from the log-mel window. Parameters `x` (the mel,
/// `f32`, `bins` rows of `frames_total`), `out` (half, `k_pad` values a row, the first nine real), then `bins`,
/// `frames_total`, `valid` (frames that carry audio), `chunk_frames`, `h_out`, `w_out`, `k_pad`, `total`
/// (rows times `k_pad`). One thread an output element, block 256.
///
/// # Errors
/// Only a builder error.
pub fn asr_im2col_mel_f16(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "asr_im2col_mel_f16")?;
    k.exact_block([256, 1, 1])?;
    for name in ["x", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    let names = [
        "bins",
        "frames_total",
        "valid",
        "chunk_frames",
        "h_out",
        "w_out",
        "k_pad",
        "total",
    ];
    for name in names {
        k.param(name, ArgKind::U32)?;
    }
    let (x, out) = (k.ld_param("x")?, k.ld_param("out")?);
    let bins = k.ld_param("bins")?;
    let frames_total = k.ld_param("frames_total")?;
    let valid = k.ld_param("valid")?;
    let chunk_frames = k.ld_param("chunk_frames")?;
    let h_out = k.ld_param("h_out")?;
    let w_out = k.ld_param("w_out")?;
    let k_pad = k.ld_param("k_pad")?;
    let total = k.ld_param("total")?;
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (tid, idx, row, kk, per_chunk, chunk, pos) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (ho, wo, kh, kw, freq, tl, t, off) = (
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
    let h = k.reg(RegClass::B16);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, 256, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {total};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("div.u32 {row}, {idx}, {k_pad};"));
    k.line(format!("rem.u32 {kk}, {idx}, {k_pad};"));
    k.line(format!("mul.lo.u32 {per_chunk}, {h_out}, {w_out};"));
    k.line(format!("div.u32 {chunk}, {row}, {per_chunk};"));
    k.line(format!("rem.u32 {pos}, {row}, {per_chunk};"));
    k.line(format!("div.u32 {ho}, {pos}, {w_out};"));
    k.line(format!("rem.u32 {wo}, {pos}, {w_out};"));
    k.line(format!("div.u32 {kh}, {kk}, 3;"));
    k.line(format!("rem.u32 {kw}, {kk}, 3;"));
    // the source coordinates are `2 * out - 1 + tap`; a negative one is a large unsigned value, outside
    k.line(format!("mad.lo.u32 {freq}, {ho}, 2, {kh};"));
    k.line(format!("sub.s32 {freq}, {freq}, 1;"));
    k.line(format!("mad.lo.u32 {tl}, {wo}, 2, {kw};"));
    k.line(format!("sub.s32 {tl}, {tl}, 1;"));
    k.line(format!("mad.lo.u32 {t}, {chunk}, {chunk_frames}, {tl};"));
    k.line(format!("mov.b32 {v}, 0f00000000;"));
    k.line(format!("setp.ge.u32 {outside}, {kk}, 9;"));
    k.line(format!(
        "setp.ge.or.u32 {outside}, {freq}, {bins}, {outside};"
    ));
    k.line(format!(
        "setp.ge.or.u32 {outside}, {tl}, {chunk_frames}, {outside};"
    ));
    k.line(format!(
        "setp.ge.or.u32 {outside}, {t}, {valid}, {outside};"
    ));
    k.line(format!("@{outside} bra store;"));
    k.line(format!("mad.lo.u32 {off}, {freq}, {frames_total}, {t};"));
    k.line(format!("mad.wide.u32 {a}, {off}, 4, {x};"));
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    k.label("store")?;
    k.line(format!("cvt.rn.f16.f32 {h}, {v};"));
    k.line(format!("mad.wide.u32 {b}, {idx}, 2, {out};"));
    k.line(format!("st.global.b16 [{b}], {h};"));
    k.line("ret;");
    k.finish()
}

/// Builds `asr_im2col_conv_f16`: the rows of a convolution over a half-precision position-major activation.
/// Parameters `x` (half, `[chunk][h_in][w_in][channels]`), `out` (half, `channels * 9` values a row, rows in
/// `(chunk, ho, wo)` order), then `channels`, `h_in`, `w_in`, `h_out`, `w_out`, `total` (rows times
/// `channels * 9`). One thread an output element, block 256.
///
/// # Errors
/// Only a builder error.
pub fn asr_im2col_conv_f16(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "asr_im2col_conv_f16")?;
    k.exact_block([256, 1, 1])?;
    for name in ["x", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["channels", "h_in", "w_in", "h_out", "w_out", "total"] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, out) = (k.ld_param("x")?, k.ld_param("out")?);
    let channels = k.ld_param("channels")?;
    let h_in = k.ld_param("h_in")?;
    let w_in = k.ld_param("w_in")?;
    let h_out = k.ld_param("h_out")?;
    let w_out = k.ld_param("w_out")?;
    let total = k.ld_param("total")?;
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (tid, idx, width, row, kk, per_chunk, chunk, pos) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (ho, wo, ci, tap, kh, kw, hh, ww, off) = (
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
    let h = k.reg(RegClass::B16);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, 256, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {total};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mul.lo.u32 {width}, {channels}, 9;"));
    k.line(format!("div.u32 {row}, {idx}, {width};"));
    k.line(format!("rem.u32 {kk}, {idx}, {width};"));
    k.line(format!("mul.lo.u32 {per_chunk}, {h_out}, {w_out};"));
    k.line(format!("div.u32 {chunk}, {row}, {per_chunk};"));
    k.line(format!("rem.u32 {pos}, {row}, {per_chunk};"));
    k.line(format!("div.u32 {ho}, {pos}, {w_out};"));
    k.line(format!("rem.u32 {wo}, {pos}, {w_out};"));
    k.line(format!("div.u32 {ci}, {kk}, 9;"));
    k.line(format!("rem.u32 {tap}, {kk}, 9;"));
    k.line(format!("div.u32 {kh}, {tap}, 3;"));
    k.line(format!("rem.u32 {kw}, {tap}, 3;"));
    k.line(format!("mad.lo.u32 {hh}, {ho}, 2, {kh};"));
    k.line(format!("sub.s32 {hh}, {hh}, 1;"));
    k.line(format!("mad.lo.u32 {ww}, {wo}, 2, {kw};"));
    k.line(format!("sub.s32 {ww}, {ww}, 1;"));
    k.line(format!("mov.b16 {h}, 0;"));
    k.line(format!("setp.ge.u32 {outside}, {hh}, {h_in};"));
    k.line(format!(
        "setp.ge.or.u32 {outside}, {ww}, {w_in}, {outside};"
    ));
    k.line(format!("@{outside} bra store;"));
    k.line(format!("mad.lo.u32 {off}, {chunk}, {h_in}, {hh};"));
    k.line(format!("mad.lo.u32 {off}, {off}, {w_in}, {ww};"));
    k.line(format!("mad.lo.u32 {off}, {off}, {channels}, {ci};"));
    k.line(format!("mad.wide.u32 {a}, {off}, 2, {x};"));
    k.line(format!("ld.global.b16 {h}, [{a}];"));
    k.label("store")?;
    k.line(format!("mad.wide.u32 {b}, {idx}, 2, {out};"));
    k.line(format!("st.global.b16 [{b}], {h};"));
    k.line("ret;");
    k.finish()
}

/// Builds `asr_conv_out_gather_f16`: the last convolution's output `[chunk][f][t][channels]` as the rows
/// `conv_out` takes, `[chunk * t_steps + t][channel * f_bins + f]` (the reference flattens a time step's
/// channels major, frequency minor). Parameters `x`, `out` (half), `channels`, `f_bins`, `t_steps`, `total`
/// (rows times `channels * f_bins`). One thread an output element, block 256.
///
/// # Errors
/// Only a builder error.
pub fn asr_conv_out_gather_f16(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "asr_conv_out_gather_f16")?;
    k.exact_block([256, 1, 1])?;
    for name in ["x", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["channels", "f_bins", "t_steps", "total"] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, out) = (k.ld_param("x")?, k.ld_param("out")?);
    let channels = k.ld_param("channels")?;
    let f_bins = k.ld_param("f_bins")?;
    let t_steps = k.ld_param("t_steps")?;
    let total = k.ld_param("total")?;
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (tid, idx, width, row, j, chunk, t, c, f, off) = (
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
    let (a, b) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let h = k.reg(RegClass::B16);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, 256, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {total};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mul.lo.u32 {width}, {channels}, {f_bins};"));
    k.line(format!("div.u32 {row}, {idx}, {width};"));
    k.line(format!("rem.u32 {j}, {idx}, {width};"));
    k.line(format!("div.u32 {chunk}, {row}, {t_steps};"));
    k.line(format!("rem.u32 {t}, {row}, {t_steps};"));
    k.line(format!("div.u32 {c}, {j}, {f_bins};"));
    k.line(format!("rem.u32 {f}, {j}, {f_bins};"));
    k.line(format!("mad.lo.u32 {off}, {chunk}, {f_bins}, {f};"));
    k.line(format!("mad.lo.u32 {off}, {off}, {t_steps}, {t};"));
    k.line(format!("mad.lo.u32 {off}, {off}, {channels}, {c};"));
    k.line(format!("mad.wide.u32 {a}, {off}, 2, {x};"));
    k.line(format!("ld.global.b16 {h}, [{a}];"));
    k.line(format!("mad.wide.u32 {b}, {idx}, 2, {out};"));
    k.line(format!("st.global.b16 [{b}], {h};"));
    k.line("ret;");
    k.finish()
}

/// Builds `asr_add_table_rows_f32`: `x[row][col] += table[row % period][col]`, the per-chunk position table
/// added to every chunk's rows. Parameters `x`, `table` (`f32`), `width`, `period`, `total` (rows times
/// `width`). One thread an element, block 256.
///
/// # Errors
/// Only a builder error.
pub fn asr_add_table_rows_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "asr_add_table_rows_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["x", "table"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["width", "period", "total"] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, table) = (k.ld_param("x")?, k.ld_param("table")?);
    let (width, period, total) = (
        k.ld_param("width")?,
        k.ld_param("period")?,
        k.ld_param("total")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (tid, idx, row, col, slot, off) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let past = k.reg(RegClass::Pred);
    let (a, b) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let (v, p) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, 256, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {total};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("div.u32 {row}, {idx}, {width};"));
    k.line(format!("rem.u32 {col}, {idx}, {width};"));
    k.line(format!("rem.u32 {slot}, {row}, {period};"));
    k.line(format!("mad.lo.u32 {off}, {slot}, {width}, {col};"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 4, {x};"));
    k.line(format!("mad.wide.u32 {b}, {off}, 4, {table};"));
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    k.line(format!("ld.global.nc.f32 {p}, [{b}];"));
    k.line(format!("add.rn.f32 {v}, {v}, {p};"));
    k.line(format!("st.global.f32 [{a}], {v};"));
    k.line("ret;");
    k.finish()
}
