// =============================================================================
// File: stream_residual.rs
// Description: The gated residual of the `qwen4exp` family (Qwen4-35B-A3B): the stream of `branches` copies of the
//              hidden width, read into one block input and written back with one scalar a branch. The grouped
//              zero-centred RMS norm of the stream (`stream_norm_f32`), the low-rank mix's activations and the write
//              scalars from `[down | inject]`'s outputs (`stream_mix_scalars_f32`), the block input from `up`'s outputs
//              (`stream_mix_read_f32`) and the write (`stream_write_f32`). The products between them are the existing
//              `Q8_0` and `BF16` ones; the kernels that feed a `Q8_0` product have a `_q8` form writing its activation
//              codes beside the `f32` rows.
// Example: stream_norm_f32(Target::Sm89, true)?
// =============================================================================

//! **Definition** (`tenta_reference::qwen4_exp`, `GatedResidual::read` and `write_branches`, lines 683-726, with
//! llama.cpp's encoding of the family, ADR-0068 amendment of 2026-12-08 decision 8): for a row's stream `R` of
//! `branches x hidden` values,
//!
//! - `n = group_rms(R)`: each branch's `hidden` values times `1 / sqrt(sum x^2 / hidden + eps)`, times the stored
//!   weight (`1 + w` as the file stores it), `(x * inverse) * w` ([`stream_norm_f32`]);
//! - `[d | i] = down_inject n` (`rank + branches` outputs, a `Q8_0` or `BF16` product);
//! - `low = silu(d / branches)` and the write scalars `s = 2 sigmoid(i / branches)` ([`stream_mix_scalars_f32`]);
//! - `u = up low` (`branches x hidden` outputs, a product);
//! - the block input `x = (sum_b sigmoid(u_b) * n_b) / branches`, branch 0 first and the rest added in ascending
//!   order, then one division ([`stream_mix_read_f32`]);
//! - after the block, `R_b += y * s_b` for every branch ([`stream_write_f32`]).
//!
//! The final mixer is the same read with no inject (`injects` zero).
//!
//! **Numerics.** Every product is a `mul.rn` and every sum an `add.rn`, never a fused multiply-add, except inside
//! `exp`, which is [`super::elementwise::exp_reference`]'s fixed sequence; `sigmoid(x) = 1 / (1 + exp(-x))` and
//! `silu(x) = x * sigmoid(x)`. A norm's sum of squares is [`rms_norm_f32`](super::rms_norm)'s order (thread `t` of
//! 256 sums `i = t, t + 256, ...` ascending, a warp's butterfly, the eight warp sums ascending), so the CPU
//! definitions here repeat it; the oracle sums serially and uses the correctly rounded `exp`, so the two agree to a
//! few units in the last place, never bit for bit. Every value of a row is a function of that row alone: no kernel
//! reads another row, and none depends on the grid or the row count.

use super::elementwise::{emit_exp, exp_reference};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Threads of every kernel here; a norm's order depends on it.
pub const RESIDUAL_THREADS: u32 = 256;

/// Elements a `Q8_0` activation block holds (one warp holds one).
const Q8_BLOCK: u32 = 32;

/// `1.0f32`.
const ONE: &str = "0f3F800000";

// ---- shared emission ----

/// Emits `1 / (1 + exp(-x))` ([`sigmoid_reference`]), returning its register.
pub(super) fn emit_sigmoid(k: &mut KernelBuilder, x: Reg) -> Reg {
    let t = k.reg(RegClass::F32);
    k.line(format!("neg.f32 {t}, {x};"));
    let e = emit_exp(k, t);
    k.line(format!("add.rn.f32 {e}, {e}, {ONE};"));
    k.line(format!("div.rn.f32 {e}, {ONE}, {e};"));
    e
}

/// Emits the block's total of every thread's `partial` (a warp's butterfly, then the eight warp sums ascending from
/// `+0`, written at byte `at` of `smem` and read after a barrier), returning it in every thread. Each call takes its
/// own 32 bytes at `at`, so no barrier is needed before the slots are written.
pub(super) fn emit_block_total(
    k: &mut KernelBuilder,
    partial: Reg,
    [lane, wid]: [Reg; 2],
    at: u32,
) -> Reg {
    let (bits, other_bits) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    let (acc, other, total, v) = (
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
    );
    let (leader, slot, sbase, off) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B32),
    );
    k.line(format!("mov.b32 {acc}, {partial};"));
    for offset in [16, 8, 4, 2, 1] {
        k.line(format!("mov.b32 {bits}, {acc};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {other}, {other_bits};"));
        k.line(format!("add.rn.f32 {acc}, {acc}, {other};"));
    }
    k.line(format!("setp.eq.u32 {leader}, {lane}, 0;"));
    k.line(format!("mov.u64 {sbase}, smem;"));
    k.line(format!("shl.b32 {off}, {wid}, 2;"));
    k.line(format!("cvt.u64.u32 {slot}, {off};"));
    k.line(format!("add.u64 {slot}, {slot}, {sbase};"));
    k.line(format!("@{leader} st.shared.f32 [{slot}+{at}], {acc};"));
    k.line("bar.sync 0;");
    k.line(format!("mov.b32 {total}, 0f00000000;"));
    for w in 0..RESIDUAL_THREADS / 32 {
        k.line(format!("ld.shared.f32 {v}, [{sbase}+{}];", at + 4 * w));
        k.line(format!("add.rn.f32 {total}, {total}, {v};"));
    }
    total
}

/// Emits `1 / sqrt(total / count + eps)` (`rms_norm_f32`'s `div.rn`, `add.rn`, `sqrt.rn`, `div.rn`).
fn emit_inverse_rms(k: &mut KernelBuilder, total: Reg, count: Reg, eps: Reg) -> Reg {
    let (cf, inv) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    k.line(format!("cvt.rn.f32.u32 {cf}, {count};"));
    k.line(format!("div.rn.f32 {inv}, {total}, {cf};"));
    k.line(format!("add.rn.f32 {inv}, {inv}, {eps};"));
    k.line(format!("sqrt.rn.f32 {inv}, {inv};"));
    k.line(format!("div.rn.f32 {inv}, {ONE}, {inv};"));
    inv
}

/// Emits the `Q8_0` activation codes of `value`, element `index` of a row-major activation buffer whose 32-element
/// block the warp holds whole (lane `l` element `l` of the block): `q8_quantize_f32`'s codes and scale
/// ([`q8_block_reference`]), the code at `codes + index`, the scale at `scales + 4 (index / 32)` by lane 0.
pub(super) fn emit_q8_block(
    k: &mut KernelBuilder,
    value: Reg,
    lane: Reg,
    index: Reg,
    [codes, scales]: [Reg; 2],
) {
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let (av, other, d, y) = (f(k), f(k), f(k), f(k));
    let (bits, other_bits, field, q, block) = (r(k), r(k), r(k), r(k), r(k));
    let (nonfinite, zero, first) = (p(k), p(k), p(k));
    let (address, half) = (k.reg(RegClass::B64), k.reg(RegClass::B16));
    k.line(format!("abs.f32 {av}, {value};"));
    for offset in [16, 8, 4, 2, 1] {
        k.line(format!("mov.b32 {bits}, {av};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {other}, {other_bits};"));
        k.line(format!("max.NaN.f32 {av}, {av}, {other};"));
    }
    k.line(format!("mov.b32 {bits}, {av};"));
    k.line(format!("shr.u32 {field}, {bits}, 23;"));
    k.line(format!("and.b32 {field}, {field}, 255;"));
    k.line(format!("setp.eq.u32 {nonfinite}, {field}, 255;"));
    k.line(format!("setp.eq.f32 {zero}, {av}, 0f00000000;"));
    k.line(format!("div.rn.f32 {d}, {av}, 0f42FE0000;")); // 127
    k.line(format!("div.rn.f32 {y}, {value}, {d};"));
    k.line(format!("@{zero} mov.b32 {y}, 0;"));
    k.line(format!("@{nonfinite} mov.b32 {y}, 0;"));
    k.line(format!("cvt.rni.s32.f32 {q}, {y};"));
    k.line(format!("max.s32 {q}, {q}, -127;"));
    k.line(format!("min.s32 {q}, {q}, 127;"));
    k.line(format!("cvt.u64.u32 {address}, {index};"));
    k.line(format!("add.u64 {address}, {address}, {codes};"));
    k.line(format!("cvt.u16.u32 {half}, {q};"));
    k.line(format!("st.global.u8 [{address}], {half};"));
    k.line(format!("@{nonfinite} mov.b32 {d}, 0x7fc00000;"));
    k.line(format!("setp.eq.u32 {first}, {lane}, 0;"));
    k.line(format!("shr.u32 {block}, {index}, 5;"));
    k.line(format!("mad.wide.u32 {address}, {block}, 4, {scales};"));
    k.line(format!("@{first} st.global.f32 [{address}], {d};"));
}

/// Emits **the sum of a decode product's slice planes** at element `at` of `parts` (`[slices][plane]` `f32`): plane 0's
/// value, then each later plane's added in ascending order (`add.rn`), `k_slices::sum_slices`' chain, so a kernel that
/// reads a product's planes itself answers the bits of the summed product's (one slice: the value itself). `label` names
/// the loop, unique in the kernel. Returns the sum's register.
pub(super) fn emit_planes_sum(
    k: &mut KernelBuilder,
    parts: Reg,
    at: Reg,
    [slices, plane]: [Reg; 2],
    label: &str,
) -> Result<Reg, EmitError> {
    let (addr, step) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let (acc, v) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    let left = k.reg(RegClass::B32);
    let last = k.reg(RegClass::Pred);
    k.line(format!("mad.wide.u32 {addr}, {at}, 4, {parts};"));
    k.line(format!("mul.wide.u32 {step}, {plane}, 4;"));
    k.line(format!("ld.global.f32 {acc}, [{addr}];"));
    k.line(format!("sub.u32 {left}, {slices}, 1;"));
    k.label(label)?;
    k.line(format!("setp.eq.u32 {last}, {left}, 0;"));
    k.line(format!("@{last} bra {label}_done;"));
    k.line(format!("add.u64 {addr}, {addr}, {step};"));
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    k.line(format!("add.rn.f32 {acc}, {acc}, {v};"));
    k.line(format!("sub.u32 {left}, {left}, 1;"));
    k.line(format!("bra {label};"));
    k.label(&format!("{label}_done"))?;
    Ok(acc)
}

/// The common prologue: `%tid.x`, its lane and warp.
fn thread_ids(k: &mut KernelBuilder) -> [Reg; 3] {
    let (tid, lane, wid) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    [tid, lane, wid]
}

/// The name of a kernel and its `_q8` form.
fn named(base: &str, q8: bool) -> String {
    if q8 {
        format!("{base}_q8_f32")
    } else {
        format!("{base}_f32")
    }
}

// ---- the kernels ----

/// Builds `stream_norm_f32` (`q8` false) or `stream_norm_q8_f32` (true): **the grouped zero-centred RMS norm of the
/// stream**, one block a (branch, row). Parameters `stream` (`[m][branches][group]` `f32`), `gain` (`[branches][group]`,
/// the stored `1 + w`), `n` (out, the stream's shape), with `q8` `n_codes` (`[m][branches * group]` bytes) and `n_scale`
/// (`f32`, a 32-element block), then `group` and `eps`. The branch `b` of row `r` is normed by its own sum of squares
/// (`rms_norm_f32`'s order) and its own `group` weights. `group` a multiple of 32. Launch [`norm_launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn stream_norm_f32(target: Target, q8: bool) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, &named("stream_norm", q8))?;
    k.exact_block([RESIDUAL_THREADS, 1, 1])?;
    k.shared(32, 0);
    for name in ["stream", "gain", "n"] {
        k.param(name, ArgKind::Ptr)?;
    }
    if q8 {
        k.param("n_codes", ArgKind::Ptr)?;
        k.param("n_scale", ArgKind::Ptr)?;
    }
    k.param("group", ArgKind::U32)?;
    k.param("eps", ArgKind::F32)?;
    let (stream, gain, n) = (k.ld_param("stream")?, k.ld_param("gain")?, k.ld_param("n")?);
    let codes = if q8 {
        Some([k.ld_param("n_codes")?, k.ld_param("n_scale")?])
    } else {
        None
    };
    let (group, eps) = (k.ld_param("group")?, k.ld_param("eps")?);
    let [tid, lane, wid] = thread_ids(&mut k);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (branch, row, branches, base, i, element) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (xbase, gbase, address) = (rd(&mut k), rd(&mut k), rd(&mut k));
    let more = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {branch}, %ctaid.x;"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    k.line(format!("mov.u32 {branches}, %nctaid.x;"));
    // the group's first element: (row * branches + branch) * group
    k.line(format!("mad.lo.u32 {base}, {row}, {branches}, {branch};"));
    k.line(format!("mul.lo.u32 {base}, {base}, {group};"));
    k.line(format!("mad.wide.u32 {xbase}, {base}, 4, {stream};"));
    k.line(format!("mul.lo.u32 {element}, {branch}, {group};"));
    k.line(format!("mad.wide.u32 {gbase}, {element}, 4, {gain};"));
    let (acc, v, sq, w, y) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k), f(&mut k));
    k.line(format!("mov.b32 {acc}, 0f00000000;"));
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("sum_loop")?;
    k.line(format!("setp.ge.u32 {more}, {i}, {group};"));
    k.line(format!("@{more} bra sum_done;"));
    k.line(format!("mad.wide.u32 {address}, {i}, 4, {xbase};"));
    k.line(format!("ld.global.f32 {v}, [{address}];"));
    k.line(format!("mul.rn.f32 {sq}, {v}, {v};"));
    k.line(format!("add.rn.f32 {acc}, {acc}, {sq};"));
    k.line(format!("add.u32 {i}, {i}, {RESIDUAL_THREADS};"));
    k.line("bra sum_loop;");
    k.label("sum_done")?;
    let total = emit_block_total(&mut k, acc, [lane, wid], 0);
    let inverse = emit_inverse_rms(&mut k, total, group, eps);
    // the normed elements; a warp's 32 are one activation block (`group` a multiple of 32, so a warp leaves together)
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("write_loop")?;
    k.line(format!("setp.ge.u32 {more}, {i}, {group};"));
    k.line(format!("@{more} bra write_done;"));
    k.line(format!("mad.wide.u32 {address}, {i}, 4, {xbase};"));
    k.line(format!("ld.global.f32 {v}, [{address}];"));
    k.line(format!("mad.wide.u32 {address}, {i}, 4, {gbase};"));
    k.line(format!("ld.global.f32 {w}, [{address}];"));
    k.line(format!("mul.rn.f32 {y}, {v}, {inverse};"));
    k.line(format!("mul.rn.f32 {y}, {y}, {w};"));
    k.line(format!("add.u32 {element}, {base}, {i};"));
    k.line(format!("mad.wide.u32 {address}, {element}, 4, {n};"));
    k.line(format!("st.global.f32 [{address}], {y};"));
    if let Some(codes) = codes {
        emit_q8_block(&mut k, y, lane, element, codes);
    }
    k.line(format!("add.u32 {i}, {i}, {RESIDUAL_THREADS};"));
    k.line("bra write_loop;");
    k.label("write_done")?;
    k.line("ret;");
    k.finish()
}

/// The most elements a thread of [`stream_write_norm_f32`] holds (`group / 256`).
pub const WRITE_NORM_MOST_PER_THREAD: u32 = 16;

/// Builds `stream_write_norm_f32_g{group}` (`q8` false) or `stream_write_norm_q8_f32_g{group}` (true): **the gated
/// residual's write, then the grouped norm of the written stream**, one block a (branch, row), for a `group` (the hidden
/// width) of whole 256-element strides, at most [`WRITE_NORM_MOST_PER_THREAD`] a thread. Thread `t` holds the elements
/// `t, t + 256, ...` of the block's branch: it writes each ([`stream_write_f32`]'s `add.rn(R, mul.rn(y, s))`, `y` the
/// sum of the block output's `slices` planes of `plane` values in ascending order, `k_slices::sum_slices`' chain), keeps
/// the written values and norms them in [`stream_norm_f32`]'s order (its own squares ascending from `+0`, the block's
/// total, `(x * inverse) * w`), so every value is the bits of `sum_slices`, `stream_write_f32` and `stream_norm_f32`
/// launched in turn. A thread's loads are issued together (one round a plane), where the plain norm walks its elements
/// one load at a time. Parameters `stream` (read and written), `y` (`[slices][m][group]`), `scalars` (`[m][branches]`),
/// `gain`, `n` and with `q8` `n_codes` and `n_scale` (as [`stream_norm_f32`]'s), then `eps`, `slices` and `plane`.
/// Launch [`norm_launch_config`].
///
/// # Errors
/// A `group` that is not a whole number of 256-element strides up to the bound, or a builder error.
#[allow(clippy::too_many_lines)]
pub fn stream_write_norm_f32(target: Target, q8: bool, group: u32) -> Result<PtxKernel, EmitError> {
    let per = group / RESIDUAL_THREADS;
    if group == 0 || !group.is_multiple_of(RESIDUAL_THREADS) || per > WRITE_NORM_MOST_PER_THREAD {
        return Err(EmitError::BadOperand(
            "stream_write_norm: a group of whole 256-element strides, at most 16",
        ));
    }
    let base_name = named("stream_write_norm", q8);
    let mut k = KernelBuilder::new(target, &format!("{base_name}_g{group}"))?;
    k.exact_block([RESIDUAL_THREADS, 1, 1])?;
    k.shared(32, 0);
    for name in ["stream", "y", "scalars", "gain", "n"] {
        k.param(name, ArgKind::Ptr)?;
    }
    if q8 {
        k.param("n_codes", ArgKind::Ptr)?;
        k.param("n_scale", ArgKind::Ptr)?;
    }
    k.param("eps", ArgKind::F32)?;
    k.param("slices", ArgKind::U32)?;
    k.param("plane", ArgKind::U32)?;
    let (stream, y, scalars) = (
        k.ld_param("stream")?,
        k.ld_param("y")?,
        k.ld_param("scalars")?,
    );
    let (gain, n) = (k.ld_param("gain")?, k.ld_param("n")?);
    let codes = if q8 {
        Some([k.ld_param("n_codes")?, k.ld_param("n_scale")?])
    } else {
        None
    };
    let (eps, slices, plane) = (
        k.ld_param("eps")?,
        k.ld_param("slices")?,
        k.ld_param("plane")?,
    );
    let [tid, lane, wid] = thread_ids(&mut k);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (branch, row, branches, base, at, left, count) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (xbase, ybase, gbase, nbase, address, step) = (
        rd(&mut k),
        rd(&mut k),
        rd(&mut k),
        rd(&mut k),
        rd(&mut k),
        rd(&mut k),
    );
    let last = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {branch}, %ctaid.x;"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    k.line(format!("mov.u32 {branches}, %nctaid.x;"));
    k.line(format!("mov.u32 {count}, {group};"));
    // the group's first element (row * branches + branch) * group, this thread's first `t`
    k.line(format!("mad.lo.u32 {base}, {row}, {branches}, {branch};"));
    k.line(format!("mul.lo.u32 {base}, {base}, {group};"));
    k.line(format!("add.u32 {at}, {base}, {tid};"));
    k.line(format!("mad.wide.u32 {xbase}, {at}, 4, {stream};"));
    k.line(format!("mad.wide.u32 {nbase}, {at}, 4, {n};"));
    k.line(format!("mad.lo.u32 {at}, {row}, {group}, {tid};"));
    k.line(format!("mad.wide.u32 {ybase}, {at}, 4, {y};"));
    k.line(format!("mad.lo.u32 {at}, {branch}, {group}, {tid};"));
    k.line(format!("mad.wide.u32 {gbase}, {at}, 4, {gain};"));
    let stride = RESIDUAL_THREADS * 4;
    let (s, product) = (f(&mut k), f(&mut k));
    let xs: Vec<Reg> = (0..per).map(|_| f(&mut k)).collect();
    let ys: Vec<Reg> = (0..per).map(|_| f(&mut k)).collect();
    let parts: Vec<Reg> = (0..per).map(|_| f(&mut k)).collect();
    // the write's scalar, the stream's elements and the output's plane 0, all issued at once
    k.line(format!("mad.lo.u32 {at}, {row}, {branches}, {branch};"));
    k.line(format!("mad.wide.u32 {address}, {at}, 4, {scalars};"));
    k.line(format!("ld.global.f32 {s}, [{address}];"));
    for (e, (x, yv)) in xs.iter().zip(&ys).enumerate() {
        let off = e as u32 * stride;
        k.line(format!("ld.global.f32 {x}, [{xbase}+{off}];"));
        k.line(format!("ld.global.f32 {yv}, [{ybase}+{off}];"));
    }
    // each later plane's values added in ascending order, a plane's loads issued together
    k.line(format!("mul.wide.u32 {step}, {plane}, 4;"));
    k.line(format!("sub.u32 {left}, {slices}, 1;"));
    k.label("planes")?;
    k.line(format!("setp.eq.u32 {last}, {left}, 0;"));
    k.line(format!("@{last} bra planes_done;"));
    k.line(format!("add.u64 {ybase}, {ybase}, {step};"));
    for (e, p) in parts.iter().enumerate() {
        k.line(format!(
            "ld.global.f32 {p}, [{ybase}+{}];",
            e as u32 * stride
        ));
    }
    for (yv, p) in ys.iter().zip(&parts) {
        k.line(format!("add.rn.f32 {yv}, {yv}, {p};"));
    }
    k.line(format!("sub.u32 {left}, {left}, 1;"));
    k.line("bra planes;");
    k.label("planes_done")?;
    // the write, `R += y * s`
    for (e, (x, yv)) in xs.iter().zip(&ys).enumerate() {
        k.line(format!("mul.rn.f32 {product}, {yv}, {s};"));
        k.line(format!("add.rn.f32 {x}, {x}, {product};"));
        k.line(format!(
            "st.global.f32 [{xbase}+{}], {x};",
            e as u32 * stride
        ));
    }
    // the norm of the written values, the plain norm's order
    let (acc, sq) = (f(&mut k), f(&mut k));
    k.line(format!("mov.b32 {acc}, 0f00000000;"));
    for x in &xs {
        k.line(format!("mul.rn.f32 {sq}, {x}, {x};"));
        k.line(format!("add.rn.f32 {acc}, {acc}, {sq};"));
    }
    let total = emit_block_total(&mut k, acc, [lane, wid], 0);
    let inverse = emit_inverse_rms(&mut k, total, count, eps);
    let ws: Vec<Reg> = (0..per).map(|_| f(&mut k)).collect();
    for (e, w) in ws.iter().enumerate() {
        k.line(format!(
            "ld.global.f32 {w}, [{gbase}+{}];",
            e as u32 * stride
        ));
    }
    let (normed, element) = (f(&mut k), r(&mut k));
    for (e, (x, w)) in xs.iter().zip(&ws).enumerate() {
        let off = e as u32 * stride;
        k.line(format!("mul.rn.f32 {normed}, {x}, {inverse};"));
        k.line(format!("mul.rn.f32 {normed}, {normed}, {w};"));
        k.line(format!("st.global.f32 [{nbase}+{off}], {normed};"));
        if let Some(codes) = codes {
            k.line(format!("add.u32 {element}, {base}, {tid};"));
            k.line(format!(
                "add.u32 {element}, {element}, {};",
                e as u32 * RESIDUAL_THREADS
            ));
            emit_q8_block(&mut k, normed, lane, element, codes);
        }
    }
    k.line("ret;");
    k.finish()
}

/// Builds `stream_mix_scalars_f32` (`q8` false) or `stream_mix_scalars_q8_f32` (true): **the low-rank mix's activations
/// and the write scalars** from `[down | inject]`'s outputs, one block a row. Parameters `di` (`[m][stride]` `f32`: the
/// `rank` down outputs, then the `injects` inject outputs), `low` (out, `[m][rank]`), with `q8` `low_codes` and
/// `low_scale` (`up`'s `Q8_0` activations), `scalars` (out, `[m][injects]`), then `rank`, `injects` (the branches, or
/// zero for the final mixer, which has no inject), `branches`, `stride`, `slices` and `plane`: `di` is the product's
/// `slices` planes of `plane` values (a decode product's slices, `[slices][m][stride]`), each value read as their
/// ascending sum (`k_slices::sum_slices`' chain; one slice the output itself). `low = silu(d / branches)`,
/// `scalar = 2 sigmoid(i / branches)`. `rank` a multiple of 32, `injects` at most 256. Launch [`row_launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn stream_mix_scalars_f32(target: Target, q8: bool) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, &named("stream_mix_scalars", q8))?;
    k.exact_block([RESIDUAL_THREADS, 1, 1])?;
    for name in ["di", "low"] {
        k.param(name, ArgKind::Ptr)?;
    }
    if q8 {
        k.param("low_codes", ArgKind::Ptr)?;
        k.param("low_scale", ArgKind::Ptr)?;
    }
    k.param("scalars", ArgKind::Ptr)?;
    for name in ["rank", "injects", "branches", "stride", "slices", "plane"] {
        k.param(name, ArgKind::U32)?;
    }
    let (di, low) = (k.ld_param("di")?, k.ld_param("low")?);
    let codes = if q8 {
        Some([k.ld_param("low_codes")?, k.ld_param("low_scale")?])
    } else {
        None
    };
    let scalars = k.ld_param("scalars")?;
    let (rank, injects, branches, stride) = (
        k.ld_param("rank")?,
        k.ld_param("injects")?,
        k.ld_param("branches")?,
        k.ld_param("stride")?,
    );
    let planes = [k.ld_param("slices")?, k.ld_param("plane")?];
    let [tid, lane, _] = thread_ids(&mut k);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (row, i, at, element) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let address = rd(&mut k);
    let (bf, v, y) = (f(&mut k), f(&mut k), f(&mut k));
    let more = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("cvt.rn.f32.u32 {bf}, {branches};"));
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("low_loop")?;
    k.line(format!("setp.ge.u32 {more}, {i}, {rank};"));
    k.line(format!("@{more} bra low_done;"));
    k.line(format!("mad.lo.u32 {at}, {row}, {stride}, {i};"));
    let d = emit_planes_sum(&mut k, di, at, planes, "low_planes")?;
    k.line(format!("div.rn.f32 {v}, {d}, {bf};"));
    let s = emit_sigmoid(&mut k, v);
    k.line(format!("mul.rn.f32 {y}, {v}, {s};"));
    k.line(format!("mad.lo.u32 {element}, {row}, {rank}, {i};"));
    k.line(format!("mad.wide.u32 {address}, {element}, 4, {low};"));
    k.line(format!("st.global.f32 [{address}], {y};"));
    if let Some(codes) = codes {
        emit_q8_block(&mut k, y, lane, element, codes);
    }
    k.line(format!("add.u32 {i}, {i}, {RESIDUAL_THREADS};"));
    k.line("bra low_loop;");
    k.label("low_done")?;
    // the write scalars, thread b the branch b's
    k.line(format!("setp.ge.u32 {more}, {tid}, {injects};"));
    k.line(format!("@{more} bra done;"));
    k.line(format!("mad.lo.u32 {at}, {row}, {stride}, {rank};"));
    k.line(format!("add.u32 {at}, {at}, {tid};"));
    let inject = emit_planes_sum(&mut k, di, at, planes, "inject_planes")?;
    k.line(format!("div.rn.f32 {v}, {inject}, {bf};"));
    let s = emit_sigmoid(&mut k, v);
    k.line(format!("mul.rn.f32 {y}, {s}, 0f40000000;"));
    k.line(format!("mad.lo.u32 {element}, {row}, {injects}, {tid};"));
    k.line(format!("mad.wide.u32 {address}, {element}, 4, {scalars};"));
    k.line(format!("st.global.f32 [{address}], {y};"));
    k.label("done")?;
    k.line("ret;");
    k.finish()
}

/// Builds `stream_mix_read_f32` (`q8` false) or `stream_mix_read_q8_f32` (true): **the block input**
/// `x = (sum_b sigmoid(u_b) * n_b) / branches`, one thread a (row, element). Parameters `up` (`up`'s outputs,
/// `[m][branches][hidden]`), `n` (the normed stream, the same shape), `x` (out, `[m][hidden]`), with `q8` `x_codes` and
/// `x_scale` (the next product's `Q8_0` activations), then `hidden` and `branches`. The term of branch 0 is the sum's start,
/// the others are added in ascending order, then one `div.rn` by `branches`. `hidden` a multiple of 32. Launch
/// [`element_launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn stream_mix_read_f32(target: Target, q8: bool) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, &named("stream_mix_read", q8))?;
    k.exact_block([RESIDUAL_THREADS, 1, 1])?;
    for name in ["up", "n", "x"] {
        k.param(name, ArgKind::Ptr)?;
    }
    if q8 {
        k.param("x_codes", ArgKind::Ptr)?;
        k.param("x_scale", ArgKind::Ptr)?;
    }
    for name in ["hidden", "branches"] {
        k.param(name, ArgKind::U32)?;
    }
    let (up, n, x) = (k.ld_param("up")?, k.ld_param("n")?, k.ld_param("x")?);
    let codes = if q8 {
        Some([k.ld_param("x_codes")?, k.ld_param("x_scale")?])
    } else {
        None
    };
    let (hidden, branches) = (k.ld_param("hidden")?, k.ld_param("branches")?);
    let [tid, lane, _] = thread_ids(&mut k);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (c, row, at, b, element) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let address = rd(&mut k);
    let (acc, u, nv, term, bf) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k), f(&mut k));
    let more = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {c}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {c}, {c}, {RESIDUAL_THREADS}, {tid};"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    // a warp's 32 elements are inside the row or past it together (`hidden` a multiple of 32)
    k.line(format!("setp.ge.u32 {more}, {c}, {hidden};"));
    k.line(format!("@{more} ret;"));
    // element (row, b, c) at (row * branches + b) * hidden + c
    k.line(format!("mul.lo.u32 {at}, {row}, {branches};"));
    k.line(format!("mad.lo.u32 {at}, {at}, {hidden}, {c};"));
    let gated = |k: &mut KernelBuilder| -> Reg {
        k.line(format!("mad.wide.u32 {address}, {at}, 4, {up};"));
        k.line(format!("ld.global.f32 {u}, [{address}];"));
        k.line(format!("mad.wide.u32 {address}, {at}, 4, {n};"));
        k.line(format!("ld.global.f32 {nv}, [{address}];"));
        let s = emit_sigmoid(k, u);
        k.line(format!("mul.rn.f32 {term}, {s}, {nv};"));
        term
    };
    let first = gated(&mut k);
    k.line(format!("mov.b32 {acc}, {first};"));
    k.line(format!("mov.u32 {b}, 1;"));
    k.label("branch_loop")?;
    k.line(format!("setp.ge.u32 {more}, {b}, {branches};"));
    k.line(format!("@{more} bra branch_done;"));
    k.line(format!("add.u32 {at}, {at}, {hidden};"));
    let next = gated(&mut k);
    k.line(format!("add.rn.f32 {acc}, {acc}, {next};"));
    k.line(format!("add.u32 {b}, {b}, 1;"));
    k.line("bra branch_loop;");
    k.label("branch_done")?;
    k.line(format!("cvt.rn.f32.u32 {bf}, {branches};"));
    k.line(format!("div.rn.f32 {acc}, {acc}, {bf};"));
    k.line(format!("mad.lo.u32 {element}, {row}, {hidden}, {c};"));
    k.line(format!("mad.wide.u32 {address}, {element}, 4, {x};"));
    k.line(format!("st.global.f32 [{address}], {acc};"));
    if let Some(codes) = codes {
        emit_q8_block(&mut k, acc, lane, element, codes);
    }
    k.line("ret;");
    k.finish()
}

/// Builds `stream_write_f32`: **`R_b += y * s_b` for every branch**, one thread a (row, element). Parameters `stream`
/// (`[m][branches][hidden]`, read and written), `y` (the block's output, `[m][hidden]`), `scalars` (`[m][branches]`),
/// then `hidden` and `branches`. Each branch is `add.rn(R, mul.rn(y, s))`. Launch [`element_launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn stream_write_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "stream_write_f32")?;
    k.exact_block([RESIDUAL_THREADS, 1, 1])?;
    for name in ["stream", "y", "scalars"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["hidden", "branches"] {
        k.param(name, ArgKind::U32)?;
    }
    let (stream, y, scalars) = (
        k.ld_param("stream")?,
        k.ld_param("y")?,
        k.ld_param("scalars")?,
    );
    let (hidden, branches) = (k.ld_param("hidden")?, k.ld_param("branches")?);
    let [tid, _, _] = thread_ids(&mut k);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (c, row, at, b, sat) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let address = rd(&mut k);
    let (yv, s, rv, product) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k));
    let more = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {c}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {c}, {c}, {RESIDUAL_THREADS}, {tid};"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    k.line(format!("setp.ge.u32 {more}, {c}, {hidden};"));
    k.line(format!("@{more} ret;"));
    k.line(format!("mad.lo.u32 {at}, {row}, {hidden}, {c};"));
    k.line(format!("mad.wide.u32 {address}, {at}, 4, {y};"));
    k.line(format!("ld.global.f32 {yv}, [{address}];"));
    k.line(format!("mul.lo.u32 {sat}, {row}, {branches};"));
    k.line(format!("mul.lo.u32 {at}, {sat}, {hidden};"));
    k.line(format!("add.u32 {at}, {at}, {c};"));
    k.line(format!("mov.u32 {b}, 0;"));
    k.label("branch_loop")?;
    k.line(format!("setp.ge.u32 {more}, {b}, {branches};"));
    k.line(format!("@{more} bra branch_done;"));
    k.line(format!("mad.wide.u32 {address}, {sat}, 4, {scalars};"));
    k.line(format!("ld.global.f32 {s}, [{address}];"));
    k.line(format!("mul.rn.f32 {product}, {yv}, {s};"));
    k.line(format!("mad.wide.u32 {address}, {at}, 4, {stream};"));
    k.line(format!("ld.global.f32 {rv}, [{address}];"));
    k.line(format!("add.rn.f32 {rv}, {rv}, {product};"));
    k.line(format!("st.global.f32 [{address}], {rv};"));
    k.line(format!("add.u32 {at}, {at}, {hidden};"));
    k.line(format!("add.u32 {sat}, {sat}, 1;"));
    k.line(format!("add.u32 {b}, {b}, 1;"));
    k.line("bra branch_loop;");
    k.label("branch_done")?;
    k.line("ret;");
    k.finish()
}

// ---- launches ----

/// The launch of [`stream_norm_f32`] for `rows` rows of `branches` groups of `group`.
#[must_use]
pub fn norm_launch_config(rows: u32, branches: u32, group: u32) -> Option<LaunchConfig> {
    let elements = u64::from(rows) * u64::from(branches) * u64::from(group);
    (rows > 0
        && rows <= 65_535
        && branches > 0
        && group > 0
        && group.is_multiple_of(Q8_BLOCK)
        && elements <= u64::from(u32::MAX))
    .then_some(LaunchConfig {
        grid: [branches, rows, 1],
        block: [RESIDUAL_THREADS, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The launch of [`stream_mix_scalars_f32`] for `rows` rows of `rank` low-rank values and `injects` scalars.
#[must_use]
pub fn row_launch_config(rows: u32, rank: u32, injects: u32) -> Option<LaunchConfig> {
    (rows > 0 && rank > 0 && rank.is_multiple_of(Q8_BLOCK) && injects <= RESIDUAL_THREADS)
        .then_some(LaunchConfig {
            grid: [rows, 1, 1],
            block: [RESIDUAL_THREADS, 1, 1],
            dynamic_shared_bytes: 0,
        })
}

/// The launch of [`stream_mix_read_f32`] and [`stream_write_f32`] for `rows` rows of `hidden` elements a branch.
#[must_use]
pub fn element_launch_config(rows: u32, hidden: u32, branches: u32) -> Option<LaunchConfig> {
    let elements = u64::from(rows) * u64::from(branches) * u64::from(hidden);
    (rows > 0
        && rows <= 65_535
        && branches > 0
        && hidden > 0
        && hidden.is_multiple_of(Q8_BLOCK)
        && elements <= u64::from(u32::MAX))
    .then_some(LaunchConfig {
        grid: [hidden.div_ceil(RESIDUAL_THREADS), rows, 1],
        block: [RESIDUAL_THREADS, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

// ---- the CPU definitions (the kernels' own operations) ----

/// `1 / (1 + exp(-x))` as the kernels compute it.
#[must_use]
pub fn sigmoid_reference(x: f32) -> f32 {
    1.0 / (1.0 + exp_reference(-x))
}

/// `x * sigmoid(x)` as the kernels compute it.
#[must_use]
pub fn silu_reference(x: f32) -> f32 {
    x * sigmoid_reference(x)
}

/// **A block's sum in the kernels' order**: thread `t` of 256 sums `values[t], values[t + 256], ...` from `+0`, each
/// warp's 32 partials fold by the butterfly (offsets 16, 8, 4, 2, 1), the eight warp sums are added ascending from `+0`.
#[must_use]
pub fn block_sum_reference(values: &[f32]) -> f32 {
    let threads = RESIDUAL_THREADS as usize;
    let partial: Vec<f32> = (0..threads)
        .map(|t| {
            values
                .iter()
                .skip(t)
                .step_by(threads)
                .fold(0.0, |a, v| a + v)
        })
        .collect();
    partial
        .chunks(32)
        .map(|warp| {
            let mut lanes: [f32; 32] = std::array::from_fn(|l| warp[l]);
            for offset in [16_usize, 8, 4, 2, 1] {
                let before = lanes;
                for (l, lane) in lanes.iter_mut().enumerate() {
                    *lane = before[l] + before[l ^ offset];
                }
            }
            lanes[0]
        })
        .fold(0.0, |a, v| a + v)
}

/// `1 / sqrt(sum x^2 / len + eps)` in the kernels' order.
#[must_use]
pub fn inverse_rms_reference(values: &[f32], eps: f32) -> f32 {
    let squares: Vec<f32> = values.iter().map(|v| v * v).collect();
    1.0 / (block_sum_reference(&squares) / values.len() as f32 + eps).sqrt()
}

/// [`stream_norm_f32`] of one row: each `group` of `stream` normed by its own inverse, `(x * inverse) * gain`.
#[must_use]
pub fn stream_norm_reference(stream: &[f32], gain: &[f32], group: usize, eps: f32) -> Vec<f32> {
    stream
        .chunks(group)
        .zip(gain.chunks(group))
        .flat_map(|(values, weights)| {
            let inverse = inverse_rms_reference(values, eps);
            values
                .iter()
                .zip(weights)
                .map(move |(v, w)| (v * inverse) * w)
        })
        .collect()
}

/// [`stream_mix_scalars_f32`] of one row of `[down | inject]`'s outputs: `(low, scalars)`.
#[must_use]
pub fn mix_scalars_reference(di: &[f32], rank: usize, branches: usize) -> (Vec<f32>, Vec<f32>) {
    let bf = branches as f32;
    let low = di[..rank].iter().map(|d| silu_reference(d / bf)).collect();
    let scalars = di[rank..]
        .iter()
        .map(|i| sigmoid_reference(i / bf) * 2.0)
        .collect();
    (low, scalars)
}

/// [`stream_mix_read_f32`] of one row: `up` and `n` of `branches x hidden`.
#[must_use]
pub fn mix_read_reference(up: &[f32], n: &[f32], hidden: usize) -> Vec<f32> {
    let branches = up.len() / hidden;
    (0..hidden)
        .map(|c| {
            let term = |b: usize| sigmoid_reference(up[b * hidden + c]) * n[b * hidden + c];
            let acc = (1..branches).fold(term(0), |acc, b| acc + term(b));
            acc / branches as f32
        })
        .collect()
}

/// [`stream_write_f32`] of one row, in place.
pub fn stream_write_reference(stream: &mut [f32], y: &[f32], scalars: &[f32]) {
    for (branch, s) in stream.chunks_mut(y.len()).zip(scalars) {
        for (slot, v) in branch.iter_mut().zip(y) {
            *slot += v * s;
        }
    }
}

/// `q8_quantize_f32`'s codes and scale of one 32-element block (the `_q8` kernels' [`emit_q8_block`]).
#[must_use]
pub fn q8_block_reference(values: &[f32]) -> (Vec<i8>, f32) {
    let peak = values.iter().fold(0.0_f32, |a, v| {
        let m = v.abs();
        if a.is_nan() || m.is_nan() {
            f32::NAN
        } else {
            a.max(m)
        }
    });
    if !peak.is_finite() {
        return (vec![0; values.len()], f32::NAN);
    }
    let d = peak / 127.0;
    let codes = values
        .iter()
        .map(|v| {
            if peak == 0.0 {
                0
            } else {
                ((v / d).round_ties_even() as i32).clamp(-127, 127) as i8
            }
        })
        .collect();
    (codes, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(count: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((f64::from(state >> 8) / f64::from(1_u32 << 24) - 0.5) * f64::from(scale)) as f32
            })
            .collect()
    }

    /// The oracle's `sigmoid` (`tenta_reference::qwen4_exp`, line 586): the correctly rounded `exp`.
    fn oracle_sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + tenta_numerics::tenta_exp(f64::from(-x)) as f32)
    }

    /// The oracle's `centred_rms` (line 612) at the stored `1 + w`: a serial sum of squares from `+0`.
    fn oracle_centred_rms(values: &[f32], stored: &[f32], group: usize, eps: f32) -> Vec<f32> {
        values
            .chunks(group)
            .zip(stored.chunks(group))
            .flat_map(|(chunk, weights)| {
                let squares = chunk.iter().fold(0.0_f32, |s, v| s + v * v);
                let inverse = 1.0 / (squares / chunk.len() as f32 + eps).sqrt();
                chunk.iter().zip(weights).map(move |(v, w)| v * inverse * w)
            })
            .collect()
    }

    fn close(got: &[f32], want: &[f32], bound: f32, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: lengths");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= bound * w.abs().max(1.0),
                "{what}[{i}]: {g} against the oracle's {w}"
            );
        }
    }

    #[test]
    fn every_kernel_builds_for_every_target_with_checked_rounding() {
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            for q8 in [false, true] {
                for kernel in [
                    stream_norm_f32(target, q8).unwrap(),
                    stream_mix_scalars_f32(target, q8).unwrap(),
                    stream_mix_read_f32(target, q8).unwrap(),
                    stream_write_norm_f32(target, q8, 2048).unwrap(),
                ] {
                    assert_eq!(kernel.descriptor.bounds.exact_block, Some([256, 1, 1]));
                    assert_eq!(kernel.descriptor.name.contains("_q8_"), q8);
                    assert_eq!(kernel.image.text().contains("cvt.rni.s32.f32"), q8);
                }
            }
            let write = stream_write_f32(target).unwrap();
            assert_eq!(write.descriptor.args.len(), 5);
            assert!(!write.image.text().contains("fma"));
            // the fused write's multiply and add stay apart, as the write's
            let fused = stream_write_norm_f32(target, false, 2048).unwrap();
            assert!(!fused.image.text().contains("fma"));
            let names: Vec<&str> = fused
                .descriptor
                .args
                .iter()
                .map(|a| a.name.as_str())
                .collect();
            assert_eq!(
                names,
                [
                    "stream", "y", "scalars", "gain", "n", "eps", "slices", "plane"
                ]
            );
            assert_eq!(fused.descriptor.name, "stream_write_norm_f32_g2048");
            for group in [0, 100, 2080, 4352] {
                assert!(
                    stream_write_norm_f32(target, true, group).is_err(),
                    "{group}"
                );
            }
        }
        assert_eq!(
            stream_norm_f32(Target::Sm89, true)
                .unwrap()
                .descriptor
                .args
                .len(),
            7
        );
        assert_eq!(
            stream_mix_scalars_f32(Target::Sm89, false)
                .unwrap()
                .descriptor
                .args
                .len(),
            9
        );
    }

    #[test]
    fn the_launches_refuse_what_the_kernels_do_not_take() {
        assert_eq!(norm_launch_config(3, 4, 2048).unwrap().grid, [4, 3, 1]);
        assert!(norm_launch_config(0, 4, 2048).is_none());
        assert!(norm_launch_config(1, 4, 100).is_none());
        assert_eq!(row_launch_config(5, 256, 4).unwrap().grid, [5, 1, 1]);
        assert!(row_launch_config(5, 250, 4).is_none());
        assert!(row_launch_config(5, 256, 257).is_none());
        assert_eq!(element_launch_config(2, 2048, 4).unwrap().grid, [8, 2, 1]);
        assert!(element_launch_config(2, 2040, 4).is_none());
    }

    #[test]
    fn the_definitions_answer_the_oracle_within_a_few_units() {
        let (hidden, branches, rank) = (2048, 4, 256);
        let width = hidden * branches;
        let stream = values(width, 7, 6.0);
        // a stored `1 + w`, w small
        let stored: Vec<f32> = values(width, 11, 0.2).iter().map(|w| 1.0 + w).collect();
        let eps = 1e-6;
        let n = stream_norm_reference(&stream, &stored, hidden, eps);
        close(
            &n,
            &oracle_centred_rms(&stream, &stored, hidden, eps),
            2e-6,
            "norm",
        );

        let di = values(rank + branches, 13, 8.0);
        let (low, scalars) = mix_scalars_reference(&di, rank, branches);
        let bf = branches as f32;
        let want_low: Vec<f32> = di[..rank]
            .iter()
            .map(|d| d / bf * oracle_sigmoid(d / bf))
            .collect();
        close(&low, &want_low, 1e-6, "low");
        let want_scalars: Vec<f32> = di[rank..]
            .iter()
            .map(|i| 2.0 * oracle_sigmoid(i / bf))
            .collect();
        close(&scalars, &want_scalars, 1e-6, "scalars");

        let up = values(width, 17, 10.0);
        let x = mix_read_reference(&up, &n, hidden);
        let want_x: Vec<f32> = (0..hidden)
            .map(|c| {
                let mut slot = 0.0_f32;
                for b in 0..branches {
                    let term = oracle_sigmoid(up[b * hidden + c]) * n[b * hidden + c];
                    slot = if b == 0 { term } else { slot + term };
                }
                slot / bf
            })
            .collect();
        close(&x, &want_x, 1e-6, "block input");

        // the write is the oracle's operations exactly
        let y = values(hidden, 19, 3.0);
        let mut written = stream.clone();
        stream_write_reference(&mut written, &y, &scalars);
        for (b, branch) in written.chunks(hidden).enumerate() {
            for (c, value) in branch.iter().enumerate() {
                assert_eq!(
                    value.to_bits(),
                    (stream[b * hidden + c] + y[c] * scalars[b]).to_bits()
                );
            }
        }
    }

    #[test]
    fn the_block_sum_is_the_rms_norm_kernels_order() {
        let row = values(2048, 23, 5.0);
        let gain = vec![1.0_f32; 2048];
        let by_norm = super::super::rms_norm::rms_norm_reference(&row, &gain, 1e-6);
        let by_stream = stream_norm_reference(&row, &gain, 2048, 1e-6);
        assert!(
            by_norm
                .iter()
                .zip(&by_stream)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }

    #[test]
    fn a_q8_block_is_the_quantisers() {
        let block: Vec<f32> = (0..32).map(|i| i as f32 - 12.5).collect();
        let (codes, d) = q8_block_reference(&block);
        assert_eq!(d, 18.5 / 127.0);
        assert_eq!(codes[0], (-12.5_f32 / d).round_ties_even() as i8);
        assert_eq!(codes[31], 127);
        assert_eq!(q8_block_reference(&[0.0; 32]), (vec![0; 32], 0.0));
        let (codes, d) = q8_block_reference(&[f32::INFINITY; 32]);
        assert!(d.is_nan() && codes.iter().all(|c| *c == 0));
    }
}
