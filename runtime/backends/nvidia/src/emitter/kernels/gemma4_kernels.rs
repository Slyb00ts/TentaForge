// =============================================================================
// File: gemma4_kernels.rs
// Description: The Gemma 4 block's kernels between its products: the norms that feed a Q4_0 product, the sandwich norms
//              and the layer's output scale, the tanh GeGLU, the head norms and the rotary, the per-layer inputs, and
//              the write of a layer's keys and values into its place of the position-major pool.
//              Each repeats a host reference of this file operation for operation.
// Example: gemma4_norm_f32(Target::Sm86)?
// =============================================================================

//! **NVIDIA's definition** (ADR-0016 amendment of 2026-12-02, slice 6; bits are equal within an architecture, not
//! across):
//! - A norm is `rms_norm_f32`'s: the tree order of [`super::rms_norm::rms_norm_reference`] (thread `t` of 256 sums the
//!   squares of elements `t, t + 256, ...` from `+0`, the warps fold by the butterfly, the eight warp sums are added in
//!   order), then `(x * inverse) * gain`. A value head's norm has no gain: `x * inverse`.
//! - A product's activations are the `Q4_0` product's own quantiser ([`super::q4_0_gemm`]), on the normed `f32` row.
//! - The sandwich adds `rms(update) * gain` to the state, then multiplies the state by the layer's output scale where
//!   the layer ends: `x = (x + ((u * inverse) * gain)) * scale`.
//! - The GELU is the tanh form in `f32` ([`gelu_tanh_reference`]), written as the logistic it equals,
//!   `0.5 x (1 + tanh u) = x / (1 + exp(-2 u))`, which subtracts nothing, over the crate's fixed `exp`
//!   ([`super::elementwise::exp_reference`]).
//! - The rotary turns pair `i` of a head of `H`, elements `i` and `i + H / 2`, by the host's angle row (the cosines,
//!   then the sines): `(lo, hi) -> (lo * c - hi * s, hi * c + lo * s)`, each product rounded.
//! - The token embedding and the per-layer table are `kquant_q6k_gather_f32`'s rows (`(d * scale) * code`, the CPU's);
//!   the embedding's scale is the first norm's entry ([`gemma4_norm_f32`] `entry`).
//!
//! Every operation is `.rn` and none is fused, but the `exp`'s own `fma.rn`.
//!
//! **A thread's elements.** A row kernel runs 256 threads; thread `t` holds the elements `t + 256 j`, so lanes
//! `0..32` of warp `w` hold the 32 elements of activation block `8 j + w` at turn `j` and quantise it together.

use super::elementwise::emit_exp;
use super::mxfp4_quantize::emit_block_quantize;
use super::q4_0_gemm::{BLOCK_RECORD_BYTES, emit_q8_block};
use crate::emitter::{EmitError, KernelBuilder, KernelPrelude, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Threads of a row kernel; the norms' order depends on it.
pub(super) const ROW_THREADS: u32 = 256;

/// Elements of a per-layer input slice: one a thread.
pub const PER_LAYER_WIDTH: u32 = 256;

/// `sqrt(2 / pi)` in `f32`.
const ROOT_TWO_OVER_PI: u32 = 0x3F4C_422A;
/// `0.044715` in `f32`.
const CUBIC: u32 = 0x3D37_2713;

pub(super) fn regs(k: &mut KernelBuilder, class: RegClass, count: usize) -> Vec<Reg> {
    (0..count).map(|_| k.reg(class)).collect()
}

/// `tanh`-form GELU in `f32`: `x / (1 + exp(-2 u))`, `u = sqrt(2 / pi) (x + 0.044715 x^3)`, which is
/// `0.5 x (1 + tanh u)`.
#[must_use]
pub fn gelu_tanh_reference(x: f32) -> f32 {
    let cube = (x * x) * x;
    let inner = x + cube * f32::from_bits(CUBIC);
    let u = inner * f32::from_bits(ROOT_TWO_OVER_PI);
    let e = super::elementwise::exp_reference(-(u + u));
    x / (e + 1.0)
}

/// Emits [`gelu_tanh_reference`] of `x`, returning the result register.
pub(super) fn emit_gelu(k: &mut KernelBuilder, x: Reg) -> Reg {
    let f = regs(k, RegClass::F32, 3);
    let (cube, u, out) = (f[0], f[1], f[2]);
    k.line(format!("mul.rn.f32 {cube}, {x}, {x};"));
    k.line(format!("mul.rn.f32 {cube}, {cube}, {x};"));
    k.line(format!("mul.rn.f32 {cube}, {cube}, 0f{CUBIC:08X};"));
    k.line(format!("add.rn.f32 {u}, {x}, {cube};"));
    k.line(format!("mul.rn.f32 {u}, {u}, 0f{ROOT_TWO_OVER_PI:08X};"));
    k.line(format!("add.rn.f32 {u}, {u}, {u};"));
    k.line(format!("neg.f32 {u}, {u};"));
    let e = emit_exp(k, u);
    k.line(format!("add.rn.f32 {e}, {e}, 0f3F800000;"));
    k.line(format!("div.rn.f32 {out}, {x}, {e};"));
    out
}

/// A row's inverse root by `rms_norm_f32`'s order from each thread's partial sum of squares `partial`: the butterfly,
/// the warp sums to the 32 shared bytes at `slot`, the eight added in order from `+0`, then `1 / sqrt(total / count +
/// eps)`. Every thread of the block runs it and gets the inverse.
pub(super) fn emit_inverse(
    k: &mut KernelBuilder,
    partial: Reg,
    lane: Reg,
    wid: Reg,
    count: Reg,
    eps: Reg,
    slot: u32,
) -> Reg {
    let f = regs(k, RegClass::F32, 4);
    let (peer, total, value, inverse) = (f[0], f[1], f[2], f[3]);
    let r = regs(k, RegClass::B32, 1);
    let at = r[0];
    let leader = k.reg(RegClass::Pred);
    for offset in [16, 8, 4, 2, 1] {
        k.line(format!(
            "shfl.sync.bfly.b32 {peer}, {partial}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("add.rn.f32 {partial}, {partial}, {peer};"));
    }
    k.line(format!("setp.eq.u32 {leader}, {lane}, 0;"));
    k.line(format!("mov.u32 {at}, smem;"));
    k.line(format!("add.u32 {at}, {at}, {slot};"));
    k.line(format!("mad.lo.u32 {at}, {wid}, 4, {at};"));
    k.line(format!("@{leader} st.shared.f32 [{at}], {partial};"));
    k.line("bar.sync 0;");
    k.line(format!("mov.u32 {at}, smem;"));
    k.line(format!("mov.b32 {total}, 0f00000000;"));
    for word in 0..8 {
        k.line(format!(
            "ld.shared.f32 {value}, [{at}+{}];",
            slot + 4 * word
        ));
        k.line(format!("add.rn.f32 {total}, {total}, {value};"));
    }
    k.line(format!("cvt.rn.f32.u32 {value}, {count};"));
    k.line(format!("div.rn.f32 {total}, {total}, {value};"));
    k.line(format!("add.rn.f32 {total}, {total}, {eps};"));
    k.line(format!("sqrt.rn.f32 {total}, {total};"));
    k.line(format!("div.rn.f32 {inverse}, 0f3F800000, {total};"));
    inverse
}

/// The thread, lane and warp of a row kernel.
pub(super) fn emit_thread(k: &mut KernelBuilder) -> (Reg, Reg, Reg) {
    let r = regs(k, RegClass::B32, 3);
    let (tid, lane, wid) = (r[0], r[1], r[2]);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    (tid, lane, wid)
}

/// Emits a BF16 load at `[addr]` (or `[addr+offset]`) widened exactly into `f32` register `dst`.
fn emit_load_bf16_as_f32(k: &mut KernelBuilder, dst: Reg, addr: Reg, offset: Option<u32>) {
    let half = k.reg(RegClass::B16);
    let bits = k.reg(RegClass::B32);
    match offset {
        Some(off) if off > 0 => {
            k.line(format!("ld.global.u16 {half}, [{addr}+{off}];"));
        }
        _ => {
            k.line(format!("ld.global.u16 {half}, [{addr}];"));
        }
    }
    k.line(format!("cvt.u32.u16 {bits}, {half};"));
    k.line(format!("shl.b32 {bits}, {bits}, 16;"));
    k.line(format!("mov.b32 {dst}, {bits};"));
}

/// A row's base address (`row` of `x`, `w` values) and this thread's sum of squares of its elements `tid + 256 j`
/// from `+0`, each first multiplied by `scale` and written back where there is one.
pub(super) fn emit_row_squares(
    k: &mut KernelBuilder,
    x: Reg,
    row: Reg,
    tid: Reg,
    w: Reg,
    scale: Option<Reg>,
) -> Result<(Reg, Reg), EmitError> {
    let (base, at) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let i = k.reg(RegClass::B32);
    let f = regs(k, RegClass::F32, 3);
    let (partial, v, square) = (f[0], f[1], f[2]);
    let more = k.reg(RegClass::Pred);
    k.line(format!("mul.wide.u32 {base}, {row}, {w};"));
    k.line(format!("shl.b64 {base}, {base}, 2;"));
    k.line(format!("add.u64 {base}, {base}, {x};"));
    k.line(format!("mov.b32 {partial}, 0f00000000;"));
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("SUM")?;
    k.line(format!("mad.wide.u32 {at}, {i}, 4, {base};"));
    k.line(format!("ld.global.f32 {v}, [{at}];"));
    if let Some(scale) = scale {
        k.line(format!("mul.rn.f32 {v}, {v}, {scale};"));
        k.line(format!("st.global.f32 [{at}], {v};"));
    }
    k.line(format!("mul.rn.f32 {square}, {v}, {v};"));
    k.line(format!("add.rn.f32 {partial}, {partial}, {square};"));
    k.line(format!("add.u32 {i}, {i}, {ROW_THREADS};"));
    k.line(format!("setp.lt.u32 {more}, {i}, {w};"));
    k.line(format!("@{more} bra SUM;"));
    Ok((base, partial))
}

/// The code and record addresses of element `element` of row `row` (`w` wide) and of its block.
fn emit_q8_addresses(
    k: &mut KernelBuilder,
    codes: Reg,
    records: Reg,
    row: Reg,
    w: Reg,
    element: Reg,
) -> (Reg, Reg) {
    let (code_at, record_at) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let index = k.reg(RegClass::B32);
    k.line(format!("mad.lo.u32 {index}, {row}, {w}, {element};"));
    k.line(format!("cvt.u64.u32 {code_at}, {index};"));
    k.line(format!("add.u64 {code_at}, {code_at}, {codes};"));
    k.line(format!("shr.u32 {index}, {index}, 5;"));
    k.line(format!(
        "mad.wide.u32 {record_at}, {index}, {BLOCK_RECORD_BYTES}, {records};"
    ));
    (code_at, record_at)
}

/// **The form a row kernel writes its product's activations in**: the program's matrices' one activation form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActivationBlocks {
    /// The `Q4_0` and affine products' `Q8` blocks ([`super::q4_0_gemm`]'s quantiser): codes, and a block's record.
    Q8,
    /// The W4A4 product's MXFP4 blocks ([`super::mxfp4_quantize`]'s quantiser, Quark's `even_round` scale and
    /// half-even codes): `x_codes` the code bytes, `K / 2` a row, `x_blocks` the E8M0 scale bytes, `K / 32` a row.
    Mxfp4,
    /// The `f32` values themselves into `x_codes` (`K` a row; `x_blocks` unread): a `BF16` head's or NVFP4 feed-forward's input.
    F32,
    /// The `BF16` values (rounded to nearest even, `cvt.rn.bf16.f32`, `round_rows_bf16`'s bits) into `x_codes` (`2 * K`
    /// bytes a row; `x_blocks` unread): a `BF16` attention product's input.
    Bf16,
}

impl ActivationBlocks {
    /// The bytes a row of `width` values takes in the codes (`x_codes`) and in the blocks (`x_blocks`).
    #[must_use]
    pub const fn row_bytes(self, width: usize) -> (usize, usize) {
        match self {
            Self::Q8 => (width, width / 32 * BLOCK_RECORD_BYTES as usize),
            Self::Mxfp4 => (width / 2, width / 32),
            Self::F32 => (width * 4, 0),
            Self::Bf16 => (width * 2, 0),
        }
    }

    /// The kernel name's mark of the form: `q8`, `mx`, `out` or `bf16`.
    pub(super) const fn mark(self) -> &'static str {
        match self {
            Self::Q8 => "q8",
            Self::Mxfp4 => "mx",
            Self::F32 => "out",
            Self::Bf16 => "bf16",
        }
    }
}

/// Emits the activation of element `element` of row `row` (`w` wide), value `v`, in `blocks`' form; every lane of the
/// warp calls it, lane `lane` holding element `lane` of its 32-element block.
pub(super) fn emit_activation(
    k: &mut KernelBuilder,
    blocks: ActivationBlocks,
    v: Reg,
    lane: Reg,
    [codes, records]: [Reg; 2],
    [row, w, element]: [Reg; 3],
) -> Result<(), EmitError> {
    match blocks {
        ActivationBlocks::Q8 => {
            let (code_at, record_at) = emit_q8_addresses(k, codes, records, row, w, element);
            emit_q8_block(k, v, lane, code_at, record_at);
        }
        ActivationBlocks::Mxfp4 => {
            let index = k.reg(RegClass::B32);
            k.line(format!("mad.lo.u32 {index}, {row}, {w}, {element};"));
            k.line(format!("shr.u32 {index}, {index}, 5;"));
            emit_block_quantize(k, v, lane, index, codes, records, None)?;
        }
        ActivationBlocks::F32 => {
            let index = k.reg(RegClass::B32);
            let at = k.reg(RegClass::B64);
            k.line(format!("mad.lo.u32 {index}, {row}, {w}, {element};"));
            k.line(format!("mad.wide.u32 {at}, {index}, 4, {codes};"));
            k.line(format!("st.global.f32 [{at}], {v};"));
        }
        ActivationBlocks::Bf16 => {
            let index = k.reg(RegClass::B32);
            let at = k.reg(RegClass::B64);
            let half = k.reg(RegClass::B16);
            k.line(format!("mad.lo.u32 {index}, {row}, {w}, {element};"));
            k.line(format!("mad.wide.u32 {at}, {index}, 2, {codes};"));
            k.line(format!("cvt.rn.bf16.f32 {half}, {v};"));
            k.line(format!("st.global.b16 [{at}], {half};"));
        }
    }
    Ok(())
}

/// Builds `gemma4_norm_{q8,mx,out}_f32(x, gain, x_codes, x_blocks, w, eps)`, or, `entry`,
/// `gemma4_entry_norm_{q8,mx,out}_f32(x, gain, x_codes, x_blocks, w, eps, scale)`: each row of `x` (`w` values, a multiple
/// of 256) normed with `gain` and written in `blocks`' form (a product's activation blocks, or the normed `f32` values);
/// the normed row is not stored in `x`. The entry first multiplies the row by
/// `scale` (the embedding's) and writes it back. Block `(256, 1, 1)`, grid [`row_launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn gemma4_norm_f32(
    target: Target,
    entry: bool,
    blocks: ActivationBlocks,
) -> Result<PtxKernel, EmitError> {
    let name = format!(
        "gemma4_{}norm_{}_f32",
        if entry { "entry_" } else { "" },
        blocks.mark()
    );
    let mut k = KernelBuilder::new(target, &name)?;
    k.exact_block([ROW_THREADS, 1, 1])?;
    k.shared(32, 0);
    for name in ["x", "gain", "x_codes", "x_blocks"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("w", ArgKind::U32)?;
    k.param("eps", ArgKind::F32)?;
    if entry {
        k.param("scale", ArgKind::F32)?;
    }
    let (x, gain, codes, records) = (
        k.ld_param("x")?,
        k.ld_param("gain")?,
        k.ld_param("x_codes")?,
        k.ld_param("x_blocks")?,
    );
    let (w, eps) = (k.ld_param("w")?, k.ld_param("eps")?);
    let scale = if entry {
        Some(k.ld_param("scale")?)
    } else {
        None
    };
    let (tid, lane, wid) = emit_thread(&mut k);
    let r = regs(&mut k, RegClass::B32, 2);
    let (row, i) = (r[0], r[1]);
    let at = k.reg(RegClass::B64);
    let f = regs(&mut k, RegClass::F32, 2);
    let (v, g) = (f[0], f[1]);
    let more = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    let (base, partial) = emit_row_squares(&mut k, x, row, tid, w, scale)?;
    let inverse = emit_inverse(&mut k, partial, lane, wid, w, eps, 0);
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("QUANTISE")?;
    k.line(format!("mad.wide.u32 {at}, {i}, 4, {base};"));
    k.line(format!("ld.global.f32 {v}, [{at}];"));
    k.line(format!("mad.wide.u32 {at}, {i}, 4, {gain};"));
    k.line(format!("ld.global.nc.f32 {g}, [{at}];"));
    k.line(format!("mul.rn.f32 {v}, {v}, {inverse};"));
    k.line(format!("mul.rn.f32 {v}, {v}, {g};"));
    emit_activation(&mut k, blocks, v, lane, [codes, records], [row, w, i])?;
    k.line(format!("add.u32 {i}, {i}, {ROW_THREADS};"));
    k.line(format!("setp.lt.u32 {more}, {i}, {w};"));
    k.line(format!("@{more} bra QUANTISE;"));
    k.line("ret;");
    k.finish()
}

/// What [`gemma4_sandwich_f32`] quantises after it updates the state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SandwichThen {
    /// The next norm of the state, with `next_gain`: the attention's output feeding the feed-forward, or a layer's
    /// end feeding the next layer's attention.
    Norm,
    /// The state itself: the feed-forward's output feeding the per-layer input gate.
    Plain,
}

/// Builds `gemma4_sandwich_{norm,plain}[_scaled]_f32(x, u, post_gain, next_gain, x_codes, x_blocks, w, eps, scale)`:
/// each row `x += rms(u) * post_gain` (`u` an update of the same width, `w` a multiple of 256), then, `scaled`, `x *=
/// scale` (the layer's output scale), written back; then the activation blocks of `rms(x) * next_gain` ([`SandwichThen::Norm`])
/// or of `x` ([`SandwichThen::Plain`], `next_gain` unread). Block `(256, 1, 1)`, grid [`row_launch_config`]. With
/// `exchange`, `all_reduce_gemma4_sandwich_..`: a pair's all-reduce of the `u` rows run first by the kernel's own blocks
/// (each its row, `crate::tp::exchange`), so the sums are the separate all-reduce's and the rows the separate kernel's, bit
/// for bit; the prelude's parameters follow.
///
/// `columns`, a row's elements a thread ([`register_columns`] of the row's width), builds the register form for rows of
/// exactly `256 * columns` (`_c{columns}` in the name): each thread loads all of its elements of `u`, `x` and both gains
/// at once and keeps the state in registers between the passes, so its loads are in flight together where the loop
/// form waits on each in turn; every operation, and the order of every sum, is the loop form's, bit for bit. `None`
/// builds the loop form, for any width a multiple of 256.
///
/// # Errors
/// A `columns` of zero or past [`REGISTER_COLUMNS_MOST`], or a builder error.
pub fn gemma4_sandwich_f32(
    target: Target,
    then: SandwichThen,
    scaled: bool,
    columns: Option<u32>,
    blocks: ActivationBlocks,
    exchange: Option<&KernelPrelude>,
) -> Result<PtxKernel, EmitError> {
    build_gemma4_sandwich(target, then, scaled, columns, blocks, exchange, false)
}

/// Builds `gemma4_sandwich_*_bf16u`: [`gemma4_sandwich_f32`] keeping the residual stream `x` in `f32` while reading
/// the update `u` as BF16 (`u16`, 2 bytes an element, widened exactly to `f32`).
///
/// # Errors
/// Only a builder error or an unsupported `columns`.
pub fn gemma4_sandwich_bf16_u(
    target: Target,
    then: SandwichThen,
    scaled: bool,
    columns: Option<u32>,
    blocks: ActivationBlocks,
    exchange: Option<&KernelPrelude>,
) -> Result<PtxKernel, EmitError> {
    build_gemma4_sandwich(target, then, scaled, columns, blocks, exchange, true)
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn build_gemma4_sandwich(
    target: Target,
    then: SandwichThen,
    scaled: bool,
    columns: Option<u32>,
    blocks: ActivationBlocks,
    exchange: Option<&KernelPrelude>,
    u_bf16: bool,
) -> Result<PtxKernel, EmitError> {
    if columns.is_some_and(|c| c == 0 || c > REGISTER_COLUMNS_MOST) {
        return Err(EmitError::BadOperand(
            "a sandwich's register form of 1 to 32 elements a thread",
        ));
    }
    let name = format!(
        "{}gemma4_sandwich_{}{}{}{}_{}",
        if exchange.is_some() {
            "all_reduce_"
        } else {
            ""
        },
        if then == SandwichThen::Norm {
            "norm"
        } else {
            "plain"
        },
        if scaled { "_scaled" } else { "" },
        // the `Q8` kernels keep their names
        match blocks {
            ActivationBlocks::Q8 => "",
            ActivationBlocks::Mxfp4 => "_mx",
            ActivationBlocks::F32 => "_out",
            ActivationBlocks::Bf16 => "_bf16",
        },
        columns.map_or(String::new(), |c| format!("_c{c}")),
        if u_bf16 { "bf16u" } else { "f32" }
    );
    let mut k = KernelBuilder::new(target, &name)?;
    k.exact_block([ROW_THREADS, 1, 1])?;
    k.shared(64, 0);
    for name in ["x", "u", "post_gain", "next_gain", "x_codes", "x_blocks"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("w", ArgKind::U32)?;
    k.param("eps", ArgKind::F32)?;
    k.param("scale", ArgKind::F32)?;
    let (x, u, post_gain, next_gain) = (
        k.ld_param("x")?,
        k.ld_param("u")?,
        k.ld_param("post_gain")?,
        k.ld_param("next_gain")?,
    );
    let (codes, records) = (k.ld_param("x_codes")?, k.ld_param("x_blocks")?);
    let (w, eps, scale) = (k.ld_param("w")?, k.ld_param("eps")?, k.ld_param("scale")?);
    if let Some(exchange) = exchange {
        k.prelude(exchange)?;
    }
    let (tid, lane, wid) = emit_thread(&mut k);
    if let Some(columns) = columns {
        emit_sandwich_registers(
            &mut k,
            (then, scaled, columns, blocks, u_bf16),
            [x, u, post_gain, next_gain, codes, records],
            (w, eps, scale),
            (tid, lane, wid),
        )?;
        k.line("ret;");
        return k.finish();
    }
    let (u_bytes, u_shift) = if u_bf16 { (2, 1) } else { (4, 2) };
    let r = regs(&mut k, RegClass::B32, 2);
    let (row, i) = (r[0], r[1]);
    let d = regs(&mut k, RegClass::B64, 5);
    let (x_off, u_off, at, x_at, u_at) = (d[0], d[1], d[2], d[3], d[4]);
    let f = regs(&mut k, RegClass::F32, 5);
    let (partial, v, g, xv, square) = (f[0], f[1], f[2], f[3], f[4]);
    let more = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mul.wide.u32 {x_off}, {row}, {w};"));
    k.line(format!("shl.b64 {u_off}, {x_off}, {u_shift};"));
    k.line(format!("shl.b64 {x_off}, {x_off}, 2;"));
    k.line(format!("mov.b32 {partial}, 0f00000000;"));
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("SUM_UPDATE")?;
    k.line(format!("mul.wide.u32 {u_at}, {i}, {u_bytes};"));
    k.line(format!("add.u64 {u_at}, {u_at}, {u_off};"));
    k.line(format!("add.u64 {u_at}, {u_at}, {u};"));
    if u_bf16 {
        emit_load_bf16_as_f32(&mut k, v, u_at, None);
    } else {
        k.line(format!("ld.global.f32 {v}, [{u_at}];"));
    }
    k.line(format!("mul.rn.f32 {v}, {v}, {v};"));
    k.line(format!("add.rn.f32 {partial}, {partial}, {v};"));
    k.line(format!("add.u32 {i}, {i}, {ROW_THREADS};"));
    k.line(format!("setp.lt.u32 {more}, {i}, {w};"));
    k.line(format!("@{more} bra SUM_UPDATE;"));
    let inverse = emit_inverse(&mut k, partial, lane, wid, w, eps, 0);
    // the state's update, written back, and the squares of the new state in each thread's order
    let state_partial = k.reg(RegClass::F32);
    k.line(format!("mov.b32 {state_partial}, 0f00000000;"));
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("UPDATE")?;
    k.line(format!("mul.wide.u32 {u_at}, {i}, {u_bytes};"));
    k.line(format!("add.u64 {at}, {u_at}, {u_off};"));
    k.line(format!("add.u64 {at}, {at}, {u};"));
    if u_bf16 {
        emit_load_bf16_as_f32(&mut k, v, at, None);
    } else {
        k.line(format!("ld.global.f32 {v}, [{at}];"));
    }
    k.line(format!("mad.wide.u32 {at}, {i}, 4, {post_gain};"));
    k.line(format!("ld.global.nc.f32 {g}, [{at}];"));
    k.line(format!("mul.wide.u32 {x_at}, {i}, 4;"));
    k.line(format!("add.u64 {x_at}, {x_at}, {x_off};"));
    k.line(format!("add.u64 {x_at}, {x_at}, {x};"));
    k.line(format!("ld.global.f32 {xv}, [{x_at}];"));
    k.line(format!("mul.rn.f32 {v}, {v}, {inverse};"));
    k.line(format!("mul.rn.f32 {v}, {v}, {g};"));
    k.line(format!("add.rn.f32 {xv}, {xv}, {v};"));
    if scaled {
        k.line(format!("mul.rn.f32 {xv}, {xv}, {scale};"));
    }
    k.line(format!("st.global.f32 [{x_at}], {xv};"));
    match then {
        SandwichThen::Norm => {
            k.line(format!("mul.rn.f32 {square}, {xv}, {xv};"));
            k.line(format!(
                "add.rn.f32 {state_partial}, {state_partial}, {square};"
            ));
        }
        SandwichThen::Plain => {
            emit_activation(&mut k, blocks, xv, lane, [codes, records], [row, w, i])?;
        }
    }
    k.line(format!("add.u32 {i}, {i}, {ROW_THREADS};"));
    k.line(format!("setp.lt.u32 {more}, {i}, {w};"));
    k.line(format!("@{more} bra UPDATE;"));
    if then == SandwichThen::Norm {
        let inverse = emit_inverse(&mut k, state_partial, lane, wid, w, eps, 32);
        k.line(format!("mov.u32 {i}, {tid};"));
        k.label("QUANTISE")?;
        k.line(format!("mul.wide.u32 {x_at}, {i}, 4;"));
        k.line(format!("add.u64 {x_at}, {x_at}, {x_off};"));
        k.line(format!("add.u64 {x_at}, {x_at}, {x};"));
        k.line(format!("ld.global.f32 {xv}, [{x_at}];"));
        k.line(format!("mad.wide.u32 {at}, {i}, 4, {next_gain};"));
        k.line(format!("ld.global.nc.f32 {g}, [{at}];"));
        k.line(format!("mul.rn.f32 {xv}, {xv}, {inverse};"));
        k.line(format!("mul.rn.f32 {xv}, {xv}, {g};"));
        emit_activation(&mut k, blocks, xv, lane, [codes, records], [row, w, i])?;
        k.line(format!("add.u32 {i}, {i}, {ROW_THREADS};"));
        k.line(format!("setp.lt.u32 {more}, {i}, {w};"));
        k.line(format!("@{more} bra QUANTISE;"));
    }
    k.line("ret;");
    k.finish()
}

/// The most elements a thread of a row kernel's register form holds: 32, a row of 8,192.
pub const REGISTER_COLUMNS_MOST: u32 = 32;

/// The elements a thread of [`gemma4_sandwich_f32`]'s register form holds for rows of `w`, the model's own width:
/// `w / 256` where `w` is a multiple of 256 and the form holds it, `None` (the loop form) elsewhere. A function of the
/// row's width alone, never of a pass's rows.
#[must_use]
pub const fn register_columns(w: u32) -> Option<u32> {
    if w > 0 && w.is_multiple_of(ROW_THREADS) && w / ROW_THREADS <= REGISTER_COLUMNS_MOST {
        Some(w / ROW_THREADS)
    } else {
        None
    }
}

/// The body of [`gemma4_sandwich_f32`]'s register form: the loop form's operations in its order, element `tid + 256 j`
/// at turn `j`, with every load issued before the first sum.
fn emit_sandwich_registers(
    k: &mut KernelBuilder,
    (then, scaled, columns, blocks, u_bf16): (SandwichThen, bool, u32, ActivationBlocks, bool),
    [x, u, post_gain, next_gain, codes, records]: [Reg; 6],
    (w, eps, scale): (Reg, Reg, Reg),
    (tid, lane, wid): (Reg, Reg, Reg),
) -> Result<(), EmitError> {
    let n = columns as usize;
    let (u_bytes, u_shift) = if u_bf16 { (2, 1) } else { (4, 2) };
    let (row, i) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    let (x_off, u_off, x_at, u_at, gain_at, next_at) = (
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mul.wide.u32 {x_off}, {row}, {w};"));
    k.line(format!("shl.b64 {u_off}, {x_off}, {u_shift};"));
    k.line(format!("shl.b64 {x_off}, {x_off}, 2;"));
    // this thread's first element of each row: `x` and `u` at the row, the gains at element `tid`
    k.line(format!("mul.wide.u32 {gain_at}, {tid}, 4;"));
    if u_bf16 {
        k.line(format!("mul.wide.u32 {u_at}, {tid}, 2;"));
        k.line(format!("add.u64 {u_at}, {u_at}, {u_off};"));
    } else {
        k.line(format!("add.u64 {u_at}, {gain_at}, {u_off};"));
    }
    k.line(format!("add.u64 {x_at}, {gain_at}, {x_off};"));
    k.line(format!("add.u64 {x_at}, {x_at}, {x};"));
    k.line(format!("add.u64 {u_at}, {u_at}, {u};"));
    k.line(format!("add.u64 {next_at}, {gain_at}, {next_gain};"));
    k.line(format!("add.u64 {gain_at}, {gain_at}, {post_gain};"));
    let (uv, xv, gv) = (
        regs(k, RegClass::F32, n),
        regs(k, RegClass::F32, n),
        regs(k, RegClass::F32, n),
    );
    let nv = if then == SandwichThen::Norm {
        regs(k, RegClass::F32, n)
    } else {
        Vec::new()
    };
    let u_stride = u_bytes * ROW_THREADS;
    let gain_stride = 4 * ROW_THREADS;
    for (j, &value) in (0_u32..).zip(&uv) {
        let at = u_stride * j;
        if u_bf16 {
            emit_load_bf16_as_f32(k, value, u_at, Some(at));
        } else {
            k.line(format!("ld.global.f32 {value}, [{u_at}+{at}];"));
        }
    }
    for (j, (&state, gain)) in (0_u32..).zip(xv.iter().zip(&gv)) {
        let gat = gain_stride * j;
        k.line(format!("ld.global.f32 {state}, [{x_at}+{gat}];"));
        k.line(format!("ld.global.nc.f32 {gain}, [{gain_at}+{gat}];"));
        if let Some(next) = nv.get(j as usize) {
            k.line(format!("ld.global.nc.f32 {next}, [{next_at}+{gat}];"));
        }
    }
    let f = regs(k, RegClass::F32, 3);
    let (partial, v, square) = (f[0], f[1], f[2]);
    k.line(format!("mov.b32 {partial}, 0f00000000;"));
    for value in &uv {
        k.line(format!("mul.rn.f32 {v}, {value}, {value};"));
        k.line(format!("add.rn.f32 {partial}, {partial}, {v};"));
    }
    let inverse = emit_inverse(k, partial, lane, wid, w, eps, 0);
    let state_partial = k.reg(RegClass::F32);
    k.line(format!("mov.b32 {state_partial}, 0f00000000;"));
    for (j, ((&xj, value), gain)) in (0_u32..).zip(xv.iter().zip(&uv).zip(&gv)) {
        let gat = gain_stride * j;
        k.line(format!("mul.rn.f32 {v}, {value}, {inverse};"));
        k.line(format!("mul.rn.f32 {v}, {v}, {gain};"));
        k.line(format!("add.rn.f32 {xj}, {xj}, {v};"));
        if scaled {
            k.line(format!("mul.rn.f32 {xj}, {xj}, {scale};"));
        }
        k.line(format!("st.global.f32 [{x_at}+{gat}], {xj};"));
        match then {
            SandwichThen::Norm => {
                k.line(format!("mul.rn.f32 {square}, {xj}, {xj};"));
                k.line(format!(
                    "add.rn.f32 {state_partial}, {state_partial}, {square};"
                ));
            }
            SandwichThen::Plain => {
                k.line(format!("add.u32 {i}, {tid}, {};", ROW_THREADS * j));
                emit_activation(k, blocks, xj, lane, [codes, records], [row, w, i])?;
            }
        }
    }
    if then == SandwichThen::Norm {
        let inverse = emit_inverse(k, state_partial, lane, wid, w, eps, 32);
        for (j, (&xj, next)) in (0_u32..).zip(xv.iter().zip(&nv)) {
            k.line(format!("mul.rn.f32 {xj}, {xj}, {inverse};"));
            k.line(format!("mul.rn.f32 {xj}, {xj}, {next};"));
            k.line(format!("add.u32 {i}, {tid}, {};", ROW_THREADS * j));
            emit_activation(k, blocks, xj, lane, [codes, records], [row, w, i])?;
        }
    }
    Ok(())
}

/// The host reference of [`gemma4_sandwich_f32`]'s state: `(x + rms(u) * post_gain) * scale`, `scale` where the layer
/// ends.
#[must_use]
pub fn sandwich_reference(
    x: &[f32],
    u: &[f32],
    post_gain: &[f32],
    scale: Option<f32>,
    epsilon: f32,
) -> Vec<f32> {
    let normed = super::rms_norm::rms_norm_reference(u, post_gain, epsilon);
    x.iter()
        .zip(&normed)
        .map(|(x, n)| {
            let sum = x + n;
            scale.map_or(sum, |scale| sum * scale)
        })
        .collect()
}

/// Builds `gemma4_geglu_f32(a, b, x_codes, x_blocks, w, a_row, b_row, m)`: for each of `m` rows the activation blocks
/// of `gelu_tanh(a) * b` over `w` columns (a multiple of 32), `a`'s rows `a_row` values apart and `b`'s `b_row` (the
/// feed-forward's gate and up, or the per-layer gate and its slice of the per-layer inputs). One warp a block; block
/// `(128, 1, 1)`, grid [`geglu_launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn gemma4_geglu_f32(target: Target, form: ActivationBlocks) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, &format!("gemma4_geglu_{}_f32", form.mark()))?;
    k.exact_block([128, 1, 1])?;
    for name in ["a", "b", "x_codes", "x_blocks"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["w", "a_row", "b_row", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (a, b, codes, records) = (
        k.ld_param("a")?,
        k.ld_param("b")?,
        k.ld_param("x_codes")?,
        k.ld_param("x_blocks")?,
    );
    let (w, a_row, b_row, m) = (
        k.ld_param("w")?,
        k.ld_param("a_row")?,
        k.ld_param("b_row")?,
        k.ld_param("m")?,
    );
    let r = regs(&mut k, RegClass::B32, 7);
    let (tid, lane, block, blocks, row, column, index) = (r[0], r[1], r[2], r[3], r[4], r[5], r[6]);
    let done = k.reg(RegClass::Pred);
    let at = k.reg(RegClass::B64);
    let f = regs(&mut k, RegClass::F32, 2);
    let (x, up) = (f[0], f[1]);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {block}, {tid}, 5;"));
    k.line(format!("mov.u32 {index}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {block}, {index}, 4, {block};"));
    k.line(format!("shr.u32 {blocks}, {w}, 5;"));
    k.line(format!("mul.lo.u32 {index}, {blocks}, {m};"));
    k.line(format!("setp.ge.u32 {done}, {block}, {index};"));
    k.line(format!("@{done} ret;"));
    k.line(format!("div.u32 {row}, {block}, {blocks};"));
    k.line(format!("rem.u32 {column}, {block}, {blocks};"));
    k.line(format!("mad.lo.u32 {column}, {column}, 32, {lane};"));
    k.line(format!("mad.lo.u32 {index}, {row}, {a_row}, {column};"));
    k.line(format!("mad.wide.u32 {at}, {index}, 4, {a};"));
    k.line(format!("ld.global.f32 {x}, [{at}];"));
    k.line(format!("mad.lo.u32 {index}, {row}, {b_row}, {column};"));
    k.line(format!("mad.wide.u32 {at}, {index}, 4, {b};"));
    k.line(format!("ld.global.f32 {up}, [{at}];"));
    let gelu = emit_gelu(&mut k, x);
    k.line(format!("mul.rn.f32 {gelu}, {gelu}, {up};"));
    emit_activation(&mut k, form, gelu, lane, [codes, records], [row, w, column])?;
    k.line("ret;");
    k.finish()
}

/// Builds `gemma4_head_prep_h{head}_f32` (an owning layer's) or `gemma4_head_prep_h{head}_shared_f32` (a shared
/// layer's), parameters `q, k, v, q_gain, k_gain, angles, q_out, k_pool, v_pool, table, positions, origins, q_heads,
/// kv_heads, pitch, head_stride, slot_stride, max_blocks, eps`, for heads of `head` (256 or 512) values: every query head
/// normed with `q_gain` and turned, rounded to `f16` (`cvt.rn`, the rounding the attention gave an `f32` query) into
/// `q_out` (`[m][q_heads][head]` halves, never `q`), the windowed attention's query; where `owning`, every key head normed
/// with `k_gain` and turned, and every value head normed without a gain, both rounded to `f16` and **written at the
/// row's place of the pools** as the key/value write places them: element `e` of head `h` of row `r` at
/// `block * 16 * pitch + (position % 16) * slot_stride + h * head_stride + e`, `block` the row's table entry
/// `table[r * max_blocks + position / 16 - origins[r]]` (its lane's row begins at `origins[r]`), placed in 64 bits. A
/// sliding layer's place in a position-major row (`tenta_pool_runtime::KvRows`) is `slot_stride = pitch`,
/// `head_stride = head`; a full layer filling a whole row is the plain attention's head-major block, `slot_stride =
/// head`, `head_stride = 16 * head`. The host passes each pool's base at the layer's offset in its row; a shared layer
/// reads none of the pool's parameters. Row `r`'s angles are `angles[r * head ..]`: the `head / 2` cosines, then the
/// sines. Block `(256, 1, 1)`, a head a block: grid [`head_prep_launch_config`].
///
/// # Errors
/// A head other than 256 or 512 values, or a builder error.
#[allow(clippy::too_many_lines)]
pub fn gemma4_head_prep_f32(
    target: Target,
    head: u32,
    owning: bool,
) -> Result<PtxKernel, EmitError> {
    build_gemma4_head_prep(target, head, owning, (false, false), false)
}

/// Builds `gemma4_head_prep_h{head}_f32_slc`: an owning layer's [`gemma4_head_prep_f32`] on a card of a layer cut in
/// sequence slices (ADR-0049 amendment of 2026-12-12), its parameters followed by `slice_first` and `slice_shift`
/// (`paged_flash_split::slice_words`). A row's key and value heads are written only where its position lies in the
/// card's slice (`(position mod 2^shift) - slice_first` below 16), at the card's compact place: table entry
/// `position >> shift`, slot `position mod 16`; a row of another slice writes nothing to the pools. The queries are
/// every row's, as the plain build writes them.
///
/// # Errors
/// As [`gemma4_head_prep_f32`].
pub fn gemma4_head_prep_sliced_f32(target: Target, head: u32) -> Result<PtxKernel, EmitError> {
    build_gemma4_head_prep(target, head, true, (false, false), true)
}

/// Builds `gemma4_head_prep_h{256,512}_f32_fp8_slc`: [`gemma4_head_prep_sliced_f32`] over a pool of E4M3 codes, each
/// element written as [`gemma4_head_prep_fp8`] writes it, at the slice's compact place.
///
/// # Errors
/// As [`gemma4_head_prep_f32`].
pub fn gemma4_head_prep_sliced_fp8(target: Target, head: u32) -> Result<PtxKernel, EmitError> {
    build_gemma4_head_prep(target, head, true, (false, true), true)
}

/// Builds `gemma4_head_prep_h{256,512}[_shared]_bf16`: [`gemma4_head_prep_f32`] reading BF16 query, key and value rows
/// (2 bytes an element, widened to `f32` before the norm and rotary, gains and angles still `f32`, outputs `f16`).
///
/// # Errors
/// As [`gemma4_head_prep_f32`].
pub fn gemma4_head_prep_bf16(
    target: Target,
    head: u32,
    owning: bool,
) -> Result<PtxKernel, EmitError> {
    build_gemma4_head_prep(target, head, owning, (true, false), false)
}

/// Builds `gemma4_head_prep_h{256,512}_{f32,bf16}_fp8`: an owning layer's [`gemma4_head_prep_f32`] (or `_bf16`, by
/// `bf16_in`) over a pool of E4M3 codes, a byte an element (ADR-0050 amendment of 2026-12-15, AMD's layout of
/// 2026-12-07): the query rows still `f16`, a key head's element written as the code of `16 k` and a value's as its own
/// code, each from its `f32` value in one rounding ([`super::kv_e4m3::emit_e4m3_encode`]: nearest even, 448 past it,
/// the NaN code for no number). A block is `16 pitch` bytes. sm_121a's alone, the target whose readers widen codes in
/// one instruction; elsewhere refused.
///
/// # Errors
/// As [`gemma4_head_prep_f32`], and [`EmitError::BadOperand`] off sm_121a.
pub fn gemma4_head_prep_fp8(
    target: Target,
    head: u32,
    bf16_in: bool,
) -> Result<PtxKernel, EmitError> {
    build_gemma4_head_prep(target, head, true, (bf16_in, true), false)
}

/// **A key or value head's place in a position-major pool** (the layered programs' head preparations, Gemma 4's and Muse
/// Glimmer's): reads the parameters `k_pool, v_pool, table, positions, origins, pitch, head_stride, slot_stride,
/// max_blocks` (and, on a slice's build where `writes` is given, `slice_first` and `slice_shift`) and answers the
/// address of element 0 of head `index` (the head's place among its kind's) of row `row`: block `table[row * max_blocks +
/// position / 16 - origins[row]]` (placed in 64 bits), at `block * 16 * pitch + (position % 16) * slot_stride + index *
/// head_stride` elements of `codes` (a byte) or halves, in the key pool where `is_key` holds and the value pool
/// elsewhere. A query head's block (`is_query`) branches past it to `PLACED`.
pub(super) fn emit_pool_place(
    k: &mut KernelBuilder,
    (row, index): (Reg, Reg),
    (is_query, is_key): (Reg, Reg),
    writes: Option<Reg>,
    codes: bool,
) -> Result<Reg, EmitError> {
    let element_bytes = if codes { 1 } else { 2 };
    let (k_pool, v_pool, table, positions, origins) = (
        k.ld_param("k_pool")?,
        k.ld_param("v_pool")?,
        k.ld_param("table")?,
        k.ld_param("positions")?,
        k.ld_param("origins")?,
    );
    let (pitch, head_stride, slot_stride, max_blocks) = (
        k.ld_param("pitch")?,
        k.ld_param("head_stride")?,
        k.ld_param("slot_stride")?,
        k.ld_param("max_blocks")?,
    );
    let w = regs(k, RegClass::B32, 5);
    let (pos, origin, blk, slot, first) = (w[0], w[1], w[2], w[3], w[4]);
    let (a, place) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    k.line(format!("@{is_query} bra.uni PLACED;"));
    k.line(format!("mad.wide.u32 {a}, {row}, 4, {positions};"));
    k.line(format!("ld.global.u32 {pos}, [{a}];"));
    if let Some(writes) = writes {
        // the card's slice holds `position mod 2^shift` from `slice_first` for 16 rows; its compact place is
        // `16 (position >> shift) + position mod 16`
        let (first_word, shift) = (k.ld_param("slice_first")?, k.ld_param("slice_shift")?);
        let (low, high) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
        k.line(format!("shl.b32 {low}, 1, {shift};"));
        k.line(format!("sub.u32 {low}, {low}, 1;"));
        k.line(format!("and.b32 {low}, {pos}, {low};"));
        k.line(format!("sub.u32 {low}, {low}, {first_word};"));
        k.line(format!("setp.lt.u32 {writes}, {low}, 16;"));
        k.line(format!("shr.u32 {high}, {pos}, {shift};"));
        k.line(format!("shl.b32 {high}, {high}, 4;"));
        k.line(format!("and.b32 {low}, {pos}, 15;"));
        k.line(format!("or.b32 {pos}, {high}, {low};"));
    }
    k.line(format!("mad.wide.u32 {a}, {row}, 4, {origins};"));
    k.line(format!("ld.global.u32 {origin}, [{a}];"));
    k.line(format!("shr.u32 {blk}, {pos}, 4;"));
    k.line(format!("sub.u32 {blk}, {blk}, {origin};"));
    k.line(format!("mad.lo.u32 {blk}, {row}, {max_blocks}, {blk};"));
    k.line(format!("mad.wide.u32 {a}, {blk}, 4, {table};"));
    k.line(format!("ld.global.u32 {blk}, [{a}];"));
    k.line(format!("and.b32 {slot}, {pos}, 15;"));
    // a block's bytes: 16 positions of `pitch` elements
    k.line(format!(
        "shl.b32 {first}, {pitch}, {};",
        if codes { 4 } else { 5 }
    ));
    k.line(format!("mul.wide.u32 {place}, {blk}, {first};"));
    k.line(format!("mul.lo.u32 {first}, {slot}, {slot_stride};"));
    k.line(format!(
        "mad.lo.u32 {first}, {index}, {head_stride}, {first};"
    ));
    k.line(format!(
        "mad.wide.u32 {place}, {first}, {element_bytes}, {place};"
    ));
    k.line(format!("add.u64 {a}, {place}, {v_pool};"));
    k.line(format!("@{is_key} add.u64 {a}, {place}, {k_pool};"));
    k.line(format!("mov.u64 {place}, {a};"));
    k.label("PLACED")?;
    Ok(place)
}

#[allow(clippy::too_many_lines)]
fn build_gemma4_head_prep(
    target: Target,
    head: u32,
    owning: bool,
    (bf16_in, codes): (bool, bool),
    sliced: bool,
) -> Result<PtxKernel, EmitError> {
    if head != 256 && head != 512 {
        return Err(EmitError::BadOperand("a Gemma 4 head of 256 or 512 values"));
    }
    if sliced && !owning {
        return Err(EmitError::BadOperand(
            "a slice's head preparation is an owning layer's",
        ));
    }
    let name = format!(
        "gemma4_head_prep_h{head}{}_{}{}{}",
        if owning { "" } else { "_shared" },
        if bf16_in { "bf16" } else { "f32" },
        if codes { "_fp8" } else { "" },
        if sliced { "_slc" } else { "" }
    );
    let mut k = KernelBuilder::new(target, &name)?;
    k.exact_block([ROW_THREADS, 1, 1])?;
    // the warp sums, then the normed head where a 256-wide head's pairs cross threads
    k.shared(32 + 4 * 256, 0);
    for name in [
        "q",
        "k",
        "v",
        "q_gain",
        "k_gain",
        "angles",
        "q_out",
        "k_pool",
        "v_pool",
        "table",
        "positions",
        "origins",
    ] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in [
        "q_heads",
        "kv_heads",
        "pitch",
        "head_stride",
        "slot_stride",
        "max_blocks",
    ] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("eps", ArgKind::F32)?;
    if sliced {
        k.param("slice_first", ArgKind::U32)?;
        k.param("slice_shift", ArgKind::U32)?;
    }
    let (q, kk, v) = (k.ld_param("q")?, k.ld_param("k")?, k.ld_param("v")?);
    let (q_gain, k_gain, angles) = (
        k.ld_param("q_gain")?,
        k.ld_param("k_gain")?,
        k.ld_param("angles")?,
    );
    let q_out = k.ld_param("q_out")?;
    let (q_heads, kv_heads, eps) = (
        k.ld_param("q_heads")?,
        k.ld_param("kv_heads")?,
        k.ld_param("eps")?,
    );
    let (tid, lane, wid) = emit_thread(&mut k);
    let r = regs(&mut k, RegClass::B32, 6);
    let (all, row, index, heads, element, count) = (r[0], r[1], r[2], r[3], r[4], r[5]);
    let p = regs(&mut k, RegClass::Pred, 4);
    let (is_query, is_key, turns, is_value) = (p[0], p[1], p[2], p[3]);
    let d = regs(&mut k, RegClass::B64, 4);
    let (src, gain, out, at) = (d[0], d[1], d[2], d[3]);
    // a slice's card writes a key or value head only where its row's position lies in the slice (true elsewhere)
    let writes = if sliced {
        let writes = k.reg(RegClass::Pred);
        k.line(format!("setp.eq.u32 {writes}, 0, 0;"));
        Some(writes)
    } else {
        None
    };
    let per_thread = (head / ROW_THREADS) as usize;
    let values = regs(&mut k, RegClass::F32, per_thread);
    let f = regs(&mut k, RegClass::F32, 4);
    let (partial, square, g, unit) = (f[0], f[1], f[2], f[3]);
    // block `b`: row `b / all`, head `b % all` of the query heads, then (owning) the key heads, then the value heads
    k.line(format!("mov.u32 {all}, {q_heads};"));
    if owning {
        k.line(format!("mad.lo.u32 {all}, {kv_heads}, 2, {all};"));
    }
    k.line(format!("mov.u32 {index}, %ctaid.x;"));
    k.line(format!("div.u32 {row}, {index}, {all};"));
    k.line(format!("rem.u32 {index}, {index}, {all};"));
    k.line(format!("setp.lt.u32 {is_query}, {index}, {q_heads};"));
    k.line(format!("sub.u32 {element}, {index}, {q_heads};"));
    k.line(format!("setp.lt.u32 {is_key}, {element}, {kv_heads};"));
    k.line(format!("not.pred {is_value}, {is_query};"));
    k.line(format!("and.pred {is_key}, {is_key}, {is_value};"));
    k.line(format!("or.pred {turns}, {is_query}, {is_key};"));
    k.line(format!("not.pred {is_value}, {turns};"));
    // the head's place among its kind's heads of the row: `row * heads + index`
    k.line(format!("mov.u32 {heads}, {kv_heads};"));
    k.line(format!("@{is_query} mov.u32 {heads}, {q_heads};"));
    k.line(format!("@!{is_query} mov.u32 {index}, {element};"));
    k.line(format!("@{is_value} sub.u32 {index}, {index}, {kv_heads};"));
    // a key or value head's place in the pool: the row's block (64 bits) and the head's first element in it
    let placed = if owning {
        Some(emit_pool_place(
            &mut k,
            (row, index),
            (is_query, is_key),
            writes,
            codes,
        )?)
    } else {
        None
    };
    k.line(format!("mad.lo.u32 {index}, {row}, {heads}, {index};"));
    k.line(format!("mul.lo.u32 {index}, {index}, {head};"));
    k.line(format!("mov.u64 {src}, {v};"));
    k.line(format!("@{is_key} mov.u64 {src}, {kk};"));
    k.line(format!("@{is_query} mov.u64 {src}, {q};"));
    k.line(format!("mov.u64 {gain}, {k_gain};"));
    k.line(format!("@{is_query} mov.u64 {gain}, {q_gain};"));
    k.line(format!("mov.b32 {partial}, 0f00000000;"));
    for (j, &value) in values.iter().enumerate() {
        k.line(format!("add.u32 {element}, {tid}, {};", 256 * j));
        k.line(format!("add.u32 {count}, {index}, {element};"));
        if bf16_in {
            k.line(format!("mad.wide.u32 {at}, {count}, 2, {src};"));
            emit_load_bf16_as_f32(&mut k, value, at, None);
        } else {
            k.line(format!("mad.wide.u32 {at}, {count}, 4, {src};"));
            k.line(format!("ld.global.f32 {value}, [{at}];"));
        }
        k.line(format!("mul.rn.f32 {square}, {value}, {value};"));
        k.line(format!("add.rn.f32 {partial}, {partial}, {square};"));
    }
    k.line(format!("mov.u32 {count}, {head};"));
    let inverse = emit_inverse(&mut k, partial, lane, wid, count, eps, 0);
    for (j, value) in values.iter().enumerate() {
        k.line(format!("mul.rn.f32 {value}, {value}, {inverse};"));
        k.line(format!("add.u32 {element}, {tid}, {};", 256 * j));
        k.line(format!("mad.wide.u32 {at}, {element}, 4, {gain};"));
        k.line(format!("@{turns} ld.global.nc.f32 {g}, [{at}];"));
        k.line(format!("@{turns} mul.rn.f32 {value}, {value}, {g};"));
    }
    // the rotary of the query and key heads: pair `i`, elements `i` and `i + head / 2`
    let c = regs(&mut k, RegClass::F32, 4);
    let (cosine, sine, lo, hi) = (c[0], c[1], c[2], c[3]);
    let pair = k.reg(RegClass::B32);
    let (low_half, turn_low, turn_high) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
    );
    k.line(format!("mul.lo.u32 {count}, {row}, {head};"));
    k.line(format!("mad.wide.u32 {at}, {count}, 4, {angles};"));
    if head == 512 {
        // thread `t` holds both elements of pair `t`
        k.line(format!("@{turns} mad.wide.u32 {at}, {tid}, 4, {at};"));
        k.line(format!("@{turns} ld.global.nc.f32 {cosine}, [{at}];"));
        k.line(format!("@{turns} ld.global.nc.f32 {sine}, [{at}+1024];"));
        k.line(format!(
            "@{turns} mul.rn.f32 {lo}, {}, {cosine};",
            values[0]
        ));
        k.line(format!("@{turns} mul.rn.f32 {hi}, {}, {sine};", values[1]));
        k.line(format!("@{turns} sub.rn.f32 {lo}, {lo}, {hi};"));
        k.line(format!(
            "@{turns} mul.rn.f32 {hi}, {}, {cosine};",
            values[1]
        ));
        k.line(format!(
            "@{turns} mul.rn.f32 {unit}, {}, {sine};",
            values[0]
        ));
        k.line(format!("@{turns} add.rn.f32 {hi}, {hi}, {unit};"));
        k.line(format!("@{turns} mov.b32 {}, {lo};", values[0]));
        k.line(format!("@{turns} mov.b32 {}, {hi};", values[1]));
    } else {
        // the pair's other element is in thread `t ^ 128`, through shared memory
        let (mine, other) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
        k.line(format!("mov.u32 {mine}, smem;"));
        k.line(format!("add.u32 {mine}, {mine}, 32;"));
        k.line(format!("xor.b32 {other}, {tid}, 128;"));
        k.line(format!("mad.lo.u32 {other}, {other}, 4, {mine};"));
        k.line(format!("mad.lo.u32 {mine}, {tid}, 4, {mine};"));
        k.line(format!("st.shared.f32 [{mine}], {};", values[0]));
        k.line("bar.sync 0;");
        k.line(format!("ld.shared.f32 {unit}, [{other}];"));
        k.line(format!("and.b32 {pair}, {tid}, 127;"));
        k.line(format!("setp.lt.u32 {low_half}, {tid}, 128;"));
        k.line(format!("and.pred {turn_low}, {turns}, {low_half};"));
        k.line(format!("not.pred {low_half}, {low_half};"));
        k.line(format!("and.pred {turn_high}, {turns}, {low_half};"));
        k.line(format!("@{turns} mad.wide.u32 {at}, {pair}, 4, {at};"));
        k.line(format!("@{turns} ld.global.nc.f32 {cosine}, [{at}];"));
        k.line(format!("@{turns} ld.global.nc.f32 {sine}, [{at}+512];"));
        // the low element: lo c - hi s; the high one: hi c + lo s
        k.line(format!(
            "@{turns} mul.rn.f32 {lo}, {}, {cosine};",
            values[0]
        ));
        k.line(format!("@{turns} mul.rn.f32 {hi}, {unit}, {sine};"));
        k.line(format!("@{turn_low} sub.rn.f32 {lo}, {lo}, {hi};"));
        k.line(format!("@{turn_high} add.rn.f32 {lo}, {lo}, {hi};"));
        k.line(format!("@{turns} mov.b32 {}, {lo};", values[0]));
    }
    // the outputs rounded to `f16`: a query head into the query rows, a key or value head at its place of the pool
    let half = k.reg(RegClass::B16);
    let (scaled, code) = (k.reg(RegClass::F32), k.reg(RegClass::B32));
    for (j, value) in values.iter().enumerate() {
        k.line(format!("add.u32 {element}, {tid}, {};", 256 * j));
        k.line(format!("add.u32 {count}, {index}, {element};"));
        k.line(format!("mad.wide.u32 {at}, {count}, 2, {q_out};"));
        k.line(format!("cvt.rn.f16.f32 {half}, {value};"));
        k.line(format!("@{is_query} st.global.b16 [{at}], {half};"));
        match placed {
            Some(place) if codes => {
                // a key's code is that of 16 k (exact in `f32`), a value's its own
                k.line(format!("mov.b32 {scaled}, {value};"));
                k.line(format!(
                    "@{is_key} mul.rn.f32 {scaled}, {scaled}, 0f41800000;"
                ));
                super::kv_e4m3::emit_e4m3_encode(&mut k, code, scaled);
                k.line(format!("mad.wide.u32 {out}, {element}, 1, {place};"));
                if let Some(writes) = writes {
                    // (a query block never reaches the place: `writes` keeps the pool's rows of another slice)
                    let store = k.reg(RegClass::Pred);
                    k.line(format!("not.pred {store}, {is_query};"));
                    k.line(format!("and.pred {store}, {store}, {writes};"));
                    k.line(format!("@{store} st.global.u8 [{out}], {code};"));
                } else {
                    k.line(format!("@!{is_query} st.global.u8 [{out}], {code};"));
                }
            }
            Some(place) => {
                k.line(format!("mad.wide.u32 {out}, {element}, 2, {place};"));
                if let Some(writes) = writes {
                    // (a query block never reaches the place: `writes` keeps the pool's rows of another slice)
                    let store = k.reg(RegClass::Pred);
                    k.line(format!("not.pred {store}, {is_query};"));
                    k.line(format!("and.pred {store}, {store}, {writes};"));
                    k.line(format!("@{store} st.global.b16 [{out}], {half};"));
                } else {
                    k.line(format!("@!{is_query} st.global.b16 [{out}], {half};"));
                }
            }
            None => {}
        }
    }
    k.line("ret;");
    k.finish()
}

/// The host reference of one head through [`gemma4_head_prep_f32`]: normed (`gain` `None` for a value head) and,
/// where `angles` is given (the head's cosines, then its sines), turned.
#[must_use]
pub fn head_reference(
    head: &[f32],
    gain: Option<&[f32]>,
    angles: Option<&[f32]>,
    epsilon: f32,
) -> Vec<f32> {
    let ones = vec![1.0_f32; head.len()];
    let mut normed = super::rms_norm::rms_norm_reference(head, gain.unwrap_or(&ones), epsilon);
    if let Some(angles) = angles {
        let half = head.len() / 2;
        let (cosines, sines) = angles.split_at(half);
        for i in 0..half {
            let (lo, hi) = (normed[i], normed[i + half]);
            normed[i] = lo * cosines[i] - hi * sines[i];
            normed[i + half] = hi * cosines[i] + lo * sines[i];
        }
    }
    normed
}

/// The constants of the per-layer inputs, as the CPU forms them: the projection's scale `hidden^-1/2`, the table's
/// `sqrt(per_layer)` and the sum's `2^-1/2`, each in `f64` rounded once.
#[must_use]
pub fn per_layer_constants(hidden: usize, per_layer: usize) -> [f32; 3] {
    [
        (1.0 / (hidden as f64).sqrt()) as f32,
        (per_layer as f64).sqrt() as f32,
        std::f64::consts::FRAC_1_SQRT_2 as f32,
    ]
}

/// Builds `gemma4_per_layer_inputs_f32(projected, table, gain, out, eps, scale, token_scale, half, pitch)`: for each
/// slice of [`PER_LAYER_WIDTH`] values (a row's layers one after another), `out = (rms(projected * scale) * gain + T *
/// token_scale) * half`, `projected` the per-layer projection's output and `T` the row's table row as
/// `kquant_q6k_gather_f32` gathers it, both laid out as `out`. Block `(256, 1, 1)` a slice, grid
/// [`per_layer_launch_config`]: block `(s, r)` answers slice `r * pitch + s`, so a launch answers the same slices of
/// rows `pitch` slices apart.
///
/// # Errors
/// Only a builder error.
pub fn gemma4_per_layer_inputs_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "gemma4_per_layer_inputs_f32")?;
    k.exact_block([ROW_THREADS, 1, 1])?;
    k.shared(32, 0);
    for name in ["projected", "table", "gain", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["eps", "scale", "token_scale", "half"] {
        k.param(name, ArgKind::F32)?;
    }
    k.param("pitch", ArgKind::U32)?;
    let (projected, table, gain, out) = (
        k.ld_param("projected")?,
        k.ld_param("table")?,
        k.ld_param("gain")?,
        k.ld_param("out")?,
    );
    let (eps, scale, token_scale, half) = (
        k.ld_param("eps")?,
        k.ld_param("scale")?,
        k.ld_param("token_scale")?,
        k.ld_param("half")?,
    );
    let pitch = k.ld_param("pitch")?;
    let (tid, lane, wid) = emit_thread(&mut k);
    let r = regs(&mut k, RegClass::B32, 2);
    let (slice, index) = (r[0], r[1]);
    let at = k.reg(RegClass::B64);
    let f = regs(&mut k, RegClass::F32, 4);
    let (value, partial, g, entry) = (f[0], f[1], f[2], f[3]);
    let count = k.reg(RegClass::B32);
    // slice `b = r * pitch + s`'s values at `256 b`
    k.line(format!("mov.u32 {slice}, %ctaid.y;"));
    k.line(format!("mov.u32 {index}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {slice}, {slice}, {pitch}, {index};"));
    k.line(format!(
        "mad.lo.u32 {index}, {slice}, {PER_LAYER_WIDTH}, {tid};"
    ));
    k.line(format!("mad.wide.u32 {at}, {index}, 4, {projected};"));
    k.line(format!("ld.global.f32 {value}, [{at}];"));
    k.line(format!("mul.rn.f32 {value}, {value}, {scale};"));
    k.line(format!("mul.rn.f32 {partial}, {value}, {value};"));
    k.line(format!("mov.u32 {count}, {PER_LAYER_WIDTH};"));
    let inverse = emit_inverse(&mut k, partial, lane, wid, count, eps, 0);
    k.line(format!("mad.wide.u32 {at}, {tid}, 4, {gain};"));
    k.line(format!("ld.global.nc.f32 {g}, [{at}];"));
    k.line(format!("mul.rn.f32 {value}, {value}, {inverse};"));
    k.line(format!("mul.rn.f32 {value}, {value}, {g};"));
    k.line(format!("mad.wide.u32 {at}, {index}, 4, {table};"));
    k.line(format!("ld.global.f32 {entry}, [{at}];"));
    k.line(format!("mul.rn.f32 {entry}, {entry}, {token_scale};"));
    k.line(format!("add.rn.f32 {value}, {value}, {entry};"));
    k.line(format!("mul.rn.f32 {value}, {value}, {half};"));
    k.line(format!("mad.wide.u32 {at}, {index}, 4, {out};"));
    k.line(format!("st.global.f32 [{at}], {value};"));
    k.line("ret;");
    k.finish()
}

/// The host reference of [`gemma4_per_layer_inputs_f32`] for one slice: `projected` and `table` its 256 values each,
/// `constants` [`per_layer_constants`].
#[must_use]
pub fn per_layer_reference(
    projected: &[f32],
    table: &[f32],
    gain: &[f32],
    epsilon: f32,
    constants: [f32; 3],
) -> Vec<f32> {
    let [scale, token_scale, half] = constants;
    let scaled: Vec<f32> = projected.iter().map(|value| value * scale).collect();
    let normed = super::rms_norm::rms_norm_reference(&scaled, gain, epsilon);
    normed
        .iter()
        .zip(table)
        .map(|(normed, table)| (normed + table * token_scale) * half)
        .collect()
}

/// The launch of a row kernel ([`gemma4_norm_f32`], [`gemma4_sandwich_f32`]) for `m` rows of `w` values.
#[must_use]
pub fn row_launch_config(w: u32, m: u32) -> Option<LaunchConfig> {
    (w > 0
        && w.is_multiple_of(ROW_THREADS)
        && m > 0
        && u64::from(w) * u64::from(m) <= u64::from(u32::MAX) / 4)
        .then_some(LaunchConfig {
            grid: [m, 1, 1],
            block: [ROW_THREADS, 1, 1],
            dynamic_shared_bytes: 0,
        })
}

/// The launch of [`gemma4_geglu_f32`] for `m` rows of `w` columns whose inputs are `a_row` and `b_row` apart.
#[must_use]
pub fn geglu_launch_config(w: u32, m: u32, a_row: u32, b_row: u32) -> Option<LaunchConfig> {
    let blocks = u64::from(w / 32) * u64::from(m);
    let reach = u64::from(m) * u64::from(a_row.max(b_row).max(w));
    (w > 0
        && w.is_multiple_of(32)
        && m > 0
        && a_row >= w
        && b_row >= w
        && reach <= u64::from(u32::MAX) / 4)
        .then(|| LaunchConfig {
            grid: [blocks.div_ceil(4) as u32, 1, 1],
            block: [128, 1, 1],
            dynamic_shared_bytes: 0,
        })
}

/// The launch of [`gemma4_head_prep_f32`] for `m` rows of `q_heads` query heads and, `owning`, `kv_heads` key and value
/// heads of `head` values.
#[must_use]
pub fn head_prep_launch_config(
    m: u32,
    q_heads: u32,
    kv_heads: u32,
    owning: bool,
    head: u32,
) -> Option<LaunchConfig> {
    let heads = u64::from(q_heads) + if owning { 2 * u64::from(kv_heads) } else { 0 };
    let blocks = u64::from(m) * heads;
    let values = u64::from(m) * u64::from(q_heads.max(kv_heads)) * u64::from(head);
    ((head == 256 || head == 512)
        && m > 0
        && q_heads > 0
        && (!owning || kv_heads > 0)
        && blocks <= u64::from(u32::MAX)
        && values <= u64::from(u32::MAX) / 4)
        .then_some(LaunchConfig {
            grid: [blocks as u32, 1, 1],
            block: [ROW_THREADS, 1, 1],
            dynamic_shared_bytes: 0,
        })
}

/// The launch of [`gemma4_per_layer_inputs_f32`] for `slices` slices of `per_layer` values of each of `rows` rows,
/// `pitch` slices apart; `None` unless a slice is [`PER_LAYER_WIDTH`] values, one a thread, and the rows' slices do not
/// overlap.
#[must_use]
pub fn per_layer_launch_config(
    rows: u32,
    slices: u32,
    per_layer: u32,
    pitch: u32,
) -> Option<LaunchConfig> {
    let last = u64::from(rows.max(1) - 1) * u64::from(pitch) + u64::from(slices);
    (per_layer == PER_LAYER_WIDTH
        && (1..=65_535).contains(&rows)
        && slices > 0
        && slices <= pitch
        && last * u64::from(PER_LAYER_WIDTH) <= u64::from(u32::MAX) / 4)
        .then_some(LaunchConfig {
            grid: [slices, rows, 1],
            block: [ROW_THREADS, 1, 1],
            dynamic_shared_bytes: 0,
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_gelu_holds_the_tanh_form_within_its_rounding() {
        // the `f32` definition against the `f64` formula over a sweep of magnitudes and signs
        let mut worst = 0.0_f64;
        for step in -40_000..=40_000 {
            let x = step as f32 * 2.5e-4;
            let exact = {
                let x = f64::from(x);
                0.5 * x * (1.0 + (0.797_884_560_802_865_4 * (x + 0.044_715 * x * x * x)).tanh())
            };
            let got = f64::from(gelu_tanh_reference(x));
            worst = worst.max((got - exact).abs() / exact.abs().max(1e-3));
        }
        println!(
            "the f32 GELU against the f64 tanh formula over [-10, 10] by 2.5e-4: worst |error| / max(|exact|, 1e-3) {worst:e}"
        );
        assert!(worst < 2e-6, "worst relative error {worst}");
        assert!(gelu_tanh_reference(f32::NAN).is_nan());
        assert_eq!(gelu_tanh_reference(100.0), 100.0);
        assert!(gelu_tanh_reference(-100.0).abs() < 1e-30);
    }

    #[test]
    fn the_kernels_build_without_a_fused_step_but_the_exp() {
        let forms = [
            ActivationBlocks::Q8,
            ActivationBlocks::Mxfp4,
            ActivationBlocks::F32,
            ActivationBlocks::Bf16,
        ];
        let mut kernels = vec![
            gemma4_head_prep_f32(Target::Sm86, 256, true),
            gemma4_head_prep_f32(Target::Sm86, 512, false),
            gemma4_per_layer_inputs_f32(Target::Sm86),
        ];
        for blocks in forms {
            kernels.extend([
                gemma4_norm_f32(Target::Sm86, false, blocks),
                gemma4_norm_f32(Target::Sm86, true, blocks),
                gemma4_sandwich_f32(Target::Sm86, SandwichThen::Norm, false, None, blocks, None),
                gemma4_sandwich_f32(Target::Sm86, SandwichThen::Norm, true, None, blocks, None),
                gemma4_sandwich_f32(Target::Sm86, SandwichThen::Plain, false, None, blocks, None),
                gemma4_sandwich_f32(
                    Target::Sm86,
                    SandwichThen::Norm,
                    false,
                    Some(15),
                    blocks,
                    None,
                ),
                gemma4_sandwich_f32(
                    Target::Sm86,
                    SandwichThen::Norm,
                    true,
                    Some(6),
                    blocks,
                    None,
                ),
                gemma4_sandwich_f32(
                    Target::Sm86,
                    SandwichThen::Plain,
                    false,
                    Some(32),
                    blocks,
                    None,
                ),
            ]);
        }
        // the `Q8` kernels keep their names (the product hashes' goldens)
        assert_eq!(
            gemma4_norm_f32(Target::Sm86, true, ActivationBlocks::Q8)
                .expect("norm")
                .descriptor
                .name,
            "gemma4_entry_norm_q8_f32"
        );
        let bf16_norm =
            gemma4_norm_f32(Target::Sm121a, true, ActivationBlocks::Bf16).expect("bf16");
        assert_eq!(bf16_norm.descriptor.name, "gemma4_entry_norm_bf16_f32");
        assert!(bf16_norm.image.text().contains("cvt.rn.bf16.f32"));
        let bf16_sandwich = gemma4_sandwich_f32(
            Target::Sm121a,
            SandwichThen::Norm,
            true,
            Some(21),
            ActivationBlocks::Bf16,
            None,
        )
        .expect("bf16 sandwich");
        assert_eq!(
            bf16_sandwich.descriptor.name,
            "gemma4_sandwich_norm_scaled_bf16_c21_f32"
        );
        assert!(bf16_sandwich.image.text().contains("cvt.rn.bf16.f32"));
        for k in [
            gemma4_sandwich_bf16_u(
                Target::Sm121a,
                SandwichThen::Norm,
                true,
                Some(21),
                ActivationBlocks::Bf16,
                None,
            )
            .expect("sandwich bf16u reg"),
            gemma4_sandwich_bf16_u(
                Target::Sm121a,
                SandwichThen::Norm,
                false,
                None,
                ActivationBlocks::Bf16,
                None,
            )
            .expect("sandwich bf16u loop"),
            gemma4_head_prep_bf16(Target::Sm121a, 256, true).expect("head prep 256 bf16"),
            gemma4_head_prep_bf16(Target::Sm121a, 512, false).expect("head prep 512 bf16"),
        ] {
            assert!(!k.image.text().contains("fma"), "{}", k.descriptor.name);
            assert!(
                k.image.text().contains("ld.global.u16"),
                "{}",
                k.descriptor.name
            );
        }
        for kernel in kernels {
            let kernel = kernel.expect("kernel");
            assert!(
                !kernel.image.text().contains("fma"),
                "{}",
                kernel.descriptor.name
            );
        }
        for columns in [0, REGISTER_COLUMNS_MOST + 1] {
            assert!(
                gemma4_sandwich_f32(
                    Target::Sm86,
                    SandwichThen::Norm,
                    false,
                    Some(columns),
                    ActivationBlocks::Q8,
                    None
                )
                .is_err()
            );
        }
        // the register form by the row's width alone: Gemma 4's widths, and the loop past the form or off the grid
        assert_eq!(
            [1536, 2560, 3840, 5376, 8192, 8448, 1000].map(register_columns),
            [Some(6), Some(10), Some(15), Some(21), Some(32), None, None]
        );
        for blocks in forms {
            let geglu = gemma4_geglu_f32(Target::Sm86, blocks).expect("geglu");
            // the exp's nine `fma.rn` and nothing else fused
            assert_eq!(geglu.image.text().matches("fma.rn.f32").count(), 9);
        }
        assert!(gemma4_head_prep_f32(Target::Sm86, 128, true).is_err());
    }

    #[test]
    fn the_launches_hold_the_shapes() {
        assert_eq!(row_launch_config(1536, 7).expect("rows").grid, [7, 1, 1]);
        assert!(row_launch_config(1000, 7).is_none());
        assert_eq!(
            geglu_launch_config(6144, 3, 6144, 6144)
                .expect("geglu")
                .grid,
            [144, 1, 1]
        );
        assert_eq!(
            geglu_launch_config(256, 2, 256, 35 * 256)
                .expect("per-layer gate")
                .grid,
            [4, 1, 1]
        );
        assert!(geglu_launch_config(256, 2, 128, 256).is_none());
        assert_eq!(
            head_prep_launch_config(3, 8, 1, true, 256)
                .expect("heads")
                .grid,
            [30, 1, 1]
        );
        assert_eq!(
            head_prep_launch_config(3, 8, 1, false, 512)
                .expect("shared")
                .grid,
            [24, 1, 1]
        );
        assert_eq!(
            per_layer_launch_config(2, 35, 256, 35)
                .expect("slices")
                .grid,
            [35, 2, 1]
        );
        assert_eq!(
            per_layer_launch_config(3, 20, 256, 1024 * 35)
                .expect("a seat's last row")
                .grid,
            [20, 3, 1]
        );
        assert!(per_layer_launch_config(2, 35, 128, 35).is_none());
        assert!(per_layer_launch_config(2, 36, 256, 35).is_none());
        assert!(per_layer_launch_config(0, 35, 256, 35).is_none());
    }
}
