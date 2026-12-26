// =============================================================================
// File: recurrence.rs
// Description: The gated delta rule layer of the hybrid Qwen 3.8 for one decode token a row: the causal depthwise
//              convolution with SiLU over the query/key/value streams (`conv_silu_f32`) and the recurrence itself
//              (`delta_rule_f32`: L2-normalised query and key, the gate and beta, the state update, the read-out, the
//              per-head RMS norm and the SiLU output gate; `delta_prepare_f32`, `delta_rule_chain_f32` and
//              `delta_finish_f32` the same for prompt chunks, the state kept in registers across a seat's tokens). Each row owns a seat's window and state, found
//              through `slots[row]`; nothing a row computes depends on another row, and a decode row whose slot is
//              [`NO_SEAT`] (a padded row) is skipped.
// Example: delta_rule_f32(Target::Sm121a, 128)?
// =============================================================================

//! **Semantics** (the card of TF-P02-105 and `tenta_reference::qwen35`'s recurrence): per value head
//! `g = softplus(alpha + dt_bias) * a`, `beta = sigmoid(beta_raw)`, `S <- S * exp(g)`, `u = S^T k`,
//! `S <- S + k * (beta * (v - u))^T`, `o = S^T q`, `S` indexed `[key][value]`; key heads are tiled across the value
//! heads (`head % key_heads`); the output is `rms_norm(o) * gain * silu(z)`, or `rms_norm(o) * gain * sigmoid(z)` for a
//! model whose output gate is a sigmoid ([`OutputGate`], Qwen4's `output_gate_type = sigmoid`).
//!
//! **Numerics** (the CPU references repeat the order operation for operation; cross-engine bit identity with
//! the f64 reference engines is not claimed): all `f32`, every product a `mul.rn` and every sum an `add.rn` or
//! `sub.rn` except the polynomial steps of `exp`/`ln` (explicit `fma.rn`); sums over the state width run in
//! ascending index order; block sums are the butterfly per warp then the warp sums ascending. `exp` and `ln` are
//! the fixed sequences of [`super::elementwise`] (`ln` is used by the softplus, which is the argument itself above 20).

use super::elementwise::{emit_exp, emit_ln, exp_reference, ln_reference};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// **The slot of a padded decode row** (`conv_silu_f32`, `delta_rule_f32`): the row touches no seat's window or state
/// and writes no output, so a step padded to a recorded graph's rows leaves every real seat as its exact step would.
pub const NO_SEAT: u32 = u32::MAX;

/// The softplus threshold above which the argument is returned.
const SOFTPLUS_LINEAR: f32 = 20.0;

fn silu_reference(x: f32) -> f32 {
    x * (1.0 / (1.0 + exp_reference(-x)))
}

fn softplus_reference(x: f32) -> f32 {
    if x > SOFTPLUS_LINEAR {
        x
    } else {
        ln_reference(1.0 + exp_reference(x))
    }
}

/// **How far one page of a state lies from the next**: what a kernel multiplies a page's number by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageStride {
    /// A layer's part of every page is an array of its own: the part of page `p + 1` follows that of page `p`.
    Packed,
    /// Every layer's part of a page lies in the page's one run of memory, the pages this many bytes apart: a kernel is
    /// given its layer's part of page zero.
    Bytes(u32),
}

/// **Turns to the page `page` names**: answers the register that holds the start of the page's part where the part of page
/// zero starts at `base`, and leaves zero in `page`, so that the address a kernel forms from the two is the one it forms
/// for the first page of an array. Nothing is written for [`PageStride::Packed`].
pub(super) fn emit_page(k: &mut KernelBuilder, pages: PageStride, page: Reg, base: Reg) -> Reg {
    match pages {
        PageStride::Packed => base,
        PageStride::Bytes(bytes) => {
            let part = k.reg(RegClass::B64);
            k.line(format!("mad.wide.u32 {part}, {page}, {bytes}, {base};"));
            k.line(format!("mov.u32 {page}, 0;"));
            part
        }
    }
}

/// Builds `conv_silu_f32`: for each (seat, channel) and each of the seat's `tokens` consecutive rows (row
/// `seat * tokens + t`) in order, the window of `kernel` slots shifts by one, the new value enters last, and `out = silu(sum over taps of window[tap] * weight[channel][tap])` (taps ascending, starting from +0).
///
/// # Errors
/// Only a builder error.
pub fn conv_silu_f32(target: Target, pages: PageStride) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "conv_silu_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["mixed", "window", "slots", "weights", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["kernel", "channels", "m", "tokens"] {
        k.param(name, ArgKind::U32)?;
    }
    let (mixed, window, slots, weights, out) = (
        k.ld_param("mixed")?,
        k.ld_param("window")?,
        k.ld_param("slots")?,
        k.ld_param("weights")?,
        k.ld_param("out")?,
    );
    let (kernel, channels, m, tokens) = (
        k.ld_param("kernel")?,
        k.ld_param("channels")?,
        k.ld_param("m")?,
        k.ld_param("tokens")?,
    );
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let rd = |b: &mut KernelBuilder| b.reg(RegClass::B64);
    let f = |b: &mut KernelBuilder| b.reg(RegClass::F32);
    let (tid, gid, total, row, c, slot, t, widx, last, tok, ro) = (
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
        r(&mut k),
    );
    let (a, wptr, wtp, wptr0, wtp0) = (rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k));
    let (past, more) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    let (v, wt, term, acc) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {gid}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {gid}, {gid}, 256, {tid};"));
    k.line(format!("mul.lo.u32 {total}, {channels}, {m};"));
    k.line(format!("setp.ge.u32 {past}, {gid}, {total};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("div.u32 {row}, {gid}, {channels};"));
    k.line(format!("mul.lo.u32 {c}, {row}, {channels};"));
    k.line(format!("sub.u32 {c}, {gid}, {c};"));
    k.line(format!("mad.wide.u32 {a}, {row}, 4, {slots};"));
    k.line(format!("ld.global.u32 {slot}, [{a}];"));
    k.line(format!("setp.eq.u32 {past}, {slot}, {NO_SEAT};"));
    k.line(format!("@{past} ret;"));
    let window = emit_page(&mut k, pages, slot, window);
    // window element (slot, tap, c) at ((slot * kernel + tap) * channels + c); weights at c * kernel + tap
    k.line(format!("mul.lo.u32 {widx}, {slot}, {kernel};"));
    k.line(format!("mad.lo.u32 {widx}, {widx}, {channels}, {c};"));
    k.line(format!("mad.wide.u32 {wptr0}, {widx}, 4, {window};"));
    k.line(format!("mul.lo.u32 {t}, {c}, {kernel};"));
    k.line(format!("mad.wide.u32 {wtp0}, {t}, 4, {weights};"));
    k.line(format!("sub.u32 {last}, {kernel}, 1;"));
    k.line(format!("mov.u32 {tok}, 0;"));
    k.label("token_loop")?;
    k.line(format!("mul.wide.u32 {a}, {channels}, 4;")); // byte stride of one tap
    k.line(format!("mov.b64 {wptr}, {wptr0};"));
    k.line(format!("mov.b64 {wtp}, {wtp0};"));
    k.line(format!("mov.b32 {acc}, 0f00000000;"));
    k.line(format!("mov.u32 {t}, 0;"));
    k.line(format!("mad.lo.u32 {ro}, {row}, {tokens}, {tok};"));
    k.label("taps")?;
    k.line(format!("setp.ge.u32 {more}, {t}, {last};"));
    k.line(format!("@{more} bra taps_done;"));
    let next = rd(&mut k);
    k.line(format!("add.u64 {next}, {wptr}, {a};"));
    k.line(format!("ld.global.f32 {v}, [{next}];"));
    k.line(format!("st.global.f32 [{wptr}], {v};"));
    k.line(format!("ld.global.f32 {wt}, [{wtp}];"));
    k.line(format!("mul.rn.f32 {term}, {v}, {wt};"));
    k.line(format!("add.rn.f32 {acc}, {acc}, {term};"));
    k.line(format!("mov.b64 {wptr}, {next};"));
    k.line(format!("add.u64 {wtp}, {wtp}, 4;"));
    k.line(format!("add.u32 {t}, {t}, 1;"));
    k.line("bra taps;");
    k.label("taps_done")?;
    // the new value enters last
    k.line(format!("mad.wide.u32 {next}, {ro}, {channels}, 0;"));
    k.line(format!("cvt.u64.u32 {a}, {c};"));
    k.line(format!("add.u64 {next}, {next}, {a};"));
    k.line(format!("shl.b64 {next}, {next}, 2;"));
    k.line(format!("add.u64 {next}, {next}, {mixed};"));
    k.line(format!("ld.global.f32 {v}, [{next}];"));
    k.line(format!("st.global.f32 [{wptr}], {v};"));
    k.line(format!("ld.global.f32 {wt}, [{wtp}];"));
    k.line(format!("mul.rn.f32 {term}, {v}, {wt};"));
    k.line(format!("add.rn.f32 {acc}, {acc}, {term};"));
    // silu(acc)
    let neg = f(&mut k);
    k.line(format!("neg.f32 {neg}, {acc};"));
    let e = emit_exp(&mut k, neg);
    k.line(format!("add.rn.f32 {e}, {e}, 0f3F800000;"));
    k.line(format!("div.rn.f32 {e}, 0f3F800000, {e};"));
    k.line(format!("mul.rn.f32 {acc}, {acc}, {e};"));
    k.line(format!("mad.wide.u32 {next}, {ro}, {channels}, 0;"));
    k.line(format!("cvt.u64.u32 {a}, {c};"));
    k.line(format!("add.u64 {next}, {next}, {a};"));
    k.line(format!("shl.b64 {next}, {next}, 2;"));
    k.line(format!("add.u64 {next}, {next}, {out};"));
    k.line(format!("st.global.f32 [{next}], {acc};"));
    k.line(format!("add.u32 {tok}, {tok}, 1;"));
    k.line(format!("setp.lt.u32 {more}, {tok}, {tokens};"));
    k.line(format!("@{more} bra token_loop;"));
    k.line("ret;");
    k.finish()
}

/// Tokens one thread of `conv_silu_chunk_f32` computes.
pub const CONV_SEGMENT: u32 = 8;

/// Builds `conv_silu_chunk_f32`: `conv_silu_f32` for a seat's chunk of `tokens >= kernel` rows computed in parallel
/// over the tokens (each thread takes a segment of [`CONV_SEGMENT`] tokens of one channel and reads the taps of its
/// output from the window and the chunk's inputs): output `t` is `silu` of the taps `S[t + 1 + k] * weight[k]` summed
/// in ascending `k` from +0, `S` being the window's `kernel` slots followed by the chunk's inputs - the very products
/// and sums the token loop of `conv_silu_f32` forms - **without** updating the window, which
/// `conv_window_commit_f32` does after the whole chunk was read.
///
/// # Errors
/// Only a builder error.
pub fn conv_silu_chunk_f32(target: Target, pages: PageStride) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "conv_silu_chunk_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["mixed", "window", "slots", "weights", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["kernel", "channels", "m", "tokens"] {
        k.param(name, ArgKind::U32)?;
    }
    let (mixed, window, slots, weights, out) = (
        k.ld_param("mixed")?,
        k.ld_param("window")?,
        k.ld_param("slots")?,
        k.ld_param("weights")?,
        k.ld_param("out")?,
    );
    let (kernel, channels, m, tokens) = (
        k.ld_param("kernel")?,
        k.ld_param("channels")?,
        k.ld_param("m")?,
        k.ld_param("tokens")?,
    );
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let rd = |b: &mut KernelBuilder| b.reg(RegClass::B64);
    let f = |b: &mut KernelBuilder| b.reg(RegClass::F32);
    let (tid, gid, segs, total, c, rest, seg, seat, slot, t0, t1, t, tap, idx, wbase, rowbase) = (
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
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (a, wtp) = (rd(&mut k), rd(&mut k));
    let (past, more, from_window) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
    );
    let (v, wt, term, acc) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {gid}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {gid}, {gid}, 256, {tid};"));
    k.line(format!("add.u32 {segs}, {tokens}, {};", CONV_SEGMENT - 1));
    k.line(format!("div.u32 {segs}, {segs}, {CONV_SEGMENT};"));
    k.line(format!("mul.lo.u32 {total}, {channels}, {segs};"));
    k.line(format!("mul.lo.u32 {total}, {total}, {m};"));
    k.line(format!("setp.ge.u32 {past}, {gid}, {total};"));
    k.line(format!("@{past} ret;"));
    // gid = (seat * segs + seg) * channels + c
    k.line(format!("div.u32 {rest}, {gid}, {channels};"));
    k.line(format!("mul.lo.u32 {c}, {rest}, {channels};"));
    k.line(format!("sub.u32 {c}, {gid}, {c};"));
    k.line(format!("div.u32 {seat}, {rest}, {segs};"));
    k.line(format!("mul.lo.u32 {seg}, {seat}, {segs};"));
    k.line(format!("sub.u32 {seg}, {rest}, {seg};"));
    k.line(format!("mad.wide.u32 {a}, {seat}, 4, {slots};"));
    k.line(format!("ld.global.u32 {slot}, [{a}];"));
    let window = emit_page(&mut k, pages, slot, window);
    // window element (slot, tap, c) at ((slot * kernel + tap) * channels + c)
    k.line(format!("mul.lo.u32 {wbase}, {slot}, {kernel};"));
    k.line(format!("mul.lo.u32 {wbase}, {wbase}, {channels};"));
    k.line(format!("add.u32 {wbase}, {wbase}, {c};"));
    k.line(format!("mul.lo.u32 {rowbase}, {seat}, {tokens};"));
    k.line(format!("mul.lo.u32 {t0}, {seg}, {CONV_SEGMENT};"));
    k.line(format!("add.u32 {t1}, {t0}, {CONV_SEGMENT};"));
    k.line(format!("min.u32 {t1}, {t1}, {tokens};"));
    k.line(format!("mov.u32 {t}, {t0};"));
    k.label("tokens_loop")?;
    k.line(format!("mov.b32 {acc}, 0f00000000;"));
    k.line(format!("mov.u32 {tap}, 0;"));
    k.label("tap_loop")?;
    k.line(format!("add.u32 {idx}, {t}, {tap};"));
    k.line(format!("add.u32 {idx}, {idx}, 1;"));
    k.line(format!("setp.lt.u32 {from_window}, {idx}, {kernel};"));
    k.line(format!("@!{from_window} bra from_chunk;"));
    // an old input: window slot `idx`
    k.line(format!("mad.lo.u32 {idx}, {idx}, {channels}, {wbase};"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 4, {window};"));
    k.line("bra load_done;");
    k.label("from_chunk")?;
    // this chunk's input `idx - kernel` of the seat
    k.line(format!("sub.u32 {idx}, {idx}, {kernel};"));
    k.line(format!("add.u32 {idx}, {idx}, {rowbase};"));
    emit_element(&mut k, a, (idx, channels, c), mixed);
    k.label("load_done")?;
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    k.line(format!("mad.lo.u32 {idx}, {c}, {kernel}, {tap};"));
    k.line(format!("mad.wide.u32 {wtp}, {idx}, 4, {weights};"));
    k.line(format!("ld.global.f32 {wt}, [{wtp}];"));
    k.line(format!("mul.rn.f32 {term}, {v}, {wt};"));
    k.line(format!("add.rn.f32 {acc}, {acc}, {term};"));
    k.line(format!("add.u32 {tap}, {tap}, 1;"));
    k.line(format!("setp.lt.u32 {more}, {tap}, {kernel};"));
    k.line(format!("@{more} bra tap_loop;"));
    // silu(acc)
    let neg = f(&mut k);
    k.line(format!("neg.f32 {neg}, {acc};"));
    let e = emit_exp(&mut k, neg);
    k.line(format!("add.rn.f32 {e}, {e}, 0f3F800000;"));
    k.line(format!("div.rn.f32 {e}, 0f3F800000, {e};"));
    k.line(format!("mul.rn.f32 {acc}, {acc}, {e};"));
    k.line(format!("add.u32 {idx}, {rowbase}, {t};"));
    emit_element(&mut k, a, (idx, channels, c), out);
    k.line(format!("st.global.f32 [{a}], {acc};"));
    k.line(format!("add.u32 {t}, {t}, 1;"));
    k.line(format!("setp.lt.u32 {more}, {t}, {t1};"));
    k.line(format!("@{more} bra tokens_loop;"));
    k.line("ret;");
    k.finish()
}

/// The address of f32 element `row * channels + c` of `base` into `a`, the product in 64 bits (a chunk's element past
/// 2^32 is not wrapped).
fn emit_element(k: &mut KernelBuilder, a: Reg, (row, channels, c): (Reg, Reg, Reg), base: Reg) {
    let col = k.reg(RegClass::B64);
    k.line(format!("mul.wide.u32 {a}, {row}, {channels};"));
    k.line(format!("cvt.u64.u32 {col}, {c};"));
    k.line(format!("add.u64 {a}, {a}, {col};"));
    k.line(format!("shl.b64 {a}, {a}, 2;"));
    k.line(format!("add.u64 {a}, {a}, {base};"));
}

/// Builds `conv_window_commit_f32`: after `conv_silu_chunk_f32` the window of each seat holds the chunk's last `kernel`
/// inputs (`tokens >= kernel`), exactly the slots the token loop of `conv_silu_f32` leaves.
///
/// # Errors
/// Only a builder error.
pub fn conv_window_commit_f32(target: Target, pages: PageStride) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "conv_window_commit_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["mixed", "window", "slots"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["kernel", "channels", "m", "tokens"] {
        k.param(name, ArgKind::U32)?;
    }
    let (mixed, window, slots) = (
        k.ld_param("mixed")?,
        k.ld_param("window")?,
        k.ld_param("slots")?,
    );
    let (kernel, channels, m, tokens) = (
        k.ld_param("kernel")?,
        k.ld_param("channels")?,
        k.ld_param("m")?,
        k.ld_param("tokens")?,
    );
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let (tid, gid, total, c, rest, tap, seat, slot, idx) = (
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
    let a = k.reg(RegClass::B64);
    let past = k.reg(RegClass::Pred);
    let v = k.reg(RegClass::F32);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {gid}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {gid}, {gid}, 256, {tid};"));
    k.line(format!("mul.lo.u32 {total}, {channels}, {kernel};"));
    k.line(format!("mul.lo.u32 {total}, {total}, {m};"));
    k.line(format!("setp.ge.u32 {past}, {gid}, {total};"));
    k.line(format!("@{past} ret;"));
    // gid = (seat * kernel + tap) * channels + c
    k.line(format!("div.u32 {rest}, {gid}, {channels};"));
    k.line(format!("mul.lo.u32 {c}, {rest}, {channels};"));
    k.line(format!("sub.u32 {c}, {gid}, {c};"));
    k.line(format!("div.u32 {seat}, {rest}, {kernel};"));
    k.line(format!("mul.lo.u32 {tap}, {seat}, {kernel};"));
    k.line(format!("sub.u32 {tap}, {rest}, {tap};"));
    // the input of the chunk at row `tokens - kernel + tap`
    k.line(format!("sub.u32 {idx}, {tokens}, {kernel};"));
    k.line(format!("add.u32 {idx}, {idx}, {tap};"));
    k.line(format!("mad.lo.u32 {idx}, {seat}, {tokens}, {idx};"));
    emit_element(&mut k, a, (idx, channels, c), mixed);
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    k.line(format!("mad.wide.u32 {a}, {seat}, 4, {slots};"));
    k.line(format!("ld.global.u32 {slot}, [{a}];"));
    let window = emit_page(&mut k, pages, slot, window);
    k.line(format!("mad.lo.u32 {idx}, {slot}, {kernel}, {tap};"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, {channels}, {c};"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 4, {window};"));
    k.line(format!("st.global.f32 [{a}], {v};"));
    k.line("ret;");
    k.finish()
}

/// The launch of `conv_silu_chunk_f32` for `m` seats of `tokens` rows of `channels`.
#[must_use]
pub fn conv_chunk_launch_config(m: u32, tokens: u32, channels: u32) -> Option<LaunchConfig> {
    let segments = tokens.div_ceil(CONV_SEGMENT);
    let threads = u64::from(m) * u64::from(segments) * u64::from(channels);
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

/// The launch of `conv_window_commit_f32` for `m` seats of a `kernel`-slot window of `channels`.
#[must_use]
pub fn conv_commit_launch_config(m: u32, kernel: u32, channels: u32) -> Option<LaunchConfig> {
    let threads = u64::from(m) * u64::from(kernel) * u64::from(channels);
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

/// The launch of `conv_silu_f32` for `m` rows of `channels`.
#[must_use]
pub fn conv_launch_config(m: u32, channels: u32) -> Option<LaunchConfig> {
    let threads = u64::from(m) * u64::from(channels);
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

/// The CPU reference of one channel: `window` holds the `kernel` slots (updated), `weights` the channel's taps.
#[must_use]
pub fn conv_silu_reference(window: &mut [f32], new: f32, weights: &[f32]) -> f32 {
    let kernel = window.len();
    let mut acc = 0f32;
    for t in 0..kernel - 1 {
        window[t] = window[t + 1];
        acc += window[t] * weights[t];
    }
    window[kernel - 1] = new;
    acc += new * weights[kernel - 1];
    silu_reference(acc)
}

/// **The activation of the output gate `z`** the head's normed output is multiplied by, chosen when the kernel is
/// built: `silu(z) = z * sigmoid(z)` (Qwen 3.5 and 3.8, the default) or `sigmoid(z)` (Qwen4's
/// `output_gate_type = sigmoid`, `tenta_reference::qwen4_exp`'s `DeltaNet::step`). Both take the same
/// `s = 1 / (1 + exp(-z))` ([`super::elementwise::exp_reference`]'s sequence); the SiLU gate is then `z * s` by one
/// `mul.rn`. A SiLU kernel's text is the text it had before the gate was a choice, and its name has no suffix.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputGate {
    #[default]
    Silu,
    Sigmoid,
}

impl OutputGate {
    /// The kernel name suffix.
    #[must_use]
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::Silu => "",
            Self::Sigmoid => "_sigmoid",
        }
    }

    /// The gate of `z` as the kernels compute it.
    #[must_use]
    pub fn reference(self, z: f32) -> f32 {
        let s = 1.0 / (1.0 + exp_reference(-z));
        match self {
            Self::Silu => z * s,
            Self::Sigmoid => s,
        }
    }
}

/// Emits the gate's value into `dst` from `s = 1 / (1 + exp(-z))` already in `s`: `z * s` (SiLU) or `s` (sigmoid).
pub(super) fn emit_gate_value(k: &mut KernelBuilder, gate: OutputGate, dst: Reg, z: Reg, s: Reg) {
    match gate {
        OutputGate::Silu => k.line(format!("mul.rn.f32 {dst}, {z}, {s};")),
        OutputGate::Sigmoid => k.line(format!("mov.b32 {dst}, {s};")),
    };
}

/// **How the recurrent state is stored in the card's memory.** The kernels compute in `f32` whatever the storage:
/// a column is converted when it is read and rounded to the storage format when it is written (and, in the kernels
/// that keep it in registers across tokens, after every token, so a run of tokens is bit for bit the same tokens
/// one at a time). `F32` is the exact default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StateFormat {
    #[default]
    F32,
    /// IEEE half precision: eleven bits of significand, the range `6e-5 ..= 65504` (smaller magnitudes lose bits).
    F16,
    /// BFloat16: eight bits of significand, the range of `f32`.
    Bf16,
}

impl StateFormat {
    /// Bytes one state value takes.
    #[must_use]
    pub const fn bytes(self) -> u32 {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
        }
    }

    /// The kernel name suffix.
    #[must_use]
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::F32 => "",
            Self::F16 => "_s16",
            Self::Bf16 => "_sbf",
        }
    }

    pub(super) const fn shift(self) -> u32 {
        match self {
            Self::F32 => 2,
            Self::F16 | Self::Bf16 => 1,
        }
    }
}

/// `ld` of one state value at `[address]` into the `f32` register `value`.
fn emit_state_load(k: &mut KernelBuilder, format: StateFormat, value: Reg, address: &str) {
    match format {
        StateFormat::F32 => k.line(format!("ld.global.f32 {value}, [{address}];")),
        StateFormat::F16 => {
            let h = k.reg(RegClass::B16);
            k.line(format!("ld.global.b16 {h}, [{address}];"));
            k.line(format!("cvt.f32.f16 {value}, {h};"))
        }
        StateFormat::Bf16 => {
            let (h, t) = (k.reg(RegClass::B16), k.reg(RegClass::B32));
            k.line(format!("ld.global.b16 {h}, [{address}];"));
            k.line(format!("cvt.u32.u16 {t}, {h};"));
            k.line(format!("shl.b32 {t}, {t}, 16;"));
            k.line(format!("mov.b32 {value}, {t};"))
        }
    };
}

/// `st` of the `f32` register `value` to `[address]` in the storage format (round to nearest even).
fn emit_state_store(k: &mut KernelBuilder, format: StateFormat, value: Reg, address: &str) {
    match format {
        StateFormat::F32 => k.line(format!("st.global.f32 [{address}], {value};")),
        StateFormat::F16 => {
            let h = k.reg(RegClass::B16);
            k.line(format!("cvt.rn.f16.f32 {h}, {value};"));
            k.line(format!("st.global.b16 [{address}], {h};"))
        }
        StateFormat::Bf16 => {
            let h = k.reg(RegClass::B16);
            k.line(format!("cvt.rn.bf16.f32 {h}, {value};"));
            k.line(format!("st.global.b16 [{address}], {h};"))
        }
    };
}

/// `value` rounded to the storage format and back, in place.
fn emit_state_round(k: &mut KernelBuilder, format: StateFormat, value: Reg) {
    match format {
        StateFormat::F32 => {}
        StateFormat::F16 => {
            let h = k.reg(RegClass::B16);
            k.line(format!("cvt.rn.f16.f32 {h}, {value};"));
            k.line(format!("cvt.f32.f16 {value}, {h};"));
        }
        StateFormat::Bf16 => {
            let (h, t) = (k.reg(RegClass::B16), k.reg(RegClass::B32));
            k.line(format!("cvt.rn.bf16.f32 {h}, {value};"));
            k.line(format!("cvt.u32.u16 {t}, {h};"));
            k.line(format!("shl.b32 {t}, {t}, 16;"));
            k.line(format!("mov.b32 {value}, {t};"));
        }
    }
}

/// Where [`state_passes`] finds the state column.
#[derive(Clone, Copy)]
enum Column<'a> {
    /// Read from this address in the first pass, value by value.
    Read(Reg),
    /// Already in these registers ([`emit_state_column_load`]).
    Held(&'a [Reg]),
}

/// Emits the recurrence's two passes over one state column held in registers: the column is read once from `src`
/// (`width` values `width * 4` bytes apart), decayed, folded into the read-out `read`, corrected with `corr` and written
/// once to `dst`, in the operation order of the two loops this replaces (so the same bits). Returns the output `o`.
/// The key and query of the token are in the shared scratch at `sbase + 128 + width * 4` and `sbase + 128`.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_state_passes(
    k: &mut KernelBuilder,
    width: u32,
    src: Reg,
    dst: Reg,
    sbase: Reg,
    decay: Reg,
    vv: Reg,
    bs: Reg,
    format: StateFormat,
) -> Reg {
    state_passes(
        k,
        width,
        Column::Read(src),
        dst,
        sbase,
        decay,
        vv,
        bs,
        format,
    )
}

/// Reads the state column at `src` (`width` values `width * 4` bytes apart) into registers, converted to `f32`, for
/// [`state_passes`] to update later.
fn emit_state_column_load(
    k: &mut KernelBuilder,
    width: u32,
    src: Reg,
    format: StateFormat,
) -> Vec<Reg> {
    let column: Vec<Reg> = (0..width).map(|_| k.reg(RegClass::F32)).collect();
    for (i, s) in column.iter().enumerate() {
        emit_state_load(
            k,
            format,
            *s,
            &format!("{src}+{}", i as u32 * width * format.bytes()),
        );
    }
    column
}

/// [`emit_state_passes`] over a column read in its first pass or already held in registers.
#[allow(clippy::too_many_arguments)]
fn state_passes(
    k: &mut KernelBuilder,
    width: u32,
    from: Column<'_>,
    dst: Reg,
    sbase: Reg,
    decay: Reg,
    vv: Reg,
    bs: Reg,
    format: StateFormat,
) -> Reg {
    let f = |b: &mut KernelBuilder| b.reg(RegClass::F32);
    let stride = format.bytes();
    let (term, read, corr, o, kreg, qreg) = (f(k), f(k), f(k), f(k), f(k), f(k));
    let column: Vec<Reg> = match from {
        Column::Read(_) => (0..width).map(|_| f(k)).collect(),
        Column::Held(column) => column.to_vec(),
    };
    k.line(format!("mov.b32 {read}, 0f00000000;"));
    let key = 128 + width * 4;
    for (i, s) in column.iter().enumerate() {
        if let Column::Read(src) = from {
            emit_state_load(
                k,
                format,
                *s,
                &format!("{src}+{}", i as u32 * width * stride),
            );
        }
        k.line(format!(
            "ld.shared.f32 {kreg}, [{sbase}+{}];",
            key + 4 * i as u32
        ));
        k.line(format!("mul.rn.f32 {s}, {s}, {decay};"));
        k.line(format!("mul.rn.f32 {term}, {s}, {kreg};"));
        k.line(format!("add.rn.f32 {read}, {read}, {term};"));
    }
    k.line(format!("sub.rn.f32 {corr}, {vv}, {read};"));
    k.line(format!("mul.rn.f32 {corr}, {bs}, {corr};"));
    k.line(format!("mov.b32 {o}, 0f00000000;"));
    for (i, s) in column.iter().enumerate() {
        k.line(format!(
            "ld.shared.f32 {kreg}, [{sbase}+{}];",
            key + 4 * i as u32
        ));
        k.line(format!(
            "ld.shared.f32 {qreg}, [{sbase}+{}];",
            128 + 4 * i as u32
        ));
        k.line(format!("mul.rn.f32 {term}, {kreg}, {corr};"));
        k.line(format!("add.rn.f32 {s}, {s}, {term};"));
        emit_state_store(
            k,
            format,
            *s,
            &format!("{dst}+{}", i as u32 * width * stride),
        );
        k.line(format!("mul.rn.f32 {term}, {s}, {qreg};"));
        k.line(format!("add.rn.f32 {o}, {o}, {term};"));
    }
    o
}

/// Sum of `value` over the block: butterfly per warp, warp sums ascending (region `region` of the shared scratch).
pub(super) fn block_sum(
    k: &mut KernelBuilder,
    value: Reg,
    region: u32,
    warps: u32,
    ids: (Reg, Reg, Reg, Reg),
) -> Reg {
    let (lane, wid, sbase, leader_addr_tmp) = ids;
    let f = |b: &mut KernelBuilder| b.reg(RegClass::F32);
    let (acc, other, total) = (f(k), f(k), f(k));
    let (bits, other_bits) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    let leader = k.reg(RegClass::Pred);
    let a = k.reg(RegClass::B64);
    k.line(format!("mov.b32 {acc}, {value};"));
    for offset in [16, 8, 4, 2, 1] {
        k.line(format!("mov.b32 {bits}, {acc};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {other}, {other_bits};"));
        k.line(format!("add.rn.f32 {acc}, {acc}, {other};"));
    }
    k.line(format!("setp.eq.u32 {leader}, {lane}, 0;"));
    k.line(format!("shl.b32 {leader_addr_tmp}, {wid}, 2;"));
    k.line(format!("cvt.u64.u32 {a}, {leader_addr_tmp};"));
    k.line(format!("add.u64 {a}, {a}, {sbase};"));
    k.line(format!(
        "@{leader} st.shared.f32 [{a}+{}], {acc};",
        region * 32
    ));
    k.line("bar.sync 0;");
    k.line(format!("mov.b32 {total}, 0f00000000;"));
    for w in 0..warps {
        k.line(format!(
            "ld.shared.f32 {other}, [{sbase}+{}];",
            region * 32 + w * 4
        ));
        k.line(format!("add.rn.f32 {total}, {total}, {other};"));
    }
    total
}

/// Builds `delta_rule_f32` for a state width `width` (a multiple of 32, at most 256), one block of `width`
/// threads per (value head, row). `alpha` and `beta` are `[row][coef_stride]` (`coef_stride` the value heads on
/// one card; a rank of a tensor group whose coefficient product is padded to whole 16-row tiles passes its padded
/// width).
///
/// # Errors
/// [`EmitError::BadOperand`] for an unsupported width, or a builder error.
pub fn delta_rule_f32(target: Target, width: u32) -> Result<PtxKernel, EmitError> {
    delta_rule_f32_in(
        target,
        width,
        StateFormat::F32,
        OutputGate::Silu,
        PageStride::Packed,
    )
}

/// [`delta_rule_f32`] over a state stored in `format`, its output gate `gate`.
///
/// # Errors
/// As [`delta_rule_f32`].
pub fn delta_rule_f32_in(
    target: Target,
    width: u32,
    format: StateFormat,
    gate: OutputGate,
    pages: PageStride,
) -> Result<PtxKernel, EmitError> {
    if width == 0 || !width.is_multiple_of(32) || width > 256 {
        return Err(EmitError::BadOperand(
            "state width must be a multiple of 32 up to 256",
        ));
    }
    let warps = width / 32;
    let mut k = KernelBuilder::new(
        target,
        &format!(
            "delta_rule_f32_w{width}{}{}",
            format.suffix(),
            gate.suffix()
        ),
    )?;
    k.exact_block([width, 1, 1])?;
    k.shared(128 + 2 * width * 4, 0);
    for name in [
        "conv_out", "z", "alpha", "beta", "dt_bias", "a", "norm", "state", "slots", "out",
    ] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["value_heads", "key_heads", "m", "tokens", "coef_stride"] {
        k.param(name, ArgKind::U32)?;
    }
    for name in ["eps", "scale"] {
        k.param(name, ArgKind::F32)?;
    }
    let (conv_out, z, alpha, beta, dt_bias, a_in, norm, state, slots, out) = (
        k.ld_param("conv_out")?,
        k.ld_param("z")?,
        k.ld_param("alpha")?,
        k.ld_param("beta")?,
        k.ld_param("dt_bias")?,
        k.ld_param("a")?,
        k.ld_param("norm")?,
        k.ld_param("state")?,
        k.ld_param("slots")?,
        k.ld_param("out")?,
    );
    let (vh, kh, tokens, coef_stride) = (
        k.ld_param("value_heads")?,
        k.ld_param("key_heads")?,
        k.ld_param("tokens")?,
        k.ld_param("coef_stride")?,
    );
    let (eps, scale) = (k.ld_param("eps")?, k.ld_param("scale")?);
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let rd = |b: &mut KernelBuilder| b.reg(RegClass::B64);
    let f = |b: &mut KernelBuilder| b.reg(RegClass::F32);
    let (seat, tok, j, lane, wid, head, row, key_head, channels, key_span, slot, idx, tmp) = (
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
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (ad, sbase, sp) = (rd(&mut k), rd(&mut k), rd(&mut k));
    k.line(format!("mov.u32 {j}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {j}, 31;"));
    k.line(format!("shr.u32 {wid}, {j}, 5;"));
    k.line(format!("mov.u32 {head}, %ctaid.x;"));
    k.line(format!("mov.u32 {seat}, %ctaid.y;"));
    // a padded row's block leaves at once, every thread of it before any barrier
    let padded = k.reg(RegClass::Pred);
    k.line(format!("mad.wide.u32 {ad}, {seat}, 4, {slots};"));
    k.line(format!("ld.global.u32 {slot}, [{ad}];"));
    k.line(format!("setp.eq.u32 {padded}, {slot}, {NO_SEAT};"));
    k.line(format!("@{padded} ret;"));
    k.line(format!("rem.u32 {key_head}, {head}, {kh};"));
    k.line(format!("mul.lo.u32 {key_span}, {kh}, {width};"));
    k.line(format!("shl.b32 {channels}, {key_span}, 1;"));
    k.line(format!("mad.lo.u32 {channels}, {vh}, {width}, {channels};"));
    k.line(format!("mov.u64 {sbase}, smem;"));
    k.line(format!("mov.u32 {tok}, 0;"));
    k.label("token_loop")?;
    k.line(format!("mad.lo.u32 {row}, {seat}, {tokens}, {tok};"));
    // state column of this thread: state + ((slot * vh + head) * width * width + j) * 4, stride width * 4
    let state = emit_page(&mut k, pages, slot, state);
    k.line(format!("mad.lo.u32 {idx}, {slot}, {vh}, {head};"));
    k.line(format!("mul.wide.u32 {sp}, {idx}, {};", width * width));
    k.line(format!("cvt.u64.u32 {ad}, {j};"));
    k.line(format!("add.u64 {sp}, {sp}, {ad};"));
    k.line(format!("shl.b64 {sp}, {sp}, {};", format.shift()));
    k.line(format!("add.u64 {sp}, {sp}, {state};"));
    // The state column is read into registers first, so its reads overlap everything up to the state passes.
    let column = emit_state_column_load(&mut k, width, sp, format);
    // q, k, v of this thread's element
    let (qv, kv, vv) = (f(&mut k), f(&mut k), f(&mut k));
    k.line(format!("mul.lo.u32 {idx}, {row}, {channels};"));
    k.line(format!("mad.lo.u32 {tmp}, {key_head}, {width}, {j};"));
    k.line(format!("add.u32 {tmp}, {tmp}, {idx};"));
    k.line(format!("mad.wide.u32 {ad}, {tmp}, 4, {conv_out};"));
    k.line(format!("ld.global.f32 {qv}, [{ad}];"));
    k.line(format!("mad.lo.u32 {tmp}, {key_head}, {width}, {j};"));
    k.line(format!("add.u32 {tmp}, {tmp}, {idx};"));
    k.line(format!("add.u32 {tmp}, {tmp}, {key_span};"));
    k.line(format!("mad.wide.u32 {ad}, {tmp}, 4, {conv_out};"));
    k.line(format!("ld.global.f32 {kv}, [{ad}];"));
    k.line(format!("shl.b32 {tmp}, {key_span}, 1;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {idx};"));
    k.line(format!("mad.lo.u32 {tmp}, {head}, {width}, {tmp};"));
    k.line(format!("add.u32 {tmp}, {tmp}, {j};"));
    k.line(format!("mad.wide.u32 {ad}, {tmp}, 4, {conv_out};"));
    k.line(format!("ld.global.f32 {vv}, [{ad}];"));
    // the gate and beta coefficients, the output gate and the norm gain
    let (al, be, dtb, aa, x, sp_v, g, decay, bs) = (
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
    );
    k.line(format!("mad.lo.u32 {idx}, {row}, {coef_stride}, {head};"));
    k.line(format!("mad.wide.u32 {ad}, {idx}, 4, {alpha};"));
    k.line(format!("ld.global.f32 {al}, [{ad}];"));
    k.line(format!("mad.wide.u32 {ad}, {idx}, 4, {beta};"));
    k.line(format!("ld.global.f32 {be}, [{ad}];"));
    k.line(format!("mad.wide.u32 {ad}, {head}, 4, {dt_bias};"));
    k.line(format!("ld.global.f32 {dtb}, [{ad}];"));
    k.line(format!("mad.wide.u32 {ad}, {head}, 4, {a_in};"));
    k.line(format!("ld.global.f32 {aa}, [{ad}];"));
    let (gain, zv) = (f(&mut k), f(&mut k));
    // z element: (row * value_heads + head) * width + j
    k.line(format!("mad.lo.u32 {idx}, {row}, {vh}, {head};"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, {width}, {j};"));
    k.line(format!("mad.wide.u32 {ad}, {idx}, 4, {z};"));
    k.line(format!("ld.global.f32 {zv}, [{ad}];"));
    k.line(format!("mad.wide.u32 {ad}, {j}, 4, {norm};"));
    k.line(format!("ld.global.f32 {gain}, [{ad}];"));
    // L2 normalisation of q and k (divisor clamped below by eps), q also scaled
    let (sq, sk, term) = (f(&mut k), f(&mut k), f(&mut k));
    k.line(format!("mul.rn.f32 {term}, {qv}, {qv};"));
    let ids = (lane, wid, sbase, tmp);
    let total_q = block_sum(&mut k, term, 0, warps, ids);
    k.line(format!("mul.rn.f32 {term}, {kv}, {kv};"));
    let total_k = block_sum(&mut k, term, 1, warps, ids);
    for (total, dst) in [(total_q, sq), (total_k, sk)] {
        k.line(format!("sqrt.rn.f32 {dst}, {total};"));
        k.line(format!("max.f32 {dst}, {dst}, {eps};"));
        k.line(format!("div.rn.f32 {dst}, 0f3F800000, {dst};"));
    }
    k.line(format!("mul.rn.f32 {qv}, {qv}, {sq};"));
    k.line(format!("mul.rn.f32 {qv}, {qv}, {scale};"));
    k.line(format!("mul.rn.f32 {kv}, {kv}, {sk};"));
    k.line(format!("shl.b32 {tmp}, {j}, 2;"));
    k.line(format!("cvt.u64.u32 {ad}, {tmp};"));
    k.line(format!("add.u64 {ad}, {ad}, {sbase};"));
    k.line(format!("st.shared.f32 [{ad}+128], {qv};"));
    k.line(format!("st.shared.f32 [{ad}+{}], {kv};", 128 + width * 4));
    k.line("bar.sync 0;");
    k.line(format!("add.rn.f32 {x}, {al}, {dtb};"));
    let ex = emit_exp(&mut k, x);
    k.line(format!("add.rn.f32 {ex}, {ex}, 0f3F800000;"));
    let lnv = emit_ln(&mut k, ex);
    let big = k.reg(RegClass::Pred);
    k.line(format!("setp.gt.f32 {big}, {x}, 0f41A00000;"));
    k.line(format!("selp.f32 {sp_v}, {x}, {lnv}, {big};"));
    k.line(format!("mul.rn.f32 {g}, {sp_v}, {aa};"));
    let dc = emit_exp(&mut k, g);
    k.line(format!("mov.b32 {decay}, {dc};"));
    k.line(format!("neg.f32 {x}, {be};"));
    let eb = emit_exp(&mut k, x);
    k.line(format!("add.rn.f32 {eb}, {eb}, 0f3F800000;"));
    k.line(format!("div.rn.f32 {bs}, 0f3F800000, {eb};"));
    // the output gate
    k.line(format!("neg.f32 {x}, {zv};"));
    let ez = emit_exp(&mut k, x);
    k.line(format!("add.rn.f32 {ez}, {ez}, 0f3F800000;"));
    k.line(format!("div.rn.f32 {ez}, 0f3F800000, {ez};"));
    emit_gate_value(&mut k, gate, zv, zv, ez);
    let more = k.reg(RegClass::Pred);
    // The state column, updated in registers and written once.
    let o = state_passes(
        &mut k,
        width,
        Column::Held(&column),
        sp,
        sbase,
        decay,
        vv,
        bs,
        format,
    );
    // RMS norm of the head output, gain, output gate
    k.line(format!("mul.rn.f32 {term}, {o}, {o};"));
    let total_o = block_sum(&mut k, term, 2, warps, ids);
    let (wf, inv) = (f(&mut k), f(&mut k));
    k.line(format!("mov.b32 {wf}, 0f{:08X};", (width as f32).to_bits()));
    k.line(format!("div.rn.f32 {inv}, {total_o}, {wf};"));
    k.line(format!("add.rn.f32 {inv}, {inv}, {eps};"));
    k.line(format!("sqrt.rn.f32 {inv}, {inv};"));
    k.line(format!("div.rn.f32 {inv}, 0f3F800000, {inv};"));
    k.line(format!("mul.rn.f32 {o}, {o}, {inv};"));
    k.line(format!("mul.rn.f32 {o}, {o}, {gain};"));
    k.line(format!("mul.rn.f32 {o}, {o}, {zv};"));
    // out element: (row * value_heads + head) * width + j
    k.line(format!("mad.lo.u32 {idx}, {row}, {vh}, {head};"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, {width}, {j};"));
    k.line(format!("mad.wide.u32 {ad}, {idx}, 4, {out};"));
    k.line(format!("st.global.f32 [{ad}], {o};"));
    // every thread is done with the shared scratch before the next token reuses it
    k.line("bar.sync 0;");
    k.line(format!("add.u32 {tok}, {tok}, 1;"));
    k.line(format!("setp.lt.u32 {more}, {tok}, {tokens};"));
    k.line(format!("@{more} bra token_loop;"));
    k.line("ret;");
    k.finish()
}

/// Tokens of a seat `delta_rule_chain_f32` takes together: their normalised queries and keys, values and coefficients
/// are staged in shared memory, and the state's dependent chain then runs through them with no barrier.
const DELTA_CHUNK: u32 = 16;

/// The butterfly sum of `value` over the warp; lane 0 (`leader`) writes it to the warp's slot `slot` plus `at`.
fn warp_partial(k: &mut KernelBuilder, value: Reg, slot: Reg, at: u32, leader: Reg) {
    let f = |b: &mut KernelBuilder| b.reg(RegClass::F32);
    let (acc, other) = (f(k), f(k));
    let (bits, other_bits) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    k.line(format!("mov.b32 {acc}, {value};"));
    for offset in [16, 8, 4, 2, 1] {
        k.line(format!("mov.b32 {bits}, {acc};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {other}, {other_bits};"));
        k.line(format!("add.rn.f32 {acc}, {acc}, {other};"));
    }
    k.line(format!("@{leader} st.shared.f32 [{slot}+{at}], {acc};"));
}

/// The warp sums at `sbase` plus `at` added in ascending warp order from zero (after a barrier).
fn warp_total(k: &mut KernelBuilder, sbase: Reg, at: u32, warps: u32) -> Reg {
    let (total, other) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    k.line(format!("mov.b32 {total}, 0f00000000;"));
    for w in 0..warps {
        k.line(format!("ld.shared.f32 {other}, [{sbase}+{}];", at + w * 4));
        k.line(format!("add.rn.f32 {total}, {total}, {other};"));
    }
    total
}

fn check_chunk_width(width: u32) -> Result<(), EmitError> {
    if width == 0 || !width.is_multiple_of(32) || width > 128 {
        return Err(EmitError::BadOperand(
            "state width must be a multiple of 32 up to 128",
        ));
    }
    Ok(())
}

/// The tokens of a chunk handled together in `delta_rule_chunk_f32`'s parts outside the chain; a group past the
/// chunk's last token is skipped whole.
const DELTA_GROUP: u32 = 4;

/// Builds `delta_rule_chunk_f32`, the single-kernel form of [`delta_prepare_f32`], [`delta_rule_chain_f32`] and [`delta_finish_f32`] (the engine runs it on sm_121a, whose instruction cache holds the whole 128-row loop), [`delta_rule_f32`] for prompt chunks (a seat of several tokens): the same
/// parameters and launch ([`delta_launch_config`]) and the same bits, for a state width `width` (a multiple of 32,
/// at most 128). The engine runs it when a seat has more than one row in the step; one-token decode stays on
/// [`delta_rule_f32`], whose fewer barriers are quicker there.
///
/// Thread `j` holds column `j` of the head's state in registers from the first token to the last, reading it once
/// and writing it once. The tokens go in chunks of [`DELTA_CHUNK`]: first, for every token of the chunk, the loads,
/// the L2 norms of the query and key and the gate and beta (one thread a token); then the state's chain, token
/// after token, with the normalised keys and queries read from shared memory; then the RMS norms and output gates.
/// Every value is the same operation on the same operands as the one-token-at-a-time order of the module's
/// semantics, so the bits do not depend on how tokens are cut into launches.
///
/// # Errors
/// [`EmitError::BadOperand`] for an unsupported width, or a builder error.
pub fn delta_rule_chunk_f32(target: Target, width: u32) -> Result<PtxKernel, EmitError> {
    delta_rule_chunk_f32_in(target, width, StateFormat::F32, OutputGate::Silu)
}

/// [`delta_rule_chunk_f32`] over a state stored in `format`: the column is rounded to the format after every token,
/// as the one-token kernel stores it, so the chunk's bits still do not depend on how tokens are cut into launches.
///
/// # Errors
/// As [`delta_rule_chunk_f32`].
pub fn delta_rule_chunk_f32_in(
    target: Target,
    width: u32,
    format: StateFormat,
    gate: OutputGate,
) -> Result<PtxKernel, EmitError> {
    if width == 0 || !width.is_multiple_of(32) || width > 128 {
        return Err(EmitError::BadOperand(
            "state width must be a multiple of 32 up to 128",
        ));
    }
    let warps = width / 32;
    let chunk = DELTA_CHUNK;
    let row_bytes = width * 4;
    // shared scratch: warp partials [kind: q, k, o][token][warp], then [token][width] of the normalised queries,
    // the normalised keys and the values (overwritten by the raw outputs), then [token] of the decays, betas, the
    // query and key divisors and the output norms' inverses
    let partial_at = |kind: u32, c: u32| (kind * chunk + c) * warps * 4;
    let qn_at = (3 * chunk * warps * 4).next_multiple_of(16);
    let kn_at = qn_at + chunk * row_bytes;
    let o_at = kn_at + chunk * row_bytes;
    let decay_at = o_at + chunk * row_bytes;
    let beta_at = decay_at + chunk * 4;
    let sq_at = beta_at + chunk * 4;
    let sk_at = sq_at + chunk * 4;
    let inv_at = sk_at + chunk * 4;
    let mut k = KernelBuilder::new(
        target,
        &format!(
            "delta_rule_chunk_f32_w{width}{}{}",
            format.suffix(),
            gate.suffix()
        ),
    )?;
    k.exact_block([width, 1, 1])?;
    k.shared(inv_at + chunk * 4, 0);
    for name in [
        "conv_out", "z", "alpha", "beta", "dt_bias", "a", "norm", "state", "slots", "out",
    ] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["value_heads", "key_heads", "m", "tokens", "coef_stride"] {
        k.param(name, ArgKind::U32)?;
    }
    for name in ["eps", "scale"] {
        k.param(name, ArgKind::F32)?;
    }
    let (conv_out, z, alpha, beta, dt_bias, a_in, norm, state, slots, out) = (
        k.ld_param("conv_out")?,
        k.ld_param("z")?,
        k.ld_param("alpha")?,
        k.ld_param("beta")?,
        k.ld_param("dt_bias")?,
        k.ld_param("a")?,
        k.ld_param("norm")?,
        k.ld_param("state")?,
        k.ld_param("slots")?,
        k.ld_param("out")?,
    );
    let (vh, kh, tokens, coef_stride) = (
        k.ld_param("value_heads")?,
        k.ld_param("key_heads")?,
        k.ld_param("tokens")?,
        k.ld_param("coef_stride")?,
    );
    let (eps, scale) = (k.ld_param("eps")?, k.ld_param("scale")?);
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let rd = |b: &mut KernelBuilder| b.reg(RegClass::B64);
    let f = |b: &mut KernelBuilder| b.reg(RegClass::F32);
    let p = |b: &mut KernelBuilder| b.reg(RegClass::Pred);
    let (seat, j, lane, wid, head, key_head, channels, key_span, slot, idx, tmp) = (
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
        r(&mut k),
    );
    let (q_off, k_off, v_off, n, base, row0, c) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (ad, sbase, own, wslot, sp, wide) = (
        rd(&mut k),
        rd(&mut k),
        rd(&mut k),
        rd(&mut k),
        rd(&mut k),
        rd(&mut k),
    );
    let tslot = rd(&mut k);
    let (leader, skip, more) = (p(&mut k), p(&mut k), p(&mut k));
    k.line(format!("mov.u32 {j}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {j}, 31;"));
    k.line(format!("shr.u32 {wid}, {j}, 5;"));
    k.line(format!("mov.u32 {head}, %ctaid.x;"));
    k.line(format!("mov.u32 {seat}, %ctaid.y;"));
    k.line(format!("rem.u32 {key_head}, {head}, {kh};"));
    k.line(format!("mul.lo.u32 {key_span}, {kh}, {width};"));
    k.line(format!("shl.b32 {channels}, {key_span}, 1;"));
    k.line(format!("mad.lo.u32 {channels}, {vh}, {width}, {channels};"));
    k.line(format!("mov.u64 {sbase}, smem;"));
    k.line(format!("shl.b32 {tmp}, {j}, 2;"));
    k.line(format!("cvt.u64.u32 {ad}, {tmp};"));
    k.line(format!("add.u64 {own}, {sbase}, {ad};"));
    k.line(format!("shl.b32 {tmp}, {wid}, 2;"));
    k.line(format!("cvt.u64.u32 {ad}, {tmp};"));
    k.line(format!("add.u64 {wslot}, {sbase}, {ad};"));
    // token j's warp partials (read by thread j)
    k.line(format!("mul.lo.u32 {tmp}, {j}, {};", warps * 4));
    k.line(format!("cvt.u64.u32 {ad}, {tmp};"));
    k.line(format!("add.u64 {tslot}, {sbase}, {ad};"));
    k.line(format!("setp.eq.u32 {leader}, {lane}, 0;"));
    // offsets of this thread's query, key and value elements within a row of `conv_out`
    k.line(format!("mad.lo.u32 {q_off}, {key_head}, {width}, {j};"));
    k.line(format!("add.u32 {k_off}, {q_off}, {key_span};"));
    k.line(format!("shl.b32 {tmp}, {key_span}, 1;"));
    k.line(format!("mad.lo.u32 {v_off}, {head}, {width}, {tmp};"));
    k.line(format!("add.u32 {v_off}, {v_off}, {j};"));
    // state column of this thread: state + ((slot * vh + head) * width * width + j) * 4, stride width * 4
    k.line(format!("mad.wide.u32 {ad}, {seat}, 4, {slots};"));
    k.line(format!("ld.global.u32 {slot}, [{ad}];"));
    k.line(format!("mad.lo.u32 {idx}, {slot}, {vh}, {head};"));
    k.line(format!("mul.wide.u32 {sp}, {idx}, {};", width * width));
    k.line(format!("cvt.u64.u32 {ad}, {j};"));
    k.line(format!("add.u64 {sp}, {sp}, {ad};"));
    k.line(format!("shl.b64 {sp}, {sp}, {};", format.shift()));
    k.line(format!("add.u64 {sp}, {sp}, {state};"));
    let cells: Vec<Reg> = (0..width).map(|_| f(&mut k)).collect();
    for (i, s) in cells.iter().enumerate() {
        emit_state_load(
            &mut k,
            format,
            *s,
            &format!("{sp}+{}", i as u32 * width * format.bytes()),
        );
    }
    let (gain, dtb, aa) = (f(&mut k), f(&mut k), f(&mut k));
    k.line(format!("mad.wide.u32 {ad}, {j}, 4, {norm};"));
    k.line(format!("ld.global.f32 {gain}, [{ad}];"));
    k.line(format!("mad.wide.u32 {ad}, {head}, 4, {dt_bias};"));
    k.line(format!("ld.global.f32 {dtb}, [{ad}];"));
    k.line(format!("mad.wide.u32 {ad}, {head}, 4, {a_in};"));
    k.line(format!("ld.global.f32 {aa}, [{ad}];"));
    k.line(format!("mov.u32 {base}, 0;"));
    k.label("chunk_loop")?;
    k.line(format!("sub.u32 {tmp}, {tokens}, {base};"));
    k.line(format!("min.u32 {n}, {tmp}, {chunk};"));
    k.line(format!("mad.lo.u32 {row0}, {seat}, {tokens}, {base};"));
    // a token's query, key and value element of this thread (a token past the chunk loads nothing); the loads of
    // a group are issued before the group ahead of it is used
    let load = |k: &mut KernelBuilder, t: u32| {
        let (live, qv, kv, vv) = (
            k.reg(RegClass::Pred),
            k.reg(RegClass::F32),
            k.reg(RegClass::F32),
            k.reg(RegClass::F32),
        );
        k.line(format!("setp.gt.u32 {live}, {n}, {t};"));
        k.line(format!("add.u32 {idx}, {row0}, {t};"));
        k.line(format!("mul.lo.u32 {idx}, {idx}, {channels};"));
        for (dst, off) in [(qv, q_off), (kv, k_off), (vv, v_off)] {
            k.line(format!("mov.b32 {dst}, 0f00000000;"));
            k.line(format!("add.u32 {tmp}, {idx}, {off};"));
            k.line(format!("mad.wide.u32 {wide}, {tmp}, 4, {conv_out};"));
            k.line(format!("@{live} ld.global.f32 {dst}, [{wide}];"));
        }
        (qv, kv, vv)
    };
    // the squares' warp sums; the raw query, key and value of the token kept in the shared rows
    let mut ahead: Vec<_> = (0..DELTA_GROUP).map(|t| load(&mut k, t)).collect();
    for group in (0..chunk).step_by(DELTA_GROUP as usize) {
        if group > 0 {
            k.line(format!("setp.le.u32 {skip}, {n}, {group};"));
            k.line(format!("@{skip} bra sums_done;"));
        }
        let streams = std::mem::take(&mut ahead);
        if group + DELTA_GROUP < chunk {
            ahead = (group + DELTA_GROUP..group + 2 * DELTA_GROUP)
                .map(|t| load(&mut k, t))
                .collect();
        }
        for (t, (qv, kv, vv)) in (group..).zip(streams) {
            let term = f(&mut k);
            k.line(format!("mul.rn.f32 {term}, {qv}, {qv};"));
            warp_partial(&mut k, term, wslot, partial_at(0, t), leader);
            let term = f(&mut k);
            k.line(format!("mul.rn.f32 {term}, {kv}, {kv};"));
            warp_partial(&mut k, term, wslot, partial_at(1, t), leader);
            k.line(format!(
                "st.shared.f32 [{own}+{}], {qv};",
                qn_at + t * row_bytes
            ));
            k.line(format!(
                "st.shared.f32 [{own}+{}], {kv};",
                kn_at + t * row_bytes
            ));
            k.line(format!(
                "st.shared.f32 [{own}+{}], {vv};",
                o_at + t * row_bytes
            ));
        }
    }
    k.label("sums_done")?;
    // gate, decay and beta of token j of the chunk, by thread j
    k.line(format!("setp.ge.u32 {skip}, {j}, {n};"));
    k.line(format!("@{skip} bra gates_done;"));
    let (al, be, x, sp_v, g, decay, bs) = (
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
    );
    k.line(format!("add.u32 {idx}, {row0}, {j};"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, {coef_stride}, {head};"));
    k.line(format!("mad.wide.u32 {ad}, {idx}, 4, {alpha};"));
    k.line(format!("ld.global.f32 {al}, [{ad}];"));
    k.line(format!("mad.wide.u32 {ad}, {idx}, 4, {beta};"));
    k.line(format!("ld.global.f32 {be}, [{ad}];"));
    k.line(format!("add.rn.f32 {x}, {al}, {dtb};"));
    let ex = emit_exp(&mut k, x);
    k.line(format!("add.rn.f32 {ex}, {ex}, 0f3F800000;"));
    let lnv = emit_ln(&mut k, ex);
    let big = p(&mut k);
    k.line(format!("setp.gt.f32 {big}, {x}, 0f41A00000;"));
    k.line(format!("selp.f32 {sp_v}, {x}, {lnv}, {big};"));
    k.line(format!("mul.rn.f32 {g}, {sp_v}, {aa};"));
    let dc = emit_exp(&mut k, g);
    k.line(format!("mov.b32 {decay}, {dc};"));
    k.line(format!("neg.f32 {x}, {be};"));
    let eb = emit_exp(&mut k, x);
    k.line(format!("add.rn.f32 {eb}, {eb}, 0f3F800000;"));
    k.line(format!("div.rn.f32 {bs}, 0f3F800000, {eb};"));
    k.line(format!("st.shared.f32 [{own}+{decay_at}], {decay};"));
    k.line(format!("st.shared.f32 [{own}+{beta_at}], {bs};"));
    k.label("gates_done")?;
    k.line("bar.sync 0;");
    // L2 normalisation of q and k (divisor clamped below by eps), q also scaled: token j's divisors by thread j
    k.line(format!("setp.ge.u32 {skip}, {j}, {n};"));
    k.line(format!("@{skip} bra divisors_done;"));
    let total_q = warp_total(&mut k, tslot, partial_at(0, 0), warps);
    let total_k = warp_total(&mut k, tslot, partial_at(1, 0), warps);
    let (sq, sk) = (f(&mut k), f(&mut k));
    for (total, dst, at) in [(total_q, sq, sq_at), (total_k, sk, sk_at)] {
        k.line(format!("sqrt.rn.f32 {dst}, {total};"));
        k.line(format!("max.f32 {dst}, {dst}, {eps};"));
        k.line(format!("div.rn.f32 {dst}, 0f3F800000, {dst};"));
        k.line(format!("st.shared.f32 [{own}+{at}], {dst};"));
    }
    k.label("divisors_done")?;
    k.line("bar.sync 0;");
    for t in 0..chunk {
        if t > 0 && t.is_multiple_of(DELTA_GROUP) {
            k.line(format!("setp.le.u32 {skip}, {n}, {t};"));
            k.line(format!("@{skip} bra norms_done;"));
        }
        let (sq, sk, qv, kv) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k));
        k.line(format!("ld.shared.f32 {sq}, [{sbase}+{}];", sq_at + t * 4));
        k.line(format!("ld.shared.f32 {sk}, [{sbase}+{}];", sk_at + t * 4));
        let (q_at, k_at) = (qn_at + t * row_bytes, kn_at + t * row_bytes);
        k.line(format!("ld.shared.f32 {qv}, [{own}+{q_at}];"));
        k.line(format!("ld.shared.f32 {kv}, [{own}+{k_at}];"));
        k.line(format!("mul.rn.f32 {qv}, {qv}, {sq};"));
        k.line(format!("mul.rn.f32 {qv}, {qv}, {scale};"));
        k.line(format!("mul.rn.f32 {kv}, {kv}, {sk};"));
        k.line(format!("st.shared.f32 [{own}+{q_at}], {qv};"));
        k.line(format!("st.shared.f32 [{own}+{k_at}], {kv};"));
    }
    k.label("norms_done")?;
    k.line("bar.sync 0;");
    // the state's chain, token after token: decay and read, then update and read-out. The update and read-out
    // of token c run beside the decay and read of token c + 1, each row's operations in their order and each sum
    // over the rows ascending, so the two sums are independent chains.
    let (decay, bs, vv, read, corr, o, term) = (
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
    );
    let (tb, tb_next, tok_own) = (rd(&mut k), rd(&mut k), rd(&mut k));
    let quad = |b: &mut KernelBuilder| [f(b), f(b), f(b), f(b)];
    let ld4 = |b: &mut KernelBuilder, regs: [Reg; 4], at: Reg, offset: u32| {
        b.line(format!(
            "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{at}+{offset}];",
            regs[0], regs[1], regs[2], regs[3]
        ));
    };
    // token c's coefficients and value (`tb` its shared rows, `tok_own` this thread's element of them)
    let token = |b: &mut KernelBuilder, rows: Reg| {
        b.line(format!("shl.b32 {tmp}, {c}, 2;"));
        b.line(format!("cvt.u64.u32 {ad}, {tmp};"));
        b.line(format!("add.u64 {ad}, {sbase}, {ad};"));
        b.line(format!("ld.shared.f32 {decay}, [{ad}+{decay_at}];"));
        b.line(format!("ld.shared.f32 {bs}, [{ad}+{beta_at}];"));
        b.line(format!("mul.lo.u32 {tmp}, {c}, {row_bytes};"));
        b.line(format!("cvt.u64.u32 {ad}, {tmp};"));
        b.line(format!("add.u64 {rows}, {sbase}, {ad};"));
        b.line(format!("add.u64 {tok_own}, {own}, {ad};"));
        b.line(format!("ld.shared.f32 {vv}, [{tok_own}+{o_at}];"));
    };
    k.line(format!("mov.u32 {c}, 0;"));
    token(&mut k, tb_next);
    k.line(format!("mov.b32 {read}, 0f00000000;"));
    for (q4, cells4) in cells.chunks(4).enumerate() {
        let kq = quad(&mut k);
        ld4(&mut k, kq, tb_next, kn_at + q4 as u32 * 16);
        for (s, kreg) in cells4.iter().zip(kq) {
            k.line(format!("mul.rn.f32 {s}, {s}, {decay};"));
            k.line(format!("mul.rn.f32 {term}, {s}, {kreg};"));
            k.line(format!("add.rn.f32 {read}, {read}, {term};"));
        }
    }
    k.label("chain_loop")?;
    k.line(format!("sub.rn.f32 {corr}, {vv}, {read};"));
    k.line(format!("mul.rn.f32 {corr}, {bs}, {corr};"));
    k.line(format!("mov.b64 {tb}, {tb_next};"));
    k.line(format!("add.u64 {ad}, {tok_own}, {o_at};"));
    k.line(format!("add.u32 {c}, {c}, 1;"));
    k.line(format!("setp.ge.u32 {skip}, {c}, {n};"));
    k.line(format!("@{skip} bra chain_last;"));
    let o_dst = rd(&mut k);
    k.line(format!("mov.b64 {o_dst}, {ad};"));
    token(&mut k, tb_next);
    k.line(format!("mov.b32 {o}, 0f00000000;"));
    k.line(format!("mov.b32 {read}, 0f00000000;"));
    let term2 = f(&mut k);
    for (q4, cells4) in cells.chunks(4).enumerate() {
        let (kq, qq, kn) = (quad(&mut k), quad(&mut k), quad(&mut k));
        let at = q4 as u32 * 16;
        ld4(&mut k, kq, tb, kn_at + at);
        ld4(&mut k, qq, tb, qn_at + at);
        ld4(&mut k, kn, tb_next, kn_at + at);
        for (((s, kreg), qreg), knext) in cells4.iter().zip(kq).zip(qq).zip(kn) {
            k.line(format!("mul.rn.f32 {term}, {kreg}, {corr};"));
            k.line(format!("add.rn.f32 {s}, {s}, {term};"));
            k.line(format!("mul.rn.f32 {term}, {s}, {qreg};"));
            k.line(format!("add.rn.f32 {o}, {o}, {term};"));
            // the state a one-token kernel would have stored (and the next token loads)
            emit_state_round(&mut k, format, *s);
            k.line(format!("mul.rn.f32 {s}, {s}, {decay};"));
            k.line(format!("mul.rn.f32 {term2}, {s}, {knext};"));
            k.line(format!("add.rn.f32 {read}, {read}, {term2};"));
        }
    }
    k.line(format!("st.shared.f32 [{o_dst}], {o};"));
    k.line("bra chain_loop;");
    k.label("chain_last")?;
    k.line(format!("mov.b32 {o}, 0f00000000;"));
    for (q4, cells4) in cells.chunks(4).enumerate() {
        let (kq, qq) = (quad(&mut k), quad(&mut k));
        ld4(&mut k, kq, tb, kn_at + q4 as u32 * 16);
        ld4(&mut k, qq, tb, qn_at + q4 as u32 * 16);
        for ((s, kreg), qreg) in cells4.iter().zip(kq).zip(qq) {
            k.line(format!("mul.rn.f32 {term}, {kreg}, {corr};"));
            k.line(format!("add.rn.f32 {s}, {s}, {term};"));
            k.line(format!("mul.rn.f32 {term}, {s}, {qreg};"));
            k.line(format!("add.rn.f32 {o}, {o}, {term};"));
            // a later chunk of the seat starts from the state as a one-token kernel would have stored it
            emit_state_round(&mut k, format, *s);
        }
    }
    k.line(format!("st.shared.f32 [{ad}], {o};"));
    // the squares of every token's outputs, summed per warp (each thread reads back its own outputs)
    for t in 0..chunk {
        if t > 0 && t.is_multiple_of(DELTA_GROUP) {
            k.line(format!("setp.le.u32 {skip}, {n}, {t};"));
            k.line(format!("@{skip} bra squares_done;"));
        }
        let (ov, sq) = (f(&mut k), f(&mut k));
        k.line(format!(
            "ld.shared.f32 {ov}, [{own}+{}];",
            o_at + t * row_bytes
        ));
        k.line(format!("mul.rn.f32 {sq}, {ov}, {ov};"));
        warp_partial(&mut k, sq, wslot, partial_at(2, t), leader);
    }
    k.label("squares_done")?;
    k.line("bar.sync 0;");
    // RMS norm of the head output (token j's divisor by thread j), gain, SiLU output gate; z / out element
    // (row * value_heads + head) * width + j
    k.line(format!("setp.ge.u32 {skip}, {j}, {n};"));
    k.line(format!("@{skip} bra rms_done;"));
    let total_o = warp_total(&mut k, tslot, partial_at(2, 0), warps);
    let (wf, inv) = (f(&mut k), f(&mut k));
    k.line(format!("mov.b32 {wf}, 0f{:08X};", (width as f32).to_bits()));
    k.line(format!("div.rn.f32 {inv}, {total_o}, {wf};"));
    k.line(format!("add.rn.f32 {inv}, {inv}, {eps};"));
    k.line(format!("sqrt.rn.f32 {inv}, {inv};"));
    k.line(format!("div.rn.f32 {inv}, 0f3F800000, {inv};"));
    k.line(format!("st.shared.f32 [{own}+{inv_at}], {inv};"));
    k.label("rms_done")?;
    k.line("bar.sync 0;");
    let load_z = |k: &mut KernelBuilder, t: u32| {
        let (live, zv) = (k.reg(RegClass::Pred), k.reg(RegClass::F32));
        k.line(format!("setp.gt.u32 {live}, {n}, {t};"));
        k.line(format!("add.u32 {idx}, {row0}, {t};"));
        k.line(format!("mad.lo.u32 {idx}, {idx}, {vh}, {head};"));
        k.line(format!("mad.lo.u32 {idx}, {idx}, {width}, {j};"));
        k.line(format!("mov.b32 {zv}, 0f00000000;"));
        k.line(format!("mad.wide.u32 {wide}, {idx}, 4, {z};"));
        k.line(format!("@{live} ld.global.f32 {zv}, [{wide}];"));
        (live, zv)
    };
    let mut ahead: Vec<_> = (0..DELTA_GROUP).map(|t| load_z(&mut k, t)).collect();
    for group in (0..chunk).step_by(DELTA_GROUP as usize) {
        if group > 0 {
            k.line(format!("setp.le.u32 {skip}, {n}, {group};"));
            k.line(format!("@{skip} bra outputs_done;"));
        }
        let gates = std::mem::take(&mut ahead);
        if group + DELTA_GROUP < chunk {
            ahead = (group + DELTA_GROUP..group + 2 * DELTA_GROUP)
                .map(|t| load_z(&mut k, t))
                .collect();
        }
        for (t, (live, zv)) in (group..).zip(gates) {
            let (inv, ov, x) = (f(&mut k), f(&mut k), f(&mut k));
            k.line(format!(
                "ld.shared.f32 {inv}, [{sbase}+{}];",
                inv_at + t * 4
            ));
            k.line(format!(
                "ld.shared.f32 {ov}, [{own}+{}];",
                o_at + t * row_bytes
            ));
            k.line(format!("mul.rn.f32 {ov}, {ov}, {inv};"));
            k.line(format!("mul.rn.f32 {ov}, {ov}, {gain};"));
            k.line(format!("neg.f32 {x}, {zv};"));
            let ez = emit_exp(&mut k, x);
            k.line(format!("add.rn.f32 {ez}, {ez}, 0f3F800000;"));
            k.line(format!("div.rn.f32 {ez}, 0f3F800000, {ez};"));
            emit_gate_value(&mut k, gate, x, zv, ez);
            k.line(format!("mul.rn.f32 {ov}, {ov}, {x};"));
            k.line(format!("add.u32 {idx}, {row0}, {t};"));
            k.line(format!("mad.lo.u32 {idx}, {idx}, {vh}, {head};"));
            k.line(format!("mad.lo.u32 {idx}, {idx}, {width}, {j};"));
            k.line(format!("mad.wide.u32 {wide}, {idx}, 4, {out};"));
            k.line(format!("@{live} st.global.f32 [{wide}], {ov};"));
        }
    }
    k.label("outputs_done")?;
    // every thread is done with the shared scratch before the next chunk reuses it
    k.line("bar.sync 0;");
    k.line(format!("add.u32 {base}, {base}, {chunk};"));
    k.line(format!("setp.lt.u32 {more}, {base}, {tokens};"));
    k.line(format!("@{more} bra chunk_loop;"));
    for (i, s) in cells.iter().enumerate() {
        emit_state_store(
            &mut k,
            format,
            *s,
            &format!("{sp}+{}", i as u32 * width * format.bytes()),
        );
    }
    k.line("ret;");
    k.finish()
}

/// Builds `delta_prepare_f32`, the first of the three kernels that run [`delta_rule_f32`] over the rows of a prompt
/// chunk: the parts of the recurrence that do not depend on the state, in place and in parallel over rows.
///
/// A block of `width` threads is one (row, part): part `p < key_heads` replaces the query and key of key head `p`
/// in `conv_out` by their L2-normalised values (divisor clamped below by `eps`, the query also scaled by `scale`);
/// part `key_heads` replaces, for each value head, `alpha` by the decay and `beta` by its sigmoid. Grid
/// [`delta_prepare_launch_config`]. The arithmetic is the one-token kernel's operation for operation.
///
/// # Errors
/// [`EmitError::BadOperand`] for an unsupported width, or a builder error.
pub fn delta_prepare_f32(target: Target, width: u32) -> Result<PtxKernel, EmitError> {
    check_chunk_width(width)?;
    let warps = width / 32;
    let mut k = KernelBuilder::new(target, &format!("delta_prepare_f32_w{width}"))?;
    k.exact_block([width, 1, 1])?;
    k.shared(2 * warps * 4, 0);
    for name in ["conv_out", "alpha", "beta", "dt_bias", "a"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["value_heads", "key_heads", "coef_stride"] {
        k.param(name, ArgKind::U32)?;
    }
    for name in ["eps", "scale"] {
        k.param(name, ArgKind::F32)?;
    }
    let (conv_out, alpha, beta, dt_bias, a_in) = (
        k.ld_param("conv_out")?,
        k.ld_param("alpha")?,
        k.ld_param("beta")?,
        k.ld_param("dt_bias")?,
        k.ld_param("a")?,
    );
    let (vh, kh, coef_stride) = (
        k.ld_param("value_heads")?,
        k.ld_param("key_heads")?,
        k.ld_param("coef_stride")?,
    );
    let (eps, scale) = (k.ld_param("eps")?, k.ld_param("scale")?);
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let rd = |b: &mut KernelBuilder| b.reg(RegClass::B64);
    let f = |b: &mut KernelBuilder| b.reg(RegClass::F32);
    let p = |b: &mut KernelBuilder| b.reg(RegClass::Pred);
    let (j, lane, wid, row, part, channels, idx, tmp) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (ad, sbase, wslot) = (rd(&mut k), rd(&mut k), rd(&mut k));
    let (leader, is_gate, idle) = (p(&mut k), p(&mut k), p(&mut k));
    k.line(format!("mov.u32 {j}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {j}, 31;"));
    k.line(format!("shr.u32 {wid}, {j}, 5;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mov.u32 {part}, %ctaid.y;"));
    k.line(format!("setp.eq.u32 {is_gate}, {part}, {kh};"));
    k.line(format!("@{is_gate} bra gates;"));
    // the query and key of key head `part`
    k.line(format!("shl.b32 {channels}, {kh}, 1;"));
    k.line(format!("add.u32 {channels}, {channels}, {vh};"));
    k.line(format!("mul.lo.u32 {channels}, {channels}, {width};"));
    k.line(format!("mad.lo.u32 {idx}, {row}, {channels}, {j};"));
    k.line(format!("mad.lo.u32 {idx}, {part}, {width}, {idx};"));
    k.line(format!("mov.u64 {sbase}, smem;"));
    k.line(format!("shl.b32 {tmp}, {wid}, 2;"));
    k.line(format!("cvt.u64.u32 {ad}, {tmp};"));
    k.line(format!("add.u64 {wslot}, {sbase}, {ad};"));
    k.line(format!("setp.eq.u32 {leader}, {lane}, 0;"));
    let (qv, kv, term) = (f(&mut k), f(&mut k), f(&mut k));
    let (qp, kp) = (rd(&mut k), rd(&mut k));
    k.line(format!("mad.wide.u32 {qp}, {idx}, 4, {conv_out};"));
    k.line(format!("mul.lo.u32 {tmp}, {kh}, {};", width * 4));
    k.line(format!("cvt.u64.u32 {ad}, {tmp};"));
    k.line(format!("add.u64 {kp}, {qp}, {ad};"));
    k.line(format!("ld.global.f32 {qv}, [{qp}];"));
    k.line(format!("ld.global.f32 {kv}, [{kp}];"));
    k.line(format!("mul.rn.f32 {term}, {qv}, {qv};"));
    warp_partial(&mut k, term, wslot, 0, leader);
    k.line(format!("mul.rn.f32 {term}, {kv}, {kv};"));
    warp_partial(&mut k, term, wslot, warps * 4, leader);
    k.line("bar.sync 0;");
    let total_q = warp_total(&mut k, sbase, 0, warps);
    let total_k = warp_total(&mut k, sbase, warps * 4, warps);
    let (sq, sk) = (f(&mut k), f(&mut k));
    for (total, dst) in [(total_q, sq), (total_k, sk)] {
        k.line(format!("sqrt.rn.f32 {dst}, {total};"));
        k.line(format!("max.f32 {dst}, {dst}, {eps};"));
        k.line(format!("div.rn.f32 {dst}, 0f3F800000, {dst};"));
    }
    k.line(format!("mul.rn.f32 {qv}, {qv}, {sq};"));
    k.line(format!("mul.rn.f32 {qv}, {qv}, {scale};"));
    k.line(format!("mul.rn.f32 {kv}, {kv}, {sk};"));
    k.line(format!("st.global.f32 [{qp}], {qv};"));
    k.line(format!("st.global.f32 [{kp}], {kv};"));
    k.line("ret;");
    // the decay and the sigmoid of beta of value head `j`
    k.label("gates")?;
    k.line(format!("setp.ge.u32 {idle}, {j}, {vh};"));
    k.line(format!("@{idle} ret;"));
    let (al, be, x, sp_v, g, decay, bs, dtb, aa) = (
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
    );
    let (ap, bp) = (rd(&mut k), rd(&mut k));
    k.line(format!("mad.wide.u32 {ad}, {j}, 4, {dt_bias};"));
    k.line(format!("ld.global.f32 {dtb}, [{ad}];"));
    k.line(format!("mad.wide.u32 {ad}, {j}, 4, {a_in};"));
    k.line(format!("ld.global.f32 {aa}, [{ad}];"));
    k.line(format!("mad.lo.u32 {idx}, {row}, {coef_stride}, {j};"));
    k.line(format!("mad.wide.u32 {ap}, {idx}, 4, {alpha};"));
    k.line(format!("mad.wide.u32 {bp}, {idx}, 4, {beta};"));
    k.line(format!("ld.global.f32 {al}, [{ap}];"));
    k.line(format!("ld.global.f32 {be}, [{bp}];"));
    k.line(format!("add.rn.f32 {x}, {al}, {dtb};"));
    let ex = emit_exp(&mut k, x);
    k.line(format!("add.rn.f32 {ex}, {ex}, 0f3F800000;"));
    let lnv = emit_ln(&mut k, ex);
    let big = p(&mut k);
    k.line(format!("setp.gt.f32 {big}, {x}, 0f41A00000;"));
    k.line(format!("selp.f32 {sp_v}, {x}, {lnv}, {big};"));
    k.line(format!("mul.rn.f32 {g}, {sp_v}, {aa};"));
    let dc = emit_exp(&mut k, g);
    k.line(format!("mov.b32 {decay}, {dc};"));
    k.line(format!("neg.f32 {x}, {be};"));
    let eb = emit_exp(&mut k, x);
    k.line(format!("add.rn.f32 {eb}, {eb}, 0f3F800000;"));
    k.line(format!("div.rn.f32 {bs}, 0f3F800000, {eb};"));
    k.line(format!("st.global.f32 [{ap}], {decay};"));
    k.line(format!("st.global.f32 [{bp}], {bs};"));
    k.line("ret;");
    k.finish()
}

/// Columns of the state one block of [`delta_rule_chain_f32`] runs.
const CHAIN_COLUMNS: u32 = 64;

/// The state width [`delta_rule_chain_f32`] is written for.
const CHAIN_WIDTH: u32 = 128;

const ROW_BYTES: u32 = CHAIN_WIDTH * 4;
const COLUMN_BYTES: u32 = CHAIN_COLUMNS * 4;
const QN_AT: u32 = 0;
const KN_AT: u32 = QN_AT + DELTA_CHUNK * ROW_BYTES;
const V_AT: u32 = KN_AT + (DELTA_CHUNK + 1) * ROW_BYTES;
const O_AT: u32 = V_AT + DELTA_CHUNK * COLUMN_BYTES;
const DECAY_AT: u32 = O_AT + DELTA_CHUNK * COLUMN_BYTES;
const BETA_AT: u32 = DECAY_AT + (DELTA_CHUNK + 1) * 4;
const CORR_AT: u32 = BETA_AT + (DELTA_CHUNK + 1) * 4;
const OA_AT: u32 = CORR_AT + COLUMN_BYTES;
const RA_AT: u32 = OA_AT + COLUMN_BYTES;
const CHAIN_SHARED: u32 = RA_AT + COLUMN_BYTES;

/// Builds `delta_rule_chain_f32`, the state's chain of [`delta_rule_f32`] for prompt chunks (a seat of several
/// tokens), over rows [`delta_prepare_f32`] has prepared: the same bits as the one-token kernel for a state width of
/// 128, in the grid of [`delta_chain_launch_config`].
///
/// A block of 128 threads runs 64 columns of one head's state. Warps 0 and 1 hold the upper 64 rows of those columns
/// in registers (one column a thread) and warps 2 and 3 the lower 64, so each warp's loop is half as long as a whole
/// column's and stays in the instruction cache. A token's read-out and output sums run over the rows ascending, the
/// lower warp continuing the upper warp's partial sums, and the correction the first sum gives goes back up through
/// shared memory, a named barrier a direction for each pair of warps; every operation is the one-token kernel's, on
/// the same operands in the same order. Tokens go in chunks of 16: their prepared queries, keys, values and
/// coefficients (and the first token of the next chunk's key and decay, so the chain runs on across the boundary) are
/// staged in shared memory, and the head's raw outputs go to `out` (to be finished by [`delta_finish_f32`]).
///
/// # Errors
/// [`EmitError::BadOperand`] for a state width other than 128, or a builder error.
pub fn delta_rule_chain_f32(target: Target, width: u32) -> Result<PtxKernel, EmitError> {
    delta_rule_chain_f32_in(target, width, StateFormat::F32)
}

/// [`delta_rule_chain_f32`] over a state stored in `format`: the column is rounded to the format after every token,
/// as the one-token kernel stores it, so the chunk's bits still do not depend on how tokens are cut into launches.
///
/// # Errors
/// As [`delta_rule_chain_f32`].
pub fn delta_rule_chain_f32_in(
    target: Target,
    width: u32,
    format: StateFormat,
) -> Result<PtxKernel, EmitError> {
    if width != CHAIN_WIDTH {
        return Err(EmitError::BadOperand("the chain's state width is 128"));
    }
    let rows = width / 2;
    let mut k = KernelBuilder::new(
        target,
        &format!("delta_rule_chain_f32_w{width}{}", format.suffix()),
    )?;
    k.exact_block([2 * CHAIN_COLUMNS, 1, 1])?;
    k.shared(CHAIN_SHARED, 0);
    for name in ["conv_out", "alpha", "beta", "state", "slots", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["value_heads", "key_heads", "tokens", "coef_stride"] {
        k.param(name, ArgKind::U32)?;
    }
    let (conv_out, alpha, beta, state, slots, out) = (
        k.ld_param("conv_out")?,
        k.ld_param("alpha")?,
        k.ld_param("beta")?,
        k.ld_param("state")?,
        k.ld_param("slots")?,
        k.ld_param("out")?,
    );
    let (vh, kh, tokens, coef_stride) = (
        k.ld_param("value_heads")?,
        k.ld_param("key_heads")?,
        k.ld_param("tokens")?,
        k.ld_param("coef_stride")?,
    );
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let rd = |b: &mut KernelBuilder| b.reg(RegClass::B64);
    let f = |b: &mut KernelBuilder| b.reg(RegClass::F32);
    let p = |b: &mut KernelBuilder| b.reg(RegClass::Pred);
    let (tid, colw, wid, head, seat, zb, key_head, key_span, channels, col) = (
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
    let (q_off, k_off, v_off, slot, idx, tmp, corr_id, ready_id) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (ad, sbase, elem, own, sp, wide) = (
        rd(&mut k),
        rd(&mut k),
        rd(&mut k),
        rd(&mut k),
        rd(&mut k),
        rd(&mut k),
    );
    let lower = p(&mut k);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {colw}, {tid}, {};", CHAIN_COLUMNS - 1));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("setp.ge.u32 {lower}, {tid}, {CHAIN_COLUMNS};"));
    k.line(format!("mov.u32 {head}, %ctaid.x;"));
    k.line(format!("mov.u32 {seat}, %ctaid.y;"));
    k.line(format!("mov.u32 {zb}, %ctaid.z;"));
    k.line(format!("rem.u32 {key_head}, {head}, {kh};"));
    k.line(format!("mul.lo.u32 {key_span}, {kh}, {width};"));
    k.line(format!("shl.b32 {channels}, {key_span}, 1;"));
    k.line(format!("mad.lo.u32 {channels}, {vh}, {width}, {channels};"));
    k.line(format!("mad.lo.u32 {col}, {zb}, {CHAIN_COLUMNS}, {colw};"));
    // the offsets within a row of `conv_out`: this thread's element of the query and key (thread t takes element t of
    // the row), and the value of its column
    k.line(format!("mad.lo.u32 {q_off}, {key_head}, {width}, {tid};"));
    k.line(format!("add.u32 {k_off}, {q_off}, {key_span};"));
    k.line(format!("shl.b32 {tmp}, {key_span}, 1;"));
    k.line(format!("mad.lo.u32 {v_off}, {head}, {width}, {tmp};"));
    k.line(format!("add.u32 {v_off}, {v_off}, {col};"));
    // the named barriers of this warp's pair: warp w and w + 2 share barriers 1 + 2 (w mod 2) and 2 + 2 (w mod 2)
    k.line(format!("and.b32 {corr_id}, {wid}, 1;"));
    k.line(format!("shl.b32 {corr_id}, {corr_id}, 1;"));
    k.line(format!("add.u32 {ready_id}, {corr_id}, 2;"));
    k.line(format!("add.u32 {corr_id}, {corr_id}, 1;"));
    k.line(format!("mov.u64 {sbase}, smem;"));
    k.line(format!("shl.b32 {tmp}, {tid}, 2;"));
    k.line(format!("cvt.u64.u32 {ad}, {tmp};"));
    k.line(format!("add.u64 {elem}, {sbase}, {ad};"));
    k.line(format!("shl.b32 {tmp}, {colw}, 2;"));
    k.line(format!("cvt.u64.u32 {ad}, {tmp};"));
    k.line(format!("add.u64 {own}, {sbase}, {ad};"));
    // state column of this thread: state + ((slot * vh + head) * width * width + col) * bytes
    k.line(format!("mad.wide.u32 {ad}, {seat}, 4, {slots};"));
    k.line(format!("ld.global.u32 {slot}, [{ad}];"));
    k.line(format!("mad.lo.u32 {idx}, {slot}, {vh}, {head};"));
    k.line(format!("mul.wide.u32 {sp}, {idx}, {};", width * width));
    k.line(format!("cvt.u64.u32 {ad}, {col};"));
    k.line(format!("add.u64 {sp}, {sp}, {ad};"));
    k.line(format!("shl.b64 {sp}, {sp}, {};", format.shift()));
    k.line(format!("add.u64 {sp}, {sp}, {state};"));
    k.line(format!("@{lower} bra role_lower;"));
    for is_lower in [false, true] {
        let side = if is_lower { "lower" } else { "upper" };
        if is_lower {
            k.label("role_lower")?;
        }
        let (base, n, row0, rem, cc, nloop) = (
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
        );
        let (tb, tbn, dptr, oadd) = (rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k));
        let (last, more_tokens, skip, notfirst) = (p(&mut k), p(&mut k), p(&mut k), p(&mut k));
        let (decay, bs, vv, read, corr, o, term, term2) = (
            f(&mut k),
            f(&mut k),
            f(&mut k),
            f(&mut k),
            f(&mut k),
            f(&mut k),
            f(&mut k),
            f(&mut k),
        );
        let cells: Vec<Reg> = (0..rows).map(|_| f(&mut k)).collect();
        let row_start = if is_lower { rows } else { 0 };
        let half_at = row_start * 4;
        for (i, s) in cells.iter().enumerate() {
            emit_state_load(
                &mut k,
                format,
                *s,
                &format!("{sp}+{}", (row_start + i as u32) * width * format.bytes()),
            );
        }
        let quad = |b: &mut KernelBuilder| [f(b), f(b), f(b), f(b)];
        let ld4 = |b: &mut KernelBuilder, regs: [Reg; 4], at: Reg, offset: u32| {
            b.line(format!(
                "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{at}+{offset}];",
                regs[0], regs[1], regs[2], regs[3]
            ));
        };
        // token `cc`'s rows (`tb`), the next token's (`tbn`) and its coefficients (`dptr`)
        let point = |b: &mut KernelBuilder| {
            b.line(format!("mul.lo.u32 {tmp}, {cc}, {ROW_BYTES};"));
            b.line(format!("cvt.u64.u32 {ad}, {tmp};"));
            b.line(format!("add.u64 {tb}, {sbase}, {ad};"));
            b.line(format!("add.u64 {tbn}, {tb}, {ROW_BYTES};"));
            b.line(format!("shl.b32 {tmp}, {cc}, 2;"));
            b.line(format!("cvt.u64.u32 {ad}, {tmp};"));
            b.line(format!("add.u64 {dptr}, {sbase}, {ad};"));
        };
        // the correction of the token: the lower warp's from the sum, passed up
        let send_corr = |b: &mut KernelBuilder| {
            b.line(format!("sub.rn.f32 {corr}, {vv}, {read};"));
            b.line(format!("mul.rn.f32 {corr}, {bs}, {corr};"));
            b.line(format!("st.shared.f32 [{own}+{CORR_AT}], {corr};"));
            b.line(format!("bar.arrive {corr_id}, 64;"));
        };
        k.line(format!("mov.u32 {base}, 0;"));
        k.label(&format!("chunk_{side}"))?;
        k.line(format!("sub.u32 {rem}, {tokens}, {base};"));
        k.line(format!("min.u32 {n}, {rem}, {DELTA_CHUNK};"));
        k.line(format!("setp.le.u32 {last}, {rem}, {DELTA_CHUNK};"));
        k.line(format!("setp.gt.u32 {more_tokens}, {rem}, {DELTA_CHUNK};"));
        k.line(format!("mad.lo.u32 {row0}, {seat}, {tokens}, {base};"));
        // stage the chunk and the first token of the next one: every load is issued before the first store
        let mut staged = Vec::new();
        for t in 0..=DELTA_CHUNK {
            let live = p(&mut k);
            if t < DELTA_CHUNK {
                k.line(format!("setp.gt.u32 {live}, {n}, {t};"));
            } else {
                k.line(format!("mov.pred {live}, {more_tokens};"));
            }
            k.line(format!("add.u32 {idx}, {row0}, {t};"));
            k.line(format!("mul.lo.u32 {idx}, {idx}, {channels};"));
            let mut kinds = vec![(KN_AT + t * ROW_BYTES, k_off, elem)];
            if t < DELTA_CHUNK {
                kinds.push((QN_AT + t * ROW_BYTES, q_off, elem));
                if is_lower {
                    kinds.push((V_AT + t * COLUMN_BYTES, v_off, own));
                }
            }
            for (at, off, dst) in kinds {
                let value = f(&mut k);
                k.line(format!("mov.b32 {value}, 0f00000000;"));
                k.line(format!("add.u32 {tmp}, {idx}, {off};"));
                k.line(format!("mad.wide.u32 {wide}, {tmp}, 4, {conv_out};"));
                k.line(format!("@{live} ld.global.f32 {value}, [{wide}];"));
                staged.push((value, at, dst));
            }
        }
        let coefficients = if is_lower {
            None
        } else {
            let (decay_v, beta_v) = (f(&mut k), f(&mut k));
            let (live, lt_n, is_last_slot, tail) = (p(&mut k), p(&mut k), p(&mut k), p(&mut k));
            k.line(format!("setp.lt.u32 {lt_n}, {tid}, {n};"));
            k.line(format!("setp.eq.u32 {is_last_slot}, {tid}, {DELTA_CHUNK};"));
            k.line(format!("and.pred {tail}, {is_last_slot}, {more_tokens};"));
            k.line(format!("or.pred {live}, {lt_n}, {tail};"));
            k.line(format!("mov.b32 {decay_v}, 0f00000000;"));
            k.line(format!("mov.b32 {beta_v}, 0f00000000;"));
            k.line(format!("add.u32 {idx}, {row0}, {tid};"));
            k.line(format!("mad.lo.u32 {idx}, {idx}, {coef_stride}, {head};"));
            k.line(format!("mad.wide.u32 {wide}, {idx}, 4, {alpha};"));
            k.line(format!("@{live} ld.global.f32 {decay_v}, [{wide}];"));
            k.line(format!("mad.wide.u32 {wide}, {idx}, 4, {beta};"));
            k.line(format!("@{live} ld.global.f32 {beta_v}, [{wide}];"));
            Some((decay_v, beta_v))
        };
        for (value, at, dst) in staged {
            k.line(format!("st.shared.f32 [{dst}+{at}], {value};"));
        }
        if let Some((decay_v, beta_v)) = coefficients {
            let skip_coef = p(&mut k);
            k.line(format!("setp.gt.u32 {skip_coef}, {tid}, {DELTA_CHUNK};"));
            k.line(format!("@{skip_coef} bra coef_done_{side};"));
            k.line(format!("st.shared.f32 [{elem}+{DECAY_AT}], {decay_v};"));
            k.line(format!("st.shared.f32 [{elem}+{BETA_AT}], {beta_v};"));
            k.label(&format!("coef_done_{side}"))?;
        }
        k.line("bar.sync 0;");
        // the first token's decay and read-out
        k.line(format!("setp.ne.u32 {notfirst}, {base}, 0;"));
        k.line(format!("@{notfirst} bra started_{side};"));
        k.line(format!("mov.u32 {cc}, 0;"));
        k.line(format!("ld.shared.f32 {decay}, [{sbase}+{DECAY_AT}];"));
        k.line(format!("mov.b32 {read}, 0f00000000;"));
        let terms: Vec<Reg> = if is_lower {
            (0..rows).map(|_| f(&mut k)).collect()
        } else {
            Vec::new()
        };
        for (q4, cells4) in cells.chunks(4).enumerate() {
            let kq = quad(&mut k);
            ld4(&mut k, kq, sbase, KN_AT + half_at + q4 as u32 * 16);
            for (i, (s, kreg)) in cells4.iter().zip(kq).enumerate() {
                k.line(format!("mul.rn.f32 {s}, {s}, {decay};"));
                if is_lower {
                    k.line(format!("mul.rn.f32 {}, {s}, {kreg};", terms[q4 * 4 + i]));
                } else {
                    k.line(format!("mul.rn.f32 {term}, {s}, {kreg};"));
                    k.line(format!("add.rn.f32 {read}, {read}, {term};"));
                }
            }
        }
        if is_lower {
            k.line(format!("bar.sync {ready_id}, 64;"));
            k.line(format!("ld.shared.f32 {read}, [{own}+{RA_AT}];"));
            for t in &terms {
                k.line(format!("add.rn.f32 {read}, {read}, {t};"));
            }
        } else {
            k.line(format!("st.shared.f32 [{own}+{RA_AT}], {read};"));
            k.line(format!("bar.arrive {ready_id}, 64;"));
        }
        k.label(&format!("started_{side}"))?;
        k.line(format!("mov.u32 {cc}, 0;"));
        k.line(format!("sub.u32 {nloop}, {n}, 1;"));
        k.line(format!("@!{last} add.u32 {nloop}, {n}, 0;"));
        k.label(&format!("token_{side}"))?;
        k.line(format!("setp.ge.u32 {skip}, {cc}, {nloop};"));
        k.line(format!("@{skip} bra tokens_done_{side};"));
        point(&mut k);
        k.line(format!("ld.shared.f32 {decay}, [{dptr}+{}];", DECAY_AT + 4));
        if is_lower {
            k.line(format!("shl.b32 {tmp}, {cc}, 8;"));
            k.line(format!("cvt.u64.u32 {ad}, {tmp};"));
            k.line(format!("add.u64 {oadd}, {own}, {ad};"));
            k.line(format!("ld.shared.f32 {vv}, [{oadd}+{V_AT}];"));
            k.line(format!("ld.shared.f32 {bs}, [{dptr}+{BETA_AT}];"));
            send_corr(&mut k);
            let (ots, rts): (Vec<Reg>, Vec<Reg>) = (
                (0..rows).map(|_| f(&mut k)).collect(),
                (0..rows).map(|_| f(&mut k)).collect(),
            );
            for (q4, cells4) in cells.chunks(4).enumerate() {
                let (kq, qq, kn) = (quad(&mut k), quad(&mut k), quad(&mut k));
                let at = half_at + q4 as u32 * 16;
                ld4(&mut k, kq, tb, KN_AT + at);
                ld4(&mut k, qq, tb, QN_AT + at);
                ld4(&mut k, kn, tbn, KN_AT + at);
                for (i, (((s, kreg), qreg), knext)) in
                    cells4.iter().zip(kq).zip(qq).zip(kn).enumerate()
                {
                    let row = q4 * 4 + i;
                    k.line(format!("mul.rn.f32 {term}, {kreg}, {corr};"));
                    k.line(format!("add.rn.f32 {s}, {s}, {term};"));
                    k.line(format!("mul.rn.f32 {}, {s}, {qreg};", ots[row]));
                    emit_state_round(&mut k, format, *s);
                    k.line(format!("mul.rn.f32 {s}, {s}, {decay};"));
                    k.line(format!("mul.rn.f32 {}, {s}, {knext};", rts[row]));
                }
            }
            k.line(format!("bar.sync {ready_id}, 64;"));
            k.line(format!("ld.shared.f32 {o}, [{own}+{OA_AT}];"));
            k.line(format!("ld.shared.f32 {read}, [{own}+{RA_AT}];"));
            for (ot, rt) in ots.iter().zip(&rts) {
                k.line(format!("add.rn.f32 {o}, {o}, {ot};"));
                k.line(format!("add.rn.f32 {read}, {read}, {rt};"));
            }
            k.line(format!("st.shared.f32 [{oadd}+{O_AT}], {o};"));
        } else {
            k.line(format!("bar.sync {corr_id}, 64;"));
            k.line(format!("ld.shared.f32 {corr}, [{own}+{CORR_AT}];"));
            k.line(format!("mov.b32 {o}, 0f00000000;"));
            k.line(format!("mov.b32 {read}, 0f00000000;"));
            for (q4, cells4) in cells.chunks(4).enumerate() {
                let (kq, qq, kn) = (quad(&mut k), quad(&mut k), quad(&mut k));
                let at = half_at + q4 as u32 * 16;
                ld4(&mut k, kq, tb, KN_AT + at);
                ld4(&mut k, qq, tb, QN_AT + at);
                ld4(&mut k, kn, tbn, KN_AT + at);
                for (((s, kreg), qreg), knext) in cells4.iter().zip(kq).zip(qq).zip(kn) {
                    k.line(format!("mul.rn.f32 {term}, {kreg}, {corr};"));
                    k.line(format!("add.rn.f32 {s}, {s}, {term};"));
                    k.line(format!("mul.rn.f32 {term}, {s}, {qreg};"));
                    k.line(format!("add.rn.f32 {o}, {o}, {term};"));
                    emit_state_round(&mut k, format, *s);
                    k.line(format!("mul.rn.f32 {s}, {s}, {decay};"));
                    k.line(format!("mul.rn.f32 {term2}, {s}, {knext};"));
                    k.line(format!("add.rn.f32 {read}, {read}, {term2};"));
                }
            }
            k.line(format!("st.shared.f32 [{own}+{OA_AT}], {o};"));
            k.line(format!("st.shared.f32 [{own}+{RA_AT}], {read};"));
            k.line(format!("bar.arrive {ready_id}, 64;"));
        }
        k.line(format!("add.u32 {cc}, {cc}, 1;"));
        k.line(format!("bra token_{side};"));
        k.label(&format!("tokens_done_{side}"))?;
        // the last token of the seat: update and read-out only
        k.line(format!("@!{last} bra written_{side};"));
        point(&mut k);
        if is_lower {
            k.line(format!("shl.b32 {tmp}, {cc}, 8;"));
            k.line(format!("cvt.u64.u32 {ad}, {tmp};"));
            k.line(format!("add.u64 {oadd}, {own}, {ad};"));
            k.line(format!("ld.shared.f32 {vv}, [{oadd}+{V_AT}];"));
            k.line(format!("ld.shared.f32 {bs}, [{dptr}+{BETA_AT}];"));
            send_corr(&mut k);
            let ots: Vec<Reg> = (0..rows).map(|_| f(&mut k)).collect();
            for (q4, cells4) in cells.chunks(4).enumerate() {
                let (kq, qq) = (quad(&mut k), quad(&mut k));
                let at = half_at + q4 as u32 * 16;
                ld4(&mut k, kq, tb, KN_AT + at);
                ld4(&mut k, qq, tb, QN_AT + at);
                for (i, ((s, kreg), qreg)) in cells4.iter().zip(kq).zip(qq).enumerate() {
                    k.line(format!("mul.rn.f32 {term}, {kreg}, {corr};"));
                    k.line(format!("add.rn.f32 {s}, {s}, {term};"));
                    k.line(format!("mul.rn.f32 {}, {s}, {qreg};", ots[q4 * 4 + i]));
                }
            }
            k.line(format!("bar.sync {ready_id}, 64;"));
            k.line(format!("ld.shared.f32 {o}, [{own}+{OA_AT}];"));
            for ot in &ots {
                k.line(format!("add.rn.f32 {o}, {o}, {ot};"));
            }
            k.line(format!("st.shared.f32 [{oadd}+{O_AT}], {o};"));
        } else {
            k.line(format!("bar.sync {corr_id}, 64;"));
            k.line(format!("ld.shared.f32 {corr}, [{own}+{CORR_AT}];"));
            k.line(format!("mov.b32 {o}, 0f00000000;"));
            for (q4, cells4) in cells.chunks(4).enumerate() {
                let (kq, qq) = (quad(&mut k), quad(&mut k));
                let at = half_at + q4 as u32 * 16;
                ld4(&mut k, kq, tb, KN_AT + at);
                ld4(&mut k, qq, tb, QN_AT + at);
                for ((s, kreg), qreg) in cells4.iter().zip(kq).zip(qq) {
                    k.line(format!("mul.rn.f32 {term}, {kreg}, {corr};"));
                    k.line(format!("add.rn.f32 {s}, {s}, {term};"));
                    k.line(format!("mul.rn.f32 {term}, {s}, {qreg};"));
                    k.line(format!("add.rn.f32 {o}, {o}, {term};"));
                }
            }
            k.line(format!("st.shared.f32 [{own}+{OA_AT}], {o};"));
            k.line(format!("bar.arrive {ready_id}, 64;"));
        }
        k.label(&format!("written_{side}"))?;
        if is_lower {
            // the raw outputs of the chunk's tokens: this thread's element of each, to row (row0 + t), head, column
            for t in 0..DELTA_CHUNK {
                let (live, ov) = (p(&mut k), f(&mut k));
                k.line(format!("setp.gt.u32 {live}, {n}, {t};"));
                k.line(format!(
                    "ld.shared.f32 {ov}, [{own}+{}];",
                    O_AT + t * COLUMN_BYTES
                ));
                k.line(format!("add.u32 {idx}, {row0}, {t};"));
                k.line(format!("mad.lo.u32 {idx}, {idx}, {vh}, {head};"));
                k.line(format!("mad.lo.u32 {idx}, {idx}, {width}, {col};"));
                k.line(format!("mad.wide.u32 {wide}, {idx}, 4, {out};"));
                k.line(format!("@{live} st.global.f32 [{wide}], {ov};"));
            }
        }
        // every thread is done with the shared scratch before the next chunk reuses it
        k.line("bar.sync 0;");
        k.line(format!("add.u32 {base}, {base}, {DELTA_CHUNK};"));
        k.line(format!("@!{last} bra chunk_{side};"));
        for (i, s) in cells.iter().enumerate() {
            emit_state_store(
                &mut k,
                format,
                *s,
                &format!("{sp}+{}", (row_start + i as u32) * width * format.bytes()),
            );
        }
        k.line("ret;");
    }
    k.finish()
}

/// Builds `delta_finish_f32`, the last of the three kernels that run [`delta_rule_f32`] over the rows of a prompt
/// chunk: for each (row, value head) block of `width` threads, the RMS norm of the head's raw outputs in `out` with
/// the gain `norm`, times the output gate `gate` of `z`, written back in place. Grid [`delta_finish_launch_config`].
///
/// # Errors
/// [`EmitError::BadOperand`] for an unsupported width, or a builder error.
pub fn delta_finish_f32(
    target: Target,
    width: u32,
    gate: OutputGate,
) -> Result<PtxKernel, EmitError> {
    check_chunk_width(width)?;
    let warps = width / 32;
    let mut k = KernelBuilder::new(
        target,
        &format!("delta_finish_f32_w{width}{}", gate.suffix()),
    )?;
    k.exact_block([width, 1, 1])?;
    k.shared(warps * 4, 0);
    for name in ["z", "norm", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("value_heads", ArgKind::U32)?;
    k.param("eps", ArgKind::F32)?;
    let (z, norm, out) = (k.ld_param("z")?, k.ld_param("norm")?, k.ld_param("out")?);
    let (vh, eps) = (k.ld_param("value_heads")?, k.ld_param("eps")?);
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let rd = |b: &mut KernelBuilder| b.reg(RegClass::B64);
    let f = |b: &mut KernelBuilder| b.reg(RegClass::F32);
    let (j, lane, wid, row, head, idx, tmp) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (ad, sbase, wslot, op, zp) = (rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k));
    let leader = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {j}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {j}, 31;"));
    k.line(format!("shr.u32 {wid}, {j}, 5;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mov.u32 {head}, %ctaid.y;"));
    k.line(format!("mov.u64 {sbase}, smem;"));
    k.line(format!("shl.b32 {tmp}, {wid}, 2;"));
    k.line(format!("cvt.u64.u32 {ad}, {tmp};"));
    k.line(format!("add.u64 {wslot}, {sbase}, {ad};"));
    k.line(format!("setp.eq.u32 {leader}, {lane}, 0;"));
    k.line(format!("mad.lo.u32 {idx}, {row}, {vh}, {head};"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, {width}, {j};"));
    k.line(format!("mad.wide.u32 {op}, {idx}, 4, {out};"));
    k.line(format!("mad.wide.u32 {zp}, {idx}, 4, {z};"));
    let (ov, sq, zv, gain) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k));
    k.line(format!("ld.global.f32 {ov}, [{op}];"));
    k.line(format!("ld.global.f32 {zv}, [{zp}];"));
    k.line(format!("mad.wide.u32 {ad}, {j}, 4, {norm};"));
    k.line(format!("ld.global.f32 {gain}, [{ad}];"));
    k.line(format!("mul.rn.f32 {sq}, {ov}, {ov};"));
    warp_partial(&mut k, sq, wslot, 0, leader);
    k.line("bar.sync 0;");
    let total = warp_total(&mut k, sbase, 0, warps);
    let (wf, inv, x, ez) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k));
    k.line(format!("mov.b32 {wf}, 0f{:08X};", (width as f32).to_bits()));
    k.line(format!("div.rn.f32 {inv}, {total}, {wf};"));
    k.line(format!("add.rn.f32 {inv}, {inv}, {eps};"));
    k.line(format!("sqrt.rn.f32 {inv}, {inv};"));
    k.line(format!("div.rn.f32 {inv}, 0f3F800000, {inv};"));
    k.line(format!("mul.rn.f32 {ov}, {ov}, {inv};"));
    k.line(format!("mul.rn.f32 {ov}, {ov}, {gain};"));
    k.line(format!("neg.f32 {x}, {zv};"));
    let e = emit_exp(&mut k, x);
    k.line(format!("add.rn.f32 {ez}, {e}, 0f3F800000;"));
    k.line(format!("div.rn.f32 {ez}, 0f3F800000, {ez};"));
    emit_gate_value(&mut k, gate, x, zv, ez);
    k.line(format!("mul.rn.f32 {ov}, {ov}, {x};"));
    k.line(format!("st.global.f32 [{op}], {ov};"));
    k.line("ret;");
    k.finish()
}

/// The launch of `delta_rule_f32` for `m` rows of `value_heads` heads of `width`.
#[must_use]
pub fn delta_launch_config(m: u32, value_heads: u32, width: u32) -> Option<LaunchConfig> {
    (m > 0 && value_heads > 0 && m <= 65_535 && width > 0).then_some(LaunchConfig {
        grid: [value_heads, m, 1],
        block: [width, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The launch of [`delta_rule_chain_f32`] for `seats` seats of `value_heads` heads of `width`.
#[must_use]
pub fn delta_chain_launch_config(seats: u32, value_heads: u32, width: u32) -> Option<LaunchConfig> {
    (seats > 0 && value_heads > 0 && seats <= 65_535 && width == CHAIN_WIDTH).then_some(
        LaunchConfig {
            grid: [value_heads, seats, width / CHAIN_COLUMNS],
            block: [2 * CHAIN_COLUMNS, 1, 1],
            dynamic_shared_bytes: 0,
        },
    )
}

/// The launch of [`delta_prepare_f32`] for `rows` rows of `key_heads` key heads (and the value heads' gates).
#[must_use]
pub fn delta_prepare_launch_config(rows: u32, key_heads: u32, width: u32) -> Option<LaunchConfig> {
    (rows > 0 && key_heads > 0 && key_heads < 65_535 && width > 0).then_some(LaunchConfig {
        grid: [rows, key_heads + 1, 1],
        block: [width, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The launch of [`delta_finish_f32`] for `rows` rows of `value_heads` heads of `width`.
#[must_use]
pub fn delta_finish_launch_config(rows: u32, value_heads: u32, width: u32) -> Option<LaunchConfig> {
    (rows > 0 && value_heads > 0 && value_heads <= 65_535 && width > 0).then_some(LaunchConfig {
        grid: [rows, value_heads, 1],
        block: [width, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

fn block_sum_reference(values: &[f32]) -> f32 {
    let mut warps = Vec::new();
    for chunk in values.chunks(32) {
        let mut lanes: [f32; 32] = std::array::from_fn(|l| chunk[l]);
        for offset in [16usize, 8, 4, 2, 1] {
            let before = lanes;
            for (l, lane) in lanes.iter_mut().enumerate() {
                *lane = before[l] + before[l ^ offset];
            }
        }
        warps.push(lanes[0]);
    }
    warps.iter().fold(0f32, |a, v| a + v)
}

/// One value head of one row: the CPU reference of the kernel. `q`, `k`, `v` are the head's convolved streams,
/// `state` its `[key][value]` matrix (updated). Returns the head's `width` output values.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn delta_rule_reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: f32,
    beta_raw: f32,
    dt_bias: f32,
    a: f32,
    norm: &[f32],
    z: &[f32],
    state: &mut [f32],
    eps: f32,
    scale: f32,
    gate: OutputGate,
) -> Vec<f32> {
    let width = q.len();
    let l2 = |x: &[f32]| {
        let squares: Vec<f32> = x.iter().map(|v| v * v).collect();
        1.0 / block_sum_reference(&squares).sqrt().max(eps)
    };
    let (inv_q, inv_k) = (l2(q), l2(k));
    let qn: Vec<f32> = q.iter().map(|v| (v * inv_q) * scale).collect();
    let kn: Vec<f32> = k.iter().map(|v| v * inv_k).collect();
    let decay = exp_reference(softplus_reference(alpha + dt_bias) * a);
    let beta = 1.0 / (1.0 + exp_reference(-beta_raw));
    let mut read = vec![0f32; width];
    for i in 0..width {
        for j in 0..width {
            state[i * width + j] *= decay;
            read[j] += state[i * width + j] * kn[i];
        }
    }
    let corr: Vec<f32> = (0..width).map(|j| beta * (v[j] - read[j])).collect();
    let mut o = vec![0f32; width];
    for i in 0..width {
        for j in 0..width {
            state[i * width + j] += kn[i] * corr[j];
            o[j] += state[i * width + j] * qn[i];
        }
    }
    delta_finish_reference(&o, z, norm, eps, gate)
}

/// The output of one (row, value head) from its raw outputs `o`: the RMS norm (`1 / sqrt(Σ o² / width + eps)`, the
/// squares summed as [`delta_finish_f32`] sums them: each 32 consecutive values a warp butterfly, the warp sums
/// ascending) times the gain `norm`, times the gate `gate` of `z`, in [`delta_finish_f32`]'s operations.
#[must_use]
pub fn delta_finish_reference(
    o: &[f32],
    z: &[f32],
    norm: &[f32],
    eps: f32,
    gate: OutputGate,
) -> Vec<f32> {
    let width = o.len();
    let squares: Vec<f32> = o.iter().map(|v| v * v).collect();
    let inverse = 1.0 / (block_sum_reference(&squares) / width as f32 + eps).sqrt();
    (0..width)
        .map(|j| ((o[j] * inverse) * norm[j]) * gate.reference(z[j]))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernels_build_and_bad_widths_are_refused() {
        conv_silu_f32(Target::Sm121a, PageStride::Packed).unwrap();
        delta_rule_f32(Target::Sm121a, 128).unwrap();
        delta_rule_f32(Target::Sm121a, 64).unwrap();
        assert!(delta_rule_f32(Target::Sm121a, 100).is_err());
        assert!(delta_rule_f32(Target::Sm121a, 512).is_err());
        delta_prepare_f32(Target::Sm121a, 128).unwrap();
        delta_prepare_f32(Target::Sm121a, 64).unwrap();
        assert!(delta_prepare_f32(Target::Sm121a, 100).is_err());
        assert!(delta_prepare_f32(Target::Sm121a, 256).is_err());
        delta_finish_f32(Target::Sm121a, 128, OutputGate::Silu).unwrap();
        assert!(delta_finish_f32(Target::Sm121a, 100, OutputGate::Silu).is_err());
        delta_rule_chain_f32(Target::Sm121a, 128).unwrap();
        delta_rule_chunk_f32(Target::Sm121a, 128).unwrap();
        delta_rule_chunk_f32(Target::Sm121a, 64).unwrap();
        assert!(delta_rule_chunk_f32(Target::Sm121a, 256).is_err());
        assert!(delta_rule_chain_f32(Target::Sm121a, 64).is_err());
        assert!(delta_chain_launch_config(1, 12, 64).is_none());
        assert!(conv_launch_config(0, 8).is_none());
    }

    #[test]
    fn the_convolution_window_shifts() {
        let mut window = [1.0f32, 2.0, 3.0];
        let out = conv_silu_reference(&mut window, 4.0, &[0.0, 0.0, 0.0]);
        assert_eq!(window, [2.0, 3.0, 4.0]);
        assert_eq!(out, 0.0);
    }

    /// The semantics, independently: the same step in `f64` with the library's own `exp`/`ln_1p`.
    #[test]
    fn the_f32_step_follows_the_f64_definition() {
        let width = 32usize;
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut unit = |scale: f64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 40) as f64 / (1u64 << 24) as f64 * 2.0 - 1.0) * scale
        };
        let q: Vec<f64> = (0..width).map(|_| unit(1.0)).collect();
        let k: Vec<f64> = (0..width).map(|_| unit(1.0)).collect();
        let v: Vec<f64> = (0..width).map(|_| unit(1.0)).collect();
        let z: Vec<f64> = (0..width).map(|_| unit(2.0)).collect();
        let norm: Vec<f64> = (0..width).map(|_| 1.0 + unit(0.3)).collect();
        let mut state64: Vec<f64> = (0..width * width).map(|_| unit(0.3)).collect();
        let (alpha, beta_raw, dt_bias, a) = (0.4f64, -0.7f64, 0.1f64, -1.3f64);
        let eps = 1e-6f64;
        let l2 = |x: &[f64]| {
            let n = x.iter().map(|v| v * v).sum::<f64>().sqrt().max(eps);
            x.iter().map(|v| v / n).collect::<Vec<f64>>()
        };
        let scale = 1.0 / (width as f64).sqrt();
        let qn: Vec<f64> = l2(&q).iter().map(|v| v * scale).collect();
        let kn = l2(&k);
        let gate = (alpha + dt_bias).exp().ln_1p() * a;
        let beta = 1.0 / (1.0 + (-beta_raw).exp());
        for cell in state64.iter_mut() {
            *cell *= gate.exp();
        }
        let mut read = vec![0.0; width];
        for i in 0..width {
            for j in 0..width {
                read[j] += state64[i * width + j] * kn[i];
            }
        }
        let corr: Vec<f64> = (0..width).map(|j| beta * (v[j] - read[j])).collect();
        let mut o = vec![0.0; width];
        for i in 0..width {
            for j in 0..width {
                state64[i * width + j] += kn[i] * corr[j];
                o[j] += state64[i * width + j] * qn[i];
            }
        }
        let inv = 1.0 / (o.iter().map(|v| v * v).sum::<f64>() / width as f64 + eps).sqrt();
        let want: Vec<f64> = (0..width)
            .map(|j| o[j] * inv * norm[j] * (z[j] / (1.0 + (-z[j]).exp())))
            .collect();
        let f = |x: &[f64]| x.iter().map(|v| *v as f32).collect::<Vec<f32>>();
        let mut state32: Vec<f32> = state64.iter().map(|_| 0.0).collect();
        // rebuild the initial state for the f32 run (the f64 state above was updated in place)
        let mut seed2 = 0x1234_5678_9abc_def0u64;
        let mut unit2 = |scale: f64| {
            seed2 ^= seed2 << 13;
            seed2 ^= seed2 >> 7;
            seed2 ^= seed2 << 17;
            ((seed2 >> 40) as f64 / (1u64 << 24) as f64 * 2.0 - 1.0) * scale
        };
        for _ in 0..width * 5 {
            unit2(1.0);
        }
        for cell in state32.iter_mut() {
            *cell = unit2(0.3) as f32;
        }
        let got = delta_rule_reference(
            &f(&q),
            &f(&k),
            &f(&v),
            alpha as f32,
            beta_raw as f32,
            dt_bias as f32,
            a as f32,
            &f(&norm),
            &f(&z),
            &mut state32,
            eps as f32,
            scale as f32,
            OutputGate::Silu,
        );
        for (g, w) in got.iter().zip(&want) {
            assert!(
                (f64::from(*g) - w).abs() <= 2e-4 * w.abs().max(0.05),
                "{g} vs {w}"
            );
        }
    }

    /// **A sigmoid gate changes only the gate**: every kernel that applies the output gate, built with
    /// [`OutputGate::Sigmoid`], is its SiLU text with the entry's name suffixed and each gate's `mul.rn` by `z`
    /// replaced by a `mov` of the sigmoid (the SiLU texts are the ones pinned by `product_ptx_hash`).
    #[test]
    fn a_sigmoid_gate_differs_from_the_silu_kernel_only_in_its_gate() {
        use super::super::delta_group::{DeltaGroupOutput, delta_group_chain_f32, delta_group_f32};
        use super::super::recurrence_runs::delta_rule_runs_f32_in;
        type Build = Box<dyn Fn(OutputGate) -> Result<PtxKernel, EmitError>>;
        let t = Target::Sm89;
        let builds: Vec<Build> = vec![
            Box::new(move |g| delta_rule_f32_in(t, 128, StateFormat::F32, g, PageStride::Packed)),
            Box::new(move |g| delta_rule_f32_in(t, 128, StateFormat::F16, g, PageStride::Packed)),
            Box::new(move |g| {
                delta_rule_runs_f32_in(t, 128, StateFormat::F32, g, PageStride::Packed)
            }),
            Box::new(move |g| delta_rule_chunk_f32_in(t, 128, StateFormat::F32, g)),
            Box::new(move |g| delta_finish_f32(t, 128, g)),
            Box::new(move |g| {
                delta_group_f32(
                    t,
                    128,
                    StateFormat::F16,
                    DeltaGroupOutput::Final,
                    g,
                    PageStride::Packed,
                )
            }),
            Box::new(move |g| {
                delta_group_f32(
                    t,
                    128,
                    StateFormat::F32,
                    DeltaGroupOutput::Final,
                    g,
                    PageStride::Packed,
                )
            }),
            Box::new(move |g| {
                delta_group_chain_f32(t, 128, StateFormat::F32, DeltaGroupOutput::Final, g)
            }),
        ];
        for build in &builds {
            let (silu, sigmoid) = (
                build(OutputGate::Silu).unwrap(),
                build(OutputGate::Sigmoid).unwrap(),
            );
            assert_eq!(
                sigmoid.descriptor.name,
                format!("{}_sigmoid", silu.descriptor.name)
            );
            let (a, b): (Vec<&str>, Vec<&str>) = (
                silu.image.text().lines().collect(),
                sigmoid.image.text().lines().collect(),
            );
            assert_eq!(a.len(), b.len(), "{}", silu.descriptor.name);
            let mut gates = 0;
            for (x, y) in a.iter().zip(&b).filter(|(x, y)| x != y) {
                if x.contains(".entry") {
                    continue;
                }
                assert!(
                    x.trim_start().starts_with("mul.rn.f32")
                        && y.trim_start().starts_with("mov.b32"),
                    "{}: {x} / {y}",
                    silu.descriptor.name
                );
                gates += 1;
            }
            assert!(gates > 0, "{}", silu.descriptor.name);
        }
        // a raw group kernel reads no gate: the same text under either
        let raw = |g| {
            delta_group_f32(
                t,
                128,
                StateFormat::F32,
                DeltaGroupOutput::Raw,
                g,
                PageStride::Packed,
            )
            .unwrap()
        };
        assert_eq!(raw(OutputGate::Silu), raw(OutputGate::Sigmoid));
        assert_eq!(OutputGate::Sigmoid.reference(0.0), 0.5);
        assert_eq!(OutputGate::Silu.reference(0.0), 0.0);
        assert_eq!(OutputGate::Silu.reference(3.0), silu_reference(3.0));
    }
}
