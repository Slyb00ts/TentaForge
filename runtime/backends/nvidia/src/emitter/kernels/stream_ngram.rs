// =============================================================================
// File: stream_ngram.rs
// Description: The n-gram layer of the `qwen4exp` family (Qwen4-35B-A3B, at layer 1): the table rows' `IQ4_NL` decode
//              from the step's staging (`ngram_iq4nl_decode_f32`), the per-branch gate of the value by the normed key
//              and the normed stream with the gated value's norm (`ngram_gate_f32`), and the dilated depthwise causal
//              convolution over a seat's history, added to the stream (`ngram_conv_f32`). `K = ple_key e` and
//              `V = ple_value e` between them are the existing `Q8_0` products.
// Example: ngram_conv_f32(Target::Sm89, 4, 3, PageStride::Packed)?
// =============================================================================

//! **Definition** (`tenta_reference::qwen4_exp`, `Ple::step`, lines 1122-1188, and `sign`, line 1191, with llama.cpp's
//! encoding, ADR-0068 amendment of 2026-12-08 decision 8): for a row's token, `e` is its `heads` table rows
//! concatenated; `K = ple_key e` (`branches x hidden`), `V = ple_value e` (`hidden`); for each branch `b`
//!
//! - `g_b = <norm_key(K)_b, norm_query(R)_b> / sqrt(hidden)`, both norms grouped by `hidden` with their stored
//!   `1 + w`;
//! - `g_b = sqrt(max(|g_b|, 1e-6)) * sign(g_b)` (`sign(0) = 0`; a NaN `g_b` stays itself, as the rule that a NaN
//!   reaches the no-token pick asks: the floor's `max` answers the number beside a NaN and its sign would be 0);
//! - `gated_b = sigmoid(g_b) * V`;
//!
//! then `normed = norm_conv(gated)` (grouped, `1 + w`), and for every channel `c` of the stream
//! `R[c] += gated[c] + silu(sum_t w[c][t] * h[c][t])`, the taps `t` ascending from `+0`, tap `t` reading the normed
//! row `(kernel - 1 - t) * dilation` rows back (tap `kernel - 1` the row itself), zero before the sequence. A seat
//! keeps the last `(kernel - 1) * dilation` normed rows (oldest first); a seat's history starts as zeros, which adds
//! `+0` where the oracle skips a tap, so the bits are the oracle's order's.
//!
//! **`IQ4_NL`** (ggml's, `tenta_ngram::RowEncoding::Iq4Nl`): a block of 32 is an `f16` scale and sixteen bytes,
//! element `j` the low nibble of byte `j`, element `j + 16` its high nibble, each `scale * kvalues_iq4nl[code]`, one
//! `mul.rn` of exact operands, so the decode is the host's bit for bit.
//!
//! **Numerics** as `stream_residual`'s: `mul.rn` and `add.rn` only (fused only inside `exp`), the norms' and the dot's
//! sums in [`super::stream_residual::block_sum_reference`]'s order.

use super::attention::f16_bits_to_f32;
use super::recurrence::{NO_SEAT, PageStride, emit_page};
use super::stream_residual::{
    RESIDUAL_THREADS, block_sum_reference, emit_block_total, emit_q8_block, emit_sigmoid,
    inverse_rms_reference, sigmoid_reference, silu_reference,
};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// ggml's `kvalues_iq4nl`, `tenta-ngram`'s one definition of the sixteen values an `IQ4_NL` code names.
pub use tenta_ngram::IQ4_NL_VALUES;

/// Bytes of one `IQ4_NL` block of 32 elements.
pub const IQ4_NL_BLOCK_BYTES: u32 = 18;

/// The floor of the gate's magnitude before its square root (`PLE_GATE_FLOOR`).
const GATE_FLOOR: f32 = 1e-6;

/// The four words of [`IQ4_NL_VALUES`], four bytes a word, little-endian.
const fn iq4_nl_words() -> [u32; 4] {
    let mut words = [0_u32; 4];
    let mut i = 0;
    while i < 16 {
        words[i / 4] |= (IQ4_NL_VALUES[i] as u8 as u32) << (8 * (i % 4));
        i += 1;
    }
    words
}

/// Builds `ngram_iq4nl_decode_f32` (`q8` false) or `ngram_iq4nl_decode_q8_f32` (true): **the table rows' decode**, one
/// warp an `IQ4_NL` block. Parameters `rows` (the staging bytes: `blocks` blocks of 18 bytes, a row's `heads` table rows
/// one after another), `e` (out, `blocks * 32` `f32`), with `q8` `e_codes` and `e_scale` (the `Q8_0` activations of
/// `ple_key` and `ple_value`, `e`'s 32-element blocks the `IQ4_NL` ones), then `blocks`. Launch
/// [`decode_launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn ngram_iq4nl_decode_f32(target: Target, q8: bool) -> Result<PtxKernel, EmitError> {
    let name = if q8 {
        "ngram_iq4nl_decode_q8_f32"
    } else {
        "ngram_iq4nl_decode_f32"
    };
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([RESIDUAL_THREADS, 1, 1])?;
    for name in ["rows", "e"] {
        k.param(name, ArgKind::Ptr)?;
    }
    if q8 {
        k.param("e_codes", ArgKind::Ptr)?;
        k.param("e_scale", ArgKind::Ptr)?;
    }
    k.param("blocks", ArgKind::U32)?;
    let (rows, e) = (k.ld_param("rows")?, k.ld_param("e")?);
    let codes = if q8 {
        Some([k.ld_param("e_codes")?, k.ld_param("e_scale")?])
    } else {
        None
    };
    let blocks = k.ld_param("blocks")?;
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let (tid, lane, block, byte_at, byte, nibble, word_at, word, shift, code, element) = (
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
    let (address, out) = (rd(&mut k), rd(&mut k));
    let (scale, value, cf) = (f(&mut k), f(&mut k), f(&mut k));
    let (past, high, which) = (p(&mut k), p(&mut k), p(&mut k));
    let half = k.reg(RegClass::B16);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("mov.u32 {block}, %ctaid.x;"));
    k.line(format!("shr.u32 {word_at}, {tid}, 5;"));
    k.line(format!(
        "mad.lo.u32 {block}, {block}, {}, {word_at};",
        RESIDUAL_THREADS / 32
    ));
    // a warp is one block: it leaves together
    k.line(format!("setp.ge.u32 {past}, {block}, {blocks};"));
    k.line(format!("@{past} ret;"));
    k.line(format!(
        "mul.wide.u32 {address}, {block}, {IQ4_NL_BLOCK_BYTES};"
    ));
    k.line(format!("add.u64 {address}, {address}, {rows};"));
    k.line(format!("ld.global.b16 {half}, [{address}];"));
    k.line(format!("cvt.f32.f16 {scale}, {half};"));
    // lane l reads byte 2 + (l % 16), the low nibble below lane 16, the high one from it
    k.line(format!("and.b32 {byte_at}, {lane}, 15;"));
    k.line(format!("cvt.u64.u32 {out}, {byte_at};"));
    k.line(format!("add.u64 {out}, {out}, {address};"));
    k.line(format!("ld.global.u8 {byte}, [{out}+2];"));
    k.line(format!("setp.ge.u32 {high}, {lane}, 16;"));
    k.line(format!("and.b32 {nibble}, {byte}, 15;"));
    k.line(format!("@{high} shr.u32 {nibble}, {byte}, 4;"));
    // the code's value: byte `nibble % 4` of word `nibble / 4`, sign-extended
    let words = iq4_nl_words();
    k.line(format!("shr.u32 {word_at}, {nibble}, 2;"));
    k.line(format!("mov.b32 {word}, {:#010x};", words[0]));
    for (index, w) in words.iter().enumerate().skip(1) {
        k.line(format!("setp.eq.u32 {which}, {word_at}, {index};"));
        k.line(format!("@{which} mov.b32 {word}, {w:#010x};"));
    }
    k.line(format!("and.b32 {shift}, {nibble}, 3;"));
    k.line(format!("shl.b32 {shift}, {shift}, 3;"));
    k.line(format!("bfe.s32 {code}, {word}, {shift}, 8;"));
    k.line(format!("cvt.rn.f32.s32 {cf}, {code};"));
    k.line(format!("mul.rn.f32 {value}, {scale}, {cf};"));
    k.line(format!("mad.lo.u32 {element}, {block}, 32, {lane};"));
    k.line(format!("mad.wide.u32 {out}, {element}, 4, {e};"));
    k.line(format!("st.global.f32 [{out}], {value};"));
    if let Some(codes) = codes {
        emit_q8_block(&mut k, value, lane, element, codes);
    }
    k.line("ret;");
    k.finish()
}

/// Builds `ngram_gate_f32`: **the gated value and its norm**, one block a (branch, row). Parameters `keys` (`K`,
/// `[m][branches][hidden]`), `value` (`V`, `[m][hidden]`), `stream` (`R`, as `keys`), `norm_key`, `norm_query`,
/// `norm_conv` (`[branches][hidden]` each, the stored `1 + w`), `gated` and `normed` (out, as `keys`), then `hidden` and
/// `eps`. The key's and the stream's sums of squares, the dot of their normed values and the gated value's sum of squares
/// are each a block total in `rms_norm_f32`'s order. `hidden` a multiple of 32. Launch [`gate_launch_config`].
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn ngram_gate_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "ngram_gate_f32")?;
    k.exact_block([RESIDUAL_THREADS, 1, 1])?;
    k.shared(128, 0);
    for name in [
        "keys",
        "value",
        "stream",
        "norm_key",
        "norm_query",
        "norm_conv",
        "gated",
        "normed",
    ] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("hidden", ArgKind::U32)?;
    k.param("eps", ArgKind::F32)?;
    let (keys, value, stream) = (
        k.ld_param("keys")?,
        k.ld_param("value")?,
        k.ld_param("stream")?,
    );
    let (norm_key, norm_query, norm_conv) = (
        k.ld_param("norm_key")?,
        k.ld_param("norm_query")?,
        k.ld_param("norm_conv")?,
    );
    let (gated, normed) = (k.ld_param("gated")?, k.ld_param("normed")?);
    let (hidden, eps) = (k.ld_param("hidden")?, k.ld_param("eps")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (tid, lane, wid, branch, row, branches, base, woff, voff, i, at) = (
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
    let address = rd(&mut k);
    let more = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("mov.u32 {branch}, %ctaid.x;"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    k.line(format!("mov.u32 {branches}, %nctaid.x;"));
    k.line(format!("mad.lo.u32 {base}, {row}, {branches}, {branch};"));
    k.line(format!("mul.lo.u32 {base}, {base}, {hidden};"));
    k.line(format!("mul.lo.u32 {woff}, {branch}, {hidden};"));
    k.line(format!("mul.lo.u32 {voff}, {row}, {hidden};"));
    let load = |k: &mut KernelBuilder, dst: Reg, pointer: Reg, offset: Reg| {
        k.line(format!("add.u32 {at}, {offset}, {i};"));
        k.line(format!("mad.wide.u32 {address}, {at}, 4, {pointer};"));
        k.line(format!("ld.global.f32 {dst}, [{address}];"));
    };
    // a loop over the thread's elements `i = tid, tid + 256, ...` of the branch
    let walk = |k: &mut KernelBuilder,
                tag: &str,
                body: &mut dyn FnMut(&mut KernelBuilder)|
     -> Result<(), EmitError> {
        k.line(format!("mov.u32 {i}, {tid};"));
        k.label(&format!("{tag}_loop"))?;
        k.line(format!("setp.ge.u32 {more}, {i}, {hidden};"));
        k.line(format!("@{more} bra {tag}_done;"));
        body(k);
        k.line(format!("add.u32 {i}, {i}, {RESIDUAL_THREADS};"));
        k.line(format!("bra {tag}_loop;"));
        k.label(&format!("{tag}_done"))?;
        Ok(())
    };
    let (kv, rv, wk, wq, sq, sk, sr, kn, qn, sd) = (
        f(&mut k),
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
    k.line(format!("mov.b32 {sk}, 0f00000000;"));
    k.line(format!("mov.b32 {sr}, 0f00000000;"));
    walk(&mut k, "squares", &mut |k| {
        load(k, kv, keys, base);
        k.line(format!("mul.rn.f32 {sq}, {kv}, {kv};"));
        k.line(format!("add.rn.f32 {sk}, {sk}, {sq};"));
        load(k, rv, stream, base);
        k.line(format!("mul.rn.f32 {sq}, {rv}, {rv};"));
        k.line(format!("add.rn.f32 {sr}, {sr}, {sq};"));
    })?;
    let total_k = emit_block_total(&mut k, sk, [lane, wid], 0);
    let total_r = emit_block_total(&mut k, sr, [lane, wid], 32);
    let inverse = |k: &mut KernelBuilder, total: Reg| -> Reg {
        let (hf, inv) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
        k.line(format!("cvt.rn.f32.u32 {hf}, {hidden};"));
        k.line(format!("div.rn.f32 {inv}, {total}, {hf};"));
        k.line(format!("add.rn.f32 {inv}, {inv}, {eps};"));
        k.line(format!("sqrt.rn.f32 {inv}, {inv};"));
        k.line(format!("div.rn.f32 {inv}, 0f3F800000, {inv};"));
        inv
    };
    let (inv_k, inv_r) = (inverse(&mut k, total_k), inverse(&mut k, total_r));
    k.line(format!("mov.b32 {sd}, 0f00000000;"));
    walk(&mut k, "dot", &mut |k| {
        load(k, kv, keys, base);
        load(k, wk, norm_key, woff);
        k.line(format!("mul.rn.f32 {kn}, {kv}, {inv_k};"));
        k.line(format!("mul.rn.f32 {kn}, {kn}, {wk};"));
        load(k, rv, stream, base);
        load(k, wq, norm_query, woff);
        k.line(format!("mul.rn.f32 {qn}, {rv}, {inv_r};"));
        k.line(format!("mul.rn.f32 {qn}, {qn}, {wq};"));
        k.line(format!("mul.rn.f32 {sq}, {kn}, {qn};"));
        k.line(format!("add.rn.f32 {sd}, {sd}, {sq};"));
    })?;
    let total_d = emit_block_total(&mut k, sd, [lane, wid], 64);
    // g = dot / sqrt(hidden); g = sqrt(max(|g|, 1e-6)) * sign(g); scale = sigmoid(g)
    let (root, g, magnitude, sign) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k));
    let (positive, negative) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    let (raw, nan) = (f(&mut k), k.reg(RegClass::Pred));
    k.line(format!("cvt.rn.f32.u32 {root}, {hidden};"));
    k.line(format!("sqrt.rn.f32 {root}, {root};"));
    k.line(format!("div.rn.f32 {g}, {total_d}, {root};"));
    // a NaN dot stays itself past the floor and the sign below (`max` answers the number beside a NaN)
    k.line(format!("mov.b32 {raw}, {g};"));
    k.line(format!("testp.notanumber.f32 {nan}, {g};"));
    k.line(format!("abs.f32 {magnitude}, {g};"));
    k.line(format!(
        "max.f32 {magnitude}, {magnitude}, 0f{:08X};",
        GATE_FLOOR.to_bits()
    ));
    k.line(format!("sqrt.rn.f32 {magnitude}, {magnitude};"));
    k.line(format!("mov.b32 {sign}, 0f00000000;"));
    k.line(format!("setp.gt.f32 {positive}, {g}, 0f00000000;"));
    k.line(format!("setp.lt.f32 {negative}, {g}, 0f00000000;"));
    k.line(format!("@{positive} mov.b32 {sign}, 0f3F800000;"));
    k.line(format!("@{negative} mov.b32 {sign}, 0fBF800000;"));
    k.line(format!("mul.rn.f32 {g}, {magnitude}, {sign};"));
    k.line(format!("@{nan} mov.b32 {g}, {raw};"));
    let scale = emit_sigmoid(&mut k, g);
    let (vv, gv, sc) = (f(&mut k), f(&mut k), f(&mut k));
    k.line(format!("mov.b32 {sc}, 0f00000000;"));
    walk(&mut k, "gate", &mut |k| {
        load(k, vv, value, voff);
        k.line(format!("mul.rn.f32 {gv}, {scale}, {vv};"));
        k.line(format!("add.u32 {at}, {base}, {i};"));
        k.line(format!("mad.wide.u32 {address}, {at}, 4, {gated};"));
        k.line(format!("st.global.f32 [{address}], {gv};"));
        k.line(format!("mul.rn.f32 {sq}, {gv}, {gv};"));
        k.line(format!("add.rn.f32 {sc}, {sc}, {sq};"));
    })?;
    let total_c = emit_block_total(&mut k, sc, [lane, wid], 96);
    let inv_c = inverse(&mut k, total_c);
    let wc = f(&mut k);
    walk(&mut k, "norm", &mut |k| {
        // the gated element again, the same `mul.rn` of the same operands
        load(k, vv, value, voff);
        k.line(format!("mul.rn.f32 {gv}, {scale}, {vv};"));
        load(k, wc, norm_conv, woff);
        k.line(format!("mul.rn.f32 {gv}, {gv}, {inv_c};"));
        k.line(format!("mul.rn.f32 {gv}, {gv}, {wc};"));
        k.line(format!("add.u32 {at}, {base}, {i};"));
        k.line(format!("mad.wide.u32 {address}, {at}, 4, {normed};"));
        k.line(format!("st.global.f32 [{address}], {gv};"));
    })?;
    k.line("ret;");
    k.finish()
}

/// Builds `ngram_conv_f32_k<kernel>_d<dilation>`: **the dilated depthwise causal convolution, added to the stream**,
/// one thread a (run, channel). A run is `counts[run]` consecutive rows of one seat from `starts[run]`, stepped in order;
/// its history (`(kernel - 1) * dilation` normed rows of `channels`, oldest first) is read at `slots[run]` of `history`
/// and written, after the run, at `slots_out[run]` of `history_out` (the same buffer and slots for a committed step; a
/// verify pass names its own). A run whose slot is [`NO_SEAT`] touches nothing. Parameters `gated`, `normed` and
/// `stream` (`[row][channels]`; the stream read and written), `history`, `history_out`
/// (`[slot][(kernel - 1) * dilation][channels]` `f32`), `slots`, `slots_out`, `starts`, `counts` (`u32` a run),
/// `weights` (BF16 `[channel][kernel]`, `ple_conv1d` as the file stores it: GGUF dimensions `[kernel, channels]`), then
/// `channels`. Launch [`conv_launch_config`].
///
/// # Errors
/// [`EmitError::BadOperand`] for a kernel below 2 or above 8, or a dilation of zero or above 8; a builder error.
#[allow(clippy::too_many_lines)]
pub fn ngram_conv_f32(
    target: Target,
    kernel: u32,
    dilation: u32,
    pages: PageStride,
) -> Result<PtxKernel, EmitError> {
    if !(2..=8).contains(&kernel) || !(1..=8).contains(&dilation) {
        return Err(EmitError::BadOperand(
            "ngram_conv_f32: a kernel of 2 to 8 taps and a dilation of 1 to 8",
        ));
    }
    let held = ((kernel - 1) * dilation) as usize;
    let mut k = KernelBuilder::new(target, &format!("ngram_conv_f32_k{kernel}_d{dilation}"))?;
    k.exact_block([RESIDUAL_THREADS, 1, 1])?;
    for name in [
        "gated",
        "normed",
        "stream",
        "history",
        "history_out",
        "slots",
        "slots_out",
        "starts",
        "counts",
        "weights",
    ] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("channels", ArgKind::U32)?;
    let (gated, normed, stream) = (
        k.ld_param("gated")?,
        k.ld_param("normed")?,
        k.ld_param("stream")?,
    );
    let (history, history_out) = (k.ld_param("history")?, k.ld_param("history_out")?);
    let (slots, slots_out, starts, counts) = (
        k.ld_param("slots")?,
        k.ld_param("slots_out")?,
        k.ld_param("starts")?,
        k.ld_param("counts")?,
    );
    let weights = k.ld_param("weights")?;
    let channels = k.ld_param("channels")?;
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (tid, c, run, slot, slot_out, start, count, step, at, bits) = (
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
    let address = rd(&mut k);
    let more = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {c}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {c}, {c}, {RESIDUAL_THREADS}, {tid};"));
    k.line(format!("mov.u32 {run}, %ctaid.y;"));
    k.line(format!("setp.ge.u32 {more}, {c}, {channels};"));
    k.line(format!("@{more} ret;"));
    k.line(format!("mad.wide.u32 {address}, {run}, 4, {slots};"));
    k.line(format!("ld.global.u32 {slot}, [{address}];"));
    k.line(format!("setp.eq.u32 {more}, {slot}, {NO_SEAT};"));
    k.line(format!("@{more} ret;"));
    for (dst, src) in [(slot_out, slots_out), (start, starts), (count, counts)] {
        k.line(format!("mad.wide.u32 {address}, {run}, 4, {src};"));
        k.line(format!("ld.global.u32 {dst}, [{address}];"));
    }
    let history = emit_page(&mut k, pages, slot, history);
    let history_out = emit_page(&mut k, pages, slot_out, history_out);
    // the history: element (slot, j, c) at (slot * held + j) * channels + c
    let hist: Vec<Reg> = (0..held).map(|_| f(&mut k)).collect();
    k.line(format!("mul.lo.u32 {at}, {slot}, {held};"));
    k.line(format!("mad.lo.u32 {at}, {at}, {channels}, {c};"));
    for h in &hist {
        k.line(format!("mad.wide.u32 {address}, {at}, 4, {history};"));
        k.line(format!("ld.global.f32 {h}, [{address}];"));
        k.line(format!("add.u32 {at}, {at}, {channels};"));
    }
    // the channel's taps, BF16 widened exactly
    let taps: Vec<Reg> = (0..kernel).map(|_| f(&mut k)).collect();
    k.line(format!("mul.lo.u32 {at}, {c}, {kernel};"));
    k.line(format!("mad.wide.u32 {address}, {at}, 2, {weights};"));
    for (t, w) in taps.iter().enumerate() {
        k.line(format!("ld.global.u16 {bits}, [{address}+{}];", 2 * t));
        k.line(format!("shl.b32 {bits}, {bits}, 16;"));
        k.line(format!("mov.b32 {w}, {bits};"));
    }
    let (current, sum, product, out, rv) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k), f(&mut k));
    k.line(format!("mov.u32 {step}, 0;"));
    k.label("row_loop")?;
    k.line(format!("setp.ge.u32 {more}, {step}, {count};"));
    k.line(format!("@{more} bra rows_done;"));
    k.line(format!("add.u32 {at}, {start}, {step};"));
    k.line(format!("mad.lo.u32 {at}, {at}, {channels}, {c};"));
    k.line(format!("mad.wide.u32 {address}, {at}, 4, {normed};"));
    k.line(format!("ld.global.f32 {current}, [{address}];"));
    k.line(format!("mov.b32 {sum}, 0f00000000;"));
    for (t, w) in taps.iter().enumerate() {
        let back = (kernel as usize - 1 - t) * dilation as usize;
        let operand = if back == 0 {
            current
        } else {
            hist[held - back]
        };
        k.line(format!("mul.rn.f32 {product}, {w}, {operand};"));
        k.line(format!("add.rn.f32 {sum}, {sum}, {product};"));
    }
    let s = emit_sigmoid(&mut k, sum);
    k.line(format!("mul.rn.f32 {product}, {sum}, {s};"));
    k.line(format!("mad.wide.u32 {address}, {at}, 4, {gated};"));
    k.line(format!("ld.global.f32 {out}, [{address}];"));
    k.line(format!("add.rn.f32 {out}, {out}, {product};"));
    k.line(format!("mad.wide.u32 {address}, {at}, 4, {stream};"));
    k.line(format!("ld.global.f32 {rv}, [{address}];"));
    k.line(format!("add.rn.f32 {rv}, {rv}, {out};"));
    k.line(format!("st.global.f32 [{address}], {rv};"));
    // the history moves one row: the oldest leaves, this row's normed value enters last
    for j in 1..held {
        k.line(format!("mov.b32 {}, {};", hist[j - 1], hist[j]));
    }
    k.line(format!("mov.b32 {}, {current};", hist[held - 1]));
    k.line(format!("add.u32 {step}, {step}, 1;"));
    k.line("bra row_loop;");
    k.label("rows_done")?;
    k.line(format!("mul.lo.u32 {at}, {slot_out}, {held};"));
    k.line(format!("mad.lo.u32 {at}, {at}, {channels}, {c};"));
    for h in &hist {
        k.line(format!("mad.wide.u32 {address}, {at}, 4, {history_out};"));
        k.line(format!("st.global.f32 [{address}], {h};"));
        k.line(format!("add.u32 {at}, {at}, {channels};"));
    }
    k.line("ret;");
    k.finish()
}

// ---- launches ----

/// The launch of [`ngram_iq4nl_decode_f32`] for `blocks` blocks (a row's `heads * width / 32`, times the rows).
#[must_use]
pub fn decode_launch_config(blocks: u32) -> Option<LaunchConfig> {
    let warps = RESIDUAL_THREADS / 32;
    (blocks > 0 && u64::from(blocks) * 32 <= u64::from(u32::MAX)).then_some(LaunchConfig {
        grid: [blocks.div_ceil(warps), 1, 1],
        block: [RESIDUAL_THREADS, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The launch of [`ngram_gate_f32`] for `rows` rows of `branches` branches of `hidden`.
#[must_use]
pub fn gate_launch_config(rows: u32, branches: u32, hidden: u32) -> Option<LaunchConfig> {
    super::stream_residual::norm_launch_config(rows, branches, hidden)
}

/// The launch of [`ngram_conv_f32`] for `runs` runs of `channels`.
#[must_use]
pub fn conv_launch_config(runs: u32, channels: u32) -> Option<LaunchConfig> {
    (runs > 0 && runs <= 65_535 && channels > 0).then_some(LaunchConfig {
        grid: [channels.div_ceil(RESIDUAL_THREADS), runs, 1],
        block: [RESIDUAL_THREADS, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

// ---- the CPU definitions (the kernels' own operations) ----

/// [`ngram_iq4nl_decode_f32`] of whole blocks: `scale * value[code]`, element `j` of a block the low nibble of byte `j`,
/// element `j + 16` its high nibble.
#[must_use]
pub fn iq4nl_decode_reference(rows: &[u8]) -> Vec<f32> {
    rows.as_chunks::<{ IQ4_NL_BLOCK_BYTES as usize }>()
        .0
        .iter()
        .flat_map(|block| {
            let scale = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
            (0..32).map(move |l| {
                let byte = block[2 + l % 16];
                let nibble = if l < 16 { byte & 15 } else { byte >> 4 };
                scale * f32::from(IQ4_NL_VALUES[usize::from(nibble)])
            })
        })
        .collect()
}

/// [`ngram_gate_f32`] of one row: `keys` and `stream` of `branches x hidden`, `value` of `hidden`, the three stored
/// norms of `branches x hidden`. Returns `(gated, normed)`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn ngram_gate_reference(
    keys: &[f32],
    value: &[f32],
    stream: &[f32],
    [norm_key, norm_query, norm_conv]: [&[f32]; 3],
    hidden: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut gated = Vec::with_capacity(keys.len());
    let mut normed = Vec::with_capacity(keys.len());
    for b in 0..keys.len() / hidden {
        let span = b * hidden..(b + 1) * hidden;
        let (key, query) = (&keys[span.clone()], &stream[span.clone()]);
        let (inv_k, inv_q) = (
            inverse_rms_reference(key, eps),
            inverse_rms_reference(query, eps),
        );
        let products: Vec<f32> = (0..hidden)
            .map(|c| {
                let kn = (key[c] * inv_k) * norm_key[b * hidden + c];
                let qn = (query[c] * inv_q) * norm_query[b * hidden + c];
                kn * qn
            })
            .collect();
        let g = block_sum_reference(&products) / (hidden as f32).sqrt();
        let sign = if g > 0.0 {
            1.0
        } else if g < 0.0 {
            -1.0
        } else {
            0.0
        };
        let g = if g.is_nan() {
            g
        } else {
            g.abs().max(GATE_FLOOR).sqrt() * sign
        };
        let scale = sigmoid_reference(g);
        let branch: Vec<f32> = value.iter().map(|v| scale * v).collect();
        let inv_c = inverse_rms_reference(&branch, eps);
        normed.extend(
            branch
                .iter()
                .zip(&norm_conv[span])
                .map(|(v, w)| (v * inv_c) * w),
        );
        gated.extend(branch);
    }
    (gated, normed)
}

/// [`ngram_conv_f32`] of one seat's run of rows (`gated`, `normed` and `stream` `[row][channels]`), its `history`
/// (`[(kernel - 1) * dilation][channels]`, oldest first) updated, `weights` BF16 bits `[channel][kernel]`.
#[allow(clippy::too_many_arguments)]
pub fn ngram_conv_reference(
    history: &mut [f32],
    gated: &[f32],
    normed: &[f32],
    stream: &mut [f32],
    weights: &[u16],
    channels: usize,
    kernel: usize,
    dilation: usize,
) {
    let held = (kernel - 1) * dilation;
    for row in 0..gated.len() / channels {
        for c in 0..channels {
            let current = normed[row * channels + c];
            let mut sum = 0.0_f32;
            for t in 0..kernel {
                let back = (kernel - 1 - t) * dilation;
                let operand = if back == 0 {
                    current
                } else {
                    history[(held - back) * channels + c]
                };
                let w = f32::from_bits(u32::from(weights[c * kernel + t]) << 16);
                sum += w * operand;
            }
            let out = gated[row * channels + c] + silu_reference(sum);
            stream[row * channels + c] += out;
        }
        history.copy_within(channels.., 0);
        history[(held - 1) * channels..]
            .copy_from_slice(&normed[row * channels..(row + 1) * channels]);
    }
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

    fn oracle_sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + tenta_numerics::tenta_exp(f64::from(-x)) as f32)
    }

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

    #[test]
    fn every_kernel_builds_and_the_conv_refuses_other_shapes() {
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            for q8 in [false, true] {
                let decode = ngram_iq4nl_decode_f32(target, q8).unwrap();
                assert_eq!(decode.descriptor.args.len(), 3 + 2 * usize::from(q8));
                assert!(decode.image.text().contains("bfe.s32"));
            }
            let gate = ngram_gate_f32(target).unwrap();
            assert_eq!(gate.descriptor.args.len(), 10);
            assert!(gate.image.text().contains("max.f32"));
            let conv = ngram_conv_f32(target, 4, 3, PageStride::Packed).unwrap();
            assert_eq!(conv.descriptor.name, "ngram_conv_f32_k4_d3");
            assert_eq!(conv.descriptor.args.len(), 11);
            // nine history rows read and written
            assert_eq!(conv.image.text().matches("st.global.f32").count(), 10);
        }
        assert!(ngram_conv_f32(Target::Sm89, 1, 3, PageStride::Packed).is_err());
        assert!(ngram_conv_f32(Target::Sm89, 4, 0, PageStride::Packed).is_err());
        assert_eq!(decode_launch_config(64 * 3).unwrap().grid, [24, 1, 1]);
        assert_eq!(conv_launch_config(5, 8192).unwrap().grid, [32, 5, 1]);
        assert!(conv_launch_config(0, 8192).is_none());
        assert_eq!(gate_launch_config(2, 4, 2048).unwrap().grid, [4, 2, 1]);
    }

    #[test]
    fn the_value_words_hold_ggmls_table() {
        let words = iq4_nl_words();
        for (i, v) in IQ4_NL_VALUES.iter().enumerate() {
            let byte = (words[i / 4] >> (8 * (i % 4))) as u8;
            assert_eq!(byte.cast_signed(), *v);
        }
    }

    #[test]
    fn the_decode_is_tenta_ngrams_bit_for_bit() {
        // sixteen table rows of 128 (Qwen4-35B-A3B's), scales of every kind: normal, subnormal, negative, zero
        let mut state = 0x1234_5678_u32;
        let mut row = vec![0_u8; 16 * 72];
        for (i, byte) in row.iter_mut().enumerate() {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *byte = (state >> 24) as u8;
            if i % 18 == 1 {
                // keep scales finite: no exponent of all ones
                *byte &= 0xfb;
            }
        }
        for (block, scale) in [0x0001_u16, 0x8000, 0x0000, 0xbc00].iter().enumerate() {
            row[block * 18..block * 18 + 2].copy_from_slice(&scale.to_le_bytes());
        }
        let ours = iq4nl_decode_reference(&row);
        for head in 0..16 {
            let mut theirs = vec![0.0_f32; 128];
            tenta_ngram::RowEncoding::Iq4Nl
                .decode(&row[head * 72..(head + 1) * 72], &mut theirs)
                .unwrap();
            for (j, value) in theirs.iter().enumerate() {
                assert_eq!(
                    ours[head * 128 + j].to_bits(),
                    value.to_bits(),
                    "head {head} element {j}"
                );
            }
        }
    }

    #[test]
    fn the_gate_answers_the_oracle_within_a_few_units() {
        let (hidden, branches) = (2048, 4);
        let width = hidden * branches;
        let eps = 1e-6;
        let keys = values(width, 3, 4.0);
        let value = values(hidden, 5, 2.0);
        let stream = values(width, 7, 9.0);
        let stored =
            |seed| -> Vec<f32> { values(width, seed, 0.2).iter().map(|w| 1.0 + w).collect() };
        let (wk, wq, wc) = (stored(11), stored(13), stored(17));
        let (gated, normed) =
            ngram_gate_reference(&keys, &value, &stream, [&wk, &wq, &wc], hidden, eps);
        // the oracle's `Ple::step` up to the convolution (lines 1153-1169)
        let nk = oracle_centred_rms(&keys, &wk, hidden, eps);
        let nq = oracle_centred_rms(&stream, &wq, hidden, eps);
        let root = (hidden as f32).sqrt();
        let mut want = Vec::new();
        for (key, query) in nk.chunks(hidden).zip(nq.chunks(hidden)) {
            let gate = tenta_reference::olmoe::dot(key, query) / root;
            let sign = if gate > 0.0 {
                1.0
            } else if gate < 0.0 {
                -1.0
            } else {
                0.0
            };
            let gate = if gate.is_nan() {
                gate
            } else {
                gate.abs().max(GATE_FLOOR).sqrt() * sign
            };
            let scale = oracle_sigmoid(gate);
            want.extend(value.iter().map(|v| scale * v));
        }
        let want_normed = oracle_centred_rms(&want, &wc, hidden, eps);
        for (i, ((g, w), (n, m))) in gated
            .iter()
            .zip(&want)
            .zip(normed.iter().zip(&want_normed))
            .enumerate()
        {
            assert!(
                (g - w).abs() <= 1e-5 * w.abs().max(1.0),
                "gated[{i}] {g} against {w}"
            );
            assert!(
                (n - m).abs() <= 1e-5 * m.abs().max(1.0),
                "normed[{i}] {n} against {m}"
            );
        }
    }

    /// **A NaN dot passes the floor**: one NaN in one branch's key makes that branch's gated and normed values NaN
    /// (the floor's `max` and a sign of 0 had answered `sigmoid(0)`, a plausible half), and every other branch keeps
    /// a clean run's bits.
    ///
    /// **Mutation caught:** the floor taken of a NaN (`g.abs().max(GATE_FLOOR)` unguarded).
    #[test]
    fn a_nan_in_one_branchs_key_reaches_that_branch_alone() {
        let (hidden, branches) = (2048, 4);
        let width = hidden * branches;
        let eps = 1e-6;
        let keys = values(width, 3, 4.0);
        let value = values(hidden, 5, 2.0);
        let stream = values(width, 7, 9.0);
        let stored =
            |seed| -> Vec<f32> { values(width, seed, 0.2).iter().map(|w| 1.0 + w).collect() };
        let (wk, wq, wc) = (stored(11), stored(13), stored(17));
        let (clean_g, clean_n) =
            ngram_gate_reference(&keys, &value, &stream, [&wk, &wq, &wc], hidden, eps);
        let mut poisoned = keys.clone();
        poisoned[hidden + 5] = f32::NAN;
        let (g, n) = ngram_gate_reference(&poisoned, &value, &stream, [&wk, &wq, &wc], hidden, eps);
        for branch in 0..branches {
            let span = branch * hidden..(branch + 1) * hidden;
            if branch == 1 {
                assert!(g[span.clone()].iter().all(|v| v.is_nan()), "gated");
                assert!(n[span].iter().all(|v| v.is_nan()), "normed");
            } else {
                for i in span {
                    assert_eq!(g[i].to_bits(), clean_g[i].to_bits(), "gated[{i}]");
                    assert_eq!(n[i].to_bits(), clean_n[i].to_bits(), "normed[{i}]");
                }
            }
        }
    }

    /// The oracle's convolution loop (`Ple::step`, lines 1170-1186) with `silu` given: the history grows from empty and
    /// a tap before the sequence is skipped.
    fn oracle_conv(
        rows: &[(Vec<f32>, Vec<f32>)],
        weights: &[f32],
        channels: usize,
        silu: fn(f32) -> f32,
    ) -> Vec<Vec<f32>> {
        let (kernel, dilation) = (4, 3);
        let mut conv_history: Vec<f32> = Vec::new();
        let mut outs = Vec::new();
        for (gated, normed) in rows {
            conv_history.extend_from_slice(normed);
            let present = conv_history.len() / channels;
            let mut out = gated.clone();
            for (channel, slot) in out.iter_mut().enumerate() {
                let mut sum = 0.0_f32;
                for tap in 0..kernel {
                    let back = (kernel - 1 - tap) * dilation;
                    let value = if back < present {
                        conv_history[(present - 1 - back) * channels + channel]
                    } else {
                        0.0
                    };
                    sum += weights[channel * kernel + tap] * value;
                }
                *slot += silu(sum);
            }
            let keep = ((kernel - 1) * dilation).min(present);
            conv_history.drain(..(present - keep) * channels);
            outs.push(out);
        }
        outs
    }

    #[test]
    fn the_convolution_is_the_oracles_from_a_zero_history() {
        let channels = 64;
        let (kernel, dilation) = (4, 3);
        let weights_bits: Vec<u16> = values(channels * kernel, 29, 1.5)
            .iter()
            .map(|w| (w.to_bits() >> 16) as u16)
            .collect();
        let weights: Vec<f32> = weights_bits
            .iter()
            .map(|b| f32::from_bits(u32::from(*b) << 16))
            .collect();
        let rows: Vec<(Vec<f32>, Vec<f32>)> = (0..14)
            .map(|r| (values(channels, 31 + r, 2.0), values(channels, 97 + r, 3.0)))
            .collect();
        // the kernel's definition: rows in one run, then the same rows one at a time and in uneven runs
        let mut history = vec![0.0_f32; 9 * channels];
        let gated: Vec<f32> = rows.iter().flat_map(|(g, _)| g.clone()).collect();
        let normed: Vec<f32> = rows.iter().flat_map(|(_, n)| n.clone()).collect();
        let mut stream = vec![0.0_f32; gated.len()];
        ngram_conv_reference(
            &mut history,
            &gated,
            &normed,
            &mut stream,
            &weights_bits,
            channels,
            kernel,
            dilation,
        );
        let exact = oracle_conv(&rows, &weights, channels, silu_reference);
        let close = oracle_conv(&rows, &weights, channels, |x| x * oracle_sigmoid(x));
        for (r, (want, near)) in exact.iter().zip(&close).enumerate() {
            for c in 0..channels {
                let got = stream[r * channels + c];
                assert_eq!(
                    got.to_bits(),
                    (0.0 + want[c]).to_bits(),
                    "row {r} channel {c}"
                );
                assert!((got - near[c]).abs() <= 1e-5 * near[c].abs().max(1.0));
            }
        }
        let mut split_history = vec![0.0_f32; 9 * channels];
        let mut split_stream = vec![0.0_f32; gated.len()];
        for (from, to) in [(0, 1), (1, 6), (6, 7), (7, 14)] {
            let span = from * channels..to * channels;
            ngram_conv_reference(
                &mut split_history,
                &gated[span.clone()],
                &normed[span.clone()],
                &mut split_stream[span],
                &weights_bits,
                channels,
                kernel,
                dilation,
            );
        }
        assert_eq!(split_stream, stream);
        assert_eq!(split_history, history);
    }
}
