// =============================================================================
// File: recurrence_runs.rs
// Description: The recurrence kernels of `recurrence.rs` for runs of different lengths and for a run whose output
//              window and state are somewhere else than the ones it starts from (a speculative verify pass, whose
//              real state must stay the state before the run until the host says how much of it to keep):
//              `conv_silu_runs_f32` and `delta_rule_runs_f32`. A run is `counts[seat]` consecutive rows from
//              `starts[seat]`; its first token reads the window and state at `slots[seat]` of the input buffers, every
//              later token the ones the run wrote at `slots_out[seat]` of the output buffers. With the same buffers and
//              slots on both sides, and `starts` and `counts` of a uniform step, a run is the original kernels' token
//              loop operation for operation.
// Example: delta_rule_runs_f32(Target::Sm121a, 128)?
// =============================================================================

use super::elementwise::emit_exp;
use super::elementwise::emit_ln;
use super::recurrence::{
    OutputGate, PageStride, StateFormat, block_sum, emit_gate_value, emit_page,
};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, RegClass};
use crate::kernel::{ArgKind, Target};

/// Builds `conv_silu_runs_f32`: `conv_silu_f32` over runs.
///
/// # Errors
/// Only a builder error.
pub fn conv_silu_runs_f32(target: Target, pages: PageStride) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "conv_silu_runs_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in [
        "mixed",
        "window",
        "window_out",
        "slots",
        "slots_out",
        "starts",
        "counts",
        "weights",
        "out",
    ] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["kernel", "channels", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (mixed, window, window_out, slots, slots_out, starts, counts, weights, out) = (
        k.ld_param("mixed")?,
        k.ld_param("window")?,
        k.ld_param("window_out")?,
        k.ld_param("slots")?,
        k.ld_param("slots_out")?,
        k.ld_param("starts")?,
        k.ld_param("counts")?,
        k.ld_param("weights")?,
        k.ld_param("out")?,
    );
    let (kernel, channels, m) = (
        k.ld_param("kernel")?,
        k.ld_param("channels")?,
        k.ld_param("m")?,
    );
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let rd = |b: &mut KernelBuilder| b.reg(RegClass::B64);
    let f = |b: &mut KernelBuilder| b.reg(RegClass::F32);
    let (tid, gid, total, row, c, slot, t, widx, last, tok, ro, tokens, first, slot_out) = (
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
    let (a, wptr, wtp, wptr0, wtp0) = (rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k));
    let (rptr, rptr0, out_ptr0) = (rd(&mut k), rd(&mut k), rd(&mut k));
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
    k.line(format!("mad.wide.u32 {a}, {row}, 4, {slots_out};"));
    k.line(format!("ld.global.u32 {slot_out}, [{a}];"));
    k.line(format!("mad.wide.u32 {a}, {row}, 4, {starts};"));
    k.line(format!("ld.global.u32 {first}, [{a}];"));
    k.line(format!("mad.wide.u32 {a}, {row}, 4, {counts};"));
    k.line(format!("ld.global.u32 {tokens}, [{a}];"));
    let window = emit_page(&mut k, pages, slot, window);
    let window_out = emit_page(&mut k, pages, slot_out, window_out);
    // window element (slot, tap, c) at ((slot * kernel + tap) * channels + c); weights at c * kernel + tap
    k.line(format!("mul.lo.u32 {widx}, {slot}, {kernel};"));
    k.line(format!("mad.lo.u32 {widx}, {widx}, {channels}, {c};"));
    k.line(format!("mad.wide.u32 {rptr0}, {widx}, 4, {window};"));
    k.line(format!("mul.lo.u32 {t}, {slot_out}, {kernel};"));
    k.line(format!("mad.lo.u32 {t}, {t}, {channels}, {c};"));
    k.line(format!("mad.wide.u32 {out_ptr0}, {t}, 4, {window_out};"));
    k.line(format!("mul.lo.u32 {t}, {c}, {kernel};"));
    k.line(format!("mad.wide.u32 {wtp0}, {t}, 4, {weights};"));
    k.line(format!("sub.u32 {last}, {kernel}, 1;"));
    k.line(format!("mov.u32 {tok}, 0;"));
    k.label("token_loop")?;
    k.line(format!("mul.wide.u32 {a}, {channels}, 4;")); // byte stride of one tap
    // the first token of a run reads the window it starts from; every later one reads what the run wrote
    k.line(format!("mov.b64 {wptr}, {out_ptr0};"));
    k.line(format!("mov.b64 {rptr}, {rptr0};"));
    k.line(format!("mov.b64 {wptr0}, {out_ptr0};"));
    k.line(format!("mov.b64 {wtp}, {wtp0};"));
    k.line(format!("mov.b32 {acc}, 0f00000000;"));
    k.line(format!("mov.u32 {t}, 0;"));
    k.line(format!("add.u32 {ro}, {first}, {tok};"));
    k.label("taps")?;
    k.line(format!("setp.ge.u32 {more}, {t}, {last};"));
    k.line(format!("@{more} bra taps_done;"));
    let next = rd(&mut k);
    k.line(format!("add.u64 {next}, {rptr}, {a};"));
    k.line(format!("ld.global.f32 {v}, [{next}];"));
    k.line(format!("st.global.f32 [{wptr}], {v};"));
    k.line(format!("ld.global.f32 {wt}, [{wtp}];"));
    k.line(format!("mul.rn.f32 {term}, {v}, {wt};"));
    k.line(format!("add.rn.f32 {acc}, {acc}, {term};"));
    k.line(format!("mov.b64 {rptr}, {next};"));
    k.line(format!("add.u64 {wptr}, {wptr}, {a};"));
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
    k.line(format!("mov.b64 {rptr0}, {out_ptr0};"));
    k.line(format!("setp.lt.u32 {more}, {tok}, {tokens};"));
    k.line(format!("@{more} bra token_loop;"));
    k.line("ret;");
    k.finish()
}

/// Builds `delta_rule_runs_f32_w<width>`: `delta_rule_f32` over runs.
///
/// # Errors
/// [`EmitError::BadOperand`] for an unsupported width, or a builder error.
pub fn delta_rule_runs_f32(target: Target, width: u32) -> Result<PtxKernel, EmitError> {
    delta_rule_runs_f32_in(
        target,
        width,
        StateFormat::F32,
        OutputGate::Silu,
        PageStride::Packed,
    )
}

/// [`delta_rule_runs_f32`] over a state stored in `format`, its output gate `gate`.
///
/// # Errors
/// As [`delta_rule_runs_f32`].
pub fn delta_rule_runs_f32_in(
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
            "delta_rule_runs_f32_w{width}{}{}",
            format.suffix(),
            gate.suffix()
        ),
    )?;
    k.exact_block([width, 1, 1])?;
    k.shared(128 + 2 * width * 4, 0);
    for name in [
        "conv_out",
        "z",
        "alpha",
        "beta",
        "dt_bias",
        "a",
        "norm",
        "state",
        "state_out",
        "slots",
        "slots_out",
        "starts",
        "counts",
        "out",
    ] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["value_heads", "key_heads", "m", "coef_stride"] {
        k.param(name, ArgKind::U32)?;
    }
    for name in ["eps", "scale"] {
        k.param(name, ArgKind::F32)?;
    }
    let (
        conv_out,
        z,
        alpha,
        beta,
        dt_bias,
        a_in,
        norm,
        state,
        state_out,
        slots,
        slots_out,
        starts,
        counts,
        out,
    ) = (
        k.ld_param("conv_out")?,
        k.ld_param("z")?,
        k.ld_param("alpha")?,
        k.ld_param("beta")?,
        k.ld_param("dt_bias")?,
        k.ld_param("a")?,
        k.ld_param("norm")?,
        k.ld_param("state")?,
        k.ld_param("state_out")?,
        k.ld_param("slots")?,
        k.ld_param("slots_out")?,
        k.ld_param("starts")?,
        k.ld_param("counts")?,
        k.ld_param("out")?,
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
    let (
        seat,
        tok,
        j,
        lane,
        wid,
        head,
        row,
        key_head,
        channels,
        key_span,
        slot,
        idx,
        tmp,
        tokens,
        first,
        slot_out,
    ) = (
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
    let (ad, sbase, sp, sp_src) = (rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k));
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
    k.line(format!("mad.wide.u32 {ad}, {seat}, 4, {starts};"));
    k.line(format!("ld.global.u32 {first}, [{ad}];"));
    k.line(format!("mad.wide.u32 {ad}, {seat}, 4, {counts};"));
    k.line(format!("ld.global.u32 {tokens}, [{ad}];"));
    k.line(format!("mov.u32 {tok}, 0;"));
    k.label("token_loop")?;
    k.line(format!("add.u32 {row}, {first}, {tok};"));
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
    // gate, decay, beta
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
    // state column of this thread: state + ((slot * vh + head) * width * width + j) * 4, stride width * 4
    // The run's output state is `sp`; its first token reads the state it starts from (`sp_src`), every later one
    // reads what the run wrote, so a run whose output state is elsewhere leaves its input state as it was.
    k.line(format!("mad.wide.u32 {ad}, {seat}, 4, {slots_out};"));
    k.line(format!("ld.global.u32 {slot_out}, [{ad}];"));
    let state_out = emit_page(&mut k, pages, slot_out, state_out);
    k.line(format!("mad.lo.u32 {idx}, {slot_out}, {vh}, {head};"));
    k.line(format!("mul.wide.u32 {sp}, {idx}, {};", width * width));
    k.line(format!("cvt.u64.u32 {ad}, {j};"));
    k.line(format!("add.u64 {sp}, {sp}, {ad};"));
    k.line(format!("shl.b64 {sp}, {sp}, {};", format.shift()));
    k.line(format!("add.u64 {sp}, {sp}, {state_out};"));
    k.line(format!("mad.wide.u32 {ad}, {seat}, 4, {slots};"));
    k.line(format!("ld.global.u32 {slot}, [{ad}];"));
    let state = emit_page(&mut k, pages, slot, state);
    k.line(format!("mad.lo.u32 {idx}, {slot}, {vh}, {head};"));
    k.line(format!("mul.wide.u32 {sp_src}, {idx}, {};", width * width));
    k.line(format!("cvt.u64.u32 {ad}, {j};"));
    k.line(format!("add.u64 {sp_src}, {sp_src}, {ad};"));
    k.line(format!("shl.b64 {sp_src}, {sp_src}, {};", format.shift()));
    k.line(format!("add.u64 {sp_src}, {sp_src}, {state};"));
    let first_token = k.reg(RegClass::Pred);
    k.line(format!("setp.eq.u32 {first_token}, {tok}, 0;"));
    k.line(format!("@!{first_token} mov.u64 {sp_src}, {sp};"));
    let more = k.reg(RegClass::Pred);
    // The state column is read once into registers, updated there and written once.
    let o = super::recurrence::emit_state_passes(
        &mut k, width, sp_src, sp, sbase, decay, vv, bs, format,
    );
    // RMS norm of the head output, gain, output gate
    k.line(format!("mul.rn.f32 {term}, {o}, {o};"));
    let total_o = block_sum(&mut k, term, 2, warps, ids);
    let (wf, inv, gain, zv) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k));
    k.line(format!("mov.b32 {wf}, 0f{:08X};", (width as f32).to_bits()));
    k.line(format!("div.rn.f32 {inv}, {total_o}, {wf};"));
    k.line(format!("add.rn.f32 {inv}, {inv}, {eps};"));
    k.line(format!("sqrt.rn.f32 {inv}, {inv};"));
    k.line(format!("div.rn.f32 {inv}, 0f3F800000, {inv};"));
    k.line(format!("mad.wide.u32 {ad}, {j}, 4, {norm};"));
    k.line(format!("ld.global.f32 {gain}, [{ad}];"));
    k.line(format!("mul.rn.f32 {o}, {o}, {inv};"));
    k.line(format!("mul.rn.f32 {o}, {o}, {gain};"));
    // z / out element: (row * value_heads + head) * width + j
    k.line(format!("mad.lo.u32 {idx}, {row}, {vh}, {head};"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, {width}, {j};"));
    k.line(format!("mad.wide.u32 {ad}, {idx}, 4, {z};"));
    k.line(format!("ld.global.f32 {zv}, [{ad}];"));
    k.line(format!("neg.f32 {x}, {zv};"));
    let ez = emit_exp(&mut k, x);
    k.line(format!("add.rn.f32 {ez}, {ez}, 0f3F800000;"));
    k.line(format!("div.rn.f32 {ez}, 0f3F800000, {ez};"));
    emit_gate_value(&mut k, gate, zv, zv, ez);
    k.line(format!("mul.rn.f32 {o}, {o}, {zv};"));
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
