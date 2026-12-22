// =============================================================================
// File: block.rs
// Description: Nano GDP convolution, rates and output gate over the consecutive tokens of a prompt block.
// Example: let launch = nano_gate_rows_grid(16, [98304, 98304, 6144, 98304])?;
// =============================================================================

//! A coordinator product of a prompt block writes `[tokens, rows]`, so each projection is one plane of its
//! own and a token's values are no longer one contiguous row. These programs read the planes. Each token has
//! the instructions of `nano_convolution`, `nano_rates` or `nano_gate`, in their order, so its values have
//! the bits of that many one-token launches. The bits of a NaN are not part of this.
//!
//! `nano_delta_f32` already takes a token count. Its rows are contiguous, as these programs write them.

use super::{emit_exp, emit_sigmoid, emit_tenta_softplus};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Most consecutive tokens of one block.
pub const MOST_TOKENS: usize = 16;

/// Output columns of the query, key and value planes of one token.
const PLANES: [u32; 3] = [3072, 9216, 4608];
const COLUMNS: u32 = PLANES[0] + PLANES[1] + PLANES[2];
/// Warps of 128 columns that end the query plane and the key planes.
const QUERY_WARPS: u32 = PLANES[0] / 128;
const KEY_WARPS: u32 = QUERY_WARPS + PLANES[1] / 128;

fn launch(tokens: usize, grid: [u32; 2]) -> Option<LaunchConfig> {
    (1..=MOST_TOKENS).contains(&tokens).then_some(LaunchConfig {
        grid: [grid[0], grid[1], 1],
        block: [32, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Exact byte views of the projection planes, filters, layer history and mixed rows, in binding order.
pub fn nano_convolution_rows_grid(tokens: usize, bytes: [usize; 4]) -> Option<LaunchConfig> {
    let shape = launch(tokens, [COLUMNS / 128, 1])?;
    (bytes == [67584 * tokens, 270336, 202752, 67584 * tokens]).then_some(shape)
}

/// Prepare consecutive GDP tokens. Bind the FP32 planes Q [tokens,3072], K [tokens,9216] and V
/// [tokens,4608] back to back, weights [16896,4] oldest first, mutable history [3,16896] newest first and
/// mixed output [tokens,16896], then the token count. One warp owns 128 columns of every token. It keeps the
/// three lags in registers and stores the history once, after the last token.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_convolution_rows(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_conv_rows")?;
    k.exact_block([32, 1, 1])?;
    for name in ["planes", "weights", "history", "mixed"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("tokens", ArgKind::U32)?;
    let x = k.ld_param("planes")?;
    let w = k.ld_param("weights")?;
    let h = k.ld_param("history")?;
    let y = k.ld_param("mixed")?;
    let n = k.ld_param("tokens")?;
    let [lane, group, index, start, pitch, at, tmp] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let step_bytes = k.reg(RegClass::B64);
    let [scale, total, other] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let values: [Reg; 4] = std::array::from_fn(|_| k.reg(RegClass::F32));
    // Four columns a lane, each with four taps and three lags.
    let taps: [Reg; 16] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let lags: [Reg; 12] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let [norm, key, again] = std::array::from_fn(|_| k.reg(RegClass::Pred));
    k.line(format!("setp.eq.u32 {again}, {n}, 0;"));
    k.line(format!("@{again} ret;"));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {group}, %ctaid.x;"));
    k.line(format!("setp.lt.u32 {norm}, {group}, {KEY_WARPS};"));
    k.line(format!("mad.lo.u32 {index}, {group}, 128, {lane};"));
    // The first column and the width of the warp's plane.
    k.line(format!("mov.u32 {start}, {};", PLANES[0] + PLANES[1]));
    k.line(format!("mov.u32 {pitch}, {};", PLANES[2]));
    k.line(format!("@{norm} mov.u32 {start}, {};", PLANES[0]));
    k.line(format!("@{norm} mov.u32 {pitch}, {};", PLANES[1]));
    k.line(format!("setp.lt.u32 {key}, {group}, {QUERY_WARPS};"));
    k.line(format!("@{key} mov.u32 {start}, 0;"));
    k.line(format!("@{key} mov.u32 {pitch}, {};", PLANES[0]));
    k.line(format!("sub.u32 {at}, {index}, {start};"));
    k.line(format!("mad.lo.u32 {at}, {start}, {n}, {at};"));
    k.line(format!("mad.wide.u32 {x}, {at}, 4, {x};"));
    k.line(format!("mul.wide.u32 {step_bytes}, {pitch}, 4;"));
    for (p, bytes) in [(w, 16), (h, 4), (y, 4)] {
        k.line(format!("mad.wide.u32 {p}, {index}, {bytes}, {p};"));
    }
    for step in 0..4 {
        for i in 0..4 {
            k.line(format!(
                "ld.global.f32 {}, [{w}+{}];",
                taps[4 * step + i],
                step * 512 + 12 - i * 4
            ));
        }
        for i in 0..3 {
            k.line(format!(
                "ld.global.f32 {}, [{h}+{}];",
                lags[3 * step + i],
                step * 128 + i * 67584
            ));
        }
    }
    k.label("token")?;
    k.line(format!("mov.f32 {total}, 0f00000000;"));
    for (step, dst) in values.iter().enumerate() {
        let row = k.reg(RegClass::F32);
        k.line(format!("ld.global.f32 {row}, [{x}+{}];", step * 128));
        let [newest, middle, oldest] = std::array::from_fn(|i| lags[3 * step + i]);
        k.line(format!("mov.f32 {dst}, 0f00000000;"));
        for (i, p) in [row, newest, middle, oldest].iter().enumerate() {
            let tap = taps[4 * step + i];
            k.line(format!("fma.rn.f32 {dst}, {p}, {tap}, {dst};"));
        }
        k.line(format!("mov.f32 {oldest}, {middle};"));
        k.line(format!("mov.f32 {middle}, {newest};"));
        k.line(format!("mov.f32 {newest}, {row};"));
        k.line(format!("neg.f32 {other}, {dst};"));
        let e = emit_exp(&mut k, other);
        k.line(format!("add.rn.f32 {e}, {e}, 0f3f800000;"));
        k.line(format!("div.rn.f32 {dst}, {dst}, {e};"));
        k.line(format!("fma.rn.f32 {total}, {dst}, {dst}, {total};"));
    }
    for distance in [16, 8, 4, 2, 1] {
        k.line(format!("mov.b32 {tmp}, {total};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {tmp}, {tmp}, {distance}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {other}, {tmp};"));
        k.line(format!("add.rn.f32 {total}, {total}, {other};"));
    }
    k.line(format!("add.rn.f32 {total}, {total}, 0f358637bd;"));
    k.line(format!("sqrt.rn.f32 {scale}, {total};"));
    for (i, p) in values.iter().enumerate() {
        k.line(format!("@{norm} div.rn.f32 {p}, {p}, {scale};"));
        k.line(format!("st.global.f32 [{y}+{}], {p};", i * 128));
    }
    k.line(format!("add.u64 {x}, {x}, {step_bytes};"));
    k.line(format!("add.u64 {y}, {y}, {};", 4 * COLUMNS));
    k.line(format!("sub.u32 {n}, {n}, 1;"));
    k.line(format!("setp.ne.u32 {again}, {n}, 0;"));
    k.line(format!("@{again} bra token;"));
    for step in 0..4 {
        for i in 0..3 {
            k.line(format!(
                "st.global.f32 [{h}+{}], {};",
                step * 128 + i * 67584,
                lags[3 * step + i]
            ));
        }
    }
    k.line("ret;");
    k.finish()
}

/// Exact byte views of the beta and alpha planes, the layer's 48 gains and the rate rows.
pub fn nano_rates_rows_grid(tokens: usize, bytes: [usize; 3]) -> Option<LaunchConfig> {
    let shape = launch(tokens, [3, tokens as u32])?;
    (bytes == [384 * tokens, 192, 384 * tokens]).then_some(shape)
}

/// `nano_rates` for every token of a block. Bind beta [tokens,72] and alpha [tokens,24] back to back, the
/// gains [48] and the rate rows [tokens,96], then the token count.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_rates_rows(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_rates_rows")?;
    k.exact_block([32, 1, 1])?;
    for name in ["projected", "gains", "rates"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("tokens", ArgKind::U32)?;
    let src = k.ld_param("projected")?;
    let gains = k.ld_param("gains")?;
    let out = k.ld_param("rates")?;
    let n = k.ld_param("tokens")?;
    let [lane, token, slot, at, to] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [raw, value] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let [x, y, z] = std::array::from_fn(|_| k.reg(RegClass::F64));
    let [decay, good, finite] = std::array::from_fn(|_| k.reg(RegClass::Pred));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {slot}, %ctaid.x;"));
    k.line(format!("mov.u32 {token}, %ctaid.y;"));
    k.line(format!("mad.lo.u32 {slot}, {slot}, 32, {lane};"));
    k.line(format!("mad.lo.u32 {to}, {token}, 96, {slot};"));
    k.line(format!("mad.wide.u32 {out}, {to}, 4, {out};"));
    k.line(format!("setp.lt.u32 {decay}, {slot}, 24;"));
    // Slots 0 to 23 read the token's alphas, which start after every beta.
    k.line(format!("mad.lo.u32 {at}, {token}, 24, {slot};"));
    k.line(format!("mad.lo.u32 {at}, {n}, 72, {at};"));
    k.line(format!("sub.u32 {to}, {slot}, 24;"));
    k.line(format!("@!{decay} mad.lo.u32 {at}, {token}, 72, {to};"));
    k.line(format!("mad.wide.u32 {src}, {at}, 4, {src};"));
    k.line(format!("ld.global.f32 {raw}, [{src}];"));
    k.line(format!("testp.finite.f32 {good}, {raw};"));
    k.line(format!("cvt.f64.f32 {x}, {raw};"));
    k.line(format!("@{decay} bra decay_row;"));
    emit_sigmoid(&mut k, x, y, "B")?;
    k.line("bra round_row;");
    k.label("decay_row")?;
    k.line(format!("mad.wide.u32 {gains}, {slot}, 4, {gains};"));
    k.line(format!("ld.global.f32 {raw}, [{gains}];"));
    k.line(format!("cvt.f64.f32 {z}, {raw};"));
    k.line(format!("add.rn.f64 {x}, {x}, {z};"));
    emit_tenta_softplus(&mut k, x, y)?;
    k.line(format!("ld.global.f32 {raw}, [{gains}+96];"));
    k.line(format!("cvt.f64.f32 {z}, {raw};"));
    k.line(format!("mul.rn.f64 {y}, {z}, {y};"));
    k.label("round_row")?;
    k.line(format!("cvt.rn.f32.f64 {value}, {y};"));
    k.line(format!("testp.finite.f32 {finite}, {value};"));
    k.line(format!("and.pred {good}, {good}, {finite};"));
    k.line(format!("@!{good} mov.f32 {value}, 0f7fc00000;"));
    k.line(format!("st.global.f32 [{out}], {value};"));
    k.line("ret;");
    k.finish()
}

/// Exact byte views of the GDP results, their gates, the norm gain and the gated rows.
pub fn nano_gate_rows_grid(tokens: usize, bytes: [usize; 4]) -> Option<LaunchConfig> {
    let shape = launch(tokens, [24, tokens as u32])?;
    (bytes == [6144 * tokens, 6144 * tokens, 6144, 6144 * tokens]).then_some(shape)
}

/// `nano_gate` for every token of a block. Bind result, gate and out as [tokens,24,64] and the gain as
/// [24,64]. The output must not overlap the other views.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_gate_rows(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_gate_rows")?;
    k.exact_block([32, 1, 1])?;
    for name in ["result", "gate", "gain", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    let src = k.ld_param("result")?;
    let gate = k.ld_param("gate")?;
    let gain = k.ld_param("gain")?;
    let out = k.ld_param("out")?;
    let [lane, slot, at, low, high] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let raw = k.reg(RegClass::F32);
    let [g, s, total, other] = std::array::from_fn(|_| k.reg(RegClass::F64));
    let cells: [Reg; 2] = std::array::from_fn(|_| k.reg(RegClass::F64));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {slot}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {slot}, {slot}, 64, {lane};"));
    k.line(format!("mov.u32 {at}, %ctaid.y;"));
    k.line(format!("mad.lo.u32 {at}, {at}, 1536, {slot};"));
    k.line(format!("mad.wide.u32 {gain}, {slot}, 4, {gain};"));
    for p in [src, gate, out] {
        k.line(format!("mad.wide.u32 {p}, {at}, 4, {p};"));
    }
    for (i, a) in cells.iter().enumerate() {
        k.line(format!("ld.global.f32 {raw}, [{gate}+{}];", 128 * i));
        k.line(format!("cvt.f64.f32 {g}, {raw};"));
        emit_sigmoid(&mut k, g, s, ["L", "H"][i])?;
        k.line(format!("ld.global.f32 {raw}, [{src}+{}];", 128 * i));
        k.line(format!("cvt.f64.f32 {a}, {raw};"));
        k.line(format!("mul.rn.f64 {a}, {a}, {g};"));
        k.line(format!("mul.rn.f64 {a}, {a}, {s};"));
    }
    k.line(format!("mul.rn.f64 {total}, {}, {};", cells[0], cells[0]));
    k.line(format!("mul.rn.f64 {other}, {}, {};", cells[1], cells[1]));
    k.line(format!("add.rn.f64 {total}, {total}, {other};"));
    for d in [16, 8, 4, 2, 1] {
        k.line(format!("mov.b64 {{{low}, {high}}}, {total};"));
        for part in [low, high] {
            k.line(format!(
                "shfl.sync.bfly.b32 {part}, {part}, {d}, 0x1f, 0xffffffff;"
            ));
        }
        k.line(format!("mov.b64 {other}, {{{low}, {high}}};"));
        k.line(format!("add.rn.f64 {total}, {total}, {other};"));
    }
    k.line(format!("mul.rn.f64 {total}, {total}, 0d3F90000000000000;"));
    k.line(format!(
        "add.rn.f64 {total}, {total}, 0d{:016X};",
        1e-5_f64.to_bits()
    ));
    k.line(format!("sqrt.rn.f64 {total}, {total};"));
    for (i, a) in cells.iter().enumerate() {
        k.line(format!("ld.global.f32 {raw}, [{gain}+{}];", 128 * i));
        k.line(format!("cvt.f64.f32 {g}, {raw};"));
        k.line(format!("div.rn.f64 {a}, {a}, {total};"));
        k.line(format!("mul.rn.f64 {a}, {a}, {g};"));
        k.line(format!("cvt.rn.f32.f64 {raw}, {a};"));
        k.line(format!("st.global.f32 [{out}+{}], {raw};", 128 * i));
    }
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
mod tests;
