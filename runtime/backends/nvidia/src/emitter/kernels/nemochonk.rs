// =============================================================================
// File: nemochonk.rs
// Description: Nano GDP rates, decay, delta corrections and output gate for one seat.
// Example: nano_delta_f32(Target::Sm86, 24)?
// =============================================================================

use super::elementwise::emit_exp;
use super::graph_program::{emit_tenta_exp, emit_tenta_softplus};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

pub mod block;
pub mod residual;

/// One warp owns one complete state row. Each lane holds four contiguous keys.
pub fn nano_delta_grid(heads: u32) -> Option<LaunchConfig> {
    (1..=24).contains(&heads).then_some(LaunchConfig {
        grid: [heads.saturating_mul(64), 1, 1],
        block: [32, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

fn dot(k: &mut KernelBuilder, s: [Reg; 4], x: [Reg; 4]) -> Reg {
    let a = k.reg(RegClass::F32);
    let b = k.reg(RegClass::F32);
    k.line(format!("mul.rn.f32 {a}, {}, {};", s[0], x[0]));
    for i in 1..4 {
        k.line(format!("fma.rn.f32 {a}, {}, {}, {a};", s[i], x[i]));
    }
    let bits = k.reg(RegClass::B32);
    for d in [16, 8, 4, 2, 1] {
        k.line(format!("mov.b32 {bits}, {a};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {bits}, {bits}, {d}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {b}, {bits};"));
        k.line(format!("add.rn.f32 {a}, {a}, {b};"));
    }
    a
}

/// A contiguous sequence with pre-normalized Q and keys. Bind disjoint FP32
/// mixed [tokens,704*heads], rates [tokens,4*heads], mutable state [heads,64,128],
/// output [tokens,heads,64] and a u32 token count. The projection planes
/// are Q,K0,K1,K2,V0,V1,V2. Rates are log decay followed by three betas.
/// Use the matching head count for both the module and its launch grid.
///
/// # Errors
/// Invalid local head count or PTX construction failure.
pub fn nano_delta_f32(target: Target, heads: u32) -> Result<PtxKernel, EmitError> {
    let grid = nano_delta_grid(heads).ok_or(EmitError::BadOperand("Nano GDP local heads"))?;
    let mut k = KernelBuilder::new(target, "nano_delta_f32")?;
    k.exact_block(grid.block)?;
    for name in ["mixed", "rates", "state", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("tokens", ArgKind::U32)?;
    let x = k.ld_param("mixed")?;
    let r = k.ld_param("rates")?;
    let s = k.ld_param("state")?;
    let y = k.ld_param("out")?;
    let n = k.ld_param("tokens")?;
    let [lane, row, h, off] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [q, v] = std::array::from_fn(|_| k.reg(RegClass::B64));
    let [leader, again] = std::array::from_fn(|_| k.reg(RegClass::Pred));
    let cells: [Reg; 4] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let keys: [Reg; 4] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let [rate, val] = std::array::from_fn(|_| k.reg(RegClass::F32));
    k.line(format!("setp.eq.u32 {again}, {n}, 0;"));
    k.line(format!("@{again} ret;"));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("setp.eq.u32 {leader}, {lane}, 0;"));
    k.line(format!("shr.u32 {h}, {row}, 6;"));
    k.line(format!("mad.lo.u32 {off}, {row}, 32, {lane};"));
    k.line(format!("mad.wide.u32 {s}, {off}, 16, {s};"));
    k.line(format!("mad.lo.u32 {off}, {h}, 32, {lane};"));
    k.line(format!("mad.wide.u32 {q}, {off}, 16, {x};"));
    k.line(format!("mad.wide.u32 {v}, {row}, 4, {x};"));
    k.line(format!("mad.wide.u32 {r}, {h}, 4, {r};"));
    k.line(format!("mad.wide.u32 {y}, {row}, 4, {y};"));
    for (i, c) in cells.iter().enumerate() {
        k.line(format!("ld.global.f32 {c}, [{s}+{}];", 4 * i));
    }
    k.label("token")?;
    k.line(format!("ld.global.f32 {rate}, [{r}];"));
    // The common polynomial clamps at -87. Halve only in the tail so
    // subnormal decay and underflow remain representable after squaring.
    let tail = k.reg(RegClass::Pred);
    k.line(format!(
        "setp.lt.f32 {tail}, {rate}, 0f{:08X};",
        (-87.0_f32).to_bits()
    ));
    k.line(format!("@{tail} mul.rn.f32 {rate}, {rate}, 0f3F000000;"));
    let decay = emit_exp(&mut k, rate);
    k.line(format!("@{tail} mul.rn.f32 {decay}, {decay}, {decay};"));
    for c in cells {
        k.line(format!("mul.rn.f32 {c}, {c}, {decay};"));
    }
    for plane in [1, 2, 3, 0] {
        for (i, key) in keys.iter().enumerate() {
            let at = plane * heads * 512 + 4 * i as u32;
            k.line(format!("ld.global.f32 {key}, [{q}+{at}];"));
        }
        let sum = dot(&mut k, cells, keys);
        if plane == 0 {
            k.line(format!(
                "mul.rn.f32 {sum}, {sum}, 0f{:08X};",
                (1.0_f32 / 128.0_f32.sqrt()).to_bits()
            ));
            k.line(format!("@{leader} st.global.f32 [{y}], {sum};"));
        } else {
            k.line(format!(
                "ld.global.f32 {val}, [{v}+{}];",
                heads * (2048 + 256 * (plane - 1))
            ));
            k.line(format!(
                "ld.global.f32 {rate}, [{r}+{}];",
                plane * heads * 4
            ));
            k.line(format!("sub.rn.f32 {val}, {val}, {sum};"));
            k.line(format!("mul.rn.f32 {val}, {val}, {rate};"));
            for (c, key) in cells.into_iter().zip(keys) {
                k.line(format!("fma.rn.f32 {c}, {key}, {val}, {c};"));
            }
        }
    }
    for (ptr, bytes) in [(q, 2816), (v, 2816), (r, 16), (y, 256)] {
        k.line(format!("add.u64 {ptr}, {ptr}, {};", heads * bytes));
    }
    k.line(format!("sub.u32 {n}, {n}, 1;"));
    k.line(format!("setp.ne.u32 {again}, {n}, 0;"));
    k.line(format!("@{again} bra token;"));
    for (i, c) in cells.iter().enumerate() {
        k.line(format!("st.global.f32 [{s}+{}], {c};", 4 * i));
    }
    k.line("ret;");
    k.finish()
}

/// One causal query over the local, compacted index prefix. Empty ranks
/// participate in selection without launching this program.
pub fn nano_index_grid(visible: u32) -> Option<LaunchConfig> {
    (1..=1 << 20).contains(&visible).then_some(LaunchConfig {
        grid: [visible, 1, 1],
        block: [32, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Score normalized, unit-scale E4M3 index rows. Bind the compact local
/// prefix [visible,128], four FP32 queries [4,128], four signed FP32
/// weights and a disjoint FP32 result [visible]. Reject nonfinite results
/// before merging the local candidates.
/// # Errors
/// Invalid PTX program.
pub fn nano_index_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_index_f32")?;
    k.exact_block([32, 1, 1])?;
    for name in ["index_rows", "queries", "weights", "scores"] {
        k.param(name, ArgKind::Ptr)?;
    }
    let base = k.ld_param("index_rows")?;
    let q = k.ld_param("queries")?;
    let w = k.ld_param("weights")?;
    let out = k.ld_param("scores")?;
    let [lane, row, off, code] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [value, weight, score] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let pred = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {off}, {row}, 32, {lane};"));
    k.line(format!("mad.wide.u32 {base}, {off}, 4, {base};"));
    k.line(format!("mad.wide.u32 {q}, {lane}, 16, {q};"));
    k.line(format!("mad.wide.u32 {out}, {row}, 4, {out};"));
    k.line(format!("ld.global.u32 {code}, [{base}];"));
    let keys = std::array::from_fn(|_| {
        let v = k.reg(RegClass::F32);
        super::kv_e4m3::emit_e4m3_decode(&mut k, v, code);
        k.line(format!("shr.u32 {code}, {code}, 8;"));
        v
    });
    k.line(format!("mov.f32 {score}, 0f00000000;"));
    for head in 0..4 {
        let query = std::array::from_fn(|i| {
            let v = k.reg(RegClass::F32);
            k.line(format!("ld.global.f32 {v}, [{q}+{}];", head * 512 + i * 4));
            v
        });
        let s = dot(&mut k, query, keys);
        k.line(format!("testp.finite.f32 {pred}, {s};"));
        k.line(format!("max.f32 {value}, {s}, 0f00000000;"));
        k.line(format!("@!{pred} mov.f32 {value}, 0f7fc00000;"));
        k.line(format!("ld.global.f32 {weight}, [{w}+{}];", head * 4));
        k.line(format!(
            "mul.rn.f32 {weight}, {weight}, 0f{:08x};",
            512f32.sqrt().recip().to_bits()
        ));
        k.line(format!("fma.rn.f32 {score}, {value}, {weight}, {score};"));
    }
    k.line(format!("setp.eq.u32 {pred}, {lane}, 0;"));
    k.line(format!("@{pred} st.global.f32 [{out}], {score};"));
    k.finish()
}

/// Nonempty compact selection. Each independent warp returns 256 weighted
/// sums, the peak and the mass for at most 32 positions in one query head.
/// Pass byte lengths in key, value, query, row and output order. Bind
/// disjoint output storage and use the same precision when loading the kernel.
pub fn nano_partial_grid(
    selected: u32,
    capacity: u32,
    half: bool,
    buffers: [usize; 5],
) -> Option<LaunchConfig> {
    if !(1..=1 << 20).contains(&capacity) || !(1..=capacity.min(2048)).contains(&selected) {
        return None;
    }
    let tiles = selected.div_ceil(32);
    let plane = capacity as usize * if half { 512 } else { 256 };
    let needs = [
        plane,
        plane,
        16 * 256 * 4,
        selected as usize * 4,
        tiles as usize * 16 * 258 * 4,
    ];
    buffers
        .into_iter()
        .zip(needs)
        .all(|(available, required)| available >= required)
        .then_some(LaunchConfig {
            grid: [tiles, 16, 1],
            block: [32, 1, 1],
            dynamic_shared_bytes: 0,
        })
}

/// Read FP8 target planes or native MTP half planes, both in [capacity,256].
/// Input rows name compact rank positions in chronological order. Query is
/// [16,256]. The last two words of each partial precede no implicit padding.
/// The caller must reject any nonfinite partial or nonpositive mass.
pub fn nano_partial(target: Target, half: bool) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_partial")?;
    k.exact_block([32, 1, 1])?;
    for name in ["keys", "values", "queries", "rows", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["selected", "capacity"] {
        k.param(name, ArgKind::U32)?;
    }
    let keys = k.ld_param("keys")?;
    let values = k.ld_param("values")?;
    let queries = k.ld_param("queries")?;
    let rows = k.ld_param("rows")?;
    let out = k.ld_param("out")?;
    let n = k.ld_param("selected")?;
    let cap = k.ld_param("capacity")?;
    let [lane, tile, head, off, idx, pos, count, tmp] =
        std::array::from_fn(|_| k.reg(RegClass::B32));
    let [key, value] = std::array::from_fn(|_| k.reg(RegClass::B64));
    let [bad, again, first] = std::array::from_fn(|_| k.reg(RegClass::Pred));
    let [peak, mass, score, other, next, delta, decoded] =
        std::array::from_fn(|_| k.reg(RegClass::F32));
    let q: [Reg; 8] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let sums: [Reg; 8] = std::array::from_fn(|_| k.reg(RegClass::F32));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {tile}, %ctaid.x;"));
    k.line(format!("mov.u32 {head}, %ctaid.y;"));
    k.line(format!("mov.u32 {tmp}, %nctaid.x;"));
    k.line(format!("mad.lo.u32 {off}, {head}, {tmp}, {tile};"));
    k.line(format!("mad.wide.u32 {out}, {off}, 1032, {out};"));
    k.line(format!("mad.wide.u32 {out}, {lane}, 4, {out};"));
    k.line(format!("mad.lo.u32 {off}, {head}, 256, {lane};"));
    k.line(format!("mad.wide.u32 {queries}, {off}, 4, {queries};"));
    for i in 0..8 {
        k.line(format!("ld.global.f32 {}, [{queries}+{}];", q[i], 128 * i));
        k.line(format!("mov.f32 {}, 0f00000000;", sums[i]));
    }
    k.line(format!("mov.f32 {peak}, 0fff7fffff;"));
    k.line(format!("mov.f32 {mass}, 0f00000000;"));
    k.line(format!("shl.b32 {idx}, {tile}, 5;"));
    k.line(format!("mad.wide.u32 {rows}, {idx}, 4, {rows};"));
    k.line(format!("sub.u32 {count}, {n}, {idx};"));
    k.line(format!("min.u32 {count}, {count}, 32;"));
    k.line("next_row:");
    k.line(format!("ld.global.u32 {pos}, [{rows}];"));
    k.line(format!("setp.ge.u32 {bad}, {pos}, {cap};"));
    k.line(format!("@{bad} bra invalid;"));
    k.line(format!("mad.lo.u32 {off}, {pos}, 256, {lane};"));
    let width = if half { 2 } else { 1 };
    for (ptr, base) in [(key, keys), (value, values)] {
        k.line(format!("mad.wide.u32 {ptr}, {off}, {width}, {base};"));
    }
    let load = |k: &mut KernelBuilder, ptr: Reg, i: usize| {
        let at = i * 32 * width;
        if half {
            let h = k.reg(RegClass::B16);
            k.line(format!("ld.global.u16 {h}, [{ptr}+{at}];"));
            k.line(format!("cvt.f32.f16 {decoded}, {h};"));
        } else {
            k.line(format!("ld.global.u8 {tmp}, [{ptr}+{at}];"));
            super::kv_e4m3::emit_e4m3_decode(k, decoded, tmp);
        }
    };
    k.line(format!("mov.f32 {score}, 0f00000000;"));
    for (i, x) in q.iter().enumerate() {
        load(&mut k, key, i);
        k.line(format!("fma.rn.f32 {score}, {x}, {decoded}, {score};"));
    }
    for d in [16, 8, 4, 2, 1] {
        k.line(format!("mov.b32 {tmp}, {score};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {tmp}, {tmp}, {d}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {other}, {tmp};"));
        k.line(format!("add.rn.f32 {score}, {score}, {other};"));
    }
    k.line(format!("mul.rn.f32 {score}, {score}, 0f3d800000;"));
    k.line(format!("testp.finite.f32 {bad}, {score};"));
    k.line(format!("@!{bad} bra invalid;"));
    k.line(format!("max.f32 {next}, {score}, {peak};"));
    k.line(format!("sub.rn.f32 {delta}, {peak}, {next};"));
    let old = emit_exp(&mut k, delta);
    k.line(format!("sub.rn.f32 {delta}, {score}, {next};"));
    let add = emit_exp(&mut k, delta);
    k.line(format!("fma.rn.f32 {mass}, {old}, {mass}, {add};"));
    k.line(format!("mov.f32 {peak}, {next};"));
    for (i, dst) in sums.iter().enumerate() {
        load(&mut k, value, i);
        k.line(format!("mul.rn.f32 {dst}, {old}, {dst};"));
        k.line(format!("fma.rn.f32 {dst}, {add}, {decoded}, {dst};"));
    }
    k.line(format!("add.u64 {rows}, {rows}, 4;"));
    k.line(format!("sub.u32 {count}, {count}, 1;"));
    k.line(format!("setp.ne.u32 {again}, {count}, 0;"));
    k.line(format!("@{again} bra next_row;"));
    k.line("bra store_tile;");
    k.line("invalid:");
    k.line(format!("mov.f32 {mass}, 0f7fc00000;"));
    k.line("store_tile:");
    for (i, dst) in sums.iter().enumerate() {
        k.line(format!("st.global.f32 [{out}+{}], {dst};", i * 128));
    }
    k.line(format!("setp.eq.u32 {first}, {lane}, 0;"));
    k.line(format!("@{first} st.global.f32 [{out}+1024], {peak};"));
    k.line(format!("@{first} st.global.f32 [{out}+1028], {mass};"));
    k.finish()
}

/// Exact byte views for one GDP projection, filters, layer history and result, in binding order.
/// Check disjointness and alignment before supplying the views.
pub fn nano_convolution_grid(bytes: [usize; 4]) -> Option<LaunchConfig> {
    (bytes == [67584, 270336, 202752, 67584]).then_some(LaunchConfig {
        grid: [132, 1, 1],
        block: [32, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Prepare one complete 24-head GDP token before the three delta steps.
/// Launch 132 single-warp blocks. Bind disjoint FP32 projection [16896],
/// weights [16896,4] oldest first, mutable history [3,16896] newest first,
/// and mixed output [16896]. Zero history on seat reset and order writes
/// for the same layer and seat. Normalize only the 96 query and key rows.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_convolution(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_conv")?;
    k.exact_block([32, 1, 1])?;
    for name in ["rows", "weights", "history", "mixed"] {
        k.param(name, ArgKind::Ptr)?;
    }
    let x = k.ld_param("rows")?;
    let w = k.ld_param("weights")?;
    let h = k.ld_param("history")?;
    let y = k.ld_param("mixed")?;
    let [lane, group, index, tmp] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [scale, total, weight, v, other] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let values: [Reg; 4] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let prev: [Reg; 3] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let norm = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {group}, %ctaid.x;"));
    k.line(format!("setp.lt.u32 {norm}, {group}, 96;"));
    k.line(format!("mad.lo.u32 {index}, {group}, 128, {lane};"));
    for (p, n) in [(x, 4), (w, 16), (h, 4), (y, 4)] {
        k.line(format!("mad.wide.u32 {p}, {index}, {n}, {p};"));
    }
    k.line(format!("mov.f32 {total}, 0f00000000;"));
    for (step, dst) in values.iter().enumerate() {
        let offset = step * 128;
        k.line(format!("ld.global.f32 {v}, [{x}+{offset}];"));
        for (i, p) in prev.iter().enumerate() {
            k.line(format!(
                "ld.global.f32 {p}, [{h}+{}];",
                offset + i * 16896 * 4
            ));
        }
        k.line(format!("mov.f32 {dst}, 0f00000000;"));
        for (i, p) in [v, prev[0], prev[1], prev[2]].iter().enumerate() {
            k.line(format!(
                "ld.global.f32 {weight}, [{w}+{}];",
                step * 512 + 12 - i * 4
            ));
            k.line(format!("fma.rn.f32 {dst}, {p}, {weight}, {dst};"));
            if i < 3 {
                k.line(format!(
                    "st.global.f32 [{h}+{}], {p};",
                    offset + i * 16896 * 4
                ));
            }
        }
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
    k.finish()
}

/// Exact byte views for one GDP rate row: the projected betas and alphas
/// [96], the layer's alpha bias and decay gain [48], and the rates [96].
pub fn nano_rates_grid(bytes: [usize; 3]) -> Option<LaunchConfig> {
    (bytes == [384, 192, 384]).then_some(LaunchConfig {
        grid: [3, 1, 1],
        block: [32, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Turn one projected row into the rates that nano_delta_f32 reads. The
/// source holds three betas per head and then one alpha per head. The
/// gains hold the 24 alpha biases and then the 24 decay gains. The output
/// starts with the log decay. Every value is computed in binary64 with the
/// tenta-numerics definitions and rounded once, as nano_rates_reference
/// does. A nonfinite source or rate becomes NaN. The decay clamp and the
/// sigmoid would otherwise hide an infinity from the final row check.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_rates(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_rates")?;
    k.exact_block([32, 1, 1])?;
    for name in ["projected", "gains", "rates"] {
        k.param(name, ArgKind::Ptr)?;
    }
    let src = k.ld_param("projected")?;
    let gains = k.ld_param("gains")?;
    let out = k.ld_param("rates")?;
    let [lane, slot, at] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [raw, value] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let [x, y, z] = std::array::from_fn(|_| k.reg(RegClass::F64));
    let [decay, good, finite] = std::array::from_fn(|_| k.reg(RegClass::Pred));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {slot}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {slot}, {slot}, 32, {lane};"));
    k.line(format!("setp.lt.u32 {decay}, {slot}, 24;"));
    k.line(format!("add.u32 {at}, {slot}, 72;"));
    k.line(format!("@!{decay} sub.u32 {at}, {slot}, 24;"));
    k.line(format!("mad.wide.u32 {src}, {at}, 4, {src};"));
    k.line(format!("mad.wide.u32 {out}, {slot}, 4, {out};"));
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

// 1 / (1 + exp(-x)) in binary64. The tag keeps the labels unique.
fn emit_sigmoid(k: &mut KernelBuilder, x: Reg, y: Reg, tag: &str) -> Result<(), EmitError> {
    let [minus, e] = std::array::from_fn(|_| k.reg(RegClass::F64));
    k.line(format!("neg.f64 {minus}, {x};"));
    emit_tenta_exp(k, minus, e, tag)?;
    k.line(format!("add.rn.f64 {e}, {e}, 0d3FF0000000000000;"));
    k.line(format!("div.rn.f64 {y}, 0d3FF0000000000000, {e};"));
    Ok(())
}

/// The host rule of [`nano_rates`], bit for bit except for the payload of a NaN.
#[must_use]
pub fn nano_rates_reference(projected: &[f32; 96], gains: &[f32; 48]) -> [f32; 96] {
    std::array::from_fn(|i| {
        let (raw, wide) = if let Some(beta) = i.checked_sub(24) {
            let raw = projected[beta];
            (raw, sigmoid(f64::from(raw)))
        } else {
            let raw = projected[72 + i];
            let z = f64::from(raw) + f64::from(gains[i]);
            let soft = tenta_numerics::tenta_softplus(z);
            (raw, f64::from(gains[24 + i]) * soft)
        };
        let value = wide as f32;
        if raw.is_finite() && value.is_finite() {
            value
        } else {
            f32::NAN
        }
    })
}

fn sigmoid(x: f64) -> f64 {
    1. / (tenta_numerics::tenta_exp(-x) + 1.)
}

/// Exact byte views for one GDP result, its gate, the norm gain and the
/// gated row, each [24,64] FP32, in binding order.
pub fn nano_gate_grid(bytes: [usize; 4]) -> Option<LaunchConfig> {
    (bytes == [6144; 4]).then_some(LaunchConfig {
        grid: [24, 1, 1],
        block: [32, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Gate one GDP result by x * sigmoid(x), normalize each head to unit mean
/// square with an epsilon of 1e-5 and apply the gain. One warp owns one head and each lane two of
/// its values. All arithmetic is binary64 and every output is rounded once,
/// in the order of nano_gate_reference. A nonfinite source leaves at least
/// one NaN or infinity in the head, so the next projection cannot hide it.
/// The output must not overlap the other views.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_gate(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_gate")?;
    k.exact_block([32, 1, 1])?;
    for name in ["result", "gate", "gain", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    let src = k.ld_param("result")?;
    let gate = k.ld_param("gate")?;
    let gain = k.ld_param("gain")?;
    let out = k.ld_param("out")?;
    let [lane, slot, low, high] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let raw = k.reg(RegClass::F32);
    let [g, s, total, other] = std::array::from_fn(|_| k.reg(RegClass::F64));
    let cells: [Reg; 2] = std::array::from_fn(|_| k.reg(RegClass::F64));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {slot}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {slot}, {slot}, 64, {lane};"));
    for p in [src, gate, gain, out] {
        k.line(format!("mad.wide.u32 {p}, {slot}, 4, {p};"));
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

/// The host rule of [`nano_gate`] for one head, bit for bit except for the
/// payload of a NaN. The mean square adds two values a lane and then lanes
/// 16, 8, 4, 2 and 1 apart.
#[must_use]
pub fn nano_gate_reference(result: &[f32; 64], gate: &[f32; 64], gain: &[f32; 64]) -> [f32; 64] {
    let cells: [f64; 64] = std::array::from_fn(|i| {
        let g = f64::from(gate[i]);
        f64::from(result[i]) * g * sigmoid(g)
    });
    let mut lanes: [f64; 32] =
        std::array::from_fn(|i| cells[i] * cells[i] + cells[32 + i] * cells[32 + i]);
    for d in [16, 8, 4, 2, 1] {
        lanes = std::array::from_fn(|i| lanes[i] + lanes[i ^ d]);
    }
    let scale = (lanes[0] / 64. + 1e-5).sqrt();
    std::array::from_fn(|i| (cells[i] / scale * f64::from(gain[i])) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_views_for_nano_convolution_grid() {
        let sizes = [67584, 270336, 202752, 67584];
        let shape = nano_convolution_grid(sizes).unwrap();
        assert_eq!(shape.grid, [132, 1, 1]);
        assert_eq!(shape.block, [32, 1, 1]);
        for (i, size) in sizes.iter().enumerate() {
            for bad in [0, *size - 1, *size + 1, usize::MAX] {
                let mut views = sizes;
                views[i] = bad;
                assert!(nano_convolution_grid(views).is_none());
            }
        }
    }

    #[test]
    fn selected_rows_use_one_warp_per_head_and_tile() {
        for n in [1, 31, 32, 33, 2047, 2048] {
            let g = nano_partial_grid(n, 2048, false, [usize::MAX; 5]).unwrap();
            assert_eq!(g.grid, [n.div_ceil(32), 16, 1]);
            assert_eq!(g.block, [32, 1, 1]);
        }
        for n in [0, 2049, u32::MAX] {
            assert!(nano_partial_grid(n, 2048, false, [usize::MAX; 5]).is_none());
        }
        for half in [false, true] {
            let plane = if half { 512 } else { 256 };
            let sizes = [plane, plane, 16384, 4, 16 * 258 * 4];
            assert!(nano_partial_grid(1, 1, half, sizes).is_some());
            for i in 0..5 {
                let mut short = sizes;
                short[i] -= 1;
                assert!(nano_partial_grid(1, 1, half, short).is_none());
            }
            for (n, cap) in [(1, 0), (2, 1), (2049, 4096), (1, (1 << 20) + 1)] {
                assert!(nano_partial_grid(n, cap, half, [usize::MAX; 5]).is_none());
            }
        }
        for target in [Target::Sm86, Target::Sm121a] {
            for half in [false, true] {
                let module = nano_partial(target, half).unwrap();
                let text = module.image.text();
                assert_eq!(text.matches("shfl.sync.bfly").count(), 5);
                assert!(text.contains("nano_partial"));
            }
        }
    }

    #[test]
    fn one_query_scores_only_the_compact_prefix() {
        for visible in [1, 2048, 2049, 1 << 20] {
            let plan = nano_index_grid(visible).unwrap();
            assert_eq!(plan.grid, [visible, 1, 1]);
            assert_eq!(plan.block, [32, 1, 1]);
        }
        for bad in [0, (1 << 20) + 1, u32::MAX] {
            assert!(nano_index_grid(bad).is_none());
        }
        for target in [Target::Sm86, Target::Sm121a] {
            let module = nano_index_f32(target).unwrap();
            let text = module.image.text();
            assert_eq!(text.matches("shfl.sync.bfly").count(), 20);
            assert_eq!(text.matches("testp.finite.f32").count(), 4);
            assert_eq!(text.matches("st.global.f32").count(), 1);
        }
    }

    #[test]
    fn convolution_advances_three_planes_and_normalizes_only_queries_and_keys() {
        for target in [Target::Sm86, Target::Sm121a] {
            let code = nano_convolution(target).unwrap();
            let text = code.image.text();
            assert_eq!(text.matches("st.global.f32").count(), 16);
            assert_eq!(text.matches("ld.global.f32").count(), 32);
            assert_eq!(text.matches("shfl.sync.bfly").count(), 5);
            assert!(text.contains(", 96;"));
            assert!(text.contains("+135168]"));
        }
    }

    #[test]
    fn one_warp_per_value_for_every_local_partition() {
        for target in [Target::Sm86, Target::Sm121a] {
            for heads in 1..=24 {
                let grid = nano_delta_grid(heads).unwrap();
                assert_eq!(grid.grid, [heads * 64, 1, 1]);
                let module = nano_delta_f32(target, heads).unwrap();
                assert_eq!(module.image.text().matches("shfl.sync.bfly").count(), 20);
            }
            for bad in [0, 25, u32::MAX] {
                assert!(nano_delta_grid(bad).is_none());
                assert!(nano_delta_f32(target, bad).is_err());
            }
        }
    }

    #[test]
    fn gdp_rate_and_gate_views_are_exact() {
        let rates = [384, 192, 384];
        let gate = [6144; 4];
        assert_eq!(nano_rates_grid(rates).unwrap().grid, [3, 1, 1]);
        assert_eq!(nano_gate_grid(gate).unwrap().grid, [24, 1, 1]);
        for wrong in [0, 383, 385, 6143, 6145, usize::MAX] {
            for i in 0..3 {
                let mut views = rates;
                views[i] = wrong;
                assert!(nano_rates_grid(views).is_none());
            }
            for i in 0..4 {
                let mut views = gate;
                views[i] = wrong;
                assert!(nano_gate_grid(views).is_none());
            }
        }
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            let module = nano_rates(target).unwrap();
            let text = module.image.text();
            assert_eq!(text.matches("testp.finite.f32").count(), 2);
            assert_eq!(text.matches("st.global.f32").count(), 1);
            assert_eq!(module.descriptor.bounds.exact_block, Some([32, 1, 1]));
            let module = nano_gate(target).unwrap();
            let text = module.image.text();
            assert_eq!(text.matches("shfl.sync.bfly").count(), 10);
            assert_eq!(text.matches("st.global.f32").count(), 2);
            assert_eq!(module.descriptor.bounds.exact_block, Some([32, 1, 1]));
        }
    }

    // Small repeatable values with both signs in a bounded range.
    fn noise(seed: &mut u32, range: f32) -> f32 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((*seed >> 8) as f32 / (1 << 23) as f32 - 1.) * range
    }

    fn close(a: f32, b: f32) -> bool {
        a.is_finite()
            && a.is_sign_negative() == b.is_sign_negative()
            && a.to_bits().abs_diff(b.to_bits()) <= 1
    }

    #[test]
    fn gdp_references_match_the_direct_binary64_forms() {
        let mut seed = 142;
        let exact = |x: f64| 1. / (1. + (-x).exp());
        for range in [0.5, 6., 40., 700.] {
            for _ in 0..64 {
                let source = std::array::from_fn(|_| noise(&mut seed, range));
                let gains = std::array::from_fn(|i| {
                    let v = noise(&mut seed, 4.);
                    if i < 24 { v } else { -v.abs() }
                });
                let rates = nano_rates_reference(&source, &gains);
                for (i, &v) in rates.iter().enumerate() {
                    let expected = if i < 24 {
                        let z = f64::from(source[72 + i]) + f64::from(gains[i]);
                        f64::from(gains[24 + i]) * (z.max(0.) + (-z.abs()).exp().ln_1p())
                    } else {
                        exact(f64::from(source[i - 24]))
                    };
                    assert!(close(v, expected as f32), "rate {i} {v} {expected}");
                }
                let result = std::array::from_fn(|_| noise(&mut seed, range));
                let gate = std::array::from_fn(|_| noise(&mut seed, 6.));
                let gain = std::array::from_fn(|_| noise(&mut seed, 2.));
                let row = nano_gate_reference(&result, &gate, &gain);
                let a: [f64; 64] = std::array::from_fn(|i| {
                    let g = f64::from(gate[i]);
                    f64::from(result[i]) * g * exact(g)
                });
                let scale = (a.iter().map(|z| z * z).sum::<f64>() / 64. + 1e-5).sqrt();
                for i in 0..64 {
                    let expected = (a[i] / scale * f64::from(gain[i])) as f32;
                    assert!(close(row[i], expected), "gate {i} {} {expected}", row[i]);
                }
            }
        }
    }

    #[test]
    fn a_nonfinite_gdp_source_is_never_hidden() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for at in 0..96 {
                let mut source = [0.25; 96];
                source[at] = bad;
                let rates = nano_rates_reference(&source, &[-0.5; 48]);
                let expected = if at < 72 { at + 24 } else { at - 72 };
                for (i, v) in rates.iter().enumerate() {
                    assert_eq!(v.is_nan(), i == expected);
                }
            }
            for at in 0..64 {
                let mut row = [0.25; 64];
                row[at] = bad;
                let good = [0.5; 64];
                for y in [
                    nano_gate_reference(&row, &good, &good),
                    nano_gate_reference(&good, &row, &good),
                    nano_gate_reference(&good, &good, &row),
                ] {
                    assert!(!y.iter().all(|v| v.is_finite()));
                }
            }
        }
        let mut gains = [f32::MAX; 48];
        gains[24..].fill(f32::MIN);
        let rates = nano_rates_reference(&[f32::MAX; 96], &gains);
        assert!(rates[..24].iter().all(|v| v.is_nan()));
        assert_eq!(rates[24..], [1.; 72]);
    }
}
