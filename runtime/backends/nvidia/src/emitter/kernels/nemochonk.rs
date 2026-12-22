// =============================================================================
// File: nemochonk.rs
// Description: Nano GDP decay and three sequential delta corrections for one seat.
// Example: nano_delta_f32(Target::Sm86, 24)?
// =============================================================================

use super::elementwise::emit_exp;
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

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
}
