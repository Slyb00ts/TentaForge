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

#[cfg(test)]
mod tests {
    use super::*;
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
