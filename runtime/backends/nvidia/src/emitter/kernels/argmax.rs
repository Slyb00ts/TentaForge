// =============================================================================
// File: argmax.rs
// Description: Greedy selection: the index of the largest logit of each row. Ties go to the lowest index and a
//              NaN is never chosen (a row with no comparable value answers 0). The result is a function of the
//              row's values alone, whatever the other rows hold.
// Example: argmax_f32(Target::Sm121a)?
// =============================================================================

//! The order is total (larger value, then lower index), so the thread/warp reduction order cannot change the
//! answer. Launch: block `(1024, 1, 1)`, grid `(M, 1, 1)`; row `r` is `logits[r * vocab ..]`.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Builds `argmax_f32`.
///
/// # Errors
/// Only a builder error.
pub fn argmax_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "argmax_f32")?;
    k.exact_block([1024, 1, 1])?;
    k.shared(256, 0);
    k.param("logits", ArgKind::Ptr)?;
    k.param("out", ArgKind::Ptr)?;
    k.param("vocab", ArgKind::U32)?;
    let (logits, out, vocab) = (
        k.ld_param("logits")?,
        k.ld_param("out")?,
        k.ld_param("vocab")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (tid, lane, wid, row, i, best_i) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (base, a) = (rd(&mut k), rd(&mut k));
    let (best, v) = (f(&mut k), f(&mut k));
    let (more, gt) = (p(&mut k), p(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mul.wide.u32 {base}, {row}, {vocab};"));
    k.line(format!("shl.b64 {base}, {base}, 2;"));
    k.line(format!("add.u64 {base}, {base}, {logits};"));
    k.line(format!("mov.b32 {best}, 0fFF800000;"));
    k.line(format!("mov.b32 {best_i}, 0xffffffff;"));
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("scan")?;
    k.line(format!("setp.ge.u32 {more}, {i}, {vocab};"));
    k.line(format!("@{more} bra scanned;"));
    k.line(format!("mad.wide.u32 {a}, {i}, 4, {base};"));
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    k.line(format!("setp.gt.f32 {gt}, {v}, {best};"));
    k.line(format!("@{gt} mov.b32 {best}, {v};"));
    k.line(format!("@{gt} mov.b32 {best_i}, {i};"));
    k.line(format!("add.u32 {i}, {i}, 1024;"));
    k.line("bra scan;");
    k.label("scanned")?;
    // Butterfly with the total order (larger value, then lower index).
    let (ob, oi, other, take, eq, lower) = (
        r(&mut k),
        r(&mut k),
        f(&mut k),
        p(&mut k),
        p(&mut k),
        p(&mut k),
    );
    for offset in [16, 8, 4, 2, 1] {
        k.line(format!("mov.b32 {ob}, {best};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {ob}, {ob}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!(
            "shfl.sync.bfly.b32 {oi}, {best_i}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {other}, {ob};"));
        k.line(format!("setp.gt.f32 {take}, {other}, {best};"));
        k.line(format!("setp.eq.f32 {eq}, {other}, {best};"));
        k.line(format!("setp.lt.u32 {lower}, {oi}, {best_i};"));
        k.line(format!("and.pred {eq}, {eq}, {lower};"));
        k.line(format!("or.pred {take}, {take}, {eq};"));
        k.line(format!("@{take} mov.b32 {best}, {other};"));
        k.line(format!("@{take} mov.b32 {best_i}, {oi};"));
    }
    // Warp leaders publish; thread 0 folds the 32 warps (the order is total, so any order gives the same answer).
    let (leader, sa, off) = (p(&mut k), rd(&mut k), r(&mut k));
    k.line(format!("setp.eq.u32 {leader}, {lane}, 0;"));
    k.line(format!("shl.b32 {off}, {wid}, 3;"));
    k.line(format!("mov.u64 {sa}, smem;"));
    k.line(format!("cvt.u64.u32 {a}, {off};"));
    k.line(format!("add.u64 {sa}, {sa}, {a};"));
    k.line(format!("@{leader} st.shared.f32 [{sa}], {best};"));
    k.line(format!("@{leader} st.shared.u32 [{sa}+4], {best_i};"));
    k.line("bar.sync 0;");
    let (zero, tail) = (p(&mut k), p(&mut k));
    k.line(format!("setp.ne.u32 {zero}, {tid}, 0;"));
    k.line(format!("@{zero} ret;"));
    k.line(format!("mov.u64 {sa}, smem;"));
    k.line(format!("mov.b32 {best}, 0fFF800000;"));
    k.line(format!("mov.b32 {best_i}, 0xffffffff;"));
    for word in 0..32 {
        k.line(format!("ld.shared.f32 {other}, [{sa}+{}];", word * 8));
        k.line(format!("ld.shared.u32 {oi}, [{sa}+{}];", word * 8 + 4));
        k.line(format!("setp.gt.f32 {take}, {other}, {best};"));
        k.line(format!("setp.eq.f32 {eq}, {other}, {best};"));
        k.line(format!("setp.lt.u32 {lower}, {oi}, {best_i};"));
        k.line(format!("and.pred {eq}, {eq}, {lower};"));
        k.line(format!("or.pred {take}, {take}, {eq};"));
        k.line(format!("@{take} mov.b32 {best}, {other};"));
        k.line(format!("@{take} mov.b32 {best_i}, {oi};"));
    }
    // No comparable value in the row: answer 0.
    k.line(format!("setp.eq.u32 {tail}, {best_i}, 0xffffffff;"));
    k.line(format!("@{tail} mov.b32 {best_i}, 0;"));
    k.line(format!("mad.wide.u32 {a}, {row}, 4, {out};"));
    k.line(format!("st.global.u32 [{a}], {best_i};"));
    k.line("ret;");
    k.finish()
}

/// The launch for `rows` rows.
#[must_use]
pub fn launch_config(rows: u32) -> Option<LaunchConfig> {
    (rows > 0).then_some(LaunchConfig {
        grid: [rows, 1, 1],
        block: [1024, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The CPU reference: the lowest index of the largest value; NaN never wins; no comparable value gives 0.
#[must_use]
pub fn argmax_reference(row: &[f32]) -> u32 {
    let (mut best, mut at) = (f32::NEG_INFINITY, u32::MAX);
    for (i, &v) in row.iter().enumerate() {
        if v > best {
            best = v;
            at = i as u32;
        }
    }
    if at == u32::MAX { 0 } else { at }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_breaks_ties_low_and_skips_nan() {
        assert_eq!(argmax_reference(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax_reference(&[f32::NAN, -1.0, f32::NAN]), 1);
        assert_eq!(argmax_reference(&[f32::NAN, f32::NAN]), 0);
        assert_eq!(argmax_reference(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), 0);
        argmax_f32(Target::Sm121a).unwrap();
        assert!(launch_config(0).is_none());
    }
}
