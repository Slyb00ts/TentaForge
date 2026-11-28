// =============================================================================
// File: top_candidates.rs
// Description: The 16 largest values of each logits row and the indices holding them (the DFlash 2 selector's
//              candidates): largest first, the lower index first among equal values, a NaN and a negative infinity
//              never chosen; a slot nothing fills answers index 0 and negative infinity.
// Example: top_candidates_f32(Target::Sm86)?
// =============================================================================

//! The order is total (larger value, then lower index), so the reduction order cannot change the answer. Sixteen
//! rounds: each round every thread offers the best element of its strided slice that is not yet taken, the block
//! reduces the offers to the round's winner, and the winner's thread rescans its slice for the next one below it.
//! Launch: block `(1024, 1, 1)`, grid `(rows, 1, 1)`; row `r` is `logits[r * width ..]`, its indices are the 16 words at
//! `indices + 64 r` and its values the 16 words at `values + 64 r`.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// The candidates a row answers.
pub const CANDIDATES: usize = 16;

/// Builds `top_candidates_f32`.
///
/// # Errors
/// Only a builder error.
pub fn top_candidates_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "top_candidates_f32")?;
    k.exact_block([1024, 1, 1])?;
    k.shared(512, 0);
    k.param("logits", ArgKind::Ptr)?;
    k.param("indices", ArgKind::Ptr)?;
    k.param("values", ArgKind::Ptr)?;
    k.param("width", ArgKind::U32)?;
    let (logits, indices, values, width) = (
        k.ld_param("logits")?,
        k.ld_param("indices")?,
        k.ld_param("values")?,
        k.ld_param("width")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (tid, lane, wid, row, i, best_i, round, oi, wi, shown) = (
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
    let (base, a, sa, out_i, out_v) = (rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k));
    let (best, mine, v, ob, wv) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k), f(&mut k));
    let mine_i = r(&mut k);
    let (more, gt, take, eq, lower, leader, first_warp, thread_zero, owner, below, tie, later, any) = (
        p(&mut k),
        p(&mut k),
        p(&mut k),
        p(&mut k),
        p(&mut k),
        p(&mut k),
        p(&mut k),
        p(&mut k),
        p(&mut k),
        p(&mut k),
        p(&mut k),
        p(&mut k),
        p(&mut k),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mul.wide.u32 {base}, {row}, {width};"));
    k.line(format!("shl.b64 {base}, {base}, 2;"));
    k.line(format!("add.u64 {base}, {base}, {logits};"));
    k.line(format!("mad.wide.u32 {out_i}, {row}, 64, {indices};"));
    k.line(format!("mad.wide.u32 {out_v}, {row}, 64, {values};"));
    k.line(format!("setp.eq.u32 {leader}, {lane}, 0;"));
    k.line(format!("setp.eq.u32 {first_warp}, {wid}, 0;"));
    k.line(format!("setp.eq.u32 {thread_zero}, {tid}, 0;"));
    k.line(format!("shl.b32 {shown}, {wid}, 3;"));
    // The first offer: the largest element of the thread's slice.
    k.line(format!("mov.b32 {mine}, 0fFF800000;"));
    k.line(format!("mov.b32 {mine_i}, 0xffffffff;"));
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("scan")?;
    k.line(format!("setp.ge.u32 {more}, {i}, {width};"));
    k.line(format!("@{more} bra scanned;"));
    k.line(format!("mad.wide.u32 {a}, {i}, 4, {base};"));
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    k.line(format!("setp.gt.f32 {gt}, {v}, {mine};"));
    k.line(format!("@{gt} mov.b32 {mine}, {v};"));
    k.line(format!("@{gt} mov.b32 {mine_i}, {i};"));
    k.line(format!("add.u32 {i}, {i}, 1024;"));
    k.line("bra scan;");
    k.label("scanned")?;
    k.line(format!("mov.u32 {round}, 0;"));
    k.line(format!("mov.u64 {sa}, smem;"));
    k.label("round")?;
    k.line(format!("mov.b32 {best}, {mine};"));
    k.line(format!("mov.b32 {best_i}, {mine_i};"));
    // The warp's winner by butterfly.
    for offset in [16, 8, 4, 2, 1] {
        k.line(format!(
            "shfl.sync.bfly.b32 {ob}, {best}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!(
            "shfl.sync.bfly.b32 {oi}, {best_i}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("setp.gt.f32 {take}, {ob}, {best};"));
        k.line(format!("setp.eq.f32 {eq}, {ob}, {best};"));
        k.line(format!("setp.lt.u32 {lower}, {oi}, {best_i};"));
        k.line(format!("and.pred {eq}, {eq}, {lower};"));
        k.line(format!("or.pred {take}, {take}, {eq};"));
        k.line(format!("@{take} mov.b32 {best}, {ob};"));
        k.line(format!("@{take} mov.b32 {best_i}, {oi};"));
    }
    k.line(format!("cvt.u64.u32 {a}, {shown};"));
    k.line(format!("add.u64 {a}, {a}, {sa};"));
    k.line(format!("@{leader} st.shared.f32 [{a}], {best};"));
    k.line(format!("@{leader} st.shared.u32 [{a}+4], {best_i};"));
    k.line("bar.sync 0;");
    // The first warp reduces the 32 warps' winners and publishes the round's.
    k.line(format!("@!{first_warp} bra published;"));
    k.line(format!("shl.b32 {oi}, {lane}, 3;"));
    k.line(format!("cvt.u64.u32 {a}, {oi};"));
    k.line(format!("add.u64 {a}, {a}, {sa};"));
    k.line(format!("ld.shared.f32 {best}, [{a}];"));
    k.line(format!("ld.shared.u32 {best_i}, [{a}+4];"));
    for offset in [16, 8, 4, 2, 1] {
        k.line(format!(
            "shfl.sync.bfly.b32 {ob}, {best}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!(
            "shfl.sync.bfly.b32 {oi}, {best_i}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("setp.gt.f32 {take}, {ob}, {best};"));
        k.line(format!("setp.eq.f32 {eq}, {ob}, {best};"));
        k.line(format!("setp.lt.u32 {lower}, {oi}, {best_i};"));
        k.line(format!("and.pred {eq}, {eq}, {lower};"));
        k.line(format!("or.pred {take}, {take}, {eq};"));
        k.line(format!("@{take} mov.b32 {best}, {ob};"));
        k.line(format!("@{take} mov.b32 {best_i}, {oi};"));
    }
    k.line(format!("@{leader} st.shared.f32 [{sa}+256], {best};"));
    k.line(format!("@{leader} st.shared.u32 [{sa}+260], {best_i};"));
    k.label("published")?;
    k.line("bar.sync 0;");
    k.line(format!("ld.shared.f32 {wv}, [{sa}+256];"));
    k.line(format!("ld.shared.u32 {wi}, [{sa}+260];"));
    // The round's candidate: an empty slot answers index 0.
    k.line(format!("setp.eq.u32 {any}, {wi}, 0xffffffff;"));
    k.line(format!("mov.u32 {oi}, {wi};"));
    k.line(format!("@{any} mov.u32 {oi}, 0;"));
    k.line(format!("mad.wide.u32 {a}, {round}, 4, {out_i};"));
    k.line(format!("@{thread_zero} st.global.u32 [{a}], {oi};"));
    k.line(format!("mad.wide.u32 {a}, {round}, 4, {out_v};"));
    k.line(format!("@{thread_zero} st.global.f32 [{a}], {wv};"));
    k.line(format!("add.u32 {round}, {round}, 1;"));
    k.line(format!("setp.ge.u32 {later}, {round}, {CANDIDATES};"));
    k.line(format!("@{later} bra done;"));
    // The winner's thread offers the next element below it in the order; the others keep their offers.
    k.line(format!("and.b32 {oi}, {wi}, 1023;"));
    k.line(format!("setp.eq.u32 {owner}, {oi}, {tid};"));
    k.line(format!("and.pred {owner}, {owner}, !{any};"));
    k.line(format!("@!{owner} bra round;"));
    k.line(format!("mov.b32 {mine}, 0fFF800000;"));
    k.line(format!("mov.b32 {mine_i}, 0xffffffff;"));
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("rescan")?;
    k.line(format!("setp.ge.u32 {more}, {i}, {width};"));
    k.line(format!("@{more} bra round;"));
    k.line(format!("mad.wide.u32 {a}, {i}, 4, {base};"));
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    k.line(format!("setp.lt.f32 {below}, {v}, {wv};"));
    k.line(format!("setp.eq.f32 {tie}, {v}, {wv};"));
    k.line(format!("setp.gt.u32 {lower}, {i}, {wi};"));
    k.line(format!("and.pred {tie}, {tie}, {lower};"));
    k.line(format!("or.pred {below}, {below}, {tie};"));
    k.line(format!("setp.gt.f32 {gt}, {v}, {mine};"));
    k.line(format!("and.pred {gt}, {gt}, {below};"));
    k.line(format!("@{gt} mov.b32 {mine}, {v};"));
    k.line(format!("@{gt} mov.b32 {mine_i}, {i};"));
    k.line(format!("add.u32 {i}, {i}, 1024;"));
    k.line("bra rescan;");
    k.label("done")?;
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

/// The CPU reference: the row's [`CANDIDATES`] largest `(value, index)` pairs, largest first, the lower index first among
/// equal values; a slot nothing fills is `(negative infinity, 0)`.
#[must_use]
pub fn top_candidates_reference(row: &[f32]) -> [(f32, u32); CANDIDATES] {
    let mut best = [(f32::NEG_INFINITY, 0_u32); CANDIDATES];
    for (index, value) in row.iter().enumerate() {
        if *value > best[CANDIDATES - 1].0 {
            let mut at = CANDIDATES - 1;
            while at > 0 && *value > best[at - 1].0 {
                best[at] = best[at - 1];
                at -= 1;
            }
            best[at] = (*value, index as u32);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_orders_by_value_then_index() {
        let mut row = vec![f32::NEG_INFINITY; 40];
        row[5] = 2.0;
        row[3] = 2.0;
        row[9] = f32::NAN;
        row[7] = 3.0;
        let best = top_candidates_reference(&row);
        assert_eq!(best[0], (3.0, 7));
        assert_eq!(best[1], (2.0, 3));
        assert_eq!(best[2], (2.0, 5));
        assert_eq!(best[3], (f32::NEG_INFINITY, 0));
        top_candidates_f32(Target::Sm86).unwrap();
        assert!(launch_config(0).is_none());
    }
}
