// =============================================================================
// File: greedy_pick.rs
// Description: The greedy pick of each logits row (ABI 32, group 33): the largest value (NaN never wins), the
//              lowest index holding it, and the count of elements above negative infinity, as the 16-byte record
//              `GreedyPickRepr` (token, candidates, value bits, zero). A row of nothing above negative infinity
//              answers the lowest index holding negative infinity, or `u32::MAX` when the row is all NaN.
// Example: greedy_pick_f32(Target::Sm121a)?
// =============================================================================

//! The order is total (larger value, then lower index), so the thread and warp reduction order cannot change the
//! answer, and a rank of a split vocabulary answers its own slice the same way: the host joins the slices in rank
//! order. Launch: block `(1024, 1, 1)`, grid `(M, 1, 1)`; row `r` is `logits[r * width ..]` and its record is the
//! 16 bytes at `out + 16 r`.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Builds `greedy_pick_f32`.
///
/// # Errors
/// Only a builder error.
pub fn greedy_pick_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "greedy_pick_f32")?;
    k.exact_block([1024, 1, 1])?;
    k.shared(512, 0);
    k.param("logits", ArgKind::Ptr)?;
    k.param("out", ArgKind::Ptr)?;
    k.param("width", ArgKind::U32)?;
    let (logits, out, width) = (
        k.ld_param("logits")?,
        k.ld_param("out")?,
        k.ld_param("width")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (tid, lane, wid, row, i, best_i, ninf_i, count) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (base, a) = (rd(&mut k), rd(&mut k));
    let (best, v) = (f(&mut k), f(&mut k));
    let (more, gt, above, is_ninf) = (p(&mut k), p(&mut k), p(&mut k), p(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mul.wide.u32 {base}, {row}, {width};"));
    k.line(format!("shl.b64 {base}, {base}, 2;"));
    k.line(format!("add.u64 {base}, {base}, {logits};"));
    k.line(format!("mov.b32 {best}, 0fFF800000;"));
    k.line(format!("mov.b32 {best_i}, 0xffffffff;"));
    k.line(format!("mov.b32 {ninf_i}, 0xffffffff;"));
    k.line(format!("mov.u32 {count}, 0;"));
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("scan")?;
    k.line(format!("setp.ge.u32 {more}, {i}, {width};"));
    k.line(format!("@{more} bra scanned;"));
    k.line(format!("mad.wide.u32 {a}, {i}, 4, {base};"));
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    k.line(format!("setp.gt.f32 {gt}, {v}, {best};"));
    k.line(format!("@{gt} mov.b32 {best}, {v};"));
    k.line(format!("@{gt} mov.b32 {best_i}, {i};"));
    k.line(format!("setp.gt.f32 {above}, {v}, 0fFF800000;"));
    k.line(format!("@{above} add.u32 {count}, {count}, 1;"));
    k.line(format!("setp.eq.f32 {is_ninf}, {v}, 0fFF800000;"));
    k.line(format!("@{is_ninf} min.u32 {ninf_i}, {ninf_i}, {i};"));
    k.line(format!("add.u32 {i}, {i}, 1024;"));
    k.line("bra scan;");
    k.label("scanned")?;
    // Butterfly with the total order (larger value, then lower index); the first negative infinity and the count
    // fold by min and sum.
    let (ob, oi, on, oc, other, take, eq, lower) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        f(&mut k),
        p(&mut k),
        p(&mut k),
        p(&mut k),
    );
    for offset in [16, 8, 4, 2, 1] {
        k.line(format!(
            "shfl.sync.bfly.b32 {ob}, {best}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!(
            "shfl.sync.bfly.b32 {oi}, {best_i}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!(
            "shfl.sync.bfly.b32 {on}, {ninf_i}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!(
            "shfl.sync.bfly.b32 {oc}, {count}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {other}, {ob};"));
        k.line(format!("setp.gt.f32 {take}, {other}, {best};"));
        k.line(format!("setp.eq.f32 {eq}, {other}, {best};"));
        k.line(format!("setp.lt.u32 {lower}, {oi}, {best_i};"));
        k.line(format!("and.pred {eq}, {eq}, {lower};"));
        k.line(format!("or.pred {take}, {take}, {eq};"));
        k.line(format!("@{take} mov.b32 {best}, {other};"));
        k.line(format!("@{take} mov.b32 {best_i}, {oi};"));
        k.line(format!("min.u32 {ninf_i}, {ninf_i}, {on};"));
        k.line(format!("add.u32 {count}, {count}, {oc};"));
    }
    // Warp leaders publish four words each; thread 0 folds the 32 warps.
    let (leader, sa, off) = (p(&mut k), rd(&mut k), r(&mut k));
    k.line(format!("setp.eq.u32 {leader}, {lane}, 0;"));
    k.line(format!("shl.b32 {off}, {wid}, 4;"));
    k.line(format!("mov.u64 {sa}, smem;"));
    k.line(format!("cvt.u64.u32 {a}, {off};"));
    k.line(format!("add.u64 {sa}, {sa}, {a};"));
    k.line(format!("@{leader} st.shared.f32 [{sa}], {best};"));
    k.line(format!("@{leader} st.shared.u32 [{sa}+4], {best_i};"));
    k.line(format!("@{leader} st.shared.u32 [{sa}+8], {ninf_i};"));
    k.line(format!("@{leader} st.shared.u32 [{sa}+12], {count};"));
    k.line("bar.sync 0;");
    let zero = p(&mut k);
    k.line(format!("setp.ne.u32 {zero}, {tid}, 0;"));
    k.line(format!("@{zero} ret;"));
    k.line(format!("mov.u64 {sa}, smem;"));
    k.line(format!("mov.b32 {best}, 0fFF800000;"));
    k.line(format!("mov.b32 {best_i}, 0xffffffff;"));
    k.line(format!("mov.b32 {ninf_i}, 0xffffffff;"));
    k.line(format!("mov.u32 {count}, 0;"));
    for word in 0..32 {
        k.line(format!("ld.shared.f32 {other}, [{sa}+{}];", word * 16));
        k.line(format!("ld.shared.u32 {oi}, [{sa}+{}];", word * 16 + 4));
        k.line(format!("ld.shared.u32 {on}, [{sa}+{}];", word * 16 + 8));
        k.line(format!("ld.shared.u32 {oc}, [{sa}+{}];", word * 16 + 12));
        k.line(format!("setp.gt.f32 {take}, {other}, {best};"));
        k.line(format!("setp.eq.f32 {eq}, {other}, {best};"));
        k.line(format!("setp.lt.u32 {lower}, {oi}, {best_i};"));
        k.line(format!("and.pred {eq}, {eq}, {lower};"));
        k.line(format!("or.pred {take}, {take}, {eq};"));
        k.line(format!("@{take} mov.b32 {best}, {other};"));
        k.line(format!("@{take} mov.b32 {best_i}, {oi};"));
        k.line(format!("min.u32 {ninf_i}, {ninf_i}, {on};"));
        k.line(format!("add.u32 {count}, {count}, {oc};"));
    }
    // Nothing above negative infinity: the first element equal to it, if the row has one.
    let (none, bits, z) = (p(&mut k), r(&mut k), r(&mut k));
    k.line(format!("setp.eq.u32 {none}, {best_i}, 0xffffffff;"));
    k.line(format!("@{none} mov.b32 {best_i}, {ninf_i};"));
    k.line(format!("mov.b32 {bits}, {best};"));
    k.line(format!("mov.u32 {z}, 0;"));
    k.line(format!("mad.wide.u32 {a}, {row}, 16, {out};"));
    k.line(format!(
        "st.global.v4.u32 [{a}], {{{best_i}, {count}, {bits}, {z}}};"
    ));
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

/// The CPU reference: `(token, candidates, value bits)` as `GreedyPickRepr::of_row` states the rule.
#[must_use]
pub fn greedy_pick_reference(row: &[f32]) -> (u32, u32, u32) {
    let mut best = f32::NEG_INFINITY;
    let mut candidates = 0u32;
    for &value in row {
        if value > best {
            best = value;
        }
        if value > f32::NEG_INFINITY {
            candidates += 1;
        }
    }
    let token = row
        .iter()
        .position(|&value| value == best)
        .map_or(u32::MAX, |index| index as u32);
    (token, candidates, best.to_bits())
}

#[must_use]
/// **The picks of a split vocabulary joined**: `picks[rank][row]` is part `rank`'s pick of its own columns of the
/// row (a rank of a tensor group's, or a window of Gemma 4's drafter's head) (token counted from the rank's first column, `u32::MAX` when it held no equal to its largest), `bases[rank]`
/// that first column. The value is the fold `v > best` over the ranks in order from negative infinity, the token the
/// first rank's (so the lowest index among equals) that holds the value, the candidates the sum; a row nobody
/// holds a number in answers `u32::MAX`. The pick rule of the whole row, bit for bit.
pub fn join_picks(picks: &[Vec<[u32; 4]>], bases: &[u32], rows: usize) -> Vec<[u32; 4]> {
    (0..rows)
        .map(|row| {
            let mut best = f32::NEG_INFINITY;
            let mut best_bits = f32::NEG_INFINITY.to_bits();
            let mut candidates = 0u32;
            for rank in picks {
                let [token, count, bits, _] = rank[row];
                candidates += count;
                let value = f32::from_bits(bits);
                if token != u32::MAX && value > best {
                    best = value;
                    best_bits = bits;
                }
            }
            let token = picks
                .iter()
                .zip(bases)
                .find_map(|(rank, base)| {
                    let [token, _, bits, _] = rank[row];
                    (token != u32::MAX && f32::from_bits(bits) == best).then(|| base + token)
                })
                .unwrap_or(u32::MAX);
            [token, candidates, best_bits, 0]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_follows_the_pick_rule() {
        assert_eq!(
            greedy_pick_reference(&[1.0, 3.0, 3.0, 2.0]),
            (1, 4, 3.0f32.to_bits())
        );
        assert_eq!(
            greedy_pick_reference(&[f32::NAN, -1.0, f32::NAN]),
            (1, 1, (-1.0f32).to_bits())
        );
        assert_eq!(
            greedy_pick_reference(&[f32::NAN, f32::NAN]),
            (u32::MAX, 0, f32::NEG_INFINITY.to_bits())
        );
        assert_eq!(
            greedy_pick_reference(&[f32::NEG_INFINITY, f32::NAN, f32::NEG_INFINITY]),
            (0, 0, f32::NEG_INFINITY.to_bits())
        );
        assert_eq!(
            greedy_pick_reference(&[-0.0, 0.0]),
            (0, 2, (-0.0f32).to_bits())
        );
        greedy_pick_f32(Target::Sm121a).unwrap();
        assert!(launch_config(0).is_none());
    }
    #[test]
    fn windows_joined_are_the_whole_rows_pick() {
        let (nan, ninf) = (f32::NAN, f32::NEG_INFINITY);
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut noise = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        const WIDTH: usize = 96;
        let mut rows: Vec<Vec<f32>> = (0..64)
            .map(|_| (0..WIDTH).map(|_| (noise() % 7) as f32 - 3.0).collect())
            .collect();
        // a tie across two windows (the lower index wins), the two zeros across windows, a row of nothing but NaN (the
        // no-token pick), NaN beside numbers, a row of negative infinity, one of NaN and negative infinity
        rows.push(
            (0..WIDTH)
                .map(|i| if i == 40 || i == 70 { 2.0 } else { 1.0 })
                .collect(),
        );
        rows.push(
            (0..WIDTH)
                .map(|i| {
                    if i == 10 {
                        -0.0
                    } else if i < 40 {
                        -1.0
                    } else {
                        0.0
                    }
                })
                .collect(),
        );
        rows.push(vec![nan; WIDTH]);
        rows.push(
            (0..WIDTH)
                .map(|i| if i % 3 == 0 { nan } else { i as f32 })
                .collect(),
        );
        rows.push(vec![ninf; WIDTH]);
        rows.push(
            (0..WIDTH)
                .map(|i| if i < 50 { nan } else { ninf })
                .collect(),
        );
        for window in [16, 32, 40, WIDTH] {
            let parts: Vec<Vec<[u32; 4]>> = (0..WIDTH)
                .step_by(window)
                .map(|from| {
                    rows.iter()
                        .map(|row| {
                            let (token, candidates, bits) =
                                greedy_pick_reference(&row[from..(from + window).min(WIDTH)]);
                            [token, candidates, bits, 0]
                        })
                        .collect()
                })
                .collect();
            let bases: Vec<u32> = (0..WIDTH).step_by(window).map(|from| from as u32).collect();
            for (row, joined) in rows.iter().zip(join_picks(&parts, &bases, rows.len())) {
                let (token, candidates, bits) = greedy_pick_reference(row);
                assert_eq!(
                    joined,
                    [token, candidates, bits, 0],
                    "windows of {window}: {row:?}"
                );
            }
        }
    }
}
