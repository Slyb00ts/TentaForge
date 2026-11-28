// =============================================================================
// File: imrope.rs
// Description: The text side of image input (ADR-0065): the interleaved multi-section rotary (IMROPE) of the Qwen 3.8
//              language model on the leading dimensions of a head, each rotary pair turned at the position id of its
//              section, and the substitution of image rows (half precision) for the embedding rows of the image pads.
// Example: let kernel = imrope::rotary_imrope_f32(Target::Sm86)?;
// =============================================================================

//! **Rotary.** Pair `i` of a head (`i` below `half`, elements `i` and `i + half` of the first `2 * half` channels, the
//! rotate-half pairing of [`super::rotary::rotary_f32`]) takes the position id of stream `i mod 3` while `i` is below
//! three times that stream's section: stream 0 is the sequence position `t`, stream 1 the grid row, stream 2 the grid
//! column; a pair outside every section reads position 0. The cosine and sine are the engine's table entry for
//! `(position, i)`, and the rotation is `(lo cos - hi sin, lo sin + hi cos)` with every product a `mul.rn`, exactly
//! [`super::rotary::rotary_f32`]'s, so a row whose three ids are equal turns to the bit as it does there.
//! `ids` is `[token][3]` of `u32`.
//!
//! **Substitution.** Row `r` of the residual stream is overwritten by row `map[r]` of the image rows (half precision,
//! widened exactly) unless `map[r]` is `u32::MAX`. The widening adds no rounding.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// The launch of [`rotary_imrope_f32`]: one thread a rotated pair, `m * heads * half` threads.
#[must_use]
pub fn rotary_launch_config(m: u32, heads: u32, half: u32) -> Option<LaunchConfig> {
    let total = u64::from(m) * u64::from(heads) * u64::from(half);
    (total > 0 && total <= u64::from(u32::MAX)).then(|| LaunchConfig {
        grid: [(total as u32).div_ceil(256), 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The launch of [`substitute_rows_f32`]: a block row a pass row, `width` columns.
#[must_use]
pub fn substitute_launch_config(m: u32, width: u32) -> Option<LaunchConfig> {
    (m > 0 && width > 0).then(|| LaunchConfig {
        grid: [width.div_ceil(256), m, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Builds `rotary_imrope_f32`. Parameters `x` (`f32`, `[token][head][head_dim]`, in place), `cos`, `sin`
/// (`[position][half]`), `ids` (`u32`, `[token][3]`), `heads`, `head_dim`, `half`, `m`, and the sections `s0`, `s1`,
/// `s2` (the pairs of stream 0, 1, 2 are those `i` below `3 * s` with `i mod 3` the stream). Block 256.
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn rotary_imrope_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "rotary_imrope_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["x", "cos", "sin", "ids"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["heads", "head_dim", "half", "m", "s0", "s1", "s2"] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, cos, sin, ids) = (
        k.ld_param("x")?,
        k.ld_param("cos")?,
        k.ld_param("sin")?,
        k.ld_param("ids")?,
    );
    let (heads, head_dim, half, m) = (
        k.ld_param("heads")?,
        k.ld_param("head_dim")?,
        k.ld_param("half")?,
        k.ld_param("m")?,
    );
    let (s0, s1, s2) = (k.ld_param("s0")?, k.ld_param("s1")?, k.ld_param("s2")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let (tid, gid, per_token, token, rest, head, i, pos, tab, base) = (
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
    let (stream, third, limit) = (r(&mut k), r(&mut k), r(&mut k));
    let (past, match_stream, below, has_stream) = (p(&mut k), p(&mut k), p(&mut k), p(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {gid}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {gid}, {gid}, 256, {tid};"));
    k.line(format!("mul.lo.u32 {per_token}, {heads}, {half};"));
    k.line(format!("mul.lo.u32 {rest}, {per_token}, {m};"));
    k.line(format!("setp.ge.u32 {past}, {gid}, {rest};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("div.u32 {token}, {gid}, {per_token};"));
    k.line(format!("mul.lo.u32 {rest}, {token}, {per_token};"));
    k.line(format!("sub.u32 {rest}, {gid}, {rest};"));
    k.line(format!("div.u32 {head}, {rest}, {half};"));
    k.line(format!("mul.lo.u32 {i}, {head}, {half};"));
    k.line(format!("sub.u32 {i}, {rest}, {i};"));
    // the stream of pair i: 3 (none) unless i mod 3 names a stream whose section still covers i
    k.line(format!("rem.u32 {third}, {i}, 3;"));
    k.line(format!("mov.u32 {stream}, 3;"));
    for (which, section) in [(0u32, s0), (1, s1), (2, s2)] {
        k.line(format!("setp.eq.u32 {match_stream}, {third}, {which};"));
        k.line(format!("mul.lo.u32 {limit}, {section}, 3;"));
        k.line(format!("setp.lt.u32 {below}, {i}, {limit};"));
        k.line(format!("and.pred {match_stream}, {match_stream}, {below};"));
        k.line(format!("@{match_stream} mov.u32 {stream}, {which};"));
    }
    let (a, b) = (rd(&mut k), rd(&mut k));
    k.line(format!("mov.u32 {pos}, 0;"));
    k.line(format!("setp.lt.u32 {has_stream}, {stream}, 3;"));
    k.line(format!("mad.lo.u32 {tab}, {token}, 3, {stream};"));
    k.line(format!("mad.wide.u32 {a}, {tab}, 4, {ids};"));
    k.line(format!("@{has_stream} ld.global.u32 {pos}, [{a}];"));
    k.line(format!("mad.lo.u32 {tab}, {pos}, {half}, {i};"));
    let (c, s, lo, hi) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k));
    k.line(format!("mad.wide.u32 {a}, {tab}, 4, {cos};"));
    k.line(format!("ld.global.f32 {c}, [{a}];"));
    k.line(format!("mad.wide.u32 {a}, {tab}, 4, {sin};"));
    k.line(format!("ld.global.f32 {s}, [{a}];"));
    k.line(format!("mad.lo.u32 {base}, {token}, {heads}, {head};"));
    k.line(format!("mad.lo.u32 {base}, {base}, {head_dim}, {i};"));
    k.line(format!("mad.wide.u32 {a}, {base}, 4, {x};"));
    k.line(format!("mul.wide.u32 {b}, {half}, 4;"));
    k.line(format!("add.u64 {b}, {a}, {b};"));
    k.line(format!("ld.global.f32 {lo}, [{a}];"));
    k.line(format!("ld.global.f32 {hi}, [{b}];"));
    let (t0, t1, o_lo, o_hi) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k));
    k.line(format!("mul.rn.f32 {t0}, {lo}, {c};"));
    k.line(format!("mul.rn.f32 {t1}, {hi}, {s};"));
    k.line(format!("sub.rn.f32 {o_lo}, {t0}, {t1};"));
    k.line(format!("mul.rn.f32 {t0}, {lo}, {s};"));
    k.line(format!("mul.rn.f32 {t1}, {hi}, {c};"));
    k.line(format!("add.rn.f32 {o_hi}, {t0}, {t1};"));
    k.line(format!("st.global.f32 [{a}], {o_lo};"));
    k.line(format!("st.global.f32 [{b}], {o_hi};"));
    k.line("ret;");
    k.finish()
}

/// Builds `substitute_rows_f32`. Parameters `x` (`f32`, `[row][width]`, in place), `rows` (`f16`, `[image row][width]`),
/// `map` (`u32`, an image row or `u32::MAX` a pass row), `width`. Block 256, launch [`substitute_launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn substitute_rows_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "substitute_rows_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["x", "rows", "map"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("width", ArgKind::U32)?;
    let (x, rows, map) = (k.ld_param("x")?, k.ld_param("rows")?, k.ld_param("map")?);
    let width = k.ld_param("width")?;
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (tid, col, row, image, idx) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (outside, none) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    let (a, d) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let (h, v) = (k.reg(RegClass::B16), k.reg(RegClass::F32));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {col}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {col}, {col}, 256, {tid};"));
    k.line(format!("setp.ge.u32 {outside}, {col}, {width};"));
    k.line(format!("@{outside} ret;"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    k.line(format!("mad.wide.u32 {a}, {row}, 4, {map};"));
    k.line(format!("ld.global.u32 {image}, [{a}];"));
    k.line(format!("setp.eq.u32 {none}, {image}, 0xffffffff;"));
    k.line(format!("@{none} ret;"));
    k.line(format!("mad.lo.u32 {idx}, {image}, {width}, {col};"));
    k.line(format!("mad.wide.u32 {d}, {idx}, 2, {rows};"));
    k.line(format!("ld.global.b16 {h}, [{d}];"));
    k.line(format!("cvt.f32.f16 {v}, {h};"));
    k.line(format!("mad.lo.u32 {idx}, {row}, {width}, {col};"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 4, {x};"));
    k.line(format!("st.global.f32 [{a}], {v};"));
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_image_kernels_build_for_both_targets() {
        for target in [Target::Sm86, Target::Sm121a] {
            assert!(rotary_imrope_f32(target).is_ok());
            assert!(substitute_rows_f32(target).is_ok());
        }
    }

    #[test]
    fn the_launches_cover_every_pair_and_row() {
        assert_eq!(
            rotary_launch_config(3, 24, 32).expect("a launch").grid,
            [9, 1, 1]
        );
        assert_eq!(
            substitute_launch_config(7, 5120).expect("a launch").grid,
            [20, 7, 1]
        );
        assert!(rotary_launch_config(0, 24, 32).is_none());
        assert!(substitute_launch_config(0, 8).is_none());
    }
}
