// =============================================================================
// File: muse_glimmer_kernels.rs
// Description: Muse Glimmer's own kernels beside the per-token INT8 product (`q4k_token_gemm`): the head
//              preparation of heads of 128 (the q and k norms times their stored gains, the rotary by the block's
//              pairs on a rotating layer, no value norm, the keys and values written at their place of the pool), and
//              the head's multiplier, each logit times `logit_scale` by one f32 multiply after the head's product
//              (ADR-0016 amendment of 2026-12-19, never folded into the weights; the soft cap stays the host's).
// Example: let scale = muse_glimmer_logit_scale_f32(Target::Sm121a)?;
// =============================================================================

//! **The head's multiplier.** The definition writes `m · (W h)`: the product's `f32` logit, then one `mul.rn.f32` by
//! `m` (`muse-glimmer.logit_scale`, 0.19611613 in the 30B), in place over the logits rows. Each element is a function of
//! itself alone, so a row's bits are the same alone and in any batch; the cap `cap · tanh(z / cap)` (20) is applied by
//! the host's picks (ABI 71), never here.
//!
//! **The head preparation** (ADR-0016 amendment of 2026-12-19, the oracle's order): each query and key head of 128 is
//! normed weightless, `x · inverse` (the norm's order `super::rms_norm::rms_norm_reference`'s: a head is a row of 256
//! threads whose last 128 hold `+0`), then times its stored gain (`attn_q_norm`, 3.87 on the 30B; `attn_k_norm`, 1), then
//! on a rotating layer turned by the row's angles: pair `i` the elements `(2i, 2i + 1)` of a GGUF (the block's word
//! [`MUSE_GLIMMER_PAIRS_INTERLEAVED`]) or `(i, i + 64)` of a release, `(lo, hi) -> (lo c - hi s, hi c + lo s)`, each
//! product rounded. A value head is written as it is. Every output is rounded to `f16` once.

use super::gemma4_kernels::{emit_inverse, emit_pool_place, emit_thread, regs};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// The block's word for pairs of adjacent elements (a GGUF's), `tenta_execution_artifact::MUSE_GLIMMER_PAIRS_INTERLEAVED`.
pub const MUSE_GLIMMER_PAIRS_INTERLEAVED: u32 =
    tenta_execution_artifact::MUSE_GLIMMER_PAIRS_INTERLEAVED;

/// The width of a Muse Glimmer head.
pub const MUSE_GLIMMER_HEAD: u32 = 128;

/// Threads of a head preparation's block: a norm's row of 256, the last 128 holding `+0`.
const HEAD_THREADS: u32 = 256;

/// Builds `muse_glimmer_head_prep_h128_f32`: parameters `planes, q_gain, k_gain, angles, q_out, k_pool, v_pool, table,
/// positions, origins, q_heads, kv_heads, plane_row, pitch, head_stride, slot_stride, max_blocks, rotates, pairs, eps`.
/// Row `r`'s heads are read from `planes + r · plane_row` (`f32`, the q|k|v product's row: the query heads, then the key
/// heads, then the value heads, 128 each); a query head is written to `q_out` (`[m][q_heads][128]` halves), a key or
/// value head at its row's place of the pools (`emit_pool_place`'s, halves). `rotates` zero turns nothing (a NoPE
/// layer); `pairs` is the block's rotary word. Row `r`'s angles are `angles[r · 128 ..]`: the 64 cosines, then the 64
/// sines. A block a head; launch [`head_prep_launch_config`].
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn muse_glimmer_head_prep_f32(target: Target) -> Result<PtxKernel, EmitError> {
    head_prep(target, false)
}

/// The sliced form appends the two slice words used by attention and writes only owned KV rows.
pub(crate) fn head_prep(target: Target, sliced: bool) -> Result<PtxKernel, EmitError> {
    let head = MUSE_GLIMMER_HEAD;
    let mut k = KernelBuilder::new(target, "muse_glimmer_head_prep_h128_f32")?;
    k.exact_block([HEAD_THREADS, 1, 1])?;
    // the warp sums, then the head for a pair's other element
    k.shared(32 + 4 * head, 0);
    for name in [
        "planes",
        "q_gain",
        "k_gain",
        "angles",
        "q_out",
        "k_pool",
        "v_pool",
        "table",
        "positions",
        "origins",
    ] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in [
        "q_heads",
        "kv_heads",
        "plane_row",
        "pitch",
        "head_stride",
        "slot_stride",
        "max_blocks",
        "rotates",
        "pairs",
    ] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("eps", ArgKind::F32)?;
    if sliced {
        k.param("slice_first", ArgKind::U32)?;
        k.param("slice_shift", ArgKind::U32)?;
    }
    let (planes, q_gain, k_gain, angles, q_out) = (
        k.ld_param("planes")?,
        k.ld_param("q_gain")?,
        k.ld_param("k_gain")?,
        k.ld_param("angles")?,
        k.ld_param("q_out")?,
    );
    let (q_heads, kv_heads, plane_row, rotates, pairs, eps) = (
        k.ld_param("q_heads")?,
        k.ld_param("kv_heads")?,
        k.ld_param("plane_row")?,
        k.ld_param("rotates")?,
        k.ld_param("pairs")?,
        k.ld_param("eps")?,
    );
    let (tid, lane, wid) = emit_thread(&mut k);
    let r = regs(&mut k, RegClass::B32, 7);
    let (all, row, index, column, element, count, word) =
        (r[0], r[1], r[2], r[3], r[4], r[5], r[6]);
    let p = regs(&mut k, RegClass::Pred, 6);
    let (is_query, is_key, turns, is_value, live, first) = (p[0], p[1], p[2], p[3], p[4], p[5]);
    let d = regs(&mut k, RegClass::B64, 2);
    let (at, gain) = (d[0], d[1]);
    let f = regs(&mut k, RegClass::F32, 6);
    let (value, partial, g, cosine, sine, other) = (f[0], f[1], f[2], f[3], f[4], f[5]);
    // block `b`: row `b / all`, head `b % all` of the query heads, then the key heads, then the value heads
    k.line(format!("mad.lo.u32 {all}, {kv_heads}, 2, {q_heads};"));
    k.line(format!("mov.u32 {index}, %ctaid.x;"));
    k.line(format!("div.u32 {row}, {index}, {all};"));
    k.line(format!("rem.u32 {index}, {index}, {all};"));
    // the head's first column in the row of the plane (the heads lie in the plane in this order)
    k.line(format!("mul.lo.u32 {column}, {index}, {head};"));
    k.line(format!("setp.lt.u32 {is_query}, {index}, {q_heads};"));
    k.line(format!("sub.u32 {element}, {index}, {q_heads};"));
    k.line(format!("setp.lt.u32 {is_key}, {element}, {kv_heads};"));
    k.line(format!("not.pred {is_value}, {is_query};"));
    k.line(format!("and.pred {is_key}, {is_key}, {is_value};"));
    k.line(format!("or.pred {turns}, {is_query}, {is_key};"));
    k.line(format!("not.pred {is_value}, {turns};"));
    // the head's place among its kind's heads
    k.line(format!("@!{is_query} mov.u32 {index}, {element};"));
    k.line(format!("@{is_value} sub.u32 {index}, {index}, {kv_heads};"));
    let writes = sliced.then(|| {
        let owns = k.reg(RegClass::Pred);
        k.line(format!("setp.eq.u32 {owns}, 0, 0;"));
        owns
    });
    let place = emit_pool_place(&mut k, (row, index), (is_query, is_key), writes, false)?;
    // thread `t < 128` holds element `t`; the others `+0`
    k.line(format!("setp.lt.u32 {live}, {tid}, {head};"));
    k.line(format!("mov.b32 {value}, 0f00000000;"));
    k.line(format!("mad.lo.u32 {count}, {row}, {plane_row}, {column};"));
    k.line(format!("add.u32 {count}, {count}, {tid};"));
    k.line(format!("mad.wide.u32 {at}, {count}, 4, {planes};"));
    k.line(format!("@{live} ld.global.f32 {value}, [{at}];"));
    k.line(format!("mul.rn.f32 {partial}, {value}, {value};"));
    k.line(format!("mov.u32 {count}, {head};"));
    let inverse = emit_inverse(&mut k, partial, lane, wid, count, eps, 0);
    k.line(format!("mov.u64 {gain}, {k_gain};"));
    k.line(format!("@{is_query} mov.u64 {gain}, {q_gain};"));
    k.line(format!("mad.wide.u32 {at}, {tid}, 4, {gain};"));
    let gained = k.reg(RegClass::Pred);
    k.line(format!("and.pred {gained}, {turns}, {live};"));
    k.line(format!("@{turns} mul.rn.f32 {value}, {value}, {inverse};"));
    k.line(format!("@{gained} ld.global.nc.f32 {g}, [{at}];"));
    k.line(format!("@{gained} mul.rn.f32 {value}, {value}, {g};"));
    // the rotary (a query or key head of a rotating layer): every thread of the block takes the same branch
    let still = k.reg(RegClass::Pred);
    k.line(format!("setp.eq.u32 {still}, {rotates}, 0;"));
    k.line(format!("or.pred {still}, {still}, {is_value};"));
    k.line(format!("@{still} bra.uni TURNED;"));
    let (mine, theirs, pair) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    k.line(format!("mov.u32 {mine}, smem;"));
    k.line(format!("add.u32 {mine}, {mine}, 32;"));
    // pairs of adjacent elements: the other `t ^ 1`, pair `t / 2`, the first the even; else halves: `t ^ 64`, `t % 64`,
    // the first below 64
    let adjacent = k.reg(RegClass::Pred);
    k.line(format!(
        "setp.eq.u32 {adjacent}, {pairs}, {MUSE_GLIMMER_PAIRS_INTERLEAVED};"
    ));
    k.line(format!("xor.b32 {theirs}, {tid}, 64;"));
    k.line(format!("@{adjacent} xor.b32 {theirs}, {tid}, 1;"));
    k.line(format!("and.b32 {pair}, {tid}, 63;"));
    k.line(format!("@{adjacent} shr.u32 {pair}, {tid}, 1;"));
    k.line(format!("setp.lt.u32 {first}, {tid}, 64;"));
    k.line(format!("and.b32 {word}, {tid}, 1;"));
    let even = k.reg(RegClass::Pred);
    k.line(format!("setp.eq.u32 {even}, {word}, 0;"));
    k.line(format!("@{adjacent} mov.pred {first}, {even};"));
    k.line(format!("mad.lo.u32 {theirs}, {theirs}, 4, {mine};"));
    k.line(format!("mad.lo.u32 {mine}, {tid}, 4, {mine};"));
    k.line(format!("@{live} st.shared.f32 [{mine}], {value};"));
    k.line("bar.sync 0;");
    k.line(format!("@{live} ld.shared.f32 {other}, [{theirs}];"));
    k.line(format!("mul.lo.u32 {count}, {row}, {head};"));
    k.line(format!("add.u32 {count}, {count}, {pair};"));
    k.line(format!("mad.wide.u32 {at}, {count}, 4, {angles};"));
    k.line(format!("@{live} ld.global.nc.f32 {cosine}, [{at}];"));
    k.line(format!(
        "@{live} ld.global.nc.f32 {sine}, [{at}+{}];",
        4 * head / 2
    ));
    // the first element: lo c - hi s; the second: hi c + lo s
    k.line(format!("mul.rn.f32 {value}, {value}, {cosine};"));
    k.line(format!("mul.rn.f32 {other}, {other}, {sine};"));
    let second = k.reg(RegClass::Pred);
    k.line(format!("not.pred {second}, {first};"));
    k.line(format!("@{first} sub.rn.f32 {value}, {value}, {other};"));
    k.line(format!("@{second} add.rn.f32 {value}, {value}, {other};"));
    k.label("TURNED")?;
    // the outputs rounded to `f16`: a query head into the query rows, a key or value head at its place of the pool
    let half = k.reg(RegClass::B16);
    let (query_store, pool_store) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    k.line(format!("and.pred {query_store}, {is_query}, {live};"));
    k.line(format!("not.pred {pool_store}, {is_query};"));
    k.line(format!("and.pred {pool_store}, {pool_store}, {live};"));
    if let Some(owns) = writes {
        k.line(format!("and.pred {pool_store}, {pool_store}, {owns};"));
    }
    k.line(format!("cvt.rn.f16.f32 {half}, {value};"));
    k.line(format!("mad.lo.u32 {count}, {row}, {q_heads}, {index};"));
    k.line(format!("mad.lo.u32 {count}, {count}, {head}, {tid};"));
    k.line(format!("mad.wide.u32 {at}, {count}, 2, {q_out};"));
    k.line(format!("@{query_store} st.global.b16 [{at}], {half};"));
    k.line(format!("mad.wide.u32 {at}, {tid}, 2, {place};"));
    k.line(format!("@{pool_store} st.global.b16 [{at}], {half};"));
    k.line("ret;");
    k.finish()
}

/// The launch of [`muse_glimmer_head_prep_f32`] for `m` rows of `q_heads` query heads and `kv_heads` key and value
/// heads: a block a head; `None` for no row or a grid past 32 bits.
#[must_use]
pub fn head_prep_launch_config(m: u32, q_heads: u32, kv_heads: u32) -> Option<LaunchConfig> {
    let blocks = u64::from(m) * (u64::from(q_heads) + 2 * u64::from(kv_heads));
    let values = u64::from(m) * u64::from(q_heads.max(kv_heads)) * u64::from(MUSE_GLIMMER_HEAD);
    (m > 0
        && q_heads > 0
        && kv_heads > 0
        && blocks <= u64::from(u32::MAX)
        && values <= u64::from(u32::MAX) / 4)
        .then_some(LaunchConfig {
            grid: [blocks as u32, 1, 1],
            block: [HEAD_THREADS, 1, 1],
            dynamic_shared_bytes: 0,
        })
}

/// **The host's definition of one prepared head** ([`muse_glimmer_head_prep_f32`] before its `f16` rounding): `gain`
/// `None` for a value head (written as it is), else the norm of 256 threads' order times the gain, then turned by
/// `angles` (the 64 cosines, then the 64 sines) where given, `pairs` the block's word.
#[must_use]
pub fn head_prep_reference(
    head: &[f32],
    gain: Option<&[f32]>,
    angles: Option<&[f32]>,
    pairs: u32,
    epsilon: f32,
) -> Vec<f32> {
    let Some(gain) = gain else {
        return head.to_vec();
    };
    let mut normed = super::rms_norm::rms_norm_reference(head, gain, epsilon);
    if let Some(angles) = angles {
        let half = head.len() / 2;
        let (cosines, sines) = angles.split_at(half);
        for i in 0..half {
            let (lo, hi) = if pairs == MUSE_GLIMMER_PAIRS_INTERLEAVED {
                (2 * i, 2 * i + 1)
            } else {
                (i, i + half)
            };
            let (low, high) = (normed[lo], normed[hi]);
            normed[lo] = low * cosines[i] - high * sines[i];
            normed[hi] = high * cosines[i] + low * sines[i];
        }
    }
    normed
}

/// Threads of a block.
const MUSE_GLIMMER_THREADS: u32 = 256;

/// Builds `muse_glimmer_logit_scale_f32`: parameters `z, n, scale`, `z[i] = z[i] * scale` for `i < n`, one
/// `mul.rn.f32` an element, in place. Launch: [`logit_scale_launch`].
///
/// # Errors
/// Only a builder error.
pub fn muse_glimmer_logit_scale_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "muse_glimmer_logit_scale_f32")?;
    k.exact_block([MUSE_GLIMMER_THREADS, 1, 1])?;
    k.param("z", ArgKind::Ptr)?;
    k.param("n", ArgKind::U32)?;
    k.param("scale", ArgKind::F32)?;
    let (z, n, scale) = (k.ld_param("z")?, k.ld_param("n")?, k.ld_param("scale")?);
    let (tid, idx) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    let (past, off, at) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    let value = k.reg(RegClass::F32);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!(
        "mad.lo.u32 {idx}, {idx}, {MUSE_GLIMMER_THREADS}, {tid};"
    ));
    k.line(format!("setp.ge.u32 {past}, {idx}, {n};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mul.wide.u32 {off}, {idx}, 4;"));
    k.line(format!("add.u64 {at}, {z}, {off};"));
    k.line(format!("ld.global.f32 {value}, [{at}];"));
    k.line(format!("mul.rn.f32 {value}, {value}, {scale};"));
    k.line(format!("st.global.f32 [{at}], {value};"));
    k.line("ret;");
    k.finish()
}

/// The launch of [`muse_glimmer_logit_scale_f32`] over `n` logits; `None` for none.
#[must_use]
pub fn logit_scale_launch(n: u32) -> Option<LaunchConfig> {
    (n > 0).then_some(LaunchConfig {
        grid: [n.div_ceil(MUSE_GLIMMER_THREADS), 1, 1],
        block: [MUSE_GLIMMER_THREADS, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The host's definition of one scaled logit: the product's `z` times `scale`, rounded once.
#[must_use]
pub fn logit_scale_reference(z: f32, scale: f32) -> f32 {
    z * scale
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The multiplier is one rounded multiply an element, in place**: the build is its one `mul.rn.f32` between one
    /// load and one store of the same address, so a logit is `z · m` rounded once (the reference's), never a fused or
    /// folded form.
    ///
    /// **Mutation.** Emit `mul.f32` (no rounding mode) or a second store: the counts below fail.
    #[test]
    fn the_head_multiplier_is_one_rounded_multiply_in_place() {
        for target in [Target::Sm86, Target::Sm121a] {
            let kernel = muse_glimmer_logit_scale_f32(target).expect("built");
            let ptx = kernel.image.text();
            assert_eq!(ptx.matches("mul.rn.f32").count(), 1, "{target:?}");
            assert_eq!(ptx.matches("ld.global.f32").count(), 1, "{target:?}");
            assert_eq!(ptx.matches("st.global.f32").count(), 1, "{target:?}");
        }
        assert_eq!(logit_scale_launch(0), None);
        let launch = logit_scale_launch(202_048).expect("a launch");
        assert!(launch.grid[0] * launch.block[0] >= 202_048);
        assert_eq!(logit_scale_reference(2.0, 0.196_116_13), 2.0 * 0.196_116_13);
    }
}
