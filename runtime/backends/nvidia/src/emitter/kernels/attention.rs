// =============================================================================
// File: attention.rs
// Description: The paged FP16 key/value cache's append (`kv_append_f16`: a step's keys and values rounded into the
//              pools at each row's position) and the half-precision conversions the backend's kernels and tests share.
// Example: kv_append_f16(Target::Sm121a)?
// =============================================================================

//! **Pool layout** (parameterised, this backend's own): per layer one key pool and one value pool of `f16`,
//! `[block][kv_head][position_in_block][head_dim]`, `block_positions` positions a block; a seat's `table` row
//! lists its pool blocks (`u32`, `max_blocks` a row); position `j` lives in `table[j / block_positions]`.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Builds `kv_append_f16`: `k`/`v` (`f32`, `[M][kv_heads][head_dim]`) rounded to `f16` into the pools at each row's
/// position.
///
/// # Errors
/// Only a builder error.
pub fn kv_append_f16(target: Target) -> Result<PtxKernel, EmitError> {
    let mut kb = KernelBuilder::new(target, "kv_append_f16")?;
    kb.exact_block([256, 1, 1])?;
    for name in ["k", "v", "k_pool", "v_pool", "table", "positions"] {
        kb.param(name, ArgKind::Ptr)?;
    }
    for name in ["kv_heads", "head_dim", "block_positions", "max_blocks", "m"] {
        kb.param(name, ArgKind::U32)?;
    }
    let (k, v, kp, vp, table, positions) = (
        kb.ld_param("k")?,
        kb.ld_param("v")?,
        kb.ld_param("k_pool")?,
        kb.ld_param("v_pool")?,
        kb.ld_param("table")?,
        kb.ld_param("positions")?,
    );
    let (kvh, hd, bp, mb, m) = (
        kb.ld_param("kv_heads")?,
        kb.ld_param("head_dim")?,
        kb.ld_param("block_positions")?,
        kb.ld_param("max_blocks")?,
        kb.ld_param("m")?,
    );
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let rd = |b: &mut KernelBuilder| b.reg(RegClass::B64);
    let (tid, gid, per_token, total, token, rest, head, d, pos, blk, slot, idx, src) = (
        r(&mut kb),
        r(&mut kb),
        r(&mut kb),
        r(&mut kb),
        r(&mut kb),
        r(&mut kb),
        r(&mut kb),
        r(&mut kb),
        r(&mut kb),
        r(&mut kb),
        r(&mut kb),
        r(&mut kb),
        r(&mut kb),
    );
    let (a, b2) = (rd(&mut kb), rd(&mut kb));
    let past = kb.reg(RegClass::Pred);
    let (x, h16) = (kb.reg(RegClass::F32), kb.reg(RegClass::B16));
    kb.line(format!("mov.u32 {tid}, %tid.x;"));
    kb.line(format!("mov.u32 {gid}, %ctaid.x;"));
    kb.line(format!("mad.lo.u32 {gid}, {gid}, 256, {tid};"));
    kb.line(format!("mul.lo.u32 {per_token}, {kvh}, {hd};"));
    kb.line(format!("mul.lo.u32 {total}, {per_token}, {m};"));
    kb.line(format!("setp.ge.u32 {past}, {gid}, {total};"));
    kb.line(format!("@{past} ret;"));
    kb.line(format!("div.u32 {token}, {gid}, {per_token};"));
    kb.line(format!("mul.lo.u32 {rest}, {token}, {per_token};"));
    kb.line(format!("sub.u32 {rest}, {gid}, {rest};"));
    kb.line(format!("div.u32 {head}, {rest}, {hd};"));
    kb.line(format!("mul.lo.u32 {d}, {head}, {hd};"));
    kb.line(format!("sub.u32 {d}, {rest}, {d};"));
    kb.line(format!("mad.wide.u32 {a}, {token}, 4, {positions};"));
    kb.line(format!("ld.global.u32 {pos}, [{a}];"));
    // block = table[token * max_blocks + pos / bp], slot = pos % bp
    kb.line(format!("div.u32 {blk}, {pos}, {bp};"));
    kb.line(format!("mul.lo.u32 {slot}, {blk}, {bp};"));
    kb.line(format!("sub.u32 {slot}, {pos}, {slot};"));
    kb.line(format!("mad.lo.u32 {blk}, {token}, {mb}, {blk};"));
    kb.line(format!("mad.wide.u32 {a}, {blk}, 4, {table};"));
    kb.line(format!("ld.global.u32 {blk}, [{a}];"));
    // pool element index = ((block * kv_heads + head) * bp + slot) * hd + d
    kb.line(format!("mad.lo.u32 {idx}, {blk}, {kvh}, {head};"));
    kb.line(format!("mad.lo.u32 {idx}, {idx}, {bp}, {slot};"));
    kb.line(format!("mad.lo.u32 {src}, {token}, {per_token}, {rest};"));
    for (input, pool) in [(k, kp), (v, vp)] {
        kb.line(format!("mad.wide.u32 {a}, {src}, 4, {input};"));
        kb.line(format!("ld.global.f32 {x}, [{a}];"));
        kb.line(format!("cvt.rn.f16.f32 {h16}, {x};"));
        kb.line(format!("mul.wide.u32 {b2}, {idx}, {hd};"));
        kb.line(format!("cvt.u64.u32 {a}, {d};"));
        kb.line(format!("add.u64 {b2}, {b2}, {a};"));
        kb.line(format!("shl.b64 {b2}, {b2}, 1;"));
        kb.line(format!("add.u64 {b2}, {b2}, {pool};"));
        kb.line(format!("st.global.b16 [{b2}], {h16};"));
    }
    kb.line("ret;");
    kb.finish()
}

/// The launch of `kv_append_f16`.
#[must_use]
pub fn append_launch_config(m: u32, kv_heads: u32, head_dim: u32) -> Option<LaunchConfig> {
    let threads = u64::from(m) * u64::from(kv_heads) * u64::from(head_dim);
    (threads > 0 && threads <= u64::from(u32::MAX)).then(|| LaunchConfig {
        grid: [
            u32::try_from(threads.div_ceil(256)).unwrap_or(u32::MAX),
            1,
            1,
        ],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// `f32` to `f16` bits, to nearest even (overflow to infinity, subnormals kept, NaN stays NaN).
#[must_use]
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 255 {
        return sign
            | 0x7c00
            | if mantissa != 0 {
                0x0200 | (mantissa >> 13) as u16
            } else {
                0
            };
    }
    let unbiased = exponent - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased >= -14 {
        let half_exp = (unbiased + 15) as u32;
        let mut h = (half_exp << 10) | (mantissa >> 13);
        let rest = mantissa & 0x1fff;
        if rest > 0x1000 || (rest == 0x1000 && (h & 1) == 1) {
            h += 1;
        }
        return sign | h as u16; // a carry into the exponent (up to infinity) is the correct rounding
    }
    if unbiased < -25 {
        return sign;
    }
    let full = mantissa | 0x0080_0000;
    let shift = (-unbiased - 14 + 13) as u32; // 14..=24
    let mut h = full >> shift;
    let rest = full & ((1 << shift) - 1);
    let halfway = 1u32 << (shift - 1);
    if rest > halfway || (rest == halfway && (h & 1) == 1) {
        h += 1;
    }
    sign | h as u16
}

/// `f16` bits widened to `f32` (exact).
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x03ff);
    let value = match (exponent, mantissa) {
        (0, 0) => sign,
        (0, m) => {
            let shift = m.leading_zeros() - 21; // normalise
            let m = (m << shift) & 0x03ff;
            sign | ((113 - shift) << 23) | (m << 13)
        }
        (31, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_conversions_round_trip_and_round_to_even() {
        for bits in 0..=u16::MAX {
            let v = f16_bits_to_f32(bits);
            if !v.is_nan() {
                assert_eq!(f32_to_f16_bits(v), bits, "{bits:#06x}");
            }
        }
        assert_eq!(f32_to_f16_bits(1.0 + 1.0 / 2048.0), 0x3c00); // tie to even
        assert_eq!(f32_to_f16_bits(70000.0), 0x7c00);
        assert_eq!(f32_to_f16_bits(1e-9), 0);
    }
}
