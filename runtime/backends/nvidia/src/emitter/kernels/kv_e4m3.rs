// =============================================================================
// File: kv_e4m3.rs
// Description: The E4M3 codec of the NVIDIA key/value cache (ADR-0050 amendment of 2026-10-25, the AMD S14 scheme):
//              device functions that turn an `f32` into an E4M3 code (round to nearest even, saturating at +-448, NaN
//              the code 0x7f) and a code back into the `f32` it means, in portable integer PTX (the sm_86 profile has
//              no `cvt` to or from E4M3), the kernels that exercise them, and the CPU mirror the tests hold them to.
// Example: e4m3_encode_f32(Target::Sm86)?; e4m3_decode_f32(Target::Sm86)?
// =============================================================================

//! **The codec's definition** is `tenta_state::encoding::codec::{e4m3_from_f32, e4m3_to_f32}`: the code whose value is
//! nearest the input (ties to the even code, the sign of a zero kept, a magnitude past 448 clamped to 448, infinity the
//! same, NaN the code `0x7f`); a code means `sign * 2^(e - 7) * (1 + m / 8)` for exponent field `e` of 1 to 15 and
//! `sign * m * 2^-9` for `e = 0`, and `0x7f`, `0xff` mean nothing. The device does it with integers:
//!
//! - a magnitude below `2^-6` is `round-half-even(|x| * 512)`, a code 0 to 8 (8 is the smallest normal, `2^-6`);
//! - a magnitude from `2^-6` below 448 adds `0x7ffff` and the bit 20 of the magnitude's bits (half-even) and re-biases
//!   the exponent by 120: `(bits + 0x7ffff + ((bits >> 20) & 1) - (120 << 23)) >> 20`, whose carry rounds up through
//!   the exponent;
//! - from 448 up the code is `0x7e`; the sign bit becomes bit 7; NaN is `0x7f`.
//!
//! Launch both kernels: block `(256, 1, 1)`, grid `(ceil(n / 256), 1, 1)`, one thread an element
//! ([`launch_config`]).

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// The largest finite E4M3 magnitude.
pub const KV_E4M3_MAX: f32 = 448.0;

/// The CPU mirror of the device encoder: the integer algorithm of the module docs.
#[must_use]
pub fn e4m3_encode_bits(value: f32) -> u8 {
    let bits = value.to_bits();
    let sign = ((bits >> 31) as u8) << 7;
    let a = bits & 0x7fff_ffff;
    if a > 0x7f80_0000 {
        return 0x7f;
    }
    let magnitude = if a >= 0x43e0_0000 {
        0x7e
    } else if a < 0x3c80_0000 {
        // round half even of |x| * 512 (exact: a power of two)
        (f32::from_bits(a) * 512.0).round_ties_even() as u8
    } else {
        let lsb = (a >> 20) & 1;
        ((a + 0x7_ffff + lsb - (120 << 23)) >> 20) as u8
    };
    sign | magnitude
}

/// The value a code means (`None` for 0x7f and 0xff), as the oracle's `e4m3_to_f32`.
#[must_use]
pub fn e4m3_decode_bits(code: u8) -> Option<f32> {
    let sign = if code & 0x80 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from((code >> 3) & 0x0f);
    let mantissa = i32::from(code & 0x07);
    if exponent == 0x0f && mantissa == 0x07 {
        return None;
    }
    let magnitude = if exponent == 0 {
        mantissa as f32 / 512.0
    } else {
        (1.0 + mantissa as f32 / 8.0) * 2f32.powi(exponent - 7)
    };
    Some(sign * magnitude)
}

/// The launch of [`e4m3_encode_f32`] and [`e4m3_decode_f32`] for `n` elements.
#[must_use]
pub fn launch_config(n: u32) -> LaunchConfig {
    LaunchConfig {
        grid: [n.div_ceil(256).max(1), 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    }
}

/// Emits the encoder: `dst` (a `b32` register) the E4M3 code of the `f32` in `src`, in the low eight bits.
pub fn emit_e4m3_encode(k: &mut KernelBuilder, dst: Reg, src: Reg) {
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (bits, a, sign, t, lsb, normal, subnormal) = (r(k), r(k), r(k), r(k), r(k), r(k), r(k));
    let magnitude = f32_reg(k);
    let (is_sub, is_big, is_nan) = (pred(k), pred(k), pred(k));
    k.line(format!("mov.b32 {bits}, {src};"));
    k.line(format!("and.b32 {a}, {bits}, 0x7fffffff;"));
    k.line(format!("shr.u32 {sign}, {bits}, 24;"));
    k.line(format!("and.b32 {sign}, {sign}, 0x80;"));
    // the normal range: half-even add, re-bias, shift
    k.line(format!("shr.u32 {lsb}, {a}, 20;"));
    k.line(format!("and.b32 {lsb}, {lsb}, 1;"));
    k.line(format!("add.u32 {t}, {a}, 0x7ffff;"));
    k.line(format!("add.u32 {t}, {t}, {lsb};"));
    k.line(format!("sub.u32 {t}, {t}, 0x3c000000;"));
    k.line(format!("shr.u32 {normal}, {t}, 20;"));
    // below 2^-6: |x| * 512 rounded half even
    k.line(format!("mov.b32 {magnitude}, {a};"));
    k.line(format!("mul.rn.f32 {magnitude}, {magnitude}, 0f44000000;"));
    k.line(format!("cvt.rni.u32.f32 {subnormal}, {magnitude};"));
    k.line(format!("setp.lt.u32 {is_sub}, {a}, 0x3c800000;"));
    k.line(format!("setp.ge.u32 {is_big}, {a}, 0x43e00000;"));
    k.line(format!("setp.gt.u32 {is_nan}, {a}, 0x7f800000;"));
    k.line(format!("selp.b32 {dst}, {subnormal}, {normal}, {is_sub};"));
    k.line(format!("selp.b32 {dst}, 0x7e, {dst}, {is_big};"));
    k.line(format!("or.b32 {dst}, {dst}, {sign};"));
    k.line(format!("selp.b32 {dst}, 0x7f, {dst}, {is_nan};"));
}

/// Emits the decoder: `dst` (an `f32` register) the value of the code in the low eight bits of `code`; NaN for the
/// two codes that mean nothing.
pub fn emit_e4m3_decode(k: &mut KernelBuilder, dst: Reg, code: Reg) {
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (sign, e, m, bits, low) = (r(k), r(k), r(k), r(k), r(k));
    let sub_value = f32_reg(k);
    let (is_sub, is_nan) = (pred(k), pred(k));
    k.line(format!("and.b32 {sign}, {code}, 0x80;"));
    k.line(format!("shl.b32 {sign}, {sign}, 24;"));
    k.line(format!("shr.u32 {e}, {code}, 3;"));
    k.line(format!("and.b32 {e}, {e}, 15;"));
    k.line(format!("and.b32 {m}, {code}, 7;"));
    // normal: ((e + 120) << 23) | (m << 20)
    k.line(format!("add.u32 {bits}, {e}, 120;"));
    k.line(format!("shl.b32 {bits}, {bits}, 23;"));
    k.line(format!("shl.b32 {low}, {m}, 20;"));
    k.line(format!("or.b32 {bits}, {bits}, {low};"));
    // subnormal: m * 2^-9
    k.line(format!("cvt.rn.f32.u32 {sub_value}, {m};"));
    k.line(format!("mul.rn.f32 {sub_value}, {sub_value}, 0f3b000000;"));
    k.line(format!("mov.b32 {low}, {sub_value};"));
    k.line(format!("setp.eq.u32 {is_sub}, {e}, 0;"));
    k.line(format!("selp.b32 {bits}, {low}, {bits}, {is_sub};"));
    k.line(format!("and.b32 {low}, {code}, 0x7f;"));
    k.line(format!("setp.eq.u32 {is_nan}, {low}, 0x7f;"));
    k.line(format!("selp.b32 {bits}, 0x7fc00000, {bits}, {is_nan};"));
    k.line(format!("or.b32 {bits}, {bits}, {sign};"));
    k.line(format!("mov.b32 {dst}, {bits};"));
}

/// Emits the cache's decoder, the value of [`emit_e4m3_decode`] for every code an encoder writes (`|code| < 0x7f`): the
/// seven magnitude bits placed under an `f32` exponent field (bias 127) read the code's value divided by 2^120 (the
/// subnormals too: `m * 2^-129` against `m * 2^-9`, so no `cvt` and no select), and the product by 2^120 is exact; the
/// sign bit is the code's own. The two NaN codes (`0x7f`, `0xff`), which no encoder emits, decode to +-480 here. Five
/// integer instructions and a multiply in place of the exact decoder's twenty.
pub fn emit_e4m3_decode_fast(k: &mut KernelBuilder, dst: Reg, code: Reg) {
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (bits, sign) = (r(k), r(k));
    k.line(format!("shl.b32 {bits}, {code}, 20;"));
    k.line(format!("and.b32 {bits}, {bits}, 0x07f00000;"));
    k.line(format!("shl.b32 {sign}, {code}, 24;"));
    k.line(format!("and.b32 {sign}, {sign}, 0x80000000;"));
    k.line(format!("or.b32 {bits}, {bits}, {sign};"));
    k.line(format!("mov.b32 {dst}, {bits};"));
    k.line(format!("mul.rn.f32 {dst}, {dst}, 0f7b800000;"));
}

fn f32_reg(k: &mut KernelBuilder) -> Reg {
    k.reg(RegClass::F32)
}

fn pred(k: &mut KernelBuilder) -> Reg {
    k.reg(RegClass::Pred)
}

/// Builds `e4m3_encode_f32(x, codes, n)`: `codes[i]` (a `u32`) the code of `x[i]`.
///
/// # Errors
/// Only a builder error.
pub fn e4m3_encode_f32(target: Target) -> Result<PtxKernel, EmitError> {
    exercise(target, "e4m3_encode_f32", Exercise::Encode)
}

/// Builds `e4m3_decode_f32(codes, y, n)`: `y[i]` the value of the code in the low byte of `codes[i]` (a `u32`).
///
/// # Errors
/// Only a builder error.
pub fn e4m3_decode_f32(target: Target) -> Result<PtxKernel, EmitError> {
    exercise(target, "e4m3_decode_f32", Exercise::Decode)
}

/// Builds `e4m3_decode_fast_f32(codes, y, n)`: [`e4m3_decode_f32`] with the cache's decoder ([`emit_e4m3_decode_fast`]).
///
/// # Errors
/// Only a builder error.
pub fn e4m3_decode_fast_f32(target: Target) -> Result<PtxKernel, EmitError> {
    exercise(target, "e4m3_decode_fast_f32", Exercise::DecodeFast)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Exercise {
    Encode,
    Decode,
    DecodeFast,
}

fn exercise(target: Target, name: &str, which: Exercise) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([256, 1, 1])?;
    k.param("src", ArgKind::Ptr)?;
    k.param("dst", ArgKind::Ptr)?;
    k.param("n", ArgKind::U32)?;
    let (src, dst, n) = (k.ld_param("src")?, k.ld_param("dst")?, k.ld_param("n")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (tid, gid) = (r(&mut k), r(&mut k));
    let past = pred(&mut k);
    let a = k.reg(RegClass::B64);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {gid}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {gid}, {gid}, 256, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {gid}, {n};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mad.wide.u32 {a}, {gid}, 4, {src};"));
    if which == Exercise::Encode {
        let (x, code) = (f32_reg(&mut k), r(&mut k));
        k.line(format!("ld.global.f32 {x}, [{a}];"));
        emit_e4m3_encode(&mut k, code, x);
        k.line(format!("mad.wide.u32 {a}, {gid}, 4, {dst};"));
        k.line(format!("st.global.u32 [{a}], {code};"));
    } else {
        let (code, y) = (r(&mut k), f32_reg(&mut k));
        k.line(format!("ld.global.u32 {code}, [{a}];"));
        if which == Exercise::DecodeFast {
            emit_e4m3_decode_fast(&mut k, y, code);
        } else {
            emit_e4m3_decode(&mut k, y, code);
        }
        k.line(format!("mad.wide.u32 {a}, {gid}, 4, {dst};"));
        k.line(format!("st.global.f32 [{a}], {y};"));
    }
    k.line("ret;");
    k.finish()
}

/// **The bytes of one pool block of one plane of an E4M3 cache**: `kv_heads x block_positions x head_dim`, a code an
/// element and no scale (every engine's layout, ADR-0050 amendment of 2026-12-16; a layer's static scales are the
/// launch's).
#[must_use]
pub const fn block_bytes(kv_heads: u32, block_positions: u32, head_dim: u32) -> u64 {
    kv_heads as u64 * block_positions as u64 * head_dim as u64
}

/// The CPU definition of one element's cache code under its layer's static scale (`k_scale` or `v_scale`, the
/// release's declared scale or 1): the code of `x / scale` (`f32` division, rounded to nearest), saturating at +-448,
/// NaN the code `0x7f`, as vLLM writes a static FP8 cache.
#[must_use]
pub fn kv_code(x: f32, scale: f32) -> u8 {
    e4m3_encode_bits(x / scale)
}

/// The launch of [`kv_append_e4m3`] for `m` tokens of `kv_heads` heads: a warp a (token, head), eight to a block.
#[must_use]
pub fn append_launch_config(m: u32, kv_heads: u32) -> Option<LaunchConfig> {
    let warps = u64::from(m) * u64::from(kv_heads);
    (warps > 0).then(|| LaunchConfig {
        grid: [u32::try_from(warps.div_ceil(8)).unwrap_or(u32::MAX), 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Builds `kv_append_e4m3`: the keys (interleaved rotary, `mul.rn`/`sub.rn`/`add.rn` as `rotary_interleaved_f32`)
/// and the values of a step's tokens written into the plain E4M3 pools at each token's position (ADR-0050 amendment of
/// 2026-12-16, one layout for every engine): an element's code is [`kv_code`] of it under its layer's static scale
/// (`k_scale` for the keys, `v_scale` for the values; `div.rn`, [`emit_e4m3_encode`]), a byte an element and no scale
/// a position, so a row of key head `h` at a block's slot `s` holds its `head_dim` codes at
/// `block * block_bytes + (h * block_positions + s) * head_dim`, as the half pool's row is at twice that. The queries
/// are rotated by `rotary_interleaved_f32` as before.
///
/// Parameters `k, v, cos, sin, positions, k_pool, v_pool, table, kv_heads, head_dim, block_positions, max_blocks,
/// block_bytes, m` and `k_scale`, `v_scale` (`f32`); `head_dim` an even width of at most 256
/// ([`append_launch_config`]).
///
/// # Errors
/// Only a builder error.
pub fn kv_append_e4m3(target: Target) -> Result<PtxKernel, EmitError> {
    kv_append(target, "kv_append_e4m3", true)
}

/// Builds `kv_quantise_append_e4m3`: [`kv_append_e4m3`] for keys that are already rotated (the hybrid Qwen engine rotates
/// queries and keys with its own partial rotary first); the same parameters (`cos`, `sin` unread), the same rows.
///
/// # Errors
/// Only a builder error.
pub fn kv_quantise_append_e4m3(target: Target) -> Result<PtxKernel, EmitError> {
    kv_append(target, "kv_quantise_append_e4m3", false)
}

#[allow(clippy::too_many_lines)]
fn kv_append(target: Target, name: &str, rotate_keys: bool) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([256, 1, 1])?;
    for name in [
        "k",
        "v",
        "cos",
        "sin",
        "positions",
        "k_pool",
        "v_pool",
        "table",
    ] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in [
        "kv_heads",
        "head_dim",
        "block_positions",
        "max_blocks",
        "block_bytes",
        "m",
    ] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("k_scale", ArgKind::F32)?;
    k.param("v_scale", ArgKind::F32)?;
    let (kk, v, cos, sin, positions) = (
        k.ld_param("k")?,
        k.ld_param("v")?,
        k.ld_param("cos")?,
        k.ld_param("sin")?,
        k.ld_param("positions")?,
    );
    let (kp, vp, table) = (
        k.ld_param("k_pool")?,
        k.ld_param("v_pool")?,
        k.ld_param("table")?,
    );
    let (kvh, hd, bp, mb, bs, m) = (
        k.ld_param("kv_heads")?,
        k.ld_param("head_dim")?,
        k.ld_param("block_positions")?,
        k.ld_param("max_blocks")?,
        k.ld_param("block_bytes")?,
        k.ld_param("m")?,
    );
    let (k_scale, v_scale) = (k.ld_param("k_scale")?, k.ld_param("v_scale")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (tid, lane, warp, token, head, pos, half, blk, slot, tmp) = (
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
    let past = pred(&mut k);
    let (a, b, code_at) = (rd(&mut k), rd(&mut k), rd(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    k.line(format!("mov.u32 {tmp}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {warp}, {tmp}, 8, {warp};"));
    k.line(format!("mul.lo.u32 {tmp}, {m}, {kvh};"));
    k.line(format!("setp.ge.u32 {past}, {warp}, {tmp};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("div.u32 {token}, {warp}, {kvh};"));
    k.line(format!("mul.lo.u32 {tmp}, {token}, {kvh};"));
    k.line(format!("sub.u32 {head}, {warp}, {tmp};"));
    k.line(format!("shr.u32 {half}, {hd}, 1;"));
    k.line(format!("mad.wide.u32 {a}, {token}, 4, {positions};"));
    k.line(format!("ld.global.u32 {pos}, [{a}];"));
    // the pool block and the slot of the token's position
    k.line(format!("div.u32 {blk}, {pos}, {bp};"));
    k.line(format!("mul.lo.u32 {slot}, {blk}, {bp};"));
    k.line(format!("sub.u32 {slot}, {pos}, {slot};"));
    k.line(format!("mad.lo.u32 {blk}, {token}, {mb}, {blk};"));
    k.line(format!("mad.wide.u32 {a}, {blk}, 4, {table};"));
    k.line(format!("ld.global.u32 {blk}, [{a}];"));
    // row start = block * block_bytes + (head * bp + slot) * head_dim: the row's codes
    let row = r(&mut k);
    k.line(format!("mad.lo.u32 {row}, {head}, {bp}, {slot};"));
    k.line(format!("mul.wide.u32 {code_at}, {row}, {hd};"));
    k.line(format!("mul.wide.u32 {a}, {blk}, {bs};"));
    k.line(format!("add.u64 {code_at}, {code_at}, {a};"));
    // the source rows: (token * kv_heads + head) * head_dim
    let src = r(&mut k);
    k.line(format!("mad.lo.u32 {src}, {token}, {kvh}, {head};"));
    k.line(format!("mul.lo.u32 {src}, {src}, {hd};"));
    // per lane: pairs j = 0..head_dim/64 (i = lane + 32 j), two values each; a pair past the head is dead
    let pairs = 4usize;
    let pair_live: Vec<Reg> = (0..pairs).map(|_| pred(&mut k)).collect();
    let pair_i: Vec<Reg> = (0..pairs).map(|_| r(&mut k)).collect();
    for (j, (live, i)) in pair_live.iter().zip(&pair_i).enumerate() {
        k.line(format!("add.u32 {i}, {lane}, {};", 32 * j));
        k.line(format!("setp.lt.u32 {live}, {i}, {half};"));
    }
    let vals: Vec<Reg> = (0..2 * pairs).map(|_| f(&mut k)).collect();
    let (c, sn, t0, t1, x, q) = (
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
    );
    let code = r(&mut k);
    for (plane, (source, pool, scale)) in [(kk, kp, k_scale), (v, vp, v_scale)]
        .into_iter()
        .enumerate()
    {
        let rotate = plane == 0 && rotate_keys;
        // load (and rotate) the lane's values
        for (j, (live, i)) in pair_live.iter().zip(&pair_i).enumerate() {
            let (lo, hi) = (vals[2 * j], vals[2 * j + 1]);
            k.line(format!("mov.b32 {lo}, 0f00000000;"));
            k.line(format!("mov.b32 {hi}, 0f00000000;"));
            k.line(format!("shl.b32 {tmp}, {i}, 1;"));
            k.line(format!("add.u32 {tmp}, {tmp}, {src};"));
            k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {source};"));
            k.line(format!("@{live} ld.global.f32 {lo}, [{a}];"));
            k.line(format!("@{live} ld.global.f32 {hi}, [{a}+4];"));
            if rotate {
                k.line(format!("mad.lo.u32 {tmp}, {pos}, {half}, {i};"));
                k.line(format!("mov.b32 {c}, 0f3f800000;"));
                k.line(format!("mov.b32 {sn}, 0f00000000;"));
                k.line(format!("mad.wide.u32 {b}, {tmp}, 4, {cos};"));
                k.line(format!("@{live} ld.global.f32 {c}, [{b}];"));
                k.line(format!("mad.wide.u32 {b}, {tmp}, 4, {sin};"));
                k.line(format!("@{live} ld.global.f32 {sn}, [{b}];"));
                k.line(format!("mul.rn.f32 {t0}, {lo}, {c};"));
                k.line(format!("mul.rn.f32 {t1}, {hi}, {sn};"));
                k.line(format!("sub.rn.f32 {x}, {t0}, {t1};"));
                k.line(format!("mul.rn.f32 {t0}, {lo}, {sn};"));
                k.line(format!("mul.rn.f32 {t1}, {hi}, {c};"));
                k.line(format!("add.rn.f32 {hi}, {t0}, {t1};"));
                k.line(format!("mov.b32 {lo}, {x};"));
            }
        }
        // the codes of `x / scale`
        for (j, (live, i)) in pair_live.iter().zip(&pair_i).enumerate() {
            k.line(format!("shl.b32 {tmp}, {i}, 1;"));
            k.line(format!("cvt.u64.u32 {b}, {tmp};"));
            k.line(format!("add.u64 {b}, {b}, {code_at};"));
            k.line(format!("add.u64 {b}, {b}, {pool};"));
            for (e, val) in [vals[2 * j], vals[2 * j + 1]].into_iter().enumerate() {
                k.line(format!("div.rn.f32 {q}, {val}, {scale};"));
                emit_e4m3_encode(&mut k, code, q);
                k.line(format!("@{live} st.global.u8 [{b}+{e}], {code};"));
            }
        }
    }
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The oracle's rule, by search over the 256 codes: the nearest value, a tie to the even code, the sign of a zero
    /// kept, NaN the first code that means nothing, a magnitude past the top clamped.
    fn nearest(value: f32) -> u8 {
        if value.is_nan() {
            return 0x7f;
        }
        if value.is_infinite() {
            return if value < 0.0 { 0xfe } else { 0x7e };
        }
        // a magnitude past the top clamps (the search would see only f64 absorption)
        let value = value.clamp(-KV_E4M3_MAX, KV_E4M3_MAX);
        let mut best: Option<((f64, bool, u8), u8)> = None;
        for code in 0..=255u8 {
            let Some(v) = e4m3_decode_bits(code) else {
                continue;
            };
            let distance = (f64::from(v) - f64::from(value)).abs();
            let other_sign = v.is_sign_negative() != value.is_sign_negative();
            let key = (distance, other_sign, code & 1);
            if best.is_none_or(|(k, _)| key < k) {
                best = Some((key, code));
            }
        }
        best.expect("a code").1
    }

    #[test]
    fn the_integer_algorithm_is_the_nearest_code_for_the_edges_and_a_dense_sweep() {
        let mut values = vec![
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            448.0,
            -448.0,
            447.9,
            464.0,
            463.999,
            500.0,
            1e30,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            2f32.powi(-6),
            2f32.powi(-7),
            2f32.powi(-9),
            2f32.powi(-10),
            1.5 * 2f32.powi(-10),
            1e-30,
            -1e-30,
            f32::from_bits(1),
        ];
        // every midpoint between neighbouring codes and the float just either side of it
        let decoded: Vec<f32> = (0..=0x7eu8).filter_map(e4m3_decode_bits).collect();
        for pair in decoded.windows(2) {
            let mid = (pair[0] + pair[1]) / 2.0;
            for v in [
                mid,
                f32::from_bits(mid.to_bits() - 1),
                f32::from_bits(mid.to_bits() + 1),
            ] {
                values.push(v);
                values.push(-v);
            }
        }
        // a deterministic sweep of the exponent range
        let mut s = 0x1234_5678_9abc_def0u64;
        for _ in 0..200_000 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let v = f32::from_bits((s >> 32) as u32);
            if v.is_finite() && v.abs() < 1000.0 {
                values.push(v);
            }
        }
        for v in values {
            let want = nearest(v);
            let got = e4m3_encode_bits(v);
            assert_eq!(
                got,
                want,
                "{v:e} ({:#x}): got {got:#04x}, nearest {want:#04x}",
                v.to_bits()
            );
        }
    }

    #[test]
    fn every_code_decodes_and_encodes_back() {
        for code in 0..=255u8 {
            match e4m3_decode_bits(code) {
                None => assert!(code & 0x7f == 0x7f),
                Some(v) => assert_eq!(e4m3_encode_bits(v), code, "{code:#04x} = {v}"),
            }
        }
    }

    #[test]
    fn the_codec_kernels_build_for_every_target() {
        for target in [Target::Sm86, Target::Sm121a] {
            assert!(e4m3_encode_f32(target).is_ok());
            assert!(e4m3_decode_f32(target).is_ok());
        }
    }
}
