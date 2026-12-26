// =============================================================================
// File: q8_gemm.rs
// Description: Q8_0 weights on the integer matrix unit: the activation quantiser (per 32 elements, one `f32` scale
//              and 32 signed bytes), the product `mma.m16n8k32 s8` over tile-major weight codes, and the embedding
//              gather of a Q8_0 table. The NVFP4 profile keeps its attention gate, recurrent output, coefficient
//              projections, embedding and head in Q8_0.
// Example: q8_gemm_s8(Target::Sm121a, 4)?
// =============================================================================

//! **Arithmetic** (llama.cpp's Q8_0 x Q8_1 dot, in this engine's order): an activation block of 32 elements has the
//! scale `d = amax / 127` and the codes `q = clamp(rint(x / d), -127, 127)` (`d = 0`: zero codes; a non-finite block
//! is NaN-scaled); a weight block is `s8` codes under its `f16` scale (held as `f32`). Each 32-element block is one
//! exact `s32` dot product on the matrix unit; an output element is `acc = fma(f32(dot), ws * xs, acc)` over the
//! blocks in ascending order from zero, so it is a function of its row and its token alone, whatever the tile.
//!
//! **Layouts.** Weight codes, tile-major ([`q8_tile_major_repack`]): tile `r * (K / 32) + s` (16 rows, 32 elements) is
//! 512 bytes, lane `l = 4g + t` holding at byte `16 l` the words `a0..a3` of the `s8` fragment (row `g` then `g + 8`
//! at `k = 4t`, then both at `k = 16 + 4t`). Weight scales `f32`, `K / 32` a row. Activation codes row-major bytes,
//! `K` a row, scales `f32`, `K / 32` a row.

use super::mxfp4_gemm::{TILED_ROW_BYTES, TILED_ROWS, TILED_STAGES, TILED_TOKENS};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Builds `q8_quantize_f32`: `f32` activations to `s8` codes and `f32` scales. One warp a block of 32 elements; block
/// `(128, 1, 1)`, grid `(ceil(M * K / 32 / 4), 1, 1)`; `K` a multiple of 32.
///
/// # Errors
/// Only a builder error.
pub fn q8_quantize_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "q8_quantize_f32")?;
    k.exact_block([128, 1, 1])?;
    for name in ["x", "x_codes", "x_scale"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, x_codes, x_scale) = (
        k.ld_param("x")?,
        k.ld_param("x_codes")?,
        k.ld_param("x_scale")?,
    );
    let (kk, m) = (k.ld_param("k")?, k.ld_param("m")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (tid, lane, wid, w, blocks, total) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let done = p(&mut k);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("mov.u32 {w}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {w}, {w}, 4, {wid};"));
    k.line(format!("shr.u32 {blocks}, {kk}, 5;"));
    k.line(format!("mul.lo.u32 {total}, {m}, {blocks};"));
    k.line(format!("setp.ge.u32 {done}, {w}, {total};"));
    k.line(format!("@{done} ret;"));
    // element index = w * 32 + lane (a block of 32 never straddles a row)
    let (idx, addr) = (r(&mut k), rd(&mut k));
    k.line(format!("mad.lo.u32 {idx}, {w}, 32, {lane};"));
    k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {x};"));
    let (v, av) = (f(&mut k), f(&mut k));
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    k.line(format!("abs.f32 {av}, {v};"));
    let (bits, other_bits, other) = (r(&mut k), r(&mut k), f(&mut k));
    for offset in [16, 8, 4, 2, 1] {
        k.line(format!("mov.b32 {bits}, {av};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {other}, {other_bits};"));
        k.line(format!("max.NaN.f32 {av}, {av}, {other};"));
    }
    let (ab, field, nonfinite, zero) = (r(&mut k), r(&mut k), p(&mut k), p(&mut k));
    k.line(format!("mov.b32 {ab}, {av};"));
    k.line(format!("shr.u32 {field}, {ab}, 23;"));
    k.line(format!("and.b32 {field}, {field}, 255;"));
    k.line(format!("setp.eq.u32 {nonfinite}, {field}, 255;"));
    k.line(format!("setp.eq.f32 {zero}, {av}, 0f00000000;"));
    let (d, y, q) = (f(&mut k), f(&mut k), r(&mut k));
    k.line(format!("div.rn.f32 {d}, {av}, 0f42FE0000;")); // 127
    k.line(format!("div.rn.f32 {y}, {v}, {d};"));
    k.line(format!("@{zero} mov.b32 {y}, 0;"));
    k.line(format!("@{nonfinite} mov.b32 {y}, 0;"));
    k.line(format!("cvt.rni.s32.f32 {q}, {y};"));
    k.line(format!("max.s32 {q}, {q}, -127;"));
    k.line(format!("min.s32 {q}, {q}, 127;"));
    let (out, h) = (rd(&mut k), k.reg(RegClass::B16));
    k.line(format!("cvt.u64.u32 {out}, {idx};"));
    k.line(format!("add.u64 {out}, {out}, {x_codes};"));
    k.line(format!("cvt.u16.u32 {h}, {q};"));
    k.line(format!("st.global.u8 [{out}], {h};"));
    let first = p(&mut k);
    k.line(format!("setp.eq.u32 {first}, {lane}, 0;"));
    k.line(format!("@{nonfinite} mov.b32 {d}, 0x7fc00000;"));
    k.line(format!("mad.wide.u32 {out}, {w}, 4, {x_scale};"));
    k.line(format!("@{first} st.global.f32 [{out}], {d};"));
    k.line("ret;");
    k.finish()
}

/// The launch of `q8_quantize_f32` for `m` rows of `k` elements.
#[must_use]
pub fn quantize_launch_config(k: u32, m: u32) -> Option<LaunchConfig> {
    (k > 0 && k.is_multiple_of(32) && m > 0 && u64::from(m) * u64::from(k) <= 1 << 32).then(|| {
        LaunchConfig {
            grid: [(m * (k / 32)).div_ceil(4), 1, 1],
            block: [128, 1, 1],
            dynamic_shared_bytes: 0,
        }
    })
}

/// The depth of the FP8 product's `cp.async` ring (the best of three, four and five on the GB10).
pub const FP8_TILED_STAGES: u32 = 3;

/// The most a code of E4M3 holds, and the floor of a token's scale: `s_t = max(max|x| / 448, 1 / (448 * 512))`.
pub const FP8_ROW_FLOOR: f32 = 1.0 / (448.0 * 512.0);

/// Builds `fp8_quantize_f32(x, x_codes, x_scale, k, m)`: a token's `f32` row to E4M3 codes under one `f32` scale
/// `s_t = max(max|x| / 448, 1 / (448 * 512))` (`div.rn`; the maximum is the NaN-propagating one, so a NaN in the row
/// makes the scale and every code NaN); a code is `x / s_t` (`div.rn`, rounded once to `f32`) through the codec's
/// saturating nearest-even encoder ([`super::kv_e4m3::emit_e4m3_encode`]). One block of 256 threads a token, grid
/// `(M, 1, 1)`; the answer is a function of the row alone. `K` a multiple of 4.
///
/// # Errors
/// Only a builder error.
pub fn fp8_quantize_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "fp8_quantize_f32")?;
    k.exact_block([256, 1, 1])?;
    k.shared(32, 0);
    for name in ["x", "x_codes", "x_scale"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, x_codes, x_scale) = (
        k.ld_param("x")?,
        k.ld_param("x_codes")?,
        k.ld_param("x_scale")?,
    );
    let (kk, m) = (k.ld_param("k")?, k.ld_param("m")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (tid, lane, wid, token, sbase, i) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let done = p(&mut k);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {token}, %ctaid.x;"));
    k.line(format!("setp.ge.u32 {done}, {token}, {m};"));
    k.line(format!("@{done} ret;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("mov.u32 {sbase}, smem;"));
    let (row, addr) = (rd(&mut k), rd(&mut k));
    k.line(format!("mad.wide.u32 {row}, {token}, {kk}, 0;"));
    k.line(format!("shl.b64 {row}, {row}, 2;"));
    k.line(format!("add.u64 {row}, {row}, {x};"));
    let (v, av, peak) = (f(&mut k), f(&mut k), f(&mut k));
    k.line(format!("mov.b32 {peak}, 0f00000000;"));
    let more = p(&mut k);
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("MAXLOOP")?;
    k.line(format!("setp.ge.u32 {more}, {i}, {kk};"));
    k.line(format!("@{more} bra MAXDONE;"));
    k.line(format!("mad.wide.u32 {addr}, {i}, 4, {row};"));
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    k.line(format!("abs.f32 {av}, {v};"));
    k.line(format!("max.NaN.f32 {peak}, {peak}, {av};"));
    k.line(format!("add.u32 {i}, {i}, 256;"));
    k.line("bra MAXLOOP;");
    k.label("MAXDONE")?;
    let (bits, other_bits, other) = (r(&mut k), r(&mut k), f(&mut k));
    for offset in [16, 8, 4, 2, 1] {
        k.line(format!("mov.b32 {bits}, {peak};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {other}, {other_bits};"));
        k.line(format!("max.NaN.f32 {peak}, {peak}, {other};"));
    }
    let (slot, first) = (r(&mut k), p(&mut k));
    k.line(format!("shl.b32 {slot}, {wid}, 2;"));
    k.line(format!("add.u32 {slot}, {slot}, {sbase};"));
    k.line(format!("setp.eq.u32 {first}, {lane}, 0;"));
    k.line(format!("@{first} st.shared.f32 [{slot}], {peak};"));
    k.line("bar.sync 0;");
    k.line(format!("mov.b32 {peak}, 0f00000000;"));
    for w in 0..8u32 {
        k.line(format!("ld.shared.f32 {other}, [{sbase}+{}];", 4 * w));
        k.line(format!("max.NaN.f32 {peak}, {peak}, {other};"));
    }
    let scale = f(&mut k);
    k.line(format!("div.rn.f32 {scale}, {peak}, 0f43E00000;")); // 448
    // the floor: a NaN scale stays NaN (`max.NaN`)
    k.line(format!(
        "max.NaN.f32 {scale}, {scale}, 0f{:08X};",
        FP8_ROW_FLOOR.to_bits()
    ));
    let (code, h, out, y) = (r(&mut k), k.reg(RegClass::B16), rd(&mut k), f(&mut k));
    let one = p(&mut k);
    k.line(format!("setp.eq.u32 {one}, {tid}, 0;"));
    k.line(format!("mad.wide.u32 {out}, {token}, 4, {x_scale};"));
    k.line(format!("@{one} st.global.f32 [{out}], {scale};"));
    k.line(format!("mad.wide.u32 {out}, {token}, {kk}, {x_codes};"));
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("CODELOOP")?;
    k.line(format!("setp.ge.u32 {more}, {i}, {kk};"));
    k.line(format!("@{more} bra CODEDONE;"));
    k.line(format!("mad.wide.u32 {addr}, {i}, 4, {row};"));
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    k.line(format!("div.rn.f32 {y}, {v}, {scale};"));
    super::kv_e4m3::emit_e4m3_encode(&mut k, code, y);
    k.line(format!("cvt.u64.u32 {addr}, {i};"));
    k.line(format!("add.u64 {addr}, {addr}, {out};"));
    k.line(format!("cvt.u16.u32 {h}, {code};"));
    k.line(format!("st.global.u8 [{addr}], {h};"));
    k.line(format!("add.u32 {i}, {i}, 256;"));
    k.line("bra CODELOOP;");
    k.label("CODEDONE")?;
    k.line("ret;");
    k.finish()
}

/// The launch of [`fp8_quantize_f32`] for `m` rows of `k` elements.
#[must_use]
pub fn fp8_quantize_launch_config(k: u32, m: u32) -> Option<LaunchConfig> {
    (k > 0 && k.is_multiple_of(4) && m > 0).then_some(LaunchConfig {
        grid: [m, 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The steps of [`q8_gemm_s8`] a warp of one token group loads before computing them on `target` (a warp of `groups`
/// groups `q8_narrow_loads(target) / groups`, at least one): a narrow product is a few warps that each walk the whole
/// contraction, so its time is the loads' latency once a batch instead of once a step. Measured on sm_86 alone (Qwen3.5
/// 4B decode, one client 205.2 -> 210.6 tokens a second, `evidence/TF-P02-104/nvidia-decode-products-20261206.md`); any
/// other card loads one step at a time.
const fn q8_narrow_loads(target: Target) -> u32 {
    match target {
        Target::Sm86 => 8,
        _ => 1,
    }
}

/// Builds `q8_gemm_s8<groups>`: the product of tile-major `s8` weights by quantised activations, `groups` groups of
/// eight tokens a warp (the weight fragments are loaded once for all of them). Block `(32, 1, 1)`, grid
/// `(N / 16, ceil(M / (8 * groups)), 1)` ([`gemm_launch_config`]); `K` a multiple of 32, `N` of 16. The output is
/// `out[token][row]`, `f32`, the order and rounding documented at the top of this file.
///
/// # Errors
/// A group count outside `1..=8` or a builder error.
pub fn q8_gemm_s8(target: Target, groups: u32) -> Result<PtxKernel, EmitError> {
    q8_gemm_s8_build(target, groups, Form::Grouped, Scales::F32)
}

/// Builds `q8_gemm_s8_sliced_g<groups>`: [`q8_gemm_s8`] over **one slice of the contraction a block-plane**
/// (`%ctaid.z` of `%nctaid.z` equal slices, [`super::k_slices::k_slices`]): plane `z` walks the blocks of 32 of its slice
/// in ascending order from zero, the same chain of `fma` as [`q8_gemm_s8`]'s restricted to the slice, and writes its
/// partial sums to plane `z` of `out` (`[slices][M][N]` `f32`); [`super::k_slices::sum_slices`] adds the planes in
/// ascending order. One slice writes `out` itself. The prompt form is [`q8_gemm_s8_tiled_sliced`], the same bits.
/// Launch [`sliced_launch_config`].
///
/// # Errors
/// A group count outside `1..=8` or a builder error.
pub fn q8_gemm_s8_sliced(target: Target, groups: u32) -> Result<PtxKernel, EmitError> {
    q8_gemm_s8_build(target, groups, Form::Sliced, Scales::F32)
}

/// Builds `q8_gemm_s8_sliced_g<groups>_f16_scales`: [`q8_gemm_s8_sliced`] over **weights whose block scales are the
/// file's `f16`** (`w_scale` two bytes a block, row-major, `K / 32` a row), each widened to `f32` (`cvt.f32.f16`, exact)
/// before the same chain: the bits of [`q8_gemm_s8_sliced`] over the widened scales. Launch [`sliced_launch_config`].
///
/// # Errors
/// A group count outside `1..=8` or a builder error.
pub fn q8_gemm_s8_sliced_f16_scales(target: Target, groups: u32) -> Result<PtxKernel, EmitError> {
    q8_gemm_s8_build(target, groups, Form::Sliced, Scales::F16)
}

/// The launch of [`q8_gemm_s8_sliced`] of `groups` groups for `n` rows of `k` elements, `m` tokens and `slices` slices:
/// [`gemm_launch_config`] with `slices` block-planes; `None` where `slices` does not divide `k / 64` or the planes'
/// outputs pass 32 bits.
#[must_use]
pub fn sliced_launch_config(
    k: u32,
    n: u32,
    m: u32,
    groups: u32,
    slices: u32,
) -> Option<LaunchConfig> {
    let mut config = gemm_launch_config(k, n, m, groups)?;
    (slices > 0
        && k.is_multiple_of(64)
        && (k / 64).is_multiple_of(slices)
        && u64::from(m) * u64::from(n) * u64::from(slices) <= 1 << 32)
        .then(|| {
            config.grid[2] = slices;
            config
        })
}

/// **The width of a weight matrix's block scales** as a product reads them: `f32` (the default, every engine but the
/// Stream engine) or the file's own `f16` (two bytes a block of 32, the same row-major layout at half the width), widened
/// to `f32` in the kernel before the same chain, so the same bits as over the widened `f32` scales.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Scales {
    F32,
    F16,
}

/// The forms of the grouped product's builder: [`q8_gemm_s8`], [`q8_gemm_s8_sliced`] and [`q8_gemm_s8_decode`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum Form {
    Grouped,
    Sliced,
    /// The ring's depth in steps and the warps of a block (a tile each).
    Decode(u32, u32),
}

/// **The steps of [`q8_gemm_s8_decode`]'s ring of loads** on `target`: a warp keeps this many steps' operands in flight,
/// the next step's loads issued as each step is computed. Measured on the GB10 alone (diagnostic, one decode row,
/// `q8_gemm`'s `the_decode_product_times`, four warps a block): 2,048 x 248,320 2,465 us (`q8_gemm_s8_g1`) -> 2,457 (4),
/// 2,408 (8), 2,397 (12), 2,347 (16); 2,048 x 12,288 126.8 -> 120.6 us. Past 16 the registers grow and nothing is left:
/// at 16 the product reads its codes and `f32` scales at 244 GB/s, the rate of its codes read alone (241 to 245 GB/s
/// with no scale read). The other targets take the GB10's depth, unmeasured.
const fn decode_ring(target: Target) -> u32 {
    match target {
        Target::Sm86 | Target::Sm89 | Target::Sm121a => 16,
    }
}

/// Builds `q8_gemm_s8_decode`: **[`q8_gemm_s8`] of one token group for a decode pass of up to eight rows**, each warp's
/// loads a ring of [`decode_ring`] steps deep (step `s + depth`'s weight fragment, scales and activation fragment issued
/// as step `s` is computed), so a wide product's warps keep the card's memory busy instead of waiting one step's latency
/// a step. Every output is the same chain as [`q8_gemm_s8`]'s (the same `s32` block dot, `fma(f32(dot), ws * xs, acc)`
/// over the blocks in ascending order from `+0`), so the same bits at every row count, and [`q8_gemm_s8_tiled_sliced`]'s
/// of one slice. **Two outputs**: the rows below `split` (a multiple of 16) are written to `out` (`[m][split]`), the
/// rows from `split` on to `out2` (`[m][n - split]`), so one launch writes a merged matrix's two products to their own
/// buffers (`split = n` writes `out` alone). Parameters `w_codes, w_scale, x_codes, x_scale, out, out2, k, n, m, split`;
/// block `(32, DECODE_WARPS, 1)`, a warp a tile, grid `(ceil(N / 16 / DECODE_WARPS), 1, 1)` ([`decode_launch_config`]); `K` a
/// multiple of 32, `N` of 16.
///
/// # Errors
/// Only a builder error.
pub fn q8_gemm_s8_decode(target: Target) -> Result<PtxKernel, EmitError> {
    q8_gemm_s8_build(
        target,
        1,
        Form::Decode(decode_ring(target), DECODE_WARPS),
        Scales::F32,
    )
}

/// Builds `q8_gemm_s8_decode_f16_scales`: [`q8_gemm_s8_decode`] over **weights whose block scales are the file's `f16`**
/// (`w_scale` two bytes a block, row-major, `K / 32` a row), each loaded in the ring as its two bytes and widened to
/// `f32` (`cvt.f32.f16`, exact) when its step is computed: the bits of [`q8_gemm_s8_decode`] over the widened scales,
/// two bytes fewer read a block. Parameters and launch as [`q8_gemm_s8_decode`] ([`decode_launch_config`]). On the GB10
/// (diagnostic, one decode row, `the_half_scale_decode_product_times`): the vocabulary head 2,048 x 248,320 2,380 ->
/// 2,212 us, 2,048 x 12,288 about 121 -> 113 us.
///
/// # Errors
/// Only a builder error.
pub fn q8_gemm_s8_decode_f16_scales(target: Target) -> Result<PtxKernel, EmitError> {
    q8_gemm_s8_build(
        target,
        1,
        Form::Decode(decode_ring(target), DECODE_WARPS),
        Scales::F16,
    )
}

/// The most rows of a pass [`q8_gemm_s8_decode`] computes: its one group of eight tokens.
pub const DECODE_MOST_TOKENS: u32 = 8;

/// The launch of [`q8_gemm_s8_decode`] for `n` rows of `k` elements, `m` tokens (1 to [`DECODE_MOST_TOKENS`]) and the outputs
/// split at `split` (a multiple of 16 up to `n`).
#[must_use]
pub fn decode_launch_config(k: u32, n: u32, m: u32, split: u32) -> Option<LaunchConfig> {
    decode_warps_launch_config(k, n, m, split, DECODE_WARPS)
}

fn decode_warps_launch_config(
    k: u32,
    n: u32,
    m: u32,
    split: u32,
    warps: u32,
) -> Option<LaunchConfig> {
    let mut config = (m <= DECODE_MOST_TOKENS && split <= n && split.is_multiple_of(16))
        .then(|| gemm_launch_config(k, n, m, 1))
        .flatten()?;
    config.grid[0] = (n / 16).div_ceil(warps);
    config.block[1] = warps;
    Some(config)
}

/// The warps of a [`q8_gemm_s8_decode`] block, a 16-row tile each (one, two and four within 1 to 2 % of each other on
/// the GB10's wide products; four the least, 2,347 against 2,357 us on the vocabulary head).
pub const DECODE_WARPS: u32 = 4;

fn q8_gemm_s8_build(
    target: Target,
    groups: u32,
    form: Form,
    scales: Scales,
) -> Result<PtxKernel, EmitError> {
    if !(1..=8).contains(&groups) {
        return Err(EmitError::BadOperand("groups must be 1..=8"));
    }
    let sliced = form == Form::Sliced;
    let decode = matches!(form, Form::Decode(..));
    let half = scales == Scales::F16;
    let name = match form {
        Form::Sliced => format!("q8_gemm_s8_sliced_g{groups}"),
        Form::Grouped => format!("q8_gemm_s8_g{groups}"),
        Form::Decode(..) => "q8_gemm_s8_decode".to_string(),
    };
    let name = if half {
        format!("{name}_f16_scales")
    } else {
        name
    };
    let mut k = KernelBuilder::new(target, &name)?;
    let warps = if let Form::Decode(_, warps) = form {
        warps
    } else {
        1
    };
    k.exact_block([32, warps, 1])?;
    for name in ["w_codes", "w_scale", "x_codes", "x_scale", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    if decode {
        k.param("out2", ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    if decode {
        k.param("split", ArgKind::U32)?;
    }
    let (w_codes, w_scale) = (k.ld_param("w_codes")?, k.ld_param("w_scale")?);
    let (x_codes, x_scale, out) = (
        k.ld_param("x_codes")?,
        k.ld_param("x_scale")?,
        k.ld_param("out")?,
    );
    let (kk, n, m) = (k.ld_param("k")?, k.ld_param("n")?, k.ld_param("m")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let empty = p(&mut k);
    k.line(format!("setp.eq.u32 {empty}, {m}, 0;"));
    k.line(format!("@{empty} ret;"));
    let (tid, g, t, bx, by, steps, tmp, one_less) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("shr.u32 {g}, {tid}, 2;"));
    k.line(format!("and.b32 {t}, {tid}, 3;"));
    k.line(format!("mov.u32 {bx}, %ctaid.x;"));
    k.line(format!("mov.u32 {by}, %ctaid.y;"));
    k.line(format!("shr.u32 {steps}, {kk}, 5;"));
    k.line(format!("sub.u32 {one_less}, {m}, 1;"));
    k.line(format!("setp.eq.u32 {empty}, {steps}, 0;"));
    k.line(format!("@{empty} ret;"));
    if decode {
        // the block's warps take consecutive tiles; a tile past the rows has nothing to do
        k.line(format!("mov.u32 {tmp}, %tid.y;"));
        k.line(format!("mad.lo.u32 {bx}, {bx}, {warps}, {tmp};"));
        k.line(format!("mul.lo.u32 {tmp}, {bx}, 16;"));
        k.line(format!("setp.ge.u32 {empty}, {tmp}, {n};"));
        k.line(format!("@{empty} ret;"));
    }
    // rows of this lane: g and g + 8 of the tile
    let (row0, row1) = (r(&mut k), r(&mut k));
    k.line(format!("mad.lo.u32 {row0}, {bx}, 16, {g};"));
    k.line(format!("add.u32 {row1}, {row0}, 8;"));
    // weight codes: tile bx starts at bx * steps * 512; lane l at 16 l
    let (wp, lane_off) = (rd(&mut k), rd(&mut k));
    k.line(format!("mul.lo.u32 {tmp}, {bx}, {steps};"));
    k.line(format!("mad.wide.u32 {wp}, {tmp}, 512, {w_codes};"));
    k.line(format!("mul.wide.u32 {lane_off}, {tid}, 16;"));
    k.line(format!("add.u64 {wp}, {wp}, {lane_off};"));
    // weight scales of the two rows at the step (`f32`: four bytes a block; `f16` two)
    let (sw0, sw1, row_scale_bytes) = (rd(&mut k), rd(&mut k), r(&mut k));
    k.line(format!("shl.b32 {row_scale_bytes}, {steps}, 2;"));
    let w_row_scale_bytes = if half {
        let bytes = r(&mut k);
        k.line(format!("shl.b32 {bytes}, {steps}, 1;"));
        bytes
    } else {
        row_scale_bytes
    };
    // a weight scale's bytes
    let ws_bytes = if half { 2 } else { 4 };
    k.line(format!(
        "mad.wide.u32 {sw0}, {row0}, {w_row_scale_bytes}, {w_scale};"
    ));
    k.line(format!(
        "mad.wide.u32 {sw1}, {row1}, {w_row_scale_bytes}, {w_scale};"
    ));
    // per group: the token this lane's B column is (base + g), the two tokens its C columns are (base + 2t, +1)
    struct Group {
        xp: crate::emitter::Reg,
        xs0: crate::emitter::Reg,
        xs1: crate::emitter::Reg,
        tok0: crate::emitter::Reg,
        tok1: crate::emitter::Reg,
        acc: [crate::emitter::Reg; 4],
    }
    let two_t = r(&mut k);
    k.line(format!("add.u32 {two_t}, {t}, {t};"));
    let mut group_state = Vec::new();
    for j in 0..groups {
        let (btok, c0, c1, c0c, c1c) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        k.line(format!("mad.lo.u32 {btok}, {by}, {}, {g};", 8 * groups));
        k.line(format!("add.u32 {btok}, {btok}, {};", 8 * j));
        k.line(format!("min.u32 {btok}, {btok}, {one_less};"));
        k.line(format!("mad.lo.u32 {c0}, {by}, {}, {two_t};", 8 * groups));
        k.line(format!("add.u32 {c0}, {c0}, {};", 8 * j));
        k.line(format!("add.u32 {c1}, {c0}, 1;"));
        k.line(format!("min.u32 {c0c}, {c0}, {one_less};"));
        k.line(format!("min.u32 {c1c}, {c1}, {one_less};"));
        let (xp, xs0, xs1) = (rd(&mut k), rd(&mut k), rd(&mut k));
        k.line(format!("mul.lo.u32 {tmp}, {btok}, {kk};"));
        k.line(format!("cvt.u64.u32 {xp}, {tmp};"));
        k.line(format!("add.u64 {xp}, {xp}, {x_codes};"));
        let t4 = rd(&mut k);
        k.line(format!("mul.wide.u32 {t4}, {t}, 4;"));
        k.line(format!("add.u64 {xp}, {xp}, {t4};"));
        k.line(format!(
            "mad.wide.u32 {xs0}, {c0c}, {row_scale_bytes}, {x_scale};"
        ));
        k.line(format!(
            "mad.wide.u32 {xs1}, {c1c}, {row_scale_bytes}, {x_scale};"
        ));
        let acc = [f(&mut k), f(&mut k), f(&mut k), f(&mut k)];
        for reg in acc {
            k.line(format!("mov.b32 {reg}, 0f00000000;"));
        }
        group_state.push(Group {
            xp,
            xs0,
            xs1,
            tok0: c0,
            tok1: c1,
            acc,
        });
    }
    let out = if sliced {
        // this plane's slice: `steps / slices` blocks of 32 from `z * steps / slices`, its sums to plane `z`
        let (slices, z, at, plane) = (r(&mut k), r(&mut k), r(&mut k), rd(&mut k));
        let (wide, out_plane) = (rd(&mut k), rd(&mut k));
        k.line(format!("mov.u32 {slices}, %nctaid.z;"));
        k.line(format!("mov.u32 {z}, %ctaid.z;"));
        k.line(format!("div.u32 {steps}, {steps}, {slices};"));
        k.line(format!("mul.lo.u32 {at}, {z}, {steps};"));
        k.line(format!("mul.wide.u32 {wide}, {at}, 512;"));
        k.line(format!("add.u64 {wp}, {wp}, {wide};"));
        k.line(format!("mul.wide.u32 {wide}, {at}, {ws_bytes};"));
        k.line(format!("add.u64 {sw0}, {sw0}, {wide};"));
        k.line(format!("add.u64 {sw1}, {sw1}, {wide};"));
        if half {
            k.line(format!("mul.wide.u32 {wide}, {at}, 4;"));
        }
        for state in &group_state {
            k.line(format!("add.u64 {}, {}, {wide};", state.xs0, state.xs0));
            k.line(format!("add.u64 {}, {}, {wide};", state.xs1, state.xs1));
        }
        k.line(format!("mul.wide.u32 {wide}, {at}, 32;"));
        for state in &group_state {
            k.line(format!("add.u64 {}, {}, {wide};", state.xp, state.xp));
        }
        k.line(format!("mul.wide.u32 {plane}, {m}, {n};"));
        k.line(format!("shl.b64 {plane}, {plane}, 2;"));
        k.line(format!("cvt.u64.u32 {wide}, {z};"));
        k.line(format!("mad.lo.u64 {out_plane}, {wide}, {plane}, {out};"));
        out_plane
    } else {
        out
    };
    let zero = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
    for reg in zero {
        k.line(format!("mov.b32 {reg}, 0;"));
    }
    // A step's operands: the weight fragment and the two rows' scales, and for each group its activation fragment and
    // its two tokens' scales.
    struct Step {
        a: [crate::emitter::Reg; 4],
        ws: [crate::emitter::Reg; 2],
        b: Vec<[crate::emitter::Reg; 2]>,
        xv: Vec<[crate::emitter::Reg; 2]>,
    }
    // a batch of steps' loads is issued before any of them is computed, so they are in flight together; the steps are
    // then computed in order, the same chain of `fma`s as one step at a time
    let batch = if let Form::Decode(depth, _) = form {
        depth
    } else {
        (q8_narrow_loads(target) / groups).max(1)
    };
    // a half scale is loaded as its two bytes and widened when its step is computed, so the load stays in flight
    let ws_class = if half { RegClass::B16 } else { RegClass::F32 };
    let operands: Vec<Step> = (0..batch)
        .map(|_| Step {
            a: [r(&mut k), r(&mut k), r(&mut k), r(&mut k)],
            ws: [k.reg(ws_class), k.reg(ws_class)],
            b: (0..groups).map(|_| [r(&mut k), r(&mut k)]).collect(),
            xv: (0..groups).map(|_| [f(&mut k), f(&mut k)]).collect(),
        })
        .collect();
    let d = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
    let (p00, p01, p10, p11, fd) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k), f(&mut k));
    let widened = half.then(|| [f(&mut k), f(&mut k)]);
    let ws_load = if half { "u16" } else { "f32" };
    let load = |k: &mut KernelBuilder, step: &Step, at: u32| {
        k.line(format!(
            "ld.global.nc.v4.u32 {{{},{},{},{}}}, [{wp}+{}];",
            step.a[0],
            step.a[1],
            step.a[2],
            step.a[3],
            512 * at
        ));
        k.line(format!(
            "ld.global.nc.{ws_load} {}, [{sw0}+{}];",
            step.ws[0],
            ws_bytes * at
        ));
        k.line(format!(
            "ld.global.nc.{ws_load} {}, [{sw1}+{}];",
            step.ws[1],
            ws_bytes * at
        ));
        for ((state, bb), xv) in group_state.iter().zip(&step.b).zip(&step.xv) {
            k.line(format!(
                "ld.global.nc.u32 {}, [{}+{}];",
                bb[0],
                state.xp,
                32 * at
            ));
            k.line(format!(
                "ld.global.nc.u32 {}, [{}+{}];",
                bb[1],
                state.xp,
                32 * at + 16
            ));
            k.line(format!(
                "ld.global.nc.f32 {}, [{}+{}];",
                xv[0],
                state.xs0,
                4 * at
            ));
            k.line(format!(
                "ld.global.nc.f32 {}, [{}+{}];",
                xv[1],
                state.xs1,
                4 * at
            ));
        }
    };
    let compute = |k: &mut KernelBuilder, step: &Step| -> Result<(), EmitError> {
        let ws = match widened {
            Some(wide) => {
                for (into, from) in wide.iter().zip(step.ws) {
                    k.line(format!("cvt.f32.f16 {into}, {from};"));
                }
                wide
            }
            None => step.ws,
        };
        for ((state, bb), xv) in group_state.iter().zip(&step.b).zip(&step.xv) {
            k.mma_s8_m16n8k32_to(d, step.a, *bb, zero)?;
            // the four products' scales: c0 (row g, token 2t), c1 (row g, token 2t+1), c2, c3 (row g + 8)
            k.line(format!("mul.rn.f32 {p00}, {}, {};", ws[0], xv[0]));
            k.line(format!("mul.rn.f32 {p01}, {}, {};", ws[0], xv[1]));
            k.line(format!("mul.rn.f32 {p10}, {}, {};", ws[1], xv[0]));
            k.line(format!("mul.rn.f32 {p11}, {}, {};", ws[1], xv[1]));
            for (dr, scale, acc) in [
                (d[0], p00, state.acc[0]),
                (d[1], p01, state.acc[1]),
                (d[2], p10, state.acc[2]),
                (d[3], p11, state.acc[3]),
            ] {
                k.line(format!("cvt.rn.f32.s32 {fd}, {dr};"));
                k.line(format!("fma.rn.f32 {acc}, {fd}, {scale}, {acc};"));
            }
        }
        Ok(())
    };
    let advance = |k: &mut KernelBuilder, by: u32| {
        k.line(format!("add.u64 {wp}, {wp}, {};", 512 * by));
        k.line(format!("add.u64 {sw0}, {sw0}, {};", ws_bytes * by));
        k.line(format!("add.u64 {sw1}, {sw1}, {};", ws_bytes * by));
        for state in &group_state {
            k.line(format!("add.u64 {}, {}, {};", state.xp, state.xp, 32 * by));
            k.line(format!("add.u64 {}, {}, {};", state.xs0, state.xs0, 4 * by));
            k.line(format!("add.u64 {}, {}, {};", state.xs1, state.xs1, 4 * by));
        }
        k.line(format!("sub.u32 {steps}, {steps}, {by};"));
    };
    let again = p(&mut k);
    if decode {
        // the ring: steps `0 .. batch` loaded ahead; each step computed, then its registers take the step `batch` on
        k.line(format!("setp.lt.u32 {again}, {steps}, {batch};"));
        k.line(format!("@{again} bra STEP;"));
        for (at, step) in operands.iter().enumerate() {
            load(&mut k, step, at as u32);
        }
        k.label("RING")?;
        k.line(format!("setp.lt.u32 {again}, {steps}, {};", 2 * batch));
        k.line(format!("@{again} bra DRAIN;"));
        for (at, step) in operands.iter().enumerate() {
            compute(&mut k, step)?;
            load(&mut k, step, batch + at as u32);
        }
        advance(&mut k, batch);
        k.line("bra.uni RING;");
        k.label("DRAIN")?;
        for step in &operands {
            compute(&mut k, step)?;
        }
        advance(&mut k, batch);
    } else if batch > 1 {
        k.label("BATCH")?;
        k.line(format!("setp.lt.u32 {again}, {steps}, {batch};"));
        k.line(format!("@{again} bra STEP;"));
        for (at, step) in operands.iter().enumerate() {
            load(&mut k, step, at as u32);
        }
        for step in &operands {
            compute(&mut k, step)?;
        }
        advance(&mut k, batch);
        k.line("bra.uni BATCH;");
    }
    // the steps past the last whole batch, one at a time
    k.label("STEP")?;
    k.line(format!("setp.eq.u32 {again}, {steps}, 0;"));
    k.line(format!("@{again} bra DONE;"));
    load(&mut k, &operands[0], 0);
    compute(&mut k, &operands[0])?;
    advance(&mut k, 1);
    k.line("bra.uni STEP;");
    k.label("DONE")?;
    // out[token][row]
    let (idx, ok0, ok1) = (r(&mut k), p(&mut k), p(&mut k));
    let addr = rd(&mut k);
    let (out, n, row0, row1) = if decode {
        // a tile from `split` on writes `out2`, `n - split` a row, its rows counted from `split`
        let (out2, split) = (k.ld_param("out2")?, k.ld_param("split")?);
        let (second, width, first) = (p(&mut k), r(&mut k), r(&mut k));
        let (base, r0, r1) = (rd(&mut k), r(&mut k), r(&mut k));
        k.line(format!("mul.lo.u32 {first}, {bx}, 16;"));
        k.line(format!("setp.ge.u32 {second}, {first}, {split};"));
        k.line(format!("sub.u32 {width}, {n}, {split};"));
        k.line(format!("selp.u32 {width}, {width}, {split}, {second};"));
        k.line(format!("selp.b64 {base}, {out2}, {out}, {second};"));
        k.line(format!("selp.u32 {first}, {split}, 0, {second};"));
        k.line(format!("sub.u32 {r0}, {row0}, {first};"));
        k.line(format!("sub.u32 {r1}, {row1}, {first};"));
        (base, width, r0, r1)
    } else {
        (out, n, row0, row1)
    };
    for state in &group_state {
        k.line(format!("setp.lt.u32 {ok0}, {}, {m};", state.tok0));
        k.line(format!("setp.lt.u32 {ok1}, {}, {m};", state.tok1));
        for (value, token, row, ok) in [
            (state.acc[0], state.tok0, row0, ok0),
            (state.acc[1], state.tok1, row0, ok1),
            (state.acc[2], state.tok0, row1, ok0),
            (state.acc[3], state.tok1, row1, ok1),
        ] {
            k.line(format!("mad.lo.u32 {idx}, {token}, {n}, {row};"));
            k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
            k.line(format!("@{ok} st.global.f32 [{addr}], {value};"));
        }
    }
    k.line("ret;");
    k.finish()
}

/// Builds `q8_gemm_s8_tiled`: [`q8_gemm_s8`] for prompt passes, staged through shared memory like the FP4 prompt kernel
/// (a block tile of 128 weight rows by 64 tokens, `cp.async` ring of three stages of 64 elements of `k`, eight warps of
/// 16 rows by 64 tokens): the same operands, the same `s32` block dots and the same chain of `fma` over the blocks in
/// order, so the same bits as [`q8_gemm_s8`]'s. Parameters as [`q8_gemm_s8`]; block `(256, 1, 1)`, grid
/// `(ceil(M / 64), ceil(N / 128), 1)` ([`tiled_launch_config`]); `K` a multiple of 64.
///
/// # Errors
/// Only a builder error, or [`EmitError::BadOperand`] for a tile of more tokens than two activation pieces a thread
/// cover (no tile built here has them).
pub fn q8_gemm_s8_tiled(target: Target) -> Result<PtxKernel, EmitError> {
    q8_tiled(
        target,
        TILED_STAGES,
        S8_LARGE,
        Product::Q8,
        "q8_gemm_s8_tiled",
        false,
        Scales::F32,
    )
}

/// Weight rows of the small-token block of [`q8_gemm_s8_small`] (four warps of 16 rows).
pub const S8_SMALL_ROWS: u32 = 64;
/// Tokens of the small-token block of [`q8_gemm_s8_small`].
pub const S8_SMALL_TOKENS: u32 = 16;
/// The most tokens a product runs on [`q8_gemm_s8_small`]: the limit of the half-precision small-token kernels, whose
/// geometry this one shares.
pub const S8_SMALL_LIMIT: u32 = super::q8_gemm_f16::F16_SMALL_LIMIT;
/// The most outputs (`m * n`) of a product that runs on [`q8_gemm_s8_small`]: the small block reads the weights once a
/// 16-token tile, so past this its time grows with the tokens while the large block's stays flat until its next tile
/// (measured on an RTX 3090 over the encoder families' shapes, where the two cross at `m * n` near 2^18).
pub const S8_SMALL_OUTPUTS: u64 = 1 << 18;

/// The block geometry of a tiled `s8` kernel: weight rows and tokens a block covers (the warps are 16 rows each).
#[derive(Clone, Copy)]
struct S8Shape {
    rows: u32,
    tokens: u32,
}

const S8_LARGE: S8Shape = S8Shape {
    rows: TILED_ROWS,
    tokens: TILED_TOKENS,
};
const S8_SMALL: S8Shape = S8Shape {
    rows: S8_SMALL_ROWS,
    tokens: S8_SMALL_TOKENS,
};

/// Builds `q8_gemm_s8_small`: [`q8_gemm_s8_tiled`] on blocks of [`S8_SMALL_ROWS`] weight rows and [`S8_SMALL_TOKENS`]
/// tokens (four warps, the same three-stage ring), for a product of up to [`S8_SMALL_LIMIT`] tokens and
/// [`S8_SMALL_OUTPUTS`] outputs: a product of few tokens is a serial chain of `k / 64` stage iterations, and the
/// large block's eight token tiles are most of an iteration. Every output element is the large kernel's chain of `fma` over the blocks in order, so the same bits.
/// Parameters as [`q8_gemm_s8`]; block `(128, 1, 1)`, grid `(ceil(M / 16), ceil(N / 64), 1)`
/// ([`small_launch_config`]); `K` a multiple of 64.
///
/// # Errors
/// Only a builder error, or [`EmitError::BadOperand`] for a tile of more tokens than two activation pieces a thread
/// cover (no tile built here has them).
pub fn q8_gemm_s8_small(target: Target) -> Result<PtxKernel, EmitError> {
    q8_tiled(
        target,
        TILED_STAGES,
        S8_SMALL,
        Product::Q8,
        "q8_gemm_s8_small",
        false,
        Scales::F32,
    )
}

/// The token tiles of [`q8_gemm_s8_encoder`], widest first.
pub const S8_ENCODER_TILES: [u32; 4] = [64, 56, 48, 40];
/// The stages of the `cp.async` ring of [`q8_gemm_s8_encoder`]: two, so that three blocks of the widest tile fit a
/// multiprocessor's shared memory.
pub const S8_ENCODER_STAGES: u32 = 2;

/// Builds the encoders' large-block product: [`q8_gemm_s8_tiled`] on blocks of `tokens` tokens (one of
/// [`S8_ENCODER_TILES`]) over a ring of [`S8_ENCODER_STAGES`] stages. Every output element is the same chain of `fma`
/// over the blocks in order whatever the tile and the depth, so the same bits; a narrower tile has more blocks of less
/// work, which moves where a grid crosses a multiple of the card's multiprocessors ([`encoder_token_tile`]).
/// Parameters as [`q8_gemm_s8`]; block `(256, 1, 1)`, grid `(ceil(M / tokens), ceil(N / 128), 1)`
/// ([`tiled_tokens_launch_config`]); `K` a multiple of 64.
///
/// # Errors
/// [`EmitError::BadName`] for a `tokens` that is not one of [`S8_ENCODER_TILES`]; otherwise only a builder error, or
/// [`EmitError::BadOperand`] for a tile of more tokens than two activation pieces a thread cover (none of the tiles).
pub fn q8_gemm_s8_encoder(target: Target, tokens: u32) -> Result<PtxKernel, EmitError> {
    if !S8_ENCODER_TILES.contains(&tokens) {
        return Err(EmitError::BadName(format!("q8_gemm_s8_encoder_t{tokens}")));
    }
    q8_tiled(
        target,
        S8_ENCODER_STAGES,
        S8Shape {
            rows: TILED_ROWS,
            tokens,
        },
        Product::Q8,
        &format!("q8_gemm_s8_encoder_t{tokens}"),
        false,
        Scales::F32,
    )
}

/// Shared memory a block of [`q8_gemm_s8_tiled_stages`] with `stages` stages takes ([`tiled_stage_bytes`] of its
/// shape; an FP8 stage holds no scale words, [`fp8_tiled_stages_launch_config`]).
#[must_use]
pub const fn tiled_stages_shared_bytes(stages: u32) -> u32 {
    stages * tiled_stage_bytes(S8_LARGE, Product::Q8)
}

/// Builds [`q8_gemm_s8_tiled`] with `stages` stages of the `cp.async` ring; from a ring that does not fit 48 KB the
/// stages are dynamic shared memory ([`tiled_stages_launch_config`]). The same bits at every depth.
///
/// # Errors
/// Only a builder error, or [`EmitError::BadOperand`] for a tile of more tokens than two activation pieces a thread
/// cover (no tile built here has them).
pub fn q8_gemm_s8_tiled_stages(target: Target, stages: u32) -> Result<PtxKernel, EmitError> {
    q8_tiled(
        target,
        stages,
        S8_LARGE,
        Product::Q8,
        "q8_gemm_s8_tiled_stages",
        false,
        Scales::F32,
    )
}

/// Builds `q8_gemm_s8_tiled_sliced` with `stages` stages: [`q8_gemm_s8_tiled_stages`] **over the contraction cut into
/// slices** of `slice` chunks of 64 (a parameter after `m`, [`super::k_slices::k_slices`]): each slice's chain of `fma`
/// starts at zero, and at the slice's end it is added to the output's running total, which starts at `-0` (the identity
/// of the addition) and takes the slices in ascending order. So every output is [`q8_gemm_s8_sliced`]'s planes summed by
/// [`super::k_slices::sum_slices`], bit for bit, at every row count. Launch [`tiled_stages_launch_config`]; `slice`
/// divides `k / 64`.
///
/// # Errors
/// Only a builder error, or [`EmitError::BadOperand`] for a tile of more tokens than two activation pieces a thread
/// cover (no tile built here has them).
pub fn q8_gemm_s8_tiled_sliced(target: Target, stages: u32) -> Result<PtxKernel, EmitError> {
    q8_tiled(
        target,
        stages,
        S8_LARGE,
        Product::Q8,
        "q8_gemm_s8_tiled_sliced",
        true,
        Scales::F32,
    )
}

/// Builds `q8_gemm_s8_tiled_sliced_f16_scales` with `stages` stages: [`q8_gemm_s8_tiled_sliced`] over **weights whose
/// block scales are the file's `f16`** (`w_scale` two bytes a block, row-major, `K / 32` a row): a stage copies a weight
/// row's two half scales (four bytes) into the first half of the row's scale slot, and each is widened to `f32`
/// (`cvt.f32.f16`, exact) where it is read, before the same chain: the bits of [`q8_gemm_s8_tiled_sliced`] over the
/// widened scales. The same stage bytes, so the same launch ([`tiled_stages_launch_config`]).
///
/// # Errors
/// Only a builder error, or [`EmitError::BadOperand`] for a tile of more tokens than two activation pieces a thread
/// cover (no tile built here has them).
pub fn q8_gemm_s8_tiled_sliced_f16_scales(
    target: Target,
    stages: u32,
) -> Result<PtxKernel, EmitError> {
    q8_tiled(
        target,
        stages,
        S8_LARGE,
        Product::Q8,
        "q8_gemm_s8_tiled_sliced_f16_scales",
        true,
        Scales::F16,
    )
}

/// Weight rows of a block of [`q8_gemm_s8_tiled_sliced_f16_scales_r64`].
pub const S8_NARROW_ROWS: u32 = 64;
/// Whether a tiled product of `n` weight rows over `m` tokens takes the blocks of [`S8_NARROW_ROWS`] rows: on sm_86 a
/// matrix below 512 rows, or one whose output does not yet fill the card with the large blocks (2^19 values). Measured on
/// an RTX 3090 (`card::the_narrow_tiles_time_at_a_prompt_pass`): 8192 x 272 at 2,048 tokens 177 us against 274, 2048 x 512
/// at 512 tokens 19 against 31, and from 2^19 values within the runs' spread. Every other target keeps the large blocks.
/// The tokens choose the block, never a bit (that test holds the bits equal, and `k_slices`'
/// `a_wide_passes_blocks_are_the_narrow_passes_bits` the choice).
#[must_use]
pub const fn takes_narrow_blocks(target: Target, n: u32, m: u32) -> bool {
    matches!(target, Target::Sm86) && (n < 512 || (n as u64 * m as u64) < 1 << 19)
}

const S8_NARROW: S8Shape = S8Shape {
    rows: S8_NARROW_ROWS,
    tokens: TILED_TOKENS,
};

/// Builds `q8_gemm_s8_tiled_sliced_f16_scales_r64`: [`q8_gemm_s8_tiled_sliced_f16_scales`] on blocks of
/// [`S8_NARROW_ROWS`] weight rows, half the large block's (four warps), two of them in a multiprocessor's shared memory:
/// a matrix of few rows and a long contraction fills its last block and gives every multiprocessor work. The same chain
/// over the blocks in order and the same slices, so the same bits. Launch [`tiled_narrow_launch_config`].
///
/// # Errors
/// Only a builder error, or [`EmitError::BadOperand`] for a tile of more tokens than two activation pieces a thread
/// cover (no tile built here has them).
pub fn q8_gemm_s8_tiled_sliced_f16_scales_r64(
    target: Target,
    stages: u32,
) -> Result<PtxKernel, EmitError> {
    q8_tiled(
        target,
        stages,
        S8_NARROW,
        Product::Q8,
        "q8_gemm_s8_tiled_sliced_f16_scales_r64",
        true,
        Scales::F16,
    )
}

/// What the tiled kernel multiplies: Q8_0 blocks (a scale a 32-element block, an `s32` dot a block) or E4M3 rows (one
/// scale a weight row and one a token, every dot chained in the matrix unit's `f32` accumulators over the whole row).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Product {
    Q8,
    Fp8,
}

/// Builds `fp8_gemm_tiled_stages`: the product of E4M3 weight rows by E4M3 activations on the matrix unit
/// (`mma.m16n8k32 e4m3`, `sm_89` and later). The weight codes are in the tile-major layout of
/// [`q8_tile_major_repack`] (a code is a byte); `w_scale` is one `f32` a weight row and `x_scale` one `f32` a token.
/// An output element is `(xs * ws) * acc`, `acc` the sum over the row's 32-wide steps in ascending order in the matrix
/// unit's accumulator, so it is a function of its row and its token alone, whatever the tile. Parameters and launch
/// as [`q8_gemm_s8_tiled_stages`] (`w_scale` and `x_scale` read once at the end, not staged); `K` a multiple of 64.
///
/// # Errors
/// Only a builder error, or [`EmitError::BadOperand`] for a tile of more tokens than two activation pieces a thread
/// cover (no tile built here has them).
pub fn fp8_gemm_tiled_stages(target: Target, stages: u32) -> Result<PtxKernel, EmitError> {
    q8_tiled(
        target,
        stages,
        S8_LARGE,
        Product::Fp8,
        "fp8_gemm_tiled_stages",
        false,
        Scales::F32,
    )
}

/// Tokens a block of [`fp8_gemm_tiled_wide`] covers.
pub const FP8_WIDE_TOKENS: u32 = 128;

// a block of `TILED_ROWS * 2` threads copies at most two activation pieces a thread, `threads / 2` token rows
const _: () = assert!(FP8_WIDE_TOKENS <= TILED_ROWS);

/// The shared bytes one stage of [`q8_tiled`]'s ring takes for `shape`: the weight tile, the activation tile and,
/// for Q8_0, both operands' scale words. The formula every launch reads; the kernel forms its own and debug-asserts it
/// equal.
const fn tiled_stage_bytes(shape: S8Shape, product: Product) -> u32 {
    let sw = if matches!(product, Product::Fp8) {
        0
    } else {
        8
    };
    shape.rows / 16 * 2 * 512 + shape.tokens * TILED_ROW_BYTES + (shape.rows + shape.tokens) * sw
}

/// Builds `fp8_gemm_tiled_wide`: [`fp8_gemm_tiled_stages`] over a block of 128 weight rows by
/// [`FP8_WIDE_TOKENS`] tokens, so each weight tile is read once for 128 tokens instead of 64; its eight warps are laid
/// out four by two (32 rows by 64 tokens a warp, activation fragments by `ldmatrix`, [`fp8_wide_consumer`]). Every
/// output element is the same chain of `mma` over the row's steps in ascending order and the same `(xs * ws) * acc`:
/// the same bits. Launch: [`fp8_wide_launch_config`].
///
/// # Errors
/// Only a builder error, or [`EmitError::BadOperand`] for a tile of more tokens than two activation pieces a thread
/// cover (no tile built here has them).
pub fn fp8_gemm_tiled_wide(target: Target, stages: u32) -> Result<PtxKernel, EmitError> {
    q8_tiled(
        target,
        stages,
        S8Shape {
            rows: TILED_ROWS,
            tokens: FP8_WIDE_TOKENS,
        },
        Product::Fp8,
        "fp8_gemm_tiled_wide",
        false,
        Scales::F32,
    )
}

/// The bytes of one stage of [`fp8_gemm_tiled_wide_tma`]'s ring, 128 codes of `k`: the weight tile (eight row tiles'
/// 2,048 bytes, two of [`fp8_gemm_tiled_wide`]'s chunks each) then the activation tile (128 tokens of 128 codes, the
/// tensor map's 128-byte swizzle).
pub const FP8_TMA_STAGE_BYTES: u32 = 2 * 16384;
/// The weight tile's bytes inside a stage.
const FP8_TMA_W_BYTES: u32 = 16384;
/// The threads of [`fp8_gemm_tiled_wide_tma`]: eight consumer warps and one producer warp.
const FP8_TMA_THREADS: u32 = 288;

/// The dynamic shared bytes of [`fp8_gemm_tiled_wide_tma`] with `stages` stages: the alignment of its ring to 1,024
/// bytes, the barriers' 1,024, then the ring.
#[must_use]
pub const fn fp8_wide_tma_shared_bytes(stages: u32) -> u32 {
    2048 + stages * FP8_TMA_STAGE_BYTES
}

/// The bytes of a tensor map (`CUtensorMap`), as the engine uploads one and the producer acquires it.
pub const FP8_TENSOR_MAP_BYTES: usize = 128;

/// Builds `fp8_gemm_tiled_wide_tma`: [`fp8_gemm_tiled_wide`]'s tile (128 weight rows by 128 tokens, eight warps four by
/// two, the same fragments and the same `mma` chain, so the same bits) **fed by a producer warp**: its first lane issues
/// a stage of 128 codes as eight bulk copies of the weight tile's row tiles (2,048 bytes each) and one
/// `cp.async.bulk.tensor` of the activation tile over the tensor map `x_map` (the codes as `[m][k]` bytes, boxes of 128
/// bytes by 128 rows, the 128-byte swizzle), each
/// stage's arrival counted by its `full` barrier and its release by the eight consumer warps on its `empty` one. The
/// consumers read the activation fragments by `ldmatrix` at the swizzled chunk (`chunk ^ (token & 7)`), so no two
/// lanes of a phase share a bank. Two proxy fences hold the ring: the producer acquires the map through the tensor-map
/// proxy before its first copy, and every consumer lane fences its generic reads of a stage against the async proxy
/// before the warp releases it. Parameters: `w_codes`, `w_scale`, `x_map` (a device copy of the 128-byte map),
/// `x_scale`, `out`, `k`, `n`, `m`. Launch: [`fp8_wide_tma_launch_config`].
///
/// # Errors
/// A builder error, or [`EmitError::BadOperand`] off sm_121a or for a ring of other than two or three stages.
#[allow(clippy::too_many_lines)]
pub fn fp8_gemm_tiled_wide_tma(target: Target, stages: u32) -> Result<PtxKernel, EmitError> {
    if target != Target::Sm121a {
        return Err(EmitError::BadOperand(
            "the tensor-map FP8 tile is sm_121a's",
        ));
    }
    if !(2..=3).contains(&stages) {
        return Err(EmitError::BadOperand(
            "a tensor-map FP8 ring of two or three stages",
        ));
    }
    let mut k = KernelBuilder::new(target, "fp8_gemm_tiled_wide_tma")?;
    k.exact_block([FP8_TMA_THREADS, 1, 1])?;
    k.min_ctas(1);
    k.shared(0, fp8_wide_tma_shared_bytes(stages));
    for name in ["w_codes", "w_scale", "x_map", "x_scale", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (w_data, w_scale) = (k.ld_param("w_codes")?, k.ld_param("w_scale")?);
    let (x_map, x_scale, out) = (
        k.ld_param("x_map")?,
        k.ld_param("x_scale")?,
        k.ld_param("out")?,
    );
    let (kk, n, m) = (k.ld_param("k")?, k.ld_param("n")?, k.ld_param("m")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let (stop, p) = (pr(&mut k), pr(&mut k));
    let (chunks, n_less) = (r(&mut k), r(&mut k));
    k.line(format!("setp.eq.u32 {stop}, {m}, 0;"));
    k.line(format!("@{stop} ret;"));
    k.line(format!("shr.u32 {chunks}, {kk}, 7;"));
    k.line(format!("setp.eq.u32 {stop}, {chunks}, 0;"));
    k.line(format!("@{stop} ret;"));
    k.line(format!("sub.u32 {n_less}, {n}, 1;"));
    let (tid, wid, lane, g, t, row_base, tok_base) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {g}, {tid}, 2;"));
    k.line(format!("and.b32 {g}, {g}, 7;"));
    k.line(format!("and.b32 {t}, {tid}, 3;"));
    // token tiles vary fastest across the grid, as the wide tile's
    k.line(format!("mov.u32 {row_base}, %ctaid.y;"));
    k.line(format!("shl.b32 {row_base}, {row_base}, 7;"));
    k.line(format!("mov.u32 {tok_base}, %ctaid.x;"));
    k.line(format!("shl.b32 {tok_base}, {tok_base}, 7;"));
    // the barriers at a 1,024-byte boundary: full[s] at +8 s, empty[s] at +64 + 8 s; the ring 1,024 bytes on
    let (bars, ring) = (r(&mut k), r(&mut k));
    k.line(format!("mov.u32 {bars}, smem;"));
    k.line(format!("add.u32 {bars}, {bars}, 1023;"));
    k.line(format!("and.b32 {bars}, {bars}, -1024;"));
    k.line(format!("add.u32 {ring}, {bars}, 1024;"));
    k.line(format!("setp.eq.u32 {p}, {tid}, 0;"));
    for s in 0..stages {
        k.line(format!(
            "@{p} mbarrier.init.shared::cta.b64 [{bars}+{}], 1;",
            8 * s
        ));
        k.line(format!(
            "@{p} mbarrier.init.shared::cta.b64 [{bars}+{}], 8;",
            64 + 8 * s
        ));
    }
    k.line("fence.mbarrier_init.release.cluster;");
    k.line("fence.proxy.async.shared::cta;");
    k.line("bar.sync 0;");
    k.line(format!("setp.eq.u32 {p}, {wid}, 8;"));
    k.line(format!("@{p} bra PRODUCER;"));

    // ---- the consumers: fp8_gemm_tiled_wide's warp tile over the ring
    let (wr, wc, tmp, tmp2) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("and.b32 {wr}, {wid}, 3;"));
    k.line(format!("shr.u32 {wc}, {wid}, 2;"));
    let acc: Vec<[crate::emitter::Reg; 4]> = (0..16)
        .map(|_| [f(&mut k), f(&mut k), f(&mut k), f(&mut k)])
        .collect();
    for reg in acc.iter().flatten() {
        k.line(format!("mov.b32 {reg}, 0f00000000;"));
    }
    let a: [[crate::emitter::Reg; 4]; 2] =
        [(); 2].map(|()| [r(&mut k), r(&mut k), r(&mut k), r(&mut k)]);
    let b: [[crate::emitter::Reg; 4]; 4] =
        [(); 4].map(|()| [r(&mut k), r(&mut k), r(&mut k), r(&mut k)]);
    // A: the warp's two row tiles are row tiles 2 wr and 2 wr + 1 of 2,048 bytes (two chunks of two runs of 512); a
    // lane reads its 16 bytes of each run
    let fa = r(&mut k);
    k.line(format!("shl.b32 {fa}, {lane}, 4;"));
    k.line(format!("mad.lo.u32 {fa}, {wr}, 4096, {fa};"));
    k.line(format!("add.u32 {fa}, {fa}, {ring};"));
    // B: lane l addresses token `wc * 64 + (l & 7) + 8 (l >> 4 & 1)` (128 bytes a token), chunk `4 h + (l >> 3 & 1) +
    // 2 u` of its codes (half h of the stage, step u), stored at chunk `^ (token & 7)` (the 128-byte swizzle; the
    // token's bits past the third are multiples of 8, so `token & 7` is `l & 7`)
    let fb: [crate::emitter::Reg; 4] = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
    let (row, sw, chunk) = (r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("and.b32 {row}, {lane}, 7;"));
    k.line(format!("shr.u32 {tmp}, {lane}, 4;"));
    k.line(format!("and.b32 {tmp}, {tmp}, 1;"));
    k.line(format!("mad.lo.u32 {row}, {tmp}, 8, {row};"));
    k.line(format!("mad.lo.u32 {row}, {wc}, 64, {row};"));
    k.line(format!("and.b32 {sw}, {lane}, 7;"));
    for (hu, reg) in fb.iter().enumerate() {
        k.line(format!("shr.u32 {chunk}, {lane}, 3;"));
        k.line(format!("and.b32 {chunk}, {chunk}, 1;"));
        k.line(format!(
            "add.u32 {chunk}, {chunk}, {};",
            4 * (hu / 2) + 2 * (hu % 2)
        ));
        k.line(format!("xor.b32 {chunk}, {chunk}, {sw};"));
        k.line(format!("shl.b32 {chunk}, {chunk}, 4;"));
        k.line(format!("mad.lo.u32 {reg}, {row}, 128, {chunk};"));
        k.line(format!("add.u32 {reg}, {reg}, {FP8_TMA_W_BYTES};"));
        k.line(format!("add.u32 {reg}, {reg}, {ring};"));
    }
    let (cnt, si, ph, off, bar) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (wrap, again) = (pr(&mut k), pr(&mut k));
    for reg in [cnt, si, ph, off] {
        k.line(format!("mov.u32 {reg}, 0;"));
    }
    k.label("CLOOP")?;
    k.line(format!("shl.b32 {bar}, {si}, 3;"));
    k.line(format!("add.u32 {bar}, {bar}, {bars};"));
    k.label("CWAIT")?;
    k.line(format!(
        "mbarrier.try_wait.parity.shared::cta.b64 {p}, [{bar}], {ph};"
    ));
    k.line(format!("@!{p} bra CWAIT;"));
    for hu in 0..4u32 {
        let (h, u) = (hu / 2, hu % 2);
        k.line(format!("add.u32 {tmp}, {fa}, {off};"));
        for (mt, frag) in a.iter().enumerate() {
            k.line(format!(
                "ld.shared.v4.u32 {{{},{},{},{}}}, [{tmp}+{}];",
                frag[0],
                frag[1],
                frag[2],
                frag[3],
                2048 * mt as u32 + 1024 * h + 512 * u
            ));
        }
        k.line(format!("add.u32 {tmp2}, {}, {off};", fb[hu as usize]));
        for (jj, frag) in b.iter().enumerate() {
            k.line(format!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{},{},{},{}}}, [{tmp2}+{}];",
                frag[0],
                frag[1],
                frag[2],
                frag[3],
                jj as u32 * 16 * 128
            ));
        }
        for (mt, frag) in a.iter().enumerate() {
            for (jj, pair) in b.iter().enumerate() {
                k.mma_e4m3_m16n8k32(acc[mt * 8 + 2 * jj], *frag, [pair[0], pair[1]])?;
                k.mma_e4m3_m16n8k32(acc[mt * 8 + 2 * jj + 1], *frag, [pair[2], pair[3]])?;
            }
        }
    }
    // the stage's fragments are in registers: each lane orders its reads of the stage (the generic proxy) before the
    // async proxy's refill of it that the release lets the producer issue, then the warp gives the stage back
    k.line("fence.proxy.async.shared::cta;");
    k.line("bar.warp.sync 0xffffffff;");
    k.line(format!("setp.eq.u32 {p}, {lane}, 0;"));
    k.line(format!(
        "@{p} mbarrier.arrive.shared::cta.b64 _, [{bar}+64];"
    ));
    k.line(format!("add.u32 {si}, {si}, 1;"));
    k.line(format!("add.u32 {off}, {off}, {FP8_TMA_STAGE_BYTES};"));
    k.line(format!("setp.eq.u32 {wrap}, {si}, {stages};"));
    k.line(format!("@{wrap} mov.u32 {si}, 0;"));
    k.line(format!("@{wrap} mov.u32 {off}, 0;"));
    k.line(format!("@{wrap} xor.b32 {ph}, {ph}, 1;"));
    k.line(format!("add.u32 {cnt}, {cnt}, 1;"));
    k.line(format!("setp.lt.u32 {again}, {cnt}, {chunks};"));
    k.line(format!("@{again} bra CLOOP;"));
    k.line("bra EPILOGUE;");

    // ---- the producer: warp 8's first lane issues every stage
    k.label("PRODUCER")?;
    k.line(format!("setp.ne.u32 {p}, {lane}, 0;"));
    k.line(format!("@{p} ret;"));
    // the map was written by a copy from the host (the generic proxy): the tensor-map proxy acquires it at system scope
    // before its first read, so a map written again into the same bytes (a reload's) is never read stale
    k.line(format!(
        "fence.proxy.tensormap::generic.acquire.sys [{x_map}], {FP8_TENSOR_MAP_BYTES};"
    ));
    // row tile q of the block (q < 8) is weight tile `min(row_base / 16 + q, n / 16 - 1)`: its stage s (two chunks of
    // 64 codes) at `(tile * 4 stages + 4 s) * 512`
    let (steps_total, tiles_less) = (r(&mut k), r(&mut k));
    k.line(format!("shl.b32 {steps_total}, {chunks}, 2;"));
    k.line(format!("shr.u32 {tiles_less}, {n}, 4;"));
    k.line(format!("sub.u32 {tiles_less}, {tiles_less}, 1;"));
    let src: Vec<crate::emitter::Reg> = (0..8).map(|_| rd(&mut k)).collect();
    for (q, reg) in src.iter().enumerate() {
        k.line(format!("shr.u32 {tmp}, {row_base}, 4;"));
        k.line(format!("add.u32 {tmp}, {tmp}, {q};"));
        k.line(format!("min.u32 {tmp}, {tmp}, {tiles_less};"));
        k.line(format!("mul.lo.u32 {tmp}, {tmp}, {steps_total};"));
        k.line(format!("mad.wide.u32 {reg}, {tmp}, 512, {w_data};"));
    }
    let (pc, psi, pph, dst, x) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    for reg in [pc, psi, pph] {
        k.line(format!("mov.u32 {reg}, 0;"));
    }
    k.label("PLOOP")?;
    k.line(format!("setp.ge.u32 {p}, {pc}, {chunks};"));
    k.line(format!("@{p} ret;"));
    k.line(format!("shl.b32 {bar}, {psi}, 3;"));
    k.line(format!("add.u32 {bar}, {bar}, {bars};"));
    // a stage's second use and later wait for its release by the use before (parity of that release)
    k.line(format!("setp.lt.u32 {p}, {pc}, {stages};"));
    k.line(format!("@{p} bra PISSUE;"));
    k.label("PWAIT")?;
    k.line(format!(
        "mbarrier.try_wait.parity.shared::cta.b64 {p}, [{bar}+64], {pph};"
    ));
    k.line(format!("@!{p} bra PWAIT;"));
    k.label("PISSUE")?;
    k.line(format!(
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [{bar}], {FP8_TMA_STAGE_BYTES};"
    ));
    k.line(format!("mul.lo.u32 {dst}, {psi}, {FP8_TMA_STAGE_BYTES};"));
    k.line(format!("add.u32 {dst}, {dst}, {ring};"));
    for (q, reg) in src.iter().enumerate() {
        k.line(format!(
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [{dst}+{}], [{reg}], 2048, [{bar}];",
            2048 * q
        ));
        k.line(format!("add.u64 {reg}, {reg}, 2048;"));
    }
    k.line(format!("add.u32 {dst}, {dst}, {FP8_TMA_W_BYTES};"));
    k.line(format!("shl.b32 {x}, {pc}, 7;"));
    k.line(format!(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [{dst}], [{x_map}, {{{x}, {tok_base}}}], [{bar}];"
    ));
    k.line(format!("add.u32 {pc}, {pc}, 1;"));
    k.line(format!("add.u32 {psi}, {psi}, 1;"));
    k.line(format!("setp.eq.u32 {wrap}, {psi}, {stages};"));
    k.line(format!("@{wrap} mov.u32 {psi}, 0;"));
    // the release a stage waits for from its third use on is the next phase's
    k.line(format!("setp.gt.u32 {p}, {pc}, {stages};"));
    k.line(format!("and.pred {p}, {p}, {wrap};"));
    k.line(format!("@{p} xor.b32 {pph}, {pph}, 1;"));
    k.line("bra PLOOP;");

    k.label("EPILOGUE")?;
    emit_fp8_wide_epilogue(
        k,
        &acc,
        WideOut {
            wr,
            wc,
            t,
            g,
            row_base,
            tok_base,
            n,
            n_less,
            m,
            w_scale,
            x_scale,
            out,
        },
    )
}

/// The launch of [`fp8_gemm_tiled_wide_tma`] with `stages` stages for `n` rows of `k` elements and `m` tokens.
#[must_use]
pub fn fp8_wide_tma_launch_config(k: u32, n: u32, m: u32, stages: u32) -> Option<LaunchConfig> {
    if !k.is_multiple_of(128) {
        return None;
    }
    tiled_tokens_launch_config(k, n, m, FP8_WIDE_TOKENS).map(|config| LaunchConfig {
        block: [FP8_TMA_THREADS, 1, 1],
        dynamic_shared_bytes: fp8_wide_tma_shared_bytes(stages),
        ..config
    })
}

/// The launch of [`fp8_gemm_tiled_wide`] with `stages` stages for `n` rows of `k` elements and `m` tokens.
#[must_use]
pub fn fp8_wide_launch_config(k: u32, n: u32, m: u32, stages: u32) -> Option<LaunchConfig> {
    let mut config = tiled_tokens_launch_config(k, n, m, FP8_WIDE_TOKENS)?;
    let bytes = stages
        * tiled_stage_bytes(
            S8Shape {
                rows: TILED_ROWS,
                tokens: FP8_WIDE_TOKENS,
            },
            Product::Fp8,
        );
    if bytes > 48 * 1024 {
        config.dynamic_shared_bytes = bytes;
    }
    Some(config)
}

#[allow(clippy::too_many_lines)]
fn q8_tiled(
    target: Target,
    stages: u32,
    shape: S8Shape,
    product: Product,
    name: &str,
    sliced: bool,
    scales: Scales,
) -> Result<PtxKernel, EmitError> {
    let fp8 = product == Product::Fp8;
    if sliced && fp8 {
        return Err(EmitError::BadOperand("the FP8 product is not sliced"));
    }
    let half = scales == Scales::F16;
    if half && fp8 {
        return Err(EmitError::BadOperand("an FP8 product's row scales are f32"));
    }
    let S8Shape { rows, tokens } = shape;
    let threads = rows * 2;
    let a_bytes = rows / 16 * 2 * 512;
    let b_bytes = tokens * TILED_ROW_BYTES;
    // a stage is two blocks of 32 elements: two `f32` scales (eight bytes) a row of the weights or the activations
    let (sw, sw_shift, scale_shift) = (if fp8 { 0u32 } else { 8 }, 3u32, 3u32);
    let sa_off = a_bytes + b_bytes;
    let sb_off = sa_off + rows * sw;
    let stage_bytes = sb_off + tokens * sw;
    debug_assert_eq!(stage_bytes, tiled_stage_bytes(shape, product));
    if tokens > threads / 2 {
        return Err(EmitError::BadOperand(
            "a tiled product copies at most two activation pieces a thread",
        ));
    }
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([threads, 1, 1])?;
    if stages * stage_bytes > 48 * 1024 {
        k.shared(0, stages * stage_bytes);
    } else {
        k.shared(stages * stage_bytes, 0);
    }
    for name in ["w_codes", "w_scale", "x_codes", "x_scale", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    if sliced {
        k.param("slice", ArgKind::U32)?;
    }
    let (w_data, w_scale) = (k.ld_param("w_codes")?, k.ld_param("w_scale")?);
    let (x_data, x_scale, out) = (
        k.ld_param("x_codes")?,
        k.ld_param("x_scale")?,
        k.ld_param("out")?,
    );
    let (kk, n, m) = (k.ld_param("k")?, k.ld_param("n")?, k.ld_param("m")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let empty = pr(&mut k);
    k.line(format!("setp.eq.u32 {empty}, {m}, 0;"));
    k.line(format!("@{empty} ret;"));
    let (half_k, scales_k, chunks, n_less) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("mov.u32 {half_k}, {kk};"));
    k.line(format!("shr.u32 {scales_k}, {kk}, {scale_shift};"));
    // half weight scales: a weight row's are `k / 16` bytes
    let w_scales_k = half.then(|| {
        let bytes = r(&mut k);
        k.line(format!("shr.u32 {bytes}, {kk}, 4;"));
        bytes
    });
    k.line(format!("shr.u32 {chunks}, {kk}, 6;"));
    k.line(format!("setp.eq.u32 {empty}, {chunks}, 0;"));
    k.line(format!("@{empty} ret;"));
    k.line(format!("sub.u32 {n_less}, {n}, 1;"));
    let (tid, wid, g, t, bx, by) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("shr.u32 {g}, {tid}, 2;"));
    k.line(format!("and.b32 {g}, {g}, 7;"));
    k.line(format!("and.b32 {t}, {tid}, 3;"));
    // Token tiles vary fastest across the grid: the blocks that share a weight tile run together and meet it in L2.
    k.line(format!("mov.u32 {bx}, %ctaid.y;"));
    k.line(format!("mov.u32 {by}, %ctaid.x;"));
    let (row_base, tok_base) = (r(&mut k), r(&mut k));
    k.line(format!("mul.lo.u32 {row_base}, {bx}, {rows};"));
    k.line(format!("mul.lo.u32 {tok_base}, {by}, {tokens};"));
    let sbase = r(&mut k);
    k.line(format!("mov.u32 {sbase}, smem;"));

    // The copy duties of this thread: two 16-byte pieces of the weight tile, one of the activation tile, and one
    // 4-byte scale word (the first `rows` threads the weights', the next `tokens` the activations').
    let (piece, row_in, col16, tmp, tmp2) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("shr.u32 {row_in}, {tid}, 2;"));
    k.line(format!("and.b32 {col16}, {tid}, 3;"));
    k.line(format!("shl.b32 {col16}, {col16}, 4;"));
    let (ga0, ga1, gb, gs) = (rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k));
    let (da0, da1, db, ds) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let wide = rd(&mut k);
    // weights (tile-major: a block's 8 row tiles x 2 steps are 16 contiguous runs of 512 bytes a chunk), pieces
    // tid and tid + threads, piece p = tile * 64 + step * 32 + lane
    let (steps_total, tiles_less) = (r(&mut k), r(&mut k));
    k.line(format!("shl.b32 {steps_total}, {chunks}, 1;"));
    k.line(format!("shr.u32 {tiles_less}, {n}, 4;"));
    k.line(format!("sub.u32 {tiles_less}, {tiles_less}, 1;"));
    for (ga, da, extra) in [(ga0, da0, 0u32), (ga1, da1, threads)] {
        k.line(format!("add.u32 {piece}, {tid}, {extra};"));
        k.line(format!("shl.b32 {da}, {piece}, 4;"));
        k.line(format!("shr.u32 {tmp}, {piece}, 6;"));
        k.line(format!("shr.u32 {tmp2}, {row_base}, 4;"));
        k.line(format!("add.u32 {tmp}, {tmp}, {tmp2};"));
        k.line(format!("min.u32 {tmp}, {tmp}, {tiles_less};"));
        k.line(format!("shr.u32 {tmp2}, {piece}, 5;"));
        k.line(format!("and.b32 {tmp2}, {tmp2}, 1;"));
        k.line(format!("mad.lo.u32 {tmp}, {tmp}, {steps_total}, {tmp2};"));
        k.line(format!("mad.wide.u32 {ga}, {tmp}, 512, {w_data};"));
        k.line(format!("and.b32 {tmp}, {piece}, 31;"));
        k.line(format!("mul.wide.u32 {wide}, {tmp}, 16;"));
        k.line(format!("add.u64 {ga}, {ga}, {wide};"));
    }
    k.line(format!("cvt.u64.u32 {wide}, {col16};"));
    // activations
    k.line(format!(
        "mad.lo.u32 {db}, {row_in}, {TILED_ROW_BYTES}, {col16};"
    ));
    k.line(format!("add.u32 {db}, {db}, {a_bytes};"));
    // a tile row past the last token reads a live token's codes (never stored): reading one row from all of them
    // serialises the copies
    k.line(format!("add.u32 {tmp}, {tok_base}, {row_in};"));
    k.line(format!("rem.u32 {tmp}, {tmp}, {m};"));
    k.line(format!("mad.wide.u32 {gb}, {tmp}, {half_k}, {x_data};"));
    k.line(format!("add.u64 {gb}, {gb}, {wide};"));
    // a tile of more than `threads / 4` tokens: a second piece a thread, `threads / 4` token rows on
    let second = (tokens * 4 > threads).then(|| {
        let (gb2, db2) = (rd(&mut k), r(&mut k));
        k.line(format!(
            "add.u32 {db2}, {db}, {};",
            threads / 4 * TILED_ROW_BYTES
        ));
        k.line(format!("add.u32 {tmp}, {tok_base}, {row_in};"));
        k.line(format!("add.u32 {tmp}, {tmp}, {};", threads / 4));
        k.line(format!("rem.u32 {tmp}, {tmp}, {m};"));
        k.line(format!("mad.wide.u32 {gb2}, {tmp}, {half_k}, {x_data};"));
        k.line(format!("add.u64 {gb2}, {gb2}, {wide};"));
        (gb2, db2)
    });
    // the activation tile is `tokens * 4` pieces of 16 bytes: a small block has more threads than pieces
    let act_dutiful = pr(&mut k);
    k.line(format!("setp.lt.u32 {act_dutiful}, {tid}, {};", tokens * 4));
    let act_guard = if tokens * 4 < threads {
        format!("@{act_dutiful} ")
    } else {
        String::new()
    };
    // scales
    let (scale_dutiful, scale_is_a) = (pr(&mut k), pr(&mut k));
    k.line(format!(
        "setp.lt.u32 {scale_dutiful}, {tid}, {};",
        rows + tokens
    ));
    k.line(format!("setp.lt.u32 {scale_is_a}, {tid}, {rows};"));
    // a: row = tid ; b: token = tid - rows
    let (sc_src_row, sc_base) = (r(&mut k), rd(&mut k));
    k.line(format!("add.u32 {tmp}, {row_base}, {tid};"));
    k.line(format!("min.u32 {tmp}, {tmp}, {n_less};"));
    k.line(format!("sub.u32 {tmp2}, {tid}, {rows};"));
    k.line(format!("add.u32 {tmp2}, {tok_base}, {tmp2};"));
    k.line(format!("rem.u32 {tmp2}, {tmp2}, {m};"));
    k.line(format!(
        "selp.u32 {sc_src_row}, {tmp}, {tmp2}, {scale_is_a};"
    ));
    k.line(format!(
        "selp.u64 {sc_base}, {w_scale}, {x_scale}, {scale_is_a};"
    ));
    // half weight scales: a weight thread copies its row's four bytes a stage, an activation thread its token's eight
    let half_duty = if let Some(w_scales_k) = w_scales_k {
        let (stride, x_dutiful, step) = (r(&mut k), pr(&mut k), rd(&mut k));
        k.line(format!(
            "selp.u32 {stride}, {w_scales_k}, {scales_k}, {scale_is_a};"
        ));
        k.line(format!(
            "mad.wide.u32 {gs}, {sc_src_row}, {stride}, {sc_base};"
        ));
        k.line(format!(
            "setp.ge.and.u32 {x_dutiful}, {tid}, {rows}, {scale_dutiful};"
        ));
        k.line(format!("selp.u64 {step}, 4, {sw}, {scale_is_a};"));
        Some((x_dutiful, step))
    } else {
        k.line(format!(
            "mad.wide.u32 {gs}, {sc_src_row}, {scales_k}, {sc_base};"
        ));
        None
    };
    k.line(format!("sub.u32 {tmp}, {tid}, {rows};"));
    k.line(format!("shl.b32 {tmp}, {tmp}, {sw_shift};"));
    k.line(format!("add.u32 {tmp}, {tmp}, {sb_off};"));
    k.line(format!("shl.b32 {tmp2}, {tid}, {sw_shift};"));
    k.line(format!("add.u32 {tmp2}, {tmp2}, {sa_off};"));
    k.line(format!("selp.u32 {ds}, {tmp2}, {tmp}, {scale_is_a};"));

    // Emits the copies of one chunk into the stage at shared offset `stage` (a register).
    let issue = |k: &mut KernelBuilder, stage: crate::emitter::Reg, dst: crate::emitter::Reg| {
        for (da, ga, advance, guard) in [
            (da0, ga0, 1024, ""),
            (da1, ga1, 1024, ""),
            (db, gb, 64, act_guard.as_str()),
        ] {
            k.line(format!("add.u32 {dst}, {da}, {stage};"));
            k.line(format!("add.u32 {dst}, {dst}, {sbase};"));
            k.line(format!(
                "{guard}cp.async.cg.shared.global [{dst}], [{ga}], 16;"
            ));
            k.line(format!("add.u64 {ga}, {ga}, {advance};"));
        }
        if let Some((gb2, db2)) = second {
            k.line(format!("add.u32 {dst}, {db2}, {stage};"));
            k.line(format!("add.u32 {dst}, {dst}, {sbase};"));
            k.line(format!("cp.async.cg.shared.global [{dst}], [{gb2}], 16;"));
            k.line(format!("add.u64 {gb2}, {gb2}, 64;"));
        }
        if let Some((x_dutiful, step)) = half_duty {
            k.line(format!("add.u32 {dst}, {ds}, {stage};"));
            k.line(format!("add.u32 {dst}, {dst}, {sbase};"));
            k.line(format!(
                "@{scale_is_a} cp.async.ca.shared.global [{dst}], [{gs}], 4;"
            ));
            k.line(format!(
                "@{x_dutiful} cp.async.ca.shared.global [{dst}], [{gs}], {sw};"
            ));
            k.line(format!("add.u64 {gs}, {gs}, {step};"));
        } else if !fp8 {
            k.line(format!("add.u32 {dst}, {ds}, {stage};"));
            k.line(format!("add.u32 {dst}, {dst}, {sbase};"));
            k.line(format!(
                "@{scale_dutiful} cp.async.ca.shared.global [{dst}], [{gs}], {sw};"
            ));
            k.line(format!("add.u64 {gs}, {gs}, {sw};"));
        }
        k.line("cp.async.commit_group;");
    };
    let (stage_reg, dst) = (r(&mut k), r(&mut k));
    let more = pr(&mut k);
    let issued = r(&mut k);
    k.line(format!("mov.u32 {issued}, 0;"));
    for s in 0..stages - 1 {
        // A chunk past the end copies nothing but still commits a group, so the waits count the same.
        k.line(format!("setp.lt.u32 {more}, {issued}, {chunks};"));
        k.line(format!("@!{more} bra SKIP{s};"));
        k.line(format!("mov.u32 {stage_reg}, {};", s * stage_bytes));
        issue(&mut k, stage_reg, dst);
        k.line(format!("bra DONE{s};"));
        k.label(&format!("SKIP{s}"))?;
        k.line("cp.async.commit_group;");
        k.label(&format!("DONE{s}"))?;
        k.line(format!("add.u32 {issued}, {issued}, 1;"));
    }

    if fp8 && tokens == FP8_WIDE_TOKENS {
        return fp8_wide_consumer(
            k,
            WideRing {
                stages,
                stage_bytes,
                a_bytes,
                chunks,
                issued,
                more,
                sbase,
                tid,
                wid,
                g,
                t,
                row_base,
                tok_base,
                n,
                n_less,
                m,
                w_scale,
                x_scale,
                out,
            },
            |k: &mut KernelBuilder, stage| issue(k, stage, dst),
        );
    }

    // Accumulators and fragments.
    let tiles = tokens / 8;
    let acc: Vec<[crate::emitter::Reg; 4]> = (0..tiles)
        .map(|_| {
            [
                k.reg(RegClass::F32),
                k.reg(RegClass::F32),
                k.reg(RegClass::F32),
                k.reg(RegClass::F32),
            ]
        })
        .collect();
    for c in &acc {
        for reg in c {
            k.line(format!("mov.b32 {reg}, 0f00000000;"));
        }
    }
    let a = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
    let b: Vec<[crate::emitter::Reg; 2]> = (0..tiles).map(|_| [r(&mut k), r(&mut k)]).collect();
    let zero = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
    for reg in zero {
        k.line(format!("mov.b32 {reg}, 0;"));
    }
    let d = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
    let (ws0, ws1, xv0, xv1, p00, p01, p10, p11, fd) = (
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
    );
    let half_scale = half.then(|| [k.reg(RegClass::B16), k.reg(RegClass::B16)]);
    // This thread's fragment addresses inside a stage (relative to the stage base).
    let (fa0, fsa, fb, fsb) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("mul.lo.u32 {tmp}, {wid}, 16;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {g};"));
    // The warp's row tile is 1024 bytes (two steps) into the stage; a lane reads its 16 bytes of each 512.
    k.line(format!("and.b32 {fa0}, {tid}, 31;"));
    k.line(format!("shl.b32 {fa0}, {fa0}, 4;"));
    k.line(format!("mad.lo.u32 {fa0}, {wid}, 1024, {fa0};"));
    k.line(format!("add.u32 {fa0}, {fa0}, {sbase};"));
    k.line(format!("shl.b32 {tmp2}, {t}, 2;"));
    // scale of row g (lane 0) and g + 8 (lane 1): lane 1 reads the second row's word.
    k.line(format!("shl.b32 {fsa}, {tmp}, {sw_shift};"));
    k.line(format!("add.u32 {fsa}, {fsa}, {sa_off};"));
    k.line(format!("add.u32 {fsa}, {fsa}, {sbase};"));
    k.line(format!(
        "mad.lo.u32 {fb}, {g}, {TILED_ROW_BYTES}, {a_bytes};"
    ));
    k.line(format!("add.u32 {fb}, {fb}, {tmp2};"));
    k.line(format!("add.u32 {fb}, {fb}, {sbase};"));
    // tokens 2t and 2t + 1 of the first n-tile: their scales are eight bytes apart
    k.line(format!("shl.b32 {fsb}, {t}, {};", sw_shift + 1));
    k.line(format!("add.u32 {fsb}, {fsb}, {sb_off};"));
    k.line(format!("add.u32 {fsb}, {fsb}, {sbase};"));
    let (read_off, write_off, cnt) = (r(&mut k), r(&mut k), r(&mut k));
    let ring = stages * stage_bytes;
    k.line(format!("mov.u32 {read_off}, 0;"));
    k.line(format!(
        "mov.u32 {write_off}, {};",
        (stages - 1) * stage_bytes
    ));
    k.line(format!("mov.u32 {cnt}, 0;"));
    let wrap = pr(&mut k);
    let again = pr(&mut k);
    // sliced: each output's running total over the slices (from `-0`), the chunks left in the slice
    let sliced_state = if sliced {
        let slice = k.ld_param("slice")?;
        let totals: Vec<[crate::emitter::Reg; 4]> = (0..tiles)
            .map(|_| {
                [
                    k.reg(RegClass::F32),
                    k.reg(RegClass::F32),
                    k.reg(RegClass::F32),
                    k.reg(RegClass::F32),
                ]
            })
            .collect();
        for reg in totals.iter().flatten() {
            k.line(format!("mov.b32 {reg}, 0f80000000;"));
        }
        let left = r(&mut k);
        k.line(format!("mov.u32 {left}, {slice};"));
        Some((slice, totals, left))
    } else {
        None
    };
    k.label("LOOP")?;
    k.line(format!("cp.async.wait_group {};", stages - 2));
    k.line("bar.sync 0;");
    k.line(format!("setp.lt.u32 {more}, {issued}, {chunks};"));
    k.line(format!("@!{more} bra SKIPL;"));
    issue(&mut k, write_off, dst);
    k.line("bra DONEL;");
    k.label("SKIPL")?;
    k.line("cp.async.commit_group;");
    k.label("DONEL")?;
    k.line(format!("add.u32 {issued}, {issued}, 1;"));
    for u in 0..2u32 {
        let data = 32 * u;
        k.line(format!("add.u32 {tmp}, {fa0}, {read_off};"));
        k.line(format!(
            "ld.shared.v4.u32 {{{},{},{},{}}}, [{tmp}+{}];",
            a[0],
            a[1],
            a[2],
            a[3],
            512 * u
        ));
        // the weights' scales of this lane's two rows for block u
        if let Some([h0, h1]) = half_scale {
            // a row's slot holds its two half scales in its first four bytes
            k.line(format!("add.u32 {tmp2}, {fsa}, {read_off};"));
            k.line(format!("ld.shared.u16 {h0}, [{tmp2}+{}];", 2 * u));
            k.line(format!("ld.shared.u16 {h1}, [{tmp2}+{}];", 8 * sw + 2 * u));
            k.line(format!("cvt.f32.f16 {ws0}, {h0};"));
            k.line(format!("cvt.f32.f16 {ws1}, {h1};"));
        } else if !fp8 {
            k.line(format!("add.u32 {tmp2}, {fsa}, {read_off};"));
            k.line(format!("ld.shared.f32 {ws0}, [{tmp2}+{}];", 4 * u));
            k.line(format!("ld.shared.f32 {ws1}, [{tmp2}+{}];", 8 * sw + 4 * u));
        }
        k.line(format!("add.u32 {tmp}, {fb}, {read_off};"));
        k.line(format!("add.u32 {tmp2}, {fsb}, {read_off};"));
        for (j, pair) in b.iter().enumerate() {
            let off = j as u32 * 8 * TILED_ROW_BYTES;
            k.line(format!(
                "ld.shared.u32 {}, [{tmp}+{}];",
                pair[0],
                off + data
            ));
            k.line(format!(
                "ld.shared.u32 {}, [{tmp}+{}];",
                pair[1],
                off + data + 16
            ));
            if fp8 {
                k.mma_e4m3_m16n8k32(acc[j], a, *pair)?;
                continue;
            }
            k.mma_s8_m16n8k32_to(d, a, *pair, zero)?;
            k.line(format!(
                "ld.shared.f32 {xv0}, [{tmp2}+{}];",
                j as u32 * 8 * sw + 4 * u
            ));
            k.line(format!(
                "ld.shared.f32 {xv1}, [{tmp2}+{}];",
                j as u32 * 8 * sw + sw + 4 * u
            ));
            // an output is a chain of fma over the blocks in order: f32(dot) * (ws * xs) added to the running sum
            k.line(format!("mul.rn.f32 {p00}, {ws0}, {xv0};"));
            k.line(format!("mul.rn.f32 {p01}, {ws0}, {xv1};"));
            k.line(format!("mul.rn.f32 {p10}, {ws1}, {xv0};"));
            k.line(format!("mul.rn.f32 {p11}, {ws1}, {xv1};"));
            for (dr, scale, accumulator) in [
                (d[0], p00, acc[j][0]),
                (d[1], p01, acc[j][1]),
                (d[2], p10, acc[j][2]),
                (d[3], p11, acc[j][3]),
            ] {
                k.line(format!("cvt.rn.f32.s32 {fd}, {dr};"));
                k.line(format!(
                    "fma.rn.f32 {accumulator}, {fd}, {scale}, {accumulator};"
                ));
            }
        }
    }
    if let Some((slice, totals, left)) = &sliced_state {
        // the slice's last chunk: its chains join the totals in order and start again from zero
        k.line(format!("sub.u32 {left}, {left}, 1;"));
        k.line(format!("setp.ne.u32 {wrap}, {left}, 0;"));
        k.line(format!("@{wrap} bra SLICED;"));
        for (total, c) in totals.iter().zip(&acc) {
            for (t_reg, a_reg) in total.iter().zip(c) {
                k.line(format!("add.rn.f32 {t_reg}, {t_reg}, {a_reg};"));
                k.line(format!("mov.b32 {a_reg}, 0f00000000;"));
            }
        }
        k.line(format!("mov.u32 {left}, {slice};"));
        k.label("SLICED")?;
    }
    k.line(format!("add.u32 {read_off}, {read_off}, {stage_bytes};"));
    k.line(format!("setp.eq.u32 {wrap}, {read_off}, {ring};"));
    k.line(format!("@{wrap} mov.u32 {read_off}, 0;"));
    k.line(format!("add.u32 {write_off}, {write_off}, {stage_bytes};"));
    k.line(format!("setp.eq.u32 {wrap}, {write_off}, {ring};"));
    k.line(format!("@{wrap} mov.u32 {write_off}, 0;"));
    k.line(format!("add.u32 {cnt}, {cnt}, 1;"));
    k.line(format!("setp.lt.u32 {again}, {cnt}, {chunks};"));
    k.line(format!("@{again} bra LOOP;"));

    // out[token][row].
    let (row0, row1, tok0, tok1, idx) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (okr0, okr1, okt0, okt1, ok) = (pr(&mut k), pr(&mut k), pr(&mut k), pr(&mut k), pr(&mut k));
    let addr = rd(&mut k);
    k.line(format!("mad.lo.u32 {row0}, {wid}, 16, {row_base};"));
    k.line(format!("add.u32 {row0}, {row0}, {g};"));
    k.line(format!("add.u32 {row1}, {row0}, 8;"));
    k.line(format!("setp.lt.u32 {okr0}, {row0}, {n};"));
    k.line(format!("setp.lt.u32 {okr1}, {row1}, {n};"));
    k.line(format!("add.u32 {tmp}, {t}, {t};"));
    k.line(format!("add.u32 {tmp}, {tmp}, {tok_base};"));
    // E4M3: the two row scales of this lane, then (xs * ws) * acc below
    let (wr0, wr1, xt0, xt1) = (
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
    );
    if fp8 {
        for (reg, row) in [(wr0, row0), (wr1, row1)] {
            k.line(format!("min.u32 {tmp2}, {row}, {n_less};"));
            k.line(format!("mad.wide.u32 {addr}, {tmp2}, 4, {w_scale};"));
            k.line(format!("ld.global.nc.f32 {reg}, [{addr}];"));
        }
    }
    let outputs = sliced_state.as_ref().map_or(&acc, |(_, totals, _)| totals);
    for (j, c) in outputs.iter().enumerate() {
        k.line(format!("add.u32 {tok0}, {tmp}, {};", 8 * j));
        k.line(format!("add.u32 {tok1}, {tok0}, 1;"));
        k.line(format!("setp.lt.u32 {okt0}, {tok0}, {m};"));
        k.line(format!("setp.lt.u32 {okt1}, {tok1}, {m};"));
        if fp8 {
            for (reg, token) in [(xt0, tok0), (xt1, tok1)] {
                k.line(format!("sub.u32 {tmp2}, {m}, 1;"));
                k.line(format!("min.u32 {tmp2}, {token}, {tmp2};"));
                k.line(format!("mad.wide.u32 {addr}, {tmp2}, 4, {x_scale};"));
                k.line(format!("ld.global.nc.f32 {reg}, [{addr}];"));
            }
            for (value, xt, wr) in [
                (c[0], xt0, wr0),
                (c[1], xt1, wr0),
                (c[2], xt0, wr1),
                (c[3], xt1, wr1),
            ] {
                k.line(format!("mul.rn.f32 {fd}, {xt}, {wr};"));
                k.line(format!("mul.rn.f32 {value}, {value}, {fd};"));
            }
        }
        for (value, token, row, okr, okt) in [
            (c[0], tok0, row0, okr0, okt0),
            (c[1], tok1, row0, okr0, okt1),
            (c[2], tok0, row1, okr1, okt0),
            (c[3], tok1, row1, okr1, okt1),
        ] {
            k.line(format!("and.pred {ok}, {okr}, {okt};"));
            k.line(format!("mad.lo.u32 {idx}, {token}, {n}, {row};"));
            k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
            k.line(format!("@{ok} st.global.f32 [{addr}], {value};"));
        }
    }
    k.line("ret;");
    k.finish()
}

/// The registers of [`q8_tiled`]'s prologue that [`fp8_wide_consumer`] goes on from: the ring's shape and state, the
/// thread's coordinates, the block's tile origin and the product's parameters.
struct WideRing {
    stages: u32,
    stage_bytes: u32,
    a_bytes: u32,
    chunks: crate::emitter::Reg,
    issued: crate::emitter::Reg,
    more: crate::emitter::Reg,
    sbase: crate::emitter::Reg,
    tid: crate::emitter::Reg,
    wid: crate::emitter::Reg,
    g: crate::emitter::Reg,
    t: crate::emitter::Reg,
    row_base: crate::emitter::Reg,
    tok_base: crate::emitter::Reg,
    n: crate::emitter::Reg,
    n_less: crate::emitter::Reg,
    m: crate::emitter::Reg,
    w_scale: crate::emitter::Reg,
    x_scale: crate::emitter::Reg,
    out: crate::emitter::Reg,
}

/// The consumer of `fp8_gemm_tiled_wide` (a block of 128 weight rows by [`FP8_WIDE_TOKENS`] tokens, eight warps):
/// **the warps are laid out four by two**, a warp's tile 32 rows (two row tiles of the tile-major weights) by 64 tokens
/// (eight token tiles), and **a warp reads its activation fragments with `ldmatrix.x4`** (two token tiles' `b0`, `b1`
/// a load: the rows of a tile are tokens at [`TILED_ROW_BYTES`] apart, a fragment four codes of one token). A warp
/// reads half the block's activation tile where the one-row-tile layout read all of it, in a quarter of the loads.
/// Every output element is the same chain as before: `mma.m16n8k32 e4m3` over the row's 32-wide steps in ascending
/// order in one accumulator from `+0`, then `(xs * ws) * acc`; so the same bits.
fn fp8_wide_consumer(
    mut k: KernelBuilder,
    ring: WideRing,
    issue: impl Fn(&mut KernelBuilder, crate::emitter::Reg),
) -> Result<PtxKernel, EmitError> {
    let WideRing {
        stages,
        stage_bytes,
        a_bytes,
        chunks,
        issued,
        more,
        sbase,
        tid,
        wid,
        g,
        t,
        row_base,
        tok_base,
        n,
        n_less,
        m,
        w_scale,
        x_scale,
        out,
    } = ring;
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let (wr, wc, lane, tmp, tmp2) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("and.b32 {wr}, {wid}, 3;"));
    k.line(format!("shr.u32 {wc}, {wid}, 2;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    // acc[mt * 8 + j]: row tile mt (of two), token tile j (of eight)
    let acc: Vec<[crate::emitter::Reg; 4]> = (0..16)
        .map(|_| [f(&mut k), f(&mut k), f(&mut k), f(&mut k)])
        .collect();
    for reg in acc.iter().flatten() {
        k.line(format!("mov.b32 {reg}, 0f00000000;"));
    }
    let a: [[crate::emitter::Reg; 4]; 2] =
        [(); 2].map(|()| [r(&mut k), r(&mut k), r(&mut k), r(&mut k)]);
    let b: [[crate::emitter::Reg; 4]; 4] =
        [(); 4].map(|()| [r(&mut k), r(&mut k), r(&mut k), r(&mut k)]);
    // A: the warp's two row tiles are runs 4 wr .. 4 wr + 3 of 512 bytes (two steps a tile); a lane reads its 16
    // bytes of each run.
    let (fa, fb) = (r(&mut k), r(&mut k));
    k.line(format!("shl.b32 {fa}, {lane}, 4;"));
    k.line(format!("mad.lo.u32 {fa}, {wr}, 2048, {fa};"));
    k.line(format!("add.u32 {fa}, {fa}, {sbase};"));
    // B: lanes 0-7 address the first eight tokens' codes 0-15 of a step, 8-15 their codes 16-31, 16-23 and 24-31 the
    // next eight tokens' the same; `ldmatrix.x4` hands a lane `b0`, `b1` of both token tiles.
    k.line(format!("and.b32 {tmp}, {lane}, 7;"));
    k.line(format!("shr.u32 {tmp2}, {lane}, 4;"));
    k.line(format!("and.b32 {tmp2}, {tmp2}, 1;"));
    k.line(format!("mad.lo.u32 {tmp}, {tmp2}, 8, {tmp};"));
    k.line(format!("mad.lo.u32 {tmp}, {wc}, 64, {tmp};"));
    k.line(format!(
        "mad.lo.u32 {fb}, {tmp}, {TILED_ROW_BYTES}, {a_bytes};"
    ));
    k.line(format!("shr.u32 {tmp2}, {lane}, 3;"));
    k.line(format!("and.b32 {tmp2}, {tmp2}, 1;"));
    k.line(format!("shl.b32 {tmp2}, {tmp2}, 4;"));
    k.line(format!("add.u32 {fb}, {fb}, {tmp2};"));
    k.line(format!("add.u32 {fb}, {fb}, {sbase};"));
    let (read_off, write_off, cnt) = (r(&mut k), r(&mut k), r(&mut k));
    let ring_bytes = stages * stage_bytes;
    k.line(format!("mov.u32 {read_off}, 0;"));
    k.line(format!(
        "mov.u32 {write_off}, {};",
        (stages - 1) * stage_bytes
    ));
    k.line(format!("mov.u32 {cnt}, 0;"));
    let (wrap, again) = (pr(&mut k), pr(&mut k));
    k.label("LOOP")?;
    k.line(format!("cp.async.wait_group {};", stages - 2));
    k.line("bar.sync 0;");
    k.line(format!("setp.lt.u32 {more}, {issued}, {chunks};"));
    k.line(format!("@!{more} bra SKIPL;"));
    issue(&mut k, write_off);
    k.line("bra DONEL;");
    k.label("SKIPL")?;
    k.line("cp.async.commit_group;");
    k.label("DONEL")?;
    k.line(format!("add.u32 {issued}, {issued}, 1;"));
    for u in 0..2u32 {
        k.line(format!("add.u32 {tmp}, {fa}, {read_off};"));
        for (mt, frag) in a.iter().enumerate() {
            k.line(format!(
                "ld.shared.v4.u32 {{{},{},{},{}}}, [{tmp}+{}];",
                frag[0],
                frag[1],
                frag[2],
                frag[3],
                1024 * mt as u32 + 512 * u
            ));
        }
        k.line(format!("add.u32 {tmp2}, {fb}, {read_off};"));
        for (jj, frag) in b.iter().enumerate() {
            k.line(format!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{},{},{},{}}}, [{tmp2}+{}];",
                frag[0],
                frag[1],
                frag[2],
                frag[3],
                jj as u32 * 16 * TILED_ROW_BYTES + 32 * u
            ));
        }
        for (mt, frag) in a.iter().enumerate() {
            for (jj, pair) in b.iter().enumerate() {
                k.mma_e4m3_m16n8k32(acc[mt * 8 + 2 * jj], *frag, [pair[0], pair[1]])?;
                k.mma_e4m3_m16n8k32(acc[mt * 8 + 2 * jj + 1], *frag, [pair[2], pair[3]])?;
            }
        }
    }
    k.line(format!("add.u32 {read_off}, {read_off}, {stage_bytes};"));
    k.line(format!("setp.eq.u32 {wrap}, {read_off}, {ring_bytes};"));
    k.line(format!("@{wrap} mov.u32 {read_off}, 0;"));
    k.line(format!("add.u32 {write_off}, {write_off}, {stage_bytes};"));
    k.line(format!("setp.eq.u32 {wrap}, {write_off}, {ring_bytes};"));
    k.line(format!("@{wrap} mov.u32 {write_off}, 0;"));
    k.line(format!("add.u32 {cnt}, {cnt}, 1;"));
    k.line(format!("setp.lt.u32 {again}, {cnt}, {chunks};"));
    k.line(format!("@{again} bra LOOP;"));

    emit_fp8_wide_epilogue(
        k,
        &acc,
        WideOut {
            wr,
            wc,
            t,
            g,
            row_base,
            tok_base,
            n,
            n_less,
            m,
            w_scale,
            x_scale,
            out,
        },
    )
}

/// The thread's place in the wide tile's outputs and the product's operands, which [`emit_fp8_wide_epilogue`] reads.
#[derive(Clone, Copy)]
struct WideOut {
    wr: crate::emitter::Reg,
    wc: crate::emitter::Reg,
    t: crate::emitter::Reg,
    g: crate::emitter::Reg,
    row_base: crate::emitter::Reg,
    tok_base: crate::emitter::Reg,
    n: crate::emitter::Reg,
    n_less: crate::emitter::Reg,
    m: crate::emitter::Reg,
    w_scale: crate::emitter::Reg,
    x_scale: crate::emitter::Reg,
    out: crate::emitter::Reg,
}

/// **The wide tile's outputs** (both FP8 128-token tiles): `out[token][row] = (xs * ws) * acc` for the warp's two row
/// tiles by eight token tiles, a row or token past the product's not stored.
fn emit_fp8_wide_epilogue(
    mut k: KernelBuilder,
    acc: &[[crate::emitter::Reg; 4]],
    at: WideOut,
) -> Result<PtxKernel, EmitError> {
    let WideOut {
        wr,
        wc,
        t,
        g,
        row_base,
        tok_base,
        n,
        n_less,
        m,
        w_scale,
        x_scale,
        out,
    } = at;
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let tmp2 = r(&mut k);
    // out[token][row]: (xs * ws) * acc
    let (row0, row1, tok, tok0, tok1, idx, m_less) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (okr0, okr1, okt0, okt1, ok) = (pr(&mut k), pr(&mut k), pr(&mut k), pr(&mut k), pr(&mut k));
    let addr = k.reg(RegClass::B64);
    let (wr0, wr1, xt0, xt1, fd) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k), f(&mut k));
    k.line(format!("sub.u32 {m_less}, {m}, 1;"));
    k.line(format!("add.u32 {tok}, {t}, {t};"));
    k.line(format!("mad.lo.u32 {tok}, {wc}, 64, {tok};"));
    k.line(format!("add.u32 {tok}, {tok}, {tok_base};"));
    for mt in 0..2u32 {
        k.line(format!("mad.lo.u32 {row0}, {wr}, 32, {row_base};"));
        k.line(format!("add.u32 {row0}, {row0}, {};", 16 * mt));
        k.line(format!("add.u32 {row0}, {row0}, {g};"));
        k.line(format!("add.u32 {row1}, {row0}, 8;"));
        k.line(format!("setp.lt.u32 {okr0}, {row0}, {n};"));
        k.line(format!("setp.lt.u32 {okr1}, {row1}, {n};"));
        for (reg, row) in [(wr0, row0), (wr1, row1)] {
            k.line(format!("min.u32 {tmp2}, {row}, {n_less};"));
            k.line(format!("mad.wide.u32 {addr}, {tmp2}, 4, {w_scale};"));
            k.line(format!("ld.global.nc.f32 {reg}, [{addr}];"));
        }
        for j in 0..8u32 {
            let c = acc[mt as usize * 8 + j as usize];
            k.line(format!("add.u32 {tok0}, {tok}, {};", 8 * j));
            k.line(format!("add.u32 {tok1}, {tok0}, 1;"));
            k.line(format!("setp.lt.u32 {okt0}, {tok0}, {m};"));
            k.line(format!("setp.lt.u32 {okt1}, {tok1}, {m};"));
            for (reg, token) in [(xt0, tok0), (xt1, tok1)] {
                k.line(format!("min.u32 {tmp2}, {token}, {m_less};"));
                k.line(format!("mad.wide.u32 {addr}, {tmp2}, 4, {x_scale};"));
                k.line(format!("ld.global.nc.f32 {reg}, [{addr}];"));
            }
            for (value, xt, w) in [
                (c[0], xt0, wr0),
                (c[1], xt1, wr0),
                (c[2], xt0, wr1),
                (c[3], xt1, wr1),
            ] {
                k.line(format!("mul.rn.f32 {fd}, {xt}, {w};"));
                k.line(format!("mul.rn.f32 {value}, {value}, {fd};"));
            }
            for (value, token, row, okr, okt) in [
                (c[0], tok0, row0, okr0, okt0),
                (c[1], tok1, row0, okr0, okt1),
                (c[2], tok0, row1, okr1, okt0),
                (c[3], tok1, row1, okr1, okt1),
            ] {
                k.line(format!("and.pred {ok}, {okr}, {okt};"));
                k.line(format!("mad.lo.u32 {idx}, {token}, {n}, {row};"));
                k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
                k.line(format!("@{ok} st.global.f32 [{addr}], {value};"));
            }
        }
    }
    k.line("ret;");
    k.finish()
}

/// The launch of `q8_gemm_s8_tiled` for `n` rows of `k` elements and `m` tokens.
#[must_use]
pub fn tiled_launch_config(k: u32, n: u32, m: u32) -> Option<LaunchConfig> {
    tiled_tokens_launch_config(k, n, m, TILED_TOKENS)
}

/// The token tile of [`S8_ENCODER_TILES`] a product of `n` weight rows and `m` tokens takes on a card of
/// `multiprocessors`: the one with the least `(64 + tokens) * sqrt(rounds) * (1 + 0.2 * (64 / tokens - 1))`, where
/// `rounds` is the blocks of its grid over the multiprocessors rounded up. A block costs its tokens beside a fixed
/// 64 (the weight tile it reads whatever the tokens), a round of blocks one block's time, the root of the rounds
/// because a last round that is partly empty costs less than a full one, and the factor is a narrow tile's extra
/// weight reads. The first of equal costs wins, the widest.
#[must_use]
pub fn encoder_token_tile(n: u32, m: u32, multiprocessors: u32) -> u32 {
    let row_blocks = u64::from(n.div_ceil(TILED_ROWS));
    let mut best = (f64::INFINITY, TILED_TOKENS);
    for tokens in S8_ENCODER_TILES {
        let blocks = row_blocks * u64::from(m.div_ceil(tokens));
        let rounds = blocks.div_ceil(u64::from(multiprocessors.max(1)));
        let cost = f64::from(64 + tokens)
            * (rounds as f64).sqrt()
            * (1.0 + 0.2 * (f64::from(TILED_TOKENS) / f64::from(tokens) - 1.0));
        if cost < best.0 {
            best = (cost, tokens);
        }
    }
    best.1
}

/// The launch of [`q8_gemm_s8_encoder`] for `tokens` a block, for `n` rows of `k` elements and `m` tokens.
#[must_use]
pub fn tiled_tokens_launch_config(k: u32, n: u32, m: u32, tokens: u32) -> Option<LaunchConfig> {
    (k > 0 && k.is_multiple_of(64) && n > 0 && n.is_multiple_of(16) && m > 0 && tokens > 0).then(
        || LaunchConfig {
            grid: [m.div_ceil(tokens), n.div_ceil(TILED_ROWS), 1],
            block: [256, 1, 1],
            dynamic_shared_bytes: 0,
        },
    )
}

/// The launch of [`q8_gemm_s8_small`] for `n` rows of `k` elements and `m` tokens (at most [`S8_SMALL_LIMIT`] and
/// [`S8_SMALL_OUTPUTS`] outputs); `None` beyond them or for a `k` that is not a whole number of stages (the caller
/// takes the large tile).
#[must_use]
pub fn small_launch_config(k: u32, n: u32, m: u32) -> Option<LaunchConfig> {
    (m <= S8_SMALL_LIMIT
        && u64::from(m) * u64::from(n) <= S8_SMALL_OUTPUTS
        && k > 0
        && k.is_multiple_of(64)
        && n > 0
        && n.is_multiple_of(16)
        && m > 0)
        .then(|| LaunchConfig {
            grid: [m.div_ceil(S8_SMALL_TOKENS), n.div_ceil(S8_SMALL_ROWS), 1],
            block: [S8_SMALL_ROWS * 2, 1, 1],
            dynamic_shared_bytes: 0,
        })
}

/// The launch of [`q8_gemm_s8_tiled_stages`]: [`tiled_launch_config`] with the ring's dynamic shared memory.
#[must_use]
pub fn tiled_stages_launch_config(k: u32, n: u32, m: u32, stages: u32) -> Option<LaunchConfig> {
    let mut config = tiled_launch_config(k, n, m)?;
    let bytes = tiled_stages_shared_bytes(stages);
    if bytes > 48 * 1024 {
        config.dynamic_shared_bytes = bytes;
    }
    Some(config)
}

/// The launch of [`q8_gemm_s8_tiled_sliced_f16_scales_r64`] with `stages` stages: the shapes of [`tiled_launch_config`].
#[must_use]
pub fn tiled_narrow_launch_config(k: u32, n: u32, m: u32, stages: u32) -> Option<LaunchConfig> {
    let mut config = tiled_launch_config(k, n, m)?;
    config.grid[1] = n.div_ceil(S8_NARROW_ROWS);
    config.block = [S8_NARROW_ROWS * 2, 1, 1];
    let bytes = stages * tiled_stage_bytes(S8_NARROW, Product::Q8);
    if bytes > 48 * 1024 {
        config.dynamic_shared_bytes = bytes;
    }
    Some(config)
}

/// The launch of [`fp8_gemm_tiled_stages`]: [`tiled_launch_config`] with its ring's dynamic shared memory, an FP8
/// stage's bytes (no scale words): the bytes its descriptor declares, so a checked launch takes it at every depth.
#[must_use]
pub fn fp8_tiled_stages_launch_config(k: u32, n: u32, m: u32, stages: u32) -> Option<LaunchConfig> {
    let mut config = tiled_launch_config(k, n, m)?;
    let bytes = stages * tiled_stage_bytes(S8_LARGE, Product::Fp8);
    if bytes > 48 * 1024 {
        config.dynamic_shared_bytes = bytes;
    }
    Some(config)
}

/// The launch of `q8_gemm_s8<groups>` for `n` rows of `k` elements and `m` tokens.
#[must_use]
pub fn gemm_launch_config(k: u32, n: u32, m: u32, groups: u32) -> Option<LaunchConfig> {
    (k > 0 && k.is_multiple_of(32) && n > 0 && n.is_multiple_of(16) && m > 0 && groups > 0).then(
        || LaunchConfig {
            grid: [n / 16, m.div_ceil(8 * groups), 1],
            block: [32, 1, 1],
            dynamic_shared_bytes: 0,
        },
    )
}

/// The groups of eight tokens a warp takes for `m` tokens: all of them up to eight groups, so the weights are read
/// once a block of 64 tokens.
#[must_use]
pub const fn token_groups(m: u32) -> u32 {
    let groups = m.div_ceil(8);
    if groups > 8 {
        8
    } else if groups == 0 {
        1
    } else {
        groups
    }
}

/// The weight codes of `n` rows of `k` elements (`k` bytes a row, row order) in the tile-major order
/// `q8_gemm_s8` reads.
///
/// # Panics
/// If `n` is not a multiple of 16, `k` not a multiple of 32 or `codes` not `n * k` bytes.
#[must_use]
pub fn q8_tile_major_repack(codes: &[u8], n: usize, k: usize) -> Vec<u8> {
    assert!(n.is_multiple_of(16) && k.is_multiple_of(32) && codes.len() == n * k);
    let steps = k / 32;
    let mut out = vec![0u8; n * k];
    for tile in 0..n / 16 {
        for step in 0..steps {
            let base = (tile * steps + step) * 512;
            for lane in 0..32 {
                let (g, t) = (lane / 4, lane % 4);
                for (word, (row, offset)) in [
                    (g, 4 * t),
                    (g + 8, 4 * t),
                    (g, 16 + 4 * t),
                    (g + 8, 16 + 4 * t),
                ]
                .into_iter()
                .enumerate()
                {
                    let from = (tile * 16 + row) * k + step * 32 + offset;
                    let to = base + lane * 16 + word * 4;
                    out[to..to + 4].copy_from_slice(&codes[from..from + 4]);
                }
            }
        }
    }
    out
}

/// Builds `embedding_gather_q8_f32`: rows `ids[row]` of a Q8_0 table (`s8` codes, `w` a row, and `f32` scales,
/// `w / 32` a row) as `f32`, `code * scale`; an id past the table is NaN. Block `(256, 1, 1)`, grid
/// `(ceil(w / 256), rows, 1)`.
///
/// # Errors
/// Only a builder error.
pub fn embedding_gather_q8_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "embedding_gather_q8_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["codes", "scales", "ids", "y"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["w", "vocab"] {
        k.param(name, ArgKind::U32)?;
    }
    let (codes, scales, ids, y) = (
        k.ld_param("codes")?,
        k.ld_param("scales")?,
        k.ld_param("ids")?,
        k.ld_param("y")?,
    );
    let (w, vocab) = (k.ld_param("w")?, k.ld_param("vocab")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let (tid, col, row, id, bits, byte, block) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (addr, out, off) = (rd(&mut k), rd(&mut k), rd(&mut k));
    let (outside, bad_id) = (p(&mut k), p(&mut k));
    let (value, scale) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {col}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {col}, {col}, 256, {tid};"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    k.line(format!("setp.ge.u32 {outside}, {col}, {w};"));
    k.line(format!("@{outside} ret;"));
    k.line(format!("mad.wide.u32 {addr}, {row}, 4, {ids};"));
    k.line(format!("ld.global.u32 {id}, [{addr}];"));
    k.line(format!("setp.ge.u32 {bad_id}, {id}, {vocab};"));
    k.line(format!("mov.b32 {bits}, 0x7fc00000;"));
    k.line(format!("@{bad_id} bra store;"));
    // code: codes + id * w + col
    k.line(format!("mul.wide.u32 {off}, {id}, {w};"));
    k.line(format!("cvt.u64.u32 {addr}, {col};"));
    k.line(format!("add.u64 {off}, {off}, {addr};"));
    k.line(format!("add.u64 {addr}, {codes}, {off};"));
    k.line(format!("ld.global.s8 {byte}, [{addr}];"));
    k.line(format!("cvt.rn.f32.s32 {value}, {byte};"));
    // scale: scales + (id * (w / 32) + col / 32) * 4
    k.line(format!("shr.u32 {block}, {w}, 5;"));
    k.line(format!("mul.wide.u32 {off}, {id}, {block};"));
    k.line(format!("shr.u32 {block}, {col}, 5;"));
    k.line(format!("cvt.u64.u32 {addr}, {block};"));
    k.line(format!("add.u64 {off}, {off}, {addr};"));
    k.line(format!("shl.b64 {off}, {off}, 2;"));
    k.line(format!("add.u64 {addr}, {scales}, {off};"));
    k.line(format!("ld.global.f32 {scale}, [{addr}];"));
    k.line(format!("mul.rn.f32 {value}, {value}, {scale};"));
    k.line(format!("mov.b32 {bits}, {value};"));
    k.label("store")?;
    k.line(format!("mul.wide.u32 {out}, {row}, {w};"));
    k.line(format!("cvt.u64.u32 {addr}, {col};"));
    k.line(format!("add.u64 {out}, {out}, {addr};"));
    k.line(format!("shl.b64 {out}, {out}, 2;"));
    k.line(format!("add.u64 {out}, {out}, {y};"));
    k.line(format!("st.global.u32 [{out}], {bits};"));
    k.line("ret;");
    k.finish()
}

/// Builds `embedding_gather_affine_f32`: rows `ids[row]` of an MLX affine table (`u8` codes, `w` a row, and `f32`
/// scales and biases, `w / 32` a row each) as `f32`, `fma(scale, code, bias)`; an id past the table is NaN. Block `(256, 1, 1)`, grid
/// `(ceil(w / 256), rows, 1)`.
///
/// # Errors
/// Only a builder error.
pub fn embedding_gather_affine_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "embedding_gather_affine_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["codes", "scales", "biases", "ids", "y"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["w", "vocab"] {
        k.param(name, ArgKind::U32)?;
    }
    let (codes, scales, biases, ids, y) = (
        k.ld_param("codes")?,
        k.ld_param("scales")?,
        k.ld_param("biases")?,
        k.ld_param("ids")?,
        k.ld_param("y")?,
    );
    let (w, vocab) = (k.ld_param("w")?, k.ld_param("vocab")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let (tid, col, row, id, bits, byte, block) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (addr, out, off) = (rd(&mut k), rd(&mut k), rd(&mut k));
    let (outside, bad_id) = (p(&mut k), p(&mut k));
    let (value, scale, bias) = (
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
    );
    let scale_addr = rd(&mut k);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {col}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {col}, {col}, 256, {tid};"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    k.line(format!("setp.ge.u32 {outside}, {col}, {w};"));
    k.line(format!("@{outside} ret;"));
    k.line(format!("mad.wide.u32 {addr}, {row}, 4, {ids};"));
    k.line(format!("ld.global.u32 {id}, [{addr}];"));
    k.line(format!("setp.ge.u32 {bad_id}, {id}, {vocab};"));
    k.line(format!("mov.b32 {bits}, 0x7fc00000;"));
    k.line(format!("@{bad_id} bra store;"));
    // code: codes + id * w + col
    k.line(format!("mul.wide.u32 {off}, {id}, {w};"));
    k.line(format!("cvt.u64.u32 {addr}, {col};"));
    k.line(format!("add.u64 {off}, {off}, {addr};"));
    k.line(format!("add.u64 {addr}, {codes}, {off};"));
    k.line(format!("ld.global.u8 {byte}, [{addr}];"));
    k.line(format!("cvt.rn.f32.u32 {value}, {byte};"));
    // scale: scales + (id * (w / 32) + col / 32) * 4
    k.line(format!("shr.u32 {block}, {w}, 5;"));
    k.line(format!("mul.wide.u32 {off}, {id}, {block};"));
    k.line(format!("shr.u32 {block}, {col}, 5;"));
    k.line(format!("cvt.u64.u32 {addr}, {block};"));
    k.line(format!("add.u64 {off}, {off}, {addr};"));
    k.line(format!("shl.b64 {off}, {off}, 2;"));
    k.line(format!("add.u64 {addr}, {scales}, {off};"));
    k.line(format!("ld.global.f32 {scale}, [{addr}];"));
    k.line(format!("add.u64 {scale_addr}, {biases}, {off};"));
    k.line(format!("ld.global.f32 {bias}, [{scale_addr}];"));
    k.line(format!("fma.rn.f32 {value}, {scale}, {value}, {bias};"));
    k.line(format!("mov.b32 {bits}, {value};"));
    k.label("store")?;
    k.line(format!("mul.wide.u32 {out}, {row}, {w};"));
    k.line(format!("cvt.u64.u32 {addr}, {col};"));
    k.line(format!("add.u64 {out}, {out}, {addr};"));
    k.line(format!("shl.b64 {out}, {out}, 2;"));
    k.line(format!("add.u64 {out}, {out}, {y};"));
    k.line(format!("st.global.u32 [{out}], {bits};"));
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The tensor-map tile's proxy fences stand where its ring needs them** (the review of `4308833c7`): the producer
    /// acquires the map once, after its other lanes leave and before its loop's first tensor copy; and every release of
    /// a stage's `empty` barrier is preceded by `fence.proxy.async.shared::cta` with no read of shared memory between
    /// that fence and the release, after the stage's last read.
    ///
    /// **Mutation.** Drop either fence, or emit the consumer's after its `bar.warp.sync`'s release: this fails.
    #[test]
    fn the_tensor_map_tile_fences_its_proxies() {
        for stages in [2, 3] {
            let kernel = fp8_gemm_tiled_wide_tma(Target::Sm121a, stages).unwrap();
            let lines: Vec<&str> = kernel.image.text().lines().map(str::trim).collect();
            let at = |label: &str| {
                lines
                    .iter()
                    .position(|line| *line == label)
                    .unwrap_or_else(|| panic!("no {label}"))
            };
            let (producer, ploop) = (at("PRODUCER:"), at("PLOOP:"));
            let acquires: Vec<usize> = (0..lines.len())
                .filter(|i| lines[*i].starts_with("fence.proxy.tensormap::generic.acquire.sys"))
                .collect();
            assert_eq!(acquires.len(), 1, "{stages} stages: one acquire of the map");
            assert!(
                producer < acquires[0] && acquires[0] < ploop,
                "{stages} stages: the acquire stands between the producer's entry and its loop"
            );
            let first_tensor_copy = (0..lines.len())
                .find(|i| lines[*i].starts_with("cp.async.bulk.tensor"))
                .expect("a tensor copy");
            assert!(acquires[0] < first_tensor_copy);
            let releases: Vec<usize> = (0..lines.len())
                .filter(|i| {
                    lines[*i].contains("mbarrier.arrive.shared::cta.b64 _,")
                        && lines[*i].contains("+64]")
                })
                .collect();
            assert!(!releases.is_empty(), "{stages} stages: no release");
            let reads_shared = |line: &str| {
                line.starts_with("ldmatrix") || (line.starts_with("ld.") && line.contains("shared"))
            };
            for release in releases {
                let fence = lines[..release]
                    .iter()
                    .rposition(|line| *line == "fence.proxy.async.shared::cta;")
                    .expect("a fence before the release");
                let last_read = lines[..release]
                    .iter()
                    .rposition(|line| reads_shared(line))
                    .expect("a read of the stage");
                assert!(
                    last_read < fence,
                    "{stages} stages: a read of the stage stands after the fence of the release at line {release}"
                );
            }
        }
    }

    /// The decode product builds on every target with its ten parameters, and its launch takes a warp a tile, up to
    /// eight rows and a split on a tile's edge.
    #[test]
    fn the_decode_product_builds_and_launches_a_warp_a_tile() {
        for target in Target::ALL {
            let kernel = q8_gemm_s8_decode(target).unwrap();
            assert_eq!(kernel.descriptor.args.len(), 10);
        }
        let c = decode_launch_config(2048, 12_288, 1, 8192).unwrap();
        assert_eq!((c.grid, c.block), ([192, 1, 1], [32, DECODE_WARPS, 1]));
        assert_eq!(
            decode_launch_config(2048, 16, 8, 16).unwrap().grid,
            [1, 1, 1]
        );
        assert!(decode_launch_config(2048, 12_288, 9, 8192).is_none());
        assert!(decode_launch_config(2048, 12_288, 1, 8200).is_none());
        assert!(decode_launch_config(2048, 12_288, 1, 12_304).is_none());
        assert!(decode_launch_config(2048, 12_288, 0, 0).is_none());
    }

    #[test]
    fn a_grid_just_past_a_round_of_the_multiprocessors_takes_a_narrower_tile() {
        // 2,048 rows are 16 row blocks: 10 token tiles of 64 are 160 blocks, an eleventh makes 176
        assert_eq!(encoder_token_tile(2048, 640, 82), 64);
        assert_eq!(encoder_token_tile(2048, 641, 82), 48);
        assert_eq!(encoder_token_tile(1024, 640, 82), 64);
        assert_eq!(encoder_token_tile(1024, 641, 82), 40);
    }

    #[test]
    fn every_chosen_tile_has_a_kernel_and_a_grid_that_covers_the_tokens() {
        for n in [16, 512, 2048, 9728] {
            for m in [1, 40, 64, 641, 1000] {
                let tokens = encoder_token_tile(n, m, 82);
                assert!(S8_ENCODER_TILES.contains(&tokens));
                let launch = tiled_tokens_launch_config(64, n, m, tokens).expect("a launch");
                assert!(launch.grid[0] * tokens >= m && launch.grid[1] * TILED_ROWS >= n);
            }
        }
    }

    #[test]
    fn the_encoder_tiles_are_distinct_kernels() {
        let mut names = vec!["q8_gemm_s8_tiled".to_string()];
        for tokens in S8_ENCODER_TILES {
            let kernel = q8_gemm_s8_encoder(Target::Sm86, tokens).expect("a kernel");
            assert!(!names.contains(&kernel.descriptor.name));
            names.push(kernel.descriptor.name);
        }
        assert!(q8_gemm_s8_encoder(Target::Sm86, 32).is_err());
    }
}

/// The tiled prompt product against the grouped one on the card: the engines choose one by a step's rows, so this
/// permanent test holds the choice to one answer.
#[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
mod card {
    use super::*;
    use crate::driver::{Arg, Driver};
    use crate::engine::load_kernel;

    fn noise(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    /// **`q8_gemm_s8_tiled` (three and four stages) answers `q8_gemm_s8`'s bits** (eight groups, the grouped product
    /// the engines take past one group of tokens) at every row count the tiled road takes, a Stream engine's wide
    /// prompt pass of 2,048 rows included, over the Stream and dense engines' shapes, the scales spread over several
    /// binades and some zero.
    #[test]
    #[ignore = "runs on an NVIDIA card"]
    fn the_tiled_product_answers_the_grouped_products_bits() {
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let target = crate::engine::target_of(&card).expect("a served card");
        let mut keep = Vec::new();
        let grouped =
            load_kernel(&card, q8_gemm_s8(target, 8).unwrap(), &mut keep).expect("grouped");
        let tiled = [
            load_kernel(&card, q8_gemm_s8_tiled(target).unwrap(), &mut keep).expect("tiled"),
            load_kernel(
                &card,
                q8_gemm_s8_tiled_stages(target, 4).unwrap(),
                &mut keep,
            )
            .expect("tiled, four stages"),
        ];
        let up = |bytes: &[u8]| {
            let b = card.alloc(bytes.len().max(16)).expect("alloc");
            b.write(bytes).expect("write");
            b
        };
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        for (k, n) in [(2048_u32, 512_u32), (2048, 8192), (4096, 2048), (512, 2048)] {
            let codes: Vec<u8> = (0..k * n).map(|_| noise(&mut seed) as u8).collect();
            let scale = |seed: &mut u64| {
                let r = noise(seed);
                if r.is_multiple_of(17) {
                    0.0_f32
                } else {
                    ((r >> 11) as f32 / (1u64 << 53) as f32 + 0.5) * 2f32.powi((r % 9) as i32 - 6)
                }
            };
            let w_scales: Vec<u8> = (0..n * k / 32)
                .flat_map(|_| scale(&mut seed).to_le_bytes())
                .collect();
            let (w_codes, w_scales) = (up(&codes), up(&w_scales));
            for m in [9_u32, 16, 63, 64, 65, 100, 128, 129, 1000, 2048] {
                let x_codes: Vec<u8> = (0..m * k).map(|_| noise(&mut seed) as u8).collect();
                let x_scales: Vec<u8> = (0..m * k / 32)
                    .flat_map(|_| scale(&mut seed).to_le_bytes())
                    .collect();
                let (x_codes, x_scales) = (up(&x_codes), up(&x_scales));
                let run = |kernel: &crate::driver::Function, c: LaunchConfig| {
                    let out = card.alloc((m * n * 4) as usize).expect("alloc");
                    kernel
                        .launch(
                            c.grid,
                            c.block,
                            c.dynamic_shared_bytes,
                            &[
                                Arg::Ptr(&w_codes),
                                Arg::Ptr(&w_scales),
                                Arg::Ptr(&x_codes),
                                Arg::Ptr(&x_scales),
                                Arg::Ptr(&out),
                                Arg::U32(k),
                                Arg::U32(n),
                                Arg::U32(m),
                            ],
                            None,
                        )
                        .expect("launch");
                    card.synchronize().expect("sync");
                    let mut bytes = vec![0_u8; (m * n * 4) as usize];
                    out.read(&mut bytes).expect("read");
                    bytes
                };
                let want = run(&grouped, gemm_launch_config(k, n, m, 8).unwrap());
                for (kernel, stages) in tiled.iter().zip([TILED_STAGES_OF_PLAIN, 4]) {
                    let got = run(kernel, tiled_stages_launch_config(k, n, m, stages).unwrap());
                    assert!(
                        got == want,
                        "k {k} n {n} m {m}: the tiled product of {stages} stages differs from the grouped"
                    );
                }
            }
        }
    }

    /// **Diagnostic**: a prompt pass's `Q8_0` product over the file's `f16` scales on the 128-row and the 64-row block,
    /// three and four stages, over the Stream engine's narrow matrices; the median of alternated runs. Each cell's bits
    /// are held equal first.
    #[test]
    #[ignore = "runs on an NVIDIA card"]
    fn the_narrow_tiles_time_at_a_prompt_pass() {
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let target = crate::engine::target_of(&card).expect("a served card");
        let mut keep = Vec::new();
        let mut load = |k: PtxKernel| load_kernel(&card, k, &mut keep).expect("load");
        let kernels = [
            (
                128,
                3,
                load(q8_gemm_s8_tiled_sliced_f16_scales(target, 3).unwrap()),
            ),
            (
                128,
                4,
                load(q8_gemm_s8_tiled_sliced_f16_scales(target, 4).unwrap()),
            ),
            (
                64,
                3,
                load(q8_gemm_s8_tiled_sliced_f16_scales_r64(target, 3).unwrap()),
            ),
            (
                64,
                4,
                load(q8_gemm_s8_tiled_sliced_f16_scales_r64(target, 4).unwrap()),
            ),
        ];
        let up = |bytes: &[u8]| {
            let b = card.alloc(bytes.len().max(16)).expect("alloc");
            b.write(bytes).expect("write");
            b
        };
        let mut seed = 0x6400_a5a5_0000_0001_u64;
        for (k, n) in [
            (8192_u32, 272_u32),
            (2048, 512),
            (2048, 256),
            (2048, 1024),
            (4096, 2048),
        ] {
            let codes: Vec<u8> = (0..k * n).map(|_| noise(&mut seed) as u8).collect();
            // halves of 2^-6 .. 2^1
            let halves: Vec<u8> = (0..n * k / 32)
                .flat_map(|_| {
                    let r = noise(&mut seed);
                    (((9 + (r % 8) as u16) << 10) | (r >> 20) as u16 & 0x3ff).to_le_bytes()
                })
                .collect();
            let (w_codes, w_scales) = (up(&codes), up(&halves));
            let slices = super::super::k_slices::k_slices(target, k, n);
            for m in [128_u32, 512, 1024, 2048] {
                let x: Vec<u8> = (0..m * k).map(|_| noise(&mut seed) as u8).collect();
                let xs: Vec<u8> = (0..m * k / 32)
                    .flat_map(|_| ((noise(&mut seed) % 1000 + 1) as f32 / 997.0).to_le_bytes())
                    .collect();
                let (x, xs) = (up(&x), up(&xs));
                let out = card.alloc((m * n * 4) as usize).expect("alloc");
                let launch = |rows: u32, stages: u32, f: &crate::driver::Function| {
                    let c = if rows == 64 {
                        tiled_narrow_launch_config(k, n, m, stages)
                    } else {
                        tiled_stages_launch_config(k, n, m, stages)
                    }
                    .unwrap();
                    f.launch(
                        c.grid,
                        c.block,
                        c.dynamic_shared_bytes,
                        &[
                            Arg::Ptr(&w_codes),
                            Arg::Ptr(&w_scales),
                            Arg::Ptr(&x),
                            Arg::Ptr(&xs),
                            Arg::Ptr(&out),
                            Arg::U32(k),
                            Arg::U32(n),
                            Arg::U32(m),
                            Arg::U32(k / 64 / slices),
                        ],
                        None,
                    )
                    .expect("launch");
                };
                let mut want = None;
                for (rows, stages, f) in &kernels {
                    out.fill(0x5a).unwrap();
                    launch(*rows, *stages, f);
                    card.synchronize().unwrap();
                    let mut got = vec![0_u8; (m * n * 4) as usize];
                    out.read(&mut got).expect("read");
                    assert!(
                        want.get_or_insert_with(|| got.clone()) == &got,
                        "k {k} n {n} m {m}: {rows} rows, {stages} stages: other bits"
                    );
                }
                let mut times = vec![Vec::new(); kernels.len()];
                for _ in 0..7 {
                    for ((rows, stages, f), t) in kernels.iter().zip(&mut times) {
                        let start = std::time::Instant::now();
                        for _ in 0..40 {
                            launch(*rows, *stages, f);
                        }
                        card.synchronize().unwrap();
                        t.push(start.elapsed().as_secs_f64() * 1e6 / 40.0);
                    }
                }
                let mut line = format!("k={k} n={n} m={m} ({slices} slices):");
                for ((rows, stages, _), t) in kernels.iter().zip(&mut times) {
                    t.sort_by(f64::total_cmp);
                    let us = t[t.len() / 2];
                    let tops = 2.0 * f64::from(k) * f64::from(n) * f64::from(m) / us / 1e6;
                    line += &format!("  r{rows} s{stages} {us:.1} us ({tops:.1} TOP/s)");
                }
                eprintln!("diagnostic: {line}");
            }
        }
    }

    /// A matrix of `n` rows of `k` on the card: tile-major codes and `f32` scales over several binades, some zero.
    fn decode_matrix(
        card: &std::sync::Arc<crate::driver::Card>,
        seed: &mut u64,
        k: u32,
        n: u32,
    ) -> (crate::driver::DeviceBuffer, crate::driver::DeviceBuffer) {
        let up = |bytes: &[u8]| {
            let b = card.alloc(bytes.len().max(16)).expect("alloc");
            b.write(bytes).expect("write");
            b
        };
        let codes: Vec<u8> = (0..(k * n / 8) as usize)
            .flat_map(|_| noise(seed).to_le_bytes())
            .collect();
        let scales: Vec<u8> = (0..n * k / 32)
            .flat_map(|_| {
                let r = noise(seed);
                let v = if r.is_multiple_of(17) {
                    0.0_f32
                } else {
                    ((r >> 11) as f32 / (1u64 << 53) as f32 + 0.5) * 2f32.powi((r % 9) as i32 - 6)
                };
                v.to_le_bytes()
            })
            .collect();
        (
            up(&q8_tile_major_repack(&codes, n as usize, k as usize)),
            up(&scales),
        )
    }

    /// **`q8_gemm_s8_decode` answers `q8_gemm_s8_g1`'s bits** at every decode row count (1 to 8) over the Stream
    /// engine's wide `Q8_0` shapes (the GDN's `[q k v | z]` written to its two outputs at 8,192, the QSA's query, the
    /// GDN's `z` alone, the vocabulary head), and at every depth of its ring (a ring deeper than the steps included).
    ///
    /// **Mutation caught:** a ring step computed out of order or loaded at another step, the second output's rows or
    /// width off, a tile written to the wrong output.
    #[test]
    #[ignore = "runs on an NVIDIA card"]
    fn the_decode_product_answers_the_grouped_products_bits() {
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let target = crate::engine::target_of(&card).expect("a served card");
        let mut keep = Vec::new();
        let grouped =
            load_kernel(&card, q8_gemm_s8(target, 1).unwrap(), &mut keep).expect("grouped");
        let decode =
            load_kernel(&card, q8_gemm_s8_decode(target).unwrap(), &mut keep).expect("decode");
        let deep = load_kernel(
            &card,
            q8_gemm_s8_build(target, 1, Form::Decode(80, 2), Scales::F32).unwrap(),
            &mut keep,
        )
        .expect("a ring past the steps");
        let shallow = load_kernel(
            &card,
            q8_gemm_s8_build(target, 1, Form::Decode(3, 1), Scales::F32).unwrap(),
            &mut keep,
        )
        .expect("a ring of three");
        let up = |bytes: &[u8]| {
            let b = card.alloc(bytes.len().max(16)).expect("alloc");
            b.write(bytes).expect("write");
            b
        };
        let read = |b: &crate::driver::DeviceBuffer, len: usize| {
            let mut bytes = vec![0_u8; len];
            b.read(&mut bytes).expect("read");
            bytes
        };
        let mut seed = 0x0dec_0de5_7a7e_0001_u64;
        for (k, n, split) in [
            (2048_u32, 12_288_u32, 8192_u32),
            (2048, 8192, 8192),
            (2048, 4096, 0),
            (2048, 248_320, 248_320),
            (512, 2048, 1024),
        ] {
            let (w_codes, w_scales) = decode_matrix(&card, &mut seed, k, n);
            for m in 1..=DECODE_MOST_TOKENS {
                let x_codes: Vec<u8> = (0..m * k).map(|_| noise(&mut seed) as u8).collect();
                let x_scales: Vec<u8> = (0..m * k / 32)
                    .flat_map(|_| ((noise(&mut seed) % 1000) as f32 * 1e-3).to_le_bytes())
                    .collect();
                let (x_codes, x_scales) = (up(&x_codes), up(&x_scales));
                let bytes = (m * n * 4) as usize;
                let want_buf = card.alloc(bytes).expect("alloc");
                let c = gemm_launch_config(k, n, m, 1).unwrap();
                grouped
                    .launch(
                        c.grid,
                        c.block,
                        0,
                        &[
                            Arg::Ptr(&w_codes),
                            Arg::Ptr(&w_scales),
                            Arg::Ptr(&x_codes),
                            Arg::Ptr(&x_scales),
                            Arg::Ptr(&want_buf),
                            Arg::U32(k),
                            Arg::U32(n),
                            Arg::U32(m),
                        ],
                        None,
                    )
                    .expect("launch");
                card.synchronize().expect("sync");
                let want = read(&want_buf, bytes);
                for (kernel, what, warps) in [
                    (&decode, "decode", DECODE_WARPS),
                    (&deep, "deep", 2),
                    (&shallow, "three", 1),
                ] {
                    let (first, second) = (
                        card.alloc(((m * split * 4) as usize).max(16))
                            .expect("alloc"),
                        card.alloc(((m * (n - split) * 4) as usize).max(16))
                            .expect("alloc"),
                    );
                    first.fill(0x5a).unwrap();
                    second.fill(0x5a).unwrap();
                    let c = decode_warps_launch_config(k, n, m, split, warps).unwrap();
                    kernel
                        .launch(
                            c.grid,
                            c.block,
                            0,
                            &[
                                Arg::Ptr(&w_codes),
                                Arg::Ptr(&w_scales),
                                Arg::Ptr(&x_codes),
                                Arg::Ptr(&x_scales),
                                Arg::Ptr(&first),
                                Arg::Ptr(&second),
                                Arg::U32(k),
                                Arg::U32(n),
                                Arg::U32(m),
                                Arg::U32(split),
                            ],
                            None,
                        )
                        .expect("launch");
                    card.synchronize().expect("sync");
                    let (a, b) = (
                        read(&first, (m * split * 4) as usize),
                        read(&second, (m * (n - split) * 4) as usize),
                    );
                    let (row, rest) = ((split * 4) as usize, ((n - split) * 4) as usize);
                    for t in 0..m as usize {
                        let whole = &want[t * (row + rest)..(t + 1) * (row + rest)];
                        assert!(
                            a[t * row..(t + 1) * row] == whole[..row]
                                && b[t * rest..(t + 1) * rest] == whole[row..],
                            "{what}: k {k} n {n} split {split} m {m} token {t}: not the grouped product's bits"
                        );
                    }
                }
            }
            eprintln!("decode {k} x {n} (split {split}): m = 1..8 the grouped product's bits");
        }
    }

    /// **Diagnostic**: a decode row's wide `Q8_0` product, `q8_gemm_s8_g1` against `q8_gemm_s8_decode` at several depths
    /// of its ring, over the Stream engine's shapes; the weights rotate over copies past the L2, so each launch reads
    /// its matrix from memory. Kernel time a launch from 400 queued launches.
    #[test]
    #[ignore = "runs on an NVIDIA card"]
    fn the_decode_product_times() {
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let target = crate::engine::target_of(&card).expect("a served card");
        let mut keep = Vec::new();
        let grouped =
            load_kernel(&card, q8_gemm_s8(target, 1).unwrap(), &mut keep).expect("grouped");
        let depths = [
            (4_u32, 1_u32),
            (8, 1),
            (16, 1),
            (8, 2),
            (16, 2),
            (8, 4),
            (12, 4),
            (16, 4),
        ];
        let rings: Vec<_> = depths
            .iter()
            .map(|&(d, w)| {
                load_kernel(
                    &card,
                    q8_gemm_s8_build(target, 1, Form::Decode(d, w), Scales::F32).unwrap(),
                    &mut keep,
                )
                .expect("ring")
            })
            .collect();
        let mut seed = 0x0dec_0de5_7a7e_0002_u64;
        for (k, n) in [
            (2048_u32, 12_288_u32),
            (2048, 8192),
            (2048, 4096),
            (4096, 2048),
            (2048, 248_320),
        ] {
            let bytes = u64::from(k) * u64::from(n) * 36 / 32;
            let copies = (256u64 << 20).div_ceil(bytes).clamp(1, 32);
            let mats: Vec<_> = (0..copies)
                .map(|_| decode_matrix(&card, &mut seed, k, n))
                .collect();
            let xc = card.alloc(k as usize).unwrap();
            xc.fill(3).unwrap();
            let xs = card.alloc((k / 32 * 4) as usize).unwrap();
            xs.fill(0).unwrap();
            let out = card.alloc((n * 4) as usize).unwrap();
            let time = |f: &dyn Fn(usize)| {
                for i in 0..20 {
                    f(i % copies as usize);
                }
                card.synchronize().unwrap();
                let start = std::time::Instant::now();
                for i in 0..400 {
                    f(i % copies as usize);
                }
                card.synchronize().unwrap();
                start.elapsed().as_secs_f64() * 1e6 / 400.0
            };
            let plain = time(&|i| {
                let c = gemm_launch_config(k, n, 1, 1).unwrap();
                grouped
                    .launch(
                        c.grid,
                        c.block,
                        0,
                        &[
                            Arg::Ptr(&mats[i].0),
                            Arg::Ptr(&mats[i].1),
                            Arg::Ptr(&xc),
                            Arg::Ptr(&xs),
                            Arg::Ptr(&out),
                            Arg::U32(k),
                            Arg::U32(n),
                            Arg::U32(1),
                        ],
                        None,
                    )
                    .unwrap();
            });
            let mut line = format!("diagnostic: {k} x {n} one row: g1 {plain:.1} us");
            let mut best = plain;
            for (&(d, w), ring) in depths.iter().zip(&rings) {
                let us = time(&|i| {
                    let c = decode_warps_launch_config(k, n, 1, n, w).unwrap();
                    ring.launch(
                        c.grid,
                        c.block,
                        0,
                        &[
                            Arg::Ptr(&mats[i].0),
                            Arg::Ptr(&mats[i].1),
                            Arg::Ptr(&xc),
                            Arg::Ptr(&xs),
                            Arg::Ptr(&out),
                            Arg::Ptr(&out),
                            Arg::U32(k),
                            Arg::U32(n),
                            Arg::U32(1),
                            Arg::U32(n),
                        ],
                        None,
                    )
                    .unwrap();
                });
                line += &format!(", d{d}w{w} {us:.1}");
                best = best.min(us);
            }
            eprintln!("{line} ({:.0} GB/s at the best)", bytes as f64 / 1e3 / best);
        }
    }

    /// A matrix of `n` rows of `k` with the file's `f16` scales: tile-major codes, the scales as halves and widened to
    /// `f32` (exact), over the binades of a `Q8_0` file's scales, with zeros and subnormals among them.
    struct HalfMatrix {
        codes: crate::driver::DeviceBuffer,
        halves: crate::driver::DeviceBuffer,
        widened: crate::driver::DeviceBuffer,
    }

    fn half_matrix(
        card: &std::sync::Arc<crate::driver::Card>,
        seed: &mut u64,
        k: u32,
        n: u32,
    ) -> HalfMatrix {
        let up = |bytes: &[u8]| {
            let b = card.alloc(bytes.len().max(16)).expect("alloc");
            b.write(bytes).expect("write");
            b
        };
        let codes: Vec<u8> = (0..(k * n / 8) as usize)
            .flat_map(|_| noise(seed).to_le_bytes())
            .collect();
        let halves: Vec<u16> = (0..n * k / 32)
            .map(|_| {
                let r = noise(seed);
                let sign = ((r >> 20) & 1) as u16 * 0x8000;
                match r % 23 {
                    // zeros and subnormals
                    0 => sign,
                    1 => sign | (r >> 30) as u16 & 0x03ff,
                    // exponents 2^-14 to 2^-1, any mantissa
                    _ => sign | ((1 + (r >> 8) % 14) as u16) << 10 | (r >> 40) as u16 & 0x03ff,
                }
            })
            .collect();
        let widened: Vec<u8> = halves
            .iter()
            .flat_map(|h| super::super::attention::f16_bits_to_f32(*h).to_le_bytes())
            .collect();
        let halves: Vec<u8> = halves.iter().flat_map(|h| h.to_le_bytes()).collect();
        HalfMatrix {
            codes: up(&q8_tile_major_repack(&codes, n as usize, k as usize)),
            halves: up(&halves),
            widened: up(&widened),
        }
    }

    /// **The Stream engine's `f16`-scale products answer the `f32`-scale products' bits over the widened scales**: the
    /// decode product (both outputs of a split) and the sliced product (its planes) at every decode row count, 1 to 8,
    /// and the tiled sliced product (four stages, the Stream engine's slices) at prompt passes of 9, 64 and 129 rows,
    /// over the Stream engine's `Q8_0` shapes (the GDN's `[q k v | z]`, its `z`, the residual's `down_inject`, the
    /// indexer and mixer products, the vocabulary head), the scales over a file's binades with zeros and subnormals.
    ///
    /// **Mutation caught:** a half scale read at an `f32` scale's stride or offset, a ring's half scale widened from
    /// another step, a tiled stage's weight slot or activation slot copied at the other width.
    #[test]
    #[ignore = "runs on an NVIDIA card"]
    fn the_half_scale_products_answer_the_f32_scale_products_bits() {
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let target = crate::engine::target_of(&card).expect("a served card");
        let mut keep = Vec::new();
        let mut load = |kernel| load_kernel(&card, kernel, &mut keep).expect("load");
        let decode = [
            load(q8_gemm_s8_decode(target).unwrap()),
            load(q8_gemm_s8_decode_f16_scales(target).unwrap()),
        ];
        let sliced = [
            load(q8_gemm_s8_sliced(target, 1).unwrap()),
            load(q8_gemm_s8_sliced_f16_scales(target, 1).unwrap()),
        ];
        let tiled = [
            load(q8_gemm_s8_tiled_sliced(target, 4).unwrap()),
            load(q8_gemm_s8_tiled_sliced_f16_scales(target, 4).unwrap()),
        ];
        let up = |bytes: &[u8]| {
            let b = card.alloc(bytes.len().max(16)).expect("alloc");
            b.write(bytes).expect("write");
            b
        };
        let read = |b: &crate::driver::DeviceBuffer, len: usize| {
            let mut bytes = vec![0_u8; len];
            b.read(&mut bytes).expect("read");
            bytes
        };
        let mut seed = 0x0f16_5ca1_e500_0001_u64;
        for (k, n, split) in [
            (2048_u32, 12_288_u32, 8192_u32),
            (2048, 4096, 4096),
            (8192, 272, 272),
            (2048, 1024, 1024),
            (2048, 512, 512),
            (4096, 128, 128),
            (512, 2048, 1024),
            (2048, 248_320, 248_320),
        ] {
            let w = half_matrix(&card, &mut seed, k, n);
            let slices = super::super::k_slices::k_slices(target, k, n);
            // a product the rule does not cut is held cut in two as well: the sliced kernel's planes at a slice's offset
            let cut = if slices > 1 { slices } else { 2 };
            for m in (1..=DECODE_MOST_TOKENS).chain([9, 64, 129]) {
                let x_codes: Vec<u8> = (0..m * k).map(|_| noise(&mut seed) as u8).collect();
                let x_scales: Vec<u8> = (0..m * k / 32)
                    .flat_map(|_| ((noise(&mut seed) % 1000) as f32 * 1e-3).to_le_bytes())
                    .collect();
                let (x_codes, x_scales) = (up(&x_codes), up(&x_scales));
                let run = |kernel: &crate::driver::Function,
                           scales: &crate::driver::DeviceBuffer,
                           c: LaunchConfig,
                           outs: usize,
                           tail: &[Arg<'_>]| {
                    let first = card.alloc(outs.max(16)).expect("alloc");
                    first.fill(0x5a).unwrap();
                    let mut args = vec![
                        Arg::Ptr(&w.codes),
                        Arg::Ptr(scales),
                        Arg::Ptr(&x_codes),
                        Arg::Ptr(&x_scales),
                        Arg::Ptr(&first),
                    ];
                    args.extend_from_slice(tail);
                    kernel
                        .launch(c.grid, c.block, c.dynamic_shared_bytes, &args, None)
                        .expect("launch");
                    card.synchronize().expect("sync");
                    read(&first, outs)
                };
                let both = |kernels: &[crate::driver::Function; 2],
                            c: LaunchConfig,
                            outs: usize,
                            tail: &[Arg<'_>]| {
                    [
                        run(&kernels[0], &w.widened, c, outs, tail),
                        run(&kernels[1], &w.halves, c, outs, tail),
                    ]
                };
                let bytes = (m * n * 4) as usize;
                if m <= DECODE_MOST_TOKENS {
                    // the decode product: its second output after `out`, then `k, n, m, split`; both outputs read
                    let second = card
                        .alloc(((m * (n - split) * 4) as usize).max(16))
                        .expect("alloc");
                    let mut seconds = Vec::new();
                    let c = decode_launch_config(k, n, m, split).unwrap();
                    let tail = [
                        Arg::Ptr(&second),
                        Arg::U32(k),
                        Arg::U32(n),
                        Arg::U32(m),
                        Arg::U32(split),
                    ];
                    let mut got = Vec::new();
                    for (kernel, scales) in decode.iter().zip([&w.widened, &w.halves]) {
                        second.fill(0x5a).unwrap();
                        got.push(run(kernel, scales, c, (m * split * 4) as usize, &tail));
                        seconds.push(read(&second, (m * (n - split) * 4) as usize));
                    }
                    assert!(
                        got[0] == got[1] && seconds[0] == seconds[1],
                        "decode: k {k} n {n} split {split} m {m}: the half scales' bits differ"
                    );
                    let c = sliced_launch_config(k, n, m, 1, cut).unwrap();
                    let [a, b] = both(
                        &sliced,
                        c,
                        bytes * cut as usize,
                        &[Arg::U32(k), Arg::U32(n), Arg::U32(m)],
                    );
                    assert!(
                        a == b,
                        "sliced: k {k} n {n} m {m} ({cut} slices): the half scales' bits differ"
                    );
                } else {
                    let c = tiled_stages_launch_config(k, n, m, 4).unwrap();
                    let [a, b] = both(
                        &tiled,
                        c,
                        bytes,
                        &[
                            Arg::U32(k),
                            Arg::U32(n),
                            Arg::U32(m),
                            Arg::U32(k / 64 / slices),
                        ],
                    );
                    assert!(
                        a == b,
                        "tiled: k {k} n {n} m {m} ({slices} slices): the half scales' bits differ"
                    );
                }
            }
            eprintln!(
                "half scales {k} x {n} (split {split}, {slices} slices): m = 1..8, 9, 64, 129 the f32 scales' bits"
            );
        }
    }

    /// **Diagnostic**: a decode row's wide `Q8_0` product over `f32` scales (`q8_gemm_s8_decode`) and over the file's
    /// `f16` scales (`q8_gemm_s8_decode_f16_scales`), on the vocabulary head and the GDN's `[q k v | z]`; the weights
    /// rotate over copies past the L2. Kernel time a launch from 400 queued launches, alternated twice.
    #[test]
    #[ignore = "runs on an NVIDIA card"]
    fn the_half_scale_decode_product_times() {
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let target = crate::engine::target_of(&card).expect("a served card");
        let mut keep = Vec::new();
        let kernels = [
            load_kernel(&card, q8_gemm_s8_decode(target).unwrap(), &mut keep).expect("f32"),
            load_kernel(
                &card,
                q8_gemm_s8_decode_f16_scales(target).unwrap(),
                &mut keep,
            )
            .expect("f16"),
        ];
        let mut seed = 0x0f16_5ca1_e500_0002_u64;
        for (k, n) in [(2048_u32, 248_320_u32), (2048, 12_288)] {
            let copies = (256u64 << 20)
                .div_ceil(u64::from(k) * u64::from(n) * 34 / 32)
                .clamp(1, 32);
            let mats: Vec<_> = (0..copies)
                .map(|_| half_matrix(&card, &mut seed, k, n))
                .collect();
            let xc = card.alloc(k as usize).unwrap();
            xc.fill(3).unwrap();
            let xs = card.alloc((k / 32 * 4) as usize).unwrap();
            xs.fill(0).unwrap();
            let out = card.alloc((n * 4) as usize).unwrap();
            let time = |kernel: &crate::driver::Function, half: bool| {
                let launch = |i: usize| {
                    let c = decode_launch_config(k, n, 1, n).unwrap();
                    let scales = if half {
                        &mats[i].halves
                    } else {
                        &mats[i].widened
                    };
                    kernel
                        .launch(
                            c.grid,
                            c.block,
                            0,
                            &[
                                Arg::Ptr(&mats[i].codes),
                                Arg::Ptr(scales),
                                Arg::Ptr(&xc),
                                Arg::Ptr(&xs),
                                Arg::Ptr(&out),
                                Arg::Ptr(&out),
                                Arg::U32(k),
                                Arg::U32(n),
                                Arg::U32(1),
                                Arg::U32(n),
                            ],
                            None,
                        )
                        .unwrap();
                };
                for i in 0..20 {
                    launch(i % copies as usize);
                }
                card.synchronize().unwrap();
                let start = std::time::Instant::now();
                for i in 0..400 {
                    launch(i % copies as usize);
                }
                card.synchronize().unwrap();
                start.elapsed().as_secs_f64() * 1e6 / 400.0
            };
            let mut line = format!("diagnostic: {k} x {n} one row:");
            for round in 0..2 {
                let (wide, half) = (time(&kernels[0], false), time(&kernels[1], true));
                let gb = |us: f64, block: u64| {
                    (u64::from(k) * u64::from(n) * block / 32) as f64 / 1e3 / us
                };
                line += &format!(
                    " [{round}] f32 scales {wide:.1} us ({:.0} GB/s), f16 scales {half:.1} us ({:.0} GB/s);",
                    gb(wide, 36),
                    gb(half, 34)
                );
            }
            eprintln!("{line}");
        }
    }

    /// The stages of [`q8_gemm_s8_tiled`]'s ring.
    const TILED_STAGES_OF_PLAIN: u32 = crate::emitter::kernels::mxfp4_gemm::TILED_STAGES;
}
