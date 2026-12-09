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
    q8_gemm_s8_build(target, groups, false)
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
    q8_gemm_s8_build(target, groups, true)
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

fn q8_gemm_s8_build(target: Target, groups: u32, sliced: bool) -> Result<PtxKernel, EmitError> {
    if !(1..=8).contains(&groups) {
        return Err(EmitError::BadOperand("groups must be 1..=8"));
    }
    let name = if sliced {
        format!("q8_gemm_s8_sliced_g{groups}")
    } else {
        format!("q8_gemm_s8_g{groups}")
    };
    let mut k = KernelBuilder::new(target, &name)?;
    k.exact_block([32, 1, 1])?;
    for name in ["w_codes", "w_scale", "x_codes", "x_scale", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m"] {
        k.param(name, ArgKind::U32)?;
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
    // weight scales of the two rows at the step (`f32`: four bytes a block)
    let (sw0, sw1, row_scale_bytes) = (rd(&mut k), rd(&mut k), r(&mut k));
    k.line(format!("shl.b32 {row_scale_bytes}, {steps}, 2;"));
    k.line(format!(
        "mad.wide.u32 {sw0}, {row0}, {row_scale_bytes}, {w_scale};"
    ));
    k.line(format!(
        "mad.wide.u32 {sw1}, {row1}, {row_scale_bytes}, {w_scale};"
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
        k.line(format!("mul.wide.u32 {wide}, {at}, 4;"));
        k.line(format!("add.u64 {sw0}, {sw0}, {wide};"));
        k.line(format!("add.u64 {sw1}, {sw1}, {wide};"));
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
    let batch = (q8_narrow_loads(target) / groups).max(1);
    let operands: Vec<Step> = (0..batch)
        .map(|_| Step {
            a: [r(&mut k), r(&mut k), r(&mut k), r(&mut k)],
            ws: [f(&mut k), f(&mut k)],
            b: (0..groups).map(|_| [r(&mut k), r(&mut k)]).collect(),
            xv: (0..groups).map(|_| [f(&mut k), f(&mut k)]).collect(),
        })
        .collect();
    let d = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
    let (p00, p01, p10, p11, fd) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k), f(&mut k));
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
            "ld.global.nc.f32 {}, [{sw0}+{}];",
            step.ws[0],
            4 * at
        ));
        k.line(format!(
            "ld.global.nc.f32 {}, [{sw1}+{}];",
            step.ws[1],
            4 * at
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
        for ((state, bb), xv) in group_state.iter().zip(&step.b).zip(&step.xv) {
            k.mma_s8_m16n8k32_to(d, step.a, *bb, zero)?;
            // the four products' scales: c0 (row g, token 2t), c1 (row g, token 2t+1), c2, c3 (row g + 8)
            k.line(format!("mul.rn.f32 {p00}, {}, {};", step.ws[0], xv[0]));
            k.line(format!("mul.rn.f32 {p01}, {}, {};", step.ws[0], xv[1]));
            k.line(format!("mul.rn.f32 {p10}, {}, {};", step.ws[1], xv[0]));
            k.line(format!("mul.rn.f32 {p11}, {}, {};", step.ws[1], xv[1]));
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
        k.line(format!("add.u64 {sw0}, {sw0}, {};", 4 * by));
        k.line(format!("add.u64 {sw1}, {sw1}, {};", 4 * by));
        for state in &group_state {
            k.line(format!("add.u64 {}, {}, {};", state.xp, state.xp, 32 * by));
            k.line(format!("add.u64 {}, {}, {};", state.xs0, state.xs0, 4 * by));
            k.line(format!("add.u64 {}, {}, {};", state.xs1, state.xs1, 4 * by));
        }
        k.line(format!("sub.u32 {steps}, {steps}, {by};"));
    };
    let again = p(&mut k);
    if batch > 1 {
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
/// [`FP8_WIDE_TOKENS`] tokens (each warp's sixteen rows by every token of the block), so each weight tile is read
/// once for 128 tokens instead of 64. Every output element is the same chain of `mma` over the row's steps in
/// ascending order and the same `(xs * ws) * acc`: the same bits. Launch: [`fp8_wide_launch_config`].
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
    )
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
) -> Result<PtxKernel, EmitError> {
    let fp8 = product == Product::Fp8;
    if sliced && fp8 {
        return Err(EmitError::BadOperand("the FP8 product is not sliced"));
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
    k.line(format!(
        "mad.wide.u32 {gs}, {sc_src_row}, {scales_k}, {sc_base};"
    ));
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
        if !fp8 {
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
        if !fp8 {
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

    /// The stages of [`q8_gemm_s8_tiled`]'s ring.
    const TILED_STAGES_OF_PLAIN: u32 = crate::emitter::kernels::mxfp4_gemm::TILED_STAGES;
}
