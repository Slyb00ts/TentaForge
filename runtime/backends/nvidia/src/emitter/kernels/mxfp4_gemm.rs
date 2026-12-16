// =============================================================================
// File: mxfp4_gemm.rs
// Description: The W4A4 MXFP4 matrix product (the Quark Qwen 3.8 profile): weights and activations are
//              E2M1 codes under one E8M0 scale per 32 elements, multiplied by the block-scaled FP4
//              `mma` with f32 accumulation. First version, correctness before speed: one warp a
//              16-weight-row x 8-token tile, operands straight from global memory.
// Example: mxfp4_w4a4_gemm(Target::Sm121a)?
// =============================================================================

//! **Resident layout** (this backend's own; the loader splits a GGUF `MXFP4` block into two arrays):
//! a row of `K` elements is `K / 2` data bytes — per 32-element block the sixteen code bytes in ggml's
//! order, element `j` in the low nibble of byte `j` and element `j + 16` in the high nibble — and
//! `K / 32` scale bytes (E8M0), the two arrays separate so that every load is aligned.
//!
//! The `mma` pairs slot `s` of A with slot `s` of B; which element a slot holds does not matter
//! as long as both operands use the same assignment, and the block's 32 slots share one scale. So a
//! lane's 32-bit register is simply four consecutive code bytes of the block (eight nibbles, in byte
//! order low then high), with no shuffling.
//!
//! Operand roles: A is the weights (16 rows a tile), B the activations (8 tokens a tile), so a decode
//! step of up to eight tokens is one `mma` wide; the output is `out[token][row]`, f32.
//!
//! Launch: block `(32, 1, 1)` (the descriptor's `exact_block`), grid `(N / 16, ceil(M / 8), 1)`; `N` a
//! multiple of 16, `K` a multiple of 64 and at least 64, `M >= 1`, `M * N <= 2^32` (the output index is 32-bit);
//! [`launch_config`] refuses every other shape, and the kernel itself returns at once for `M = 0` or `K < 64`.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Builds `mxfp4_w4a4_gemm` for `target`.
///
/// # Errors
/// [`EmitError::UnsupportedOnTarget`] for a target without block-scaled FP4.
pub fn mxfp4_w4a4_gemm(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "mxfp4_w4a4_gemm")?;
    k.exact_block([32, 1, 1])?;
    for name in ["w_data", "w_scale", "x_data", "x_scale", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (w_data, w_scale) = (k.ld_param("w_data")?, k.ld_param("w_scale")?);
    let (x_data, x_scale, out) = (
        k.ld_param("x_data")?,
        k.ld_param("x_scale")?,
        k.ld_param("out")?,
    );
    let (kk, n, m) = (k.ld_param("k")?, k.ld_param("n")?, k.ld_param("m")?);

    // Defence in depth for what `launch_config` already refuses: no tokens, and fewer than 64 elements a
    // row (the loop below runs at least once).
    let empty = k.reg(RegClass::Pred);
    k.line(format!("setp.eq.u32 {empty}, {m}, 0;"));
    k.line(format!("@{empty} ret;"));
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let (tid, g, t, bx, by) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (row0, row1, tok, tokc, half_k, scales_k, steps) = (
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
    k.line(format!("mad.lo.u32 {row0}, {bx}, 16, {g};"));
    k.line(format!("add.u32 {row1}, {row0}, 8;"));
    k.line(format!("mad.lo.u32 {tok}, {by}, 8, {g};"));
    // Out-of-range tokens read the last real token's bytes (kept finite) and are zeroed below.
    let one_less = r(&mut k);
    k.line(format!("sub.u32 {one_less}, {m}, 1;"));
    k.line(format!("min.u32 {tokc}, {tok}, {one_less};"));
    k.line(format!("shr.u32 {half_k}, {kk}, 1;"));
    k.line(format!("shr.u32 {scales_k}, {kk}, 5;"));
    k.line(format!("shr.u32 {steps}, {kk}, 6;"));
    k.line(format!("setp.eq.u32 {empty}, {steps}, 0;"));
    k.line(format!("@{empty} ret;"));

    let (valid, lane0, lane1, again) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
    );
    k.line(format!("setp.lt.u32 {valid}, {tok}, {m};"));
    k.line(format!("setp.eq.u32 {lane0}, {t}, 0;"));
    k.line(format!("setp.eq.u32 {lane1}, {t}, 1;"));

    // Pointers: data rows at + 4t bytes, scales at the row start.
    let t4 = rd(&mut k);
    k.line(format!("mul.wide.u32 {t4}, {t}, 4;"));
    let (wp0, wp1, xp) = (rd(&mut k), rd(&mut k), rd(&mut k));
    for (dst, row, base) in [(wp0, row0, w_data), (wp1, row1, w_data), (xp, tokc, x_data)] {
        k.line(format!("mad.wide.u32 {dst}, {row}, {half_k}, {base};"));
        k.line(format!("add.u64 {dst}, {dst}, {t4};"));
    }
    let (sp0, sp1, sx) = (rd(&mut k), rd(&mut k), rd(&mut k));
    for (dst, row, base) in [
        (sp0, row0, w_scale),
        (sp1, row1, w_scale),
        (sx, tokc, x_scale),
    ] {
        k.line(format!("mad.wide.u32 {dst}, {row}, {scales_k}, {base};"));
    }

    let a = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
    let b = [r(&mut k), r(&mut k)];
    let (sa, sb, tmp) = (r(&mut k), r(&mut k), r(&mut k));
    let h = k.reg(RegClass::B16);
    let sel = k.reg(RegClass::B16);
    let c = [
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
    ];
    k.line(format!("mov.b16 {sel}, 0;"));
    for reg in c {
        k.line(format!("mov.b32 {reg}, 0f00000000;"));
    }
    k.label("LOOP")?;
    k.line(format!("ld.global.u32 {}, [{wp0}];", a[0]));
    k.line(format!("ld.global.u32 {}, [{wp1}];", a[1]));
    k.line(format!("ld.global.u32 {}, [{wp0}+16];", a[2]));
    k.line(format!("ld.global.u32 {}, [{wp1}+16];", a[3]));
    k.line(format!("ld.global.u32 {}, [{xp}];", b[0]));
    k.line(format!("ld.global.u32 {}, [{xp}+16];", b[1]));
    k.line(format!("@!{valid} mov.b32 {}, 0;", b[0]));
    k.line(format!("@!{valid} mov.b32 {}, 0;", b[1]));
    // Scales: lane 4g supplies row g and column g, lane 4g+1 row g+8; the rest are ignored.
    k.line(format!("mov.b32 {sa}, 0x7f7f7f7f;"));
    k.line(format!("mov.b32 {sb}, 0x7f7f7f7f;"));
    for (pred, ptr, dst) in [(lane0, sp0, sa), (lane1, sp1, sa), (lane0, sx, sb)] {
        k.line(format!("@{pred} ld.global.u16 {h}, [{ptr}];"));
        k.line(format!("@{pred} cvt.u32.u16 {dst}, {h};"));
    }
    k.mma_mxfp4_m16n8k64(c, a, b, sa, sb, sel)?;
    for ptr in [wp0, wp1, xp] {
        k.line(format!("add.u64 {ptr}, {ptr}, 32;"));
    }
    for ptr in [sp0, sp1, sx] {
        k.line(format!("add.u64 {ptr}, {ptr}, 2;"));
    }
    k.line(format!("sub.u32 {steps}, {steps}, 1;"));
    k.line(format!("setp.ne.u32 {again}, {steps}, 0;"));
    k.line(format!("@{again} bra LOOP;"));

    // out[token][row] = c: c0,c1 row g, tokens 2t, 2t+1; c2,c3 row g+8.
    let (tok0, tok1, idx, ok0, ok1) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
    );
    let addr = rd(&mut k);
    k.line(format!("add.u32 {tmp}, {t}, {t};"));
    k.line(format!("mad.lo.u32 {tok0}, {by}, 8, {tmp};"));
    k.line(format!("add.u32 {tok1}, {tok0}, 1;"));
    k.line(format!("setp.lt.u32 {ok0}, {tok0}, {m};"));
    k.line(format!("setp.lt.u32 {ok1}, {tok1}, {m};"));
    for (value, token, row, ok) in [
        (c[0], tok0, row0, ok0),
        (c[1], tok1, row0, ok1),
        (c[2], tok0, row1, ok0),
        (c[3], tok1, row1, ok1),
    ] {
        k.line(format!("mad.lo.u32 {idx}, {token}, {n}, {row};"));
        k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
        k.line(format!("@{ok} st.global.f32 [{addr}], {value};"));
    }
    k.line("ret;");
    k.finish()
}

/// Builds `mxfp4_w4a4_gemm_deep<unroll>`: `mxfp4_w4a4_gemm` with `unroll` k-steps of 64 in flight a trip (all their loads
/// before their `mma`s), so a warp pays the memory latency once per `unroll` steps instead of once per step: the decode
/// product. Same launch, same bits; `K / 64` must be a multiple of `unroll` ([`launch_config_deep`]).
///
/// # Errors
/// [`EmitError::UnsupportedOnTarget`] for a target without block-scaled FP4, or [`EmitError::BadOperand`] for `unroll`
/// outside 2..=16.
pub fn mxfp4_w4a4_gemm_deep(target: Target, unroll: u32) -> Result<PtxKernel, EmitError> {
    if !(2..=16).contains(&unroll) {
        return Err(EmitError::BadOperand("unroll must be 2..=16"));
    }
    let mut k = KernelBuilder::new(target, &format!("mxfp4_w4a4_gemm_deep{unroll}"))?;
    k.exact_block([32, 1, 1])?;
    for name in ["w_data", "w_scale", "x_data", "x_scale", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (w_data, w_scale) = (k.ld_param("w_data")?, k.ld_param("w_scale")?);
    let (x_data, x_scale, out) = (
        k.ld_param("x_data")?,
        k.ld_param("x_scale")?,
        k.ld_param("out")?,
    );
    let (kk, n, m) = (k.ld_param("k")?, k.ld_param("n")?, k.ld_param("m")?);

    // Defence in depth for what `launch_config` already refuses: no tokens, and fewer than 64 elements a
    // row (the loop below runs at least once).
    let empty = k.reg(RegClass::Pred);
    k.line(format!("setp.eq.u32 {empty}, {m}, 0;"));
    k.line(format!("@{empty} ret;"));
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let (tid, g, t, bx, by) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (row0, row1, tok, tokc, half_k, scales_k, steps) = (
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
    k.line(format!("mad.lo.u32 {row0}, {bx}, 16, {g};"));
    k.line(format!("add.u32 {row1}, {row0}, 8;"));
    k.line(format!("mad.lo.u32 {tok}, {by}, 8, {g};"));
    // Out-of-range tokens read the last real token's bytes (kept finite) and are zeroed below.
    let one_less = r(&mut k);
    k.line(format!("sub.u32 {one_less}, {m}, 1;"));
    k.line(format!("min.u32 {tokc}, {tok}, {one_less};"));
    k.line(format!("shr.u32 {half_k}, {kk}, 1;"));
    k.line(format!("shr.u32 {scales_k}, {kk}, 5;"));
    k.line(format!("shr.u32 {steps}, {kk}, 6;"));
    k.line(format!("div.u32 {steps}, {steps}, {unroll};"));
    k.line(format!("setp.eq.u32 {empty}, {steps}, 0;"));
    k.line(format!("@{empty} ret;"));

    let (valid, lane0, lane1, again) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
    );
    k.line(format!("setp.lt.u32 {valid}, {tok}, {m};"));
    k.line(format!("setp.eq.u32 {lane0}, {t}, 0;"));
    k.line(format!("setp.eq.u32 {lane1}, {t}, 1;"));

    // Pointers: data rows at + 4t bytes, scales at the row start.
    let t4 = rd(&mut k);
    k.line(format!("mul.wide.u32 {t4}, {t}, 4;"));
    let (wp0, wp1, xp) = (rd(&mut k), rd(&mut k), rd(&mut k));
    for (dst, row, base) in [(wp0, row0, w_data), (wp1, row1, w_data), (xp, tokc, x_data)] {
        k.line(format!("mad.wide.u32 {dst}, {row}, {half_k}, {base};"));
        k.line(format!("add.u64 {dst}, {dst}, {t4};"));
    }
    let (sp0, sp1, sx) = (rd(&mut k), rd(&mut k), rd(&mut k));
    for (dst, row, base) in [
        (sp0, row0, w_scale),
        (sp1, row1, w_scale),
        (sx, tokc, x_scale),
    ] {
        k.line(format!("mad.wide.u32 {dst}, {row}, {scales_k}, {base};"));
    }

    let tmp = r(&mut k);
    let h = k.reg(RegClass::B16);
    let sel = k.reg(RegClass::B16);
    let c = [
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
    ];
    k.line(format!("mov.b16 {sel}, 0;"));
    for reg in c {
        k.line(format!("mov.b32 {reg}, 0f00000000;"));
    }
    // `unroll` k-steps of 64 a trip: every load first, then the block-scaled mma in ascending k, so the one chain of
    // each accumulator is the one-step kernel's.
    struct Step {
        a: [crate::emitter::Reg; 4],
        b: [crate::emitter::Reg; 2],
        sa: crate::emitter::Reg,
        sb: crate::emitter::Reg,
    }
    let stages: Vec<Step> = (0..unroll)
        .map(|_| Step {
            a: [r(&mut k), r(&mut k), r(&mut k), r(&mut k)],
            b: [r(&mut k), r(&mut k)],
            sa: r(&mut k),
            sb: r(&mut k),
        })
        .collect();
    k.label("LOOP")?;
    for (u, st) in stages.iter().enumerate() {
        let (data, scale) = (32 * u, 2 * u);
        k.line(format!("ld.global.u32 {}, [{wp0}+{data}];", st.a[0]));
        k.line(format!("ld.global.u32 {}, [{wp1}+{data}];", st.a[1]));
        k.line(format!("ld.global.u32 {}, [{wp0}+{}];", st.a[2], data + 16));
        k.line(format!("ld.global.u32 {}, [{wp1}+{}];", st.a[3], data + 16));
        k.line(format!("ld.global.u32 {}, [{xp}+{data}];", st.b[0]));
        k.line(format!("ld.global.u32 {}, [{xp}+{}];", st.b[1], data + 16));
        k.line(format!("@!{valid} mov.b32 {}, 0;", st.b[0]));
        k.line(format!("@!{valid} mov.b32 {}, 0;", st.b[1]));
        k.line(format!("mov.b32 {}, 0x7f7f7f7f;", st.sa));
        k.line(format!("mov.b32 {}, 0x7f7f7f7f;", st.sb));
        for (pred, ptr, dst) in [(lane0, sp0, st.sa), (lane1, sp1, st.sa), (lane0, sx, st.sb)] {
            k.line(format!("@{pred} ld.global.u16 {h}, [{ptr}+{scale}];"));
            k.line(format!("@{pred} cvt.u32.u16 {dst}, {h};"));
        }
    }
    for st in &stages {
        k.mma_mxfp4_m16n8k64(c, st.a, st.b, st.sa, st.sb, sel)?;
    }
    for ptr in [wp0, wp1, xp] {
        k.line(format!("add.u64 {ptr}, {ptr}, {};", 32 * unroll));
    }
    for ptr in [sp0, sp1, sx] {
        k.line(format!("add.u64 {ptr}, {ptr}, {};", 2 * unroll));
    }
    k.line(format!("sub.u32 {steps}, {steps}, 1;"));
    k.line(format!("setp.ne.u32 {again}, {steps}, 0;"));
    k.line(format!("@{again} bra LOOP;"));

    // out[token][row] = c: c0,c1 row g, tokens 2t, 2t+1; c2,c3 row g+8.
    let (tok0, tok1, idx, ok0, ok1) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
    );
    let addr = rd(&mut k);
    k.line(format!("add.u32 {tmp}, {t}, {t};"));
    k.line(format!("mad.lo.u32 {tok0}, {by}, 8, {tmp};"));
    k.line(format!("add.u32 {tok1}, {tok0}, 1;"));
    k.line(format!("setp.lt.u32 {ok0}, {tok0}, {m};"));
    k.line(format!("setp.lt.u32 {ok1}, {tok1}, {m};"));
    for (value, token, row, ok) in [
        (c[0], tok0, row0, ok0),
        (c[1], tok1, row0, ok1),
        (c[2], tok0, row1, ok0),
        (c[3], tok1, row1, ok1),
    ] {
        k.line(format!("mad.lo.u32 {idx}, {token}, {n}, {row};"));
        k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
        k.line(format!("@{ok} st.global.f32 [{addr}], {value};"));
    }
    k.line("ret;");
    k.finish()
}

/// Builds `mxfp4_w4a4_gemm_tm<unroll>`: `mxfp4_w4a4_gemm_deep` over weights stored tile-major (16 rows x 64 elements
/// a tile of 512 bytes, in row-tile then k order, a lane's four fragment registers its 16 contiguous bytes), so a warp's
/// weight load is one 512-byte contiguous read. Same bits (the codes are the same, only their place differs).
///
/// # Errors
/// As [`mxfp4_w4a4_gemm_deep`].
fn emit_output_store(
    k: &mut KernelBuilder,
    bf16_out: bool,
    idx: Reg,
    addr: Reg,
    out: Reg,
    value: Reg,
    ok: Reg,
) {
    if bf16_out {
        let half = k.reg(RegClass::B16);
        k.line(format!("mad.wide.u32 {addr}, {idx}, 2, {out};"));
        k.line(format!("cvt.rn.bf16.f32 {half}, {value};"));
        k.line(format!("@{ok} st.global.b16 [{addr}], {half};"));
    } else {
        k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
        k.line(format!("@{ok} st.global.f32 [{addr}], {value};"));
    }
}

pub fn mxfp4_w4a4_gemm_tile_major(target: Target, unroll: u32) -> Result<PtxKernel, EmitError> {
    tile_major_decode(target, unroll, false, false)
}

/// Builds `nvfp4_w4a4_gemm_tm<unroll>`: the tile-major decode product over **NVFP4** operands (sixteen-element blocks
/// under E4M3 scales, `scale_vec::4X`): a row's scales are `k / 16` bytes, four to a 64-element step, and the finished
/// product is multiplied by the matrix's tensor scale (the extra `scale2` argument, `f32` bits). Same code layout
/// as the MXFP4 kernel's.
///
/// # Errors
/// As [`mxfp4_w4a4_gemm_tile_major`].
pub fn nvfp4_w4a4_gemm_tile_major(target: Target, unroll: u32) -> Result<PtxKernel, EmitError> {
    tile_major_decode(target, unroll, true, false)
}

/// [`nvfp4_w4a4_gemm_tile_major`] storing its finished `f32` outputs rounded to BF16 (`cvt.rn.bf16.f32`, 2 bytes an
/// output) in `out`.
///
/// # Errors
/// As [`nvfp4_w4a4_gemm_tile_major`].
pub fn nvfp4_w4a4_gemm_tile_major_bf16(
    target: Target,
    unroll: u32,
) -> Result<PtxKernel, EmitError> {
    tile_major_decode(target, unroll, true, true)
}

/// The decode tile: a group of `unroll` k-steps' loads, then their products in order. Past one step a group, two register
/// sets: group `i + 1`'s loads are in flight while group `i`'s products run (the same `mma` order, so the same bits at
/// every unroll). The products are memory-bound: at Gemma 4 31B's feed-forward shapes and eight rows, read cold from
/// 19.5 GB of copies on the GB10, the ring of twelve steps reads 217 to 221 GB/s where a group of four without the ring
/// read 205 to 209 (`tests/nvfp4_gemm_identity.rs`, `the_time_of_the_nvfp4_decode_tile`).
fn tile_major_decode(
    target: Target,
    unroll: u32,
    nv: bool,
    bf16_out: bool,
) -> Result<PtxKernel, EmitError> {
    let ring = unroll > 1;
    if !(1..=16).contains(&unroll) {
        return Err(EmitError::BadOperand("unroll must be 2..=16"));
    }
    if nv && unroll > 1 && unroll % 2 == 1 {
        // a trip starts on a block of two steps' scales ([`nvfp4_scale_tile_major_repack`])
        return Err(EmitError::BadOperand("an NVFP4 unroll is one or even"));
    }
    let name = if nv {
        "nvfp4_w4a4_gemm_tm"
    } else {
        "mxfp4_w4a4_gemm_tm"
    };
    let suffix = if bf16_out { "_bf16" } else { "" };
    let mut k = KernelBuilder::new(target, &format!("{name}{unroll}{suffix}"))?;
    k.exact_block([32, 1, 1])?;
    for name in ["w_data", "w_scale", "x_data", "x_scale", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    if nv {
        k.param("scale2", ArgKind::U32)?;
    }
    let (w_data, w_scale) = (k.ld_param("w_data")?, k.ld_param("w_scale")?);
    let (x_data, x_scale, out) = (
        k.ld_param("x_data")?,
        k.ld_param("x_scale")?,
        k.ld_param("out")?,
    );
    let (kk, n, m) = (k.ld_param("k")?, k.ld_param("n")?, k.ld_param("m")?);
    let tensor_scale = if nv {
        Some(k.ld_param("scale2")?)
    } else {
        None
    };
    // bytes of scales a 64-element step takes, and the shift from elements to scale bytes
    let (step_scales, scale_shift) = if nv { (4u32, 4u32) } else { (2, 5) };

    // Defence in depth for what `launch_config` already refuses: no tokens, and fewer than 64 elements a
    // row (the loop below runs at least once).
    let empty = k.reg(RegClass::Pred);
    k.line(format!("setp.eq.u32 {empty}, {m}, 0;"));
    k.line(format!("@{empty} ret;"));
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let (tid, g, t, bx, by) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (row0, row1, tok, tokc, half_k, scales_k, steps) = (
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
    k.line(format!("mad.lo.u32 {row0}, {bx}, 16, {g};"));
    k.line(format!("add.u32 {row1}, {row0}, 8;"));
    k.line(format!("mad.lo.u32 {tok}, {by}, 8, {g};"));
    // Out-of-range tokens read the last real token's bytes (kept finite) and are zeroed below.
    let one_less = r(&mut k);
    k.line(format!("sub.u32 {one_less}, {m}, 1;"));
    k.line(format!("min.u32 {tokc}, {tok}, {one_less};"));
    k.line(format!("shr.u32 {half_k}, {kk}, 1;"));
    k.line(format!("shr.u32 {scales_k}, {kk}, {scale_shift};"));
    k.line(format!("shr.u32 {steps}, {kk}, 6;"));
    k.line(format!("div.u32 {steps}, {steps}, {unroll};"));
    k.line(format!("setp.eq.u32 {empty}, {steps}, 0;"));
    k.line(format!("@{empty} ret;"));

    let (valid, lane0, lane1, again) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
    );
    k.line(format!("setp.lt.u32 {valid}, {tok}, {m};"));
    k.line(format!("setp.eq.u32 {lane0}, {t}, 0;"));
    k.line(format!("setp.eq.u32 {lane1}, {t}, 1;"));

    let tmp = r(&mut k);
    // Pointers: data rows at + 4t bytes, scales at the row start.
    let t4 = rd(&mut k);
    k.line(format!("mul.wide.u32 {t4}, {t}, 4;"));
    let (wp0, xp) = (rd(&mut k), rd(&mut k));
    k.line(format!("mad.wide.u32 {xp}, {tokc}, {half_k}, {x_data};"));
    k.line(format!("add.u64 {xp}, {xp}, {t4};"));
    // Tile-major weights: tile (16 rows x 64 elements) r * (K / 64) + step is 512 bytes, lane l's four registers
    // are its 16 bytes.
    let lane_off = rd(&mut k);
    k.line(format!("mul.wide.u32 {lane_off}, {tid}, 16;"));
    k.line(format!("mul.lo.u32 {tmp}, {bx}, {half_k};"));
    k.line(format!("mad.wide.u32 {wp0}, {tmp}, 16, {w_data};"));
    k.line(format!("add.u64 {wp0}, {wp0}, {lane_off};"));
    let (sp0, sp1, sx) = (rd(&mut k), rd(&mut k), rd(&mut k));
    // NVFP4 weight scales tile-major ([`nvfp4_scale_tile_major_repack`]): tile `bx` is `K` bytes, blocks of 128 bytes
    // of two steps, row `i` of the tile at `8 i` of a block and its second step's word at `+ 4`
    let (scale_base, scale_index, scale_wide) = if nv && !ring {
        (Some(rd(&mut k)), Some(r(&mut k)), Some(rd(&mut k)))
    } else {
        (None, None, None)
    };
    if nv {
        k.line(format!("mul.wide.u32 {sp0}, {bx}, {kk};"));
        k.line(format!("add.u64 {sp0}, {sp0}, {w_scale};"));
        k.line(format!("mul.lo.u32 {tmp}, {g}, 8;"));
        k.line(format!("cvt.u64.u32 {sp1}, {tmp};"));
        k.line(format!("add.u64 {sp0}, {sp0}, {sp1};"));
        k.line(format!("add.u64 {sp1}, {sp0}, 64;"));
        k.line(format!("mad.wide.u32 {sx}, {tokc}, {scales_k}, {x_scale};"));
        if let (Some(base), Some(index)) = (scale_base, scale_index) {
            k.line(format!("mov.b64 {base}, {sp0};"));
            k.line(format!("mov.u32 {index}, 0;"));
        }
    } else {
        for (dst, row, base) in [
            (sp0, row0, w_scale),
            (sp1, row1, w_scale),
            (sx, tokc, x_scale),
        ] {
            k.line(format!("mad.wide.u32 {dst}, {row}, {scales_k}, {base};"));
        }
    }
    // the weight scale word of step `u` of a trip, from the trip's pointer
    let weight_scale_at = |u: u32| -> u32 {
        if nv {
            u / 2 * 128 + u % 2 * 4
        } else {
            step_scales * u
        }
    };

    let h = k.reg(RegClass::B16);
    let sel = k.reg(RegClass::B16);
    let c = [
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
    ];
    k.line(format!("mov.b16 {sel}, 0;"));
    for reg in c {
        k.line(format!("mov.b32 {reg}, 0f00000000;"));
    }
    // `unroll` k-steps of 64 a trip: every load first, then the block-scaled mma in ascending k, so the one chain of
    // each accumulator is the one-step kernel's.
    struct Step {
        a: [crate::emitter::Reg; 4],
        b: [crate::emitter::Reg; 2],
        sa: crate::emitter::Reg,
        sb: crate::emitter::Reg,
    }
    let sets = if ring { 2 } else { 1 };
    let stages: Vec<Vec<Step>> = (0..sets)
        .map(|_| {
            (0..unroll)
                .map(|_| Step {
                    a: [r(&mut k), r(&mut k), r(&mut k), r(&mut k)],
                    b: [r(&mut k), r(&mut k)],
                    sa: r(&mut k),
                    sb: r(&mut k),
                })
                .collect()
        })
        .collect();
    let (more, more0, more1) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
    );
    // Issues a group's loads into `set` (under `more` where guarded) and moves the pointers on.
    let loads = |k: &mut KernelBuilder, set: &[Step], guarded: bool| {
        let pre = if guarded {
            format!("@{more} ")
        } else {
            String::new()
        };
        if guarded {
            k.line(format!("and.pred {more0}, {more}, {lane0};"));
            k.line(format!("and.pred {more1}, {more}, {lane1};"));
        }
        let (l0, l1) = if guarded {
            (more0, more1)
        } else {
            (lane0, lane1)
        };
        if let (Some(base), Some(index), Some(scale_wide)) = (scale_base, scale_index, scale_wide) {
            // one step a trip: step `index`'s word is block `index / 2`'s, at `4 (index % 2)`
            k.line(format!("shr.u32 {tmp}, {index}, 1;"));
            k.line(format!("mul.wide.u32 {scale_wide}, {tmp}, 128;"));
            k.line(format!("add.u64 {sp0}, {base}, {scale_wide};"));
            k.line(format!("and.b32 {tmp}, {index}, 1;"));
            k.line(format!("mul.wide.u32 {scale_wide}, {tmp}, 4;"));
            k.line(format!("add.u64 {sp0}, {sp0}, {scale_wide};"));
            k.line(format!("add.u64 {sp1}, {sp0}, 64;"));
            k.line(format!("add.u32 {index}, {index}, 1;"));
        }
        for (u, st) in set.iter().enumerate() {
            let (data, scale) = (32 * u, step_scales as usize * u);
            let weight_scale = weight_scale_at(u as u32);
            k.line(format!(
                "{pre}ld.global.nc.v4.u32 {{{},{},{},{}}}, [{wp0}+{}];",
                st.a[0],
                st.a[1],
                st.a[2],
                st.a[3],
                512 * u
            ));
            k.line(format!("{pre}ld.global.u32 {}, [{xp}+{data}];", st.b[0]));
            k.line(format!(
                "{pre}ld.global.u32 {}, [{xp}+{}];",
                st.b[1],
                data + 16
            ));
            k.line(format!("mov.b32 {}, 0x7f7f7f7f;", st.sa));
            k.line(format!("mov.b32 {}, 0x7f7f7f7f;", st.sb));
            for (pred, ptr, dst, at) in [
                (l0, sp0, st.sa, weight_scale as usize),
                (l1, sp1, st.sa, weight_scale as usize),
                (l0, sx, st.sb, scale),
            ] {
                if nv {
                    k.line(format!("@{pred} ld.global.u32 {dst}, [{ptr}+{at}];"));
                } else {
                    k.line(format!("@{pred} ld.global.u16 {h}, [{ptr}+{at}];"));
                    k.line(format!("@{pred} cvt.u32.u16 {dst}, {h};"));
                }
            }
        }
        k.line(format!("add.u64 {wp0}, {wp0}, {};", 512 * unroll));
        k.line(format!("add.u64 {xp}, {xp}, {};", 32 * unroll));
        if scale_base.is_none() {
            for ptr in [sp0, sp1] {
                k.line(format!(
                    "add.u64 {ptr}, {ptr}, {};",
                    weight_scale_at(unroll)
                ));
            }
        }
        k.line(format!("add.u64 {sx}, {sx}, {};", step_scales * unroll));
    };
    let compute = |k: &mut KernelBuilder, set: &[Step]| -> Result<(), EmitError> {
        for st in set {
            k.line(format!("@!{valid} mov.b32 {}, 0;", st.b[0]));
            k.line(format!("@!{valid} mov.b32 {}, 0;", st.b[1]));
        }
        for st in set {
            if nv {
                k.mma_nvfp4_m16n8k64(c, st.a, st.b, st.sa, st.sb, sel)?;
            } else {
                k.mma_mxfp4_m16n8k64(c, st.a, st.b, st.sa, st.sb, sel)?;
            }
        }
        Ok(())
    };
    if ring {
        // two register sets: group i + 1's loads are in flight while group i's products run, the same mma order
        loads(&mut k, &stages[0], false);
        k.label("LOOP")?;
        for j in 0..2 {
            k.line(format!("setp.gt.u32 {more}, {steps}, 1;"));
            loads(&mut k, &stages[1 - j], true);
            compute(&mut k, &stages[j])?;
            k.line(format!("sub.u32 {steps}, {steps}, 1;"));
            k.line(format!("setp.ne.u32 {again}, {steps}, 0;"));
            if j == 0 {
                k.line(format!("@!{again} bra DONE;"));
            } else {
                k.line(format!("@{again} bra LOOP;"));
            }
        }
        k.label("DONE")?;
    } else {
        k.label("LOOP")?;
        loads(&mut k, &stages[0], false);
        compute(&mut k, &stages[0])?;
        k.line(format!("sub.u32 {steps}, {steps}, 1;"));
        k.line(format!("setp.ne.u32 {again}, {steps}, 0;"));
        k.line(format!("@{again} bra LOOP;"));
    }

    // out[token][row] = c: c0,c1 row g, tokens 2t, 2t+1; c2,c3 row g+8.
    let (tok0, tok1, idx, ok0, ok1) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
    );
    let addr = rd(&mut k);
    if let Some(scale2) = tensor_scale {
        // the finished product times the matrix's tensor scale
        for reg in c {
            k.line(format!("mul.rn.f32 {reg}, {reg}, {scale2};"));
        }
    }
    k.line(format!("add.u32 {tmp}, {t}, {t};"));
    k.line(format!("mad.lo.u32 {tok0}, {by}, 8, {tmp};"));
    k.line(format!("add.u32 {tok1}, {tok0}, 1;"));
    k.line(format!("setp.lt.u32 {ok0}, {tok0}, {m};"));
    k.line(format!("setp.lt.u32 {ok1}, {tok1}, {m};"));
    for (value, token, row, ok) in [
        (c[0], tok0, row0, ok0),
        (c[1], tok1, row0, ok1),
        (c[2], tok0, row1, ok0),
        (c[3], tok1, row1, ok1),
    ] {
        k.line(format!("mad.lo.u32 {idx}, {token}, {n}, {row};"));
        emit_output_store(&mut k, bf16_out, idx, addr, out, value, ok);
    }
    k.line("ret;");
    k.finish()
}

/// **An NVFP4 matrix's E4M3 block scales tile-major**, the layout every NVFP4 reader takes (`[N, K / 16]` bytes as
/// released, `N` a multiple of 16, `K` of 128): tile `r` (rows `16 r .. 16 r + 15`) is `K` bytes, `K / 128` blocks of 128
/// bytes, block `p` holding at `8 i` row `16 r + i`'s eight scale bytes of elements `128 p .. 128 p + 127` (the words of
/// steps `2 p` and `2 p + 1`). A decode warp's scale words of a step are one 128-byte block (where they were 16 rows
/// `K / 16` bytes apart), a prompt stage's copy of a row's two steps is still its 8 bytes. The bytes are the same, only
/// their place differs.
///
/// # Panics
/// If `n` is not a multiple of 16, `k` not a multiple of 128 or `scales` not `n * k / 16` bytes.
#[must_use]
pub fn nvfp4_scale_tile_major_repack(scales: &[u8], n: usize, k: usize) -> Vec<u8> {
    assert!(n.is_multiple_of(16) && k.is_multiple_of(128) && scales.len() == n * k / 16);
    let (row_bytes, blocks) = (k / 16, k / 128);
    let mut out = vec![0_u8; scales.len()];
    for tile in 0..n / 16 {
        for block in 0..blocks {
            for i in 0..16 {
                let from = (16 * tile + i) * row_bytes + 8 * block;
                let to = ((tile * blocks + block) * 16 + i) * 8;
                out[to..to + 8].copy_from_slice(&scales[from..from + 8]);
            }
        }
    }
    out
}

/// The weights of `n` rows of `k` elements (`k / 2` code bytes a row, row order) in the tile-major order the wide, the
/// tiled and the tile-major decode kernels read: tile `r * (k / 64) + s` (16 rows, 64 elements) is 512 bytes, lane
/// `l = 4g + t` of it holding at byte `16 l` the four words row `g` and row `g + 8` of the step's first 16 code bytes
/// (word `t`), then of its second 16 bytes. The codes are the same bytes as the row order's, only their place differs.
///
/// # Panics
/// If `n` is not a multiple of 16, `k` not a multiple of 64 or `data` not `n * k / 2` bytes.
#[must_use]
pub fn tile_major_repack(data: &[u8], n: usize, k: usize) -> Vec<u8> {
    assert!(n.is_multiple_of(16) && k.is_multiple_of(64) && data.len() == n * k / 2);
    let (row_bytes, steps) = (k / 2, k / 64);
    let mut out = vec![0u8; data.len()];
    let tile_bytes = steps * 512;
    let workers = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
    let per = (n / 16).div_ceil(workers).max(1);
    std::thread::scope(|scope| {
        for (first, chunk) in out.chunks_mut(per * tile_bytes).enumerate() {
            scope.spawn(move || {
                for (local, tile) in chunk.chunks_mut(tile_bytes).enumerate() {
                    let row0 = (first * per + local) * 16;
                    for step in 0..steps {
                        for lane in 0..32usize {
                            let (g, t) = (lane / 4, lane % 4);
                            for (reg, (dr, half)) in
                                [(0, 0), (8, 0), (0, 16), (8, 16)].into_iter().enumerate()
                            {
                                let from = (row0 + g + dr) * row_bytes + step * 32 + half + t * 4;
                                let to = step * 512 + lane * 16 + reg * 4;
                                tile[to..to + 4].copy_from_slice(&data[from..from + 4]);
                            }
                        }
                    }
                }
            });
        }
    });
    out
}

/// Builds `mxfp4_w4a4_gemm_g<groups>`: the product of `mxfp4_w4a4_gemm` with `groups` token groups of eight per warp
/// (a tile of 16 weight rows by `8 * groups` tokens), so a weight tile read once serves `8 * groups` tokens: the
/// large-`M` variant for a prompt pass. Each output element is the same chain of block-scaled `mma` over `k` in the
/// same order as the one-group kernel's, so its bits are the one-group kernel's whatever `groups` is (the device test
/// compares them).
///
/// Launch: block `(128, 1, 1)` (four warps, a tile of 16 weight rows each), grid `(ceil(N / 64), ceil(M / (8 * groups)), 1)`;
/// the shape rules are `launch_config`'s with `K` a multiple of 128.
///
/// # Errors
/// [`EmitError::UnsupportedOnTarget`] for a target without block-scaled FP4, or [`EmitError::BadOperand`] for
/// `groups` outside 1..=8.
pub fn mxfp4_w4a4_gemm_wide(target: Target, groups: u32) -> Result<PtxKernel, EmitError> {
    if !(1..=8).contains(&groups) {
        return Err(EmitError::BadOperand("token groups per warp must be 1..=8"));
    }
    let g_count = groups as usize;
    let mut k = KernelBuilder::new(target, &format!("mxfp4_w4a4_gemm_g{groups}"))?;
    k.exact_block([128, 1, 1])?;
    for name in ["w_data", "w_scale", "x_data", "x_scale", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (w_data, w_scale) = (k.ld_param("w_data")?, k.ld_param("w_scale")?);
    let (x_data, x_scale, out) = (
        k.ld_param("x_data")?,
        k.ld_param("x_scale")?,
        k.ld_param("out")?,
    );
    let (kk, n, m) = (k.ld_param("k")?, k.ld_param("n")?, k.ld_param("m")?);
    let empty = k.reg(RegClass::Pred);
    k.line(format!("setp.eq.u32 {empty}, {m}, 0;"));
    k.line(format!("@{empty} ret;"));
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let (tid, g, t, bx, by) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (row0, row1, half_k, scales_k, steps, one_less) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    // Four warps a block, each its own tile of 16 weight rows; a warp past the last tile leaves at once.
    let (wid, past) = (r(&mut k), k.reg(RegClass::Pred));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("shr.u32 {g}, {tid}, 2;"));
    k.line(format!("and.b32 {g}, {g}, 7;"));
    k.line(format!("and.b32 {t}, {tid}, 3;"));
    k.line(format!("mov.u32 {bx}, %ctaid.x;"));
    k.line(format!("mov.u32 {by}, %ctaid.y;"));
    k.line(format!("mad.lo.u32 {bx}, {bx}, 4, {wid};"));
    k.line(format!("shl.b32 {row0}, {bx}, 4;"));
    k.line(format!("setp.ge.u32 {past}, {row0}, {n};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("add.u32 {row0}, {row0}, {g};"));
    k.line(format!("add.u32 {row1}, {row0}, 8;"));
    k.line(format!("sub.u32 {one_less}, {m}, 1;"));
    k.line(format!("shr.u32 {half_k}, {kk}, 1;"));
    k.line(format!("shr.u32 {scales_k}, {kk}, 5;"));
    k.line(format!("shr.u32 {steps}, {kk}, 6;"));
    k.line(format!("setp.eq.u32 {empty}, {steps}, 0;"));
    k.line(format!("@{empty} ret;"));
    let (lane0, lane1, again) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
    );
    k.line(format!("setp.eq.u32 {lane0}, {t}, 0;"));
    k.line(format!("setp.eq.u32 {lane1}, {t}, 1;"));
    let t4 = rd(&mut k);
    k.line(format!("mul.wide.u32 {t4}, {t}, 4;"));
    // Tile-major weights (`tile_major_repack`): the warp's tile of 16 rows starts at `tile * (K / 64) * 512` and a lane
    // reads its 16 bytes of every step's 512.
    let (wp0, lane_off, tile_off) = (rd(&mut k), rd(&mut k), r(&mut k));
    k.line(format!("and.b32 {tile_off}, {tid}, 31;"));
    k.line(format!("mul.wide.u32 {lane_off}, {tile_off}, 16;"));
    k.line(format!("mul.lo.u32 {tile_off}, {bx}, {half_k};"));
    k.line(format!("mad.wide.u32 {wp0}, {tile_off}, 16, {w_data};"));
    k.line(format!("add.u64 {wp0}, {wp0}, {lane_off};"));
    let (sp0, sp1) = (rd(&mut k), rd(&mut k));
    for (dst, row) in [(sp0, row0), (sp1, row1)] {
        k.line(format!("mad.wide.u32 {dst}, {row}, {scales_k}, {w_scale};"));
    }
    // Per token group: the clamped token's pointers, the validity of the token, the activation fragment and scale,
    // and the accumulators.
    struct Group {
        valid: crate::emitter::Reg,
        xp: crate::emitter::Reg,
        sx: crate::emitter::Reg,
        b: [crate::emitter::Reg; 2],
        sb: crate::emitter::Reg,
        b2: [crate::emitter::Reg; 2],
        sb2: crate::emitter::Reg,
        c: [crate::emitter::Reg; 4],
    }
    let tmp = r(&mut k);
    let mut group_regs: Vec<Group> = Vec::new();
    for j in 0..g_count {
        let (tok, tokc) = (r(&mut k), r(&mut k));
        let valid = k.reg(RegClass::Pred);
        k.line(format!("mad.lo.u32 {tok}, {by}, {}, {g};", 8 * g_count));
        k.line(format!("add.u32 {tok}, {tok}, {};", 8 * j));
        k.line(format!("min.u32 {tokc}, {tok}, {one_less};"));
        k.line(format!("setp.lt.u32 {valid}, {tok}, {m};"));
        let (xp, sx) = (rd(&mut k), rd(&mut k));
        k.line(format!("mad.wide.u32 {xp}, {tokc}, {half_k}, {x_data};"));
        k.line(format!("add.u64 {xp}, {xp}, {t4};"));
        k.line(format!("mad.wide.u32 {sx}, {tokc}, {scales_k}, {x_scale};"));
        let c = [
            k.reg(RegClass::F32),
            k.reg(RegClass::F32),
            k.reg(RegClass::F32),
            k.reg(RegClass::F32),
        ];
        for reg in c {
            k.line(format!("mov.b32 {reg}, 0f00000000;"));
        }
        group_regs.push(Group {
            valid,
            xp,
            sx,
            b: [r(&mut k), r(&mut k)],
            sb: r(&mut k),
            b2: [r(&mut k), r(&mut k)],
            sb2: r(&mut k),
            c,
        });
    }
    // Two k-steps of 64 in flight per iteration: every load first, then the block-scaled mma of step 0 and of step 1
    // in k order for each group, so each accumulator is still one chain over k in ascending order.
    const UNROLL: usize = 2;
    let fragments: Vec<[crate::emitter::Reg; 4]> = (0..UNROLL)
        .map(|_| [r(&mut k), r(&mut k), r(&mut k), r(&mut k)])
        .collect();
    let weight_scales: Vec<crate::emitter::Reg> = (0..UNROLL).map(|_| r(&mut k)).collect();
    for grp in &mut group_regs {
        grp.b2 = [r(&mut k), r(&mut k)];
        grp.sb2 = r(&mut k);
    }
    let h = k.reg(RegClass::B16);
    let sel = k.reg(RegClass::B16);
    k.line(format!("mov.b16 {sel}, 0;"));
    k.line(format!("shr.u32 {steps}, {steps}, 1;"));
    k.label("LOOP")?;
    for u in 0..UNROLL {
        let (data, scale) = (32 * u, 2 * u);
        let a = &fragments[u];
        k.line(format!(
            "ld.global.nc.v4.u32 {{{},{},{},{}}}, [{wp0}+{}];",
            a[0],
            a[1],
            a[2],
            a[3],
            512 * u
        ));
        let sa = weight_scales[u];
        k.line(format!("mov.b32 {sa}, 0x7f7f7f7f;"));
        for (pred, ptr) in [(lane0, sp0), (lane1, sp1)] {
            k.line(format!("@{pred} ld.global.u16 {h}, [{ptr}+{scale}];"));
            k.line(format!("@{pred} cvt.u32.u16 {sa}, {h};"));
        }
        for grp in &group_regs {
            let (b, sb) = if u == 0 {
                (grp.b, grp.sb)
            } else {
                (grp.b2, grp.sb2)
            };
            k.line(format!("ld.global.u32 {}, [{}+{data}];", b[0], grp.xp));
            k.line(format!(
                "ld.global.u32 {}, [{}+{}];",
                b[1],
                grp.xp,
                data + 16
            ));
            k.line(format!("@!{} mov.b32 {}, 0;", grp.valid, b[0]));
            k.line(format!("@!{} mov.b32 {}, 0;", grp.valid, b[1]));
            k.line(format!("mov.b32 {sb}, 0x7f7f7f7f;"));
            k.line(format!("@{lane0} ld.global.u16 {h}, [{}+{scale}];", grp.sx));
            k.line(format!("@{lane0} cvt.u32.u16 {sb}, {h};"));
        }
    }
    for u in 0..UNROLL {
        for grp in &group_regs {
            let (b, sb) = if u == 0 {
                (grp.b, grp.sb)
            } else {
                (grp.b2, grp.sb2)
            };
            k.mma_mxfp4_m16n8k64(grp.c, fragments[u], b, weight_scales[u], sb, sel)?;
        }
    }
    k.line(format!("add.u64 {wp0}, {wp0}, {};", 512 * UNROLL));
    for grp in &group_regs {
        k.line(format!("add.u64 {}, {}, {};", grp.xp, grp.xp, 32 * UNROLL));
        k.line(format!("add.u64 {}, {}, {};", grp.sx, grp.sx, 2 * UNROLL));
    }
    for ptr in [sp0, sp1] {
        k.line(format!("add.u64 {ptr}, {ptr}, {};", 2 * UNROLL));
    }
    k.line(format!("sub.u32 {steps}, {steps}, 1;"));
    k.line(format!("setp.ne.u32 {again}, {steps}, 0;"));
    k.line(format!("@{again} bra LOOP;"));

    // out[token][row] for each group.
    let (tok0, tok1, idx, ok0, ok1) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
    );
    let addr = rd(&mut k);
    k.line(format!("add.u32 {tmp}, {t}, {t};"));
    for (j, grp) in group_regs.iter().enumerate() {
        k.line(format!("mad.lo.u32 {tok0}, {by}, {}, {tmp};", 8 * g_count));
        k.line(format!("add.u32 {tok0}, {tok0}, {};", 8 * j));
        k.line(format!("add.u32 {tok1}, {tok0}, 1;"));
        k.line(format!("setp.lt.u32 {ok0}, {tok0}, {m};"));
        k.line(format!("setp.lt.u32 {ok1}, {tok1}, {m};"));
        for (value, token, row, ok) in [
            (grp.c[0], tok0, row0, ok0),
            (grp.c[1], tok1, row0, ok1),
            (grp.c[2], tok0, row1, ok0),
            (grp.c[3], tok1, row1, ok1),
        ] {
            k.line(format!("mad.lo.u32 {idx}, {token}, {n}, {row};"));
            k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
            k.line(format!("@{ok} st.global.f32 [{addr}], {value};"));
        }
    }
    k.line("ret;");
    k.finish()
}

/// The token groups per warp the host picks for `m` tokens: one for up to 8, two up to 16, four up to 32, eight above.
#[must_use]
pub const fn token_groups(m: u32) -> u32 {
    if m <= 8 {
        1
    } else if m <= 16 {
        2
    } else if m <= 32 {
        4
    } else {
        8
    }
}

/// Why a GEMM shape is refused before any driver call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemmShapeRefusal {
    /// `K` is zero, below 64 or not a multiple of 64.
    KNotAMultipleOf64(u32),
    /// `K / 64` steps is not a multiple of the unroll (steps, unroll).
    StepsNotAMultiple(u32, u32),
    /// `K` is not a multiple of 128 (the wide variant runs two steps of 64 per iteration).
    KNotAMultipleOf128(u32),
    /// `N` is zero or not a multiple of 16 (the kernel has no row guard).
    NNotAMultipleOf16(u32),
    /// `N` is not a multiple of 64 (the fused `silu(gate) * up` product's block of output columns).
    NNotAMultipleOf64(u32),
    NoTokens,
    /// `M * N` outputs overflow the kernel's 32-bit output index.
    OutputIndexOverflow,
    /// More token groups of eight than a grid's y extent holds.
    TooManyTokenGroups,
}

/// The launch of `mxfp4_w4a4_gemm` for `K`, `N` and `M` (tokens), or the reason the shape is refused.
///
/// # Errors
/// [`GemmShapeRefusal`] naming the violated part of the kernel's contract.
pub fn launch_config(k: u32, n: u32, m: u32) -> Result<LaunchConfig, GemmShapeRefusal> {
    if k < 64 || !k.is_multiple_of(64) {
        return Err(GemmShapeRefusal::KNotAMultipleOf64(k));
    }
    if n == 0 || !n.is_multiple_of(16) {
        return Err(GemmShapeRefusal::NNotAMultipleOf16(n));
    }
    if m == 0 {
        return Err(GemmShapeRefusal::NoTokens);
    }
    if u64::from(m) * u64::from(n) > 1 << 32 {
        return Err(GemmShapeRefusal::OutputIndexOverflow);
    }
    let groups = m.div_ceil(8);
    if groups > 65_535 {
        return Err(GemmShapeRefusal::TooManyTokenGroups);
    }
    Ok(LaunchConfig {
        grid: [n / 16, groups, 1],
        block: [32, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The launch of `mxfp4_w4a4_gemm_wide(.., groups)`, with the same shape rules as [`launch_config`].
///
/// # Errors
/// [`GemmShapeRefusal`] as [`launch_config`].
pub fn launch_config_wide(
    k: u32,
    n: u32,
    m: u32,
    groups: u32,
) -> Result<LaunchConfig, GemmShapeRefusal> {
    if !k.is_multiple_of(128) {
        return Err(GemmShapeRefusal::KNotAMultipleOf128(k));
    }
    let mut config = launch_config(k, n, m)?;
    let per = 8 * groups.max(1);
    config.grid[0] = (n / 16).div_ceil(4);
    config.grid[1] = m.div_ceil(per);
    config.block = [128, 1, 1];
    Ok(config)
}

/// Weight rows a block of `mxfp4_w4a4_gemm_tiled` covers (eight warps of sixteen).
pub const TILED_ROWS: u32 = 128;
/// Tokens a block of `mxfp4_w4a4_gemm_tiled` covers (eight groups of eight).
pub const TILED_TOKENS: u32 = 64;

/// Stages of the plain tiled products' `cp.async` ring.
pub const TILED_STAGES: u32 = 3;
pub(super) const TILED_ROW_BYTES: u32 = 80;
/// The weight tile of a stage: 8 row tiles of 16 rows, 2 k-steps of 64 each, 512 bytes a tile-step, as stored.
pub(super) const TILED_A_BYTES: u32 = TILED_ROWS / 16 * 2 * 512;

/// Builds `mxfp4_w4a4_gemm_tiled`: the product of `mxfp4_w4a4_gemm` as a block tile of 128 weight rows by 64
/// tokens staged through shared memory (`cp.async`, three stages of 128 elements of `k`), so every global byte of
/// either operand is read once a block and the fragments come from shared memory. Each output element is the same
/// chain of block-scaled `mma` over `k` in ascending order as the one-group kernel's: the same bits.
///
/// Launch: block `(256, 1, 1)`, grid `(ceil(M / 64), ceil(N / 128), 1)` (token tiles fastest), `K` a multiple of 128 ([`launch_config_tiled`]).
///
/// # Errors
/// [`EmitError::UnsupportedOnTarget`] for a target without block-scaled FP4.
pub fn mxfp4_w4a4_gemm_tiled(target: Target) -> Result<PtxKernel, EmitError> {
    tiled_prompt(target, false, TILED_TOKENS, TILED_STAGES, 2, false)
}

/// Builds [`mxfp4_w4a4_gemm_tiled`] over a block tile of 128 weight rows by `tokens` (64 or 128) tokens with `stages`
/// shared-memory stages. A block of more than 48 KB takes its stages as dynamic shared memory
/// ([`tiled_variant_shared_bytes`]); every output element is the same chain of `mma` over `k`: the same bits.
///
/// # Errors
/// [`EmitError::UnsupportedOnTarget`] for a target without block-scaled FP4.
pub fn mxfp4_w4a4_gemm_tiled_variant(
    target: Target,
    tokens: u32,
    stages: u32,
) -> Result<PtxKernel, EmitError> {
    tiled_prompt(target, false, tokens, stages, 2, false)
}

/// Stages of the deep pipeline [`mxfp4_w4a4_gemm_tiled_deep`] takes (4 x 14 KB of dynamic shared memory).
pub const TILED_DEEP_STAGES: u32 = 4;

/// [`mxfp4_w4a4_gemm_tiled`] with four stages: the same block tile and the same bits, 5-17 % faster from 200 tokens
/// (the copy path hides its latency behind one more chunk; one block a multiprocessor instead of two).
///
/// # Errors
/// [`EmitError::UnsupportedOnTarget`] for a target without block-scaled FP4.
pub fn mxfp4_w4a4_gemm_tiled_deep(target: Target) -> Result<PtxKernel, EmitError> {
    tiled_prompt(target, false, TILED_TOKENS, TILED_DEEP_STAGES, 2, false)
}

/// [`mxfp4_w4a4_gemm_tiled_deep`] over NVFP4 operands.
///
/// # Errors
/// As [`mxfp4_w4a4_gemm_tiled_deep`].
pub fn nvfp4_w4a4_gemm_tiled_deep(target: Target) -> Result<PtxKernel, EmitError> {
    tiled_prompt(target, true, TILED_TOKENS, TILED_DEEP_STAGES, 2, false)
}

/// [`nvfp4_w4a4_gemm_tiled_deep`] storing BF16 outputs.
///
/// # Errors
/// As [`nvfp4_w4a4_gemm_tiled_deep`].
pub fn nvfp4_w4a4_gemm_tiled_deep_bf16(target: Target) -> Result<PtxKernel, EmitError> {
    tiled_prompt(target, true, TILED_TOKENS, TILED_DEEP_STAGES, 2, true)
}

/// The launch of the deep kernels: [`launch_config_tiled`] with its dynamic shared memory.
///
/// # Errors
/// As [`launch_config_tiled`].
pub fn launch_config_tiled_deep(
    k: u32,
    n: u32,
    m: u32,
    nvfp4: bool,
) -> Result<LaunchConfig, GemmShapeRefusal> {
    launch_config_tiled_variant(k, n, m, TILED_TOKENS, TILED_DEEP_STAGES, nvfp4)
}

/// Tokens a block of the wide kernels covers.
pub const TILED_WIDE_TOKENS: u32 = 128;
/// Stages of the wide kernels (3 x 19.5 KB of dynamic shared memory).
pub const TILED_WIDE_STAGES: u32 = 3;

/// [`mxfp4_w4a4_gemm_tiled`] over a block tile of 128 weight rows by 128 tokens with three stages: the same bits, a
/// few percent faster than the deep kernel at passes whose rows fill the 128-token tiles (256, 384, 512 ...).
///
/// # Errors
/// [`EmitError::UnsupportedOnTarget`] for a target without block-scaled FP4.
pub fn mxfp4_w4a4_gemm_tiled_wide(target: Target) -> Result<PtxKernel, EmitError> {
    tiled_prompt(
        target,
        false,
        TILED_WIDE_TOKENS,
        TILED_WIDE_STAGES,
        2,
        false,
    )
}

/// [`mxfp4_w4a4_gemm_tiled_wide`] over NVFP4 operands.
///
/// # Errors
/// As [`mxfp4_w4a4_gemm_tiled_wide`].
pub fn nvfp4_w4a4_gemm_tiled_wide(target: Target) -> Result<PtxKernel, EmitError> {
    tiled_prompt(target, true, TILED_WIDE_TOKENS, TILED_WIDE_STAGES, 2, false)
}

/// [`nvfp4_w4a4_gemm_tiled_wide`] storing BF16 outputs.
///
/// # Errors
/// As [`nvfp4_w4a4_gemm_tiled_wide`].
pub fn nvfp4_w4a4_gemm_tiled_wide_bf16(target: Target) -> Result<PtxKernel, EmitError> {
    tiled_prompt(target, true, TILED_WIDE_TOKENS, TILED_WIDE_STAGES, 2, true)
}

/// The launch of the wide kernels.
///
/// # Errors
/// As [`launch_config_tiled`].
pub fn launch_config_tiled_wide(
    k: u32,
    n: u32,
    m: u32,
    nvfp4: bool,
) -> Result<LaunchConfig, GemmShapeRefusal> {
    launch_config_tiled_variant(k, n, m, TILED_WIDE_TOKENS, TILED_WIDE_STAGES, nvfp4)
}

/// [`mxfp4_w4a4_gemm_tiled`] with 256 elements of `k` a stage (four `mma` steps a barrier instead of two, three
/// stages of 81 KB dynamic shared memory, the scale words in pairs): CUTLASS's `K = 256` stage. The same chain of `mma`
/// per output: the same bits. `K` must be a multiple of 256 ([`launch_config_tiled_k256`]).
///
/// # Errors
/// [`EmitError::UnsupportedOnTarget`] for a target without block-scaled FP4.
pub fn mxfp4_w4a4_gemm_tiled_k256(target: Target) -> Result<PtxKernel, EmitError> {
    tiled_prompt(target, false, TILED_TOKENS, TILED_STAGES, 4, false)
}

/// Shared memory of [`mxfp4_w4a4_gemm_tiled_k256`]: three stages of 16 KB of weights, 64 tokens x 144 bytes of
/// activation codes and 8 bytes of scales for each of 128 rows and 64 tokens.
pub const TILED_K256_SHARED_BYTES: u32 = TILED_STAGES * (16384 + 64 * 144 + (128 + 64) * 8);

// dynamic shared memory above the 48 KB a static array may take, within the 99 KB a block may ask for
const _: () = assert!(TILED_K256_SHARED_BYTES > 48 * 1024 && TILED_K256_SHARED_BYTES <= 99 * 1024);

/// The launch of [`mxfp4_w4a4_gemm_tiled_k256`].
///
/// # Errors
/// As [`launch_config_tiled`], and a `K` that is not a multiple of 256.
pub fn launch_config_tiled_k256(k: u32, n: u32, m: u32) -> Result<LaunchConfig, GemmShapeRefusal> {
    if !k.is_multiple_of(256) {
        return Err(GemmShapeRefusal::KNotAMultipleOf128(k));
    }
    let mut config = launch_config_tiled(k, n, m)?;
    config.dynamic_shared_bytes = TILED_K256_SHARED_BYTES;
    Ok(config)
}

/// Tokens from which the deep kernel is the faster one (below it the plain tiled kernel is as fast or faster).
pub const TILED_DEEP_MIN_TOKENS: u32 = 129;

/// Shared memory the `(tokens, stages)` variant of [`mxfp4_w4a4_gemm_tiled_variant`] takes a block.
#[must_use]
pub const fn tiled_variant_shared_bytes(tokens: u32, stages: u32, nvfp4: bool) -> u32 {
    let scale_row = if nvfp4 { 8 } else { 4 };
    stages * (TILED_A_BYTES + tokens * TILED_ROW_BYTES + (TILED_ROWS + tokens) * scale_row)
}

/// The launch of the `(tokens, stages)` variant: [`launch_config_tiled`] over `tokens` tokens a block.
///
/// # Errors
/// As [`launch_config_tiled`].
pub fn launch_config_tiled_variant(
    k: u32,
    n: u32,
    m: u32,
    tokens: u32,
    stages: u32,
    nvfp4: bool,
) -> Result<LaunchConfig, GemmShapeRefusal> {
    let mut config = launch_config_tiled(k, n, m)?;
    config.grid[0] = m.div_ceil(tokens);
    let bytes = tiled_variant_shared_bytes(tokens, stages, nvfp4);
    if bytes > 48 * 1024 {
        config.dynamic_shared_bytes = bytes;
    }
    Ok(config)
}

/// Builds `nvfp4_w4a4_gemm_tiled`: [`mxfp4_w4a4_gemm_tiled`] over **NVFP4** operands (`scale_vec::4X`, E4M3 scales of
/// sixteen-element blocks: `k / 16` bytes a row, eight to a stage's 128 elements), the finished product multiplied by
/// the extra `scale2` argument (`f32` bits).
///
/// # Errors
/// As [`mxfp4_w4a4_gemm_tiled`].
pub fn nvfp4_w4a4_gemm_tiled(target: Target) -> Result<PtxKernel, EmitError> {
    tiled_prompt(target, true, TILED_TOKENS, TILED_STAGES, 2, false)
}

/// [`nvfp4_w4a4_gemm_tiled`] storing BF16 outputs.
///
/// # Errors
/// As [`nvfp4_w4a4_gemm_tiled`].
pub fn nvfp4_w4a4_gemm_tiled_bf16(target: Target) -> Result<PtxKernel, EmitError> {
    tiled_prompt(target, true, TILED_TOKENS, TILED_STAGES, 2, true)
}

/// The shape of a tiled prompt product's stage, as its copies see it.
#[derive(Clone, Copy)]
struct CopyShape {
    tokens: u32,
    ksteps: u32,
    a_bytes: u32,
    pitch: u32,
    sw: u32,
    sw_shift: u32,
    sa_off: u32,
    sb_off: u32,
    nv: bool,
}

/// The registers a tiled prompt product's copies start from.
#[derive(Clone, Copy)]
struct CopyRegs {
    tid: Reg,
    row_base: Reg,
    tok_base: Reg,
    kk: Reg,
    n: Reg,
    n_less: Reg,
    m_less: Reg,
    half_k: Reg,
    scales_k: Reg,
    w_data: Reg,
    w_scale: Reg,
    x_data: Reg,
    x_scale: Reg,
    sbase: Reg,
    /// The fused `silu(gate) * up` product's second weights `(up_data, up_scale)` (`w_data`/`w_scale` the gate's):
    /// a block's 128-row tile is then 64 output columns of both, its 16-row tiles `T` in the order gate, gate, up,
    /// up of columns `32 (T / 4) ..` (tile `T` is source tile `2 (T / 4) + T % 2` of the gate when `T / 2` is even,
    /// else of the up weights), and `row_base` counts output columns.
    up: Option<(Reg, Reg)>,
}

/// One thread's copy duties of a stage: `ksteps` 16-byte pieces of the weight tile, `tokens * 2 * ksteps / 256` of
/// the activation tile and one scale piece (threads 0..127 the weights', 128.. the activations'), each with its
/// global source (advanced a chunk at every issue) and its offset inside a stage.
struct StageCopies {
    weights: Vec<(Reg, Reg)>,
    activations: Vec<(Reg, Reg)>,
    gs: Reg,
    /// What `gs` moves on a stage where it is not `sw` (NVFP4: a weight row's 128-byte scale block, a token's `sw`).
    gs_on: Option<Reg>,
    ds: Reg,
    scale_dutiful: Reg,
    sbase: Reg,
    ksteps: u32,
    sw: u32,
    tmp: Reg,
    tmp2: Reg,
}

impl StageCopies {
    /// Emits the copies of one chunk into the stage at shared offset `stage` (a register), and commits them.
    fn issue(&self, k: &mut KernelBuilder, stage: Reg, dst: Reg) {
        let (ksteps, sbase, sw) = (self.ksteps, self.sbase, self.sw);
        let mut pieces: Vec<(Reg, Reg, u32)> = self
            .weights
            .iter()
            .map(|&(ga, da)| (da, ga, 512 * ksteps))
            .collect();
        pieces.extend(
            self.activations
                .iter()
                .map(|&(gb, db)| (db, gb, 32 * ksteps)),
        );
        for (da, ga, advance) in pieces {
            k.line(format!("add.u32 {dst}, {da}, {stage};"));
            k.line(format!("add.u32 {dst}, {dst}, {sbase};"));
            k.line(format!("cp.async.cg.shared.global [{dst}], [{ga}], 16;"));
            k.line(format!("add.u64 {ga}, {ga}, {advance};"));
        }
        k.line(format!("add.u32 {dst}, {}, {stage};", self.ds));
        k.line(format!("add.u32 {dst}, {dst}, {sbase};"));
        k.line(format!(
            "@{} cp.async.ca.shared.global [{dst}], [{}], {sw};",
            self.scale_dutiful, self.gs
        ));
        match self.gs_on {
            Some(on) => k.line(format!("add.u64 {}, {}, {on};", self.gs, self.gs)),
            None => k.line(format!("add.u64 {}, {}, {sw};", self.gs, self.gs)),
        };
        k.line("cp.async.commit_group;");
    }
}

/// Sets up one thread's [`StageCopies`] (the address arithmetic once, before the ring).
fn stage_copies(k: &mut KernelBuilder, shape: &CopyShape, regs: &CopyRegs) -> StageCopies {
    let CopyShape {
        tokens,
        ksteps,
        a_bytes,
        pitch,
        sw,
        sw_shift,
        sa_off,
        sb_off,
        nv,
    } = *shape;
    let CopyRegs {
        tid,
        row_base,
        tok_base,
        kk,
        n,
        n_less,
        m_less,
        half_k,
        scales_k,
        w_data,
        w_scale,
        x_data,
        x_scale,
        sbase,
        up,
    } = *regs;
    let groups = tokens / 8;
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    // The copy duties of this thread: two 16-byte pieces of the weight tile, one of the activation tile, and one
    // 4-byte scale word (threads 0..127 the weights', 128..191 the activations').
    let (piece, row_in, col16, tmp, tmp2) = (r(k), r(k), r(k), r(k), r(k));
    k.line(format!("shr.u32 {row_in}, {tid}, 2;"));
    k.line(format!("and.b32 {col16}, {tid}, 3;"));
    k.line(format!("shl.b32 {col16}, {col16}, 4;"));
    let gs = rd(k);
    let ds = r(k);
    let weight_regs: Vec<(Reg, Reg)> = (0..ksteps).map(|_| (rd(k), r(k))).collect();
    let wide = rd(k);
    // weights (tile-major: a block's 8 row tiles x 2 steps are 16 contiguous runs of 512 bytes a chunk), pieces
    // tid and tid + 256 of 512, piece p = tile * 64 + step * 32 + lane
    let (steps_total, tiles_less) = (r(k), r(k));
    k.line(format!("shr.u32 {steps_total}, {kk}, 6;"));
    k.line(format!("shr.u32 {tiles_less}, {n}, 4;"));
    k.line(format!("sub.u32 {tiles_less}, {tiles_less}, 1;"));
    for (i, &(ga, da)) in weight_regs.iter().enumerate() {
        let extra = 256 * i as u32;
        k.line(format!("add.u32 {piece}, {tid}, {extra};"));
        k.line(format!("shl.b32 {da}, {piece}, 4;"));
        k.line(format!(
            "shr.u32 {tmp}, {piece}, {};",
            5 + ksteps.trailing_zeros()
        ));
        let source = if let Some((up_data, _)) = up {
            // tile T: the gate's (T / 2 even) or the up weights' source tile 2 (T / 4) + T % 2
            let (which, source) = (pr(k), rd(k));
            k.line(format!("and.b32 {tmp2}, {tmp}, 2;"));
            k.line(format!("setp.ne.u32 {which}, {tmp2}, 0;"));
            k.line(format!("selp.u64 {source}, {up_data}, {w_data}, {which};"));
            k.line(format!("and.b32 {tmp2}, {tmp}, 1;"));
            k.line(format!("shr.u32 {tmp}, {tmp}, 2;"));
            k.line(format!("shl.b32 {tmp}, {tmp}, 1;"));
            k.line(format!("add.u32 {tmp}, {tmp}, {tmp2};"));
            source
        } else {
            w_data
        };
        k.line(format!("shr.u32 {tmp2}, {row_base}, 4;"));
        k.line(format!("add.u32 {tmp}, {tmp}, {tmp2};"));
        k.line(format!("min.u32 {tmp}, {tmp}, {tiles_less};"));
        k.line(format!("shr.u32 {tmp2}, {piece}, 5;"));
        k.line(format!("and.b32 {tmp2}, {tmp2}, {};", ksteps - 1));
        k.line(format!("mad.lo.u32 {tmp}, {tmp}, {steps_total}, {tmp2};"));
        k.line(format!("mad.wide.u32 {ga}, {tmp}, 512, {source};"));
        k.line(format!("and.b32 {tmp}, {piece}, 31;"));
        k.line(format!("mul.wide.u32 {wide}, {tmp}, 16;"));
        k.line(format!("add.u64 {ga}, {ga}, {wide};"));
    }
    // activations: pieces of 16 bytes, `2 * ksteps` a token row, 256 a pass over the block's threads
    let activation_regs: Vec<(Reg, Reg)> = (0..tokens * 2 * ksteps / 256)
        .map(|_| (rd(k), r(k)))
        .collect();
    let per_row = 2 * ksteps;
    for (i, &(gb, db)) in activation_regs.iter().enumerate() {
        k.line(format!("add.u32 {piece}, {tid}, {};", 256 * i));
        k.line(format!(
            "shr.u32 {row_in}, {piece}, {};",
            per_row.trailing_zeros()
        ));
        k.line(format!("and.b32 {col16}, {piece}, {};", per_row - 1));
        k.line(format!("shl.b32 {col16}, {col16}, 4;"));
        k.line(format!("mad.lo.u32 {db}, {row_in}, {pitch}, {col16};"));
        k.line(format!("add.u32 {db}, {db}, {a_bytes};"));
        k.line(format!("add.u32 {tmp}, {tok_base}, {row_in};"));
        k.line(format!("min.u32 {tmp}, {tmp}, {m_less};"));
        k.line(format!("mad.wide.u32 {gb}, {tmp}, {half_k}, {x_data};"));
        k.line(format!("cvt.u64.u32 {wide}, {col16};"));
        k.line(format!("add.u64 {gb}, {gb}, {wide};"));
    }
    // scales
    let (scale_dutiful, scale_is_a) = (pr(k), pr(k));
    k.line(format!(
        "setp.lt.u32 {scale_dutiful}, {tid}, {};",
        if tokens == 128 { 256 } else { 192 }
    ));
    k.line(format!("setp.lt.u32 {scale_is_a}, {tid}, 128;"));
    // a: row = tid ; b: token = tid - 128
    let (sc_src_row, sc_base) = (r(k), rd(k));
    let weight_scale = if let Some((_, up_scale)) = up {
        // the tile's row `tid` is source row `32 (tid / 64) + tid % 32` of the gate (bit 5 clear) or the up weights
        let (which, source) = (pr(k), rd(k));
        k.line(format!("and.b32 {tmp}, {tid}, 32;"));
        k.line(format!("setp.ne.u32 {which}, {tmp}, 0;"));
        k.line(format!(
            "selp.u64 {source}, {up_scale}, {w_scale}, {which};"
        ));
        k.line(format!("shr.u32 {tmp}, {tid}, 6;"));
        k.line(format!("shl.b32 {tmp}, {tmp}, 5;"));
        k.line(format!("and.b32 {tmp2}, {tid}, 31;"));
        k.line(format!("add.u32 {tmp}, {tmp}, {tmp2};"));
        k.line(format!("add.u32 {tmp}, {tmp}, {row_base};"));
        source
    } else {
        k.line(format!("add.u32 {tmp}, {row_base}, {tid};"));
        w_scale
    };
    k.line(format!("min.u32 {tmp}, {tmp}, {n_less};"));
    k.line(format!("sub.u32 {tmp2}, {tid}, 128;"));
    k.line(format!("add.u32 {tmp2}, {tok_base}, {tmp2};"));
    k.line(format!("min.u32 {tmp2}, {tmp2}, {m_less};"));
    let gs_on = if nv {
        // the weight row's scales tile-major ([`nvfp4_scale_tile_major_repack`]): row `r` at `(r / 16) K + 8 (r % 16)`,
        // a stage's two steps its 8 bytes there, the next stage's 128 bytes on; a token's row-major
        assert_eq!(ksteps, 2, "an NVFP4 stage is two steps");
        let (weight_at, token_at, on, step) = (rd(k), rd(k), rd(k), rd(k));
        k.line(format!("shr.u32 {sc_src_row}, {tmp}, 4;"));
        k.line(format!("mul.wide.u32 {weight_at}, {sc_src_row}, {kk};"));
        k.line(format!("add.u64 {weight_at}, {weight_at}, {weight_scale};"));
        k.line(format!("and.b32 {sc_src_row}, {tmp}, 15;"));
        k.line(format!("mul.wide.u32 {step}, {sc_src_row}, 8;"));
        k.line(format!("add.u64 {weight_at}, {weight_at}, {step};"));
        k.line(format!(
            "mad.wide.u32 {token_at}, {tmp2}, {scales_k}, {x_scale};"
        ));
        k.line(format!(
            "selp.b64 {gs}, {weight_at}, {token_at}, {scale_is_a};"
        ));
        k.line(format!("mov.b64 {on}, {sw};"));
        k.line(format!("mov.b64 {step}, 128;"));
        k.line(format!("selp.b64 {on}, {step}, {on}, {scale_is_a};"));
        Some(on)
    } else {
        k.line(format!(
            "selp.u32 {sc_src_row}, {tmp}, {tmp2}, {scale_is_a};"
        ));
        k.line(format!(
            "selp.u64 {sc_base}, {weight_scale}, {x_scale}, {scale_is_a};"
        ));
        k.line(format!(
            "mad.wide.u32 {gs}, {sc_src_row}, {scales_k}, {sc_base};"
        ));
        None
    };
    k.line(format!("sub.u32 {tmp}, {tid}, 128;"));
    if nv {
        k.line(format!("shl.b32 {tmp}, {tmp}, {sw_shift};"));
    } else {
        // the token's scale word is stored transposed, word `(token % 8) * G + token / 8` (G the token groups), so
        // a lane reads its G tokens' words with G / 4 vector loads
        k.line(format!("and.b32 {tmp2}, {tmp}, 7;"));
        k.line(format!("shr.u32 {tmp}, {tmp}, 3;"));
        k.line(format!("mad.lo.u32 {tmp}, {tmp2}, {groups}, {tmp};"));
        k.line(format!("shl.b32 {tmp}, {tmp}, {sw_shift};"));
    }
    k.line(format!("add.u32 {tmp}, {tmp}, {sb_off};"));
    k.line(format!("shl.b32 {tmp2}, {tid}, {sw_shift};"));
    k.line(format!("add.u32 {tmp2}, {tmp2}, {sa_off};"));
    k.line(format!("selp.u32 {ds}, {tmp2}, {tmp}, {scale_is_a};"));

    StageCopies {
        weights: weight_regs,
        activations: activation_regs,
        gs,
        gs_on,
        ds,
        scale_dutiful,
        sbase,
        ksteps,
        sw,
        tmp,
        tmp2,
    }
}

fn tiled_prompt(
    target: Target,
    nv: bool,
    tokens: u32,
    stages: u32,
    ksteps: u32,
    bf16_out: bool,
) -> Result<PtxKernel, EmitError> {
    assert!(
        ksteps == 2 || (ksteps == 4 && !nv),
        "2 steps a stage, or 4 for MXFP4"
    );
    let variant = tokens != TILED_TOKENS || stages != TILED_STAGES || ksteps != 2;
    let groups = (tokens / 8) as usize;
    // a stage covers `ksteps` steps of 64 elements: the weight tile (8 row tiles of 512 bytes a step), the activation
    // tile (32 bytes of codes a token a step, the row padded by 16 bytes against bank conflicts)
    let kc_shift = if ksteps == 4 { 8 } else { 7 };
    let a_bytes = TILED_A_BYTES / 2 * ksteps;
    let pitch = 32 * ksteps + 16;
    let b_bytes = tokens * pitch;
    // bytes of scales a row (of the weights or the activations) takes in a stage, and their log2
    let (sw, sw_shift, scale_shift) = if nv {
        (8u32, 3u32, 4u32)
    } else if ksteps == 4 {
        (8, 3, 5)
    } else {
        (4, 2, 5)
    };
    let sa_off = a_bytes + b_bytes;
    let sb_off = sa_off + TILED_ROWS * sw;
    let stage_bytes = sb_off + tokens * sw;
    let name = match (nv, variant) {
        (true, false) => "nvfp4_w4a4_gemm_tiled",
        (false, false) => "mxfp4_w4a4_gemm_tiled",
        (false, true) if ksteps == 4 => "mxfp4_w4a4_gemm_tiled_k256",
        (false, true) if tokens == TILED_WIDE_TOKENS => "mxfp4_w4a4_gemm_tiled_wide",
        (true, true) if tokens == TILED_WIDE_TOKENS => "nvfp4_w4a4_gemm_tiled_wide",
        (false, true) => "mxfp4_w4a4_gemm_tiled_variant",
        (true, true) => "nvfp4_w4a4_gemm_tiled_variant",
    };
    let full_name = if bf16_out {
        format!("{name}_bf16")
    } else {
        name.to_owned()
    };
    let mut k = KernelBuilder::new(target, &full_name)?;
    k.exact_block([256, 1, 1])?;
    if stages * stage_bytes > 48 * 1024 {
        k.shared(0, stages * stage_bytes);
    } else {
        k.shared(stages * stage_bytes, 0);
    }
    for name in ["w_data", "w_scale", "x_data", "x_scale", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    if nv {
        k.param("scale2", ArgKind::U32)?;
    }
    let (w_data, w_scale) = (k.ld_param("w_data")?, k.ld_param("w_scale")?);
    let (x_data, x_scale, out) = (
        k.ld_param("x_data")?,
        k.ld_param("x_scale")?,
        k.ld_param("out")?,
    );
    let (kk, n, m) = (k.ld_param("k")?, k.ld_param("n")?, k.ld_param("m")?);
    let tensor_scale = if nv {
        Some(k.ld_param("scale2")?)
    } else {
        None
    };
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let empty = pr(&mut k);
    k.line(format!("setp.eq.u32 {empty}, {m}, 0;"));
    k.line(format!("@{empty} ret;"));
    let (half_k, scales_k, chunks, n_less, m_less) =
        (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("shr.u32 {half_k}, {kk}, 1;"));
    k.line(format!("shr.u32 {scales_k}, {kk}, {scale_shift};"));
    k.line(format!("shr.u32 {chunks}, {kk}, {kc_shift};"));
    k.line(format!("setp.eq.u32 {empty}, {chunks}, 0;"));
    k.line(format!("@{empty} ret;"));
    k.line(format!("sub.u32 {n_less}, {n}, 1;"));
    k.line(format!("sub.u32 {m_less}, {m}, 1;"));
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
    k.line(format!("mul.lo.u32 {row_base}, {bx}, {TILED_ROWS};"));
    k.line(format!("mul.lo.u32 {tok_base}, {by}, {tokens};"));
    let sbase = r(&mut k);
    k.line(format!("mov.u32 {sbase}, smem;"));

    let copies = stage_copies(
        &mut k,
        &CopyShape {
            tokens,
            ksteps,
            a_bytes,
            pitch,
            sw,
            sw_shift,
            sa_off,
            sb_off,
            nv,
        },
        &CopyRegs {
            tid,
            row_base,
            tok_base,
            kk,
            n,
            n_less,
            m_less,
            half_k,
            scales_k,
            w_data,
            w_scale,
            x_data,
            x_scale,
            sbase,
            up: None,
        },
    );
    let (tmp, tmp2) = (copies.tmp, copies.tmp2);
    let issue = |k: &mut KernelBuilder, stage: Reg, dst: Reg| copies.issue(k, stage, dst);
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
    let acc: Vec<[crate::emitter::Reg; 4]> = (0..groups)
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
    let sa = r(&mut k);
    let b: Vec<[crate::emitter::Reg; 2]> = (0..groups).map(|_| [r(&mut k), r(&mut k)]).collect();
    let sb: Vec<crate::emitter::Reg> = (0..groups).map(|_| r(&mut k)).collect();
    let sa_second = r(&mut k);
    let sb_second: Vec<crate::emitter::Reg> = (0..groups).map(|_| r(&mut k)).collect();
    let sel = k.reg(RegClass::B16);
    let sel2 = k.reg(RegClass::B16);
    k.line(format!("mov.b16 {sel}, 0;"));
    k.line(format!("mov.b16 {sel2}, 2;"));
    let (lane0, lane1) = (pr(&mut k), pr(&mut k));
    k.line(format!("setp.eq.u32 {lane0}, {t}, 0;"));
    k.line(format!("setp.eq.u32 {lane1}, {t}, 1;"));
    // This thread's fragment addresses inside a stage (relative to the stage base).
    let (fa0, fsa, fsb) = (r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("mul.lo.u32 {tmp}, {wid}, 16;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {g};"));
    // The warp's row tile is 1024 bytes (two steps) into the stage; a lane reads its 16 bytes of each 512.
    k.line(format!("and.b32 {fa0}, {tid}, 31;"));
    k.line(format!("shl.b32 {fa0}, {fa0}, 4;"));
    k.line(format!("mad.lo.u32 {fa0}, {wid}, {}, {fa0};", 512 * ksteps));
    k.line(format!("add.u32 {fa0}, {fa0}, {sbase};"));
    k.line(format!("shl.b32 {tmp2}, {t}, 2;"));
    // scale of row g (lane 0) and g + 8 (lane 1): lane 1 reads the second row's word.
    k.line(format!("shl.b32 {fsa}, {tmp}, {sw_shift};"));
    k.line(format!("add.u32 {fsa}, {fsa}, {sa_off};"));
    k.line(format!("add.u32 {fsa}, {fsa}, {sbase};"));
    k.line(format!("@{lane1} add.u32 {fsa}, {fsa}, {};", 8 * sw));
    // `ldmatrix` rows of the activation fragments: lane `l` addresses row `l % 8` (a token of the group) of matrix
    // `l / 8`: matrices 0 and 1 the first 16 bytes and the second 16 bytes of group `2 p`, matrices 2 and 3 of group `2 p + 1`
    // (the very words of the scalar loads: word `t` of row `g` of each matrix lands in lane `4 g + t`)
    let fbl = r(&mut k);
    k.line(format!("shr.u32 {fbl}, {tid}, 4;"));
    k.line(format!("and.b32 {fbl}, {fbl}, 1;"));
    k.line(format!("shl.b32 {fbl}, {fbl}, 3;"));
    k.line(format!("and.b32 {tmp2}, {tid}, 7;"));
    k.line(format!("add.u32 {fbl}, {fbl}, {tmp2};"));
    k.line(format!("mul.lo.u32 {fbl}, {fbl}, {pitch};"));
    k.line(format!("shr.u32 {tmp2}, {tid}, 3;"));
    k.line(format!("and.b32 {tmp2}, {tmp2}, 1;"));
    k.line(format!("shl.b32 {tmp2}, {tmp2}, 4;"));
    k.line(format!("add.u32 {fbl}, {fbl}, {tmp2};"));
    k.line(format!("add.u32 {fbl}, {fbl}, {a_bytes};"));
    k.line(format!("add.u32 {fbl}, {fbl}, {sbase};"));
    if nv {
        k.line(format!("shl.b32 {fsb}, {g}, {sw_shift};"));
    } else {
        k.line(format!("mul.lo.u32 {fsb}, {g}, {};", groups as u32 * sw));
    }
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
    // The four scale bytes of the chunk, once: bytes 0-1 for the first k-step, 2-3 for the second.
    k.line(format!("add.u32 {tmp}, {fsa}, {read_off};"));
    if sw == 8 {
        k.line(format!("ld.shared.v2.u32 {{{sa}, {sa_second}}}, [{tmp}];"));
    } else {
        k.line(format!("ld.shared.u32 {sa}, [{tmp}];"));
    }
    k.line(format!("add.u32 {tmp2}, {fsb}, {read_off};"));
    if nv {
        for (j, reg) in sb.iter().enumerate() {
            k.line(format!(
                "ld.shared.v2.u32 {{{reg}, {}}}, [{tmp2}+{}];",
                sb_second[j],
                j as u32 * 8 * sw
            ));
        }
    } else if sw == 8 {
        // two words a token (steps 0-1 and 2-3), stored transposed: a v4 reads two tokens' pairs
        for q in 0..groups / 2 {
            k.line(format!(
                "ld.shared.v4.u32 {{{}, {}, {}, {}}}, [{tmp2}+{}];",
                sb[2 * q],
                sb_second[2 * q],
                sb[2 * q + 1],
                sb_second[2 * q + 1],
                16 * q
            ));
        }
    } else {
        for (q, four) in sb.chunks(4).enumerate() {
            k.line(format!(
                "ld.shared.v4.u32 {{{}, {}, {}, {}}}, [{tmp2}+{}];",
                four[0],
                four[1],
                four[2],
                four[3],
                16 * q
            ));
        }
    }
    for u in 0..ksteps {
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
        k.line(format!("add.u32 {tmp}, {fbl}, {read_off};"));
        for p in 0..groups / 2 {
            k.line(format!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{}, {}, {}, {}}}, [{tmp}+{}];",
                b[2 * p][0],
                b[2 * p][1],
                b[2 * p + 1][0],
                b[2 * p + 1][1],
                p as u32 * 16 * pitch + data
            ));
        }
        for j in 0..groups {
            if nv {
                let (scale_a, scale_b) = if u == 0 {
                    (sa, sb[j])
                } else {
                    (sa_second, sb_second[j])
                };
                k.mma_nvfp4_m16n8k64(acc[j], a, b[j], scale_a, scale_b, sel)?;
            } else {
                let (scale_a, scale_b) = if u < 2 {
                    (sa, sb[j])
                } else {
                    (sa_second, sb_second[j])
                };
                k.mma_mxfp4_m16n8k64_selected(
                    acc[j],
                    a,
                    b[j],
                    scale_a,
                    scale_b,
                    [if u % 2 == 0 { sel } else { sel2 }, sel],
                )?;
            }
        }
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

    if let Some(scale2) = tensor_scale {
        for c in &acc {
            for reg in c {
                k.line(format!("mul.rn.f32 {reg}, {reg}, {scale2};"));
            }
        }
    }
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
    for (j, c) in acc.iter().enumerate() {
        k.line(format!("add.u32 {tok0}, {tmp}, {};", 8 * j));
        k.line(format!("add.u32 {tok1}, {tok0}, 1;"));
        k.line(format!("setp.lt.u32 {okt0}, {tok0}, {m};"));
        k.line(format!("setp.lt.u32 {okt1}, {tok1}, {m};"));
        for (value, token, row, okr, okt) in [
            (c[0], tok0, row0, okr0, okt0),
            (c[1], tok1, row0, okr0, okt1),
            (c[2], tok0, row1, okr1, okt0),
            (c[3], tok1, row1, okr1, okt1),
        ] {
            k.line(format!("and.pred {ok}, {okr}, {okt};"));
            k.line(format!("mad.lo.u32 {idx}, {token}, {n}, {row};"));
            emit_output_store(&mut k, bf16_out, idx, addr, out, value, ok);
        }
    }
    k.line("ret;");
    k.finish()
}

/// Shared memory a block of [`mxfp4_w4a4_gemm_pipelined`] takes: `stages` stages of the weight tile (128 rows),
/// the activation tile (`tokens` rows padded by 16 bytes) and both operands' scale words.
#[must_use]
pub const fn pipelined_shared_bytes(tokens: u32, stages: u32, ksteps: u32) -> u32 {
    stages
        * (TILED_A_BYTES / 2 * ksteps
            + tokens * (32 * ksteps + 16)
            + (TILED_ROWS + tokens) * ksteps * 2)
}

/// Builds `mxfp4_w4a4_gemm_pipelined`: the tiled MXFP4 prompt product (a block of 128 weight rows by `tokens` tokens,
/// `ksteps` steps of 64 elements of `k` a stage, `stages` stages of `cp.async`) with a software-pipelined consumer:
/// the fragments of the next step (of the next stage across a stage boundary) are read from shared memory while the
/// `mma`s of the present step issue, the scale words of the next stage once a stage, and the barrier sits before the
/// last step of a stage, after which the stage just read is refilled at once (its fragments are all in registers).
/// A warp computes `row_tiles` tiles of 16 rows by `tokens / row_tiles` tokens. Every output element is the
/// same chain of block-scaled `mma` over `k` in ascending order as the one-group kernel's: the same bits.
///
/// Launch: block `(256, 1, 1)`, grid `(ceil(M / tokens), ceil(N / 128), 1)` ([`launch_config_pipelined`]).
///
/// # Errors
/// [`EmitError::UnsupportedOnTarget`] for a target without block-scaled FP4, [`EmitError::BadOperand`] for a
/// shape outside the ones built (`tokens` 64 or 128, `ksteps` 2 or 4, `row_tiles` 1, 2 or 4, 2 to 8 stages).
pub fn mxfp4_w4a4_gemm_pipelined(
    target: Target,
    tokens: u32,
    stages: u32,
    ksteps: u32,
    row_tiles: u32,
) -> Result<PtxKernel, EmitError> {
    pipelined(
        target, tokens, stages, ksteps, row_tiles, None, false, false,
    )
}

/// Builds `mxfp4_w4a4_gemm_pipelined_silu`: the feed-forward's `gate` and `up` products and the quantiser of the down
/// product's activations in one kernel. A block takes 64 output columns of both weights by `tokens` tokens (its
/// 128-row tile is [`mxfp4_w4a4_gemm_pipelined`]'s with four row tiles a warp: gate, gate, up, up of 32 columns), so
/// every accumulator is the same chain of block-scaled `mma` over `k` in ascending order as that kernel's, the same
/// bits as the `f32` it stores; the epilogue then forms `silu(gate) * up` with the instructions of
/// `mxfp4_silu_quantize_f32`, the block's largest magnitude over its 32 columns (one warp's eight lanes of a token),
/// the E8M0 scale and the E2M1 codes, and stores codes and scale in the resident activation layout
/// (`mxfp4_quantize`): the bytes of the two products followed by `mxfp4_silu_quantize_f32`.
///
/// Parameters `gate_data`, `gate_scale`, `up_data`, `up_scale` (tile-major weights of `n` rows), `x_data`, `x_scale`
/// (the activations), `act_data`, `act_scale` (`n / 2` and `n / 32` bytes a token), `k`, `n`, `m`. Launch:
/// [`launch_config_pipelined_silu`].
///
/// # Errors
/// As [`mxfp4_w4a4_gemm_pipelined`].
pub fn mxfp4_w4a4_gemm_pipelined_silu(
    target: Target,
    tokens: u32,
    stages: u32,
    ksteps: u32,
) -> Result<PtxKernel, EmitError> {
    pipelined(
        target,
        tokens,
        stages,
        ksteps,
        4,
        Some(Gate::Silu),
        false,
        false,
    )
}

/// Builds `mxfp4_w4a4_gemm_pipelined_geglu`: [`mxfp4_w4a4_gemm_pipelined_silu`] with Gemma 4's gated activation, the
/// feed-forward's `gate` and `up` products and the quantiser of the down product's activations in one kernel. Every
/// accumulator is the same chain of block-scaled `mma` as [`mxfp4_w4a4_gemm_pipelined`]'s, the same bits as the `f32` it
/// stores; the epilogue forms `gelu_tanh(gate) * up` with the instructions of `gemma4_geglu_mx_f32`
/// (`gemma4_kernels::gemma4_geglu_f32` over MXFP4 blocks) and its block scale and codes are `mxfp4_quantize`'s: the
/// bytes of the two products followed by that kernel. Parameters and launch as [`mxfp4_w4a4_gemm_pipelined_silu`]'s
/// ([`launch_config_pipelined_silu`]).
///
/// # Errors
/// As [`mxfp4_w4a4_gemm_pipelined`].
pub fn mxfp4_w4a4_gemm_pipelined_geglu(
    target: Target,
    tokens: u32,
    stages: u32,
    ksteps: u32,
) -> Result<PtxKernel, EmitError> {
    pipelined(
        target,
        tokens,
        stages,
        ksteps,
        4,
        Some(Gate::Gelu),
        false,
        false,
    )
}

/// Shared memory a block of [`nvfp4_w4a4_gemm_pipelined`] takes: [`pipelined_shared_bytes`] at two steps a stage with
/// eight scale bytes a row and a token a stage (a byte a sixteen-element block) where MXFP4 has four.
#[must_use]
pub const fn nvfp4_pipelined_shared_bytes(tokens: u32, stages: u32) -> u32 {
    pipelined_shared_bytes(tokens, stages, 2) + stages * (TILED_ROWS + tokens) * 4
}

/// Builds `nvfp4_w4a4_gemm_pipelined`: [`mxfp4_w4a4_gemm_pipelined`] over **NVFP4** operands (`scale_vec::4X`, E4M3
/// scales of sixteen-element blocks, one scale word a 64-element step and side), two steps a stage, the finished
/// product multiplied by the extra `scale2` argument (`f32` bits). Every output element is
/// [`nvfp4_w4a4_gemm_tiled`]'s: one accumulator from `+0.0`, one block-scaled `mma` a step over `k` in ascending
/// order with that step's codes and scale words, one `mul.rn` by `scale2`: the same bits (held on the card by
/// `tests/nvfp4_gemm_identity.rs`).
///
/// Launch: [`launch_config_nvfp4_pipelined`].
///
/// # Errors
/// [`EmitError::UnsupportedOnTarget`] for a target without block-scaled FP4, [`EmitError::BadOperand`] for a shape
/// outside the ones built (`tokens` 64 or 128, `row_tiles` 1, 2 or 4, 2 to 8 stages within 99 KB).
pub fn nvfp4_w4a4_gemm_pipelined(
    target: Target,
    tokens: u32,
    stages: u32,
    row_tiles: u32,
) -> Result<PtxKernel, EmitError> {
    pipelined(target, tokens, stages, 2, row_tiles, None, true, false)
}

/// [`nvfp4_w4a4_gemm_pipelined`] storing BF16 outputs.
///
/// # Errors
/// As [`nvfp4_w4a4_gemm_pipelined`].
pub fn nvfp4_w4a4_gemm_pipelined_bf16(
    target: Target,
    tokens: u32,
    stages: u32,
    row_tiles: u32,
) -> Result<PtxKernel, EmitError> {
    pipelined(target, tokens, stages, 2, row_tiles, None, true, true)
}

/// Builds `nvfp4_w4a4_gemm_pipelined_silu`: the feed-forward's `gate` and `up` NVFP4 products and the quantiser of
/// the down product's activations in one kernel, as [`mxfp4_w4a4_gemm_pipelined_silu`] is for MXFP4. Every
/// accumulator is [`nvfp4_w4a4_gemm_pipelined`]'s chain and its `mul.rn` by its weight's tensor scale (`scale2` the
/// gate's, `up_scale2` the up's); the epilogue then forms `silu(gate) * up` and its NVFP4 codes and E4M3 block
/// scales with the instructions of `nvfp4_silu_quantize_f32`: the bytes of the two products followed by that
/// kernel (held on the card by `tests/nvfp4_gemm_identity.rs`).
///
/// Parameters `w_data`, `w_scale`, `up_data`, `up_scale` (tile-major weights of `n` rows), `x_data`, `x_scale`,
/// `act_data`, `act_scale` (`n / 2` and `n / 16` bytes a token), `k`, `n`, `m`, `scale2`, `up_scale2`. Launch:
/// [`launch_config_nvfp4_pipelined_silu`].
///
/// # Errors
/// As [`nvfp4_w4a4_gemm_pipelined`].
pub fn nvfp4_w4a4_gemm_pipelined_silu(
    target: Target,
    tokens: u32,
    stages: u32,
) -> Result<PtxKernel, EmitError> {
    pipelined(target, tokens, stages, 2, 4, Some(Gate::Silu), true, false)
}

/// Builds `nvfp4_w4a4_gemm_pipelined_geglu`: [`nvfp4_w4a4_gemm_pipelined_silu`] for Gemma 4's feed-forward (a ModelOpt
/// release's NVFP4 matrices): the epilogue forms `gelu_tanh(gate) * up` with `gemma4_geglu_f32`'s instructions, divides
/// each value by the down product's static global scale (`act_global`, ModelOpt's `input_scale`, one `div.rn.f32`), then
/// writes its NVFP4 codes and E4M3 block scales: the bytes of the two products, `gemma4_geglu_f32` over `f32` rows and
/// `nvfp4_quantize_global_f32` (held on the card by `tests/nvfp4_gemm_identity.rs`).
///
/// Parameters: those of [`nvfp4_w4a4_gemm_pipelined_silu`], then `act_global` (`f32` bits). Launch:
/// [`launch_config_nvfp4_pipelined_silu`].
///
/// # Errors
/// As [`nvfp4_w4a4_gemm_pipelined`].
pub fn nvfp4_w4a4_gemm_pipelined_geglu(
    target: Target,
    tokens: u32,
    stages: u32,
) -> Result<PtxKernel, EmitError> {
    pipelined(target, tokens, stages, 2, 4, Some(Gate::Gelu), true, false)
}

/// The gated activation a fused feed-forward product forms of its `gate` and `up` products.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Gate {
    /// `silu(gate) * up`, `silu_gate_f32`'s bits.
    Silu,
    /// `gelu_tanh(gate) * up`, `gemma4_geglu_f32`'s bits (an NVFP4 product's then divided by the down product's global
    /// scale).
    Gelu,
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn pipelined(
    target: Target,
    tokens: u32,
    stages: u32,
    ksteps: u32,
    row_tiles: u32,
    fused: Option<Gate>,
    nv: bool,
    bf16_out: bool,
) -> Result<PtxKernel, EmitError> {
    // a fused feed-forward product: the gate and up weights, the down product's activations out
    let silu = fused.is_some();
    let shared_bytes = if nv {
        nvfp4_pipelined_shared_bytes(tokens, stages)
    } else {
        pipelined_shared_bytes(tokens, stages, ksteps)
    };
    if !matches!(tokens, 64 | 128)
        || !matches!(ksteps, 2 | 4)
        || !matches!(row_tiles, 1 | 2 | 4)
        || !(2..=8).contains(&stages)
        || shared_bytes > 99 * 1024
        || (nv && ksteps != 2)
    {
        return Err(EmitError::BadOperand(
            "pipelined FP4 product: tokens 64 or 128, ksteps 2 or 4, row tiles 1, 2 or 4, 2..=8 stages within 99 KB; NVFP4 two steps a stage",
        ));
    }
    let groups = tokens / 8;
    // the warps: `8 / row_tiles` across the rows, the rest across the token groups
    let warps_m = 8 / row_tiles;
    let wn = groups / row_tiles;
    let kc_shift = if ksteps == 4 { 8 } else { 7 };
    let a_bytes = TILED_A_BYTES / 2 * ksteps;
    let pitch = 32 * ksteps + 16;
    let b_bytes = tokens * pitch;
    let (sw, sw_shift, scale_shift) = if nv {
        (8u32, 3u32, 4u32)
    } else if ksteps == 4 {
        (8, 3, 5)
    } else {
        (4, 2, 5)
    };
    let sa_off = a_bytes + b_bytes;
    let sb_off = sa_off + TILED_ROWS * sw;
    let stage_bytes = sb_off + tokens * sw;
    debug_assert_eq!(stages * stage_bytes, shared_bytes);
    let mut k = KernelBuilder::new(
        target,
        if nv && fused == Some(Gate::Gelu) {
            "nvfp4_w4a4_gemm_pipelined_geglu"
        } else if nv && silu {
            "nvfp4_w4a4_gemm_pipelined_silu"
        } else if nv && bf16_out {
            "nvfp4_w4a4_gemm_pipelined_bf16"
        } else if nv {
            "nvfp4_w4a4_gemm_pipelined"
        } else if fused == Some(Gate::Gelu) {
            "mxfp4_w4a4_gemm_pipelined_geglu"
        } else if silu {
            "mxfp4_w4a4_gemm_pipelined_silu"
        } else {
            "mxfp4_w4a4_gemm_pipelined"
        },
    )?;
    k.exact_block([256, 1, 1])?;
    if stages * stage_bytes > 48 * 1024 {
        k.shared(0, stages * stage_bytes);
    } else {
        k.shared(stages * stage_bytes, 0);
    }
    let pointers: &[&str] = if silu {
        &[
            "w_data",
            "w_scale",
            "up_data",
            "up_scale",
            "x_data",
            "x_scale",
            "act_data",
            "act_scale",
        ]
    } else {
        &["w_data", "w_scale", "x_data", "x_scale", "out"]
    };
    for name in pointers {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    if nv {
        k.param("scale2", ArgKind::U32)?;
    }
    if nv && silu {
        k.param("up_scale2", ArgKind::U32)?;
    }
    // an NVFP4 GeGLU's activations are quantised under the down product's global scale
    let geglu_nv = nv && fused == Some(Gate::Gelu);
    if geglu_nv {
        k.param("act_global", ArgKind::U32)?;
    }
    let tensor_scale = if nv {
        Some(k.ld_param("scale2")?)
    } else {
        None
    };
    let up_tensor_scale = if nv && silu {
        Some(k.ld_param("up_scale2")?)
    } else {
        None
    };
    let act_global = if geglu_nv {
        Some(k.ld_param("act_global")?)
    } else {
        None
    };
    let (w_data, w_scale) = (k.ld_param("w_data")?, k.ld_param("w_scale")?);
    let up = if silu {
        Some((k.ld_param("up_data")?, k.ld_param("up_scale")?))
    } else {
        None
    };
    let (x_data, x_scale) = (k.ld_param("x_data")?, k.ld_param("x_scale")?);
    let out = if silu { None } else { Some(k.ld_param("out")?) };
    let act = if silu {
        Some((k.ld_param("act_data")?, k.ld_param("act_scale")?))
    } else {
        None
    };
    let (kk, n, m) = (k.ld_param("k")?, k.ld_param("n")?, k.ld_param("m")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let empty = pr(&mut k);
    k.line(format!("setp.eq.u32 {empty}, {m}, 0;"));
    k.line(format!("@{empty} ret;"));
    let (half_k, scales_k, chunks, n_less, m_less) =
        (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("shr.u32 {half_k}, {kk}, 1;"));
    k.line(format!("shr.u32 {scales_k}, {kk}, {scale_shift};"));
    k.line(format!("shr.u32 {chunks}, {kk}, {kc_shift};"));
    k.line(format!("setp.eq.u32 {empty}, {chunks}, 0;"));
    k.line(format!("@{empty} ret;"));
    k.line(format!("sub.u32 {n_less}, {n}, 1;"));
    k.line(format!("sub.u32 {m_less}, {m}, 1;"));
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
    // a fused block's tile is 64 output columns of the gate and the up weights
    let block_rows = if silu { TILED_ROWS / 2 } else { TILED_ROWS };
    let (row_base, tok_base) = (r(&mut k), r(&mut k));
    k.line(format!("mul.lo.u32 {row_base}, {bx}, {block_rows};"));
    k.line(format!("mul.lo.u32 {tok_base}, {by}, {tokens};"));
    let sbase = r(&mut k);
    k.line(format!("mov.u32 {sbase}, smem;"));
    let copies = stage_copies(
        &mut k,
        &CopyShape {
            tokens,
            ksteps,
            a_bytes,
            pitch,
            sw,
            sw_shift,
            sa_off,
            sb_off,
            nv,
        },
        &CopyRegs {
            tid,
            row_base,
            tok_base,
            kk,
            n,
            n_less,
            m_less,
            half_k,
            scales_k,
            w_data,
            w_scale,
            x_data,
            x_scale,
            sbase,
            up,
        },
    );
    let (tmp, tmp2) = (copies.tmp, copies.tmp2);
    let (stage_reg, dst, issued) = (r(&mut k), r(&mut k), r(&mut k));
    let more = pr(&mut k);
    // Issues chunk `issued` into the stage at `stage` (an empty group past the end, so the waits count the same).
    let issue_next = |k: &mut KernelBuilder, stage: Reg, label: &str| -> Result<(), EmitError> {
        k.line(format!("setp.lt.u32 {more}, {issued}, {chunks};"));
        k.line(format!("@!{more} bra SKIP{label};"));
        copies.issue(k, stage, dst);
        k.line(format!("bra DONE{label};"));
        k.label(&format!("SKIP{label}"))?;
        k.line("cp.async.commit_group;");
        k.label(&format!("DONE{label}"))?;
        k.line(format!("add.u32 {issued}, {issued}, 1;"));
        Ok(())
    };
    k.line(format!("mov.u32 {issued}, 0;"));
    for s in 0..stages - 1 {
        k.line(format!("mov.u32 {stage_reg}, {};", s * stage_bytes));
        issue_next(&mut k, stage_reg, &format!("P{s}"))?;
    }

    // This warp's place: row tiles `wr * row_tiles ..`, token groups `wc * wn ..`.
    let (wr, wc) = (r(&mut k), r(&mut k));
    k.line(format!("rem.u32 {wr}, {wid}, {warps_m};"));
    k.line(format!("div.u32 {wc}, {wid}, {warps_m};"));
    // **NVFP4 only: the warp's token groups below `m`** (uniform across its 32 lanes; `nvfp4_pipelined_for` takes a
    // partial last tile, MXFP4's selection none, so its emission is unchanged): in the tile `m` ends inside, a group past
    // `m` skips its loads and products, and a warp with none (`warp_idle`) only issues the stage copies and barriers and
    // leaves before the epilogue. `(active_groups, warp_idle, skip_g)`.
    let mask = if nv {
        let active_groups = r(&mut k);
        let (warp_has, warp_idle, skip_g) = (pr(&mut k), pr(&mut k), pr(&mut k));
        k.line(format!("mad.lo.u32 {tmp}, {wc}, {}, {tok_base};", 8 * wn));
        k.line(format!("setp.lt.u32 {warp_has}, {tmp}, {m};"));
        k.line(format!("sub.u32 {tmp2}, {m}, {tmp};"));
        k.line(format!("add.u32 {tmp2}, {tmp2}, 7;"));
        k.line(format!("shr.u32 {active_groups}, {tmp2}, 3;"));
        k.line(format!("min.u32 {active_groups}, {active_groups}, {wn};"));
        k.line(format!("@!{warp_has} mov.u32 {active_groups}, 0;"));
        k.line(format!("setp.eq.u32 {warp_idle}, {active_groups}, 0;"));
        Some((active_groups, warp_idle, skip_g))
    } else {
        None
    };
    // Accumulators: [row tile][group].
    let acc: Vec<Vec<[Reg; 4]>> = (0..row_tiles)
        .map(|_| {
            (0..wn)
                .map(|_| {
                    [
                        k.reg(RegClass::F32),
                        k.reg(RegClass::F32),
                        k.reg(RegClass::F32),
                        k.reg(RegClass::F32),
                    ]
                })
                .collect()
        })
        .collect();
    for row in &acc {
        for c in row {
            for reg in c {
                k.line(format!("mov.b32 {reg}, 0f00000000;"));
            }
        }
    }
    // Fragments, two buffers (steps alternate); scale words, two buffers (stages alternate).
    let a: Vec<Vec<[Reg; 4]>> = (0..2)
        .map(|_| {
            (0..row_tiles)
                .map(|_| [r(&mut k), r(&mut k), r(&mut k), r(&mut k)])
                .collect()
        })
        .collect();
    let b: Vec<Vec<[Reg; 2]>> = (0..2)
        .map(|_| (0..wn).map(|_| [r(&mut k), r(&mut k)]).collect())
        .collect();
    let words = (sw / 4) as usize;
    // sa[buffer][row tile][word], sb[buffer][group][word]
    let sa: Vec<Vec<Vec<Reg>>> = (0..2)
        .map(|_| {
            (0..row_tiles)
                .map(|_| (0..words).map(|_| r(&mut k)).collect())
                .collect()
        })
        .collect();
    let sb: Vec<Vec<Vec<Reg>>> = (0..2)
        .map(|_| {
            (0..wn)
                .map(|_| (0..words).map(|_| r(&mut k)).collect())
                .collect()
        })
        .collect();
    let sel = k.reg(RegClass::B16);
    let sel2 = k.reg(RegClass::B16);
    k.line(format!("mov.b16 {sel}, 0;"));
    k.line(format!("mov.b16 {sel2}, 2;"));
    let lane1 = pr(&mut k);
    k.line(format!("setp.eq.u32 {lane1}, {t}, 1;"));
    // This thread's fragment addresses inside a stage (absolute shared addresses of stage 0).
    let (fa0, fsa, fsb, fbl) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    // weights: the warp's first row tile, a lane's 16 bytes of each 512
    k.line(format!("and.b32 {fa0}, {tid}, 31;"));
    k.line(format!("shl.b32 {fa0}, {fa0}, 4;"));
    k.line(format!(
        "mad.lo.u32 {fa0}, {wr}, {}, {fa0};",
        512 * ksteps * row_tiles
    ));
    k.line(format!("add.u32 {fa0}, {fa0}, {sbase};"));
    // weight scales: row `16 * (wr * row_tiles) + g` (lane 0), `+ 8` (lane 1)
    k.line(format!("mul.lo.u32 {tmp}, {wr}, {};", 16 * row_tiles));
    k.line(format!("add.u32 {tmp}, {tmp}, {g};"));
    k.line(format!("shl.b32 {fsa}, {tmp}, {sw_shift};"));
    k.line(format!("add.u32 {fsa}, {fsa}, {sa_off};"));
    k.line(format!("add.u32 {fsa}, {fsa}, {sbase};"));
    k.line(format!("@{lane1} add.u32 {fsa}, {fsa}, {};", 8 * sw));
    // `ldmatrix` rows of the activation fragments: lane `l` addresses row `l % 8` (a token of the group) of matrix
    // `l / 8`: matrices 0 and 1 the first 16 bytes and the second 16 bytes of group `2 p`, matrices 2 and 3 of group
    // `2 p + 1`; the warp's first group is `wc * wn`
    k.line(format!("shr.u32 {fbl}, {tid}, 4;"));
    k.line(format!("and.b32 {fbl}, {fbl}, 1;"));
    k.line(format!("shl.b32 {fbl}, {fbl}, 3;"));
    k.line(format!("and.b32 {tmp2}, {tid}, 7;"));
    k.line(format!("add.u32 {fbl}, {fbl}, {tmp2};"));
    k.line(format!("mad.lo.u32 {tmp2}, {wc}, {}, {fbl};", 8 * wn));
    k.line(format!("mul.lo.u32 {fbl}, {tmp2}, {pitch};"));
    k.line(format!("shr.u32 {tmp2}, {tid}, 3;"));
    k.line(format!("and.b32 {tmp2}, {tmp2}, 1;"));
    k.line(format!("shl.b32 {tmp2}, {tmp2}, 4;"));
    k.line(format!("add.u32 {fbl}, {fbl}, {tmp2};"));
    k.line(format!("add.u32 {fbl}, {fbl}, {a_bytes};"));
    k.line(format!("add.u32 {fbl}, {fbl}, {sbase};"));
    // activation scales, stored transposed: word `(token % 8) * G + token / 8` (`sw / 4` words each)
    if nv {
        // NVFP4's are stored by token (`sw` bytes each): the lane's token of the warp's first group
        k.line(format!("mad.lo.u32 {fsb}, {wc}, {}, {g};", 8 * wn));
    } else {
        k.line(format!("mad.lo.u32 {fsb}, {g}, {groups}, 0;"));
        k.line(format!("mad.lo.u32 {fsb}, {wc}, {wn}, {fsb};"));
    }
    k.line(format!("shl.b32 {fsb}, {fsb}, {sw_shift};"));
    k.line(format!("add.u32 {fsb}, {fsb}, {sb_off};"));
    k.line(format!("add.u32 {fsb}, {fsb}, {sbase};"));

    let (read_off, cnt) = (r(&mut k), r(&mut k));
    let ring = stages * stage_bytes;
    // Loads the scale words of the stage at `off` into buffer `cb` (skipped for idle warps and
    // out-of-bounds NVFP4 token groups).
    let load_scales = |k: &mut KernelBuilder,
                       cb: usize,
                       off: Reg,
                       tag: &str,
                       masked: bool|
     -> Result<(), EmitError> {
        let done = format!("SKIP_SC_{tag}");
        let masks = mask.filter(|_| masked);
        if let Some((_, warp_idle, _)) = masks {
            k.line(format!("@{warp_idle} bra {done};"));
        }
        k.line(format!("add.u32 {tmp}, {fsa}, {off};"));
        for (i, words_of) in sa[cb].iter().enumerate() {
            let at = i as u32 * 16 * sw;
            if words == 2 {
                k.line(format!(
                    "ld.shared.v2.u32 {{{}, {}}}, [{tmp}+{at}];",
                    words_of[0], words_of[1]
                ));
            } else {
                k.line(format!("ld.shared.u32 {}, [{tmp}+{at}];", words_of[0]));
            }
        }
        k.line(format!("add.u32 {tmp2}, {fsb}, {off};"));
        if nv {
            // group `j`'s token is eight tokens on: its two step words
            for (j, words_of) in sb[cb].iter().enumerate() {
                if let Some((active_groups, _, skip_g)) = masks.filter(|_| j > 0) {
                    k.line(format!("setp.ge.u32 {skip_g}, {j}, {active_groups};"));
                    k.line(format!("@{skip_g} bra {done};"));
                }
                k.line(format!(
                    "ld.shared.v2.u32 {{{}, {}}}, [{tmp2}+{}];",
                    words_of[0],
                    words_of[1],
                    j as u32 * 8 * sw
                ));
            }
            if masks.is_some() {
                k.label(&done)?;
            }
            return Ok(());
        }
        let flat: Vec<Reg> = sb[cb].iter().flat_map(|w| w.iter().copied()).collect();
        for (q, four) in flat.chunks(4).enumerate() {
            let at = 16 * q;
            if four.len() == 4 {
                k.line(format!(
                    "ld.shared.v4.u32 {{{}, {}, {}, {}}}, [{tmp2}+{at}];",
                    four[0], four[1], four[2], four[3]
                ));
            } else {
                k.line(format!(
                    "ld.shared.v2.u32 {{{}, {}}}, [{tmp2}+{at}];",
                    four[0], four[1]
                ));
            }
        }
        if masks.is_some() {
            k.label(&done)?;
        }
        Ok(())
    };
    // Loads the fragments of step `u` of the stage at `off` into buffer `fb` (skipped for idle
    // warps and out-of-bounds token-group pairs; uniform across the warp).
    let load_fragments = |k: &mut KernelBuilder,
                          fb: usize,
                          u: u32,
                          off: Reg,
                          tag: &str,
                          masked: bool|
     -> Result<(), EmitError> {
        let done = format!("SKIP_FR_{tag}");
        let masks = mask.filter(|_| masked);
        if let Some((_, warp_idle, _)) = masks {
            k.line(format!("@{warp_idle} bra {done};"));
        }
        k.line(format!("add.u32 {tmp}, {fa0}, {off};"));
        for (i, frag) in a[fb].iter().enumerate() {
            let at = i as u32 * 512 * ksteps + 512 * u;
            k.line(format!(
                "ld.shared.v4.u32 {{{},{},{},{}}}, [{tmp}+{at}];",
                frag[0], frag[1], frag[2], frag[3]
            ));
        }
        k.line(format!("add.u32 {tmp2}, {fbl}, {off};"));
        for p in 0..(wn / 2) as usize {
            if let Some((active_groups, _, skip_g)) = masks.filter(|_| p > 0) {
                k.line(format!("setp.ge.u32 {skip_g}, {}, {active_groups};", 2 * p));
                k.line(format!("@{skip_g} bra {done};"));
            }
            k.line(format!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{}, {}, {}, {}}}, [{tmp2}+{}];",
                b[fb][2 * p][0],
                b[fb][2 * p][1],
                b[fb][2 * p + 1][0],
                b[fb][2 * p + 1][1],
                p as u32 * 16 * pitch + 32 * u
            ));
        }
        if masks.is_some() {
            k.label(&done)?;
        }
        Ok(())
    };
    // the products of step `u`: a full tile row tile by row tile (the order its scheduling was measured in); a partial
    // tile group by group, a group past `m` and every product of an idle warp skipped (each accumulator is its own
    // chain, so the order moves no bit)
    let mmas = |k: &mut KernelBuilder,
                fb: usize,
                cb: usize,
                u: u32,
                tag: &str,
                masked: bool|
     -> Result<(), EmitError> {
        let done = format!("SKIP_MMA_{tag}");
        let masks = mask.filter(|_| masked);
        if let Some((_, warp_idle, _)) = masks {
            k.line(format!("@{warp_idle} bra {done};"));
        }
        let word = if u < 2 { 0 } else { 1 };
        let select = if u.is_multiple_of(2) { sel } else { sel2 };
        let order: Vec<(usize, usize)> = if masks.is_some() {
            (0..wn as usize)
                .flat_map(|j| (0..row_tiles as usize).map(move |i| (i, j)))
                .collect()
        } else {
            (0..row_tiles as usize)
                .flat_map(|i| (0..wn as usize).map(move |j| (i, j)))
                .collect()
        };
        for (i, j) in order {
            if let Some((active_groups, _, skip_g)) = masks.filter(|_| i == 0 && j > 0) {
                k.line(format!("setp.ge.u32 {skip_g}, {j}, {active_groups};"));
                k.line(format!("@{skip_g} bra {done};"));
            }
            if nv {
                // a step's scale word a side: the four E4M3 bytes of its four blocks
                let step = u as usize;
                k.mma_nvfp4_m16n8k64(
                    acc[i][j],
                    a[fb][i],
                    b[fb][j],
                    sa[cb][i][step],
                    sb[cb][j][step],
                    sel,
                )?;
                continue;
            }
            k.mma_mxfp4_m16n8k64_selected(
                acc[i][j],
                a[fb][i],
                b[fb][j],
                sa[cb][i][word],
                sb[cb][j][word],
                [select, sel],
            )?;
        }
        if masks.is_some() {
            k.label(&done)?;
        }
        Ok(())
    };

    // **a whole tile runs the loop with no mask, the partial last tile its masked copy** (block-uniform): the masked
    // loop's branches cost a whole tile's scheduling (a 1,024-row pass 9 to 13 % slower), so only the tile `m` ends
    // inside pays them
    // (MXFP4 runs the one loop, its labels and registers as they always were)
    let mut tests: Option<(Reg, Reg)> = None;
    if nv {
        let full_tile = pr(&mut k);
        k.line(format!("add.u32 {tmp}, {tok_base}, {tokens};"));
        k.line(format!("setp.le.u32 {full_tile}, {tmp}, {m};"));
        k.line(format!("@!{full_tile} bra MASKED;"));
    }
    let loops: &[(bool, &str)] = if nv {
        &[(false, "F"), (true, "M")]
    } else {
        &[(false, "")]
    };
    for &(masked, sfx) in loops {
        if masked {
            k.label("MASKED")?;
        }
        // Stage 0 in place, the last stage of the ring refilled, stage 0's scales and first fragments read.
        k.line(format!("cp.async.wait_group {};", stages - 2));
        k.line("bar.sync 0;");
        k.line(format!(
            "mov.u32 {stage_reg}, {};",
            (stages - 1) * stage_bytes
        ));
        issue_next(&mut k, stage_reg, &format!("Q{sfx}"))?;
        k.line(format!("mov.u32 {read_off}, 0;"));
        load_scales(&mut k, 0, read_off, &format!("P0{sfx}"), masked)?;
        load_fragments(&mut k, 0, 0, read_off, &format!("P0{sfx}"), masked)?;
        k.line(format!("mov.u32 {cnt}, 0;"));
        let (wrap, again) = *tests.get_or_insert_with(|| (pr(&mut k), pr(&mut k)));
        k.label(&format!("LOOP{sfx}"))?;
        for half in 0..2usize {
            for u in 0..ksteps {
                let fb = (u % 2) as usize;
                let tag = format!("H{half}_U{u}{sfx}");
                if u + 1 < ksteps {
                    load_fragments(&mut k, 1 - fb, u + 1, read_off, &tag, masked)?;
                } else {
                    // every fragment of this stage is in registers: once the next stage has landed, refill this one
                    k.line(format!("cp.async.wait_group {};", stages - 2));
                    k.line("bar.sync 0;");
                    issue_next(&mut k, read_off, &format!("L{half}{sfx}"))?;
                    k.line(format!("add.u32 {read_off}, {read_off}, {stage_bytes};"));
                    k.line(format!("setp.eq.u32 {wrap}, {read_off}, {ring};"));
                    k.line(format!("@{wrap} mov.u32 {read_off}, 0;"));
                    load_scales(&mut k, 1 - half, read_off, &tag, masked)?;
                    load_fragments(&mut k, 1 - fb, 0, read_off, &tag, masked)?;
                }
                mmas(&mut k, fb, half, u, &tag, masked)?;
            }
            k.line(format!("add.u32 {cnt}, {cnt}, 1;"));
            k.line(format!("setp.lt.u32 {again}, {cnt}, {chunks};"));
            if half == 0 {
                k.line(format!("@!{again} bra END{sfx};"));
            } else {
                k.line(format!("@{again} bra LOOP{sfx};"));
            }
        }
        if nv {
            k.label(&format!("END{sfx}"))?;
            if !masked {
                k.line("bra END;");
            }
        }
    }
    k.label("END")?;
    if let Some((_, warp_idle, _)) = mask {
        k.line(format!("@{warp_idle} ret;"));
    }

    if let Some((act_data, act_scale)) = act {
        if let (Some(gate_scale), Some(up_scale)) = (tensor_scale, up_tensor_scale) {
            // the two products as their kernels finish them: row tiles 0 and 1 the gate's, 2 and 3 the up's
            for (tile, row) in acc.iter().enumerate() {
                let scale2 = if tile < 2 { gate_scale } else { up_scale };
                for reg in row.iter().flatten() {
                    k.line(format!("mul.rn.f32 {reg}, {reg}, {scale2};"));
                }
            }
        }
        let epilogue = if nv {
            nvfp4_gated_epilogue
        } else {
            gated_epilogue
        };
        epilogue(
            &mut k,
            &acc,
            &GatedEpilogue {
                gate: fused.unwrap_or(Gate::Silu),
                global: act_global,
                g,
                t,
                wr,
                wc,
                wn,
                row_base,
                tok_base,
                n,
                m,
                act_data,
                act_scale,
            },
        );
        k.line("ret;");
        return k.finish();
    }
    let out = out.ok_or(EmitError::BadOperand(
        "pipelined FP4 product without an output",
    ))?;
    if let Some(scale2) = tensor_scale {
        for reg in acc.iter().flatten().flatten() {
            k.line(format!("mul.rn.f32 {reg}, {reg}, {scale2};"));
        }
    }
    // out[token][row].
    let (row0, row1, tok0, tok1, idx) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (okr0, okr1, okt0, okt1, ok) = (pr(&mut k), pr(&mut k), pr(&mut k), pr(&mut k), pr(&mut k));
    let addr = k.reg(RegClass::B64);
    let tok_warp = r(&mut k);
    k.line(format!("add.u32 {tmp}, {t}, {t};"));
    k.line(format!("add.u32 {tmp}, {tmp}, {tok_base};"));
    k.line(format!("mad.lo.u32 {tok_warp}, {wc}, {}, {tmp};", 8 * wn));
    for (i, row) in acc.iter().enumerate() {
        k.line(format!(
            "mad.lo.u32 {row0}, {wr}, {}, {row_base};",
            16 * row_tiles
        ));
        k.line(format!("add.u32 {row0}, {row0}, {g};"));
        k.line(format!("add.u32 {row0}, {row0}, {};", 16 * i));
        k.line(format!("add.u32 {row1}, {row0}, 8;"));
        k.line(format!("setp.lt.u32 {okr0}, {row0}, {n};"));
        k.line(format!("setp.lt.u32 {okr1}, {row1}, {n};"));
        for (j, c) in row.iter().enumerate() {
            k.line(format!("add.u32 {tok0}, {tok_warp}, {};", 8 * j));
            k.line(format!("add.u32 {tok1}, {tok0}, 1;"));
            k.line(format!("setp.lt.u32 {okt0}, {tok0}, {m};"));
            k.line(format!("setp.lt.u32 {okt1}, {tok1}, {m};"));
            for (value, token, row, okr, okt) in [
                (c[0], tok0, row0, okr0, okt0),
                (c[1], tok1, row0, okr0, okt1),
                (c[2], tok0, row1, okr1, okt0),
                (c[3], tok1, row1, okr1, okt1),
            ] {
                k.line(format!("and.pred {ok}, {okr}, {okt};"));
                k.line(format!("mad.lo.u32 {idx}, {token}, {n}, {row};"));
                emit_output_store(&mut k, bf16_out, idx, addr, out, value, ok);
            }
        }
    }

    k.line("ret;");
    k.finish()
}

/// The registers [`gated_epilogue`] starts from, and the activation it forms.
struct GatedEpilogue {
    gate: Gate,
    /// The global scale each value is divided by before its block is formed (an NVFP4 GeGLU's), `f32` bits.
    global: Option<Reg>,
    g: Reg,
    t: Reg,
    wr: Reg,
    wc: Reg,
    wn: u32,
    row_base: Reg,
    tok_base: Reg,
    n: Reg,
    m: Reg,
    act_data: Reg,
    act_scale: Reg,
}

/// `silu(gate) * up` for each `(gate, up)` pair, every result the bits of `silu_gate_f32`'s. The sigmoid's `1 / e`
/// (`e = 1 + exp(-gate)`, at least one) is the exponent-trick reciprocal refined by Newton steps and the remainder step of the
/// correctly rounded `div.rn.f32`'s fast path, for all pairs together with no branch between them; a
/// `e` of `2^125` or more (a gate below about `-86`, whose quotient is at the edge of the normal range) takes the
/// `div.rn.f32` itself, for every pair of the pass, behind one rarely taken branch.
fn silu_products(k: &mut KernelBuilder, items: &[(Reg, Reg)]) -> Vec<Reg> {
    use super::elementwise::emit_silu_denominator;
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let denominators: Vec<Reg> = items
        .iter()
        .map(|&(x, _)| emit_silu_denominator(k, x))
        .collect();
    let quotients: Vec<Reg> = denominators.iter().map(|_| f(k)).collect();
    let (bits, bad, any, tie) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
    );
    let (seed, negated, t, r, rem) = (k.reg(RegClass::B32), f(k), f(k), f(k), f(k));
    for (e, q) in denominators.iter().zip(&quotients) {
        // a reciprocal from the exponent trick (within 9 %), three Newton steps, then the remainder step
        k.line(format!("mov.b32 {seed}, {e};"));
        k.line(format!("sub.s32 {seed}, 0x7EF311C3, {seed};"));
        k.line(format!("mov.b32 {r}, {seed};"));
        k.line(format!("neg.f32 {negated}, {e};"));
        for _ in 0..3 {
            k.line(format!("fma.rn.f32 {t}, {negated}, {r}, 0f3F800000;"));
            k.line(format!("fma.rn.f32 {r}, {r}, {t}, {r};"));
        }
        k.line(format!("fma.rn.f32 {rem}, {negated}, {r}, 0f3F800000;"));
        k.line(format!("fma.rn.f32 {q}, {r}, {rem}, {r};"));
    }
    for (i, e) in denominators.iter().enumerate() {
        k.line(format!("mov.b32 {bits}, {e};"));
        let target = if i == 0 { any } else { bad };
        k.line(format!("setp.ge.u32 {target}, {bits}, 0x72000000;"));
        // a mantissa of all ones puts the quotient within 2^-48 of a rounding tie, which only an exact reciprocal
        // decides
        k.line(format!("and.b32 {bits}, {bits}, 0x7fffff;"));
        k.line(format!("setp.eq.u32 {tie}, {bits}, 0x7fffff;"));
        k.line(format!("or.pred {target}, {target}, {tie};"));
        if i != 0 {
            k.line(format!("or.pred {any}, {any}, {bad};"));
        }
    }
    k.line(format!("@!{any} bra SILU_DIVIDED;"));
    for (e, q) in denominators.iter().zip(&quotients) {
        k.line(format!("div.rn.f32 {q}, 0f3F800000, {e};"));
    }
    k.label("SILU_DIVIDED").expect("a fresh label");
    items
        .iter()
        .zip(&quotients)
        .map(|(&(x, u), q)| {
            let res = f(k);
            k.line(format!("mul.rn.f32 {res}, {x}, {q};"));
            k.line(format!("mul.rn.f32 {res}, {res}, {u};"));
            res
        })
        .collect()
}

/// The fused product's epilogue: a warp holds 32 output columns (`row_base + 32 wr ..`) of the gate (`acc[0..2]`) and
/// the up product (`acc[2..4]`) for its tokens, a token's 32 columns in the eight lanes of one `t` (lane `4 g + t`
/// holding columns `g`, `g + 8`, `16 + g`, `24 + g`). Each value is `silu(gate) * up` by `silu_gate_f32`'s
/// instructions, or `gelu_tanh(gate) * up` by `gemma4_geglu_f32`'s ([`Gate`]); the block's largest magnitude is the NaN-propagating maximum over the 32 (the same value whatever
/// the order), then scale and codes are `mxfp4_quantize`'s. Byte `g` of the block holds columns `g` (low nibble) and
/// `16 + g` (high), byte `g + 8` columns `g + 8` and `24 + g`; lane `t` (`g = 0`) writes the scale byte.
fn gated_epilogue(k: &mut KernelBuilder, acc: &[Vec<[Reg; 4]>], e: &GatedEpilogue) {
    use super::mxfp4_quantize;
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let (half_n, blocks_n, column, tok_warp, token) = (r(k), r(k), r(k), r(k), r(k));
    let (ok, first) = (pr(k), pr(k));
    let (row_addr, addr, wide) = (rd(k), rd(k), rd(k));
    let (bits, other_bits, other) = (r(k), r(k), f(k));
    let (high, byte) = (r(k), r(k));
    let (zero_low, zero_high) = (pr(k), pr(k));
    let h = k.reg(RegClass::B16);
    k.line(format!("shr.u32 {half_n}, {}, 1;", e.n));
    k.line(format!("shr.u32 {blocks_n}, {}, 5;", e.n));
    // the warp's first column; its code bytes start at column / 2, its scale byte at column / 32
    k.line(format!(
        "mad.lo.u32 {column}, {}, 32, {};",
        e.wr, e.row_base
    ));
    k.line(format!("setp.eq.u32 {first}, {}, 0;", e.g));
    k.line(format!("add.u32 {tok_warp}, {}, {};", e.t, e.t));
    k.line(format!("add.u32 {tok_warp}, {tok_warp}, {};", e.tok_base));
    k.line(format!(
        "mad.lo.u32 {tok_warp}, {}, {}, {tok_warp};",
        e.wc,
        8 * e.wn
    ));
    // per token group: the gate's and the up product's accumulators of the warp's two 16-column tiles
    // The groups run as a loop over one body (unrolled, the epilogue would be far larger than the instruction cache
    // and this phase is latency-bound with eight warps): the accumulators of the next group move into the first
    // group's registers after each pass.
    let (group_token, passes) = (r(k), r(k));
    let again = pr(k);
    let per_pass = (e.wn as usize).min(2);
    k.line(format!("mov.u32 {group_token}, {tok_warp};"));
    k.line(format!("mov.u32 {passes}, 0;"));
    k.label("EPILOGUE").expect("a fresh label");
    {
        // the pass's (gate, up) pairs: [group][pair][tile][row half]
        let mut items = Vec::new();
        #[allow(clippy::needless_range_loop)]
        for group in 0..per_pass {
            for pair in 0..2usize {
                for tile in 0..2usize {
                    for half in 0..2usize {
                        items.push((
                            acc[tile][group][2 * half + pair],
                            acc[2 + tile][group][2 * half + pair],
                        ));
                    }
                }
            }
        }
        let results = match e.gate {
            Gate::Silu => silu_products(k, &items),
            Gate::Gelu => items
                .iter()
                .map(|&(x, u)| {
                    let gelu = super::gemma4_kernels::emit_gelu(k, x);
                    k.line(format!("mul.rn.f32 {gelu}, {gelu}, {u};"));
                    gelu
                })
                .collect(),
        };
        for (group, pair) in
            (0..per_pass).flat_map(|group| (0..2usize).map(move |pair| (group, pair)))
        {
            let at = (group * 2 + pair) * 4;
            let values: Vec<[Reg; 2]> = (0..2)
                .map(|tile| [results[at + tile * 2], results[at + tile * 2 + 1]])
                .collect();
            let av = f(k);
            let magnitude = f(k);
            k.line(format!("abs.f32 {av}, {};", values[0][0]));
            for v in [values[0][1], values[1][0], values[1][1]] {
                k.line(format!("abs.f32 {magnitude}, {v};"));
                k.line(format!("max.NaN.f32 {av}, {av}, {magnitude};"));
            }
            for offset in [4, 8, 16] {
                k.line(format!("mov.b32 {bits}, {av};"));
                k.line(format!(
                    "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
                ));
                k.line(format!("mov.b32 {other}, {other_bits};"));
                k.line(format!("max.NaN.f32 {av}, {av}, {other};"));
            }
            let block = mxfp4_quantize::emit_block_scale(k, av);
            // `v / scale` with the scale a power of two is the product with its exact reciprocal (the bits
            // `(254 - eb) << 23`, `2^-127` for the last byte; a non-finite block's codes are zero whatever they are)
            let inverse = r(k);
            let exact_inverse = pr(k);
            let inverse_f = f(k);
            k.line(format!("sub.u32 {inverse}, 254, {};", block.eb));
            k.line(format!("shl.b32 {inverse}, {inverse}, 23;"));
            k.line(format!("setp.eq.u32 {exact_inverse}, {}, 254;", block.eb));
            k.line(format!("@{exact_inverse} mov.b32 {inverse}, 0x00400000;")); // 2^-127, the subnormal
            k.line(format!("mov.b32 {inverse_f}, {inverse};"));
            k.line(format!(
                "add.u32 {token}, {group_token}, {};",
                8 * group + pair
            ));
            k.line(format!("setp.lt.u32 {ok}, {token}, {};", e.m));
            k.line(format!("mul.wide.u32 {row_addr}, {token}, {half_n};"));
            k.line(format!("add.u64 {row_addr}, {row_addr}, {};", e.act_data));
            k.line(format!("shr.u32 {byte}, {column}, 1;"));
            k.line(format!("add.u32 {byte}, {byte}, {};", e.g));
            k.line(format!("cvt.u64.u32 {wide}, {byte};"));
            k.line(format!("add.u64 {addr}, {row_addr}, {wide};"));
            for (half, at) in [(0usize, 0u32), (1, 8)] {
                // the codes of the columns `g` (low nibble) and `16 + g` (high): the hardware's round to nearest
                // even with saturation at 6 is the thresholds' rule; a zero magnitude keeps no sign
                let (y_low, y_high) = (f(k), f(k));
                k.line(format!(
                    "mul.rn.f32 {y_low}, {}, {inverse_f};",
                    values[0][half]
                ));
                k.line(format!(
                    "mul.rn.f32 {y_high}, {}, {inverse_f};",
                    values[1][half]
                ));
                k.line(format!(
                    "{{ .reg .b8 packed; cvt.rn.satfinite.e2m1x2.f32 packed, {y_high}, {y_low}; cvt.u32.u8 {byte}, packed; }}"
                ));
                k.line(format!("and.b32 {high}, {byte}, 7;"));
                k.line(format!("setp.eq.u32 {zero_low}, {high}, 0;"));
                k.line(format!("and.b32 {high}, {byte}, 0x70;"));
                k.line(format!("setp.eq.u32 {zero_high}, {high}, 0;"));
                k.line(format!("@{zero_low} and.b32 {byte}, {byte}, 0xf7;"));
                k.line(format!("@{zero_high} and.b32 {byte}, {byte}, 0x7f;"));
                k.line(format!("@{} mov.b32 {byte}, 0;", block.nonfinite));
                k.line(format!("cvt.u16.u32 {h}, {byte};"));
                k.line(format!("@{ok} st.global.u8 [{addr}+{at}], {h};"));
            }
            k.line(format!("and.pred {ok}, {ok}, {first};"));
            k.line(format!("mul.wide.u32 {addr}, {token}, {blocks_n};"));
            k.line(format!("add.u64 {addr}, {addr}, {};", e.act_scale));
            k.line(format!("shr.u32 {byte}, {column}, 5;"));
            k.line(format!("cvt.u64.u32 {wide}, {byte};"));
            k.line(format!("add.u64 {addr}, {addr}, {wide};"));
            k.line(format!("cvt.u16.u32 {h}, {};", block.eb));
            k.line(format!("@{ok} st.global.u8 [{addr}], {h};"));
        }
    }
    for set in 0..e.wn as usize - per_pass {
        #[allow(clippy::needless_range_loop)]
        for tile in 0..4usize {
            for lane in 0..4usize {
                k.line(format!(
                    "mov.b32 {}, {};",
                    acc[tile][set][lane],
                    acc[tile][set + per_pass][lane]
                ));
            }
        }
    }
    k.line(format!(
        "add.u32 {group_token}, {group_token}, {};",
        8 * per_pass
    ));
    k.line(format!("add.u32 {passes}, {passes}, 1;"));
    k.line(format!(
        "setp.lt.u32 {again}, {passes}, {};",
        e.wn as usize / per_pass
    ));
    k.line(format!("@{again} bra EPILOGUE;"));
}

/// [`gated_epilogue`] for NVFP4: `silu(gate) * up` quantised as `nvfp4_silu_quantize_f32` quantises it, on registers.
/// A warp's two sixteen-column tiles of a token are two NVFP4 blocks; lane `g` holds columns `g` and `g + 8` of
/// each, so a block's sixteen values are eight lanes' two registers: the block's largest magnitude is the lane's
/// own two and the butterfly over the eight lanes (`max.NaN`, whose order moves no bit), the scale is formed in
/// every lane by the quantiser's own instructions (`amax / 6` to an unsigned E4M3, back to `f32`), each value is
/// divided by it and counted against the seven thresholds, and byte `g` of the block is this lane's two codes.
fn nvfp4_gated_epilogue(k: &mut KernelBuilder, acc: &[Vec<[Reg; 4]>], e: &GatedEpilogue) {
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let (half_n, blocks_n, column, tok_warp, token) = (r(k), r(k), r(k), r(k), r(k));
    let (ok, first, ok_first) = (pr(k), pr(k), pr(k));
    let (row_addr, addr, wide) = (rd(k), rd(k), rd(k));
    let (bits, other_bits, other) = (r(k), r(k), f(k));
    let (byte, offset) = (r(k), r(k));
    let h = k.reg(RegClass::B16);
    k.line(format!("shr.u32 {half_n}, {}, 1;", e.n));
    k.line(format!("shr.u32 {blocks_n}, {}, 4;", e.n));
    // the warp's first column; a block's code bytes start at column / 2, its scale byte at column / 16
    k.line(format!(
        "mad.lo.u32 {column}, {}, 32, {};",
        e.wr, e.row_base
    ));
    k.line(format!("setp.eq.u32 {first}, {}, 0;", e.g));
    k.line(format!("add.u32 {tok_warp}, {}, {};", e.t, e.t));
    k.line(format!("add.u32 {tok_warp}, {tok_warp}, {};", e.tok_base));
    k.line(format!(
        "mad.lo.u32 {tok_warp}, {}, {}, {tok_warp};",
        e.wc,
        8 * e.wn
    ));
    let (group_token, passes) = (r(k), r(k));
    let again = pr(k);
    let per_pass = (e.wn as usize).min(2);
    k.line(format!("mov.u32 {group_token}, {tok_warp};"));
    k.line(format!("mov.u32 {passes}, 0;"));
    k.label("EPILOGUE").expect("a fresh label");
    {
        // the pass's (gate, up) pairs: [group][pair][tile][row half], as `gated_epilogue` orders them
        let mut items = Vec::new();
        #[allow(clippy::needless_range_loop)]
        for group in 0..per_pass {
            for pair in 0..2usize {
                for tile in 0..2usize {
                    for half in 0..2usize {
                        items.push((
                            acc[tile][group][2 * half + pair],
                            acc[2 + tile][group][2 * half + pair],
                        ));
                    }
                }
            }
        }
        let results: Vec<Reg> = match e.gate {
            Gate::Silu => silu_products(k, &items),
            Gate::Gelu => items
                .iter()
                .map(|&(x, u)| {
                    let gelu = super::gemma4_kernels::emit_gelu(k, x);
                    k.line(format!("mul.rn.f32 {gelu}, {gelu}, {u};"));
                    gelu
                })
                .collect(),
        };
        if let Some(global) = e.global {
            let divisor = f(k);
            k.line(format!("mov.b32 {divisor}, {global};"));
            for value in &results {
                k.line(format!("div.rn.f32 {value}, {value}, {divisor};"));
            }
        }
        for (group, pair) in
            (0..per_pass).flat_map(|group| (0..2usize).map(move |pair| (group, pair)))
        {
            let at = (group * 2 + pair) * 4;
            k.line(format!(
                "add.u32 {token}, {group_token}, {};",
                8 * group + pair
            ));
            k.line(format!("setp.lt.u32 {ok}, {token}, {};", e.m));
            k.line(format!("and.pred {ok_first}, {ok}, {first};"));
            k.line(format!("mul.wide.u32 {row_addr}, {token}, {half_n};"));
            k.line(format!("add.u64 {row_addr}, {row_addr}, {};", e.act_data));
            for tile in 0..2usize {
                // one block: columns `column + 16 tile ..`, this lane's `g` and `g + 8`
                let values = [results[at + tile * 2], results[at + tile * 2 + 1]];
                let (av, magnitude) = (f(k), f(k));
                k.line(format!("abs.f32 {av}, {};", values[0]));
                k.line(format!("abs.f32 {magnitude}, {};", values[1]));
                k.line(format!("max.NaN.f32 {av}, {av}, {magnitude};"));
                for lanes in [4, 8, 16] {
                    k.line(format!("mov.b32 {bits}, {av};"));
                    k.line(format!(
                        "shfl.sync.bfly.b32 {other_bits}, {bits}, {lanes}, 0x1f, 0xffffffff;"
                    ));
                    k.line(format!("mov.b32 {other}, {other_bits};"));
                    k.line(format!("max.NaN.f32 {av}, {av}, {other};"));
                }
                // the scale: `nvfp4_silu_quantize_f32`'s instructions
                let (ab, field, nonfinite) = (r(k), r(k), pr(k));
                k.line(format!("mov.b32 {ab}, {av};"));
                k.line(format!("shr.u32 {field}, {ab}, 23;"));
                k.line(format!("and.b32 {field}, {field}, 255;"));
                k.line(format!("setp.eq.u32 {nonfinite}, {field}, 255;"));
                let (raw, byte16, scale_byte, half2, lo_half, scale) = (
                    f(k),
                    k.reg(RegClass::B16),
                    r(k),
                    r(k),
                    k.reg(RegClass::B16),
                    f(k),
                );
                let hi_half = k.reg(RegClass::B16);
                k.line(format!("div.rn.f32 {raw}, {av}, 0f40C00000;"));
                k.line(format!("@{nonfinite} mov.b32 {raw}, 0;"));
                k.line(format!(
                    "cvt.rn.satfinite.e4m3x2.f32 {byte16}, 0f00000000, {raw};"
                ));
                k.line(format!("cvt.u32.u16 {scale_byte}, {byte16};"));
                k.line(format!("and.b32 {scale_byte}, {scale_byte}, 255;"));
                k.line(format!("cvt.rn.f16x2.e4m3x2 {half2}, {byte16};"));
                k.line(format!("mov.b32 {{{lo_half}, {hi_half}}}, {half2};"));
                k.line(format!("cvt.f32.f16 {scale}, {lo_half};"));
                let zero_scale = pr(k);
                k.line(format!("setp.eq.f32 {zero_scale}, {scale}, 0f00000000;"));
                k.line(format!("@{nonfinite} mov.b32 {scale_byte}, 127;"));
                let codes: Vec<Reg> = values
                    .iter()
                    .map(|v| {
                        let (y, a) = (f(k), f(k));
                        k.line(format!("div.rn.f32 {y}, {v}, {scale};"));
                        k.line(format!("@{zero_scale} mov.b32 {y}, 0;"));
                        k.line(format!("@{nonfinite} mov.b32 {y}, 0;"));
                        k.line(format!("abs.f32 {a}, {y};"));
                        let (code, passed) = (r(k), pr(k));
                        k.line(format!("mov.b32 {code}, 0;"));
                        for (threshold, inclusive) in super::mxfp4_quantize::THRESHOLDS {
                            let cmp = if inclusive { "ge" } else { "gt" };
                            k.line(format!("setp.{cmp}.f32 {passed}, {a}, {threshold};"));
                            k.line(format!("@{passed} add.u32 {code}, {code}, 1;"));
                        }
                        let (negative, nonzero) = (pr(k), pr(k));
                        k.line(format!("setp.lt.f32 {negative}, {y}, 0f00000000;"));
                        k.line(format!("setp.ne.u32 {nonzero}, {code}, 0;"));
                        k.line(format!("and.pred {negative}, {negative}, {nonzero};"));
                        k.line(format!("@{negative} or.b32 {code}, {code}, 8;"));
                        code
                    })
                    .collect();
                // byte `g` of the block: column `g` in the low nibble, `g + 8` in the high
                k.line(format!("shl.b32 {byte}, {}, 4;", codes[1]));
                k.line(format!("or.b32 {byte}, {byte}, {};", codes[0]));
                k.line(format!("shr.u32 {offset}, {column}, 1;"));
                k.line(format!("add.u32 {offset}, {offset}, {};", e.g));
                k.line(format!("cvt.u64.u32 {wide}, {offset};"));
                k.line(format!("add.u64 {addr}, {row_addr}, {wide};"));
                k.line(format!("cvt.u16.u32 {h}, {byte};"));
                k.line(format!("@{ok} st.global.u8 [{addr}+{}], {h};", 8 * tile));
                k.line(format!("mul.wide.u32 {addr}, {token}, {blocks_n};"));
                k.line(format!("add.u64 {addr}, {addr}, {};", e.act_scale));
                k.line(format!("shr.u32 {offset}, {column}, 4;"));
                k.line(format!("cvt.u64.u32 {wide}, {offset};"));
                k.line(format!("add.u64 {addr}, {addr}, {wide};"));
                k.line(format!("cvt.u16.u32 {h}, {scale_byte};"));
                k.line(format!("@{ok_first} st.global.u8 [{addr}+{tile}], {h};"));
            }
        }
    }
    for set in 0..e.wn as usize - per_pass {
        #[allow(clippy::needless_range_loop)]
        for tile in 0..4usize {
            for lane in 0..4usize {
                k.line(format!(
                    "mov.b32 {}, {};",
                    acc[tile][set][lane],
                    acc[tile][set + per_pass][lane]
                ));
            }
        }
    }
    k.line(format!(
        "add.u32 {group_token}, {group_token}, {};",
        8 * per_pass
    ));
    k.line(format!("add.u32 {passes}, {passes}, 1;"));
    k.line(format!(
        "setp.lt.u32 {again}, {passes}, {};",
        e.wn as usize / per_pass
    ));
    k.line(format!("@{again} bra EPILOGUE;"));
}

/// The launch of [`mxfp4_w4a4_gemm_pipelined`] built with `tokens`, `stages` and `ksteps`.
///
/// # Errors
/// As [`launch_config_tiled`], and a `K` that is not a multiple of `64 * ksteps`.
pub fn launch_config_pipelined(
    k: u32,
    n: u32,
    m: u32,
    tokens: u32,
    stages: u32,
    ksteps: u32,
) -> Result<LaunchConfig, GemmShapeRefusal> {
    if !k.is_multiple_of(64 * ksteps) {
        return Err(GemmShapeRefusal::KNotAMultipleOf128(k));
    }
    let mut config = launch_config_tiled(k, n, m)?;
    config.grid[0] = m.div_ceil(tokens);
    let bytes = pipelined_shared_bytes(tokens, stages, ksteps);
    if bytes > 48 * 1024 {
        config.dynamic_shared_bytes = bytes;
    }
    Ok(config)
}

/// The launch of [`nvfp4_w4a4_gemm_pipelined`] built with `tokens` and `stages`.
///
/// # Errors
/// As [`launch_config_pipelined`] at two steps a stage.
pub fn launch_config_nvfp4_pipelined(
    k: u32,
    n: u32,
    m: u32,
    tokens: u32,
    stages: u32,
) -> Result<LaunchConfig, GemmShapeRefusal> {
    let mut config = launch_config_pipelined(k, n, m, tokens, stages, 2)?;
    let bytes = nvfp4_pipelined_shared_bytes(tokens, stages);
    config.dynamic_shared_bytes = if bytes > 48 * 1024 { bytes } else { 0 };
    Ok(config)
}

/// The launch of [`nvfp4_w4a4_gemm_pipelined_silu`] (and of its GeGLU twin, [`nvfp4_w4a4_gemm_pipelined_geglu`]) built
/// with `tokens` and `stages`: as
/// [`launch_config_nvfp4_pipelined`], a block 64 output columns.
///
/// # Errors
/// As [`launch_config_nvfp4_pipelined`], and an `N` that is not a multiple of 64.
pub fn launch_config_nvfp4_pipelined_silu(
    k: u32,
    n: u32,
    m: u32,
    tokens: u32,
    stages: u32,
) -> Result<LaunchConfig, GemmShapeRefusal> {
    if !n.is_multiple_of(64) {
        return Err(GemmShapeRefusal::NNotAMultipleOf64(n));
    }
    let mut config = launch_config_nvfp4_pipelined(k, n, m, tokens, stages)?;
    config.grid[1] = n / 64;
    Ok(config)
}

/// The launch of [`mxfp4_w4a4_gemm_pipelined_silu`] built with `tokens`, `stages` and `ksteps`: as
/// [`launch_config_pipelined`], a block 64 output columns.
///
/// # Errors
/// As [`launch_config_pipelined`], and an `N` that is not a multiple of 64 ([`GemmShapeRefusal::NNotAMultipleOf64`]).
pub fn launch_config_pipelined_silu(
    k: u32,
    n: u32,
    m: u32,
    tokens: u32,
    stages: u32,
    ksteps: u32,
) -> Result<LaunchConfig, GemmShapeRefusal> {
    if !n.is_multiple_of(64) {
        return Err(GemmShapeRefusal::NNotAMultipleOf64(n));
    }
    let mut config = launch_config_pipelined(k, n, m, tokens, stages, ksteps)?;
    config.grid[1] = n / 64;
    Ok(config)
}

/// The launch of `mxfp4_w4a4_gemm_tiled`: the shape rules of [`launch_config`] with `K` a multiple of 128.
///
/// # Errors
/// [`GemmShapeRefusal`] as [`launch_config`], or [`GemmShapeRefusal::KNotAMultipleOf128`].
pub fn launch_config_tiled(k: u32, n: u32, m: u32) -> Result<LaunchConfig, GemmShapeRefusal> {
    if !k.is_multiple_of(128) {
        return Err(GemmShapeRefusal::KNotAMultipleOf128(k));
    }
    let mut config = launch_config(k, n, m)?;
    config.grid = [m.div_ceil(TILED_TOKENS), n.div_ceil(TILED_ROWS), 1];
    config.block = [256, 1, 1];
    Ok(config)
}

/// The launch of `mxfp4_w4a4_gemm_deep(.., unroll)`: [`launch_config`] with `K / 64` a multiple of `unroll`; an NVFP4
/// product's `K` a multiple of 128 too (its scales are tile-major blocks of two steps, so a row's second eight scale
/// bytes of a step pair lie 64 bytes on: a `K` of 64 would read past the plane).
///
/// # Errors
/// [`GemmShapeRefusal`] as [`launch_config`], [`GemmShapeRefusal::KNotAMultipleOf128`] (NVFP4), or
/// [`GemmShapeRefusal::StepsNotAMultiple`].
pub fn launch_config_deep(
    k: u32,
    n: u32,
    m: u32,
    unroll: u32,
    nvfp4: bool,
) -> Result<LaunchConfig, GemmShapeRefusal> {
    let config = launch_config(k, n, m)?;
    if nvfp4 && !k.is_multiple_of(128) {
        return Err(GemmShapeRefusal::KNotAMultipleOf128(k));
    }
    if !(k / 64).is_multiple_of(unroll.max(1)) {
        return Err(GemmShapeRefusal::StepsNotAMultiple(k / 64, unroll));
    }
    Ok(config)
}

#[cfg(test)]
mod wide_tests {
    use super::*;

    #[test]
    fn the_wide_kernels_build_for_one_to_eight_groups_and_refuse_others() {
        for groups in 1..=8 {
            let kernel = mxfp4_w4a4_gemm_wide(Target::Sm121a, groups).unwrap();
            assert_eq!(kernel.descriptor.bounds.exact_block, Some([128, 1, 1]));
        }
        assert!(mxfp4_w4a4_gemm_wide(Target::Sm121a, 0).is_err());
        assert!(mxfp4_w4a4_gemm_wide(Target::Sm121a, 9).is_err());
        assert!(mxfp4_w4a4_gemm_wide(Target::Sm86, 4).is_err());
    }

    #[test]
    fn the_fused_kernel_builds() {
        for (tokens, stages, ksteps) in [(128, 3, 2), (64, 3, 4), (64, 3, 2)] {
            let kernel =
                mxfp4_w4a4_gemm_pipelined_silu(Target::Sm121a, tokens, stages, ksteps).unwrap();
            // the epilogue divides branch-free: no `div.rn.f32` by a block scale, the conversion in hardware
            assert!(kernel.image.text().contains("cvt.rn.satfinite.e2m1x2.f32"));
        }
    }

    #[test]
    fn the_pipelined_kernel_builds_its_shapes_and_refuses_others() {
        for (tokens, stages, ksteps, rows) in
            [(128, 3, 2, 2), (128, 3, 2, 1), (64, 3, 4, 2), (64, 2, 2, 4)]
        {
            let kernel =
                mxfp4_w4a4_gemm_pipelined(Target::Sm121a, tokens, stages, ksteps, rows).unwrap();
            assert_eq!(kernel.descriptor.bounds.exact_block, Some([256, 1, 1]));
        }
        // 32 tokens, 3 steps, 8 row tiles, one stage, and a ring past 99 KB
        assert!(mxfp4_w4a4_gemm_pipelined(Target::Sm121a, 32, 3, 2, 1).is_err());
        assert!(mxfp4_w4a4_gemm_pipelined(Target::Sm121a, 64, 3, 3, 1).is_err());
        assert!(mxfp4_w4a4_gemm_pipelined(Target::Sm121a, 64, 3, 2, 8).is_err());
        assert!(mxfp4_w4a4_gemm_pipelined(Target::Sm121a, 64, 1, 2, 1).is_err());
        assert!(mxfp4_w4a4_gemm_pipelined(Target::Sm121a, 128, 3, 4, 1).is_err());
        assert!(mxfp4_w4a4_gemm_pipelined(Target::Sm86, 128, 3, 2, 2).is_err());
        let launch = launch_config_pipelined(5120, 17_408, 256, 128, 3, 2).unwrap();
        assert_eq!(launch.grid, [2, 136, 1]);
        assert_eq!(
            launch.dynamic_shared_bytes,
            pipelined_shared_bytes(128, 3, 2)
        );
        assert_eq!(
            launch_config_pipelined(384, 64, 200, 64, 3, 4),
            Err(GemmShapeRefusal::KNotAMultipleOf128(384))
        );
    }

    #[test]
    fn the_tiled_kernel_builds_and_its_launch_covers_tokens_and_rows() {
        let kernel = mxfp4_w4a4_gemm_tiled(Target::Sm121a).unwrap();
        assert_eq!(kernel.descriptor.bounds.exact_block, Some([256, 1, 1]));
        assert!(mxfp4_w4a4_gemm_tiled(Target::Sm86).is_err());
        let launch = launch_config_tiled(5120, 17_408, 256).unwrap();
        assert_eq!(launch.grid, [4, 136, 1]);
        assert_eq!(launch.block, [256, 1, 1]);
        assert_eq!(
            launch_config_tiled(192, 64, 8),
            Err(GemmShapeRefusal::KNotAMultipleOf128(192))
        );
    }

    #[test]
    fn the_wide_launch_covers_tokens_and_rows() {
        let launch = launch_config_wide(5120, 17_408, 256, 8).unwrap();
        assert_eq!(launch.grid, [272, 4, 1]);
        assert_eq!(launch.block, [128, 1, 1]);
        assert_eq!(
            launch_config_wide(192, 64, 8, 2),
            Err(GemmShapeRefusal::KNotAMultipleOf128(192))
        );
        assert_eq!(token_groups(1), 1);
        assert_eq!(token_groups(9), 2);
        assert_eq!(token_groups(17), 4);
        assert_eq!(token_groups(200), 8);
    }
}
