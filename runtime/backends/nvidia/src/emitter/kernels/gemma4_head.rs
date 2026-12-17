// =============================================================================
// File: gemma4_head.rs
// Description: Gemma 4's tied head, bit for bit the CPU Gemma 4 oracle's: the output norm quantised to the activation
//              blocks of 256 a Q6_K product reads, and the file's Q6_K word table against them (dp4a), its weights
//              interleaved once at the load so a warp's load is one contiguous run; the token embedding's gather reads
//              the same one copy of the word table.
// Example: gemma4_q6_k_gemv(Target::Sm86, 1)?
// =============================================================================

//! **Arithmetic** (the CPU oracle's, `tenta_backend_cpu::gemma4_oracle::q6_k_product`, ADR-0016 amendment of
//! 2026-12-02):
//! - An activation block of 256 values has the scale `amax / 127` and the codes `clamp(rni(x * (127 / amax)), -127,
//!   127)`, the `Q4_0` product's rule over a wider block, and keeps the sum of every sixteen consecutive codes. A block of
//!   zeros has scale 0 and codes 0; a block that holds an infinity or a NaN gets a NaN scale and codes 0.
//! - A weight block is the file's `block_q6_K`: 256 six-bit codes `q` (0..63, the value plus 32), sixteen signed scales
//!   `sc` of sixteen codes, and an `f16` scale `d`.
//! - A block's integer `S = sum_s sc_s * (sum q x - 32 sum x)` over its sixteen sub-blocks is exact in any order.
//! - An output is `total = +0`; for each block in order, `total = total + x_scale * (d * f32(S))`. Every operation is
//!   `.rn` and none is fused.
//!
//! **Layouts.**
//! - Weights, interleaved once at the load ([`q6_k_interleave`]): rows in groups of 32, one 6,720-byte record a group and
//!   block, the 32 rows' bytes of each 16-byte piece side by side: the eight pieces of the low bits (`ql`), the four of
//!   the high bits (`qh`), then the scales and the `d`s. A warp's lane is a row, so its load of a piece is 512
//!   contiguous bytes. The bytes are the file's, moved; a group past the last row is zeros.
//! - Activation codes row-major bytes, `K` a row; the scales `f32`, `K / 256` a row; the sums `i32`, `K / 16` a row.

use super::gemma4_kernels::{ROW_THREADS, emit_inverse, emit_row_squares, emit_thread, regs};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};
use tenta_quant::Q6_K_BLOCK_BYTES;

/// Rows of an interleaved group, one a lane.
const GROUP_ROWS: usize = 32;
/// Bytes of an interleaved group's block.
const GROUP_BLOCK_BYTES: usize = GROUP_ROWS * Q6_K_BLOCK_BYTES;
/// Where a group block's high bits, scales and `d`s begin.
const HIGH_AT: usize = 8 * 512;
const SCALES_AT: usize = HIGH_AT + 4 * 512;
const D_AT: usize = SCALES_AT + 512;

/// The most tokens [`gemma4_q6_k_gemv`] is built for.
pub const HEAD_MOST_TOKENS: u32 = 16;

/// The most tokens [`gemma4_q6_k_gemv`] reads straight from the activations; past them a block stages each step's
/// codes, sums and scales of every token in shared memory first (a lane holding a pointer a token runs out of
/// registers).
const HEAD_DIRECT_TOKENS: u32 = 8;
/// Bytes of a staged step: 16 tokens' 256 codes, then their sixteen sums, then their scales.
const STAGE_SUMS_AT: u32 = HEAD_MOST_TOKENS * 256;
const STAGE_SCALES_AT: u32 = STAGE_SUMS_AT + HEAD_MOST_TOKENS * 64;
const STAGE_BYTES: u32 = STAGE_SCALES_AT + HEAD_MOST_TOKENS * 4;

/// Rows of a block of [`gemma4_q6_k_gemv`]: four warps of 32.
const HEAD_BLOCK_ROWS: u32 = 128;

/// **The bytes [`q6_k_interleave`] lays `rows` rows of `columns` columns out in**: whole groups of 32 rows, the last one
/// padded.
#[must_use]
pub const fn interleaved_bytes(rows: usize, columns: usize) -> usize {
    rows.div_ceil(GROUP_ROWS) * (columns / 256) * GROUP_BLOCK_BYTES
}

/// **The weights of a `Q6_K` plane as [`gemma4_q6_k_gemv`] reads them**: `rows` rows of `columns` columns (a multiple of
/// 256) in the file's blocks, row-major, interleaved by groups of 32 rows (the module's layout). `None` for a plane of
/// another size or a block whose `d` is not finite (the CPU refuses such a block at the load).
#[must_use]
pub fn q6_k_interleave(plane: &[u8], rows: usize, columns: usize) -> Option<Vec<u8>> {
    let steps = columns / 256;
    if columns == 0
        || !columns.is_multiple_of(256)
        || plane.len() != rows.checked_mul(steps)?.checked_mul(Q6_K_BLOCK_BYTES)?
    {
        return None;
    }
    let mut out = vec![0_u8; interleaved_bytes(rows, columns)];
    for (index, block) in plane.as_chunks::<Q6_K_BLOCK_BYTES>().0.iter().enumerate() {
        // an `f16` whose exponent field is all ones is an infinity or a NaN
        if u16::from_le_bytes([block[208], block[209]]) & 0x7c00 == 0x7c00 {
            return None;
        }
        let (row, step) = (index / steps, index % steps);
        let (group, lane) = (row / GROUP_ROWS, row % GROUP_ROWS);
        let record = &mut out[(group * steps + step) * GROUP_BLOCK_BYTES..][..GROUP_BLOCK_BYTES];
        // the file's block: `ql` 128 bytes, `qh` 64, the scales 16, `d` 2
        for piece in 0..12 {
            let to = piece * 512 + lane * 16;
            record[to..to + 16].copy_from_slice(&block[piece * 16..piece * 16 + 16]);
        }
        record[SCALES_AT + lane * 16..][..16].copy_from_slice(&block[192..208]);
        record[D_AT + lane * 2..][..2].copy_from_slice(&block[208..210]);
    }
    Some(out)
}

/// Builds `gemma4_norm_q6_f32(x, gain, x_codes, x_scales, x_sums, w, eps)`: each row of `x` (`w` values, a multiple of
/// 256) normed with `gain` by the crate's tree order and quantised to the activation blocks of 256 (the module's
/// arithmetic); the normed row is not stored. Thread `t` holds the elements `t + 256 j`, so block `j` is the whole thread
/// block at turn `j`. Block `(256, 1, 1)`, grid `(rows, 1, 1)` ([`super::gemma4_kernels::row_launch_config`]).
///
/// # Errors
/// Only a builder error.
pub fn gemma4_norm_q6_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "gemma4_norm_q6_f32")?;
    k.exact_block([ROW_THREADS, 1, 1])?;
    // the norm's warp sums at 0, the block's warp maxima at 32
    k.shared(64, 0);
    for name in ["x", "gain", "x_codes", "x_scales", "x_sums"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("w", ArgKind::U32)?;
    k.param("eps", ArgKind::F32)?;
    let (x, gain, codes, scales, sums) = (
        k.ld_param("x")?,
        k.ld_param("gain")?,
        k.ld_param("x_codes")?,
        k.ld_param("x_scales")?,
        k.ld_param("x_sums")?,
    );
    let (w, eps) = (k.ld_param("w")?, k.ld_param("eps")?);
    let (tid, lane, wid) = emit_thread(&mut k);
    let r = regs(&mut k, RegClass::B32, 8);
    let (row, i, block, bits, field, q, sum, other) =
        (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
    let smem_at = k.reg(RegClass::B32);
    let at = k.reg(RegClass::B64);
    let f = regs(&mut k, RegClass::F32, 6);
    let (v, g, amax, peer, inverse127, scale) = (f[0], f[1], f[2], f[3], f[4], f[5]);
    let p = regs(&mut k, RegClass::Pred, 6);
    let (more, nonfinite, zero, leader, first, sixteenth) = (p[0], p[1], p[2], p[3], p[4], p[5]);
    let half = k.reg(RegClass::B16);
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    let (base, partial) = emit_row_squares(&mut k, x, row, tid, w, None)?;
    let inverse = emit_inverse(&mut k, partial, lane, wid, w, eps, 0);
    k.line(format!("setp.eq.u32 {leader}, {lane}, 0;"));
    k.line(format!("setp.eq.u32 {first}, {tid}, 0;"));
    k.line(format!("and.b32 {other}, {tid}, 15;"));
    k.line(format!("setp.eq.u32 {sixteenth}, {other}, 0;"));
    k.line(format!("mov.u32 {i}, {tid};"));
    k.line(format!("mov.u32 {block}, 0;"));
    k.label("QUANTISE")?;
    k.line(format!("mad.wide.u32 {at}, {i}, 4, {base};"));
    k.line(format!("ld.global.f32 {v}, [{at}];"));
    k.line(format!("mad.wide.u32 {at}, {i}, 4, {gain};"));
    k.line(format!("ld.global.nc.f32 {g}, [{at}];"));
    k.line(format!("mul.rn.f32 {v}, {v}, {inverse};"));
    k.line(format!("mul.rn.f32 {v}, {v}, {g};"));
    // the block's largest magnitude: the warps' by the butterfly, then the eight (a NaN wins every maximum)
    k.line(format!("abs.f32 {amax}, {v};"));
    for offset in [16, 8, 4, 2, 1] {
        k.line(format!(
            "shfl.sync.bfly.b32 {peer}, {amax}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("max.NaN.f32 {amax}, {amax}, {peer};"));
    }
    k.line(format!("mov.u32 {smem_at}, smem;"));
    k.line(format!("mad.lo.u32 {smem_at}, {wid}, 4, {smem_at};"));
    k.line(format!("@{leader} st.shared.f32 [{smem_at}+32], {amax};"));
    k.line("bar.sync 0;");
    k.line(format!("mov.u32 {smem_at}, smem;"));
    for word in 0..8 {
        k.line(format!(
            "ld.shared.f32 {peer}, [{smem_at}+{}];",
            32 + 4 * word
        ));
        k.line(format!("max.NaN.f32 {amax}, {amax}, {peer};"));
    }
    // every thread has read the maxima before the next block writes them
    k.line("bar.sync 0;");
    k.line(format!("mov.b32 {bits}, {amax};"));
    k.line(format!("shr.u32 {field}, {bits}, 23;"));
    k.line(format!("and.b32 {field}, {field}, 255;"));
    k.line(format!("setp.eq.u32 {nonfinite}, {field}, 255;"));
    k.line(format!("setp.eq.f32 {zero}, {amax}, 0f00000000;"));
    // the CPU's order: the inverse 127 / amax, the code x * inverse, the scale amax / 127
    k.line(format!("div.rn.f32 {inverse127}, 0f42FE0000, {amax};"));
    k.line(format!("mul.rn.f32 {v}, {v}, {inverse127};"));
    k.line(format!("cvt.rni.s32.f32 {q}, {v};"));
    k.line(format!("max.s32 {q}, {q}, -127;"));
    k.line(format!("min.s32 {q}, {q}, 127;"));
    k.line(format!("@{zero} mov.u32 {q}, 0;"));
    k.line(format!("@{nonfinite} mov.u32 {q}, 0;"));
    k.line(format!("div.rn.f32 {scale}, {amax}, 0f42FE0000;"));
    k.line(format!("@{zero} mov.b32 {scale}, 0f00000000;"));
    k.line(format!("@{nonfinite} mov.b32 {scale}, 0f7FC00000;"));
    // the sum of each sixteen consecutive codes: threads 16 s .. 16 s + 15 of one warp
    k.line(format!("mov.u32 {sum}, {q};"));
    for offset in [8, 4, 2, 1] {
        k.line(format!(
            "shfl.sync.bfly.b32 {other}, {sum}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("add.s32 {sum}, {sum}, {other};"));
    }
    // code `row * w + i`, scale `row * w / 256 + block`, sum `(row * w + i) / 16`
    k.line(format!("mad.lo.u32 {bits}, {row}, {w}, {i};"));
    k.line(format!("cvt.u64.u32 {at}, {bits};"));
    k.line(format!("add.u64 {at}, {at}, {codes};"));
    k.line(format!("cvt.u16.u32 {half}, {q};"));
    k.line(format!("st.global.u8 [{at}], {half};"));
    k.line(format!("shr.u32 {field}, {bits}, 4;"));
    k.line(format!("mad.wide.u32 {at}, {field}, 4, {sums};"));
    k.line(format!("@{sixteenth} st.global.s32 [{at}], {sum};"));
    k.line(format!("shr.u32 {field}, {bits}, 8;"));
    k.line(format!("mad.wide.u32 {at}, {field}, 4, {scales};"));
    k.line(format!("@{first} st.global.f32 [{at}], {scale};"));
    k.line(format!("add.u32 {block}, {block}, 1;"));
    k.line(format!("add.u32 {i}, {i}, {ROW_THREADS};"));
    k.line(format!("setp.lt.u32 {more}, {i}, {w};"));
    k.line(format!("@{more} bra QUANTISE;"));
    k.line("ret;");
    k.finish()
}

/// Builds `gemma4_q6_k_gemv_t{tokens}(w, x_codes, x_scales, x_sums, out, k, n, m)`: the product of `n` rows of the
/// interleaved `Q6_K` plane ([`q6_k_interleave`]) by `m <= tokens` tokens of `k` columns (a multiple of 256),
/// `out[token][row]`, the module's arithmetic.
///
/// A lane answers one row and walks its blocks in order, every token's total in a register. A block's four
/// quarter-pieces of codes each serve four sub-blocks; each token's sixteen codes of a sub-block are one broadcast
/// load: from the activations up to [`HEAD_DIRECT_TOKENS`] tokens, past them from the step's copy the block stages in
/// shared memory (`cp.async`, the next step's while this one is computed), so one walk of the table serves sixteen
/// tokens. A token past `m` reads the last one and stores nothing; a row past `n` reads the zeros of its group (a warp
/// wholly past `n` the last group's, staged) and stores nothing. Block `(128, 1, 1)`, grid [`head_launch_config`]; `w`,
/// `x_codes` and `x_sums` 16-byte aligned.
///
/// # Errors
/// A token count outside `1..=HEAD_MOST_TOKENS`, or a builder error.
#[allow(clippy::too_many_lines)]
pub fn gemma4_q6_k_gemv(target: Target, tokens: u32) -> Result<PtxKernel, EmitError> {
    if !(1..=HEAD_MOST_TOKENS).contains(&tokens) {
        return Err(EmitError::BadOperand(
            "a Q6_K matrix-vector product of 1 to 16 tokens",
        ));
    }
    let staged = tokens > HEAD_DIRECT_TOKENS;
    let mut k = KernelBuilder::new(target, &format!("gemma4_q6_k_gemv_t{tokens}"))?;
    k.exact_block([HEAD_BLOCK_ROWS, 1, 1])?;
    if staged {
        k.shared(2 * STAGE_BYTES, 0);
    }
    for name in ["w", "x_codes", "x_scales", "x_sums", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (weights, x_codes, x_scales, x_sums, out) = (
        k.ld_param("w")?,
        k.ld_param("x_codes")?,
        k.ld_param("x_scales")?,
        k.ld_param("x_sums")?,
        k.ld_param("out")?,
    );
    let (kk, n, m) = (k.ld_param("k")?, k.ld_param("n")?, k.ld_param("m")?);
    let r = regs(&mut k, RegClass::B32, 7);
    let (tid, lane, row, steps, b, tmp, last) = (r[0], r[1], r[2], r[3], r[4], r[5], r[6]);
    let (done, again, ok) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
    );
    let (record, d_at, at) = (
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    k.line(format!("setp.eq.u32 {done}, {m}, 0;"));
    k.line(format!("@{done} ret;"));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!(
        "mad.lo.u32 {row}, {row}, {HEAD_BLOCK_ROWS}, {tid};"
    ));
    if !staged {
        // a warp wholly past `n` has nothing to answer (a staging warp stays for the block's barriers)
        k.line(format!("sub.u32 {tmp}, {row}, {lane};"));
        k.line(format!("setp.ge.u32 {done}, {tmp}, {n};"));
        k.line(format!("@{done} ret;"));
    }
    k.line(format!("shr.u32 {steps}, {kk}, 8;"));
    // this lane's first record: group `row / 32` (no further than the last group), block 0, at the lane's 16 bytes
    k.line(format!("shr.u32 {tmp}, {row}, 5;"));
    if staged {
        k.line(format!("sub.u32 {last}, {n}, 1;"));
        k.line(format!("shr.u32 {last}, {last}, 5;"));
        k.line(format!("min.u32 {tmp}, {tmp}, {last};"));
    }
    k.line(format!("mul.lo.u32 {tmp}, {tmp}, {steps};"));
    k.line(format!(
        "mul.wide.u32 {record}, {tmp}, {GROUP_BLOCK_BYTES};"
    ));
    k.line(format!("add.u64 {record}, {record}, {weights};"));
    k.line(format!("mul.wide.u32 {at}, {lane}, 2;"));
    k.line(format!("add.u64 {d_at}, {record}, {at};"));
    k.line(format!("mul.wide.u32 {at}, {lane}, 16;"));
    k.line(format!("add.u64 {record}, {record}, {at};"));
    // each token's codes, scales and sums at block 0 (a token past `m` reads the last one)
    k.line(format!("sub.u32 {last}, {m}, 1;"));
    let mut token_rows = Vec::new();
    for t in 0..if staged { 0 } else { tokens } {
        let (xc, xs, xu) = (
            k.reg(RegClass::B64),
            k.reg(RegClass::B64),
            k.reg(RegClass::B64),
        );
        k.line(format!("min.u32 {tmp}, {last}, {t};"));
        k.line(format!("mul.lo.u32 {tmp}, {tmp}, {steps};"));
        k.line(format!("mul.wide.u32 {xc}, {tmp}, 256;"));
        k.line(format!("add.u64 {xc}, {xc}, {x_codes};"));
        k.line(format!("mad.wide.u32 {xs}, {tmp}, 4, {x_scales};"));
        k.line(format!("mul.wide.u32 {xu}, {tmp}, 64;"));
        k.line(format!("add.u64 {xu}, {xu}, {x_sums};"));
        token_rows.push((xc, xs, xu));
    }
    let totals = regs(&mut k, RegClass::F32, tokens as usize);
    let sums = regs(&mut k, RegClass::B32, tokens as usize);
    for total in &totals {
        k.line(format!("mov.b32 {total}, 0f00000000;"));
    }
    let low_a = regs(&mut k, RegClass::B32, 4);
    let low_b = regs(&mut k, RegClass::B32, 4);
    let high = regs(&mut k, RegClass::B32, 4);
    let sc_words = regs(&mut k, RegClass::B32, 4);
    let code = regs(&mut k, RegClass::B32, 4);
    let xv = regs(&mut k, RegClass::B32, 4);
    let (bits, sc, dot, xsum) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    let f = regs(&mut k, RegClass::F32, 4);
    let (d, xs, fs, step) = (f[0], f[1], f[2], f[3]);
    let half = k.reg(RegClass::B16);
    let load4 = |k: &mut KernelBuilder, to: &[Reg], from: Reg, offset: usize| {
        k.line(format!(
            "ld.global.nc.v4.u32 {{{},{},{},{}}}, [{from}+{offset}];",
            to[0], to[1], to[2], to[3]
        ));
    };
    // staged: thread `i` copies the codes' pieces `i` and `i + 128` (tokens `i / 16` and `i / 16 + 8`, sixteen bytes
    // `i % 16`), the sums' piece `i` below 64 (token `i / 4`) and the scale of token `i` below 16, a token past `m`
    // reading the last one
    let (stage_base, stage_at, stage_dst) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    let (has_sum, has_scale, ahead, both) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
    );
    let scale_dst = k.reg(RegClass::B32);
    let scale_at = k.reg(RegClass::B32);
    let copies: Vec<Reg> = (0..if staged { 4 } else { 0 })
        .map(|_| k.reg(RegClass::B64))
        .collect();
    // copies a step into the buffer whose codes' piece of this thread is at `at` and its scale at `at_scale`
    let stage = |k: &mut KernelBuilder, (at, at_scale): (Reg, Reg), looped: bool| {
        let guard = if looped {
            format!("@{ahead} ")
        } else {
            String::new()
        };
        k.line(format!(
            "{guard}cp.async.cg.shared.global [{at}], [{}], 16;",
            copies[0]
        ));
        k.line(format!(
            "{guard}cp.async.cg.shared.global [{at}+2048], [{}], 16;",
            copies[1]
        ));
        let (sum_guard, scale_guard) = if looped {
            k.line(format!("and.pred {both}, {ahead}, {has_sum};"));
            (both, both)
        } else {
            (has_sum, has_scale)
        };
        k.line(format!(
            "@{sum_guard} cp.async.cg.shared.global [{at}+{STAGE_SUMS_AT}], [{}], 16;",
            copies[2]
        ));
        if looped {
            k.line(format!("and.pred {both}, {ahead}, {has_scale};"));
        }
        k.line(format!(
            "@{scale_guard} cp.async.ca.shared.global [{at_scale}+{STAGE_SCALES_AT}], [{}], 4;",
            copies[3]
        ));
        k.line("cp.async.commit_group;");
    };
    if staged {
        // the codes' pieces: token `tid / 16` and `tid / 16 + 8`, bytes `16 (tid % 16)`
        let piece =
            |k: &mut KernelBuilder, to: Reg, token_add: u32, shift: u32, stride: u32, base: Reg| {
                k.line(format!("shr.u32 {tmp}, {tid}, {shift};"));
                k.line(format!("add.u32 {tmp}, {tmp}, {token_add};"));
                k.line(format!("min.u32 {tmp}, {tmp}, {last};"));
                k.line(format!("mul.lo.u32 {tmp}, {tmp}, {steps};"));
                k.line(format!("mul.wide.u32 {to}, {tmp}, {stride};"));
                k.line(format!("add.u64 {to}, {to}, {base};"));
            };
        piece(&mut k, copies[0], 0, 4, 256, x_codes);
        piece(&mut k, copies[1], 8, 4, 256, x_codes);
        piece(&mut k, copies[2], 0, 2, 64, x_sums);
        piece(&mut k, copies[3], 0, 0, 4, x_scales);
        k.line(format!("and.b32 {tmp}, {tid}, 15;"));
        k.line(format!("mul.wide.u32 {at}, {tmp}, 16;"));
        k.line(format!("add.u64 {}, {}, {at};", copies[0], copies[0]));
        k.line(format!("add.u64 {}, {}, {at};", copies[1], copies[1]));
        k.line(format!("and.b32 {tmp}, {tid}, 3;"));
        k.line(format!("mul.wide.u32 {at}, {tmp}, 16;"));
        k.line(format!("add.u64 {}, {}, {at};", copies[2], copies[2]));
        k.line(format!("setp.lt.u32 {has_sum}, {tid}, 64;"));
        k.line(format!("setp.lt.u32 {has_scale}, {tid}, 16;"));
        k.line(format!("mov.u32 {stage_base}, smem;"));
        // the codes' destination `16 tid` (the second piece 2,048 on, the sums' piece past the codes), the scale's
        // `4 tid` past the sums
        k.line(format!("shl.b32 {stage_dst}, {tid}, 4;"));
        k.line(format!("add.u32 {stage_dst}, {stage_dst}, {stage_base};"));
        k.line(format!("shl.b32 {scale_dst}, {tid}, 2;"));
        k.line(format!("add.u32 {scale_dst}, {scale_dst}, {stage_base};"));
        stage(&mut k, (stage_dst, scale_dst), false);
    }
    k.line(format!("mov.u32 {b}, 0;"));
    k.label("BLOCK")?;
    for s in &sums {
        k.line(format!("mov.u32 {s}, 0;"));
    }
    if staged {
        k.line(format!("add.u32 {tmp}, {b}, 1;"));
        k.line(format!("setp.lt.u32 {ahead}, {tmp}, {steps};"));
        k.line(format!("add.u64 {}, {}, 256;", copies[0], copies[0]));
        k.line(format!("add.u64 {}, {}, 256;", copies[1], copies[1]));
        k.line(format!("add.u64 {}, {}, 64;", copies[2], copies[2]));
        k.line(format!("add.u64 {}, {}, 4;", copies[3], copies[3]));
        // the next step's copy into the other buffer, then wait for this step's
        k.line(format!("and.b32 {tmp}, {b}, 1;"));
        k.line(format!("xor.b32 {tmp}, {tmp}, 1;"));
        k.line(format!(
            "mad.lo.u32 {stage_at}, {tmp}, {STAGE_BYTES}, {stage_dst};"
        ));
        k.line(format!(
            "mad.lo.u32 {scale_at}, {tmp}, {STAGE_BYTES}, {scale_dst};"
        ));
        stage(&mut k, (stage_at, scale_at), true);
        k.line("cp.async.wait_group 1;");
        k.line("bar.sync 0;");
        // this step's buffer
        k.line(format!("and.b32 {tmp}, {b}, 1;"));
        k.line(format!(
            "mad.lo.u32 {stage_at}, {tmp}, {STAGE_BYTES}, {stage_base};"
        ));
    }
    load4(&mut k, &sc_words, record, SCALES_AT);
    // the four quarter-pieces: half `h` of the block, sixteen bytes `p` of its 32-byte `ql` rows
    for h in 0..2 {
        for p in 0..2 {
            load4(&mut k, &low_a, record, (4 * h + p) * 512);
            load4(&mut k, &low_b, record, (4 * h + 2 + p) * 512);
            load4(&mut k, &high, record, HIGH_AT + (2 * h + p) * 512);
            // quarter `qd` holds sub-block `8 h + 2 qd + p`: the low or high nibbles of `ql` and two bits of `qh`
            for qd in 0..4_usize {
                let sub = 8 * h + 2 * qd + p;
                let low = if qd % 2 == 0 { &low_a } else { &low_b };
                for word in 0..4 {
                    if qd < 2 {
                        k.line(format!(
                            "and.b32 {}, {}, 0x0f0f0f0f;",
                            code[word], low[word]
                        ));
                    } else {
                        k.line(format!("shr.u32 {}, {}, 4;", code[word], low[word]));
                        k.line(format!("and.b32 {0}, {0}, 0x0f0f0f0f;", code[word]));
                    }
                    // the two bits `2 qd` of each `qh` byte to bits 4 and 5
                    let move_bits = match qd {
                        0 => format!("shl.b32 {bits}, {}, 4;", high[word]),
                        1 => format!("shl.b32 {bits}, {}, 2;", high[word]),
                        2 => format!("mov.b32 {bits}, {};", high[word]),
                        _ => format!("shr.u32 {bits}, {}, 2;", high[word]),
                    };
                    k.line(move_bits);
                    k.line(format!("and.b32 {bits}, {bits}, 0x30303030;"));
                    k.line(format!("or.b32 {0}, {0}, {bits};", code[word]));
                }
                k.line(format!(
                    "bfe.s32 {sc}, {}, {}, 8;",
                    sc_words[sub / 4],
                    8 * (sub % 4)
                ));
                for t in 0..tokens as usize {
                    if staged {
                        k.line(format!(
                            "ld.shared.v4.u32 {{{},{},{},{}}}, [{stage_at}+{}];",
                            xv[0],
                            xv[1],
                            xv[2],
                            xv[3],
                            256 * t + 16 * sub
                        ));
                        k.line(format!(
                            "ld.shared.s32 {xsum}, [{stage_at}+{}];",
                            STAGE_SUMS_AT as usize + 64 * t + 4 * sub
                        ));
                    } else {
                        let (xc, _, xu) = token_rows[t];
                        load4(&mut k, &xv, xc, 16 * sub);
                        k.line(format!("ld.global.nc.s32 {xsum}, [{xu}+{}];", 4 * sub));
                    }
                    k.line(format!("mul.lo.s32 {dot}, {xsum}, -32;"));
                    for word in 0..4 {
                        k.line(format!(
                            "dp4a.u32.s32 {dot}, {}, {}, {dot};",
                            code[word], xv[word]
                        ));
                    }
                    k.line(format!("mad.lo.s32 {0}, {sc}, {dot}, {0};", sums[t]));
                }
            }
        }
    }
    // `total + x_scale * (d * f32(S))`, the blocks in order
    k.line(format!("ld.global.nc.u16 {half}, [{d_at}+{D_AT}];"));
    k.line(format!("cvt.f32.f16 {d}, {half};"));
    for t in 0..tokens as usize {
        if staged {
            k.line(format!(
                "ld.shared.f32 {xs}, [{stage_at}+{}];",
                STAGE_SCALES_AT as usize + 4 * t
            ));
        } else {
            k.line(format!("ld.global.nc.f32 {xs}, [{}];", token_rows[t].1));
        }
        k.line(format!("cvt.rn.f32.s32 {fs}, {};", sums[t]));
        k.line(format!("mul.rn.f32 {fs}, {d}, {fs};"));
        k.line(format!("mul.rn.f32 {step}, {xs}, {fs};"));
        k.line(format!("add.rn.f32 {0}, {0}, {step};", totals[t]));
    }
    for (xc, xs_at, xu) in &token_rows {
        k.line(format!("add.u64 {xc}, {xc}, 256;"));
        k.line(format!("add.u64 {xs_at}, {xs_at}, 4;"));
        k.line(format!("add.u64 {xu}, {xu}, 64;"));
    }
    if staged {
        // every thread is past this buffer before the copy two steps on lands in it
        k.line("bar.sync 0;");
    }
    k.line(format!("add.u64 {record}, {record}, {GROUP_BLOCK_BYTES};"));
    k.line(format!("add.u64 {d_at}, {d_at}, {GROUP_BLOCK_BYTES};"));
    k.line(format!("add.u32 {b}, {b}, 1;"));
    k.line(format!("setp.lt.u32 {again}, {b}, {steps};"));
    k.line(format!("@{again} bra BLOCK;"));
    k.line(format!("setp.lt.u32 {ok}, {row}, {n};"));
    for (t, total) in totals.iter().enumerate() {
        k.line(format!("mad.lo.u32 {tmp}, {t}, {n}, {row};"));
        k.line(format!("mad.wide.u32 {at}, {tmp}, 4, {out};"));
        k.line(format!("setp.lt.and.u32 {done}, {t}, {m}, {ok};"));
        k.line(format!("@{done} st.global.f32 [{at}], {total};"));
    }
    k.line("ret;");
    k.finish()
}

/// The launch of [`gemma4_q6_k_gemv`] built for `tokens` for `n` rows of `k` columns and `m <= tokens` tokens.
#[must_use]
pub fn head_launch_config(k: u32, n: u32, m: u32, tokens: u32) -> Option<LaunchConfig> {
    let groups = u64::from(n.div_ceil(GROUP_ROWS as u32));
    let steps = u64::from(k / 256);
    (k > 0
        && k.is_multiple_of(256)
        && n > 0
        && (1..=tokens).contains(&m)
        && tokens <= HEAD_MOST_TOKENS
        && groups * steps <= u64::from(u32::MAX)
        && u64::from(m) * u64::from(n) <= u64::from(u32::MAX) / 4
        && u64::from(m) * u64::from(k) <= u64::from(u32::MAX))
    .then(|| LaunchConfig {
        grid: [n.div_ceil(HEAD_BLOCK_ROWS), 1, 1],
        block: [HEAD_BLOCK_ROWS, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Builds `gemma4_q6_k_gather_f32(table, ids, y, k, vocab)`: the rows of the word table by token, read from the one
/// copy the head reads ([`q6_k_interleave`]'s layout: byte `b < 208` of a row's block at
/// `record + (b / 16) * 512 + lane * 16 + b % 16`, its `d` at `record + D_AT + lane * 2`), each value
/// `(d * scale) * (q - 32)` as `kquant_q6k_gather_f32` computes it from the file's rows, bit for bit: the product of `d`
/// and the signed 8-bit sub-block scale rounded once, then times the exact 6-bit value. `ids` `u32`, `y` `[rows][k]`
/// `f32`; a token at or past `vocab` writes a NaN row and reads nothing. A warp a block of 256 values, as the file
/// layout's gather; launch [`super::kquant_gemm::gather_launch_config`].
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn gemma4_q6_k_gather_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "gemma4_q6_k_gather_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["table", "ids", "y"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "vocab"] {
        k.param(name, ArgKind::U32)?;
    }
    let (table, ids, y) = (k.ld_param("table")?, k.ld_param("ids")?, k.ld_param("y")?);
    let (kk, vocab) = (k.ld_param("k")?, k.ld_param("vocab")?);
    let r = regs(&mut k, RegClass::B32, 10);
    let (tid, lane, sb, nsb, row, id, tmp, sub, group, glane) =
        (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9]);
    let p = regs(&mut k, RegClass::Pred, 2);
    let (past, bad) = (p[0], p[1]);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {sub}, {lane}, 4;"));
    k.line(format!("mov.u32 {sb}, %ctaid.x;"));
    k.line(format!("shr.u32 {tmp}, {tid}, 5;"));
    k.line(format!("mad.lo.u32 {sb}, {sb}, 8, {tmp};"));
    k.line(format!("shr.u32 {nsb}, {kk}, 8;"));
    k.line(format!("setp.ge.u32 {past}, {sb}, {nsb};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    let d = regs(&mut k, RegClass::B64, 5);
    let (addr, record, al, asc, out) = (d[0], d[1], d[2], d[3], d[4]);
    k.line(format!("mad.wide.u32 {addr}, {row}, 4, {ids};"));
    k.line(format!("ld.global.u32 {id}, [{addr}];"));
    k.line(format!("setp.ge.u32 {bad}, {id}, {vocab};"));
    k.line(format!("min.u32 {id}, {id}, {vocab};"));
    // the group's block of this step: table + (group * nsb + sb) * GROUP_BLOCK_BYTES, the token's lane in it
    k.line(format!("shr.u32 {group}, {id}, 5;"));
    k.line(format!("and.b32 {glane}, {id}, 31;"));
    k.line(format!("mad.lo.u32 {tmp}, {group}, {nsb}, {sb};"));
    k.line(format!(
        "mad.wide.u32 {record}, {tmp}, {GROUP_BLOCK_BYTES}, {table};"
    ));
    // al: the block's byte `lane` (piece `lane / 16`, the token's 16 bytes of it, byte `lane % 16`); asc: the scale of
    // this lane's 16-element sub-block, in the token's 16 bytes of the scales
    k.line(format!("shr.u32 {tmp}, {lane}, 4;"));
    k.line(format!("mul.lo.u32 {tmp}, {tmp}, 512;"));
    k.line(format!("mad.lo.u32 {tmp}, {glane}, 16, {tmp};"));
    k.line(format!("and.b32 {id}, {lane}, 15;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {id};"));
    k.line(format!("cvt.u64.u32 {al}, {tmp};"));
    k.line(format!("add.u64 {al}, {al}, {record};"));
    k.line(format!("mad.lo.u32 {tmp}, {glane}, 16, {sub};"));
    k.line(format!("add.u32 {tmp}, {tmp}, {SCALES_AT};"));
    k.line(format!("cvt.u64.u32 {asc}, {tmp};"));
    k.line(format!("add.u64 {asc}, {asc}, {record};"));
    let (word, h16, df) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B16),
        k.reg(RegClass::F32),
    );
    k.line(format!("mad.lo.u32 {tmp}, {glane}, 2, {D_AT};"));
    k.line(format!("cvt.u64.u32 {addr}, {tmp};"));
    k.line(format!("add.u64 {addr}, {addr}, {record};"));
    k.line(format!("@!{bad} ld.global.nc.u16 {word}, [{addr}];"));
    k.line(format!("cvt.u16.u32 {h16}, {word};"));
    k.line(format!("cvt.f32.f16 {df}, {h16};"));
    // y + (row * K + sb * 256 + lane) * 4
    k.line(format!("mul.lo.u32 {tmp}, {row}, {kk};"));
    k.line(format!("mad.lo.u32 {tmp}, {sb}, 256, {tmp};"));
    k.line(format!("add.u32 {tmp}, {tmp}, {lane};"));
    k.line(format!("mad.wide.u32 {out}, {tmp}, 4, {y};"));
    let c = regs(&mut k, RegClass::B32, 7);
    let (ql0, ql1, qh, lo, hi, extra, sc) = (c[0], c[1], c[2], c[3], c[4], c[5], c[6]);
    let f = regs(&mut k, RegClass::F32, 3);
    let (scf, qf, value) = (f[0], f[1], f[2]);
    for half in 0..2u32 {
        // the file's bytes `lane + 64 half`, `lane + 64 half + 32` and `lane + 128 + 32 half`: 32 bytes are two pieces
        k.line(format!(
            "@!{bad} ld.global.nc.u8 {ql0}, [{al}+{}];",
            2048 * half
        ));
        k.line(format!(
            "@!{bad} ld.global.nc.u8 {ql1}, [{al}+{}];",
            2048 * half + 1024
        ));
        k.line(format!(
            "@!{bad} ld.global.nc.u8 {qh}, [{al}+{}];",
            4096 + 1024 * half
        ));
        for part in 0..4u32 {
            // the 6-bit code: this part's nibble of ql0 (parts 0 and 2) or ql1 (1 and 3), low for parts 0 and 1, high
            // for 2 and 3, and the two bits of qh
            let source = if part % 2 == 0 { ql0 } else { ql1 };
            if part < 2 {
                k.line(format!("and.b32 {lo}, {source}, 15;"));
            } else {
                k.line(format!("shr.u32 {lo}, {source}, 4;"));
            }
            k.line(format!("shr.u32 {hi}, {qh}, {};", 2 * part));
            k.line(format!("and.b32 {hi}, {hi}, 3;"));
            k.line(format!("shl.b32 {extra}, {hi}, 4;"));
            k.line(format!("or.b32 {lo}, {lo}, {extra};"));
            k.line(format!("sub.s32 {lo}, {lo}, 32;"));
            k.line(format!("cvt.rn.f32.s32 {qf}, {lo};"));
            k.line(format!(
                "@!{bad} ld.global.nc.s8 {sc}, [{asc}+{}];",
                8 * half + 2 * part
            ));
            k.line(format!("cvt.rn.f32.s32 {scf}, {sc};"));
            k.line(format!("mul.rn.f32 {scf}, {df}, {scf};"));
            k.line(format!("mul.rn.f32 {value}, {scf}, {qf};"));
            k.line(format!("@{bad} mov.b32 {value}, 0x7fc00000;"));
            k.line(format!(
                "st.global.f32 [{out}+{}], {value};",
                4 * (128 * half + 32 * part)
            ));
        }
    }
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The file's `Q6_K` block of row `row`, step `step`** of a plane of `columns` columns interleaved by
    /// [`q6_k_interleave`]: its 210 bytes read back from the places the gather's addresses name, `None` past the plane.
    /// Byte `b < 208` of the block at `record + (b / 16) * 512 + lane * 16 + b % 16` (the scales are pieces 12 of the
    /// group), the `d` at `record + D_AT + lane * 2`, `record` the group's block. It states the layout on the host; the
    /// card test `the_interleaved_gather_answers_the_file_layouts_gather` holds the kernel's own addresses.
    fn q6_k_interleaved_block(
        interleaved: &[u8],
        columns: usize,
        row: usize,
        step: usize,
    ) -> Option<[u8; Q6_K_BLOCK_BYTES]> {
        let steps = columns / 256;
        if step >= steps {
            return None;
        }
        let (group, lane) = (row / GROUP_ROWS, row % GROUP_ROWS);
        let record = interleaved.get((group * steps + step) * GROUP_BLOCK_BYTES..)?;
        let record = record.get(..GROUP_BLOCK_BYTES)?;
        let mut block = [0_u8; Q6_K_BLOCK_BYTES];
        for (b, byte) in block[..208].iter_mut().enumerate() {
            *byte = record[(b / 16) * 512 + lane * 16 + b % 16];
        }
        block[208..].copy_from_slice(&record[D_AT + lane * 2..][..2]);
        Some(block)
    }

    #[test]
    fn the_interleave_moves_every_byte_of_a_row_to_its_lane() {
        let (rows, columns) = (40_usize, 512_usize);
        let mut plane: Vec<u8> = (0..rows * columns / 256 * Q6_K_BLOCK_BYTES)
            .map(|i| (i * 7 + i / 211) as u8)
            .collect();
        // every block's `d` finite: its high byte's exponent bits below all ones
        for block in plane.as_chunks_mut::<Q6_K_BLOCK_BYTES>().0 {
            block[209] &= 0x3f;
        }
        let out = q6_k_interleave(&plane, rows, columns).expect("whole blocks");
        assert_eq!(out.len(), 2 * 2 * GROUP_BLOCK_BYTES);
        for row in 0..rows {
            for step in 0..2 {
                let block = &plane[(row * 2 + step) * Q6_K_BLOCK_BYTES..][..Q6_K_BLOCK_BYTES];
                let record =
                    &out[((row / 32) * 2 + step) * GROUP_BLOCK_BYTES..][..GROUP_BLOCK_BYTES];
                let lane = row % 32;
                let mut gathered = Vec::new();
                for piece in 0..12 {
                    gathered.extend_from_slice(&record[piece * 512 + lane * 16..][..16]);
                }
                gathered.extend_from_slice(&record[SCALES_AT + lane * 16..][..16]);
                gathered.extend_from_slice(&record[D_AT + lane * 2..][..2]);
                assert_eq!(gathered, block, "row {row} step {step}");
            }
        }
        // the second group's lanes past row 39 are zeros in every piece, scale and `d`
        for step in 0..2 {
            let tail = &out[(2 + step) * GROUP_BLOCK_BYTES..][..GROUP_BLOCK_BYTES];
            for piece in 0..13 {
                assert!(
                    tail[piece * 512 + 8 * 16..(piece + 1) * 512]
                        .iter()
                        .all(|&b| b == 0)
                );
            }
            assert!(tail[D_AT + 8 * 2..D_AT + 64].iter().all(|&b| b == 0));
        }
        assert!(q6_k_interleave(&plane[1..], rows, columns).is_none());
        // a block whose `d` is an infinity or a NaN is refused
        for d in [0x7c00_u16, 0xfe00] {
            let mut bad = plane.clone();
            bad[3 * Q6_K_BLOCK_BYTES + 208..3 * Q6_K_BLOCK_BYTES + 210]
                .copy_from_slice(&d.to_le_bytes());
            assert!(q6_k_interleave(&bad, rows, columns).is_none());
        }
    }

    /// **The interleaved layout holds every block of the file's plane at the addresses the gather reads**: each row's
    /// every step read back from them is the file's block. The host's statement of the layout; the card test holds the
    /// kernel to it.
    #[test]
    fn the_gathers_addresses_read_back_every_block_of_the_interleaved_plane() {
        let (rows, columns) = (70_usize, 768_usize);
        let mut plane: Vec<u8> = (0..rows * columns / 256 * Q6_K_BLOCK_BYTES)
            .map(|i| (i * 13 + i / 97) as u8)
            .collect();
        for block in plane.as_chunks_mut::<Q6_K_BLOCK_BYTES>().0 {
            block[209] &= 0x3f;
        }
        let out = q6_k_interleave(&plane, rows, columns).expect("whole blocks");
        for row in 0..rows {
            for step in 0..3 {
                let want = &plane[(row * 3 + step) * Q6_K_BLOCK_BYTES..][..Q6_K_BLOCK_BYTES];
                assert_eq!(
                    q6_k_interleaved_block(&out, columns, row, step).expect("a block"),
                    want,
                    "row {row} step {step}"
                );
            }
        }
        assert!(q6_k_interleaved_block(&out, columns, 0, 3).is_none());
        assert!(q6_k_interleaved_block(&out, columns, 96, 0).is_none());
        assert!(gemma4_q6_k_gather_f32(Target::Sm86).is_ok());
    }

    #[test]
    fn the_head_builds_for_every_token_count_and_refuses_more() {
        for tokens in 1..=HEAD_MOST_TOKENS {
            let kernel = gemma4_q6_k_gemv(Target::Sm86, tokens).expect("head");
            assert!(!kernel.image.text().contains("fma."));
        }
        assert!(gemma4_q6_k_gemv(Target::Sm86, 17).is_err());
        assert!(gemma4_norm_q6_f32(Target::Sm86).is_ok());
        let launch = head_launch_config(1536, 262_144, 3, 4).expect("the head");
        assert_eq!(launch.grid, [2048, 1, 1]);
        assert!(head_launch_config(1536, 262_144, 5, 4).is_none());
        assert!(head_launch_config(1000, 64, 1, 1).is_none());
    }
}
