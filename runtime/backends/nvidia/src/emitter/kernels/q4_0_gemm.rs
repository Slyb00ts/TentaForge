// =============================================================================
// File: q4_0_gemm.rs
// Description: The file's Q4_0 weights against activations quantised to Q8 blocks of 32, bit for bit the CPU Gemma 4
//              oracle's product: the activation quantiser and a matrix-vector product for passes of few tokens (`dp4a`);
//              prompt passes take the dense engine's tile product of the same definition (`kquant_gemm::q40_gemm`).
// Example: q4_0_gemv(Target::Sm86, 1, 16, 2)?
// =============================================================================

//! **Arithmetic** (the CPU oracle's, `tenta_backend_cpu::gemma4_oracle`, ADR-0016 amendment of 2026-12-02):
//! - An activation block of 32 values has the scale `amax / 127` (`div.rn`) and the codes
//!   `clamp(rni(x * (127 / amax)), -127, 127)` (`div.rn`, then `mul.rn`, rounded to nearest even). A block of zeros has
//!   scale 0 and codes 0. A block that holds an infinity or a NaN gets a NaN scale, so its outputs are NaN and the pick
//!   names the row. The definitions agree on every finite block: the CPU refuses an infinity, but its maximum passes
//!   over a NaN, which it quantises to code 0.
//! - A weight block is the file's: an `f16` scale `d` and 32 codes `q - 8`, `q` a nibble.
//! - A block's dot `s = sum (q - 8) x` is an exact integer. The matrix-vector product computes it as `sum q x - 8 sum x`:
//!   the unsigned nibbles times the signed codes, less eight times the codes' sum, which the quantiser keeps beside the
//!   scale. The prompt tile product (`kquant_gemm::q40_gemm`) feeds the weights as the bytes `16 (q - 8)` onto an
//!   accumulator that holds the bits of the `f32` `1.5 * 2^19`, so one exact subtraction gives `f32(s)`.
//! - An output is `total = +0`; for each 256-column step in order, `step = +0`, then for each of its eight blocks in
//!   order `step = step + ((d * x_scale) * f32(s))`; then `total = total + step`. Every operation is `.rn` and none is
//!   fused.
//!
//! So an output is a function of its weight row and its token alone, whatever the kernel, the tile or the batch.
//!
//! **Layouts.**
//! - Weights, split once at the load ([`q4_0_split`]): the nibbles row-major, `K / 2` bytes a row, block `j` the file's
//!   16 code bytes at `16 j` (byte `i` holds code `i` in its low nibble and code `i + 16` in its high); the scales
//!   row-major `f16`, `K / 32` a row. The bytes are the file's, moved; nothing is requantised.
//! - Activation codes row-major bytes, `K` a row. A block's record is 8 bytes, its `f32` scale then its `i32` code
//!   sum, `K / 32` a row.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};
use tenta_core_types::encoding_code::Q4_0_BLOCK_BYTES;

/// Bytes of one activation block's record: its `f32` scale and its `i32` code sum.
pub const BLOCK_RECORD_BYTES: u32 = 8;

/// The most tokens [`q4_0_gemv`] is built for.
pub const GEMV_MOST_TOKENS: u32 = 8;

/// **The weights of a `Q4_0` plane as the products read them**: `rows` rows of `columns` columns (a multiple of 256) in
/// the file's blocks, row-major, split into the nibbles (`columns / 2` bytes a row) and the `f16` scales (`columns / 32`
/// a row), the bytes the file holds in another order. `None` for a plane of another size.
#[must_use]
pub fn q4_0_split(plane: &[u8], rows: usize, columns: usize) -> Option<(Vec<u8>, Vec<u8>)> {
    let blocks = rows.checked_mul(columns / 32)?;
    if columns == 0
        || !columns.is_multiple_of(256)
        || plane.len() != blocks.checked_mul(Q4_0_BLOCK_BYTES)?
    {
        return None;
    }
    let mut nibbles = Vec::with_capacity(blocks * 16);
    let mut scales = Vec::with_capacity(blocks * 2);
    for block in plane.as_chunks::<Q4_0_BLOCK_BYTES>().0 {
        scales.extend_from_slice(&block[..2]);
        nibbles.extend_from_slice(&block[2..]);
    }
    Some((nibbles, scales))
}

fn regs(k: &mut KernelBuilder, class: RegClass, count: usize) -> Vec<Reg> {
    (0..count).map(|_| k.reg(class)).collect()
}

/// Emits the quantiser of one activation block whose 32 values a warp holds one a lane (`value`, clobbered), the
/// definition at the top of this file: each lane's code to `[code_at]`, and lane 0's record of the block (its scale
/// and its codes' sum) to `[record_at]`. Every lane of the warp runs it.
pub(super) fn emit_q8_block(
    k: &mut KernelBuilder,
    value: Reg,
    lane: Reg,
    code_at: Reg,
    record_at: Reg,
) {
    let r = regs(k, RegClass::B32, 4);
    let (bits, field, q, sum) = (r[0], r[1], r[2], r[3]);
    let p = regs(k, RegClass::Pred, 3);
    let (nonfinite, zero, first) = (p[0], p[1], p[2]);
    let f = regs(k, RegClass::F32, 3);
    let (amax, inverse, scale) = (f[0], f[1], f[2]);
    // the block's largest magnitude as the largest bit pattern of the lanes' magnitudes, one warp reduction: a
    // non-negative float's order is its bits' order, and a block with a NaN takes the NaN scale and zero codes below
    // whatever the NaN's bits (the exponent field alone is read)
    k.line(format!("abs.f32 {amax}, {value};"));
    k.line(format!("mov.b32 {bits}, {amax};"));
    k.line(format!("redux.sync.max.u32 {bits}, {bits}, 0xffffffff;"));
    k.line(format!("mov.b32 {amax}, {bits};"));
    k.line(format!("shr.u32 {field}, {bits}, 23;"));
    k.line(format!("and.b32 {field}, {field}, 255;"));
    k.line(format!("setp.eq.u32 {nonfinite}, {field}, 255;"));
    k.line(format!("setp.eq.f32 {zero}, {amax}, 0f00000000;"));
    // the CPU's order: the inverse 127 / amax, the code x * inverse, the scale amax / 127
    k.line(format!("div.rn.f32 {inverse}, 0f42FE0000, {amax};"));
    k.line(format!("mul.rn.f32 {value}, {value}, {inverse};"));
    k.line(format!("cvt.rni.s32.f32 {q}, {value};"));
    k.line(format!("max.s32 {q}, {q}, -127;"));
    k.line(format!("min.s32 {q}, {q}, 127;"));
    k.line(format!("@{zero} mov.u32 {q}, 0;"));
    k.line(format!("@{nonfinite} mov.u32 {q}, 0;"));
    k.line(format!("div.rn.f32 {scale}, {amax}, 0f42FE0000;"));
    k.line(format!("@{zero} mov.b32 {scale}, 0f00000000;"));
    k.line(format!("@{nonfinite} mov.b32 {scale}, 0f7FC00000;"));
    k.line(format!("redux.sync.add.s32 {sum}, {q}, 0xffffffff;"));
    let h = k.reg(RegClass::B16);
    k.line(format!("cvt.u16.u32 {h}, {q};"));
    k.line(format!("st.global.u8 [{code_at}], {h};"));
    k.line(format!("setp.eq.u32 {first}, {lane}, 0;"));
    k.line(format!("mov.b32 {bits}, {scale};"));
    k.line(format!(
        "@{first} st.global.v2.u32 [{record_at}], {{{bits}, {sum}}};"
    ));
}

/// Builds `q4_0_quantize_f32(x, x_codes, x_blocks, k, m)`: `m` rows of `k` `f32` values (`k` a multiple of 32) to `s8`
/// codes and block records, the definition at the top of this file. One warp a block; block `(128, 1, 1)`, grid
/// [`quantize_launch_config`]. The codes' sum is exact in any order.
///
/// # Errors
/// Only a builder error.
pub fn q4_0_quantize_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "q4_0_quantize_f32")?;
    k.exact_block([128, 1, 1])?;
    for name in ["x", "x_codes", "x_blocks"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, x_codes, x_blocks) = (
        k.ld_param("x")?,
        k.ld_param("x_codes")?,
        k.ld_param("x_blocks")?,
    );
    let (kk, m) = (k.ld_param("k")?, k.ld_param("m")?);
    let r = regs(&mut k, RegClass::B32, 5);
    let (tid, lane, w, total, idx) = (r[0], r[1], r[2], r[3], r[4]);
    let done = k.reg(RegClass::Pred);
    let v = k.reg(RegClass::F32);
    let d = regs(&mut k, RegClass::B64, 3);
    let (at, code_at, record_at) = (d[0], d[1], d[2]);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {w}, {tid}, 5;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {w}, {idx}, 4, {w};"));
    k.line(format!("shr.u32 {total}, {kk}, 5;"));
    k.line(format!("mul.lo.u32 {total}, {total}, {m};"));
    k.line(format!("setp.ge.u32 {done}, {w}, {total};"));
    k.line(format!("@{done} ret;"));
    // a block of 32 never straddles a row: element `32 w + lane`
    k.line(format!("mad.lo.u32 {idx}, {w}, 32, {lane};"));
    k.line(format!("mad.wide.u32 {at}, {idx}, 4, {x};"));
    k.line(format!("ld.global.f32 {v}, [{at}];"));
    k.line(format!("cvt.u64.u32 {code_at}, {idx};"));
    k.line(format!("add.u64 {code_at}, {code_at}, {x_codes};"));
    k.line(format!(
        "mad.wide.u32 {record_at}, {w}, {BLOCK_RECORD_BYTES}, {x_blocks};"
    ));
    emit_q8_block(&mut k, v, lane, code_at, record_at);
    k.line("ret;");
    k.finish()
}

/// The launch of [`q4_0_quantize_f32`] for `m` rows of `k` values.
#[must_use]
pub fn quantize_launch_config(k: u32, m: u32) -> Option<LaunchConfig> {
    let blocks = u64::from(k / 32) * u64::from(m);
    (k > 0 && k.is_multiple_of(32) && m > 0 && blocks * 32 <= u64::from(u32::MAX)).then(|| {
        LaunchConfig {
            grid: [(blocks as u32).div_ceil(4), 1, 1],
            block: [128, 1, 1],
            dynamic_shared_bytes: 0,
        }
    })
}

/// **The `(width, rows)` [`q4_0_gemv`] runs on `target` for `k` columns and `m` tokens**, a row of a measured table;
/// every choice answers the same bits (the permanent card tests hold each width and row count).
///
/// - sm_86 and sm_89 (`evidence/TF-P02-104/nvidia-gemma4-q4_0-product-20261202.md`, sm_86): the widest round that divides
///   a row's blocks (32, 16 or 8), and rows by tokens, since a token's activation block a lane loads serves every row, up to
///   where the warps' shared terms cut the blocks a multiprocessor holds.
/// - sm_121a (`evidence/TF-P02-104/nvidia-gemma4-q4_0-decode-width-gb10-20261208.md`): rounds of 32 blocks, the last one
///   ragged where 32 does not divide a row's blocks, a row a warp up to four tokens and two past them: 5 to 8 % faster
///   than the 3090's choice on Gemma 4 31B's planes at one token and 19 % at three, slower on one plane measured
///   (E2B's `6144x1536` at eight tokens, 28.4 against 26.1 us), where `256x1536` of the same columns gains 25 %.
#[must_use]
pub const fn gemv_shape(target: Target, k: u32, m: u32) -> (u32, u32) {
    if matches!(target, Target::Sm121a) {
        return (32, if m <= 4 { 1 } else { 2 });
    }
    let blocks = k / 32;
    let width = if blocks.is_multiple_of(32) {
        32
    } else if blocks.is_multiple_of(16) {
        16
    } else {
        8
    };
    let rows = match (width, m) {
        (32, 1) => 1,
        (32, 2 | 3) => 6,
        (32, _) => 5,
        (16, 1..=3) => 2,
        _ => 4,
    };
    (width, rows)
}

/// **Whether [`q4_0_gemv`] on `target` walks a last round its width does not divide** ([`gemv_shape`]'s rows): sm_121a's
/// rounds of 32 blocks are ragged on a row of 168. sm_86 and sm_89 choose a width that divides a row's blocks and build
/// none of a ragged round's guards, which cost Gemma 4 31B's batched decode on the 3090 6 % at 32 clients.
#[must_use]
pub const fn gemv_walks_ragged(target: Target) -> bool {
    matches!(target, Target::Sm121a)
}

/// The most weight rows a warp of [`q4_0_gemv`] answers.
pub const GEMV_MOST_ROWS: u32 = 8;

/// Builds `q4_0_gemv_t{tokens}_w{width}_r{rows}(w_nibbles, w_scales, x_codes, x_blocks, out, k, n, m)`: the product of
/// `n` weight rows by `m <= tokens` tokens (`k` a multiple of 256), `out[token][row]`, the definition at the top of this
/// file.
///
/// A warp answers `rows` consecutive rows and walks their columns `width` blocks a round, on a target that walks a ragged
/// round ([`gemv_walks_ragged`]) the last round ragged where `width` does not divide a row's blocks (its lanes past the
/// row load nothing and its steps past the row are not added). Lane `l` holds column block `l % width` of the round for the rows `l / width + j * 32 / width`, and loads
/// each token's activation block once for all of them. A lane's term of a block is `(d * x_scale) * f32(s)`, written to the warp's shared terms. Then each
/// (row, token, step) is added in block order by one lane, and each (row, token) total takes the round's steps in order
/// in one lane's register, stored after the last round. Block `(128, 1, 1)`, grid [`gemv_launch_config`];
/// `w_nibbles` and `x_codes` 16-byte aligned, `x_blocks` 8-byte and `w_scales` 2-byte.
///
/// # Errors
/// A token count outside `1..=GEMV_MOST_TOKENS`, a width other than 8, 16 or 32, a row count that is not a multiple of
/// `32 / width` or past [`GEMV_MOST_ROWS`], or a builder error.
pub fn q4_0_gemv(
    target: Target,
    tokens: u32,
    width: u32,
    rows: u32,
) -> Result<PtxKernel, EmitError> {
    gemv(target, (tokens, width, rows), GemvWeights::Q4_0)
}

/// **The weights a matrix-vector product reads**: the file's `Q4_0` blocks split ([`q4_0_split`]), or an MLX affine
/// matrix's codes as the load packs them (codes of `bits`, 4 or 8: a byte a code, or two nibbles a byte in `Q4_0`'s block order, byte `i` of a 32-column block its column `i` low and its column `16 + i` high; a `u32` a 64-column group, its `bfloat16` scale in the low half and
/// its `bfloat16` bias in the high).
#[derive(Clone, Copy, PartialEq, Eq)]
enum GemvWeights {
    Q4_0,
    Affine { bits: u32 },
}

/// Builds `affine{bits}_gemv_t{tokens}_w{width}_r{rows}(w_codes, w_pairs, x_codes, x_blocks, out, k, n, m)`: the
/// product of `n` rows of an MLX affine matrix as the load packs it (codes of `bits`, 4 or 8: a byte a code, or two nibbles a byte in `Q4_0`'s block order, byte `i` of a 32-column block its column `i` low and its column `16 + i` high; `w_pairs` a `u32` a 64-column group, its `bfloat16` scale in the low half and its `bfloat16` bias
/// in the high) by `m <= tokens` tokens of activation blocks ([`q4_0_quantize_f32`]'s), `out[token][row]`.
///
/// **Arithmetic.** A block of 32 columns, with its group's scale `s` and bias `b` widened to `f32` exactly: the exact
/// integer dot `S = sum q x` of the codes `q` and the activation codes `x`, then the term
/// `x_scale * ((s * f32(S)) + (b * f32(sum x)))`, each operation `.rn`, none fused: `sum (s q + b) x` over the block.
/// The terms are summed as [`q4_0_gemv`]'s (a 256-column step's eight terms in order from `+0`, the steps in order into
/// the total from `+0`), so an output is a function of its weight row and its token alone, whatever the kernel, its
/// rows or the batch ([`affine_gemv_reference`] is the definition). Geometry, launch and alignment as [`q4_0_gemv`]'s,
/// `w_pairs` 4-byte aligned.
///
/// # Errors
/// As [`q4_0_gemv`], or a width of codes other than 4 or 8 bits.
pub fn affine_gemv(
    target: Target,
    tokens: u32,
    width: u32,
    rows: u32,
    bits: u32,
) -> Result<PtxKernel, EmitError> {
    if !matches!(bits, 4 | 8) {
        return Err(EmitError::BadOperand(
            "an affine matrix-vector product of 4- or 8-bit codes",
        ));
    }
    gemv(target, (tokens, width, rows), GemvWeights::Affine { bits })
}

/// **The definition of [`affine_gemv`]'s output** for one weight row (`codes` its `k * bits / 8` packed bytes, `pairs`
/// its `k / 64` words) and one token (`x_codes` its `k` codes, `x_blocks` its `(scale, code sum)` a 32-column block).
#[must_use]
pub fn affine_gemv_reference(
    (codes, pairs): (&[u8], &[u32]),
    (x_codes, x_blocks): (&[i8], &[(f32, i32)]),
    bits: u32,
) -> f32 {
    let k = x_codes.len();
    let code = |j: usize| -> i32 {
        if bits == 8 {
            i32::from(codes[j])
        } else {
            i32::from((codes[j / 32 * 16 + j % 16] >> (4 * (j % 32 / 16))) & 15)
        }
    };
    let mut total = 0.0_f32;
    for step in 0..k / 256 {
        let mut sum = 0.0_f32;
        for block in step * 8..step * 8 + 8 {
            let pair = pairs[block / 2];
            let (scale, bias) = (
                f32::from_bits(pair << 16),
                f32::from_bits(pair & 0xffff_0000),
            );
            let dot: i32 = (block * 32..block * 32 + 32)
                .map(|j| code(j) * i32::from(x_codes[j]))
                .sum();
            let (x_scale, x_sum) = x_blocks[block];
            #[allow(clippy::cast_precision_loss)]
            let inner = (scale * dot as f32) + (bias * x_sum as f32);
            sum += x_scale * inner;
        }
        total += sum;
    }
    total
}

#[allow(clippy::too_many_lines)]
fn gemv(
    target: Target,
    (tokens, width, rows): (u32, u32, u32),
    scheme: GemvWeights,
) -> Result<PtxKernel, EmitError> {
    if !(1..=GEMV_MOST_TOKENS).contains(&tokens) {
        return Err(EmitError::BadOperand(
            "a Q4_0 matrix-vector product of 1 to 8 tokens",
        ));
    }
    if ![8, 16, 32].contains(&width)
        || rows == 0
        || !rows.is_multiple_of(32 / width)
        || rows > GEMV_MOST_ROWS
    {
        return Err(EmitError::BadOperand(
            "a Q4_0 matrix-vector round of 8, 16 or 32 blocks over whole row slots",
        ));
    }
    let slots = 32 / width;
    let per_lane = rows / slots;
    let steps_a_round = width / 8;
    let pairs = rows * tokens;
    let chains = pairs * steps_a_round;
    let (prefix, block_bytes) = match scheme {
        GemvWeights::Q4_0 => ("q4_0".to_owned(), 16),
        GemvWeights::Affine { bits } => (format!("affine{bits}"), 4 * bits),
    };
    let mut k = KernelBuilder::new(target, &format!("{prefix}_gemv_t{tokens}_w{width}_r{rows}"))?;
    k.exact_block([128, 1, 1])?;
    // a warp's shared terms, a chain of eight in nine words, and its steps, `width / 8` a row and token at an odd
    // stride, so neither the chains' nor the totals' reads of the lanes meet in a bank
    let step_stride = steps_a_round | 1;
    let terms_bytes = chains * 36;
    let warp_bytes = terms_bytes + pairs * step_stride * 4;
    k.shared(4 * warp_bytes, 0);
    for name in ["w_nibbles", "w_scales", "x_codes", "x_blocks", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (w_nibbles, w_scales) = (k.ld_param("w_nibbles")?, k.ld_param("w_scales")?);
    let (x_codes, x_blocks, out) = (
        k.ld_param("x_codes")?,
        k.ld_param("x_blocks")?,
        k.ld_param("out")?,
    );
    let (kk, n, m) = (k.ld_param("k")?, k.ld_param("n")?, k.ld_param("m")?);
    let r = regs(&mut k, RegClass::B32, 12);
    let (tid, lane, w, s, r0, column, slot, c, rounds, tmp, terms_at, steps_at) = (
        r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11],
    );
    let (done, again, ok) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
    );
    let addr = k.reg(RegClass::B64);
    k.line(format!("setp.eq.u32 {done}, {m}, 0;"));
    k.line(format!("@{done} ret;"));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {w}, {tid}, 5;"));
    k.line(format!("mov.u32 {terms_at}, smem;"));
    k.line(format!(
        "mad.lo.u32 {terms_at}, {w}, {warp_bytes}, {terms_at};"
    ));
    k.line(format!("add.u32 {steps_at}, {terms_at}, {terms_bytes};"));
    k.line(format!("mov.u32 {tmp}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {w}, {tmp}, 4, {w};"));
    k.line(format!("mul.lo.u32 {r0}, {w}, {rows};"));
    k.line(format!("setp.ge.u32 {done}, {r0}, {n};"));
    k.line(format!("@{done} ret;"));
    k.line(format!("shr.u32 {s}, {kk}, 5;"));
    // where `target` walks a ragged last round ([`gemv_walks_ragged`]), its lanes past the row load nothing and its steps
    // past the row are not added; elsewhere the width divides a row's blocks and no round asks
    let ragged = if gemv_walks_ragged(target) {
        k.line(format!("add.u32 {rounds}, {s}, {};", width - 1));
        k.line(format!("div.u32 {rounds}, {rounds}, {width};"));
        let (whole_steps, at_block, lane_live, step_live) = (
            k.reg(RegClass::B32),
            k.reg(RegClass::B32),
            k.reg(RegClass::Pred),
            k.reg(RegClass::Pred),
        );
        k.line(format!("shr.u32 {whole_steps}, {s}, 3;"));
        Some((whole_steps, at_block, lane_live, step_live))
    } else {
        k.line(format!("div.u32 {rounds}, {s}, {width};"));
        None
    };
    // a round's loads, guarded where the round may be ragged
    let live = ragged.map_or(String::new(), |(_, _, lane_live, _)| {
        format!("@{lane_live} ")
    });
    k.line(format!("and.b32 {column}, {lane}, {};", width - 1));
    k.line(format!(
        "shr.u32 {slot}, {lane}, {};",
        width.trailing_zeros()
    ));
    // this lane's rows: slot + j slots (a row past `n` reads the last one and stores nothing), the weights of its column
    let n_less = k.reg(RegClass::B32);
    k.line(format!("sub.u32 {n_less}, {n}, 1;"));
    let mut weight_rows = Vec::new();
    for j in 0..per_lane {
        let (wq, ws) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
        k.line(format!("add.u32 {tmp}, {r0}, {slot};"));
        k.line(format!("add.u32 {tmp}, {tmp}, {};", j * slots));
        k.line(format!("min.u32 {tmp}, {tmp}, {n_less};"));
        k.line(format!("mad.lo.u32 {tmp}, {tmp}, {s}, {column};"));
        k.line(format!(
            "mad.wide.u32 {wq}, {tmp}, {block_bytes}, {w_nibbles};"
        ));
        if scheme == GemvWeights::Q4_0 {
            k.line(format!("mad.wide.u32 {ws}, {tmp}, 2, {w_scales};"));
        } else {
            // a 64-column group's word: block `b` of the matrix reads word `b / 2`
            k.line(format!("shr.u32 {tmp}, {tmp}, 1;"));
            k.line(format!("mad.wide.u32 {ws}, {tmp}, 4, {w_scales};"));
        }
        weight_rows.push((wq, ws));
    }
    // each token's codes and records at this lane's column (a token past `m` reads the last one and stores nothing)
    let one_less = k.reg(RegClass::B32);
    k.line(format!("sub.u32 {one_less}, {m}, 1;"));
    let mut token_rows = Vec::new();
    for t in 0..tokens {
        let (xc, xb) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
        k.line(format!("min.u32 {tmp}, {one_less}, {t};"));
        k.line(format!("mul.lo.u32 {tmp}, {tmp}, {s};"));
        k.line(format!("add.u32 {tmp}, {tmp}, {column};"));
        k.line(format!("mad.wide.u32 {xc}, {tmp}, 32, {x_codes};"));
        k.line(format!(
            "mad.wide.u32 {xb}, {tmp}, {BLOCK_RECORD_BYTES}, {x_blocks};"
        ));
        token_rows.push((xc, xb));
    }
    // the term of (row slot + j slots, token t) at column `column`: word `9 chain + column % 8` of chain
    // `(row * tokens + t) * width / 8 + column / 8`
    let term_at = k.reg(RegClass::B32);
    k.line(format!(
        "mul.lo.u32 {term_at}, {slot}, {};",
        tokens * steps_a_round * 36
    ));
    k.line(format!("shr.u32 {tmp}, {column}, 3;"));
    k.line(format!("mad.lo.u32 {term_at}, {tmp}, 36, {term_at};"));
    k.line(format!("and.b32 {tmp}, {column}, 7;"));
    k.line(format!("mad.lo.u32 {term_at}, {tmp}, 4, {term_at};"));
    k.line(format!("add.u32 {term_at}, {term_at}, {terms_at};"));
    // the chains and pairs of this lane: chain `lane + 32 i` is (pair, step) = (chain / steps, chain % steps), its terms
    // at word `9 chain`, its step at `pair * stride + step`; pair `lane + 32 i` is (row, token) = (pair / tokens,
    // pair % tokens)
    let chain_count = chains.div_ceil(32);
    let pair_count = pairs.div_ceil(32);
    let chain_live: Vec<Reg> = (0..chain_count).map(|_| k.reg(RegClass::Pred)).collect();
    let pair_live: Vec<Reg> = (0..pair_count).map(|_| k.reg(RegClass::Pred)).collect();
    let (chain_from, chain_to) = (
        regs(&mut k, RegClass::B32, chain_count as usize),
        regs(&mut k, RegClass::B32, chain_count as usize),
    );
    let (pair_from, pair_row, pair_token) = (
        regs(&mut k, RegClass::B32, pair_count as usize),
        regs(&mut k, RegClass::B32, pair_count as usize),
        regs(&mut k, RegClass::B32, pair_count as usize),
    );
    let tmp2 = k.reg(RegClass::B32);
    for i in 0..chain_count as usize {
        k.line(format!("add.u32 {tmp}, {lane}, {};", 32 * i));
        k.line(format!("setp.lt.u32 {}, {tmp}, {chains};", chain_live[i]));
        k.line(format!(
            "mad.lo.u32 {}, {tmp}, 36, {terms_at};",
            chain_from[i]
        ));
        k.line(format!("div.u32 {tmp2}, {tmp}, {steps_a_round};"));
        k.line(format!("rem.u32 {tmp}, {tmp}, {steps_a_round};"));
        k.line(format!("mad.lo.u32 {tmp2}, {tmp2}, {step_stride}, {tmp};"));
        k.line(format!(
            "mad.lo.u32 {}, {tmp2}, 4, {steps_at};",
            chain_to[i]
        ));
    }
    for i in 0..pair_count as usize {
        k.line(format!("add.u32 {tmp}, {lane}, {};", 32 * i));
        k.line(format!("setp.lt.u32 {}, {tmp}, {pairs};", pair_live[i]));
        k.line(format!(
            "mad.lo.u32 {}, {tmp}, {}, {steps_at};",
            pair_from[i],
            step_stride * 4
        ));
        k.line(format!("div.u32 {}, {tmp}, {tokens};", pair_row[i]));
        k.line(format!("rem.u32 {}, {tmp}, {tokens};", pair_token[i]));
    }
    let totals = regs(&mut k, RegClass::F32, pair_count as usize);
    for total in &totals {
        k.line(format!("mov.b32 {total}, 0f00000000;"));
    }
    let wv = regs(&mut k, RegClass::B32, 4);
    let nib: Vec<Vec<Reg>> = (0..per_lane)
        .map(|_| regs(&mut k, RegClass::B32, 8))
        .collect();
    let scales = regs(&mut k, RegClass::F32, per_lane as usize);
    let biases = regs(&mut k, RegClass::F32, per_lane as usize);
    let (pair, low) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    let wv8 = regs(&mut k, RegClass::B32, 8);
    let xv = regs(&mut k, RegClass::B32, 8);
    let (xs_bits, xsum, dot) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    let (xs, product, fd, peer, step) = (
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
    );
    let half = k.reg(RegClass::B16);
    k.line(format!("mov.u32 {c}, 0;"));
    k.label("ROUND")?;
    if let Some((_, at_block, lane_live, _)) = ragged {
        k.line(format!("mad.lo.u32 {at_block}, {c}, {width}, {column};"));
        k.line(format!("setp.lt.u32 {lane_live}, {at_block}, {s};"));
    }
    // this round's column block of each of the lane's rows, its codes laid in the activation codes' order: word `i`
    // the codes of columns `4i..4i + 3`
    for (j, (wq, ws)) in weight_rows.iter().enumerate() {
        match scheme {
            GemvWeights::Q4_0 | GemvWeights::Affine { bits: 4 } => {
                // the low nibbles are codes 4i.., the high 16 + 4i.. (an affine block packed in `Q4_0`'s order)
                k.line(format!(
                    "{live}ld.global.nc.v4.u32 {{{},{},{},{}}}, [{wq}];",
                    wv[0], wv[1], wv[2], wv[3]
                ));
                if scheme == GemvWeights::Q4_0 {
                    k.line(format!("{live}ld.global.nc.u16 {half}, [{ws}];"));
                    k.line(format!("cvt.f32.f16 {}, {half};", scales[j]));
                }
                for i in 0..4 {
                    k.line(format!("and.b32 {}, {}, 0x0f0f0f0f;", nib[j][i], wv[i]));
                    k.line(format!("shr.u32 {}, {}, 4;", nib[j][4 + i], wv[i]));
                    k.line(format!("and.b32 {0}, {0}, 0x0f0f0f0f;", nib[j][4 + i]));
                }
            }
            GemvWeights::Affine { .. } => {
                // a byte a code, the release's order
                k.line(format!(
                    "{live}ld.global.nc.v4.u32 {{{},{},{},{}}}, [{wq}];",
                    wv8[0], wv8[1], wv8[2], wv8[3]
                ));
                k.line(format!(
                    "{live}ld.global.nc.v4.u32 {{{},{},{},{}}}, [{wq}+16];",
                    wv8[4], wv8[5], wv8[6], wv8[7]
                ));
                for i in 0..8 {
                    k.line(format!("mov.b32 {}, {};", nib[j][i], wv8[i]));
                }
            }
        }
        if scheme != GemvWeights::Q4_0 {
            k.line(format!("{live}ld.global.nc.u32 {pair}, [{ws}];"));
            k.line(format!("shl.b32 {low}, {pair}, 16;"));
            k.line(format!("mov.b32 {}, {low};", scales[j]));
            k.line(format!("and.b32 {low}, {pair}, 0xffff0000;"));
            k.line(format!("mov.b32 {}, {low};", biases[j]));
        }
        k.line(format!("add.u64 {wq}, {wq}, {};", width * block_bytes));
        // a round's `width` blocks are `width / 2` group words, the two-byte step of a `Q4_0` scale
        k.line(format!("add.u64 {ws}, {ws}, {};", width * 2));
    }
    for (t, (xc, xb)) in token_rows.iter().enumerate() {
        k.line(format!(
            "{live}ld.global.nc.v4.u32 {{{},{},{},{}}}, [{xc}];",
            xv[0], xv[1], xv[2], xv[3]
        ));
        k.line(format!(
            "{live}ld.global.nc.v4.u32 {{{},{},{},{}}}, [{xc}+16];",
            xv[4], xv[5], xv[6], xv[7]
        ));
        k.line(format!(
            "{live}ld.global.nc.v2.u32 {{{xs_bits}, {xsum}}}, [{xb}];"
        ));
        k.line(format!("mov.b32 {xs}, {xs_bits};"));
        k.line(format!("add.u64 {xc}, {xc}, {};", width * 32));
        k.line(format!(
            "add.u64 {xb}, {xb}, {};",
            width * BLOCK_RECORD_BYTES
        ));
        for (j, codes) in nib.iter().enumerate() {
            k.line(format!("mov.u32 {dot}, 0;"));
            for i in 0..8 {
                k.line(format!(
                    "dp4a.u32.s32 {dot}, {}, {}, {dot};",
                    codes[i], xv[i]
                ));
            }
            if scheme == GemvWeights::Q4_0 {
                // `sum q x - 8 sum x`, then `(d * x_scale) * f32(s)`
                k.line(format!("mad.lo.s32 {dot}, {xsum}, -8, {dot};"));
                k.line(format!("cvt.rn.f32.s32 {fd}, {dot};"));
                k.line(format!("mul.rn.f32 {product}, {}, {xs};", scales[j]));
                k.line(format!("mul.rn.f32 {product}, {product}, {fd};"));
            } else {
                // `x_scale * ((s * f32(S)) + (b * f32(sum x)))`
                k.line(format!("cvt.rn.f32.s32 {fd}, {dot};"));
                k.line(format!("mul.rn.f32 {product}, {}, {fd};", scales[j]));
                k.line(format!("cvt.rn.f32.s32 {fd}, {xsum};"));
                k.line(format!("mul.rn.f32 {fd}, {}, {fd};", biases[j]));
                k.line(format!("add.rn.f32 {product}, {product}, {fd};"));
                k.line(format!("mul.rn.f32 {product}, {xs}, {product};"));
            }
            let at = (j as u32 * slots * tokens + t as u32) * steps_a_round * 36;
            k.line(format!("st.shared.f32 [{term_at}+{at}], {product};"));
        }
    }
    // each (row, token, step): its eight terms in block order, from +0
    k.line("bar.warp.sync 0xffffffff;");
    for i in 0..chain_count as usize {
        k.line(format!("mov.b32 {step}, 0f00000000;"));
        for e in 0..8 {
            k.line(format!(
                "@{} ld.shared.f32 {peer}, [{}+{}];",
                chain_live[i],
                chain_from[i],
                4 * e
            ));
            k.line(format!(
                "@{} add.rn.f32 {step}, {step}, {peer};",
                chain_live[i]
            ));
        }
        k.line(format!(
            "@{} st.shared.f32 [{}], {step};",
            chain_live[i], chain_to[i]
        ));
    }
    k.line("bar.warp.sync 0xffffffff;");
    // each (row, token) total takes the round's steps in order
    if let Some((whole_steps, at_block, _, step_live)) = ragged {
        for e in 0..steps_a_round {
            k.line(format!("mad.lo.u32 {at_block}, {c}, {steps_a_round}, {e};"));
            k.line(format!(
                "setp.lt.u32 {step_live}, {at_block}, {whole_steps};"
            ));
            for i in 0..pair_count as usize {
                k.line(format!(
                    "@{} ld.shared.f32 {peer}, [{}+{}];",
                    pair_live[i],
                    pair_from[i],
                    4 * e
                ));
                k.line(format!(
                    "@{step_live} add.rn.f32 {0}, {0}, {peer};",
                    totals[i]
                ));
            }
        }
    } else {
        for i in 0..pair_count as usize {
            for e in 0..steps_a_round {
                k.line(format!(
                    "@{} ld.shared.f32 {peer}, [{}+{}];",
                    pair_live[i],
                    pair_from[i],
                    4 * e
                ));
                k.line(format!(
                    "@{} add.rn.f32 {1}, {1}, {peer};",
                    pair_live[i], totals[i]
                ));
            }
        }
    }
    k.line(format!("add.u32 {c}, {c}, 1;"));
    k.line(format!("setp.lt.u32 {again}, {c}, {rounds};"));
    k.line(format!("@{again} bra ROUND;"));
    // pair (row, token): row `r0 + row` of the warp, stored where both are live
    for i in 0..pair_count as usize {
        k.line(format!("add.u32 {tmp}, {r0}, {};", pair_row[i]));
        k.line(format!(
            "setp.lt.and.u32 {ok}, {tmp}, {n}, {};",
            pair_live[i]
        ));
        k.line(format!(
            "setp.lt.and.u32 {ok}, {}, {m}, {ok};",
            pair_token[i]
        ));
        k.line(format!("mad.lo.u32 {tmp}, {}, {n}, {tmp};", pair_token[i]));
        k.line(format!("mad.wide.u32 {addr}, {tmp}, 4, {out};"));
        k.line(format!("@{ok} st.global.f32 [{addr}], {};", totals[i]));
    }
    k.line("ret;");
    k.finish()
}

/// Builds `affine{bits}_gather_f32(codes, pairs, ids, y, k, vocab)`: the rows of an MLX affine word table as the load
/// packs it ([`affine_gemv`]'s weights) by token, each value `(s * f32(q)) + b` (`.rn`, not fused) with its group's
/// scale `s` and bias `b` widened exactly; [`affine_gather_reference`] is the definition. `ids` `u32`, `y` `[rows][k]`
/// `f32`; a token at or past `vocab` writes a NaN row and reads nothing. Eight values a thread, block `(256, 1, 1)`, grid
/// [`super::kquant_gemm::gather_launch_config`] (2048 values of a row a block); `k` a multiple of 64.
///
/// # Errors
/// A width of codes other than 4 or 8 bits, or a builder error.
pub fn affine_gather_f32(target: Target, bits: u32) -> Result<PtxKernel, EmitError> {
    if !matches!(bits, 4 | 8) {
        return Err(EmitError::BadOperand(
            "an affine gather of 4- or 8-bit codes",
        ));
    }
    let mut k = KernelBuilder::new(target, &format!("affine{bits}_gather_f32"))?;
    k.exact_block([256, 1, 1])?;
    for name in ["codes", "pairs", "ids", "y"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "vocab"] {
        k.param(name, ArgKind::U32)?;
    }
    let (codes, pairs, ids, y) = (
        k.ld_param("codes")?,
        k.ld_param("pairs")?,
        k.ld_param("ids")?,
        k.ld_param("y")?,
    );
    let (kk, vocab) = (k.ld_param("k")?, k.ld_param("vocab")?);
    let r = regs(&mut k, RegClass::B32, 8);
    let (column, token, id, tmp, word, pair, bits_reg, code) =
        (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
    let words = regs(&mut k, RegClass::B32, 2);
    let (done, past) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    let (at, out) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let f = regs(&mut k, RegClass::F32, 3);
    let (scale, bias, value) = (f[0], f[1], f[2]);
    let values = regs(&mut k, RegClass::F32, 8);
    k.line(format!("mov.u32 {column}, %ctaid.x;"));
    k.line(format!("mov.u32 {tmp}, %tid.x;"));
    k.line(format!("shl.b32 {tmp}, {tmp}, 3;"));
    k.line(format!("mad.lo.u32 {column}, {column}, 2048, {tmp};"));
    k.line(format!("setp.ge.u32 {done}, {column}, {kk};"));
    k.line(format!("@{done} ret;"));
    k.line(format!("mov.u32 {token}, %ctaid.y;"));
    k.line(format!("mad.wide.u32 {at}, {token}, 4, {ids};"));
    k.line(format!("ld.global.nc.u32 {id}, [{at}];"));
    k.line(format!("mad.lo.u32 {tmp}, {token}, {kk}, {column};"));
    k.line(format!("mad.wide.u32 {out}, {tmp}, 4, {y};"));
    k.line(format!("setp.ge.u32 {past}, {id}, {vocab};"));
    k.line("@!".to_owned() + &format!("{past} bra READ;"));
    for v in &values {
        k.line(format!("mov.b32 {v}, 0f7FC00000;"));
    }
    k.line("bra STORE;");
    k.label("READ")?;
    // the eight codes of columns `column..column + 8`, and their group's word
    k.line(format!("mad.lo.u32 {tmp}, {id}, {kk}, {column};"));
    if bits == 4 {
        // `Q4_0`'s block order: the eight bytes `16 (c / 32) + c % 16`, the low nibbles below column 16 of the block
        k.line(format!("and.b32 {word}, {tmp}, 16;"));
        k.line(format!("shr.u32 {word}, {word}, 2;"));
        k.line(format!("and.b32 {code}, {tmp}, 15;"));
        k.line(format!("shr.u32 {tmp}, {tmp}, 5;"));
        k.line(format!("mad.lo.u32 {tmp}, {tmp}, 16, {code};"));
        k.line(format!("cvt.u64.u32 {at}, {tmp};"));
        k.line(format!("add.u64 {at}, {at}, {codes};"));
        k.line(format!(
            "ld.global.nc.v2.u32 {{{}, {}}}, [{at}];",
            words[0], words[1]
        ));
    } else {
        k.line(format!("cvt.u64.u32 {at}, {tmp};"));
        k.line(format!("add.u64 {at}, {at}, {codes};"));
        k.line(format!(
            "ld.global.nc.v2.u32 {{{}, {}}}, [{at}];",
            words[0], words[1]
        ));
    }
    k.line(format!("mad.lo.u32 {tmp}, {id}, {kk}, {column};"));
    k.line(format!("shr.u32 {tmp}, {tmp}, 6;"));
    k.line(format!("mad.wide.u32 {at}, {tmp}, 4, {pairs};"));
    k.line(format!("ld.global.nc.u32 {pair}, [{at}];"));
    k.line(format!("shl.b32 {bits_reg}, {pair}, 16;"));
    k.line(format!("mov.b32 {scale}, {bits_reg};"));
    k.line(format!("and.b32 {bits_reg}, {pair}, 0xffff0000;"));
    k.line(format!("mov.b32 {bias}, {bits_reg};"));
    for (i, v) in values.iter().enumerate() {
        if bits == 4 {
            // `word` holds the nibble's shift, 0 or 4
            k.line(format!("add.u32 {bits_reg}, {word}, {};", 8 * (i % 4)));
            k.line(format!("bfe.u32 {code}, {}, {bits_reg}, 4;", words[i / 4]));
        } else {
            k.line(format!(
                "bfe.u32 {code}, {}, {}, 8;",
                words[i / 4],
                8 * (i % 4)
            ));
        }
        k.line(format!("cvt.rn.f32.u32 {value}, {code};"));
        k.line(format!("mul.rn.f32 {value}, {scale}, {value};"));
        k.line(format!("add.rn.f32 {v}, {value}, {bias};"));
    }
    k.label("STORE")?;
    k.line(format!(
        "st.global.v4.f32 [{out}], {{{}, {}, {}, {}}};",
        values[0], values[1], values[2], values[3]
    ));
    k.line(format!(
        "st.global.v4.f32 [{out}+16], {{{}, {}, {}, {}}};",
        values[4], values[5], values[6], values[7]
    ));
    k.line("ret;");
    k.finish()
}

/// **The definition of [`affine_gather_f32`]'s value** of column `j` of a word table row (`codes` its packed bytes,
/// `pairs` its group words).
#[must_use]
pub fn affine_gather_reference((codes, pairs): (&[u8], &[u32]), j: usize, bits: u32) -> f32 {
    let code = if bits == 8 {
        codes[j]
    } else {
        (codes[j / 32 * 16 + j % 16] >> (4 * (j % 32 / 16))) & 15
    };
    let pair = pairs[j / 64];
    (f32::from_bits(pair << 16) * f32::from(code)) + f32::from_bits(pair & 0xffff_0000)
}

/// The launch of [`q4_0_gemv`] built for `tokens`, `width` and `rows` for `n` rows of `k` columns and `m <= tokens`
/// tokens on `target` (a width of 8, 16 or 32, one that divides a row's blocks unless `target` walks a ragged round,
/// [`gemv_walks_ragged`]; a row count of whole row slots); `None` outside them.
#[must_use]
pub fn gemv_launch_config(
    target: Target,
    k: u32,
    n: u32,
    m: u32,
    tokens: u32,
    width: u32,
    rows: u32,
) -> Option<LaunchConfig> {
    (k > 0
        && k.is_multiple_of(256)
        && [8, 16, 32].contains(&width)
        && (gemv_walks_ragged(target) || (k / 32).is_multiple_of(width))
        && n > 0
        && (1..=tokens).contains(&m)
        && tokens <= GEMV_MOST_TOKENS
        && rows > 0
        && rows <= GEMV_MOST_ROWS
        && rows.is_multiple_of(32 / width)
        && u64::from(n) * u64::from(k / 32) <= u64::from(u32::MAX) / 16
        && u64::from(m) * u64::from(k) <= u64::from(u32::MAX))
    .then(|| LaunchConfig {
        grid: [n.div_ceil(rows).div_ceil(4), 1, 1],
        block: [128, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_split_moves_the_files_bytes() {
        let (rows, columns) = (2, 256);
        let plane: Vec<u8> = (0..rows * columns / 32 * Q4_0_BLOCK_BYTES)
            .map(|i| (i * 7 + 3) as u8)
            .collect();
        let (nibbles, scales) = q4_0_split(&plane, rows, columns).expect("a plane");
        assert_eq!(nibbles.len(), rows * columns / 2);
        assert_eq!(scales.len(), rows * columns / 32 * 2);
        for block in 0..rows * columns / 32 {
            let file = &plane[block * 18..block * 18 + 18];
            assert_eq!(&scales[block * 2..block * 2 + 2], &file[..2]);
            assert_eq!(&nibbles[block * 16..block * 16 + 16], &file[2..]);
        }
        assert!(q4_0_split(&plane, rows, 128).is_none());
        assert!(q4_0_split(&plane[1..], rows, columns).is_none());
    }

    #[test]
    fn every_targets_choice_is_a_launch_of_whole_row_slots() {
        for target in Target::ALL {
            for k in (256..=16384).step_by(256) {
                for m in 1..=GEMV_MOST_TOKENS {
                    let (width, rows) = gemv_shape(target, k, m);
                    assert!(
                        rows.is_multiple_of(32 / width) && rows <= GEMV_MOST_ROWS,
                        "{target:?} k {k} m {m}"
                    );
                    assert!(
                        gemv_launch_config(target, k, 256, m, m, width, rows).is_some(),
                        "{target:?} k {k} m {m}"
                    );
                    if target != Target::Sm121a {
                        assert!(
                            (k / 32).is_multiple_of(width)
                                && (width == 32 || !(k / 32).is_multiple_of(2 * width)),
                            "k {k}: the widest round that divides"
                        );
                    }
                }
            }
        }
        let rows = |k, ms: &[u32]| -> Vec<u32> {
            ms.iter()
                .map(|&m| gemv_shape(Target::Sm86, k, m).1)
                .collect()
        };
        assert_eq!(
            [1536, 2048, 256].map(|k| gemv_shape(Target::Sm86, k, 1).0),
            [16, 32, 8]
        );
        assert_eq!(rows(12288, &[1, 2, 3, 4, 8]), [1, 6, 6, 5, 5]);
        assert_eq!(rows(1536, &[1, 3, 4, 8]), [2, 2, 4, 4]);
        assert_eq!(rows(256, &[1, 8]), [4, 4]);
        assert_eq!(
            [1, 4, 5, 8].map(|m| gemv_shape(Target::Sm121a, 5376, m)),
            [(32, 1), (32, 1), (32, 2), (32, 2)]
        );
        assert_eq!(
            gemv_launch_config(Target::Sm121a, 5376, 256, 1, 1, 24, 4),
            None
        );
    }

    #[test]
    fn the_kernels_build_and_their_launches_hold_the_shapes() {
        q4_0_quantize_f32(Target::Sm86).expect("quantiser");
        for tokens in 1..=GEMV_MOST_TOKENS {
            for (width, rows) in [(32, 1), (32, 8), (16, 2), (16, 8), (8, 4), (8, 8)] {
                q4_0_gemv(Target::Sm86, tokens, width, rows).expect("gemv");
            }
        }
        assert!(q4_0_gemv(Target::Sm86, 0, 32, 1).is_err());
        assert!(q4_0_gemv(Target::Sm86, GEMV_MOST_TOKENS + 1, 32, 1).is_err());
        assert!(q4_0_gemv(Target::Sm86, 1, 16, 1).is_err());
        assert!(q4_0_gemv(Target::Sm86, 1, 24, 4).is_err());
        assert!(q4_0_gemv(Target::Sm86, 1, 32, GEMV_MOST_ROWS + 1).is_err());
        let tile = super::super::kquant_gemm::q40_gemm(Target::Sm86, 4, 8).expect("tile product");
        assert!(
            tile.image
                .text()
                .contains("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32")
        );
        assert!(!tile.image.text().contains("fma.rn.f32"), "no fused step");
        for bits in [4, 8] {
            for tokens in [1, 3, 8] {
                for (width, rows) in [(32, 1), (32, 5), (16, 2), (8, 4)] {
                    affine_gemv(Target::Sm121a, tokens, width, rows, bits).expect("affine gemv");
                }
            }
            let gather = affine_gather_f32(Target::Sm121a, bits).expect("affine gather");
            assert!(
                !gather.image.text().contains("fma.rn.f32"),
                "no fused value"
            );
        }
        assert!(affine_gemv(Target::Sm86, 1, 32, 1, 6).is_err());
        let affine = affine_gemv(Target::Sm86, 3, 16, 4, 4).expect("affine gemv");
        assert!(!affine.image.text().contains("fma.rn.f32"), "no fused term");
        let gemv = q4_0_gemv(Target::Sm86, 3, 16, 4).expect("gemv");
        assert!(!gemv.image.text().contains("fma.rn.f32"), "no fused step");
        assert_eq!(
            gemv_launch_config(Target::Sm86, 1536, 2048, 1, 1, 16, 2)
                .expect("decode")
                .grid,
            [256, 1, 1]
        );
        assert!(gemv_launch_config(Target::Sm86, 1536, 2048, 4, 3, 16, 2).is_none());
        // a ragged last round: 48 blocks walked 32 a round where the target walks one, refused where it does not
        assert!(gemv_launch_config(Target::Sm121a, 1536, 2048, 1, 1, 32, 2).is_some());
        assert!(gemv_launch_config(Target::Sm86, 1536, 2048, 1, 1, 32, 2).is_none());
        assert!(gemv_launch_config(Target::Sm86, 1536, 2048, 1, 1, 24, 4).is_none());
        assert!(gemv_launch_config(Target::Sm86, 1536, 2048, 1, 1, 16, 1).is_none());
        assert!(gemv_launch_config(Target::Sm86, 1000, 2048, 1, 1, 8, 4).is_none());
        assert_eq!(
            quantize_launch_config(1536, 3).expect("quantise").grid,
            [36, 1, 1]
        );
    }
}
