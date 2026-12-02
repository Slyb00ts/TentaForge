// =============================================================================
// File: q4_0_gemm.rs
// Description: The file's Q4_0 weights against activations quantised to Q8 blocks of 32, bit for bit the CPU Gemma 4
//              oracle's product: the activation quantiser, a matrix-vector product for passes of few tokens (`dp4a`)
//              and a tiled product on the integer matrix unit (`mma.m16n8k32 u8 x s8`) for prompt passes.
// Example: q4_0_gemm_tiled(Target::Sm86)?
// =============================================================================

//! **Arithmetic** (the CPU oracle's, `tenta_backend_cpu::gemma4_oracle`, ADR-0016 amendment of 2026-12-02):
//! - An activation block of 32 values has the scale `amax / 127` (`div.rn`) and the codes
//!   `clamp(rni(x * (127 / amax)), -127, 127)` (`div.rn`, then `mul.rn`, rounded to nearest even). A block of zeros has
//!   scale 0 and codes 0. A block that holds an infinity or a NaN gets a NaN scale, so its outputs are NaN and the pick
//!   names the row. The definitions agree on every finite block: the CPU refuses an infinity, but its maximum passes
//!   over a NaN, which it quantises to code 0.
//! - A weight block is the file's: an `f16` scale `d` and 32 codes `q - 8`, `q` a nibble.
//! - A block's dot `s = sum (q - 8) x` is an exact integer, computed as `sum q x - 8 sum x`: the unsigned nibbles times
//!   the signed codes, less eight times the codes' sum, which the quantiser keeps beside the scale.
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

/// Weight rows of a block of [`q4_0_gemm_tiled`] (eight warps of 16).
pub const TILED_ROWS: u32 = 128;
/// Tokens of a block of [`q4_0_gemm_tiled`].
pub const TILED_TOKENS: u32 = 64;
/// Stages of the `cp.async` ring of [`q4_0_gemm_tiled`].
pub const TILED_STAGES: u32 = 3;

// a stage of the tiled product: 64 columns (two blocks) of 128 weight rows and 64 tokens
const A_ROW: u32 = 48;
const A_BYTES: u32 = TILED_ROWS * A_ROW;
const A_SCALES: u32 = A_BYTES;
const B_CODES: u32 = A_SCALES + TILED_ROWS * 4;
const B_ROW: u32 = 80;
const B_RECORDS: u32 = B_CODES + TILED_TOKENS * B_ROW;
const STAGE_BYTES: u32 = B_RECORDS + TILED_TOKENS * 16;
const THREADS: u32 = TILED_ROWS * 2;

const _: () = assert!(TILED_STAGES * STAGE_BYTES <= 48 * 1024);
const _: () = assert!(STAGE_BYTES.is_multiple_of(16));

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
    let r = regs(k, RegClass::B32, 5);
    let (bits, field, q, sum, other) = (r[0], r[1], r[2], r[3], r[4]);
    let p = regs(k, RegClass::Pred, 3);
    let (nonfinite, zero, first) = (p[0], p[1], p[2]);
    let f = regs(k, RegClass::F32, 4);
    let (amax, peer, inverse, scale) = (f[0], f[1], f[2], f[3]);
    k.line(format!("abs.f32 {amax}, {value};"));
    for offset in [16, 8, 4, 2, 1] {
        k.line(format!(
            "shfl.sync.bfly.b32 {peer}, {amax}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("max.NaN.f32 {amax}, {amax}, {peer};"));
    }
    k.line(format!("mov.b32 {bits}, {amax};"));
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
    k.line(format!("mov.u32 {sum}, {q};"));
    for offset in [16, 8, 4, 2, 1] {
        k.line(format!(
            "shfl.sync.bfly.b32 {other}, {sum}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("add.s32 {sum}, {sum}, {other};"));
    }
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

/// Column blocks a round of [`q4_0_gemv`] walks for `k` columns: 32, 16 or 8, the most that divide a row's blocks.
#[must_use]
pub const fn gemv_width(k: u32) -> u32 {
    let blocks = k / 32;
    if blocks.is_multiple_of(32) {
        32
    } else if blocks.is_multiple_of(16) {
        16
    } else {
        8
    }
}

/// The weight rows a warp of [`q4_0_gemv`] answers for `k` columns and `m` tokens, a row of the measured table
/// (`evidence/TF-P02-104/nvidia-gemma4-q4_0-product-20261202.md`, sm_86): a token's activation block a lane loads serves
/// every row, so more tokens take more rows, up to where the warps' shared terms cut the blocks a multiprocessor holds.
/// Every count answers the same bits; the permanent card test holds each.
#[must_use]
pub const fn gemv_rows(k: u32, m: u32) -> u32 {
    match (gemv_width(k), m) {
        (32, 1) => 1,
        (32, 2 | 3) => 6,
        (32, _) => 5,
        (16, 1..=3) => 2,
        _ => 4,
    }
}

/// The most weight rows a warp of [`q4_0_gemv`] answers.
pub const GEMV_MOST_ROWS: u32 = 8;

/// Builds `q4_0_gemv_t{tokens}_w{width}_r{rows}(w_nibbles, w_scales, x_codes, x_blocks, out, k, n, m)`: the product of
/// `n` weight rows by `m <= tokens` tokens (`k` a multiple of 256 whose blocks `width` divides), `out[token][row]`, the
/// definition at the top of this file.
///
/// A warp answers `rows` consecutive rows and walks their columns `width` blocks a round. Lane `l` holds column block
/// `l % width` of the round for the rows `l / width + j * 32 / width`, and loads each token's activation block once for
/// all of them. A lane's term of a block is `(d * x_scale) * f32(s)`, written to the warp's shared terms. Then each
/// (row, token, step) is added in block order by one lane, and each (row, token) total takes the round's steps in order
/// in one lane's register, stored after the last round. Block `(128, 1, 1)`, grid [`gemv_launch_config`];
/// `w_nibbles` and `x_codes` 16-byte aligned, `x_blocks` 8-byte and `w_scales` 2-byte.
///
/// # Errors
/// A token count outside `1..=GEMV_MOST_TOKENS`, a width other than 8, 16 or 32, a row count that is not a multiple of
/// `32 / width` or past [`GEMV_MOST_ROWS`], or a builder error.
#[allow(clippy::too_many_lines)]
pub fn q4_0_gemv(
    target: Target,
    tokens: u32,
    width: u32,
    rows: u32,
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
    let mut k = KernelBuilder::new(target, &format!("q4_0_gemv_t{tokens}_w{width}_r{rows}"))?;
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
    k.line(format!("div.u32 {rounds}, {s}, {width};"));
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
        k.line(format!("mad.wide.u32 {wq}, {tmp}, 16, {w_nibbles};"));
        k.line(format!("mad.wide.u32 {ws}, {tmp}, 2, {w_scales};"));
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
    // this round's column block of each of the lane's rows: the low nibbles are codes 4i.., the high 16 + 4i..
    for (j, (wq, ws)) in weight_rows.iter().enumerate() {
        k.line(format!(
            "ld.global.nc.v4.u32 {{{},{},{},{}}}, [{wq}];",
            wv[0], wv[1], wv[2], wv[3]
        ));
        k.line(format!("ld.global.nc.u16 {half}, [{ws}];"));
        k.line(format!("cvt.f32.f16 {}, {half};", scales[j]));
        for i in 0..4 {
            k.line(format!("and.b32 {}, {}, 0x0f0f0f0f;", nib[j][i], wv[i]));
            k.line(format!("shr.u32 {}, {}, 4;", nib[j][4 + i], wv[i]));
            k.line(format!("and.b32 {0}, {0}, 0x0f0f0f0f;", nib[j][4 + i]));
        }
        k.line(format!("add.u64 {wq}, {wq}, {};", width * 16));
        k.line(format!("add.u64 {ws}, {ws}, {};", width * 2));
    }
    for (t, (xc, xb)) in token_rows.iter().enumerate() {
        k.line(format!(
            "ld.global.nc.v4.u32 {{{},{},{},{}}}, [{xc}];",
            xv[0], xv[1], xv[2], xv[3]
        ));
        k.line(format!(
            "ld.global.nc.v4.u32 {{{},{},{},{}}}, [{xc}+16];",
            xv[4], xv[5], xv[6], xv[7]
        ));
        k.line(format!(
            "ld.global.nc.v2.u32 {{{xs_bits}, {xsum}}}, [{xb}];"
        ));
        k.line(format!("mov.b32 {xs}, {xs_bits};"));
        k.line(format!("add.u64 {xc}, {xc}, {};", width * 32));
        k.line(format!(
            "add.u64 {xb}, {xb}, {};",
            width * BLOCK_RECORD_BYTES
        ));
        for (j, codes) in nib.iter().enumerate() {
            // `sum q x - 8 sum x`, then `(d * x_scale) * f32(s)`
            k.line(format!("mov.u32 {dot}, 0;"));
            for i in 0..8 {
                k.line(format!(
                    "dp4a.u32.s32 {dot}, {}, {}, {dot};",
                    codes[i], xv[i]
                ));
            }
            k.line(format!("mad.lo.s32 {dot}, {xsum}, -8, {dot};"));
            k.line(format!("cvt.rn.f32.s32 {fd}, {dot};"));
            k.line(format!("mul.rn.f32 {product}, {}, {xs};", scales[j]));
            k.line(format!("mul.rn.f32 {product}, {product}, {fd};"));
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

/// The launch of [`q4_0_gemv`] built for `tokens`, `width` and `rows` for `n` rows of `k` columns and `m <= tokens`
/// tokens; `None` unless `width` is `k`'s [`gemv_width`].
#[must_use]
pub fn gemv_launch_config(
    k: u32,
    n: u32,
    m: u32,
    tokens: u32,
    width: u32,
    rows: u32,
) -> Option<LaunchConfig> {
    (k > 0
        && k.is_multiple_of(256)
        && width == gemv_width(k)
        && n > 0
        && (1..=tokens).contains(&m)
        && tokens <= GEMV_MOST_TOKENS
        && rows > 0
        && rows <= GEMV_MOST_ROWS
        && rows.is_multiple_of(32 / gemv_width(k))
        && u64::from(n) * u64::from(k / 32) <= u64::from(u32::MAX) / 16
        && u64::from(m) * u64::from(k) <= u64::from(u32::MAX))
    .then(|| LaunchConfig {
        grid: [n.div_ceil(rows).div_ceil(4), 1, 1],
        block: [128, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Builds `q4_0_gemm_tiled(w_nibbles, w_scales, x_codes, x_blocks, out, k, n, m)`: the product of [`q4_0_gemv`] for
/// prompt passes, on the integer matrix unit.
///
/// A block covers [`TILED_ROWS`] weight rows by [`TILED_TOKENS`] tokens through a ring of [`TILED_STAGES`] stages of 64
/// columns (`cp.async`); eight warps of 16 rows by 64 tokens. A block's dot is one `mma.m16n8k32` of the unsigned
/// nibbles by the signed codes, less eight times the codes' sum. Each output keeps its step and its total in registers
/// and adds the terms in block order, so the same bits as [`q4_0_gemv`]. Block `(256, 1, 1)`, grid
/// [`tiled_launch_config`]; `w_nibbles`, `x_codes` and `x_blocks` 16-byte aligned, `w_scales` 4-byte.
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn q4_0_gemm_tiled(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "q4_0_gemm_tiled")?;
    k.exact_block([THREADS, 1, 1])?;
    k.shared(TILED_STAGES * STAGE_BYTES, 0);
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
    let r = regs(&mut k, RegClass::B32, 14);
    let (tid, wid, g, t, row_base, tok_base, chunks, n_less, tmp, tmp2, sbase, s, half_k, row) = (
        r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13],
    );
    let pr = regs(&mut k, RegClass::Pred, 6);
    let (empty, scale_duty, record_duty, more, again, fold) =
        (pr[0], pr[1], pr[2], pr[3], pr[4], pr[5]);
    k.line(format!("setp.eq.u32 {empty}, {m}, 0;"));
    k.line(format!("@{empty} ret;"));
    k.line(format!("shr.u32 {chunks}, {kk}, 6;"));
    k.line(format!("shr.u32 {s}, {kk}, 5;"));
    k.line(format!("shr.u32 {half_k}, {kk}, 1;"));
    k.line(format!("sub.u32 {n_less}, {n}, 1;"));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("shr.u32 {g}, {tid}, 2;"));
    k.line(format!("and.b32 {g}, {g}, 7;"));
    k.line(format!("and.b32 {t}, {tid}, 3;"));
    // token tiles vary fastest across the grid: the blocks that share a weight tile run together and meet it in L2
    k.line(format!("mov.u32 {tmp}, %ctaid.y;"));
    k.line(format!("mul.lo.u32 {row_base}, {tmp}, {TILED_ROWS};"));
    k.line(format!("mov.u32 {tmp}, %ctaid.x;"));
    k.line(format!("mul.lo.u32 {tok_base}, {tmp}, {TILED_TOKENS};"));
    k.line(format!("mov.u32 {sbase}, smem;"));

    // the copies of this thread a stage: a 16-byte half of a weight row's 32 bytes, a quarter of a token's 64 codes,
    // a weight row's two scales (threads 0..128) and a token's two records (threads 128..192)
    let d = regs(&mut k, RegClass::B64, 4);
    let (ga, gs, gb, gr) = (d[0], d[1], d[2], d[3]);
    let sd = regs(&mut k, RegClass::B32, 4);
    let (da, ds, db, dr) = (sd[0], sd[1], sd[2], sd[3]);
    // weights: row `tid / 2`, half `tid % 2`
    k.line(format!("shr.u32 {row}, {tid}, 1;"));
    k.line(format!("mad.lo.u32 {da}, {row}, {A_ROW}, 0;"));
    k.line(format!("and.b32 {tmp}, {tid}, 1;"));
    k.line(format!("mad.lo.u32 {da}, {tmp}, 16, {da};"));
    k.line(format!("add.u32 {tmp2}, {row_base}, {row};"));
    k.line(format!("min.u32 {tmp2}, {tmp2}, {n_less};"));
    k.line(format!("mul.wide.u32 {ga}, {tmp2}, {half_k};"));
    k.line(format!("add.u64 {ga}, {ga}, {w_nibbles};"));
    let wide = k.reg(RegClass::B64);
    k.line(format!("mul.wide.u32 {wide}, {tmp}, 16;"));
    k.line(format!("add.u64 {ga}, {ga}, {wide};"));
    // weight scales: row `tid`
    k.line(format!("setp.lt.u32 {scale_duty}, {tid}, {TILED_ROWS};"));
    k.line(format!("min.u32 {tmp}, {tid}, {};", TILED_ROWS - 1));
    k.line(format!("mad.lo.u32 {ds}, {tmp}, 4, {A_SCALES};"));
    k.line(format!("add.u32 {tmp2}, {row_base}, {tmp};"));
    k.line(format!("min.u32 {tmp2}, {tmp2}, {n_less};"));
    k.line(format!("mul.lo.u32 {tmp2}, {tmp2}, {s};"));
    k.line(format!("mad.wide.u32 {gs}, {tmp2}, 2, {w_scales};"));
    // codes: token `tid / 4`, quarter `tid % 4` (a token past `m` reads a live one, never stored)
    k.line(format!("shr.u32 {row}, {tid}, 2;"));
    k.line(format!("mad.lo.u32 {db}, {row}, {B_ROW}, {B_CODES};"));
    k.line(format!("and.b32 {tmp}, {tid}, 3;"));
    k.line(format!("mad.lo.u32 {db}, {tmp}, 16, {db};"));
    k.line(format!("add.u32 {tmp2}, {tok_base}, {row};"));
    k.line(format!("rem.u32 {tmp2}, {tmp2}, {m};"));
    k.line(format!("mul.wide.u32 {gb}, {tmp2}, {kk};"));
    k.line(format!("add.u64 {gb}, {gb}, {x_codes};"));
    k.line(format!("mul.wide.u32 {wide}, {tmp}, 16;"));
    k.line(format!("add.u64 {gb}, {gb}, {wide};"));
    // records: token `tid - 128`
    k.line(format!("setp.ge.u32 {record_duty}, {tid}, {TILED_ROWS};"));
    k.line(format!(
        "setp.lt.and.u32 {record_duty}, {tid}, {}, {record_duty};",
        TILED_ROWS + TILED_TOKENS
    ));
    k.line(format!("sub.u32 {tmp}, {tid}, {TILED_ROWS};"));
    k.line(format!("and.b32 {tmp}, {tmp}, {};", TILED_TOKENS - 1));
    k.line(format!("mad.lo.u32 {dr}, {tmp}, 16, {B_RECORDS};"));
    k.line(format!("add.u32 {tmp2}, {tok_base}, {tmp};"));
    k.line(format!("rem.u32 {tmp2}, {tmp2}, {m};"));
    k.line(format!("mul.lo.u32 {tmp2}, {tmp2}, {s};"));
    k.line(format!(
        "mad.wide.u32 {gr}, {tmp2}, {BLOCK_RECORD_BYTES}, {x_blocks};"
    ));

    let issue = |k: &mut KernelBuilder, stage: Reg, dst: Reg| {
        for (da, ga, advance, size, guard) in [
            (da, ga, 32, 16, String::new()),
            (db, gb, 64, 16, String::new()),
            (ds, gs, 4, 4, format!("@{scale_duty} ")),
            (dr, gr, 16, 16, format!("@{record_duty} ")),
        ] {
            let cache = if size == 16 { "cg" } else { "ca" };
            k.line(format!("add.u32 {dst}, {da}, {stage};"));
            k.line(format!("add.u32 {dst}, {dst}, {sbase};"));
            k.line(format!(
                "{guard}cp.async.{cache}.shared.global [{dst}], [{ga}], {size};"
            ));
            k.line(format!("add.u64 {ga}, {ga}, {advance};"));
        }
        k.line("cp.async.commit_group;");
    };
    let (stage_reg, dst, issued) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    k.line(format!("mov.u32 {issued}, 0;"));
    for stage in 0..TILED_STAGES - 1 {
        // a chunk past the end copies nothing but still commits a group, so the waits count the same
        k.line(format!("setp.lt.u32 {more}, {issued}, {chunks};"));
        k.line(format!("@!{more} bra SKIP{stage};"));
        k.line(format!("mov.u32 {stage_reg}, {};", stage * STAGE_BYTES));
        issue(&mut k, stage_reg, dst);
        k.line(format!("bra DONE{stage};"));
        k.label(&format!("SKIP{stage}"))?;
        k.line("cp.async.commit_group;");
        k.label(&format!("DONE{stage}"))?;
        k.line(format!("add.u32 {issued}, {issued}, 1;"));
    }

    let tiles = (TILED_TOKENS / 8) as usize;
    let steps: Vec<Vec<Reg>> = (0..tiles).map(|_| regs(&mut k, RegClass::F32, 4)).collect();
    let totals: Vec<Vec<Reg>> = (0..tiles).map(|_| regs(&mut k, RegClass::F32, 4)).collect();
    for reg in steps.iter().chain(&totals).flatten() {
        k.line(format!("mov.b32 {reg}, 0f00000000;"));
    }
    let a: [Reg; 4] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let (word0, word8) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    let b: [Reg; 2] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let zero: [Reg; 4] = std::array::from_fn(|_| k.reg(RegClass::B32));
    for reg in zero {
        k.line(format!("mov.u32 {reg}, 0;"));
    }
    let dots: [Reg; 4] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let records: [Reg; 4] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let (h0, h8) = (k.reg(RegClass::B16), k.reg(RegClass::B16));
    let (ws0, ws8, xs, product, fd) = (
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
    );
    // this thread's fragment addresses inside a stage: weight rows `16 wid + g` and `+ 8`, word `t`; tokens `8 j + g`
    // (B) and `8 j + 2 t`, `+ 1` (C)
    let (fa, fs, fb, fr) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    k.line(format!("mad.lo.u32 {tmp}, {wid}, 16, {g};"));
    k.line(format!("mad.lo.u32 {fa}, {tmp}, {A_ROW}, {sbase};"));
    k.line(format!("mad.lo.u32 {fa}, {t}, 4, {fa};"));
    k.line(format!("mad.lo.u32 {fs}, {tmp}, 4, {A_SCALES};"));
    k.line(format!("add.u32 {fs}, {fs}, {sbase};"));
    k.line(format!("mad.lo.u32 {fb}, {g}, {B_ROW}, {B_CODES};"));
    k.line(format!("mad.lo.u32 {fb}, {t}, 4, {fb};"));
    k.line(format!("add.u32 {fb}, {fb}, {sbase};"));
    k.line(format!("mad.lo.u32 {fr}, {t}, 32, {B_RECORDS};"));
    k.line(format!("add.u32 {fr}, {fr}, {sbase};"));
    let (read_off, write_off, count) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    let ring = TILED_STAGES * STAGE_BYTES;
    k.line(format!("mov.u32 {read_off}, 0;"));
    k.line(format!(
        "mov.u32 {write_off}, {};",
        (TILED_STAGES - 1) * STAGE_BYTES
    ));
    k.line(format!("mov.u32 {count}, 0;"));
    let wrap = k.reg(RegClass::Pred);
    k.label("LOOP")?;
    k.line(format!("cp.async.wait_group {};", TILED_STAGES - 2));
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
        // the two weight rows' code word `t` of block `u`: its low nibbles are codes `4 t..`, its high `16 + 4 t..`
        k.line(format!("add.u32 {tmp}, {fa}, {read_off};"));
        k.line(format!("ld.shared.u32 {word0}, [{tmp}+{}];", 16 * u));
        k.line(format!(
            "ld.shared.u32 {word8}, [{tmp}+{}];",
            16 * u + 8 * A_ROW
        ));
        k.line(format!("and.b32 {}, {word0}, 0x0f0f0f0f;", a[0]));
        k.line(format!("and.b32 {}, {word8}, 0x0f0f0f0f;", a[1]));
        k.line(format!("shr.u32 {}, {word0}, 4;", a[2]));
        k.line(format!("and.b32 {0}, {0}, 0x0f0f0f0f;", a[2]));
        k.line(format!("shr.u32 {}, {word8}, 4;", a[3]));
        k.line(format!("and.b32 {0}, {0}, 0x0f0f0f0f;", a[3]));
        k.line(format!("add.u32 {tmp}, {fs}, {read_off};"));
        k.line(format!("ld.shared.u16 {h0}, [{tmp}+{}];", 2 * u));
        k.line(format!("ld.shared.u16 {h8}, [{tmp}+{}];", 2 * u + 32));
        k.line(format!("cvt.f32.f16 {ws0}, {h0};"));
        k.line(format!("cvt.f32.f16 {ws8}, {h8};"));
        k.line(format!("add.u32 {tmp}, {fb}, {read_off};"));
        k.line(format!("add.u32 {tmp2}, {fr}, {read_off};"));
        for (j, step) in steps.iter().enumerate() {
            let tile = j as u32 * 8;
            k.line(format!(
                "ld.shared.u32 {}, [{tmp}+{}];",
                b[0],
                tile * B_ROW + 32 * u
            ));
            k.line(format!(
                "ld.shared.u32 {}, [{tmp}+{}];",
                b[1],
                tile * B_ROW + 32 * u + 16
            ));
            k.mma_u8s8_m16n8k32_to(dots, a, b, zero)?;
            // tokens `8 j + 2 t` and `+ 1`: each record's scale and code sum
            k.line(format!(
                "ld.shared.v2.u32 {{{},{}}}, [{tmp2}+{}];",
                records[0],
                records[1],
                tile * 16 + 8 * u
            ));
            k.line(format!(
                "ld.shared.v2.u32 {{{},{}}}, [{tmp2}+{}];",
                records[2],
                records[3],
                tile * 16 + 16 + 8 * u
            ));
            // c0 (row g, token 2t), c1 (row g, 2t + 1), c2 (row g + 8, 2t), c3 (row g + 8, 2t + 1)
            for (i, (weight, token)) in [(ws0, 0usize), (ws0, 1), (ws8, 0), (ws8, 1)]
                .into_iter()
                .enumerate()
            {
                let (scale, sum) = (records[2 * token], records[2 * token + 1]);
                k.line(format!("mad.lo.s32 {0}, {sum}, -8, {0};", dots[i]));
                k.line(format!("cvt.rn.f32.s32 {fd}, {};", dots[i]));
                k.line(format!("mov.b32 {xs}, {scale};"));
                k.line(format!("mul.rn.f32 {product}, {weight}, {xs};"));
                k.line(format!("mul.rn.f32 {product}, {product}, {fd};"));
                k.line(format!("add.rn.f32 {0}, {0}, {product};", step[i]));
            }
        }
    }
    // a step is four chunks: at its end each total takes its step and the step starts again from +0
    k.line(format!("and.b32 {tmp}, {count}, 3;"));
    k.line(format!("setp.eq.u32 {fold}, {tmp}, 3;"));
    for (step, total) in steps.iter().flatten().zip(totals.iter().flatten()) {
        k.line(format!("@{fold} add.rn.f32 {total}, {total}, {step};"));
        k.line(format!("@{fold} mov.b32 {step}, 0f00000000;"));
    }
    k.line(format!("add.u32 {read_off}, {read_off}, {STAGE_BYTES};"));
    k.line(format!("setp.eq.u32 {wrap}, {read_off}, {ring};"));
    k.line(format!("@{wrap} mov.u32 {read_off}, 0;"));
    k.line(format!("add.u32 {write_off}, {write_off}, {STAGE_BYTES};"));
    k.line(format!("setp.eq.u32 {wrap}, {write_off}, {ring};"));
    k.line(format!("@{wrap} mov.u32 {write_off}, 0;"));
    k.line(format!("add.u32 {count}, {count}, 1;"));
    k.line(format!("setp.lt.u32 {again}, {count}, {chunks};"));
    k.line(format!("@{again} bra LOOP;"));
    k.line("cp.async.wait_group 0;");

    // out[token][row]
    let (row0, row8, tok, idx) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    let (ok_row0, ok_row8, ok) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
    );
    let addr = k.reg(RegClass::B64);
    k.line(format!("mad.lo.u32 {row0}, {wid}, 16, {g};"));
    k.line(format!("add.u32 {row0}, {row0}, {row_base};"));
    k.line(format!("add.u32 {row8}, {row0}, 8;"));
    k.line(format!("setp.lt.u32 {ok_row0}, {row0}, {n};"));
    k.line(format!("setp.lt.u32 {ok_row8}, {row8}, {n};"));
    for (j, total) in totals.iter().enumerate() {
        for (i, (row, ok_row, token)) in [
            (row0, ok_row0, 0u32),
            (row0, ok_row0, 1),
            (row8, ok_row8, 0),
            (row8, ok_row8, 1),
        ]
        .into_iter()
        .enumerate()
        {
            k.line(format!("mad.lo.u32 {tok}, {t}, 2, {tok_base};"));
            k.line(format!("add.u32 {tok}, {tok}, {};", 8 * j as u32 + token));
            k.line(format!("setp.lt.and.u32 {ok}, {tok}, {m}, {ok_row};"));
            k.line(format!("mad.lo.u32 {idx}, {tok}, {n}, {row};"));
            k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
            k.line(format!("@{ok} st.global.f32 [{addr}], {};", total[i]));
        }
    }
    k.line("ret;");
    k.finish()
}

/// The launch of [`q4_0_gemm_tiled`] for `n` rows of `k` columns and `m` tokens.
#[must_use]
pub fn tiled_launch_config(k: u32, n: u32, m: u32) -> Option<LaunchConfig> {
    (k > 0
        && k.is_multiple_of(256)
        && n > 0
        && m > 0
        && u64::from(m) * u64::from(k) <= u64::from(u32::MAX)
        && u64::from(m) * u64::from(n) <= u64::from(u32::MAX)
        && u64::from(n) * u64::from(k / 2) <= u64::from(u32::MAX)
        && n.div_ceil(TILED_ROWS) <= 65_535)
        .then(|| LaunchConfig {
            grid: [m.div_ceil(TILED_TOKENS), n.div_ceil(TILED_ROWS), 1],
            block: [THREADS, 1, 1],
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
    fn a_round_walks_whole_steps_and_a_warp_whole_row_slots() {
        for k in (256..=16384).step_by(256) {
            let width = gemv_width(k);
            assert!(
                (k / 32).is_multiple_of(width) && width.is_multiple_of(8),
                "k {k}"
            );
            assert!(
                width == 32 || !(k / 32).is_multiple_of(2 * width),
                "k {k}: a wider round divides"
            );
            for m in 1..=GEMV_MOST_TOKENS {
                let rows = gemv_rows(k, m);
                assert!(
                    rows.is_multiple_of(32 / width) && rows <= GEMV_MOST_ROWS,
                    "k {k} m {m}"
                );
                assert!(
                    gemv_launch_config(k, 256, m, m, width, rows).is_some(),
                    "k {k} m {m}"
                );
            }
        }
        assert_eq!(
            (gemv_width(1536), gemv_width(2048), gemv_width(256)),
            (16, 32, 8)
        );
        assert_eq!(
            [1, 2, 3, 4, 8].map(|m| gemv_rows(12288, m)),
            [1, 6, 6, 5, 5]
        );
        assert_eq!([1, 3, 4, 8].map(|m| gemv_rows(1536, m)), [2, 2, 4, 4]);
        assert_eq!([1, 8].map(|m| gemv_rows(256, m)), [4, 4]);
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
        let tiled = q4_0_gemm_tiled(Target::Sm86).expect("tiled");
        assert!(
            tiled
                .image
                .text()
                .contains("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32")
        );
        assert!(!tiled.image.text().contains("fma.rn.f32"), "no fused step");
        let gemv = q4_0_gemv(Target::Sm86, 3, 16, 4).expect("gemv");
        assert!(!gemv.image.text().contains("fma.rn.f32"), "no fused step");
        assert_eq!(
            gemv_launch_config(1536, 2048, 1, 1, 16, 2)
                .expect("decode")
                .grid,
            [256, 1, 1]
        );
        assert!(gemv_launch_config(1536, 2048, 4, 3, 16, 2).is_none());
        assert!(gemv_launch_config(1536, 2048, 1, 1, 32, 2).is_none());
        assert!(gemv_launch_config(1536, 2048, 1, 1, 16, 1).is_none());
        assert!(gemv_launch_config(1000, 2048, 1, 1, 8, 4).is_none());
        assert_eq!(
            tiled_launch_config(1536, 6144, 523).expect("prompt").grid,
            [9, 48, 1]
        );
        assert!(tiled_launch_config(1536, 6144, 0).is_none());
        assert_eq!(
            quantize_launch_config(1536, 3).expect("quantise").grid,
            [36, 1, 1]
        );
    }
}
