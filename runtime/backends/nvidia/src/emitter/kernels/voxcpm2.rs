// =============================================================================
// File: voxcpm2.rs
// Description: VoxCPM2's own kernels on NVIDIA (ADR-0071), beside the shared resident products that run its 256-wide
//              matrices: the `f32` row product of what no shared product takes (the 64-column in-projections the shared
//              load dequantises, the VAE's `f32` pointwise planes), the norm with its residual, the rotation and the half
//              key and value store,
//              the attention of a row over its seat's cached positions and inside a segment (LocDiT's 11 rows, LocEnc's
//              5), the SiLU gate, bias and activation (SiLU, FSQ), the gather of a resident Q8 step table, the DiT's rows,
//              row regrouping and moves by index, CFG-Zero* with the Euler step, and the streaming VAE decoder's own steps
//              (Snake, the per-channel causal convolutions over a seat's kept context, a dense convolution's input rows, the transposed convolution's rows,
//              the last convolution with tanh). Every output is a function of its own row and the weights: no order
//              depends on the rows beside it, their count or the launch.
// Example: vox_rows(Target::Sm121a)?
// =============================================================================

//! **The row product** `y[t][n] = Σ_k x[t][k] w[n][k] (+ bias[n]) (+ residual[t][n])`. A warp answers 8 weight rows
//! for 8 tokens; its lane `l` takes the elements `128 s + 4 l .. 128 s + 4 l + 3` of every step `s` (so a warp's loads
//! of a step are 512 contiguous bytes of an activation row and 128 of a weight row), each a `fma.rn` into the lane's
//! sum in ascending element order; the 32 lanes' sums are then folded by the butterfly `shfl.sync.bfly` (offsets 16, 8,
//! 4, 2, 1). The bias is added to the sum, then the residual to that. The order is the same for every token tile and
//! every launch, so a row's bits are its own.
//!
//! **The cache.** A layer's keys (and its values) are blocks of 16 positions, `[block][key head][16][head width]` in
//! `f16`; a row reads its seat's blocks through `table[first + position / 16]`.

use crate::emitter::kernels::elementwise::emit_exp;
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Weight rows a warp answers.
pub const ROWS_PER_WARP: u32 = 8;
/// Tokens a warp answers.
pub const TOKENS_PER_WARP: u32 = 8;
/// Warps a block of the row product.
pub const PRODUCT_WARPS: u32 = 4;
/// Positions a cache block holds.
pub const CACHE_BLOCK: u32 = 16;
/// The head width every VoxCPM2 stack has.
pub const HEAD_WIDTH: u32 = 128;
/// The longest segment the segment attention takes (LocDiT's 11 tokens).
pub const SEGMENT_MAX: u32 = 16;
/// The bytes of one row's 256-column step of a resident Q8 plane: eight half scales, then 256 biased codes.
pub const STEP_BYTES: u32 = tenta_execution_artifact::DFLASH_Q8_STEP_BYTES as u32;
/// Warps of a cache attention block; warp `w` takes the positions `p ≡ w (mod 4)`.
pub const ATTEND_WARPS: u32 = 4;
/// A warp's record in shared memory: its 128 outputs, its max and its sum, padded to 16 bytes.
const RECORD_BYTES: u32 = (HEAD_WIDTH + 4) * 4;

fn regs(k: &mut KernelBuilder, class: RegClass, n: usize) -> Vec<Reg> {
    (0..n).map(|_| k.reg(class)).collect()
}

/// Emits `gid = ctaid.x * 256 + tid.x`.
fn emit_global_index(k: &mut KernelBuilder, gid: Reg) {
    let tid = k.reg(RegClass::B32);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {gid}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {gid}, {gid}, 256, {tid};"));
}

/// Builds the row product over `f32` weights `w` (row-major `[n][k]`). Parameters: `x`, `w`, `bias` (0: none),
/// `residual` (0: none; may be `out`), `out`, then `k` (a multiple of 32), `n`, `m`, `x_stride` and `out_stride` (floats
/// between rows of `x`, and of `out` and `residual`) and `rows_first` (the grid's order, [`rows_first`]). Launch:
/// [`rows_launch`].
///
/// # Errors
/// Only a builder error.
pub fn vox_rows(target: Target) -> Result<PtxKernel, EmitError> {
    const R: usize = ROWS_PER_WARP as usize;
    const T: usize = TOKENS_PER_WARP as usize;
    let mut k = KernelBuilder::new(target, "vox_rows")?;
    k.exact_block([32 * PRODUCT_WARPS, 1, 1])?;
    for name in ["x", "w", "bias", "residual", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m", "x_stride", "out_stride", "rows_first"] {
        k.param(name, ArgKind::U32)?;
    }
    let rows_first = k.ld_param("rows_first")?;
    let (x, w, bias, residual, out) = (
        k.ld_param("x")?,
        k.ld_param("w")?,
        k.ld_param("bias")?,
        k.ld_param("residual")?,
        k.ld_param("out")?,
    );
    let (kk, n, m, x_stride, out_stride) = (
        k.ld_param("k")?,
        k.ld_param("n")?,
        k.ld_param("m")?,
        k.ld_param("x_stride")?,
        k.ld_param("out_stride")?,
    );
    let (tid, lane, warp, row0, tok0, tmp, e, last) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    let (p, more) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    // the grid's fast dimension: the token tiles, or the row tiles where `rows_first` ([`rows_first`])
    k.line(format!("setp.ne.u32 {more}, {rows_first}, 0;"));
    k.line(format!("mov.u32 {tmp}, %ctaid.x;"));
    k.line(format!("mov.u32 {e}, %ctaid.y;"));
    k.line(format!("selp.u32 {row0}, {tmp}, {e}, {more};"));
    k.line(format!("selp.u32 {tok0}, {e}, {tmp}, {more};"));
    k.line(format!(
        "mad.lo.u32 {row0}, {row0}, {PRODUCT_WARPS}, {warp};"
    ));
    k.line(format!("mul.lo.u32 {row0}, {row0}, {R};"));
    k.line(format!("setp.ge.u32 {p}, {row0}, {n};"));
    k.line(format!("@{p} ret;"));
    k.line(format!("mul.lo.u32 {tok0}, {tok0}, {T};"));
    // Row and token addresses, clamped to the last row and token (their sums are never stored).
    let wrow = regs(&mut k, RegClass::B64, R);
    let xrow = regs(&mut k, RegClass::B64, T);
    let row_bytes = k.reg(RegClass::B32);
    k.line(format!("shl.b32 {row_bytes}, {kk}, 2;"));
    k.line(format!("sub.u32 {last}, {n}, 1;"));
    for (r, row) in wrow.iter().enumerate() {
        k.line(format!("add.u32 {tmp}, {row0}, {r};"));
        k.line(format!("min.u32 {tmp}, {tmp}, {last};"));
        k.line(format!("mad.wide.u32 {row}, {tmp}, {row_bytes}, {w};"));
    }
    let x_bytes = k.reg(RegClass::B32);
    k.line(format!("shl.b32 {x_bytes}, {x_stride}, 2;"));
    k.line(format!("sub.u32 {last}, {m}, 1;"));
    for (t, row) in xrow.iter().enumerate() {
        k.line(format!("add.u32 {tmp}, {tok0}, {t};"));
        k.line(format!("min.u32 {tmp}, {tmp}, {last};"));
        k.line(format!("mad.wide.u32 {row}, {tmp}, {x_bytes}, {x};"));
    }
    let acc = regs(&mut k, RegClass::F32, R * T);
    for a in &acc {
        k.line(format!("mov.b32 {a}, 0f00000000;"));
    }
    let xs = regs(&mut k, RegClass::F32, 4 * T);
    let ws = regs(&mut k, RegClass::F32, 4 * R);
    let (addr, off) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    k.line(format!("shl.b32 {e}, {lane}, 2;"));
    k.label("step")?;
    k.line(format!("setp.ge.u32 {more}, {e}, {kk};"));
    k.line(format!("@{more} bra reduce;"));
    // activations: x[t][e .. e + 4]
    k.line(format!("mul.wide.u32 {off}, {e}, 4;"));
    for t in 0..T {
        k.line(format!("add.u64 {addr}, {}, {off};", xrow[t]));
        k.line(format!(
            "ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{addr}];",
            xs[4 * t],
            xs[4 * t + 1],
            xs[4 * t + 2],
            xs[4 * t + 3]
        ));
    }
    // weights: w[r][e .. e + 4]
    for (r, row) in wrow.iter().enumerate() {
        k.line(format!("add.u64 {addr}, {row}, {off};"));
        k.line(format!(
            "ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{addr}];",
            ws[4 * r],
            ws[4 * r + 1],
            ws[4 * r + 2],
            ws[4 * r + 3]
        ));
    }
    for r in 0..R {
        for t in 0..T {
            let a = acc[r * T + t];
            for c in 0..4 {
                k.line(format!(
                    "fma.rn.f32 {a}, {}, {}, {a};",
                    xs[4 * t + c],
                    ws[4 * r + c]
                ));
            }
        }
    }
    k.line(format!("add.u32 {e}, {e}, 128;"));
    k.line("bra step;");
    k.label("reduce")?;
    emit_reduce_store(
        &mut k,
        &acc,
        T,
        (lane, row0, tok0),
        (n, m, out_stride),
        (bias, residual, out),
    )?;
    k.line("ret;");
    k.finish()
}

/// **The row product's reduce-scatter and store** of a warp's `8 × t_per_warp` accumulators (`acc[r * t_per_warp + t]`,
/// rows from `row0`, tokens from `tok0`): at the level of lane bit `b` (offset `1 << b`, 16 first) every accumulator of
/// one half of the outputs is sent and every one of the other half kept, `kept + peer`; the halves split on the output
/// bit lane bit `b` names (bits 0 to 2 the row, bits 3 and 4 the token's low two). Each output's value is the same tree
/// of the same pairs as the butterfly that summed every accumulator on every lane (lane `l` with lane `l ^ 16`, then
/// `l ^ 8`, ...: an add's operands commute), at a fifth of its shuffles; lane `l` ends holding row `l & 7` of tokens
/// `(l >> 3) + 4 i`. The bias is added to a sum, then the residual to that, and the outputs in range are stored.
#[allow(non_snake_case)]
fn emit_reduce_store(
    k: &mut KernelBuilder,
    acc: &[Reg],
    T: usize,
    (lane, row0, tok0): (Reg, Reg, Reg),
    (n, m, out_stride): (Reg, Reg, Reg),
    (bias, residual, out): (Reg, Reg, Reg),
) -> Result<(), EmitError> {
    const R: usize = ROWS_PER_WARP as usize;
    assert!(
        acc.len() == R * T && T >= 4 && T.is_power_of_two(),
        "the reduce-scatter is written for 8 rows by a power of two of tokens from 4"
    );
    let (tmp, p, addr) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::Pred),
        k.reg(RegClass::B64),
    );
    let (bits, other) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    let (peer, send) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    let side = k.reg(RegClass::Pred);
    // the output bit each lane bit splits on: lane bits 0..2 the row's bits, 3 and 4 the token's bits 0 and 1
    let bit_of = |lane_bit: u32, j: usize| -> usize {
        let (r, t) = (j / T, j % T);
        match lane_bit {
            0..=2 => (r >> lane_bit) & 1,
            _ => (t >> (lane_bit - 3)) & 1,
        }
    };
    // the accumulators still live, each with the output index it holds on a lane whose split bits are all zero
    let mut live: Vec<(usize, Reg)> = acc.iter().copied().enumerate().collect();
    for lane_bit in [4_u32, 3, 2, 1, 0] {
        let offset = 1_u32 << lane_bit;
        k.line(format!("and.b32 {tmp}, {lane}, {offset};"));
        k.line(format!("setp.ne.u32 {side}, {tmp}, 0;"));
        let mut kept = Vec::with_capacity(live.len() / 2);
        let flip = match lane_bit {
            0..=2 => T << lane_bit,
            _ => 1 << (lane_bit - 3),
        };
        for &(j, low) in &live {
            if bit_of(lane_bit, j) != 0 {
                continue;
            }
            let high = live
                .iter()
                .find(|(other_j, _)| *other_j == j + flip)
                .map(|(_, reg)| *reg)
                .expect("the output beside it");
            // a lane on the upper side keeps the upper output and sends the lower; the lower side the other way
            k.line(format!("selp.f32 {send}, {low}, {high}, {side};"));
            k.line(format!("selp.f32 {low}, {high}, {low}, {side};"));
            k.line(format!("mov.b32 {bits}, {send};"));
            k.line(format!(
                "shfl.sync.bfly.b32 {other}, {bits}, {offset}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("mov.b32 {peer}, {other};"));
            k.line(format!("add.rn.f32 {low}, {low}, {peer};"));
            kept.push((j, low));
        }
        live = kept;
    }
    debug_assert_eq!(live.len(), T / 4);
    let value = k.reg(RegClass::F32);
    let (row, tok) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    let addend = k.reg(RegClass::F32);
    let place = k.reg(RegClass::B32);
    k.line(format!("and.b32 {row}, {lane}, 7;"));
    k.line(format!("add.u32 {row}, {row}, {row0};"));
    for (part, &(_, held)) in live.iter().enumerate() {
        k.line(format!("mov.b32 {value}, {held};"));
        k.line(format!("shr.u32 {tok}, {lane}, 3;"));
        k.line(format!("add.u32 {tok}, {tok}, {tok0};"));
        if part > 0 {
            k.line(format!("add.u32 {tok}, {tok}, {};", 4 * part));
        }
        k.line(format!("setp.ge.u32 {p}, {row}, {n};"));
        k.line(format!("@{p} bra stored_{part};"));
        k.line(format!("setp.ge.u32 {p}, {tok}, {m};"));
        k.line(format!("@{p} bra stored_{part};"));
        k.line(format!("setp.eq.u64 {p}, {bias}, 0;"));
        k.line(format!("@{p} bra no_bias_{part};"));
        k.line(format!("mad.wide.u32 {addr}, {row}, 4, {bias};"));
        k.line(format!("ld.global.f32 {addend}, [{addr}];"));
        k.line(format!("add.rn.f32 {value}, {value}, {addend};"));
        k.label(&format!("no_bias_{part}"))?;
        k.line(format!("mad.lo.u32 {place}, {tok}, {out_stride}, {row};"));
        k.line(format!("setp.eq.u64 {p}, {residual}, 0;"));
        k.line(format!("@{p} bra no_residual_{part};"));
        k.line(format!("mad.wide.u32 {addr}, {place}, 4, {residual};"));
        k.line(format!("ld.global.f32 {addend}, [{addr}];"));
        k.line(format!("add.rn.f32 {value}, {addend}, {value};"));
        k.label(&format!("no_residual_{part}"))?;
        k.line(format!("mad.wide.u32 {addr}, {place}, 4, {out};"));
        k.line(format!("st.global.f32 [{addr}], {value};"));
        k.label(&format!("stored_{part}"))?;
    }
    Ok(())
}

/// Weight rows and tokens a block of [`vox_rows_tiled`] answers.
pub const TILED_ROWS: u32 = 32;
/// Tokens a block of [`vox_rows_tiled`] answers.
pub const TILED_TOKENS: u32 = 32;
/// Tokens a warp of [`vox_rows_tiled`] answers (its 8 rows by these).
const TILED_WARP_TOKENS: u32 = 16;
/// Row groups of 8 a block of [`vox_rows_tiled`] holds.
const TILED_ROW_GROUPS: u32 = TILED_ROWS / ROWS_PER_WARP;
/// Warps a block of [`vox_rows_tiled`]: its row groups of 8 by its token groups of 16.
const TILED_WARPS: u32 = TILED_ROW_GROUPS * (TILED_TOKENS / TILED_WARP_TOKENS);
/// One stage of [`vox_rows_tiled`]: a 128-element step of its 32 weight rows and of its 32 tokens, `f32`.
const TILED_STAGE_BYTES: u32 = (TILED_ROWS + TILED_TOKENS) * 128 * 4;
/// The stages of [`vox_rows_tiled`]: a step's copies are issued a step ahead of its arithmetic (three, two ahead, ran
/// the GB10's 16-seat round's tiled products in 3.76 ms against two's 3.50).
const TILED_STAGES: u32 = 2;
/// The dynamic shared memory of [`vox_rows_tiled`]: its stages.
pub const TILED_SHARED_BYTES: u32 = TILED_STAGES * TILED_STAGE_BYTES;
/// The depth from which a row product runs [`vox_rows_tiled`]: the VAE's mixes of 512 and 1,024 channels and its
/// transposed convolutions' rows. Below it the 8-token kernel wins (the GB10's 16-seat round: at 256, three products
/// 1,223 against 1,454 us; at 128, 877 against 1,155).
pub const TILED_FROM_K: u32 = 512;

/// Builds `vox_rows_tiled`: [`vox_rows`] on blocks of [`TILED_ROWS`] weight rows by [`TILED_TOKENS`] tokens, each
/// 128-element step of both staged in shared memory once (`cp.async`, [`TILED_STAGES`] stages) and read by the block's 8
/// warps, each warp 8 rows by 16 tokens, so a weight row is read from L2 once a 32-token tile where [`vox_rows`] reads
/// it once an 8-token one. Its 128 accumulators a lane hold 254 registers, one block a multiprocessor: the block's tile
/// is as large as the lane order lets it be, and its steps wait on L2 (16 rows by 32 tokens, four warps, two blocks a
/// multiprocessor: 3.82 against 3.50 ms of the 16-seat round's tiled products). Every output's sum is [`vox_rows`]' to the bit: lane `l` accumulates the same elements `128 s + 4 l ..
/// 128 s + 4 l + 3` of the steps in ascending order by `fma.rn` (a lane past `k` in the last step adds nothing, as there),
/// and the same reduce-scatter ([`emit_reduce_store`]) folds the lanes. The same parameters as [`vox_rows`], `rows_first`
/// last ([`rows_first`]); launch [`rows_tiled_launch`].
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn vox_rows_tiled(target: Target) -> Result<PtxKernel, EmitError> {
    const R: usize = ROWS_PER_WARP as usize;
    const T: usize = TILED_WARP_TOKENS as usize;
    let mut k = KernelBuilder::new(target, "vox_rows_tiled")?;
    k.exact_block([32 * TILED_WARPS, 1, 1])?;
    k.shared(0, TILED_SHARED_BYTES);
    for name in ["x", "w", "bias", "residual", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m", "x_stride", "out_stride", "rows_first"] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, w, bias, residual, out) = (
        k.ld_param("x")?,
        k.ld_param("w")?,
        k.ld_param("bias")?,
        k.ld_param("residual")?,
        k.ld_param("out")?,
    );
    let (kk, n, m, x_stride, out_stride) = (
        k.ld_param("k")?,
        k.ld_param("n")?,
        k.ld_param("m")?,
        k.ld_param("x_stride")?,
        k.ld_param("out_stride")?,
    );
    let rows_first = k.ld_param("rows_first")?;
    let b32 = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (tid, lane, warp, block_row, block_tok, row0, tok0) = (
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
    );
    let (tmp, e, steps, step, sbase) = (
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
    );
    let (more, idle) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    // the grid's fast dimension: the token tiles, or the row tiles where `rows_first` (rows_tiled_launch)
    k.line(format!("setp.ne.u32 {more}, {rows_first}, 0;"));
    k.line(format!("mov.u32 {tmp}, %ctaid.x;"));
    k.line(format!("mov.u32 {e}, %ctaid.y;"));
    k.line(format!("selp.u32 {block_row}, {tmp}, {e}, {more};"));
    k.line(format!(
        "mul.lo.u32 {block_row}, {block_row}, {TILED_ROWS};"
    ));
    k.line(format!("selp.u32 {block_tok}, {e}, {tmp}, {more};"));
    k.line(format!(
        "mul.lo.u32 {block_tok}, {block_tok}, {TILED_TOKENS};"
    ));
    // warp w: row group w % groups, token group w / groups
    const { assert!(TILED_ROW_GROUPS.is_power_of_two()) };
    k.line(format!("and.b32 {tmp}, {warp}, {};", TILED_ROW_GROUPS - 1));
    k.line(format!("mad.lo.u32 {row0}, {tmp}, {R}, {block_row};"));
    k.line(format!(
        "shr.u32 {tmp}, {warp}, {};",
        TILED_ROW_GROUPS.trailing_zeros()
    ));
    k.line(format!("mad.lo.u32 {tok0}, {tmp}, {T}, {block_tok};"));
    k.line(format!("add.u32 {steps}, {kk}, 127;"));
    k.line(format!("shr.u32 {steps}, {steps}, 7;"));
    k.line(format!("mov.u32 {sbase}, smem;"));

    // The copies of one stage: piece `p = tid + threads × j` is 16 bytes, the first `32 × TILED_ROWS` the weight rows'
    // (row `p >> 5`, its column `4 (p & 31)` of the step), the rest the tokens'; a row or token past the product's is
    // clamped to its last (never stored), a column past `k` copies nothing (no lane reads it).
    let pieces = TILED_STAGE_BYTES / 16 / (32 * TILED_WARPS);
    let (piece, unit, col, dst, size, last) = (
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
    );
    let (inside, src) = (k.reg(RegClass::Pred), k.reg(RegClass::B64));
    let x_bytes = b32(&mut k);
    k.line(format!("shl.b32 {x_bytes}, {x_stride}, 2;"));
    let row_bytes = b32(&mut k);
    k.line(format!("shl.b32 {row_bytes}, {kk}, 2;"));
    let copy = |k: &mut KernelBuilder, stage_step: Reg, stage: Reg| {
        for j in 0..pieces {
            k.line(format!("add.u32 {piece}, {tid}, {};", 32 * TILED_WARPS * j));
            let weights = j * 32 * TILED_WARPS < TILED_ROWS * 32;
            // the piece's unit (row or token) and column
            k.line(format!("shr.u32 {unit}, {piece}, 5;"));
            k.line(format!("and.b32 {col}, {piece}, 31;"));
            k.line(format!("shl.b32 {col}, {col}, 2;"));
            k.line(format!("mad.lo.u32 {col}, {stage_step}, 128, {col};"));
            k.line(format!("setp.lt.u32 {inside}, {col}, {kk};"));
            k.line(format!("selp.b32 {size}, 16, 0, {inside};"));
            k.line(format!("sub.u32 {last}, {kk}, 4;"));
            k.line(format!("min.u32 {col}, {col}, {last};"));
            if weights {
                k.line(format!("add.u32 {tmp}, {unit}, {block_row};"));
                k.line(format!("sub.u32 {last}, {n}, 1;"));
                k.line(format!("min.u32 {tmp}, {tmp}, {last};"));
                k.line(format!("mad.wide.u32 {src}, {tmp}, {row_bytes}, {w};"));
            } else {
                k.line(format!("sub.u32 {unit}, {unit}, {TILED_ROWS};"));
                k.line(format!("add.u32 {tmp}, {unit}, {block_tok};"));
                k.line(format!("sub.u32 {last}, {m}, 1;"));
                k.line(format!("min.u32 {tmp}, {tmp}, {last};"));
                k.line(format!("mad.wide.u32 {src}, {tmp}, {x_bytes}, {x};"));
            }
            k.line(format!("mad.wide.u32 {src}, {col}, 4, {src};"));
            // the stage's byte: piece * 16 (units of 512 bytes, weights then tokens)
            k.line(format!(
                "mad.lo.u32 {dst}, {stage}, {TILED_STAGE_BYTES}, {sbase};"
            ));
            k.line(format!("mad.lo.u32 {dst}, {piece}, 16, {dst};"));
            k.line(format!(
                "cp.async.cg.shared.global [{dst}], [{src}], 16, {size};"
            ));
        }
    };
    // the first steps' copies (a step past `k` copies nothing), each its own group
    let (next, buffer, other) = (b32(&mut k), b32(&mut k), b32(&mut k));
    for first in 0..TILED_STAGES - 1 {
        k.line(format!("mov.u32 {next}, {first};"));
        copy(&mut k, next, next);
        k.line("cp.async.commit_group;");
    }
    k.line(format!("mov.u32 {buffer}, 0;"));

    let acc = regs(&mut k, RegClass::F32, R * T);
    for a in &acc {
        k.line(format!("mov.b32 {a}, 0f00000000;"));
    }
    let ws = regs(&mut k, RegClass::F32, 4 * R);
    let xs = regs(&mut k, RegClass::F32, 4);
    let (wread, xread) = (b32(&mut k), b32(&mut k));
    k.line(format!("mov.u32 {step}, 0;"));
    k.label("step")?;
    k.line(format!("setp.ge.u32 {more}, {step}, {steps};"));
    k.line(format!("@{more} bra reduce;"));
    // the copies of the step the stages run ahead into the stage the step before left (every warp passed its last
    // barrier), one group a step (empty past the last), so waiting for all but the newest lands this step's
    k.line(format!("add.u32 {next}, {step}, {};", TILED_STAGES - 1));
    k.line(format!("setp.lt.u32 {more}, {next}, {steps};"));
    k.line(format!("@!{more} bra no_copy;"));
    k.line(format!("add.u32 {other}, {buffer}, {};", TILED_STAGES - 1));
    k.line(format!("setp.ge.u32 {idle}, {other}, {TILED_STAGES};"));
    k.line(format!("@{idle} sub.u32 {other}, {other}, {TILED_STAGES};"));
    copy(&mut k, next, other);
    k.label("no_copy")?;
    k.line("cp.async.commit_group;");
    k.line(format!("cp.async.wait_group {};", TILED_STAGES - 1));
    k.line("bar.sync 0;");
    // a lane whose elements of this step are past `k` adds nothing
    k.line(format!("shl.b32 {e}, {lane}, 2;"));
    k.line(format!("mad.lo.u32 {e}, {step}, 128, {e};"));
    k.line(format!("setp.ge.u32 {idle}, {e}, {kk};"));
    k.line(format!("@{idle} bra computed;"));
    // this lane's weights: rows row0 - block_row .. + 8 of the stage, its 16 bytes of each
    k.line(format!(
        "mad.lo.u32 {wread}, {buffer}, {TILED_STAGE_BYTES}, {sbase};"
    ));
    k.line(format!("sub.u32 {tmp}, {row0}, {block_row};"));
    k.line(format!("mad.lo.u32 {wread}, {tmp}, 512, {wread};"));
    k.line(format!("mad.lo.u32 {wread}, {lane}, 16, {wread};"));
    for r in 0..R {
        k.line(format!(
            "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{wread}+{}];",
            ws[4 * r],
            ws[4 * r + 1],
            ws[4 * r + 2],
            ws[4 * r + 3],
            512 * r
        ));
    }
    k.line(format!("sub.u32 {tmp}, {tok0}, {block_tok};"));
    k.line(format!("add.u32 {tmp}, {tmp}, {TILED_ROWS};"));
    k.line(format!(
        "mad.lo.u32 {xread}, {buffer}, {TILED_STAGE_BYTES}, {sbase};"
    ));
    k.line(format!("mad.lo.u32 {xread}, {tmp}, 512, {xread};"));
    k.line(format!("mad.lo.u32 {xread}, {lane}, 16, {xread};"));
    for t in 0..T {
        k.line(format!(
            "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{xread}+{}];",
            xs[0],
            xs[1],
            xs[2],
            xs[3],
            512 * t
        ));
        for r in 0..R {
            let a = acc[r * T + t];
            for c in 0..4 {
                k.line(format!(
                    "fma.rn.f32 {a}, {}, {}, {a};",
                    xs[c],
                    ws[4 * r + c]
                ));
            }
        }
    }
    k.label("computed")?;
    // every warp has read the stage: the next step's copies may land in it
    k.line("bar.sync 0;");
    k.line(format!("add.u32 {step}, {step}, 1;"));
    k.line(format!("add.u32 {buffer}, {buffer}, 1;"));
    k.line(format!("setp.ge.u32 {idle}, {buffer}, {TILED_STAGES};"));
    k.line(format!("@{idle} mov.u32 {buffer}, 0;"));
    k.line("bra step;");
    k.label("reduce")?;
    emit_reduce_store(
        &mut k,
        &acc,
        T,
        (lane, row0, tok0),
        (n, m, out_stride),
        (bias, residual, out),
    )?;
    k.line("ret;");
    k.finish()
}

/// The activations from which a row product's grid runs a token tile's row tiles side by side ([`rows_first`]).
pub const ROWS_FIRST_FROM_ACTIVATIONS: u64 = 16 << 20;
/// The weights below which a row product's grid may run a token tile's row tiles side by side ([`rows_first`]).
pub const ROWS_FIRST_BELOW_WEIGHTS: u64 = 8 << 20;

/// **Whether a row product's grid runs a token tile's row tiles side by side** (the kernels' `rows_first` word), for `n`
/// rows of `k` `f32` weights over `m` tokens: where the activations pass what L2 keeps ([`ROWS_FIRST_FROM_ACTIVATIONS`])
/// and the weights stay in it ([`ROWS_FIRST_BELOW_WEIGHTS`]), so each activation is read from memory once and the weights
/// from L2; elsewhere a row tile's token tiles run side by side, its weights read from memory once. Measured on the
/// GB10's 16-seat round: the tiled mix of 256 rows over 15,360 tokens 1,066 us token tiles first, 466 rows first; the
/// tiled ones of 512 to 1,280 rows over 512 to 3,072 tokens 4 to 10 % slower rows first; the 8-token kernel's products of
/// 64 to 256 rows, two groups of four, 1,479 and 1,155 us to 1,218 and 1,070 with the one over 31 MB of each rows
/// first, and its ones over 15 MiB 50 to 60 % slower rows first (a bound of 8 MiB, rejected). The order moves no bit.
#[must_use]
pub const fn rows_first(n: u32, k: u32, m: u32) -> bool {
    (m as u64) * (k as u64) * 4 >= ROWS_FIRST_FROM_ACTIVATIONS
        && (n as u64) * (k as u64) * 4 < ROWS_FIRST_BELOW_WEIGHTS
}

/// The launch of [`vox_rows_tiled`] for `n` weight rows of `k` and `m` tokens, its dynamic shared memory named, the
/// grid's fast dimension [`rows_first`]'s.
#[must_use]
pub fn rows_tiled_launch(n: u32, k: u32, m: u32) -> Option<LaunchConfig> {
    let (rows, tokens) = (n.div_ceil(TILED_ROWS), m.div_ceil(TILED_TOKENS));
    (n > 0 && m > 0).then(|| LaunchConfig {
        grid: if rows_first(n, k, m) {
            [rows, tokens, 1]
        } else {
            [tokens, rows, 1]
        },
        block: [32 * TILED_WARPS, 1, 1],
        dynamic_shared_bytes: TILED_SHARED_BYTES,
    })
}

/// The launch of the row product for `n` weight rows of `k` and `m` tokens, the grid's fast dimension [`rows_first`]'s.
#[must_use]
pub fn rows_launch(n: u32, k: u32, m: u32) -> Option<LaunchConfig> {
    let (rows, tokens) = (
        n.div_ceil(ROWS_PER_WARP * PRODUCT_WARPS),
        m.div_ceil(TOKENS_PER_WARP),
    );
    (n > 0 && m > 0).then(|| LaunchConfig {
        grid: if rows_first(n, k, m) {
            [rows, tokens, 1]
        } else {
            [tokens, rows, 1]
        },
        block: [32 * PRODUCT_WARPS, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The row product as the kernel computes it, for `x` `m × k` (rows `x_stride` apart) and `w` given as `f32` values.
#[must_use]
#[cfg(test)]
pub fn rows_reference(
    x: &[f32],
    m: usize,
    k: usize,
    w: &[f32],
    n: usize,
    bias: Option<&[f32]>,
) -> Vec<f32> {
    let mut y = vec![0.0f32; m * n];
    for t in 0..m {
        for r in 0..n {
            let mut lanes = [0.0f32; 32];
            for (l, lane) in lanes.iter_mut().enumerate() {
                let mut e = 4 * l;
                while e < k {
                    for c in 0..4 {
                        *lane = x[t * k + e + c].mul_add(w[r * k + e + c], *lane);
                    }
                    e += 128;
                }
            }
            for offset in [16, 8, 4, 2, 1] {
                let before = lanes;
                for (l, lane) in lanes.iter_mut().enumerate() {
                    *lane += before[l ^ offset];
                }
            }
            let mut v = lanes[0];
            if let Some(b) = bias {
                v += b[r];
            }
            y[t * n + r] = v;
        }
    }
    y
}

/// Builds `vox_rope_store`: for each of `m` rows of a fused `[q | k | v]` product (`q_heads`, `kv_heads`, `kv_heads`
/// heads of [`HEAD_WIDTH`], `row_stride` floats a row), rotates the query and key heads by the position's `cos` and
/// `sin` (`rope`: `[position][cos 64 | sin 64]`, NeoX's halves; `rope` 0: no rotation), writes the rotated query back in
/// place and stores the key and the value as `f16` at the row's place (`places[row]`: `block * 16 + slot`) of `keys`
/// and `values` (`keys` 0: the key is written back rotated in place and the value left, a segment's pass). One thread a
/// pair of a head: block `(256, 1, 1)`, grid `(ceil(m * (q_heads + 2 kv_heads) * 64 / 256))`.
///
/// # Errors
/// Only a builder error.
pub fn vox_rope_store(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vox_rope_store")?;
    k.exact_block([256, 1, 1])?;
    for name in ["qkv", "rope", "positions", "places", "keys", "values"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["q_heads", "kv_heads", "row_stride", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (qkv, rope, positions, places, keys, values) = (
        k.ld_param("qkv")?,
        k.ld_param("rope")?,
        k.ld_param("positions")?,
        k.ld_param("places")?,
        k.ld_param("keys")?,
        k.ld_param("values")?,
    );
    let (q_heads, kv_heads, row_stride, m) = (
        k.ld_param("q_heads")?,
        k.ld_param("kv_heads")?,
        k.ld_param("row_stride")?,
        k.ld_param("m")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (gid, heads, per_row, row, rest, head, i, pos, place, total) = (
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
    let p = k.reg(RegClass::Pred);
    let (addr, base, lo_a, hi_a) = (
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    let (lo, hi, c, s, a, b, t) = (
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
    );
    let half = HEAD_WIDTH / 2;
    emit_global_index(&mut k, gid);
    k.line(format!("shl.b32 {heads}, {kv_heads}, 1;"));
    k.line(format!("add.u32 {heads}, {heads}, {q_heads};"));
    k.line(format!("mul.lo.u32 {per_row}, {heads}, {half};"));
    k.line(format!("mul.lo.u32 {total}, {per_row}, {m};"));
    k.line(format!("setp.ge.u32 {p}, {gid}, {total};"));
    k.line(format!("@{p} ret;"));
    k.line(format!("div.u32 {row}, {gid}, {per_row};"));
    k.line(format!("rem.u32 {rest}, {gid}, {per_row};"));
    k.line(format!("shr.u32 {head}, {rest}, 6;"));
    k.line(format!("and.b32 {i}, {rest}, 63;"));
    // the pair's two elements
    k.line(format!("mul.lo.u32 {pos}, {row}, {row_stride};"));
    k.line(format!("mad.lo.u32 {pos}, {head}, {HEAD_WIDTH}, {pos};"));
    k.line(format!("add.u32 {pos}, {pos}, {i};"));
    k.line(format!("mad.wide.u32 {lo_a}, {pos}, 4, {qkv};"));
    k.line(format!("add.u64 {hi_a}, {lo_a}, {};", 4 * half));
    k.line(format!("ld.global.f32 {lo}, [{lo_a}];"));
    k.line(format!("ld.global.f32 {hi}, [{hi_a}];"));
    // values are not rotated
    let rotate_end = k.reg(RegClass::B32);
    k.line(format!("add.u32 {rotate_end}, {q_heads}, {kv_heads};"));
    k.line(format!("setp.ge.u32 {p}, {head}, {rotate_end};"));
    k.line(format!("@{p} bra rotated;"));
    k.line(format!("setp.eq.u64 {p}, {rope}, 0;"));
    k.line(format!("@{p} bra rotated;"));
    k.line(format!("mul.wide.u32 {addr}, {row}, 4;"));
    k.line(format!("add.u64 {addr}, {addr}, {positions};"));
    k.line(format!("ld.global.u32 {place}, [{addr}];"));
    k.line(format!("mul.lo.u32 {place}, {place}, {HEAD_WIDTH};"));
    k.line(format!("add.u32 {place}, {place}, {i};"));
    k.line(format!("mad.wide.u32 {base}, {place}, 4, {rope};"));
    k.line(format!("ld.global.f32 {c}, [{base}];"));
    k.line(format!("ld.global.f32 {s}, [{base}+{}];", 4 * half));
    // a = lo c - hi s, b = hi c + lo s (the oracle's products, unfused)
    k.line(format!("mul.rn.f32 {a}, {lo}, {c};"));
    k.line(format!("mul.rn.f32 {t}, {hi}, {s};"));
    k.line(format!("sub.rn.f32 {a}, {a}, {t};"));
    k.line(format!("mul.rn.f32 {b}, {hi}, {c};"));
    k.line(format!("mul.rn.f32 {t}, {lo}, {s};"));
    k.line(format!("add.rn.f32 {b}, {b}, {t};"));
    k.line(format!("mov.b32 {lo}, {a};"));
    k.line(format!("mov.b32 {hi}, {b};"));
    k.label("rotated")?;
    k.line(format!("setp.ge.u32 {p}, {head}, {q_heads};"));
    k.line(format!("@{p} bra cached;"));
    k.line(format!("st.global.f32 [{lo_a}], {lo};"));
    k.line(format!("st.global.f32 [{hi_a}], {hi};"));
    k.line("ret;");
    k.label("cached")?;
    k.line(format!("setp.ne.u64 {p}, {keys}, 0;"));
    k.line(format!("@{p} bra to_cache;"));
    k.line(format!("setp.ge.u32 {p}, {head}, {rotate_end};"));
    k.line(format!("@{p} ret;"));
    k.line(format!("st.global.f32 [{lo_a}], {lo};"));
    k.line(format!("st.global.f32 [{hi_a}], {hi};"));
    k.line("ret;");
    k.label("to_cache")?;
    // key head `head - q_heads`, or value head `head - q_heads - kv_heads`
    let (kh, dest) = (r(&mut k), k.reg(RegClass::B64));
    k.line(format!("sub.u32 {kh}, {head}, {q_heads};"));
    k.line(format!("mov.u64 {dest}, {keys};"));
    k.line(format!("setp.ge.u32 {p}, {kh}, {kv_heads};"));
    k.line(format!("@{p} sub.u32 {kh}, {kh}, {kv_heads};"));
    k.line(format!("@{p} mov.u64 {dest}, {values};"));
    k.line(format!("mul.wide.u32 {addr}, {row}, 4;"));
    k.line(format!("add.u64 {addr}, {addr}, {places};"));
    k.line(format!("ld.global.u32 {place}, [{addr}];"));
    // element ((block * kv_heads + kh) * 16 + slot) * 128 + i
    let (block, slot) = (r(&mut k), r(&mut k));
    k.line(format!("shr.u32 {block}, {place}, 4;"));
    k.line(format!("and.b32 {slot}, {place}, 15;"));
    k.line(format!("mad.lo.u32 {block}, {block}, {kv_heads}, {kh};"));
    k.line(format!(
        "mad.lo.u32 {block}, {block}, {CACHE_BLOCK}, {slot};"
    ));
    k.line(format!("mul.lo.u32 {block}, {block}, {HEAD_WIDTH};"));
    k.line(format!("add.u32 {block}, {block}, {i};"));
    k.line(format!("mad.wide.u32 {addr}, {block}, 2, {dest};"));
    let (hl, hh) = (k.reg(RegClass::B16), k.reg(RegClass::B16));
    k.line(format!("cvt.rn.f16.f32 {hl}, {lo};"));
    k.line(format!("cvt.rn.f16.f32 {hh}, {hi};"));
    k.line(format!("st.global.b16 [{addr}], {hl};"));
    k.line(format!("st.global.b16 [{addr}+{}], {hh};", 2 * half));
    k.line("ret;");
    k.finish()
}

/// The launch of [`vox_rope_store`].
#[must_use]
pub fn rope_store_launch(m: u32, q_heads: u32, kv_heads: u32) -> Option<LaunchConfig> {
    let n = m * (q_heads + 2 * kv_heads) * (HEAD_WIDTH / 2);
    (n > 0).then(|| LaunchConfig {
        grid: [n.div_ceil(256), 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Emits the warp's butterfly sum of `v` (offsets 16 to 1) in place.
fn emit_warp_sum(k: &mut KernelBuilder, v: Reg) {
    let (bits, other) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    let peer = k.reg(RegClass::F32);
    for offset in [16, 8, 4, 2, 1] {
        k.line(format!("mov.b32 {bits}, {v};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {other}, {bits}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {peer}, {other};"));
        k.line(format!("add.rn.f32 {v}, {v}, {peer};"));
    }
}

/// Builds `vox_cache_attend`: the attention of each of `m` query rows (`q` `[row][q_heads][128]`, `q_stride` floats a
/// row) over its seat's cached positions `0 .. lens[row]` (`firsts[row]`: the row's first entry of `table`), into `out`
/// (`[row][q_heads][128]`, dense, `f16`: the output product's operand). A block is a (row, query head); its warp `w` walks the positions `p ≡ w (mod 4)` in
/// ascending order (a cache block's four at a time: one table entry, their keys and values loaded together) with an online softmax (`exp` [`emit_exp`]'s), each lane holding 4 of the head's elements, a score
/// the butterfly sum of the lanes' products times `scale`; the four warps' records are combined in ascending warp
/// order. Block `(128, 1, 1)`, grid `(m, q_heads, 1)`.
///
/// # Errors
/// Only a builder error.
pub fn vox_cache_attend(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vox_cache_attend")?;
    k.exact_block([32 * ATTEND_WARPS, 1, 1])?;
    // records: per warp max, sum and 128 outputs
    k.shared(ATTEND_WARPS * RECORD_BYTES, 0);
    for name in ["q", "keys", "values", "table", "firsts", "lens", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["q_heads", "kv_heads", "q_stride"] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("scale", ArgKind::F32)?;
    let (q, keys, values, table, firsts, lens, out) = (
        k.ld_param("q")?,
        k.ld_param("keys")?,
        k.ld_param("values")?,
        k.ld_param("table")?,
        k.ld_param("firsts")?,
        k.ld_param("lens")?,
        k.ld_param("out")?,
    );
    let (q_heads, kv_heads, q_stride, scale) = (
        k.ld_param("q_heads")?,
        k.ld_param("kv_heads")?,
        k.ld_param("q_stride")?,
        k.ld_param("scale")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (tid, lane, warp, row, head, kh, group, first, len, pos, entry, block, tmp) = (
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
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let p = k.reg(RegClass::Pred);
    let (addr, kaddr, vaddr, saddr) = (
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mov.u32 {head}, %ctaid.y;"));
    k.line(format!("div.u32 {group}, {q_heads}, {kv_heads};"));
    k.line(format!("div.u32 {kh}, {head}, {group};"));
    k.line(format!("mul.wide.u32 {addr}, {row}, 4;"));
    k.line(format!("add.u64 {saddr}, {addr}, {firsts};"));
    k.line(format!("ld.global.u32 {first}, [{saddr}];"));
    k.line(format!("add.u64 {saddr}, {addr}, {lens};"));
    k.line(format!("ld.global.u32 {len}, [{saddr}];"));
    // the lane's four query elements
    let qv: Vec<Reg> = (0..4).map(|_| f(&mut k)).collect();
    k.line(format!("mul.lo.u32 {tmp}, {row}, {q_stride};"));
    k.line(format!("mad.lo.u32 {tmp}, {head}, {HEAD_WIDTH}, {tmp};"));
    k.line(format!("shl.b32 {entry}, {lane}, 2;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {entry};"));
    k.line(format!("mad.wide.u32 {addr}, {tmp}, 4, {q};"));
    k.line(format!(
        "ld.global.v4.f32 {{{}, {}, {}, {}}}, [{addr}];",
        qv[0], qv[1], qv[2], qv[3]
    ));
    let (mx, sum, score, corr, wgt, kf) = (
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
    );
    let o: Vec<Reg> = (0..4).map(|_| f(&mut k)).collect();
    let kv: Vec<Reg> = (0..4).map(|_| f(&mut k)).collect();
    let hs: Vec<Reg> = (0..4).map(|_| k.reg(RegClass::B16)).collect();
    k.line(format!("mov.b32 {mx}, 0fFF800000;"));
    k.line(format!("mov.b32 {sum}, 0f00000000;"));
    for v in &o {
        k.line(format!("mov.b32 {v}, 0f00000000;"));
    }
    // the lane's element offset inside a head, in halves
    let lane_off = r(&mut k);
    k.line(format!("shl.b32 {lane_off}, {lane}, 2;"));
    // a warp walks its positions a cache block at a time: the block's one table entry, then its four positions' keys and
    // values loaded together (a position past `len` loads nothing), then the four in ascending order, each the one
    // position's arithmetic as before, so the bits are a position at a time's (2026-12-18: one position a turn waited a
    // table entry, then a key, then a value, about 1 us a position on the 3090)
    let per_block = CACHE_BLOCK / ATTEND_WARPS;
    let kw: Vec<[Reg; 2]> = (0..per_block).map(|_| [r(&mut k), r(&mut k)]).collect();
    let vw: Vec<[Reg; 2]> = (0..per_block).map(|_| [r(&mut k), r(&mut k)]).collect();
    k.line(format!("mov.u32 {pos}, {warp};"));
    k.label("walk")?;
    k.line(format!("setp.ge.u32 {p}, {pos}, {len};"));
    k.line(format!("@{p} bra walked;"));
    k.line(format!("shr.u32 {entry}, {pos}, 4;"));
    k.line(format!("add.u32 {entry}, {entry}, {first};"));
    k.line(format!("mul.wide.u32 {addr}, {entry}, 4;"));
    k.line(format!("add.u64 {addr}, {addr}, {table};"));
    k.line(format!("ld.global.u32 {block}, [{addr}];"));
    k.line(format!("mad.lo.u32 {block}, {block}, {kv_heads}, {kh};"));
    k.line(format!("and.b32 {tmp}, {pos}, 15;"));
    k.line(format!(
        "mad.lo.u32 {block}, {block}, {CACHE_BLOCK}, {tmp};"
    ));
    k.line(format!("mul.lo.u32 {block}, {block}, {HEAD_WIDTH};"));
    k.line(format!("add.u32 {block}, {block}, {lane_off};"));
    k.line(format!("mul.wide.u32 {addr}, {block}, 2;"));
    k.line(format!("add.u64 {kaddr}, {addr}, {keys};"));
    k.line(format!("add.u64 {vaddr}, {addr}, {values};"));
    let step = u64::from(ATTEND_WARPS * HEAD_WIDTH * 2);
    for j in 0..per_block as usize {
        k.line(format!(
            "add.u32 {tmp}, {pos}, {};",
            j as u32 * ATTEND_WARPS
        ));
        k.line(format!("setp.lt.u32 {p}, {tmp}, {len};"));
        k.line(format!(
            "@{p} ld.global.v2.u32 {{{}, {}}}, [{kaddr}+{}];",
            kw[j][0],
            kw[j][1],
            j as u64 * step
        ));
        k.line(format!(
            "@{p} ld.global.v2.u32 {{{}, {}}}, [{vaddr}+{}];",
            vw[j][0],
            vw[j][1],
            j as u64 * step
        ));
    }
    for j in 0..per_block as usize {
        k.line(format!("setp.ge.u32 {p}, {pos}, {len};"));
        k.line(format!("@{p} bra walked;"));
        k.line(format!("mov.b32 {{{}, {}}}, {};", hs[0], hs[1], kw[j][0]));
        k.line(format!("mov.b32 {{{}, {}}}, {};", hs[2], hs[3], kw[j][1]));
        for c in 0..4 {
            k.line(format!("cvt.f32.f16 {}, {};", kv[c], hs[c]));
        }
        k.line(format!("mul.rn.f32 {score}, {}, {};", qv[0], kv[0]));
        for c in 1..4 {
            k.line(format!(
                "fma.rn.f32 {score}, {}, {}, {score};",
                qv[c], kv[c]
            ));
        }
        emit_warp_sum(&mut k, score);
        k.line(format!("mul.rn.f32 {score}, {score}, {scale};"));
        // online softmax: m' = max(m, s); corr = exp(m - m'); w = exp(s - m')
        k.line(format!("max.f32 {kf}, {mx}, {score};"));
        k.line(format!("sub.rn.f32 {corr}, {mx}, {kf};"));
        let ce = emit_exp(&mut k, corr);
        k.line(format!("sub.rn.f32 {wgt}, {score}, {kf};"));
        let we = emit_exp(&mut k, wgt);
        k.line(format!("mov.b32 {mx}, {kf};"));
        k.line(format!("fma.rn.f32 {sum}, {sum}, {ce}, {we};"));
        k.line(format!("mov.b32 {{{}, {}}}, {};", hs[0], hs[1], vw[j][0]));
        k.line(format!("mov.b32 {{{}, {}}}, {};", hs[2], hs[3], vw[j][1]));
        for c in 0..4 {
            k.line(format!("cvt.f32.f16 {}, {};", kv[c], hs[c]));
            k.line(format!("mul.rn.f32 {}, {}, {ce};", o[c], o[c]));
            k.line(format!("fma.rn.f32 {}, {we}, {}, {};", o[c], kv[c], o[c]));
        }
        k.line(format!("add.u32 {pos}, {pos}, {ATTEND_WARPS};"));
    }
    k.line("bra walk;");
    k.label("walked")?;
    // the warp's record into shared memory: [warp][out 128, max, sum, 2 unused]
    let sbase = k.reg(RegClass::B64);
    let rec = RECORD_BYTES;
    let (max_at, sum_at) = (4 * HEAD_WIDTH, 4 * HEAD_WIDTH + 4);
    k.line(format!("mov.u64 {sbase}, smem;"));
    k.line(format!("mul.wide.u32 {addr}, {warp}, {rec};"));
    k.line(format!("add.u64 {addr}, {addr}, {sbase};"));
    k.line(format!("setp.eq.u32 {p}, {lane}, 0;"));
    k.line(format!("@{p} st.shared.f32 [{addr}+{max_at}], {mx};"));
    k.line(format!("@{p} st.shared.f32 [{addr}+{sum_at}], {sum};"));
    k.line(format!("mul.wide.u32 {kaddr}, {lane}, 16;"));
    k.line(format!("add.u64 {kaddr}, {kaddr}, {addr};"));
    k.line(format!(
        "st.shared.v4.f32 [{kaddr}], {{{}, {}, {}, {}}};",
        o[0], o[1], o[2], o[3]
    ));
    k.line("bar.sync 0;");
    // warp 0 combines the four records in ascending order
    k.line(format!("setp.ne.u32 {p}, {warp}, 0;"));
    k.line(format!("@{p} ret;"));
    let (gm, gs, wm, ws_) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k));
    let acc: Vec<Reg> = (0..4).map(|_| f(&mut k)).collect();
    k.line(format!("mov.b32 {gm}, 0fFF800000;"));
    for w in 0..ATTEND_WARPS {
        let off = w * rec;
        k.line(format!("ld.shared.f32 {wm}, [{sbase}+{}];", off + max_at));
        k.line(format!("max.f32 {gm}, {gm}, {wm};"));
    }
    k.line(format!("mov.b32 {gs}, 0f00000000;"));
    for a in &acc {
        k.line(format!("mov.b32 {a}, 0f00000000;"));
    }
    k.line(format!("mul.wide.u32 {kaddr}, {lane}, 16;"));
    k.line(format!("add.u64 {kaddr}, {kaddr}, {sbase};"));
    for w in 0..ATTEND_WARPS {
        let off = w * rec;
        k.line(format!("ld.shared.f32 {wm}, [{sbase}+{}];", off + max_at));
        k.line(format!("ld.shared.f32 {ws_}, [{sbase}+{}];", off + sum_at));
        // a warp that saw no position holds max -inf and sum 0: its factor is 0 (exp's clamp), its terms 0
        k.line(format!("sub.rn.f32 {wm}, {wm}, {gm};"));
        let factor = emit_exp(&mut k, wm);
        k.line(format!("fma.rn.f32 {gs}, {ws_}, {factor}, {gs};"));
        k.line(format!(
            "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{kaddr}+{}];",
            kv[0], kv[1], kv[2], kv[3], off
        ));
        for c in 0..4 {
            k.line(format!(
                "fma.rn.f32 {}, {}, {factor}, {};",
                acc[c], kv[c], acc[c]
            ));
        }
    }
    for a in &acc {
        k.line(format!("div.rn.f32 {a}, {a}, {gs};"));
    }
    k.line(format!("mul.lo.u32 {tmp}, {row}, {q_heads};"));
    k.line(format!("add.u32 {tmp}, {tmp}, {head};"));
    k.line(format!("mul.lo.u32 {tmp}, {tmp}, {HEAD_WIDTH};"));
    k.line(format!("shl.b32 {entry}, {lane}, 2;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {entry};"));
    k.line(format!("mad.wide.u32 {addr}, {tmp}, 2, {out};"));
    emit_store_half4(&mut k, addr, &acc);
    k.line("ret;");
    k.finish()
}

/// Emits the store of four `f32` registers as four halves (round to nearest even) at `addr` (8-byte aligned).
fn emit_store_half4(k: &mut KernelBuilder, addr: Reg, values: &[Reg]) {
    let h: Vec<Reg> = (0..4).map(|_| k.reg(RegClass::B16)).collect();
    let (w0, w1) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    for c in 0..4 {
        k.line(format!("cvt.rn.f16.f32 {}, {};", h[c], values[c]));
    }
    k.line(format!("mov.b32 {w0}, {{{}, {}}};", h[0], h[1]));
    k.line(format!("mov.b32 {w1}, {{{}, {}}};", h[2], h[3]));
    k.line(format!("st.global.v2.b32 [{addr}], {{{w0}, {w1}}};"));
}

/// The launch of [`vox_cache_attend`].
#[must_use]
pub fn cache_attend_launch(m: u32, q_heads: u32) -> Option<LaunchConfig> {
    (m > 0 && q_heads > 0).then_some(LaunchConfig {
        grid: [m, q_heads, 1],
        block: [32 * ATTEND_WARPS, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Builds `vox_silu_gate`: `out[t][i] = silu(gu[t][i]) * gu[t][width + i]` for `m` rows of `2 width` (the fused gate and
/// up product), `out` `[m][width]` in `f16` (the down product's operand). Block `(256, 1, 1)`, grid `(ceil(m * width / 256))`.
///
/// # Errors
/// Only a builder error.
pub fn vox_silu_gate(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vox_silu_gate")?;
    k.exact_block([256, 1, 1])?;
    for name in ["gu", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["width", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (gu, out, width, m) = (
        k.ld_param("gu")?,
        k.ld_param("out")?,
        k.ld_param("width")?,
        k.ld_param("m")?,
    );
    let (gid, total, row, col, src) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    let p = k.reg(RegClass::Pred);
    let addr = k.reg(RegClass::B64);
    let (g, u) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    emit_global_index(&mut k, gid);
    k.line(format!("mul.lo.u32 {total}, {width}, {m};"));
    k.line(format!("setp.ge.u32 {p}, {gid}, {total};"));
    k.line(format!("@{p} ret;"));
    k.line(format!("div.u32 {row}, {gid}, {width};"));
    k.line(format!("rem.u32 {col}, {gid}, {width};"));
    k.line(format!("mul.lo.u32 {src}, {row}, {width};"));
    k.line(format!("shl.b32 {src}, {src}, 1;"));
    k.line(format!("add.u32 {src}, {src}, {col};"));
    k.line(format!("mad.wide.u32 {addr}, {src}, 4, {gu};"));
    k.line(format!("ld.global.f32 {g}, [{addr}];"));
    k.line(format!("mul.wide.u32 {addr}, {width}, 4;"));
    k.line(format!("mad.wide.u32 {addr}, {src}, 4, {addr};"));
    k.line(format!("add.u64 {addr}, {addr}, {gu};"));
    k.line(format!("ld.global.f32 {u}, [{addr}];"));
    let res = super::elementwise::emit_silu_gate(&mut k, g, u);
    let h = k.reg(RegClass::B16);
    k.line(format!("cvt.rn.f16.f32 {h}, {res};"));
    k.line(format!("mad.wide.u32 {addr}, {gid}, 2, {out};"));
    k.line(format!("st.global.b16 [{addr}], {h};"));
    k.line("ret;");
    k.finish()
}

/// The launch of an element-wise kernel of `n` threads in blocks of 256.
#[must_use]
pub fn flat_launch(n: u32) -> Option<LaunchConfig> {
    (n > 0).then(|| LaunchConfig {
        grid: [n.div_ceil(256), 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Builds `vox_embed_step`: `out[t][i] = code · scale` of row `ids[t]` of a resident Q8 step table (ADR-0016: rows in
/// groups of 32, a group's 256-column steps, a row's step its eight half scales then its 256 codes biased by 128), exact.
/// Parameters `ids`, `table`, `out`, `width` (a multiple of 256), `m`. Block `(256, 1, 1)`, grid `(ceil(m * width / 256))`.
///
/// # Errors
/// Only a builder error.
pub fn vox_embed_step(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vox_embed_step")?;
    k.exact_block([256, 1, 1])?;
    for name in ["ids", "table", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["width", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (ids, table, out, width, m) = (
        k.ld_param("ids")?,
        k.ld_param("table")?,
        k.ld_param("out")?,
        k.ld_param("width")?,
        k.ld_param("m")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (gid, total, row, col, id, steps, step, within, at) = (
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
    let p = k.reg(RegClass::Pred);
    let (addr, base) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let (v, sc) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    let (code, hs) = (r(&mut k), k.reg(RegClass::B16));
    emit_global_index(&mut k, gid);
    k.line(format!("mul.lo.u32 {total}, {width}, {m};"));
    k.line(format!("setp.ge.u32 {p}, {gid}, {total};"));
    k.line(format!("@{p} ret;"));
    k.line(format!("div.u32 {row}, {gid}, {width};"));
    k.line(format!("rem.u32 {col}, {gid}, {width};"));
    k.line(format!("mad.wide.u32 {addr}, {row}, 4, {ids};"));
    k.line(format!("ld.global.u32 {id}, [{addr}];"));
    k.line(format!("shr.u32 {steps}, {width}, 8;"));
    k.line(format!("shr.u32 {step}, {col}, 8;"));
    k.line(format!("and.b32 {within}, {col}, 255;"));
    // (id / 32) * steps * 32 + step * 32 + id % 32, in steps of 272 bytes
    k.line(format!("shr.u32 {at}, {id}, 5;"));
    k.line(format!("mad.lo.u32 {at}, {at}, {steps}, {step};"));
    k.line(format!("shl.b32 {at}, {at}, 5;"));
    k.line(format!("and.b32 {code}, {id}, 31;"));
    k.line(format!("add.u32 {at}, {at}, {code};"));
    k.line(format!("mul.wide.u32 {base}, {at}, {STEP_BYTES};"));
    k.line(format!("add.u64 {base}, {base}, {table};"));
    k.line(format!("shr.u32 {at}, {within}, 5;"));
    k.line(format!("mad.wide.u32 {addr}, {at}, 2, {base};"));
    k.line(format!("ld.global.b16 {hs}, [{addr}];"));
    k.line(format!("cvt.f32.f16 {sc}, {hs};"));
    k.line(format!("cvt.u64.u32 {addr}, {within};"));
    k.line(format!("add.u64 {addr}, {addr}, {base};"));
    k.line(format!("ld.global.u8 {code}, [{addr}+16];"));
    k.line(format!("xor.b32 {code}, {code}, 128;"));
    k.line(format!("bfe.s32 {code}, {code}, 0, 8;"));
    k.line(format!("cvt.rn.f32.s32 {v}, {code};"));
    k.line(format!("mul.rn.f32 {v}, {v}, {sc};"));
    k.line(format!("mad.wide.u32 {addr}, {gid}, 4, {out};"));
    k.line(format!("st.global.f32 [{addr}], {v};"));
    k.line("ret;");
    k.finish()
}

/// Bytes of one `Q4_K` step (ggml's block of 256 values).
const Q4K_STEP_BYTES: u32 = 144;

/// Builds `vox_embed_q4k`: `out[t][i]` = the value of row `ids[t]` of a resident `Q4_K` step table (rows in groups of 32,
/// a group's 256-column steps, a row's step ggml's 144-byte block as stored) at column `i`: with `j = (i % 256) / 32`
/// its sub-block, `d sc_j q - dmin m_j` (ggml's `dequantize_row_q4_K`: `d1 = d sc`, `m1 = dmin m` and `d1 q - m1`, the
/// product exact), the scale and minimum ggml's `get_scale_min_k4`, the code the low nibble of byte `32 (j / 2) + i % 32`
/// of the codes for an even `j` and its high nibble for an odd one. Parameters, block and grid as [`vox_embed_step`]'s.
///
/// # Errors
/// Only a builder error.
pub fn vox_embed_q4k(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vox_embed_q4k")?;
    k.exact_block([256, 1, 1])?;
    for name in ["ids", "table", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["width", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (ids, table, out, width, m) = (
        k.ld_param("ids")?,
        k.ld_param("table")?,
        k.ld_param("out")?,
        k.ld_param("width")?,
        k.ld_param("m")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (gid, total, row, col, id, steps, step, within, at) = (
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
    let (sub, low, a, b, c, sc, mn, code) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (p, high) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    let (addr, base) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let (d, dmin, scf, mnf, q) = (
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
    );
    let hs = k.reg(RegClass::B16);
    emit_global_index(&mut k, gid);
    k.line(format!("mul.lo.u32 {total}, {width}, {m};"));
    k.line(format!("setp.ge.u32 {p}, {gid}, {total};"));
    k.line(format!("@{p} ret;"));
    k.line(format!("div.u32 {row}, {gid}, {width};"));
    k.line(format!("rem.u32 {col}, {gid}, {width};"));
    k.line(format!("mad.wide.u32 {addr}, {row}, 4, {ids};"));
    k.line(format!("ld.global.u32 {id}, [{addr}];"));
    k.line(format!("shr.u32 {steps}, {width}, 8;"));
    k.line(format!("shr.u32 {step}, {col}, 8;"));
    k.line(format!("and.b32 {within}, {col}, 255;"));
    // (id / 32) * steps * 32 + step * 32 + id % 32, in steps of 144 bytes
    k.line(format!("shr.u32 {at}, {id}, 5;"));
    k.line(format!("mad.lo.u32 {at}, {at}, {steps}, {step};"));
    k.line(format!("shl.b32 {at}, {at}, 5;"));
    k.line(format!("and.b32 {code}, {id}, 31;"));
    k.line(format!("add.u32 {at}, {at}, {code};"));
    k.line(format!("mul.wide.u32 {base}, {at}, {Q4K_STEP_BYTES};"));
    k.line(format!("add.u64 {base}, {base}, {table};"));
    // the sub-block `j`, its byte `j % 4` of the scale bytes 0..3, 4..7 and 8..11 (`a`, `b`, `c`)
    k.line(format!("shr.u32 {sub}, {within}, 5;"));
    k.line(format!("setp.ge.u32 {high}, {sub}, 4;"));
    k.line(format!("and.b32 {low}, {sub}, 3;"));
    k.line(format!("cvt.u64.u32 {addr}, {low};"));
    k.line(format!("add.u64 {addr}, {addr}, {base};"));
    k.line(format!("ld.global.u8 {a}, [{addr}+4];"));
    k.line(format!("ld.global.u8 {b}, [{addr}+8];"));
    k.line(format!("ld.global.u8 {c}, [{addr}+12];"));
    k.line(format!("shr.b32 {sc}, {a}, 6;"));
    k.line(format!("shl.b32 {sc}, {sc}, 4;"));
    k.line(format!("and.b32 {mn}, {c}, 15;"));
    k.line(format!("or.b32 {sc}, {sc}, {mn};"));
    k.line(format!("shr.b32 {mn}, {b}, 6;"));
    k.line(format!("shl.b32 {mn}, {mn}, 4;"));
    k.line(format!("shr.b32 {c}, {c}, 4;"));
    k.line(format!("or.b32 {mn}, {mn}, {c};"));
    k.line(format!("and.b32 {a}, {a}, 63;"));
    k.line(format!("and.b32 {b}, {b}, 63;"));
    k.line(format!("selp.b32 {sc}, {sc}, {a}, {high};"));
    k.line(format!("selp.b32 {mn}, {mn}, {b}, {high};"));
    k.line(format!("ld.global.b16 {hs}, [{base}];"));
    k.line(format!("cvt.f32.f16 {d}, {hs};"));
    k.line(format!("ld.global.b16 {hs}, [{base}+2];"));
    k.line(format!("cvt.f32.f16 {dmin}, {hs};"));
    k.line(format!("cvt.rn.f32.u32 {scf}, {sc};"));
    k.line(format!("cvt.rn.f32.u32 {mnf}, {mn};"));
    k.line(format!("mul.rn.f32 {d}, {d}, {scf};"));
    k.line(format!("mul.rn.f32 {dmin}, {dmin}, {mnf};"));
    // the code: byte 16 + 32 (j / 2) + i % 32, its nibble j % 2
    k.line(format!("shr.u32 {low}, {sub}, 1;"));
    k.line(format!("shl.b32 {low}, {low}, 5;"));
    k.line(format!("and.b32 {code}, {within}, 31;"));
    k.line(format!("add.u32 {low}, {low}, {code};"));
    k.line(format!("cvt.u64.u32 {addr}, {low};"));
    k.line(format!("add.u64 {addr}, {addr}, {base};"));
    k.line(format!("ld.global.u8 {code}, [{addr}+16];"));
    k.line(format!("and.b32 {sub}, {sub}, 1;"));
    k.line(format!("shl.b32 {sub}, {sub}, 2;"));
    k.line(format!("shr.b32 {code}, {code}, {sub};"));
    k.line(format!("and.b32 {code}, {code}, 15;"));
    k.line(format!("cvt.rn.f32.u32 {q}, {code};"));
    k.line(format!("neg.f32 {dmin}, {dmin};"));
    k.line(format!("fma.rn.f32 {q}, {d}, {q}, {dmin};"));
    k.line(format!("mad.wide.u32 {addr}, {gid}, 4, {out};"));
    k.line(format!("st.global.f32 [{addr}], {q};"));
    k.line("ret;");
    k.finish()
}

/// Emits `tanh(x)` as `sign(x) (1 - e) / (1 + e)`, `e = exp(-2 |x|)` ([`emit_exp`]'s), returning its register.
pub(crate) fn emit_tanh(k: &mut KernelBuilder, x: Reg) -> Reg {
    let (a, n, d, t) = (
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
    );
    k.line(format!("abs.f32 {a}, {x};"));
    k.line(format!("mul.rn.f32 {a}, {a}, 0fC0000000;"));
    let e = emit_exp(k, a);
    k.line(format!("sub.rn.f32 {n}, 0f3F800000, {e};"));
    k.line(format!("add.rn.f32 {d}, 0f3F800000, {e};"));
    k.line(format!("div.rn.f32 {t}, {n}, {d};"));
    k.line(format!("copysign.f32 {t}, {x}, {t};"));
    t
}

/// Emits a 256-thread block's sum of `v` (each warp's butterfly, then the eight warp sums in ascending order through
/// `smem[0..32]`), the total in every thread's returned register. `tid` the thread, `lane` its lane, `warp` its warp.
fn emit_block_sum(k: &mut KernelBuilder, v: Reg, lane: Reg, warp: Reg, slot: u32) -> Reg {
    emit_warp_sum(k, v);
    let (p, sbase, addr) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    let (total, part) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    k.line(format!("mov.u64 {sbase}, smem;"));
    k.line(format!("add.u64 {sbase}, {sbase}, {};", slot * 32));
    k.line(format!("mul.wide.u32 {addr}, {warp}, 4;"));
    k.line(format!("add.u64 {addr}, {addr}, {sbase};"));
    k.line(format!("setp.eq.u32 {p}, {lane}, 0;"));
    k.line(format!("@{p} st.shared.f32 [{addr}], {v};"));
    k.line("bar.sync 0;");
    k.line(format!("ld.shared.f32 {total}, [{sbase}];"));
    for w in 1..8 {
        k.line(format!("ld.shared.f32 {part}, [{sbase}+{}];", 4 * w));
        k.line(format!("add.rn.f32 {total}, {total}, {part};"));
    }
    total
}

/// Builds `vox_add_rms`: for each row (one block of 256), `x += add` (written back; `add` 0: none), then
/// `y = (x · (1 / sqrt(mean(x²) + eps))) · gain` into `out_f32` and as half into `out_half` (either 0: not written).
/// Thread `t` sums `x[i]²` over `i ≡ t (mod 256)` in ascending order (`mul.rn`, `add.rn`), the block's sum as
/// [`emit_block_sum`]. Parameters `x`, `add`, `gain`, `out_f32`, `out_half`, `w`, `eps`. Grid `(m, 1, 1)`.
///
/// # Errors
/// Only a builder error.
pub fn vox_add_rms(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vox_add_rms")?;
    k.exact_block([256, 1, 1])?;
    k.shared(32, 0);
    for name in ["x", "add", "gain", "out_f32", "out_half"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("w", ArgKind::U32)?;
    k.param("eps", ArgKind::F32)?;
    let (x, add, gain, out_f32, out_half) = (
        k.ld_param("x")?,
        k.ld_param("add")?,
        k.ld_param("gain")?,
        k.ld_param("out_f32")?,
        k.ld_param("out_half")?,
    );
    let (w, eps) = (k.ld_param("w")?, k.ld_param("eps")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (tid, lane, warp, row, i, at) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (p, has_add) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    let (addr, aaddr) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let (v, a, sq, acc) = (
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("setp.ne.u64 {has_add}, {add}, 0;"));
    k.line(format!("mov.b32 {acc}, 0f00000000;"));
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("sum")?;
    k.line(format!("setp.ge.u32 {p}, {i}, {w};"));
    k.line(format!("@{p} bra summed;"));
    k.line(format!("mad.lo.u32 {at}, {row}, {w}, {i};"));
    k.line(format!("mad.wide.u32 {addr}, {at}, 4, {x};"));
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    k.line(format!("@{has_add} mad.wide.u32 {aaddr}, {at}, 4, {add};"));
    k.line(format!("@{has_add} ld.global.f32 {a}, [{aaddr}];"));
    k.line(format!("@{has_add} add.rn.f32 {v}, {v}, {a};"));
    k.line(format!("@{has_add} st.global.f32 [{addr}], {v};"));
    k.line(format!("mul.rn.f32 {sq}, {v}, {v};"));
    k.line(format!("add.rn.f32 {acc}, {acc}, {sq};"));
    k.line(format!("add.u32 {i}, {i}, 256;"));
    k.line("bra sum;");
    k.label("summed")?;
    let total = emit_block_sum(&mut k, acc, lane, warp, 0);
    let (wf, inv) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    k.line(format!("cvt.rn.f32.u32 {wf}, {w};"));
    k.line(format!("div.rn.f32 {total}, {total}, {wf};"));
    k.line(format!("add.rn.f32 {total}, {total}, {eps};"));
    k.line(format!("sqrt.rn.f32 {total}, {total};"));
    k.line(format!("div.rn.f32 {inv}, 0f3F800000, {total};"));
    let (g, h) = (k.reg(RegClass::F32), k.reg(RegClass::B16));
    let (has_f32, has_half) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    k.line(format!("setp.ne.u64 {has_f32}, {out_f32}, 0;"));
    k.line(format!("setp.ne.u64 {has_half}, {out_half}, 0;"));
    k.line(format!("mov.u32 {i}, {tid};"));
    k.label("scale")?;
    k.line(format!("setp.ge.u32 {p}, {i}, {w};"));
    k.line(format!("@{p} bra done;"));
    k.line(format!("mad.lo.u32 {at}, {row}, {w}, {i};"));
    k.line(format!("mad.wide.u32 {addr}, {at}, 4, {x};"));
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    k.line(format!("mad.wide.u32 {aaddr}, {i}, 4, {gain};"));
    k.line(format!("ld.global.f32 {g}, [{aaddr}];"));
    k.line(format!("mul.rn.f32 {v}, {v}, {inv};"));
    k.line(format!("mul.rn.f32 {v}, {v}, {g};"));
    k.line(format!(
        "@{has_f32} mad.wide.u32 {aaddr}, {at}, 4, {out_f32};"
    ));
    k.line(format!("@{has_f32} st.global.f32 [{aaddr}], {v};"));
    k.line(format!("cvt.rn.f16.f32 {h}, {v};"));
    k.line(format!(
        "@{has_half} mad.wide.u32 {aaddr}, {at}, 2, {out_half};"
    ));
    k.line(format!("@{has_half} st.global.b16 [{aaddr}], {h};"));
    k.line(format!("add.u32 {i}, {i}, 256;"));
    k.line("bra scale;");
    k.label("done")?;
    k.line("ret;");
    k.finish()
}

/// What [`vox_bias_act`] applies after the bias.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Activation {
    None = 0,
    /// `x / (1 + exp(-x))`.
    Silu = 1,
    /// FSQ's `round_ties_even(tanh(x) · scale) / scale`.
    Fsq = 2,
}

/// Builds `vox_bias_act`: for `m` rows of `cols`, `y = act(x + bias)` (`bias` 0: none; `act` an [`Activation`]) into
/// `out_f32` and as half into `out_half` (either 0: not written; `out_f32` may be `x`), `x` rows `x_stride` and the outputs
/// `out_stride` elements apart. Parameters `x`, `bias`, `out_f32`, `out_half`, `cols`, `m`, `x_stride`, `out_stride`,
/// `act`, `scale`. Block `(256, 1, 1)`, grid `(ceil(m * cols / 256))`.
///
/// # Errors
/// Only a builder error.
pub fn vox_bias_act(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vox_bias_act")?;
    k.exact_block([256, 1, 1])?;
    for name in ["x", "bias", "out_f32", "out_half"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["cols", "m", "x_stride", "out_stride", "act"] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("scale", ArgKind::F32)?;
    let (x, bias, out_f32, out_half) = (
        k.ld_param("x")?,
        k.ld_param("bias")?,
        k.ld_param("out_f32")?,
        k.ld_param("out_half")?,
    );
    let (cols, m, xs, os, act, scale) = (
        k.ld_param("cols")?,
        k.ld_param("m")?,
        k.ld_param("x_stride")?,
        k.ld_param("out_stride")?,
        k.ld_param("act")?,
        k.ld_param("scale")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (gid, total, row, col, at) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let p = k.reg(RegClass::Pred);
    let addr = k.reg(RegClass::B64);
    let (v, b) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    emit_global_index(&mut k, gid);
    k.line(format!("mul.lo.u32 {total}, {cols}, {m};"));
    k.line(format!("setp.ge.u32 {p}, {gid}, {total};"));
    k.line(format!("@{p} ret;"));
    k.line(format!("div.u32 {row}, {gid}, {cols};"));
    k.line(format!("rem.u32 {col}, {gid}, {cols};"));
    k.line(format!("mad.lo.u32 {at}, {row}, {xs}, {col};"));
    k.line(format!("mad.wide.u32 {addr}, {at}, 4, {x};"));
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    k.line(format!("setp.eq.u64 {p}, {bias}, 0;"));
    k.line(format!("@{p} bra biased;"));
    k.line(format!("mad.wide.u32 {addr}, {col}, 4, {bias};"));
    k.line(format!("ld.global.f32 {b}, [{addr}];"));
    k.line(format!("add.rn.f32 {v}, {v}, {b};"));
    k.label("biased")?;
    k.line(format!(
        "setp.ne.u32 {p}, {act}, {};",
        Activation::Silu as u32
    ));
    k.line(format!("@{p} bra not_silu;"));
    let d = super::elementwise::emit_silu_denominator(&mut k, v);
    k.line(format!("div.rn.f32 {v}, {v}, {d};"));
    k.line("bra acted;");
    k.label("not_silu")?;
    k.line(format!(
        "setp.ne.u32 {p}, {act}, {};",
        Activation::Fsq as u32
    ));
    k.line(format!("@{p} bra acted;"));
    let t = emit_tanh(&mut k, v);
    k.line(format!("mul.rn.f32 {t}, {t}, {scale};"));
    k.line(format!("cvt.rni.f32.f32 {t}, {t};"));
    k.line(format!("div.rn.f32 {v}, {t}, {scale};"));
    k.label("acted")?;
    k.line(format!("mad.lo.u32 {at}, {row}, {os}, {col};"));
    k.line(format!("setp.eq.u64 {p}, {out_f32}, 0;"));
    k.line(format!("@{p} bra no_f32;"));
    k.line(format!("mad.wide.u32 {addr}, {at}, 4, {out_f32};"));
    k.line(format!("st.global.f32 [{addr}], {v};"));
    k.label("no_f32")?;
    k.line(format!("setp.eq.u64 {p}, {out_half}, 0;"));
    k.line(format!("@{p} ret;"));
    let h = k.reg(RegClass::B16);
    k.line(format!("cvt.rn.f16.f32 {h}, {v};"));
    k.line(format!("mad.wide.u32 {addr}, {at}, 2, {out_half};"));
    k.line(format!("st.global.b16 [{addr}], {h};"));
    k.line("ret;");
    k.finish()
}

/// Builds `vox_segment_attend`: the attention of each row of a segment of `seg` rows (at most [`SEGMENT_MAX`]; rows
/// `[(row / seg) seg, +seg)`) over every row of its segment, the query, key and value heads read from the fused `qkv`
/// rows (`qkv_stride` floats a row: `q_heads`, then `kv_heads` key heads, then `kv_heads` value heads), into `out`
/// (`[row][q_heads][128]`, half). One warp a (row, head), the keys in ascending order with an online softmax, as
/// [`vox_cache_attend`]'s warp. Parameters `qkv`, `out`, `q_heads`, `kv_heads`, `qkv_stride`, `seg`, `scale`. Block
/// `(32, 1, 1)`, grid `(rows, q_heads, 1)`.
///
/// # Errors
/// Only a builder error.
pub fn vox_segment_attend(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vox_segment_attend")?;
    k.exact_block([32, 1, 1])?;
    for name in ["qkv", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["q_heads", "kv_heads", "qkv_stride", "seg"] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("scale", ArgKind::F32)?;
    let (qkv, out) = (k.ld_param("qkv")?, k.ld_param("out")?);
    let (q_heads, kv_heads, stride, seg, scale) = (
        k.ld_param("q_heads")?,
        k.ld_param("kv_heads")?,
        k.ld_param("qkv_stride")?,
        k.ld_param("seg")?,
        k.ld_param("scale")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (lane, row, head, group, kh, start, j, at, lane_off) = (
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
    let p = k.reg(RegClass::Pred);
    let addr = k.reg(RegClass::B64);
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mov.u32 {head}, %ctaid.y;"));
    k.line(format!("div.u32 {group}, {q_heads}, {kv_heads};"));
    k.line(format!("div.u32 {kh}, {head}, {group};"));
    k.line(format!("div.u32 {start}, {row}, {seg};"));
    k.line(format!("mul.lo.u32 {start}, {start}, {seg};"));
    k.line(format!("shl.b32 {lane_off}, {lane}, 2;"));
    let qv: Vec<Reg> = (0..4).map(|_| f(&mut k)).collect();
    let kv: Vec<Reg> = (0..4).map(|_| f(&mut k)).collect();
    let o: Vec<Reg> = (0..4).map(|_| f(&mut k)).collect();
    k.line(format!("mul.lo.u32 {at}, {row}, {stride};"));
    k.line(format!("mad.lo.u32 {at}, {head}, {HEAD_WIDTH}, {at};"));
    k.line(format!("add.u32 {at}, {at}, {lane_off};"));
    k.line(format!("mad.wide.u32 {addr}, {at}, 4, {qkv};"));
    k.line(format!(
        "ld.global.v4.f32 {{{}, {}, {}, {}}}, [{addr}];",
        qv[0], qv[1], qv[2], qv[3]
    ));
    let (mx, sum, score, corr, wgt, nm) = (
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
    );
    k.line(format!("mov.b32 {mx}, 0fFF800000;"));
    k.line(format!("mov.b32 {sum}, 0f00000000;"));
    for v in &o {
        k.line(format!("mov.b32 {v}, 0f00000000;"));
    }
    // the key head's column and the value head's
    let (kcol, vcol) = (r(&mut k), r(&mut k));
    k.line(format!("add.u32 {kcol}, {q_heads}, {kh};"));
    k.line(format!("mul.lo.u32 {kcol}, {kcol}, {HEAD_WIDTH};"));
    k.line(format!("add.u32 {kcol}, {kcol}, {lane_off};"));
    k.line(format!("mul.lo.u32 {vcol}, {kv_heads}, {HEAD_WIDTH};"));
    k.line(format!("add.u32 {vcol}, {vcol}, {kcol};"));
    k.line(format!("mov.u32 {j}, 0;"));
    k.label("walk")?;
    k.line(format!("setp.ge.u32 {p}, {j}, {seg};"));
    k.line(format!("@{p} bra walked;"));
    k.line(format!("add.u32 {at}, {start}, {j};"));
    k.line(format!("mul.lo.u32 {at}, {at}, {stride};"));
    let key_at = r(&mut k);
    k.line(format!("add.u32 {key_at}, {at}, {kcol};"));
    k.line(format!("mad.wide.u32 {addr}, {key_at}, 4, {qkv};"));
    k.line(format!(
        "ld.global.v4.f32 {{{}, {}, {}, {}}}, [{addr}];",
        kv[0], kv[1], kv[2], kv[3]
    ));
    k.line(format!("mul.rn.f32 {score}, {}, {};", qv[0], kv[0]));
    for c in 1..4 {
        k.line(format!(
            "fma.rn.f32 {score}, {}, {}, {score};",
            qv[c], kv[c]
        ));
    }
    emit_warp_sum(&mut k, score);
    k.line(format!("mul.rn.f32 {score}, {score}, {scale};"));
    k.line(format!("max.f32 {nm}, {mx}, {score};"));
    k.line(format!("sub.rn.f32 {corr}, {mx}, {nm};"));
    let ce = emit_exp(&mut k, corr);
    k.line(format!("sub.rn.f32 {wgt}, {score}, {nm};"));
    let we = emit_exp(&mut k, wgt);
    k.line(format!("mov.b32 {mx}, {nm};"));
    k.line(format!("fma.rn.f32 {sum}, {sum}, {ce}, {we};"));
    k.line(format!("add.u32 {key_at}, {at}, {vcol};"));
    k.line(format!("mad.wide.u32 {addr}, {key_at}, 4, {qkv};"));
    k.line(format!(
        "ld.global.v4.f32 {{{}, {}, {}, {}}}, [{addr}];",
        kv[0], kv[1], kv[2], kv[3]
    ));
    for c in 0..4 {
        k.line(format!("mul.rn.f32 {}, {}, {ce};", o[c], o[c]));
        k.line(format!("fma.rn.f32 {}, {we}, {}, {};", o[c], kv[c], o[c]));
    }
    k.line(format!("add.u32 {j}, {j}, 1;"));
    k.line("bra walk;");
    k.label("walked")?;
    for v in &o {
        k.line(format!("div.rn.f32 {v}, {v}, {sum};"));
    }
    k.line(format!("mul.lo.u32 {at}, {row}, {q_heads};"));
    k.line(format!("add.u32 {at}, {at}, {head};"));
    k.line(format!("mul.lo.u32 {at}, {at}, {HEAD_WIDTH};"));
    k.line(format!("add.u32 {at}, {at}, {lane_off};"));
    k.line(format!("mad.wide.u32 {addr}, {at}, 2, {out};"));
    emit_store_half4(&mut k, addr, &o);
    k.line("ret;");
    k.finish()
}

/// Builds `vox_dit_tokens`: the DiT's rows of `seats` seats, two segments a seat (conditional, then unconditional) of
/// `3 + 2 frames` rows of `width`: `mu_a` and `mu_b` (`[seat][width]`; zero in the unconditional segment), the step's
/// `time` row, the seat's `frames` condition rows (`cond`, `[seat · frames][width]`) and its `frames` rows of the flow
/// (`flow`, the same). Parameters `mu_a`, `mu_b`, `time`, `cond`, `flow`, `out`, `width`, `frames`, `seats`. Block
/// `(256, 1, 1)`, grid `(ceil(2 seats (3 + 2 frames) width / 256))`.
///
/// # Errors
/// Only a builder error.
pub fn vox_dit_tokens(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vox_dit_tokens")?;
    k.exact_block([256, 1, 1])?;
    for name in ["mu_a", "mu_b", "time", "cond", "flow", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["width", "frames", "seats"] {
        k.param(name, ArgKind::U32)?;
    }
    let (mu_a, mu_b, time, cond, flow, out) = (
        k.ld_param("mu_a")?,
        k.ld_param("mu_b")?,
        k.ld_param("time")?,
        k.ld_param("cond")?,
        k.ld_param("flow")?,
        k.ld_param("out")?,
    );
    let (width, frames, seats) = (
        k.ld_param("width")?,
        k.ld_param("frames")?,
        k.ld_param("seats")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (gid, len, total, row, col, segment, seat, tok, src) = (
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
    let (p, uncond) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    let (addr, from) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let v = k.reg(RegClass::F32);
    emit_global_index(&mut k, gid);
    k.line(format!("shl.b32 {len}, {frames}, 1;"));
    k.line(format!("add.u32 {len}, {len}, 3;"));
    k.line(format!("mul.lo.u32 {total}, {len}, {seats};"));
    k.line(format!("shl.b32 {total}, {total}, 1;"));
    k.line(format!("mul.lo.u32 {total}, {total}, {width};"));
    k.line(format!("setp.ge.u32 {p}, {gid}, {total};"));
    k.line(format!("@{p} ret;"));
    k.line(format!("div.u32 {row}, {gid}, {width};"));
    k.line(format!("rem.u32 {col}, {gid}, {width};"));
    k.line(format!("div.u32 {segment}, {row}, {len};"));
    k.line(format!("rem.u32 {tok}, {row}, {len};"));
    k.line(format!("shr.u32 {seat}, {segment}, 1;"));
    k.line(format!("and.b32 {src}, {segment}, 1;"));
    k.line(format!("setp.eq.u32 {uncond}, {src}, 1;"));
    k.line(format!("mov.b32 {v}, 0f00000000;"));
    k.line(format!("setp.gt.u32 {p}, {tok}, 1;"));
    k.line(format!("@{p} bra not_mu;"));
    k.line(format!("@{uncond} bra put;"));
    k.line(format!("mov.u64 {from}, {mu_a};"));
    k.line(format!("setp.eq.u32 {p}, {tok}, 1;"));
    k.line(format!("@{p} mov.u64 {from}, {mu_b};"));
    k.line(format!("mad.lo.u32 {src}, {seat}, {width}, {col};"));
    k.line("bra read;");
    k.label("not_mu")?;
    k.line(format!("setp.gt.u32 {p}, {tok}, 2;"));
    k.line(format!("@{p} bra not_time;"));
    k.line(format!("mov.u64 {from}, {time};"));
    k.line(format!("mov.u32 {src}, {col};"));
    k.line("bra read;");
    k.label("not_time")?;
    // tok 3 .. 3 + frames: cond; then the flow
    k.line(format!("sub.u32 {tok}, {tok}, 3;"));
    k.line(format!("mov.u64 {from}, {cond};"));
    k.line(format!("setp.ge.u32 {p}, {tok}, {frames};"));
    k.line(format!("@{p} sub.u32 {tok}, {tok}, {frames};"));
    k.line(format!("@{p} mov.u64 {from}, {flow};"));
    k.line(format!("mad.lo.u32 {src}, {seat}, {frames}, {tok};"));
    k.line(format!("mad.lo.u32 {src}, {src}, {width}, {col};"));
    k.label("read")?;
    k.line(format!("mad.wide.u32 {addr}, {src}, 4, {from};"));
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    k.label("put")?;
    k.line(format!("mad.wide.u32 {addr}, {gid}, 4, {out};"));
    k.line(format!("st.global.f32 [{addr}], {v};"));
    k.line("ret;");
    k.finish()
}

/// Builds `vox_regroup`: `rows` rows of `width` floats moved in groups of `per`: row `r` (group `g = r / per`, `j = r %
/// per`) from `src` row `g · src_seg + src_from + j` to `dst` row `g · dst_seg + dst_from + j` (`src_seg` 0: every group
/// reads the same rows, a broadcast). Parameters `src`, `dst`, `width`, `rows`, `src_seg`, `src_from`, `dst_seg`,
/// `dst_from`, `per`. Block `(256, 1, 1)`, grid `(ceil(rows · width / 256))`.
///
/// # Errors
/// Only a builder error.
pub fn vox_regroup(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vox_regroup")?;
    k.exact_block([256, 1, 1])?;
    for name in ["src", "dst"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in [
        "width", "rows", "src_seg", "src_from", "dst_seg", "dst_from", "per",
    ] {
        k.param(name, ArgKind::U32)?;
    }
    let (src, dst) = (k.ld_param("src")?, k.ld_param("dst")?);
    let (width, rows, ss, sf, ds, df, per) = (
        k.ld_param("width")?,
        k.ld_param("rows")?,
        k.ld_param("src_seg")?,
        k.ld_param("src_from")?,
        k.ld_param("dst_seg")?,
        k.ld_param("dst_from")?,
        k.ld_param("per")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (gid, total, row, col, g, j, at) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let p = k.reg(RegClass::Pred);
    let addr = k.reg(RegClass::B64);
    let v = k.reg(RegClass::F32);
    emit_global_index(&mut k, gid);
    k.line(format!("mul.lo.u32 {total}, {width}, {rows};"));
    k.line(format!("setp.ge.u32 {p}, {gid}, {total};"));
    k.line(format!("@{p} ret;"));
    k.line(format!("div.u32 {row}, {gid}, {width};"));
    k.line(format!("rem.u32 {col}, {gid}, {width};"));
    k.line(format!("div.u32 {g}, {row}, {per};"));
    k.line(format!("rem.u32 {j}, {row}, {per};"));
    k.line(format!("mad.lo.u32 {at}, {g}, {ss}, {sf};"));
    k.line(format!("add.u32 {at}, {at}, {j};"));
    k.line(format!("mad.lo.u32 {at}, {at}, {width}, {col};"));
    k.line(format!("mad.wide.u32 {addr}, {at}, 4, {src};"));
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    k.line(format!("mad.lo.u32 {at}, {g}, {ds}, {df};"));
    k.line(format!("add.u32 {at}, {at}, {j};"));
    k.line(format!("mad.lo.u32 {at}, {at}, {width}, {col};"));
    k.line(format!("mad.wide.u32 {addr}, {at}, 4, {dst};"));
    k.line(format!("st.global.f32 [{addr}], {v};"));
    k.line("ret;");
    k.finish()
}

/// Builds `vox_move_rows`: `rows` rows of `width` floats, row `r` read from `src` row `from[r]` (`src_stride` a row;
/// `from` null: row `r`) and written to `dst` row `to[r]` (`dst_stride` a row; `to` null: row `r`), as `f32` or, where
/// `half` is 1, as half. Parameters `src`, `dst`, `from`, `to`, `width`, `rows`, `src_stride`, `dst_stride`, `half`. Block
/// `(256, 1, 1)`, grid `(ceil(rows × width / 256))`.
///
/// # Errors
/// Only a builder error.
pub fn vox_move_rows(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vox_move_rows")?;
    k.exact_block([256, 1, 1])?;
    for name in ["src", "dst", "from", "to"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["width", "rows", "src_stride", "dst_stride", "half"] {
        k.param(name, ArgKind::U32)?;
    }
    let (src, dst, from, to) = (
        k.ld_param("src")?,
        k.ld_param("dst")?,
        k.ld_param("from")?,
        k.ld_param("to")?,
    );
    let (width, rows, ss, ds, half) = (
        k.ld_param("width")?,
        k.ld_param("rows")?,
        k.ld_param("src_stride")?,
        k.ld_param("dst_stride")?,
        k.ld_param("half")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (gid, total, row, col, at, pick) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let p = k.reg(RegClass::Pred);
    let addr = k.reg(RegClass::B64);
    let v = k.reg(RegClass::F32);
    let h = k.reg(RegClass::B16);
    emit_global_index(&mut k, gid);
    k.line(format!("mul.lo.u32 {total}, {width}, {rows};"));
    k.line(format!("setp.ge.u32 {p}, {gid}, {total};"));
    k.line(format!("@{p} ret;"));
    k.line(format!("div.u32 {row}, {gid}, {width};"));
    k.line(format!("rem.u32 {col}, {gid}, {width};"));
    k.line(format!("mov.u32 {pick}, {row};"));
    k.line(format!("setp.eq.u64 {p}, {from}, 0;"));
    k.line(format!("@{p} bra read;"));
    k.line(format!("mad.wide.u32 {addr}, {row}, 4, {from};"));
    k.line(format!("ld.global.u32 {pick}, [{addr}];"));
    k.label("read")?;
    k.line(format!("mad.lo.u32 {at}, {pick}, {ss}, {col};"));
    k.line(format!("mad.wide.u32 {addr}, {at}, 4, {src};"));
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    k.line(format!("mov.u32 {pick}, {row};"));
    k.line(format!("setp.eq.u64 {p}, {to}, 0;"));
    k.line(format!("@{p} bra write;"));
    k.line(format!("mad.wide.u32 {addr}, {row}, 4, {to};"));
    k.line(format!("ld.global.u32 {pick}, [{addr}];"));
    k.label("write")?;
    k.line(format!("mad.lo.u32 {at}, {pick}, {ds}, {col};"));
    k.line(format!("setp.ne.u32 {p}, {half}, 0;"));
    k.line(format!("@{p} bra as_half;"));
    k.line(format!("mad.wide.u32 {addr}, {at}, 4, {dst};"));
    k.line(format!("st.global.f32 [{addr}], {v};"));
    k.line("ret;");
    k.label("as_half")?;
    k.line(format!("cvt.rn.f16.f32 {h}, {v};"));
    k.line(format!("mad.wide.u32 {addr}, {at}, 2, {dst};"));
    k.line(format!("st.global.b16 [{addr}], {h};"));
    k.line("ret;");
    k.finish()
}

/// The elements of one patch (4 frames of 64): one thread each in [`vox_cfg_euler`].
pub const PATCH_ELEMENTS: u32 = 256;

/// Builds `vox_cfg_euler`: one seat a block of [`PATCH_ELEMENTS`] threads. Its conditional velocity `c` and its
/// unconditional `u` are the seat's two segments of `v` (`[seat][2][256]`, frame-major); `s* = <c, u> / (|u|² + 1e-8)`
/// (each sum the block's [`emit_block_sum`] of the threads' products), `v = u s* + cfg (c - u s*)` (`mul.rn`, `sub.rn`,
/// `mul.rn`, `add.rn`), then `x -= dt · v` (`mul.rn`, `sub.rn`). Parameters `v`, `x`, `cfg` (`[seat]`), `dt`. Grid
/// `(seats, 1, 1)`.
///
/// # Errors
/// Only a builder error.
pub fn vox_cfg_euler(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vox_cfg_euler")?;
    k.exact_block([PATCH_ELEMENTS, 1, 1])?;
    k.shared(64, 0);
    for name in ["v", "x", "cfg"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("dt", ArgKind::F32)?;
    let (v, x, cfg, dt) = (
        k.ld_param("v")?,
        k.ld_param("x")?,
        k.ld_param("cfg")?,
        k.ld_param("dt")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (tid, lane, warp, seat, at) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let addr = k.reg(RegClass::B64);
    let (c, u, cu, uu, g, xv) = (
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    k.line(format!("mov.u32 {seat}, %ctaid.x;"));
    k.line(format!(
        "mad.lo.u32 {at}, {seat}, {}, {tid};",
        2 * PATCH_ELEMENTS
    ));
    k.line(format!("mad.wide.u32 {addr}, {at}, 4, {v};"));
    k.line(format!("ld.global.f32 {c}, [{addr}];"));
    k.line(format!(
        "ld.global.f32 {u}, [{addr}+{}];",
        4 * PATCH_ELEMENTS
    ));
    k.line(format!("mul.rn.f32 {cu}, {c}, {u};"));
    k.line(format!("mul.rn.f32 {uu}, {u}, {u};"));
    let dot = emit_block_sum(&mut k, cu, lane, warp, 0);
    let norm = emit_block_sum(&mut k, uu, lane, warp, 1);
    let (s, base, vel) = (f(&mut k), f(&mut k), f(&mut k));
    k.line(format!("add.rn.f32 {norm}, {norm}, 0f322BCC77;"));
    k.line(format!("div.rn.f32 {s}, {dot}, {norm};"));
    k.line(format!("mul.rn.f32 {base}, {u}, {s};"));
    k.line(format!("sub.rn.f32 {vel}, {c}, {base};"));
    k.line(format!("mad.wide.u32 {addr}, {seat}, 4, {cfg};"));
    k.line(format!("ld.global.f32 {g}, [{addr}];"));
    k.line(format!("mul.rn.f32 {vel}, {g}, {vel};"));
    k.line(format!("add.rn.f32 {vel}, {base}, {vel};"));
    k.line(format!("mad.lo.u32 {at}, {seat}, {PATCH_ELEMENTS}, {tid};"));
    k.line(format!("mad.wide.u32 {addr}, {at}, 4, {x};"));
    k.line(format!("ld.global.f32 {xv}, [{addr}];"));
    k.line(format!("mul.rn.f32 {vel}, {dt}, {vel};"));
    k.line(format!("sub.rn.f32 {xv}, {xv}, {vel};"));
    k.line(format!("st.global.f32 [{addr}], {xv};"));
    k.line("ret;");
    k.finish()
}

/// A literal `f32` operand of PTX.
fn lit(value: f32) -> String {
    format!("0f{:08X}", value.to_bits())
}

/// CUDA's reduction of an angle by `pi / 2` (three parts, exact by `fma` for `|x|` up to 105,615).
/// By their bits: `2 / pi`, then `pi / 2` split in three (`-1.570_796`, `-3.139_164_7e-7`, `-5.390_302_5e-15`), whose
/// first part is not `FRAC_PI_2`.
const REDUCE: [f32; 4] = [
    std::f32::consts::FRAC_2_PI,
    f32::from_bits(0xbfc9_0fd8),
    f32::from_bits(0xb4a8_885a),
    f32::from_bits(0xa7c2_34c4),
];
/// `sin(r) = r + r^3 p(r^2)` on `[-pi / 4, pi / 4]`, `p`'s coefficients from the highest.
const SIN_POLY: [f32; 4] = [
    2.865_679_6e-6,
    -1.985_599_2e-4,
    8.333_386e-3,
    -1.666_666_7e-1,
];
/// `cos(r) = 1 + r^2 q(r^2)`, `q`'s coefficients from the highest.
const COS_POLY: [f32; 4] = [2.446_770_7e-5, -1.388_773e-3, 4.166_665_7e-2, -0.5];
/// Snake's guard against a zero `alpha`.
const SNAKE_EPS: f32 = 1e-9;

/// Emits `sin(x)^2`: the angle reduced by `pi / 2` (`REDUCE`), the quadrant's sine or cosine by its polynomial, squared
/// (the sign falls away). Returns its register.
fn emit_sin_squared(k: &mut KernelBuilder, x: Reg) -> Reg {
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (q, r, s, p, c, out) = (f(k), f(k), f(k), f(k), f(k), f(k));
    let (qi, odd) = (k.reg(RegClass::B32), k.reg(RegClass::Pred));
    k.line(format!("mul.rn.f32 {q}, {x}, {};", lit(REDUCE[0])));
    k.line(format!("cvt.rni.f32.f32 {q}, {q};"));
    k.line(format!("fma.rn.f32 {r}, {q}, {}, {x};", lit(REDUCE[1])));
    k.line(format!("fma.rn.f32 {r}, {q}, {}, {r};", lit(REDUCE[2])));
    k.line(format!("fma.rn.f32 {r}, {q}, {}, {r};", lit(REDUCE[3])));
    k.line(format!("mul.rn.f32 {s}, {r}, {r};"));
    // sine
    k.line(format!("mov.f32 {p}, {};", lit(SIN_POLY[0])));
    for coefficient in &SIN_POLY[1..] {
        k.line(format!("fma.rn.f32 {p}, {p}, {s}, {};", lit(*coefficient)));
    }
    k.line(format!("mul.rn.f32 {c}, {s}, {r};"));
    k.line(format!("fma.rn.f32 {out}, {p}, {c}, {r};"));
    // cosine, chosen in the odd quadrants
    k.line(format!("mov.f32 {p}, {};", lit(COS_POLY[0])));
    for coefficient in &COS_POLY[1..] {
        k.line(format!("fma.rn.f32 {p}, {p}, {s}, {};", lit(*coefficient)));
    }
    k.line(format!("fma.rn.f32 {c}, {p}, {s}, 0f3F800000;"));
    k.line(format!("cvt.rni.s32.f32 {qi}, {q};"));
    k.line(format!("and.b32 {qi}, {qi}, 1;"));
    k.line(format!("setp.ne.u32 {odd}, {qi}, 0;"));
    k.line(format!("@{odd} mov.f32 {out}, {c};"));
    k.line(format!("mul.rn.f32 {out}, {out}, {out};"));
    out
}

/// `sin(x)^2` as [`emit_sin_squared`] computes it.
#[must_use]
#[cfg(test)]
pub fn sin_squared_reference(x: f32) -> f32 {
    let q = (x * REDUCE[0]).round_ties_even();
    let r = q.mul_add(REDUCE[3], q.mul_add(REDUCE[2], q.mul_add(REDUCE[1], x)));
    let s = r * r;
    let value = if (q as i32) & 1 == 0 {
        let p = SIN_POLY[1..]
            .iter()
            .fold(SIN_POLY[0], |p, c| p.mul_add(s, *c));
        p.mul_add(s * r, r)
    } else {
        let p = COS_POLY[1..]
            .iter()
            .fold(COS_POLY[0], |p, c| p.mul_add(s, *c));
        p.mul_add(s, 1.0)
    };
    value * value
}

/// Emits Snake in place: `x + (1 / (alpha + 1e-9)) sin(alpha x)^2` (`mul.rn`, `add.rn`, `div.rn`).
fn emit_snake(k: &mut KernelBuilder, x: Reg, alpha: Reg) {
    let (ax, inverse) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    k.line(format!("mul.rn.f32 {ax}, {alpha}, {x};"));
    let s = emit_sin_squared(k, ax);
    k.line(format!(
        "add.rn.f32 {inverse}, {alpha}, {};",
        lit(SNAKE_EPS)
    ));
    k.line(format!("div.rn.f32 {inverse}, 0f3F800000, {inverse};"));
    k.line(format!("mul.rn.f32 {s}, {inverse}, {s};"));
    k.line(format!("add.rn.f32 {x}, {x}, {s};"));
}

/// Snake as the kernels compute it.
#[must_use]
#[cfg(test)]
pub fn snake_reference(x: f32, alpha: f32) -> f32 {
    x + (1.0 / (alpha + SNAKE_EPS)) * sin_squared_reference(alpha * x)
}

/// Emits the load of the per-channel `f32` at `table[c]` into a new register.
fn emit_channel(k: &mut KernelBuilder, table: Reg, c: Reg) -> Reg {
    let (addr, v) = (k.reg(RegClass::B64), k.reg(RegClass::F32));
    k.line(format!("mad.wide.u32 {addr}, {c}, 4, {table};"));
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    v
}

/// Emits `(seat, frame, c)` of a flat thread `gid` over `seats × frames × channels`, returning whether it is past
/// them in `past`.
fn emit_split(
    k: &mut KernelBuilder,
    gid: Reg,
    channels: Reg,
    frames: Reg,
    seats: Reg,
) -> (Reg, Reg, Reg, Reg) {
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (seat, frame, c, rest) = (r(k), r(k), r(k), r(k));
    let past = k.reg(RegClass::Pred);
    k.line(format!("mul.lo.u32 {rest}, {channels}, {frames};"));
    k.line(format!("div.u32 {seat}, {gid}, {rest};"));
    k.line(format!("setp.ge.u32 {past}, {seat}, {seats};"));
    k.line(format!("rem.u32 {rest}, {gid}, {rest};"));
    k.line(format!("div.u32 {frame}, {rest}, {channels};"));
    k.line(format!("rem.u32 {c}, {rest}, {channels};"));
    (seat, frame, c, past)
}

/// Emits the load of element `e` of a seat's extended input `[context | x]` (`context` the seat's record at
/// `ctx + seat · record`, `ctx_frames` frames; `x` the seat's `frames` rows), channel `c`, into a new register.
#[allow(clippy::too_many_arguments)]
fn emit_extended(
    k: &mut KernelBuilder,
    (ctx, record, ctx_frames): (Reg, Reg, Reg),
    (x, frames): (Reg, Reg),
    channels: Reg,
    seat: Reg,
    e: Reg,
    c: Reg,
    id: &str,
) -> Reg {
    let (at, p, addr, v) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::Pred),
        k.reg(RegClass::B64),
        k.reg(RegClass::F32),
    );
    k.line(format!("setp.lt.u32 {p}, {e}, {ctx_frames};"));
    k.line(format!("@!{p} bra {id}_x;"));
    k.line(format!("mad.lo.u32 {at}, {e}, {channels}, {c};"));
    k.line(format!("mad.lo.u32 {at}, {seat}, {record}, {at};"));
    k.line(format!("mad.wide.u32 {addr}, {at}, 4, {ctx};"));
    k.line(format!("bra {id}_read;"));
    k.label(&format!("{id}_x")).expect("a fresh label");
    k.line(format!("sub.u32 {at}, {e}, {ctx_frames};"));
    k.line(format!("mad.lo.u32 {at}, {seat}, {frames}, {at};"));
    k.line(format!("mad.lo.u32 {at}, {at}, {channels}, {c};"));
    k.line(format!("mad.wide.u32 {addr}, {at}, 4, {x};"));
    k.label(&format!("{id}_read")).expect("a fresh label");
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    v
}

/// Builds `vox_act`: `out[i] = snake(x[i] · scale[c] + shift[c], alpha[c])` over `n` values of `channels` a row (`scale`
/// 0: neither scale nor shift; `mul.rn`, `add.rn`). Parameters `x`, `out`, `scale`, `shift`, `alpha`, `channels`, `n`.
/// Block `(256, 1, 1)`, grid `(ceil(n / 256))`.
///
/// # Errors
/// Only a builder error.
pub fn vox_act(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vox_act")?;
    k.exact_block([256, 1, 1])?;
    for name in ["x", "out", "scale", "shift", "alpha"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["channels", "n"] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, out, scale, shift, alpha) = (
        k.ld_param("x")?,
        k.ld_param("out")?,
        k.ld_param("scale")?,
        k.ld_param("shift")?,
        k.ld_param("alpha")?,
    );
    let (channels, n) = (k.ld_param("channels")?, k.ld_param("n")?);
    let (gid, c) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    let (p, addr, v) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::B64),
        k.reg(RegClass::F32),
    );
    emit_global_index(&mut k, gid);
    k.line(format!("setp.ge.u32 {p}, {gid}, {n};"));
    k.line(format!("@{p} ret;"));
    k.line(format!("rem.u32 {c}, {gid}, {channels};"));
    k.line(format!("mad.wide.u32 {addr}, {gid}, 4, {x};"));
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    k.line(format!("setp.eq.u64 {p}, {scale}, 0;"));
    k.line(format!("@{p} bra affined;"));
    let a = emit_channel(&mut k, scale, c);
    let b = emit_channel(&mut k, shift, c);
    k.line(format!("mul.rn.f32 {v}, {v}, {a};"));
    k.line(format!("add.rn.f32 {v}, {v}, {b};"));
    k.label("affined")?;
    let al = emit_channel(&mut k, alpha, c);
    emit_snake(&mut k, v, al);
    k.line(format!("mad.wide.u32 {addr}, {gid}, 4, {out};"));
    k.line(format!("st.global.f32 [{addr}], {v};"));
    k.line("ret;");
    k.finish()
}

/// Builds `vox_im2col`: a dense convolution's input rows, `out[t][i · kernel + tap] = snake(x[t · stride + tap - pad][i],
/// alpha[i])` (`alpha` 0: no Snake), zero where the frame lies before the first (the zero left padding) or past the
/// last, and zero in the columns from `inputs · kernel` to `width` (the product's multiple of 32). `x` is `[frames_in]
/// [inputs]`, `out` `[frames_out][width]`. Parameters `x`, `out`, `alpha`, `inputs`, `kernel`, `stride`, `pad`,
/// `frames_in`, `frames_out`, `width`. Block `(256, 1, 1)`, grid `(ceil(frames_out · width / 256))`.
///
/// # Errors
/// Only a builder error.
pub fn vox_im2col(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vox_im2col")?;
    k.exact_block([256, 1, 1])?;
    for name in ["x", "out", "alpha"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in [
        "inputs",
        "kernel",
        "stride",
        "pad",
        "frames_in",
        "frames_out",
        "width",
    ] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, out, alpha) = (k.ld_param("x")?, k.ld_param("out")?, k.ld_param("alpha")?);
    let (inputs, kernel, stride, pad) = (
        k.ld_param("inputs")?,
        k.ld_param("kernel")?,
        k.ld_param("stride")?,
        k.ld_param("pad")?,
    );
    let (frames_in, frames_out, width) = (
        k.ld_param("frames_in")?,
        k.ld_param("frames_out")?,
        k.ld_param("width")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (gid, total, t, col, i, tap, f) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (p, addr, v) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::B64),
        k.reg(RegClass::F32),
    );
    emit_global_index(&mut k, gid);
    k.line(format!("mul.lo.u32 {total}, {frames_out}, {width};"));
    k.line(format!("setp.ge.u32 {p}, {gid}, {total};"));
    k.line(format!("@{p} ret;"));
    k.line(format!("div.u32 {t}, {gid}, {width};"));
    k.line(format!("rem.u32 {col}, {gid}, {width};"));
    k.line(format!("mov.f32 {v}, 0f00000000;"));
    k.line(format!("mul.lo.u32 {total}, {inputs}, {kernel};"));
    k.line(format!("setp.ge.u32 {p}, {col}, {total};"));
    k.line(format!("@{p} bra store;"));
    k.line(format!("div.u32 {i}, {col}, {kernel};"));
    k.line(format!("rem.u32 {tap}, {col}, {kernel};"));
    k.line(format!("mad.lo.u32 {f}, {t}, {stride}, {tap};"));
    k.line(format!("setp.lt.u32 {p}, {f}, {pad};"));
    k.line(format!("@{p} bra store;"));
    k.line(format!("sub.u32 {f}, {f}, {pad};"));
    k.line(format!("setp.ge.u32 {p}, {f}, {frames_in};"));
    k.line(format!("@{p} bra store;"));
    k.line(format!("mad.lo.u32 {f}, {f}, {inputs}, {i};"));
    k.line(format!("mad.wide.u32 {addr}, {f}, 4, {x};"));
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    k.line(format!("setp.eq.u64 {p}, {alpha}, 0;"));
    k.line(format!("@{p} bra store;"));
    let al = emit_channel(&mut k, alpha, i);
    emit_snake(&mut k, v, al);
    k.label("store")?;
    k.line(format!("mad.wide.u32 {addr}, {gid}, 4, {out};"));
    k.line(format!("st.global.f32 [{addr}], {v};"));
    k.line("ret;");
    k.finish()
}

/// Builds `vox_depthwise`: each seat's per-channel causal convolution of kernel 7 and dilation `dilation` over
/// `[context | x]`: `out[seat][t][c] = bias[c] + Σ_tap w[c][tap] ext[t + tap · dilation][c]` (taps ascending, `mul.rn`
/// then `add.rn`, the bias last), then Snake by `alpha_out` (0: none). `x` and `out` are `[seat][frames][channels]`, the
/// context the seat's `ctx_frames` frames at `ctx + seat · record` floats. Parameters `x`, `ctx`, `out`, `weight`,
/// `bias`, `alpha_out`, `channels`, `frames`, `ctx_frames`, `dilation`, `seats`, `record`. Block `(256, 1, 1)`, grid
/// `(ceil(seats · frames · channels / 256))`.
///
/// # Errors
/// Only a builder error.
pub fn vox_depthwise(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vox_depthwise")?;
    k.exact_block([256, 1, 1])?;
    for name in ["x", "ctx", "out", "weight", "bias", "alpha_out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in [
        "channels",
        "frames",
        "ctx_frames",
        "dilation",
        "seats",
        "record",
    ] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, ctx, out, weight, bias, alpha) = (
        k.ld_param("x")?,
        k.ld_param("ctx")?,
        k.ld_param("out")?,
        k.ld_param("weight")?,
        k.ld_param("bias")?,
        k.ld_param("alpha_out")?,
    );
    let (channels, frames, ctx_frames, dilation, seats, record) = (
        k.ld_param("channels")?,
        k.ld_param("frames")?,
        k.ld_param("ctx_frames")?,
        k.ld_param("dilation")?,
        k.ld_param("seats")?,
        k.ld_param("record")?,
    );
    let gid = k.reg(RegClass::B32);
    emit_global_index(&mut k, gid);
    let (seat, frame, c, past) = emit_split(&mut k, gid, channels, frames, seats);
    k.line(format!("@{past} ret;"));
    let (sum, w, prod) = (
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
    );
    let (e, wat) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    let addr = k.reg(RegClass::B64);
    k.line(format!("mov.f32 {sum}, 0f00000000;"));
    for tap in 0..7u32 {
        k.line(format!("mad.lo.u32 {e}, {dilation}, {tap}, {frame};"));
        let v = emit_extended(
            &mut k,
            (ctx, record, ctx_frames),
            (x, frames),
            channels,
            seat,
            e,
            c,
            &format!("tap{tap}"),
        );
        k.line(format!("mad.lo.u32 {wat}, {c}, 7, {tap};"));
        k.line(format!("mad.wide.u32 {addr}, {wat}, 4, {weight};"));
        k.line(format!("ld.global.f32 {w}, [{addr}];"));
        k.line(format!("mul.rn.f32 {prod}, {w}, {v};"));
        k.line(format!("add.rn.f32 {sum}, {sum}, {prod};"));
    }
    let b = emit_channel(&mut k, bias, c);
    k.line(format!("add.rn.f32 {sum}, {sum}, {b};"));
    let p = k.reg(RegClass::Pred);
    k.line(format!("setp.eq.u64 {p}, {alpha}, 0;"));
    k.line(format!("@{p} bra stored;"));
    let al = emit_channel(&mut k, alpha, c);
    emit_snake(&mut k, sum, al);
    k.label("stored")?;
    k.line(format!("mad.lo.u32 {e}, {seat}, {frames}, {frame};"));
    k.line(format!("mad.lo.u32 {e}, {e}, {channels}, {c};"));
    k.line(format!("mad.wide.u32 {addr}, {e}, 4, {out};"));
    k.line(format!("st.global.f32 [{addr}], {sum};"));
    k.line("ret;");
    k.finish()
}

/// Builds `vox_keep`: each seat's next context, the last `ctx_frames` frames of `[context | x]`, into `tmp`
/// (`[seat][ctx_frames][channels]`; [`vox_put`] then writes it over the context, since the frames it keeps may be the
/// context's own). A frame taken from `x` is Snake by `alpha` first (0: as it lies), so the context of a unit that
/// [`vox_unit`] ran is the Snake of its input, as [`vox_act`] wrote it. Parameters `x`, `ctx`, `tmp`, `alpha`,
/// `channels`, `frames`, `ctx_frames`, `seats`, `record`. Block `(256, 1, 1)`, grid
/// `(ceil(seats · ctx_frames · channels / 256))`.
///
/// # Errors
/// Only a builder error.
pub fn vox_keep(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vox_keep")?;
    k.exact_block([256, 1, 1])?;
    for name in ["x", "ctx", "tmp", "alpha"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["channels", "frames", "ctx_frames", "seats", "record"] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, ctx, tmp, alpha) = (
        k.ld_param("x")?,
        k.ld_param("ctx")?,
        k.ld_param("tmp")?,
        k.ld_param("alpha")?,
    );
    let (channels, frames, ctx_frames, seats, record) = (
        k.ld_param("channels")?,
        k.ld_param("frames")?,
        k.ld_param("ctx_frames")?,
        k.ld_param("seats")?,
        k.ld_param("record")?,
    );
    let gid = k.reg(RegClass::B32);
    emit_global_index(&mut k, gid);
    let (seat, j, c, past) = emit_split(&mut k, gid, channels, ctx_frames, seats);
    k.line(format!("@{past} ret;"));
    let e = k.reg(RegClass::B32);
    k.line(format!("add.u32 {e}, {j}, {frames};"));
    let v = emit_extended(
        &mut k,
        (ctx, record, ctx_frames),
        (x, frames),
        channels,
        seat,
        e,
        c,
        "kept",
    );
    // a frame of `x`, Snake by `alpha` where one is named
    let raw = k.reg(RegClass::Pred);
    k.line(format!("setp.lt.u32 {raw}, {e}, {ctx_frames};"));
    k.line(format!("@{raw} bra kept_store;"));
    k.line(format!("setp.eq.u64 {raw}, {alpha}, 0;"));
    k.line(format!("@{raw} bra kept_store;"));
    let al = emit_channel(&mut k, alpha, c);
    emit_snake(&mut k, v, al);
    k.label("kept_store")?;
    let addr = k.reg(RegClass::B64);
    k.line(format!("mad.wide.u32 {addr}, {gid}, 4, {tmp};"));
    k.line(format!("st.global.f32 [{addr}], {v};"));
    k.line("ret;");
    k.finish()
}

/// Builds `vox_put`: `ctx[seat · record + i] = tmp[seat · n + i]` for `i < n`. Parameters `tmp`, `ctx`, `n`, `seats`,
/// `record`. Block `(256, 1, 1)`, grid `(ceil(seats · n / 256))`.
///
/// # Errors
/// Only a builder error.
pub fn vox_put(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vox_put")?;
    k.exact_block([256, 1, 1])?;
    for name in ["tmp", "ctx"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["n", "seats", "record"] {
        k.param(name, ArgKind::U32)?;
    }
    let (tmp, ctx) = (k.ld_param("tmp")?, k.ld_param("ctx")?);
    let (n, seats, record) = (
        k.ld_param("n")?,
        k.ld_param("seats")?,
        k.ld_param("record")?,
    );
    let (gid, seat, i, at) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    let (p, addr, v) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::B64),
        k.reg(RegClass::F32),
    );
    emit_global_index(&mut k, gid);
    k.line(format!("div.u32 {seat}, {gid}, {n};"));
    k.line(format!("setp.ge.u32 {p}, {seat}, {seats};"));
    k.line(format!("@{p} ret;"));
    k.line(format!("rem.u32 {i}, {gid}, {n};"));
    k.line(format!("mad.wide.u32 {addr}, {gid}, 4, {tmp};"));
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    k.line(format!("mad.lo.u32 {at}, {seat}, {record}, {i};"));
    k.line(format!("mad.wide.u32 {addr}, {at}, 4, {ctx};"));
    k.line(format!("st.global.f32 [{addr}], {v};"));
    k.line("ret;");
    k.finish()
}

/// The deepest dilation [`vox_unit`] takes (VoxCPM2's decoder units dilate by 1, 3 and 9).
pub const UNIT_MOST_DILATION: u32 = 9;
/// The channel counts [`vox_unit`] is built for: the decoder's units below [`TILED_FROM_K`].
pub const UNIT_CHANNELS: [u32; 4] = [32, 64, 128, 256];
/// Threads of a [`vox_unit`] block.
const UNIT_THREADS: u32 = 256;
/// The outputs a [`vox_unit`] block answers: its tile's frames by its channels.
const UNIT_OUTPUTS: u32 = 4096;

/// The frames a block of [`vox_unit`] of `channels` channels answers.
#[must_use]
pub const fn unit_tile_frames(channels: u32) -> u32 {
    UNIT_OUTPUTS / channels
}

/// The fewest blocks of [`vox_unit`] a multiprocessor is given before its tile shrinks: a one-seat round's 60 blocks of
/// the whole tile left the GB10's 48 multiprocessors half idle and the client 1 % slower than the four launches.
pub const UNIT_LEAST_BLOCKS_AN_SM: u32 = 4;

/// The channels of [`vox_unit`]'s input a block stages in shared memory at once.
const UNIT_CHUNK: u32 = 64;

/// The shared floats of a [`vox_unit`] block: the depthwise outputs `[tile frames][channels]`, then the Snake of its
/// input over the tile and the `6 · dilation` frames of causal context in front of it, [`UNIT_CHUNK`] channels at a time,
/// `[tile frames + span][chunk]`: at most 47 KB, so two blocks share a multiprocessor at every dilation (the whole
/// width at once, 51 to 88 KB from dilation 3, held one, and its 256 channels ran 1.7 times slower there).
const fn unit_shared_floats(channels: u32, frames: u32, span: u32) -> u32 {
    let chunk = if channels < UNIT_CHUNK {
        channels
    } else {
        UNIT_CHUNK
    };
    frames * channels + (frames + span) * chunk
}

/// The launch of [`vox_unit`] of `channels` channels over `seats` seats of `frames` frames at `dilation` on a card of
/// `multiprocessors`, and its tile: [`unit_tile_frames`] frames, halved down to 8 while the grid would give a
/// multiprocessor fewer than [`UNIT_LEAST_BLOCKS_AN_SM`] blocks. The tile moves no bit (a block's outputs are each
/// their own); [`unit_launch_tiled`] launches any tile.
#[must_use]
pub fn unit_launch(
    channels: u32,
    frames: u32,
    dilation: u32,
    seats: u32,
    multiprocessors: u32,
) -> Option<(LaunchConfig, u32)> {
    let mut tile = unit_tile_frames(channels);
    while tile > TOKENS_PER_WARP
        && frames.div_ceil(tile).saturating_mul(seats)
            < UNIT_LEAST_BLOCKS_AN_SM.saturating_mul(multiprocessors)
    {
        tile /= 2;
    }
    unit_launch_tiled(channels, frames, dilation, seats, tile).map(|config| (config, tile))
}

/// The launch of [`vox_unit`] over tiles of `tile` frames: a block a seat's tile, the shared memory the tile and the
/// dilation's span need. `None` for a channel count it is not built for, a dilation past [`UNIT_MOST_DILATION`], a tile
/// that is not a power of two from 8 to [`unit_tile_frames`], or nothing to answer.
#[must_use]
pub fn unit_launch_tiled(
    channels: u32,
    frames: u32,
    dilation: u32,
    seats: u32,
    tile: u32,
) -> Option<LaunchConfig> {
    (UNIT_CHANNELS.contains(&channels)
        && (1..=UNIT_MOST_DILATION).contains(&dilation)
        && tile.is_power_of_two()
        && (TOKENS_PER_WARP..=unit_tile_frames(channels)).contains(&tile)
        && frames > 0
        && seats > 0)
        .then(|| LaunchConfig {
            grid: [frames.div_ceil(tile), seats, 1],
            block: [UNIT_THREADS, 1, 1],
            dynamic_shared_bytes: unit_shared_floats(channels, tile, 6 * dilation) * 4,
        })
}

/// Builds `vox_unit_<channels>`: one decoder residual unit of every seat in one launch, each output the bits of the
/// four launches it stands for ([`vox_act`] with no scale, [`vox_depthwise`] with its Snake, [`vox_keep`] and
/// [`vox_rows`] with the residual):
///
/// - `a = snake(x, alpha_in)` over the block's tile and the `6 · dilation` frames in front of it, read from the seat's
///   context where they lie before the window (the context holds `a` itself), into shared memory;
/// - `b[t][c] = snake(bias[c] + Σ_tap w[c][tap] a[t + tap · dilation][c], alpha_mid)`, taps ascending, `mul.rn` then
///   `add.rn`, as [`vox_depthwise`];
/// - `out[t][n] = x[t][n] + (Σ b[t] · mix[n] + mix_bias[n])` by [`vox_rows`]' own warp, `b` read from shared memory:
///   8 rows by 8 tokens a warp, lane `l`'s chain of `fma.rn` over the elements `128 s + 4 l .. + 3` from `+0`, the same
///   reduce-scatter ([`emit_reduce_store`]), the bias added, then the residual. (A thread an output, its 32 chains in
///   turn, read a 16-byte `b` and weight piece for every four products: shared-memory bound, slower than the four
///   launches.)
///
/// `out` must not be `x`: a block reads frames of `x` in front of its tile that another block writes. The context is
/// read and left as it was; [`vox_keep`] with `alpha_in` then moves it on. Parameters `x`, `ctx`, `out`, `dw` (`[c][7]`),
/// `dw_bias`, `alpha_in`, `alpha_mid`, `mix` (`[n][c]`), `mix_bias` (0: none), `frames`, `dilation`, `record`, `tile`
/// (the frames a block answers, [`unit_launch`]'s). Launch: [`unit_launch`].
///
/// # Errors
/// Only a builder error.
///
/// # Panics
/// A channel count not in [`UNIT_CHANNELS`].
#[allow(clippy::too_many_lines)]
pub fn vox_unit(target: Target, channels: u32) -> Result<PtxKernel, EmitError> {
    assert!(
        UNIT_CHANNELS.contains(&channels),
        "a unit of {channels} channels"
    );
    let c_all = channels;
    let most_tile = unit_tile_frames(c_all);
    let b_row = c_all;
    let chunk = c_all.min(UNIT_CHUNK);
    let ch_bits = chunk.trailing_zeros();
    let mut k = KernelBuilder::new(target, &format!("vox_unit_{c_all}"))?;
    k.exact_block([UNIT_THREADS, 1, 1])?;
    // two blocks a multiprocessor where the dilation's shared memory lets them: at most 128 registers a thread
    k.min_ctas(2);
    k.shared(
        0,
        unit_shared_floats(c_all, most_tile, 6 * UNIT_MOST_DILATION) * 4,
    );
    for name in [
        "x",
        "ctx",
        "out",
        "dw",
        "dw_bias",
        "alpha_in",
        "alpha_mid",
        "mix",
        "mix_bias",
    ] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["frames", "dilation", "record", "tile"] {
        k.param(name, ArgKind::U32)?;
    }
    let tile = k.ld_param("tile")?;
    let (x, ctx, out, dw, dw_bias) = (
        k.ld_param("x")?,
        k.ld_param("ctx")?,
        k.ld_param("out")?,
        k.ld_param("dw")?,
        k.ld_param("dw_bias")?,
    );
    let (alpha_in, alpha_mid, mix, mix_bias) = (
        k.ld_param("alpha_in")?,
        k.ld_param("alpha_mid")?,
        k.ld_param("mix")?,
        k.ld_param("mix_bias")?,
    );
    let (frames, dilation, record) = (
        k.ld_param("frames")?,
        k.ld_param("dilation")?,
        k.ld_param("record")?,
    );
    let b32 = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (tid, seat, t0, span, valid, rows, total, idx) = (
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
    );
    let (r, c, e, at, sa, sb, tmp) = (
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
    );
    let p = k.reg(RegClass::Pred);
    let (addr, v) = (k.reg(RegClass::B64), k.reg(RegClass::F32));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {t0}, %ctaid.x;"));
    k.line(format!("mul.lo.u32 {t0}, {t0}, {tile};"));
    k.line(format!("mov.u32 {seat}, %ctaid.y;"));
    k.line(format!("mul.lo.u32 {span}, {dilation}, 6;"));
    // the tile's frames that lie inside the window, and the rows of `a` they read
    k.line(format!("sub.u32 {valid}, {frames}, {t0};"));
    k.line(format!("min.u32 {valid}, {valid}, {tile};"));
    k.line(format!("add.u32 {rows}, {valid}, {span};"));
    k.line(format!("mov.u32 {sb}, smem;"));
    k.line(format!("mad.lo.u32 {sa}, {tile}, {}, {sb};", b_row * 4));

    // the chunks of channels in turn: `a` of the chunk's channels, row `r` the seat's extended frame `t0 + r` of
    // `[context | x]` (the context's as it lies, `x`'s by Snake), then `b` of those channels
    let (c0, cc) = (b32(&mut k), b32(&mut k));
    k.line(format!("mov.u32 {c0}, 0;"));
    k.label("chunk_next")?;
    k.line(format!("shl.b32 {total}, {rows}, {ch_bits};"));
    k.line(format!("mov.u32 {idx}, {tid};"));
    k.label("snake_next")?;
    k.line(format!("setp.ge.u32 {p}, {idx}, {total};"));
    k.line(format!("@{p} bra snake_done;"));
    k.line(format!("shr.u32 {r}, {idx}, {ch_bits};"));
    k.line(format!("and.b32 {c}, {idx}, {};", chunk - 1));
    k.line(format!("add.u32 {c}, {c}, {c0};"));
    k.line(format!("add.u32 {e}, {t0}, {r};"));
    k.line(format!("setp.lt.u32 {p}, {e}, {span};"));
    k.line(format!("@!{p} bra snake_x;"));
    k.line(format!("mad.lo.u32 {at}, {e}, {c_all}, {c};"));
    k.line(format!("mad.lo.u32 {at}, {seat}, {record}, {at};"));
    k.line(format!("mad.wide.u32 {addr}, {at}, 4, {ctx};"));
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    k.line("bra snake_put;");
    k.label("snake_x")?;
    k.line(format!("sub.u32 {at}, {e}, {span};"));
    k.line(format!("mad.lo.u32 {at}, {seat}, {frames}, {at};"));
    k.line(format!("mad.lo.u32 {at}, {at}, {c_all}, {c};"));
    k.line(format!("mad.wide.u32 {addr}, {at}, 4, {x};"));
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    let al = emit_channel(&mut k, alpha_in, c);
    emit_snake(&mut k, v, al);
    k.label("snake_put")?;
    k.line(format!("mad.lo.u32 {at}, {idx}, 4, {sa};"));
    k.line(format!("st.shared.f32 [{at}], {v};"));
    k.line(format!("add.u32 {idx}, {idx}, {UNIT_THREADS};"));
    k.line("bra snake_next;");
    k.label("snake_done")?;
    k.line("bar.sync 0;");

    // `b`: the depthwise convolution of the tile's frames, then its Snake
    let (sum, w, prod) = (
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
    );
    k.line(format!("shl.b32 {total}, {valid}, {ch_bits};"));
    k.line(format!("mov.u32 {idx}, {tid};"));
    k.label("conv_next")?;
    k.line(format!("setp.ge.u32 {p}, {idx}, {total};"));
    k.line(format!("@{p} bra conv_done;"));
    k.line(format!("shr.u32 {r}, {idx}, {ch_bits};"));
    k.line(format!("and.b32 {cc}, {idx}, {};", chunk - 1));
    k.line(format!("add.u32 {c}, {cc}, {c0};"));
    k.line(format!("mov.f32 {sum}, 0f00000000;"));
    for tap in 0..7u32 {
        k.line(format!("mad.lo.u32 {e}, {dilation}, {tap}, {r};"));
        k.line(format!("mad.lo.u32 {at}, {e}, {chunk}, {cc};"));
        k.line(format!("mad.lo.u32 {at}, {at}, 4, {sa};"));
        k.line(format!("ld.shared.f32 {v}, [{at}];"));
        k.line(format!("mad.lo.u32 {tmp}, {c}, 7, {tap};"));
        k.line(format!("mad.wide.u32 {addr}, {tmp}, 4, {dw};"));
        k.line(format!("ld.global.nc.f32 {w}, [{addr}];"));
        k.line(format!("mul.rn.f32 {prod}, {w}, {v};"));
        k.line(format!("add.rn.f32 {sum}, {sum}, {prod};"));
    }
    let bias = emit_channel(&mut k, dw_bias, c);
    k.line(format!("add.rn.f32 {sum}, {sum}, {bias};"));
    let al = emit_channel(&mut k, alpha_mid, c);
    emit_snake(&mut k, sum, al);
    k.line(format!("mad.lo.u32 {at}, {r}, {b_row}, {c};"));
    k.line(format!("mad.lo.u32 {at}, {at}, 4, {sb};"));
    k.line(format!("st.shared.f32 [{at}], {sum};"));
    k.line(format!("add.u32 {idx}, {idx}, {UNIT_THREADS};"));
    k.line("bra conv_next;");
    k.label("conv_done")?;
    // the chunk's `a` is read whole before the next chunk's overwrites it, and `b` whole before the mix
    k.line("bar.sync 0;");
    k.line(format!("add.u32 {c0}, {c0}, {chunk};"));
    k.line(format!("setp.lt.u32 {p}, {c0}, {c_all};"));
    k.line(format!("@{p} bra chunk_next;"));

    // the mix by [`vox_rows`]' warp: warp `w` answers the 8-row by 8-token tiles `w + 8 i` of the block's outputs (the
    // row groups fastest), its lanes over the elements (lane `l` the elements `128 s + 4 l .. + 3`, `fma.rn` ascending
    // from `+0`), `b` read from shared memory, and the same reduce-scatter folds the lanes and adds the bias, then the
    // residual `x`
    const R: usize = ROWS_PER_WARP as usize;
    const T: usize = TOKENS_PER_WARP as usize;
    let row_groups = c_all / ROWS_PER_WARP;
    let warps = UNIT_THREADS / 32;
    let (lane, warp, j, row0, tok0, local0, first, end, width, last, off) = (
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
        b32(&mut k),
    );
    let (skip, idle) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    // the seat's tile in `out` and `x`: tokens `first ..` (`end` its bound), rows `width` floats apart
    k.line(format!("mad.lo.u32 {first}, {seat}, {frames}, {t0};"));
    k.line(format!("add.u32 {end}, {first}, {valid};"));
    k.line(format!("mov.u32 {width}, {c_all};"));
    k.line(format!("sub.u32 {last}, {valid}, 1;"));
    k.line(format!("shl.b32 {off}, {lane}, 4;"));
    let xrow = regs(&mut k, RegClass::B32, T);
    let wrow = regs(&mut k, RegClass::B64, R);
    let acc = regs(&mut k, RegClass::F32, R * T);
    let xs = regs(&mut k, RegClass::F32, 4);
    let ws = regs(&mut k, RegClass::F32, 4 * R);
    let lane_e = b32(&mut k);
    k.line(format!("shl.b32 {lane_e}, {lane}, 2;"));
    // the block's 8-row by 8-token tiles
    let tiles = b32(&mut k);
    k.line(format!(
        "shr.u32 {tiles}, {tile}, {};",
        TOKENS_PER_WARP.trailing_zeros()
    ));
    k.line(format!("mul.lo.u32 {tiles}, {tiles}, {row_groups};"));
    k.line(format!("mov.u32 {j}, {warp};"));
    k.label("mix_tile")?;
    k.line(format!("setp.ge.u32 {skip}, {j}, {tiles};"));
    k.line(format!("@{skip} bra mix_end;"));
    k.line(format!("and.b32 {row0}, {j}, {};", row_groups - 1));
    k.line(format!("mul.lo.u32 {row0}, {row0}, {R};"));
    k.line(format!(
        "shr.u32 {local0}, {j}, {};",
        row_groups.trailing_zeros()
    ));
    k.line(format!("mul.lo.u32 {local0}, {local0}, {T};"));
    // a tile past the window's frames answers nothing (the whole warp skips it)
    k.line(format!("setp.ge.u32 {skip}, {local0}, {valid};"));
    k.line(format!("@{skip} bra mix_after;"));
    k.line(format!("add.u32 {tok0}, {first}, {local0};"));
    // token rows of `b`, clamped to the window's last (their sums are never stored)
    for (t, row) in xrow.iter().enumerate() {
        k.line(format!("add.u32 {tmp}, {local0}, {t};"));
        k.line(format!("min.u32 {tmp}, {tmp}, {last};"));
        k.line(format!("mad.lo.u32 {row}, {tmp}, {}, {sb};", b_row * 4));
        k.line(format!("add.u32 {row}, {row}, {off};"));
    }
    for (r, row) in wrow.iter().enumerate() {
        k.line(format!("add.u32 {tmp}, {row0}, {r};"));
        k.line(format!("mul.wide.u32 {row}, {tmp}, {};", c_all * 4));
        k.line(format!("add.u64 {row}, {row}, {mix};"));
        k.line(format!("cvt.u64.u32 {addr}, {off};"));
        k.line(format!("add.u64 {row}, {row}, {addr};"));
    }
    for a in &acc {
        k.line(format!("mov.b32 {a}, 0f00000000;"));
    }
    for s in 0..c_all.div_ceil(128) {
        // a lane past the width adds nothing, as in [`vox_rows`]
        k.line(format!(
            "setp.ge.u32 {idle}, {lane_e}, {};",
            c_all - 128 * s
        ));
        k.line(format!("@{idle} bra mix_step_{s};"));
        // the step's weight pieces once, then a token's piece at a time (each accumulator's chain is the same order: a
        // lane's elements ascending; only the order between accumulators moves, so 4 registers hold the tokens' pieces)
        for (r, row) in wrow.iter().enumerate() {
            k.line(format!(
                "ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{row}+{}];",
                ws[4 * r],
                ws[4 * r + 1],
                ws[4 * r + 2],
                ws[4 * r + 3],
                512 * s
            ));
        }
        for (t, row) in xrow.iter().enumerate() {
            k.line(format!(
                "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{row}+{}];",
                xs[0],
                xs[1],
                xs[2],
                xs[3],
                512 * s
            ));
            for r in 0..R {
                let a = acc[r * T + t];
                for q in 0..4 {
                    k.line(format!(
                        "fma.rn.f32 {a}, {}, {}, {a};",
                        xs[q],
                        ws[4 * r + q]
                    ));
                }
            }
        }
        k.label(&format!("mix_step_{s}"))?;
    }
    emit_reduce_store(
        &mut k,
        &acc,
        T,
        (lane, row0, tok0),
        (width, end, width),
        (mix_bias, x, out),
    )?;
    k.label("mix_after")?;
    k.line(format!("add.u32 {j}, {j}, {warps};"));
    k.line("bra mix_tile;");
    k.label("mix_end")?;
    k.line("ret;");
    k.finish()
}

/// Builds `vox_up_rows`: the transposed convolution's rows `[y[t] | y[t - 1]]` of each seat (`y[-1]` the seat's one
/// context frame), `rows` `[seat][frames][2 channels]`. Parameters `y`, `ctx`, `rows`, `channels`, `frames`, `seats`,
/// `record`. Block `(256, 1, 1)`, grid `(ceil(seats · frames · 2 channels / 256))`.
///
/// # Errors
/// Only a builder error.
pub fn vox_up_rows(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vox_up_rows")?;
    k.exact_block([256, 1, 1])?;
    for name in ["y", "ctx", "rows"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["channels", "frames", "seats", "record"] {
        k.param(name, ArgKind::U32)?;
    }
    let (y, ctx, rows) = (k.ld_param("y")?, k.ld_param("ctx")?, k.ld_param("rows")?);
    let (channels, frames, seats, record) = (
        k.ld_param("channels")?,
        k.ld_param("frames")?,
        k.ld_param("seats")?,
        k.ld_param("record")?,
    );
    let (gid, wide, e) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    let one = k.reg(RegClass::B32);
    emit_global_index(&mut k, gid);
    k.line(format!("shl.b32 {wide}, {channels}, 1;"));
    let (seat, frame, i, past) = emit_split(&mut k, gid, wide, frames, seats);
    k.line(format!("@{past} ret;"));
    // `y[t]` is element `t + 1` of `[context | y]`, `y[t - 1]` element `t`
    let p = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {one}, 1;"));
    k.line(format!("add.u32 {e}, {frame}, 1;"));
    k.line(format!("setp.ge.u32 {p}, {i}, {channels};"));
    k.line(format!("@{p} sub.u32 {i}, {i}, {channels};"));
    k.line(format!("@{p} mov.u32 {e}, {frame};"));
    let v = emit_extended(
        &mut k,
        (ctx, record, one),
        (y, frames),
        channels,
        seat,
        e,
        i,
        "row",
    );
    let addr = k.reg(RegClass::B64);
    k.line(format!("mad.wide.u32 {addr}, {gid}, 4, {rows};"));
    k.line(format!("st.global.f32 [{addr}], {v};"));
    k.line("ret;");
    k.finish()
}

/// Builds `vox_last`: the decoder's end, one thread a sample: `tanh(bias + Σ_c Σ_tap w[c][tap] ext[t + tap][c])` over
/// `[context | y]` (six context frames; `c` outer, taps inner, ascending, `mul.rn` then `add.rn`), `tanh` as
/// [`emit_tanh`]. `samples` `[seat][frames]`. Parameters `y`, `ctx`, `samples`, `weight`, `bias` (one value), `channels`,
/// `frames`, `seats`, `record`. Block `(256, 1, 1)`, grid `(ceil(seats · frames / 256))`.
///
/// # Errors
/// Only a builder error.
pub fn vox_last(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "vox_last")?;
    k.exact_block([256, 1, 1])?;
    for name in ["y", "ctx", "samples", "weight", "bias"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["channels", "frames", "seats", "record"] {
        k.param(name, ArgKind::U32)?;
    }
    let (y, ctx, samples, weight, bias) = (
        k.ld_param("y")?,
        k.ld_param("ctx")?,
        k.ld_param("samples")?,
        k.ld_param("weight")?,
        k.ld_param("bias")?,
    );
    let (channels, frames, seats, record) = (
        k.ld_param("channels")?,
        k.ld_param("frames")?,
        k.ld_param("seats")?,
        k.ld_param("record")?,
    );
    let (gid, seat, frame, total, c, e, wat, six) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    let (p, addr) = (k.reg(RegClass::Pred), k.reg(RegClass::B64));
    let (sum, w, prod) = (
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
    );
    emit_global_index(&mut k, gid);
    k.line(format!("mul.lo.u32 {total}, {frames}, {seats};"));
    k.line(format!("setp.ge.u32 {p}, {gid}, {total};"));
    k.line(format!("@{p} ret;"));
    k.line(format!("div.u32 {seat}, {gid}, {frames};"));
    k.line(format!("rem.u32 {frame}, {gid}, {frames};"));
    k.line(format!("mov.u32 {six}, 6;"));
    k.line(format!("mov.f32 {sum}, 0f00000000;"));
    k.line(format!("mov.u32 {c}, 0;"));
    k.label("channel")?;
    for tap in 0..7u32 {
        k.line(format!("add.u32 {e}, {frame}, {tap};"));
        let v = emit_extended(
            &mut k,
            (ctx, record, six),
            (y, frames),
            channels,
            seat,
            e,
            c,
            &format!("tap{tap}"),
        );
        k.line(format!("mad.lo.u32 {wat}, {c}, 7, {tap};"));
        k.line(format!("mad.wide.u32 {addr}, {wat}, 4, {weight};"));
        k.line(format!("ld.global.f32 {w}, [{addr}];"));
        k.line(format!("mul.rn.f32 {prod}, {w}, {v};"));
        k.line(format!("add.rn.f32 {sum}, {sum}, {prod};"));
    }
    k.line(format!("add.u32 {c}, {c}, 1;"));
    k.line(format!("setp.lt.u32 {p}, {c}, {channels};"));
    k.line(format!("@{p} bra channel;"));
    k.line(format!("ld.global.f32 {w}, [{bias}];"));
    k.line(format!("add.rn.f32 {sum}, {sum}, {w};"));
    let t = emit_tanh(&mut k, sum);
    k.line(format!("mad.wide.u32 {addr}, {gid}, 4, {samples};"));
    k.line(format!("st.global.f32 [{addr}], {t};"));
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kernel_builds_for_every_target() {
        for target in [Target::Sm86, Target::Sm121a] {
            vox_rows(target).unwrap();
            vox_rope_store(target).unwrap();
            vox_cache_attend(target).unwrap();
            vox_silu_gate(target).unwrap();
            vox_embed_step(target).unwrap();
            vox_add_rms(target).unwrap();
            vox_bias_act(target).unwrap();
            vox_segment_attend(target).unwrap();
            vox_dit_tokens(target).unwrap();
            vox_regroup(target).unwrap();
            vox_move_rows(target).unwrap();
            vox_im2col(target).unwrap();
            vox_cfg_euler(target).unwrap();
            vox_act(target).unwrap();
            vox_depthwise(target).unwrap();
            vox_keep(target).unwrap();
            vox_put(target).unwrap();
            vox_up_rows(target).unwrap();
            vox_last(target).unwrap();
            for channels in UNIT_CHANNELS {
                vox_unit(target, channels).unwrap();
            }
        }
    }

    /// The sine reduction and polynomials answer `sin²` within a few `f32` ulps of the `f64` value over Snake's
    /// arguments, and Snake follows.
    #[test]
    fn the_squared_sine_follows_the_f64_sine() {
        let mut worst = 0.0f64;
        for i in 0..200_000 {
            let x = (i as f32 - 100_000.0) * 1.37e-3;
            let want = (f64::from(x)).sin().powi(2);
            let got = f64::from(sin_squared_reference(x));
            worst = worst.max((got - want).abs());
        }
        assert!(worst < 4e-7, "{worst:e}");
        assert!((snake_reference(0.5, 1.0) - (0.5 + 0.5f32.sin().powi(2))).abs() < 1e-6);
    }

    /// Prints every kernel's text between markers, for `ptxas -v` by hand.
    #[test]
    #[ignore = "prints the kernels' text"]
    fn print_every_kernel() {
        let target = Target::Sm121a;
        let all = vec![
            vox_rope_store(target).unwrap(),
            vox_cache_attend(target).unwrap(),
            vox_silu_gate(target).unwrap(),
            vox_embed_step(target).unwrap(),
            vox_add_rms(target).unwrap(),
            vox_bias_act(target).unwrap(),
            vox_segment_attend(target).unwrap(),
            vox_dit_tokens(target).unwrap(),
            vox_regroup(target).unwrap(),
            vox_move_rows(target).unwrap(),
            vox_im2col(target).unwrap(),
            vox_cfg_euler(target).unwrap(),
            vox_act(target).unwrap(),
            vox_depthwise(target).unwrap(),
            vox_keep(target).unwrap(),
            vox_put(target).unwrap(),
            vox_up_rows(target).unwrap(),
            vox_last(target).unwrap(),
            vox_rows(target).unwrap(),
            vox_rows_tiled(target).unwrap(),
            vox_unit(target, 256).unwrap(),
        ];
        for kernel in all {
            println!("=== {}\n{}", kernel.descriptor.name, kernel.image.text());
        }
    }

    #[test]
    fn the_reference_product_is_the_same_for_one_row_and_many() {
        let (m, k, n) = (5, 256, 3);
        let x: Vec<f32> = (0..m * k)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0)
            .collect();
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i * 13 % 89) as f32 - 44.0) / 9.0)
            .collect();
        let all = rows_reference(&x, m, k, &w, n, None);
        for t in 0..m {
            let one = rows_reference(&x[t * k..(t + 1) * k], 1, k, &w, n, None);
            assert_eq!(one, all[t * n..(t + 1) * n]);
        }
    }
}
