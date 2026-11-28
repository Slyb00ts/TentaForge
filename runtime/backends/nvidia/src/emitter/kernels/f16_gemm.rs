// =============================================================================
// File: f16_gemm.rs
// Description: The product of half-precision weights (a Whisper checkpoint's planes, as stored) with half-precision
//              activations on the matrix unit, `f32` accumulation, an optional bias and GELU on the output: tile-major
//              weights (a 16-row, 16-column step is one 512-byte fragment run), 128 rows by 64 tokens a block, `cp.async`
//              stages of 32 columns (two with three blocks a multiprocessor on a 3090, else three).
// Example: f16_gemm_tiled(Target::Sm121a)?
// =============================================================================

//! **Arithmetic.** `out[token][row] = gelu?(sum_k w[row][k] * x[token][k] + bias[row]?)`: the weights and the
//! activations are exact `f16` values, `mma.m16n8k16.f16` multiplies them exactly and adds in `f32`, the 16-column
//! steps in ascending order into one accumulator, so an output is a function of its row and token alone (not of the
//! tile, `m` or the grid). The bias is added after the sum, then the GELU of [`super::whisper_kernels`].
//!
//! **Layouts.** Weights tile-major ([`f16_tile_major_repack`]): step `(row_tile, k_step)` is 512 bytes at
//! `(row_tile * K / 16 + k_step) * 512`, lane `l = 4g + t` holding at byte `16 l` the four words
//! `(row g, k 2t..2t+1)`, `(row g + 8, k 2t..)`, `(row g, k 2t+8..)`, `(row g + 8, k 2t+8..)`, each an `f16x2` with the
//! lower column low. Activations row-major `f16`, `K` a row. Output `f32`, `[M][N]` (or `f16`, accumulated or in segments: the flags). `K` a multiple of 32, rows padded
//! to a multiple of 16 in the weights (padding rows are zero and are not stored).

use super::whisper_kernels::{emit_gelu, emit_gelu_lockstep};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Weight rows a block covers.
pub const F16W_TILE_ROWS: u32 = 128;
/// Tokens a block covers.
pub const F16W_TILE_TOKENS: u32 = 64;
/// Token tiles a group of blocks walks together (see `q8_gemm_f16`'s grid decode).
const TOKEN_GROUP: u32 = 16;
/// An activation row of a stage: 32 columns of two bytes, padded by 16 against bank conflicts.
const B_ROW_BYTES: u32 = 80;
const A_BYTES: u32 = 8192;
const B_OFF: u32 = A_BYTES;
const STAGE_BYTES: u32 = A_BYTES + F16W_TILE_TOKENS * B_ROW_BYTES;

/// Output flag: add the bias.
pub const FLAG_BIAS: u32 = 1;
/// Output flag: apply the GELU (after the bias).
pub const FLAG_GELU: u32 = 2;
/// Output flag: add the result to the `f32` value already in the output (a residual stream updated in place).
pub const FLAG_ACCUMULATE: u32 = 4;
/// Output flag: store the result rounded to `f16` (the next product's input) instead of `f32`; not with [`FLAG_ACCUMULATE`].
pub const FLAG_HALF_OUT: u32 = 8;

/// What [`emit_output_stage_split`] does with one value: `(k, value, row in bounds, token in bounds, row offset, token)`.
type ValueVisit<'a> = dyn FnMut(&mut KernelBuilder, Reg, Reg, Reg, Reg, Reg) + 'a;

/// The kernel parameters the output stage reads.
#[derive(Clone, Copy)]
struct OutputStage {
    bias: Reg,
    out: Reg,
    n: Reg,
    m: Reg,
    flags: Reg,
    seg_rows: Reg,
    seg_stride: Reg,
}

/// Writes the accumulators of a warp's 16-row tile: `acc[j]` holds the rows `row0 + g` and `row0 + g + 8` of the tokens
/// `token_base + 8 j + {0, 1}` (`row0` and `token_base` already carry the lane's `g` and `2 t`). Each value gets the bias
/// (a plain add: `x + (-0.0)` is exact, so a row without bias carries `-0.0` in a stacked bias vector), the GELU, and
/// the residual of [`FLAG_ACCUMULATE`], then goes out as `f32` or as `f16`. Row `r` of the product lands in segment
/// `r / seg_rows` at `seg * seg_stride + token * seg_rows + r % seg_rows`, so a stacked weight (queries, keys, values) fills
/// three output matrices in one launch; a plain product passes `seg_rows = n`.
fn emit_output_stage(
    k: &mut KernelBuilder,
    o: &OutputStage,
    acc: &[[Reg; 4]],
    row0: Reg,
    token_base: Reg,
) {
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (row1, tok0, tok1, idx, seg, bits) = (r(k), r(k), r(k), r(k), r(k), r(k));
    let (off0, off1) = (r(k), r(k));
    let (okr0, okr1, okt0, okt1, ok, store) = (pr(k), pr(k), pr(k), pr(k), pr(k), pr(k));
    let (use_bias, use_gelu, use_add, use_half, neg) = (pr(k), pr(k), pr(k), pr(k), pr(k));
    let (addr, addr_half) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let (bias0, bias1, scratch, result) = (fr(k), fr(k), fr(k), fr(k));
    let gelu_t = [fr(k), fr(k), fr(k), fr(k)];
    let half = k.reg(RegClass::B16);
    let OutputStage {
        bias,
        out,
        n,
        m,
        flags,
        seg_rows,
        seg_stride,
    } = *o;
    for (predicate, flag) in [
        (use_bias, FLAG_BIAS),
        (use_gelu, FLAG_GELU),
        (use_add, FLAG_ACCUMULATE),
        (use_half, FLAG_HALF_OUT),
    ] {
        k.line(format!("and.b32 {bits}, {flags}, {flag};"));
        k.line(format!("setp.ne.u32 {predicate}, {bits}, 0;"));
    }
    k.line(format!("add.u32 {row1}, {row0}, 8;"));
    k.line(format!("setp.lt.u32 {okr0}, {row0}, {n};"));
    k.line(format!("setp.lt.u32 {okr1}, {row1}, {n};"));
    k.line(format!("mov.b32 {bias0}, 0f00000000;"));
    k.line(format!("mov.b32 {bias1}, 0f00000000;"));
    k.line(format!("and.pred {ok}, {use_bias}, {okr0};"));
    k.line(format!("mad.wide.u32 {addr}, {row0}, 4, {bias};"));
    k.line(format!("@{ok} ld.global.f32 {bias0}, [{addr}];"));
    k.line(format!("and.pred {ok}, {use_bias}, {okr1};"));
    k.line(format!("mad.wide.u32 {addr}, {row1}, 4, {bias};"));
    k.line(format!("@{ok} ld.global.f32 {bias1}, [{addr}];"));
    for (row, off) in [(row0, off0), (row1, off1)] {
        k.line(format!("div.u32 {seg}, {row}, {seg_rows};"));
        k.line(format!("mul.lo.u32 {off}, {seg}, {seg_rows};"));
        k.line(format!("sub.u32 {off}, {row}, {off};"));
        k.line(format!("mad.lo.u32 {off}, {seg}, {seg_stride}, {off};"));
    }
    // the residual values of an accumulating product are all requested before any is combined, so the loads overlap
    let olds: Vec<[Reg; 4]> = acc.iter().map(|_| [fr(k), fr(k), fr(k), fr(k)]).collect();
    for (j, previous) in olds.iter().enumerate() {
        k.line(format!("add.u32 {tok0}, {token_base}, {};", 8 * j));
        k.line(format!("add.u32 {tok1}, {tok0}, 1;"));
        k.line(format!("setp.lt.u32 {okt0}, {tok0}, {m};"));
        k.line(format!("setp.lt.u32 {okt1}, {tok1}, {m};"));
        for (old_value, token, off, okr, okt) in [
            (previous[0], tok0, off0, okr0, okt0),
            (previous[1], tok1, off0, okr0, okt1),
            (previous[2], tok0, off1, okr1, okt0),
            (previous[3], tok1, off1, okr1, okt1),
        ] {
            k.line(format!("and.pred {ok}, {okr}, {okt};"));
            k.line(format!("and.pred {store}, {ok}, {use_add};"));
            k.line(format!("mad.lo.u32 {idx}, {token}, {seg_rows}, {off};"));
            k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
            k.line(format!("@{store} ld.global.f32 {old_value}, [{addr}];"));
        }
    }
    for (j, c) in acc.iter().enumerate() {
        k.line(format!("add.u32 {tok0}, {token_base}, {};", 8 * j));
        k.line(format!("add.u32 {tok1}, {tok0}, 1;"));
        k.line(format!("setp.lt.u32 {okt0}, {tok0}, {m};"));
        k.line(format!("setp.lt.u32 {okt1}, {tok1}, {m};"));
        for (value, token, off, okr, okt, bias_value, old) in [
            (c[0], tok0, off0, okr0, okt0, bias0, olds[j][0]),
            (c[1], tok1, off0, okr0, okt1, bias0, olds[j][1]),
            (c[2], tok0, off1, okr1, okt0, bias1, olds[j][2]),
            (c[3], tok1, off1, okr1, okt1, bias1, olds[j][3]),
        ] {
            k.line(format!("and.pred {ok}, {okr}, {okt};"));
            k.line(format!("add.rn.f32 {scratch}, {value}, {bias_value};"));
            k.line(format!(
                "selp.f32 {scratch}, {scratch}, {value}, {use_bias};"
            ));
            k.line(format!("mov.b32 {result}, {scratch};"));
            emit_gelu(k, scratch, result, gelu_t, neg);
            k.line(format!(
                "selp.f32 {result}, {result}, {scratch}, {use_gelu};"
            ));
            k.line(format!("mad.lo.u32 {idx}, {token}, {seg_rows}, {off};"));
            k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
            k.line(format!("add.rn.f32 {scratch}, {old}, {result};"));
            k.line(format!(
                "selp.f32 {result}, {scratch}, {result}, {use_add};"
            ));
            k.line(format!("mad.wide.u32 {addr_half}, {idx}, 2, {out};"));
            k.line(format!("cvt.rn.f16.f32 {half}, {result};"));
            k.line(format!("and.pred {store}, {ok}, {use_half};"));
            k.line(format!("@{store} st.global.b16 [{addr_half}], {half};"));
            k.line(format!("not.pred {store}, {use_half};"));
            k.line(format!("and.pred {store}, {store}, {ok};"));
            k.line(format!("@{store} st.global.f32 [{addr}], {result};"));
        }
    }
}

/// [`emit_output_stage`] for the several 16-row tiles a thread of [`f16_gemm_wide`] holds: tile `i` is `(row0, acc)`,
/// `acc[j]` holding the rows `row0 + g` and `row0 + g + 8` of the tokens `token_base + 8 j + {0, 1}`. The bias, the GELU,
/// the residual, the half output and the segments are [`emit_output_stage`]'s, value for value.
///
/// The flags are uniform over the launch, so the stage branches on them once: the bias is a predicated add in place and
/// each (GELU or not, output form: `f32`, accumulated, half, accumulated half) has its own body, the GELU of a fragment's
/// four values in lockstep ([`emit_gelu_lockstep`]) right before their stores. A value goes through the same operations
/// in the same order as in [`emit_output_stage`], so the bits are the same.
#[allow(clippy::too_many_lines)]
fn emit_output_stage_split(
    k: &mut KernelBuilder,
    o: &OutputStage,
    tiles: &[(Reg, &[[Reg; 4]])],
    token_base: Reg,
) -> Result<(), EmitError> {
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let OutputStage {
        bias,
        out,
        n,
        m,
        flags,
        seg_rows,
        seg_stride,
    } = *o;
    let (bits, seg, tok0, tok1, idx) = (r(k), r(k), r(k), r(k), r(k));
    let (use_bias, use_gelu, use_add, use_half) = (pr(k), pr(k), pr(k), pr(k));
    let (ok, okt0, okt1) = (pr(k), pr(k), pr(k));
    let addr = k.reg(RegClass::B64);
    // a fragment's four GELUs: temporaries and sign predicates
    let gelu_t: Vec<([Reg; 4], Reg)> = (0..4)
        .map(|_| ([fr(k), fr(k), fr(k), fr(k)], pr(k)))
        .collect();
    let half = k.reg(RegClass::B16);
    for (predicate, flag) in [
        (use_bias, FLAG_BIAS),
        (use_gelu, FLAG_GELU),
        (use_add, FLAG_ACCUMULATE),
        (use_half, FLAG_HALF_OUT),
    ] {
        k.line(format!("and.b32 {bits}, {flags}, {flag};"));
        k.line(format!("setp.ne.u32 {predicate}, {bits}, 0;"));
    }
    // per tile: the two rows' bounds, offsets in their segments and biases; the bias added in place
    struct Rows {
        okr: [Reg; 2],
        off: [Reg; 2],
    }
    let mut rows = Vec::with_capacity(tiles.len());
    for (row0, acc) in tiles {
        let (row1, okr0, okr1, off0, off1) = (r(k), pr(k), pr(k), r(k), r(k));
        let (bias0, bias1) = (fr(k), fr(k));
        k.line(format!("add.u32 {row1}, {row0}, 8;"));
        k.line(format!("setp.lt.u32 {okr0}, {row0}, {n};"));
        k.line(format!("setp.lt.u32 {okr1}, {row1}, {n};"));
        k.line(format!("mov.b32 {bias0}, 0f00000000;"));
        k.line(format!("mov.b32 {bias1}, 0f00000000;"));
        for (row, okr, value) in [(*row0, okr0, bias0), (row1, okr1, bias1)] {
            k.line(format!("and.pred {ok}, {use_bias}, {okr};"));
            k.line(format!("mad.wide.u32 {addr}, {row}, 4, {bias};"));
            k.line(format!("@{ok} ld.global.f32 {value}, [{addr}];"));
        }
        for (row, off) in [(*row0, off0), (row1, off1)] {
            k.line(format!("div.u32 {seg}, {row}, {seg_rows};"));
            k.line(format!("mul.lo.u32 {off}, {seg}, {seg_rows};"));
            k.line(format!("sub.u32 {off}, {row}, {off};"));
            k.line(format!("mad.lo.u32 {off}, {seg}, {seg_stride}, {off};"));
        }
        for c in *acc {
            for (value, bias_value) in [(c[0], bias0), (c[1], bias0), (c[2], bias1), (c[3], bias1)]
            {
                k.line(format!(
                    "@{use_bias} add.rn.f32 {value}, {value}, {bias_value};"
                ));
            }
        }
        rows.push(Rows {
            okr: [okr0, okr1],
            off: [off0, off1],
        });
    }
    // each value of tile `only` (every tile for `None`) with its bounds, offset and token, a fragment's four values
    // through the GELU first when `gelu`: `visit(k, value, okr, okt, off, token)`
    let each =
        |k: &mut KernelBuilder, only: Option<usize>, gelu: bool, visit: &mut ValueVisit<'_>| {
            for (t, ((_, acc), rows)) in tiles.iter().zip(&rows).enumerate() {
                if only.is_some_and(|only| only != t) {
                    continue;
                }
                for (j, c) in acc.iter().enumerate() {
                    if gelu {
                        let values: Vec<_> = c
                            .iter()
                            .zip(&gelu_t)
                            .map(|(value, (t, neg))| (*value, *value, *t, *neg))
                            .collect();
                        emit_gelu_lockstep(k, &values);
                    }
                    k.line(format!("add.u32 {tok0}, {token_base}, {};", 8 * j));
                    k.line(format!("add.u32 {tok1}, {tok0}, 1;"));
                    k.line(format!("setp.lt.u32 {okt0}, {tok0}, {m};"));
                    k.line(format!("setp.lt.u32 {okt1}, {tok1}, {m};"));
                    for (value, token, half_row, okt) in [
                        (c[0], tok0, 0, okt0),
                        (c[1], tok1, 0, okt1),
                        (c[2], tok0, 1, okt0),
                        (c[3], tok1, 1, okt1),
                    ] {
                        visit(k, value, rows.okr[half_row], okt, rows.off[half_row], token);
                    }
                }
            }
        };
    let address = |k: &mut KernelBuilder, okr: Reg, okt: Reg, off: Reg, token: Reg, bytes: u32| {
        k.line(format!("and.pred {ok}, {okr}, {okt};"));
        k.line(format!("mad.lo.u32 {idx}, {token}, {seg_rows}, {off};"));
        k.line(format!("mad.wide.u32 {addr}, {idx}, {bytes}, {out};"));
    };
    // the residual values of an accumulating product: a 16-row tile's are all requested before any is combined, so
    // the loads overlap (a tile at a time keeps their addresses from holding every register)
    let olds: Vec<Reg> = tiles
        .iter()
        .map(|(_, acc)| acc.len() * 4)
        .max()
        .map_or(Vec::new(), |most| (0..most).map(|_| fr(k)).collect());
    // one body a (GELU, output form): a fragment's GELUs right before its stores, so their latency overlaps the stores
    k.line(format!("@{use_gelu} bra OUT_G1;"));
    for gelu in [false, true] {
        let l = |name: &str| format!("OUT_G{}_{name}", u8::from(gelu));
        if gelu {
            k.label("OUT_G1")?;
        }
        k.line(format!("@{use_add} bra {};", l("ADD")));
        k.line(format!("@{use_half} bra {};", l("HALF")));
        each(k, None, gelu, &mut |k, value, okr, okt, off, token| {
            address(k, okr, okt, off, token, 4);
            k.line(format!("@{ok} st.global.f32 [{addr}], {value};"));
        });
        k.line("bra OUT_END;");
        k.label(&l("HALF"))?;
        each(k, None, gelu, &mut |k, value, okr, okt, off, token| {
            address(k, okr, okt, off, token, 2);
            k.line(format!("cvt.rn.f16.f32 {half}, {value};"));
            k.line(format!("@{ok} st.global.b16 [{addr}], {half};"));
        });
        k.line("bra OUT_END;");
        // accumulate with half output is not a form the engines use (the half stores overwrite `f32` values other
        // threads read); it keeps the arithmetic of a stage that evaluates every form
        for (name, bytes, rounded) in [("ADD", 4, false), ("ADD_HALF", 2, true)] {
            k.label(&l(name))?;
            if !rounded {
                k.line(format!("@{use_half} bra {};", l("ADD_HALF")));
            }
            for t in 0..tiles.len() {
                let mut i = 0;
                each(k, Some(t), false, &mut |k, _, okr, okt, off, token| {
                    address(k, okr, okt, off, token, 4);
                    k.line(format!("@{ok} ld.global.f32 {}, [{addr}];", olds[i]));
                    i += 1;
                });
                let mut i = 0;
                each(k, Some(t), gelu, &mut |k, value, okr, okt, off, token| {
                    address(k, okr, okt, off, token, bytes);
                    k.line(format!("add.rn.f32 {value}, {}, {value};", olds[i]));
                    if rounded {
                        k.line(format!("cvt.rn.f16.f32 {half}, {value};"));
                        k.line(format!("@{ok} st.global.b16 [{addr}], {half};"));
                    } else {
                        k.line(format!("@{ok} st.global.f32 [{addr}], {value};"));
                    }
                    i += 1;
                });
            }
            k.line("bra OUT_END;");
        }
    }
    k.label("OUT_END")?;
    Ok(())
}

/// Builds `f16_gemm_tiled`. Parameters `w` (tile-major), `x` (`f16`), `bias` (`f32`, `N`; read only under
/// [`FLAG_BIAS`]), `out`, `k`, `n`, `m`, `flags`, `seg_rows`, `seg_stride` (see `emit_output_stage`; `n` and 0 for a plain
/// product). Block `(256, 1, 1)`, launch [`f16_gemm_launch_config`].
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn f16_gemm_tiled(target: Target) -> Result<PtxKernel, EmitError> {
    f16_gemm_variant(target, 3, 0)
}

/// The shape of [`f16_gemm_variant`] measured fastest on the RTX 3090 (compute capability 8.6): two stages, three blocks a
/// multiprocessor. Other cards, an Ada card that runs the same profile included, keep [`f16_gemm_tiled`].
#[must_use]
pub fn f16_gemm_stages_for(compute_capability: (u32, u32)) -> (u32, u32) {
    if compute_capability == (8, 6) {
        (2, 3)
    } else {
        (3, 0)
    }
}

/// [`f16_gemm_tiled`] with `stages` shared-memory stages of 32 columns (at least 2) and, when `min_ctas` is not zero, a
/// register budget that keeps that many blocks resident on a multiprocessor. Every variant adds each output's 16-column
/// steps in the same ascending order, so the outputs are equal bit for bit.
///
/// # Errors
/// [`EmitError::BadOperand`] for fewer than two stages, or a builder error.
#[allow(clippy::too_many_lines)]
pub fn f16_gemm_variant(
    target: Target,
    stages_n: u32,
    min_ctas: u32,
) -> Result<PtxKernel, EmitError> {
    if stages_n < 2 {
        return Err(EmitError::BadOperand("the product needs two stages"));
    }
    let mut k = KernelBuilder::new(target, "f16_gemm_tiled")?;
    k.exact_block([256, 1, 1])?;
    k.shared(stages_n * STAGE_BYTES, 0);
    if min_ctas > 0 {
        k.min_ctas(min_ctas).max_local_bytes(64);
    }
    for name in ["w", "x", "bias", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m", "flags", "seg_rows", "seg_stride"] {
        k.param(name, ArgKind::U32)?;
    }
    let (w, x, bias, out) = (
        k.ld_param("w")?,
        k.ld_param("x")?,
        k.ld_param("bias")?,
        k.ld_param("out")?,
    );
    let (kk, n, m, flags) = (
        k.ld_param("k")?,
        k.ld_param("n")?,
        k.ld_param("m")?,
        k.ld_param("flags")?,
    );
    let stage = OutputStage {
        bias,
        out,
        n,
        m,
        flags,
        seg_rows: k.ld_param("seg_rows")?,
        seg_stride: k.ld_param("seg_stride")?,
    };
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);

    let empty = pr(&mut k);
    k.line(format!("setp.eq.u32 {empty}, {m}, 0;"));
    k.line(format!("@{empty} ret;"));
    let (chunks, ksteps, tiles_less, m_less, x_row_bytes) =
        (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("shr.u32 {chunks}, {kk}, 5;"));
    k.line(format!("shr.u32 {ksteps}, {kk}, 4;"));
    k.line(format!("setp.eq.u32 {empty}, {chunks}, 0;"));
    k.line(format!("@{empty} ret;"));
    k.line(format!("add.u32 {tiles_less}, {n}, 15;"));
    k.line(format!("shr.u32 {tiles_less}, {tiles_less}, 4;"));
    k.line(format!("sub.u32 {tiles_less}, {tiles_less}, 1;"));
    k.line(format!("sub.u32 {m_less}, {m}, 1;"));
    k.line(format!("shl.b32 {x_row_bytes}, {kk}, 1;"));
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
    k.line(format!("shr.u32 {g}, {lane}, 2;"));
    k.line(format!("and.b32 {t}, {lane}, 3;"));
    // grid decode in groups of token tiles
    {
        let (tx, ry, id, gsz, grp, first, width, rem, rt, tt) = (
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
        k.line(format!("mov.u32 {tx}, %nctaid.x;"));
        k.line(format!("mov.u32 {ry}, %nctaid.y;"));
        k.line(format!("mov.u32 {id}, %ctaid.y;"));
        k.line(format!("mad.lo.u32 {id}, {id}, {tx}, 0;"));
        k.line(format!("mov.u32 {rem}, %ctaid.x;"));
        k.line(format!("add.u32 {id}, {id}, {rem};"));
        k.line(format!("mul.lo.u32 {gsz}, {ry}, {TOKEN_GROUP};"));
        k.line(format!("div.u32 {grp}, {id}, {gsz};"));
        k.line(format!("mul.lo.u32 {first}, {grp}, {TOKEN_GROUP};"));
        k.line(format!("sub.u32 {width}, {tx}, {first};"));
        k.line(format!("min.u32 {width}, {width}, {TOKEN_GROUP};"));
        k.line(format!("mul.lo.u32 {rem}, {grp}, {gsz};"));
        k.line(format!("sub.u32 {rem}, {id}, {rem};"));
        k.line(format!("div.u32 {rt}, {rem}, {width};"));
        k.line(format!("rem.u32 {tt}, {rem}, {width};"));
        k.line(format!("add.u32 {tt}, {tt}, {first};"));
        k.line(format!("mul.lo.u32 {row_base}, {rt}, {F16W_TILE_ROWS};"));
        k.line(format!("mul.lo.u32 {tok_base}, {tt}, {F16W_TILE_TOKENS};"));
    }
    let sbase = r(&mut k);
    k.line(format!("mov.u32 {sbase}, smem;"));

    // ---- the copies of a stage ----
    let tmp = r(&mut k);
    // weights: pieces `tid` and `tid + 256` of the stage's 512: tile `p / 64`, 16-byte run `p % 64` of its 1024 bytes
    let (ga0, ga1, da0, da1) = (rd(&mut k), rd(&mut k), r(&mut k), r(&mut k));
    {
        let (piece, tile, wide) = (r(&mut k), r(&mut k), rd(&mut k));
        let row_bytes = r(&mut k);
        // a row tile's bytes over the whole k: ksteps * 512
        k.line(format!("shl.b32 {row_bytes}, {ksteps}, 9;"));
        for (ga, da, extra) in [(ga0, da0, 0u32), (ga1, da1, 256u32)] {
            k.line(format!("add.u32 {piece}, {tid}, {extra};"));
            k.line(format!("shl.b32 {da}, {piece}, 4;"));
            k.line(format!("shr.u32 {tile}, {piece}, 6;"));
            k.line(format!("shr.u32 {tmp}, {row_base}, 4;"));
            k.line(format!("add.u32 {tile}, {tile}, {tmp};"));
            k.line(format!("min.u32 {tile}, {tile}, {tiles_less};"));
            k.line(format!("mul.wide.u32 {ga}, {tile}, {row_bytes};"));
            k.line(format!("add.u64 {ga}, {ga}, {w};"));
            k.line(format!("and.b32 {tmp}, {piece}, 63;"));
            k.line(format!("mul.wide.u32 {wide}, {tmp}, 16;"));
            k.line(format!("add.u64 {ga}, {ga}, {wide};"));
        }
    }
    // activations: token `tid / 4`, 16-byte part `tid % 4` of a stage's 64 bytes
    let (gb, db) = (rd(&mut k), r(&mut k));
    {
        let (token, part, row, wide) = (r(&mut k), r(&mut k), r(&mut k), rd(&mut k));
        k.line(format!("shr.u32 {token}, {tid}, 2;"));
        k.line(format!("and.b32 {part}, {tid}, 3;"));
        k.line(format!("add.u32 {row}, {tok_base}, {token};"));
        k.line(format!("min.u32 {row}, {row}, {m_less};"));
        k.line(format!("mul.wide.u32 {gb}, {row}, {x_row_bytes};"));
        k.line(format!("add.u64 {gb}, {gb}, {x};"));
        k.line(format!("mul.wide.u32 {wide}, {part}, 16;"));
        k.line(format!("add.u64 {gb}, {gb}, {wide};"));
        k.line(format!("mad.lo.u32 {db}, {token}, {B_ROW_BYTES}, {B_OFF};"));
        k.line(format!("mad.lo.u32 {db}, {part}, 16, {db};"));
    }
    let issue = |k: &mut KernelBuilder, stage: Reg, dst: Reg| {
        for (da, ga) in [(da0, ga0), (da1, ga1)] {
            k.line(format!("add.u32 {dst}, {da}, {stage};"));
            k.line(format!("add.u32 {dst}, {dst}, {sbase};"));
            k.line(format!("cp.async.cg.shared.global [{dst}], [{ga}], 16;"));
            k.line(format!("add.u64 {ga}, {ga}, 1024;"));
        }
        k.line(format!("add.u32 {dst}, {db}, {stage};"));
        k.line(format!("add.u32 {dst}, {dst}, {sbase};"));
        k.line(format!("cp.async.cg.shared.global [{dst}], [{gb}], 16;"));
        k.line(format!("add.u64 {gb}, {gb}, 64;"));
        k.line("cp.async.commit_group;");
    };
    let (stage_reg, dst, more, issued) = (r(&mut k), r(&mut k), pr(&mut k), r(&mut k));
    k.line(format!("mov.u32 {issued}, 0;"));
    for s in 0..stages_n - 1 {
        k.line(format!("setp.lt.u32 {more}, {issued}, {chunks};"));
        k.line(format!("@!{more} bra SKIP{s};"));
        k.line(format!("mov.u32 {stage_reg}, {};", s * STAGE_BYTES));
        issue(&mut k, stage_reg, dst);
        k.line(format!("bra DONE{s};"));
        k.label(&format!("SKIP{s}"))?;
        k.line("cp.async.commit_group;");
        k.label(&format!("DONE{s}"))?;
        k.line(format!("add.u32 {issued}, {issued}, 1;"));
    }

    // ---- accumulators ----
    let acc: Vec<[Reg; 4]> = (0..8)
        .map(|_| [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)])
        .collect();
    for c in &acc {
        for reg in c {
            k.line(format!("mov.b32 {reg}, 0f00000000;"));
        }
    }
    // this thread's addresses inside a stage
    let (fa, flm) = (r(&mut k), r(&mut k));
    k.line(format!("mad.lo.u32 {fa}, {wid}, 1024, {sbase};"));
    k.line(format!("shl.b32 {tmp}, {lane}, 4;"));
    k.line(format!("add.u32 {fa}, {fa}, {tmp};"));
    {
        // `ldmatrix.x4` lane address: matrix `l / 8` is token row `8 * ((l / 16) & 1) + l % 8`, bytes `16 * ((l / 8) & 1)`
        let tmp2 = r(&mut k);
        k.line(format!("shr.u32 {tmp2}, {lane}, 4;"));
        k.line(format!("and.b32 {tmp2}, {tmp2}, 1;"));
        k.line(format!("shl.b32 {tmp2}, {tmp2}, 3;"));
        k.line(format!("and.b32 {tmp}, {lane}, 7;"));
        k.line(format!("add.u32 {tmp}, {tmp}, {tmp2};"));
        k.line(format!("mad.lo.u32 {flm}, {tmp}, {B_ROW_BYTES}, {B_OFF};"));
        k.line(format!("shr.u32 {tmp2}, {lane}, 3;"));
        k.line(format!("and.b32 {tmp2}, {tmp2}, 1;"));
        k.line(format!("shl.b32 {tmp2}, {tmp2}, 4;"));
        k.line(format!("add.u32 {flm}, {flm}, {tmp2};"));
        k.line(format!("add.u32 {flm}, {flm}, {sbase};"));
    }
    let (read_off, write_off, cnt) = (r(&mut k), r(&mut k), r(&mut k));
    let ring = stages_n * STAGE_BYTES;
    k.line(format!("mov.u32 {read_off}, 0;"));
    k.line(format!(
        "mov.u32 {write_off}, {};",
        (stages_n - 1) * STAGE_BYTES
    ));
    k.line(format!("mov.u32 {cnt}, 0;"));
    let (wrap, again) = (pr(&mut k), pr(&mut k));
    let a = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
    let b: Vec<[Reg; 2]> = (0..8).map(|_| [r(&mut k), r(&mut k)]).collect();

    k.label("LOOP")?;
    k.line(format!("cp.async.wait_group {};", stages_n - 2));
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
        k.line(format!("add.u32 {tmp}, {fa}, {read_off};"));
        k.line(format!(
            "ld.shared.v4.u32 {{{},{},{},{}}}, [{tmp}+{}];",
            a[0],
            a[1],
            a[2],
            a[3],
            512 * u
        ));
        k.line(format!("add.u32 {tmp}, {flm}, {read_off};"));
        for jp in 0..4usize {
            k.line(format!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{},{},{},{}}}, [{tmp}+{}];",
                b[2 * jp][0],
                b[2 * jp][1],
                b[2 * jp + 1][0],
                b[2 * jp + 1][1],
                jp as u32 * 16 * B_ROW_BYTES + 32 * u
            ));
        }
        for (j, c) in acc.iter().enumerate() {
            k.mma_f16_m16n8k16_to(*c, a, b[j], *c)?;
        }
    }
    k.line(format!("add.u32 {read_off}, {read_off}, {STAGE_BYTES};"));
    k.line(format!("setp.eq.u32 {wrap}, {read_off}, {ring};"));
    k.line(format!("@{wrap} mov.u32 {read_off}, 0;"));
    k.line(format!("add.u32 {write_off}, {write_off}, {STAGE_BYTES};"));
    k.line(format!("setp.eq.u32 {wrap}, {write_off}, {ring};"));
    k.line(format!("@{wrap} mov.u32 {write_off}, 0;"));
    k.line(format!("add.u32 {cnt}, {cnt}, 1;"));
    k.line(format!("setp.lt.u32 {again}, {cnt}, {chunks};"));
    k.line(format!("@{again} bra LOOP;"));

    // ---- out[token][row] ----
    let (row0, token_base) = (r(&mut k), r(&mut k));
    k.line(format!("mad.lo.u32 {row0}, {wid}, 16, {row_base};"));
    k.line(format!("add.u32 {row0}, {row0}, {g};"));
    k.line(format!("add.u32 {token_base}, {t}, {t};"));
    k.line(format!("add.u32 {token_base}, {token_base}, {tok_base};"));
    emit_output_stage(&mut k, &stage, &acc, row0, token_base);
    k.line("ret;");
    k.finish()
}

/// The block shape of [`f16_gemm_wide`]: `rows` weight rows by `tokens` tokens a block, `warp_rows` by `warp_tokens`
/// warps over it, `stages` shared-memory stages of `columns` columns each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct F16WideTiling {
    /// Weight rows a block covers (a multiple of 16 a warp).
    pub rows: u32,
    /// Tokens a block covers (a multiple of 16 a warp).
    pub tokens: u32,
    /// Warps along the rows.
    pub warp_rows: u32,
    /// Warps along the tokens.
    pub warp_tokens: u32,
    /// Shared-memory stages of the `cp.async` ring (at least 2).
    pub stages: u32,
    /// Columns a stage holds: 32 or 64.
    pub columns: u32,
    /// Blocks a multiprocessor should hold at once (`.minnctapersm`, which bounds the registers), or 0 for no bound.
    pub blocks: u32,
}

/// The tiling the Whisper encoder's products take: 128 rows by 128 tokens, eight warps of 64 rows by 32 tokens, four
/// stages of 32 columns (72 KiB of dynamic shared memory, one block a multiprocessor).
pub const F16_WIDE_TILING: F16WideTiling = F16WideTiling {
    rows: 128,
    tokens: 128,
    warp_rows: 2,
    warp_tokens: 4,
    stages: 4,
    columns: 32,
    blocks: 0,
};

/// Fewest tokens a product takes [`f16_gemm_wide`] for (one whole token tile of [`F16_WIDE_TILING`]); fewer run
/// [`f16_gemm_tiled`] (or the matrix-vector kernel), with the same bits.
pub const F16_WIDE_MIN_TOKENS: u32 = 128;

/// The [`f16_gemm_wide`] tiling a card of `compute_capability` runs its large products with, or `None` to keep
/// [`f16_gemm_tiled`]. Measured on the GB10 (12.1) only: 128 x 128 with four stages is 17 to 31 % faster than the tiled
/// kernel on the Whisper encoder's products (TF-P02-081, `nvidia-encoder-gemm-20261102.md`); the Ada card (8.9, RTX 4090)
/// runs it too: 2 to 17 % faster over the same 25 products, 9 % in all, and its bytes equal the tiled kernel's on all 952
/// cases of `f16_gemm_check`; the RTX 3090 (8.6) keeps its own measured shape until the wide one is measured there.
#[must_use]
pub fn f16_gemm_wide_for(compute_capability: (u32, u32)) -> Option<F16WideTiling> {
    (compute_capability.0 == 12 || compute_capability == (8, 9)).then_some(F16_WIDE_TILING)
}

impl F16WideTiling {
    /// Threads a block.
    #[must_use]
    pub const fn threads(&self) -> u32 {
        32 * self.warp_rows * self.warp_tokens
    }

    /// The pitch of a token's row of activations in a stage: its columns of two bytes and 16 bytes against bank
    /// conflicts.
    const fn b_pitch(&self) -> u32 {
        2 * self.columns + 16
    }

    /// The bytes of one stage: the weights (tile-major, 512 bytes a 16-row 16-column step), then the activations.
    #[must_use]
    pub const fn stage_bytes(&self) -> u32 {
        self.rows * self.columns * 2 + self.tokens * self.b_pitch()
    }

    /// The dynamic shared memory a block takes.
    #[must_use]
    pub const fn shared_bytes(&self) -> u32 {
        self.stages * self.stage_bytes()
    }

    fn admit(&self) -> Result<(), EmitError> {
        let threads = self.threads();
        let ok = self.warp_rows > 0
            && self.warp_tokens > 0
            && threads <= 1024
            && self.rows.is_multiple_of(16 * self.warp_rows)
            && self.tokens.is_multiple_of(16 * self.warp_tokens)
            && matches!(self.columns, 32 | 64)
            && self.stages >= 2
            && (self.rows * self.columns / 8).is_multiple_of(threads)
            && (self.tokens * self.columns / 8).is_multiple_of(threads)
            && self.shared_bytes() <= 99 * 1024;
        if ok {
            Ok(())
        } else {
            Err(EmitError::BadOperand(
                "an f16 product tiling the kernel cannot run",
            ))
        }
    }
}

/// Builds `f16_gemm_wide`: the product of [`f16_gemm_tiled`] (same parameters, same tile-major weights, same output
/// stage) in a larger block whose warps each hold several 16-row tiles by several 8-token groups, the `cp.async` ring
/// in dynamic shared memory and the next 16-column step's fragments read from shared memory while the current step's
/// `mma` instructions run. **Every output is the same ascending chain of `mma.m16n8k16` steps into one `f32`
/// accumulator, the same A fragment (16 weight rows) against the same B fragment (8 tokens), then the same output
/// stage, so its bits are [`f16_gemm_tiled`]'s.** Block `(tiling.threads(), 1, 1)`, launch [`f16_gemm_wide_launch_config`].
///
/// # Errors
/// [`EmitError::BadOperand`] for a tiling [`F16WideTiling`] does not admit, or a builder error.
#[allow(clippy::too_many_lines)]
pub fn f16_gemm_wide(target: Target, tiling: F16WideTiling) -> Result<PtxKernel, EmitError> {
    tiling.admit()?;
    let F16WideTiling {
        rows: block_rows,
        tokens: block_tokens,
        warp_rows,
        warp_tokens,
        stages: stages_n,
        columns,
        blocks,
    } = tiling;
    let threads = tiling.threads();
    let stage_bytes = tiling.stage_bytes();
    let pitch = tiling.b_pitch();
    let a_bytes = block_rows * columns * 2;
    let ks = columns / 16;
    // a warp's 16-row tiles and 8-token groups
    let rf = block_rows / warp_rows / 16;
    let tf = block_tokens / warp_tokens / 8;
    let mut k = KernelBuilder::new(
        target,
        &format!("f16_gemm_wide_{block_rows}x{block_tokens}"),
    )?;
    k.exact_block([threads, 1, 1])?;
    k.shared(0, tiling.shared_bytes());
    if blocks > 0 {
        k.min_ctas(blocks).max_local_bytes(64);
    }
    for name in ["w", "x", "bias", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m", "flags", "seg_rows", "seg_stride"] {
        k.param(name, ArgKind::U32)?;
    }
    let (w, x, bias, out) = (
        k.ld_param("w")?,
        k.ld_param("x")?,
        k.ld_param("bias")?,
        k.ld_param("out")?,
    );
    let (kk, n, m, flags) = (
        k.ld_param("k")?,
        k.ld_param("n")?,
        k.ld_param("m")?,
        k.ld_param("flags")?,
    );
    let stage = OutputStage {
        bias,
        out,
        n,
        m,
        flags,
        seg_rows: k.ld_param("seg_rows")?,
        seg_stride: k.ld_param("seg_stride")?,
    };
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);

    let empty = pr(&mut k);
    k.line(format!("setp.eq.u32 {empty}, {m}, 0;"));
    k.line(format!("@{empty} ret;"));
    let (chunks, ksteps, tiles_less, m_less, x_row_bytes) =
        (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    // a product whose `k` is not a whole number of stages is refused by the launch; `k / columns` stages run
    k.line(format!("shr.u32 {ksteps}, {kk}, 4;"));
    k.line(format!("div.u32 {chunks}, {kk}, {columns};"));
    k.line(format!("setp.eq.u32 {empty}, {chunks}, 0;"));
    k.line(format!("@{empty} ret;"));
    k.line(format!("add.u32 {tiles_less}, {n}, 15;"));
    k.line(format!("shr.u32 {tiles_less}, {tiles_less}, 4;"));
    k.line(format!("sub.u32 {tiles_less}, {tiles_less}, 1;"));
    k.line(format!("sub.u32 {m_less}, {m}, 1;"));
    k.line(format!("shl.b32 {x_row_bytes}, {kk}, 1;"));
    let (tid, wid, lane, g, t, row_base, tok_base, wr, wt) = (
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
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {g}, {lane}, 2;"));
    k.line(format!("and.b32 {t}, {lane}, 3;"));
    k.line(format!("div.u32 {wr}, {wid}, {warp_tokens};"));
    k.line(format!("rem.u32 {wt}, {wid}, {warp_tokens};"));
    // grid decode in groups of token tiles, as `f16_gemm_tiled`
    {
        let (tx, ry, id, gsz, grp, first, width, rem, rt, tt) = (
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
        k.line(format!("mov.u32 {tx}, %nctaid.x;"));
        k.line(format!("mov.u32 {ry}, %nctaid.y;"));
        k.line(format!("mov.u32 {id}, %ctaid.y;"));
        k.line(format!("mad.lo.u32 {id}, {id}, {tx}, 0;"));
        k.line(format!("mov.u32 {rem}, %ctaid.x;"));
        k.line(format!("add.u32 {id}, {id}, {rem};"));
        k.line(format!("mul.lo.u32 {gsz}, {ry}, {TOKEN_GROUP};"));
        k.line(format!("div.u32 {grp}, {id}, {gsz};"));
        k.line(format!("mul.lo.u32 {first}, {grp}, {TOKEN_GROUP};"));
        k.line(format!("sub.u32 {width}, {tx}, {first};"));
        k.line(format!("min.u32 {width}, {width}, {TOKEN_GROUP};"));
        k.line(format!("mul.lo.u32 {rem}, {grp}, {gsz};"));
        k.line(format!("sub.u32 {rem}, {id}, {rem};"));
        k.line(format!("div.u32 {rt}, {rem}, {width};"));
        k.line(format!("rem.u32 {tt}, {rem}, {width};"));
        k.line(format!("add.u32 {tt}, {tt}, {first};"));
        k.line(format!("mul.lo.u32 {row_base}, {rt}, {block_rows};"));
        k.line(format!("mul.lo.u32 {tok_base}, {tt}, {block_tokens};"));
    }
    // an accumulating product's residual tile (plain layout only) is asked of L2 now, so the output stage finds it
    // there: a hint, which changes no value
    {
        let (bits, line, row, token, idx) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        let (go, inside) = (pr(&mut k), pr(&mut k));
        let addr = rd(&mut k);
        let lines = block_rows / 32;
        k.line(format!("and.b32 {bits}, {flags}, {FLAG_ACCUMULATE};"));
        k.line(format!("setp.ne.u32 {go}, {bits}, 0;"));
        k.line(format!(
            "setp.eq.and.u32 {go}, {}, {n}, {go};",
            stage.seg_rows
        ));
        k.line(format!("@!{go} bra PREFETCH_DONE;"));
        for i in 0..(block_tokens * lines).div_ceil(threads) {
            k.line(format!("add.u32 {idx}, {tid}, {};", i * threads));
            k.line(format!("div.u32 {token}, {idx}, {lines};"));
            k.line(format!("rem.u32 {line}, {idx}, {lines};"));
            k.line(format!("setp.lt.u32 {inside}, {token}, {block_tokens};"));
            k.line(format!("add.u32 {token}, {token}, {tok_base};"));
            k.line(format!("setp.lt.and.u32 {inside}, {token}, {m}, {inside};"));
            k.line(format!("mad.lo.u32 {row}, {line}, 32, {row_base};"));
            k.line(format!("setp.lt.and.u32 {inside}, {row}, {n}, {inside};"));
            k.line(format!("mad.lo.u32 {idx}, {token}, {n}, {row};"));
            k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
            k.line(format!("@{inside} prefetch.global.L2 [{addr}];"));
        }
        k.label("PREFETCH_DONE")?;
    }
    let sbase = r(&mut k);
    k.line(format!("mov.u32 {sbase}, smem;"));

    // ---- the copies of a stage ----
    let tmp = r(&mut k);
    // weights: piece `p` (16 bytes) of the stage's row tiles, each `columns * 32` contiguous bytes in both places
    let a_pieces = block_rows * columns / 8 / threads;
    let tile_pieces = columns * 2;
    let a_copies: Vec<(Reg, Reg)> = (0..a_pieces).map(|_| (rd(&mut k), r(&mut k))).collect();
    {
        let (piece, tile, wide, row_bytes) = (r(&mut k), r(&mut k), rd(&mut k), r(&mut k));
        k.line(format!("shl.b32 {row_bytes}, {ksteps}, 9;"));
        for (i, (ga, da)) in a_copies.iter().enumerate() {
            k.line(format!("add.u32 {piece}, {tid}, {};", i as u32 * threads));
            k.line(format!("shl.b32 {da}, {piece}, 4;"));
            k.line(format!("div.u32 {tile}, {piece}, {tile_pieces};"));
            k.line(format!("shr.u32 {tmp}, {row_base}, 4;"));
            k.line(format!("add.u32 {tile}, {tile}, {tmp};"));
            k.line(format!("min.u32 {tile}, {tile}, {tiles_less};"));
            k.line(format!("mul.wide.u32 {ga}, {tile}, {row_bytes};"));
            k.line(format!("add.u64 {ga}, {ga}, {w};"));
            k.line(format!("rem.u32 {tmp}, {piece}, {tile_pieces};"));
            k.line(format!("mul.wide.u32 {wide}, {tmp}, 16;"));
            k.line(format!("add.u64 {ga}, {ga}, {wide};"));
        }
    }
    // activations: piece `p` is token `p / (columns / 8)`, 16-byte part `p % (columns / 8)` of its stage columns
    let b_pieces = block_tokens * columns / 8 / threads;
    let parts = columns / 8;
    let b_copies: Vec<(Reg, Reg)> = (0..b_pieces).map(|_| (rd(&mut k), r(&mut k))).collect();
    {
        let (piece, token, part, row, wide) =
            (r(&mut k), r(&mut k), r(&mut k), r(&mut k), rd(&mut k));
        for (i, (gb, db)) in b_copies.iter().enumerate() {
            k.line(format!("add.u32 {piece}, {tid}, {};", i as u32 * threads));
            k.line(format!("div.u32 {token}, {piece}, {parts};"));
            k.line(format!("rem.u32 {part}, {piece}, {parts};"));
            k.line(format!("add.u32 {row}, {tok_base}, {token};"));
            k.line(format!("min.u32 {row}, {row}, {m_less};"));
            k.line(format!("mul.wide.u32 {gb}, {row}, {x_row_bytes};"));
            k.line(format!("add.u64 {gb}, {gb}, {x};"));
            k.line(format!("mul.wide.u32 {wide}, {part}, 16;"));
            k.line(format!("add.u64 {gb}, {gb}, {wide};"));
            k.line(format!("mad.lo.u32 {db}, {token}, {pitch}, {a_bytes};"));
            k.line(format!("mad.lo.u32 {db}, {part}, 16, {db};"));
        }
    }
    let issue = |k: &mut KernelBuilder, stage: Reg, dst: Reg| {
        for (ga, da) in &a_copies {
            k.line(format!("add.u32 {dst}, {da}, {stage};"));
            k.line(format!("add.u32 {dst}, {dst}, {sbase};"));
            k.line(format!("cp.async.cg.shared.global [{dst}], [{ga}], 16;"));
            k.line(format!("add.u64 {ga}, {ga}, {};", columns * 32));
        }
        for (gb, db) in &b_copies {
            k.line(format!("add.u32 {dst}, {db}, {stage};"));
            k.line(format!("add.u32 {dst}, {dst}, {sbase};"));
            k.line(format!("cp.async.cg.shared.global [{dst}], [{gb}], 16;"));
            k.line(format!("add.u64 {gb}, {gb}, {};", columns * 2));
        }
        k.line("cp.async.commit_group;");
    };
    let (stage_reg, dst, more, issued) = (r(&mut k), r(&mut k), pr(&mut k), r(&mut k));
    k.line(format!("mov.u32 {issued}, 0;"));
    for s in 0..stages_n - 1 {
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

    // ---- accumulators: acc[i][j], row tile i, token group j ----
    let acc: Vec<Vec<[Reg; 4]>> = (0..rf)
        .map(|_| {
            (0..tf)
                .map(|_| [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)])
                .collect()
        })
        .collect();
    for c in acc.iter().flatten() {
        for reg in c {
            k.line(format!("mov.b32 {reg}, 0f00000000;"));
        }
    }
    // this thread's fragment addresses inside a stage
    let (fa, flm) = (r(&mut k), r(&mut k));
    // A: the warp's first row tile, lane `l` at byte `16 l` of a 512-byte step
    k.line(format!("mul.lo.u32 {fa}, {wr}, {};", rf * ks * 512));
    k.line(format!("add.u32 {fa}, {fa}, {sbase};"));
    k.line(format!("shl.b32 {tmp}, {lane}, 4;"));
    k.line(format!("add.u32 {fa}, {fa}, {tmp};"));
    {
        // `ldmatrix.x4` lane address: matrix `l / 8` is token row `8 * ((l / 16) & 1) + l % 8`, bytes `16 * ((l / 8) & 1)`
        let tmp2 = r(&mut k);
        k.line(format!("shr.u32 {tmp2}, {lane}, 4;"));
        k.line(format!("and.b32 {tmp2}, {tmp2}, 1;"));
        k.line(format!("shl.b32 {tmp2}, {tmp2}, 3;"));
        k.line(format!("and.b32 {tmp}, {lane}, 7;"));
        k.line(format!("add.u32 {tmp}, {tmp}, {tmp2};"));
        k.line(format!("mad.lo.u32 {tmp}, {wt}, {}, {tmp};", tf * 8));
        k.line(format!("mad.lo.u32 {flm}, {tmp}, {pitch}, {a_bytes};"));
        k.line(format!("shr.u32 {tmp2}, {lane}, 3;"));
        k.line(format!("and.b32 {tmp2}, {tmp2}, 1;"));
        k.line(format!("shl.b32 {tmp2}, {tmp2}, 4;"));
        k.line(format!("add.u32 {flm}, {flm}, {tmp2};"));
        k.line(format!("add.u32 {flm}, {flm}, {sbase};"));
    }
    // two sets of fragments: the step being multiplied and the next
    let fa_regs: Vec<Vec<[Reg; 4]>> = (0..2)
        .map(|_| {
            (0..rf)
                .map(|_| [r(&mut k), r(&mut k), r(&mut k), r(&mut k)])
                .collect()
        })
        .collect();
    let fb_regs: Vec<Vec<[Reg; 2]>> = (0..2)
        .map(|_| (0..tf).map(|_| [r(&mut k), r(&mut k)]).collect())
        .collect();
    let (read_off, write_off, next_off, cnt) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let ring = stages_n * stage_bytes;
    let load = |k: &mut KernelBuilder, buf: usize, off: Reg, u: u32| {
        k.line(format!("add.u32 {tmp}, {fa}, {off};"));
        for (i, frag) in fa_regs[buf].iter().enumerate() {
            k.line(format!(
                "ld.shared.v4.u32 {{{},{},{},{}}}, [{tmp}+{}];",
                frag[0],
                frag[1],
                frag[2],
                frag[3],
                (i as u32 * ks + u) * 512
            ));
        }
        k.line(format!("add.u32 {tmp}, {flm}, {off};"));
        for jp in 0..(tf / 2) as usize {
            k.line(format!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{},{},{},{}}}, [{tmp}+{}];",
                fb_regs[buf][2 * jp][0],
                fb_regs[buf][2 * jp][1],
                fb_regs[buf][2 * jp + 1][0],
                fb_regs[buf][2 * jp + 1][1],
                jp as u32 * 16 * pitch + 32 * u
            ));
        }
    };
    let (wrap, again) = (pr(&mut k), pr(&mut k));
    k.line(format!("mov.u32 {read_off}, 0;"));
    k.line(format!(
        "mov.u32 {write_off}, {};",
        (stages_n - 1) * stage_bytes
    ));
    k.line(format!("mov.u32 {cnt}, 0;"));
    k.line(format!("cp.async.wait_group {};", stages_n - 2));
    k.line("bar.sync 0;");
    load(&mut k, 0, read_off, 0);

    k.label("LOOP")?;
    for u in 0..ks {
        let (cur, nb) = ((u % 2) as usize, ((u + 1) % 2) as usize);
        if u == ks - 1 {
            // the next stage: landed for every thread, and every warp past its reads of the stage the copies refill
            k.line(format!("cp.async.wait_group {};", stages_n - 2));
            k.line("bar.sync 0;");
            k.line(format!("add.u32 {next_off}, {read_off}, {stage_bytes};"));
            k.line(format!("setp.eq.u32 {wrap}, {next_off}, {ring};"));
            k.line(format!("@{wrap} mov.u32 {next_off}, 0;"));
            load(&mut k, nb, next_off, 0);
        } else {
            load(&mut k, nb, read_off, u + 1);
        }
        if u == 0 {
            k.line(format!("setp.lt.u32 {more}, {issued}, {chunks};"));
            k.line(format!("@!{more} bra SKIPL;"));
            issue(&mut k, write_off, dst);
            k.line("bra DONEL;");
            k.label("SKIPL")?;
            k.line("cp.async.commit_group;");
            k.label("DONEL")?;
            k.line(format!("add.u32 {issued}, {issued}, 1;"));
        }
        for (i, row) in acc.iter().enumerate() {
            for (j, c) in row.iter().enumerate() {
                k.mma_f16_m16n8k16_to(*c, fa_regs[cur][i], fb_regs[cur][j], *c)?;
            }
        }
    }
    k.line(format!("mov.u32 {read_off}, {next_off};"));
    k.line(format!("add.u32 {write_off}, {write_off}, {stage_bytes};"));
    k.line(format!("setp.eq.u32 {wrap}, {write_off}, {ring};"));
    k.line(format!("@{wrap} mov.u32 {write_off}, 0;"));
    k.line(format!("add.u32 {cnt}, {cnt}, 1;"));
    k.line(format!("setp.lt.u32 {again}, {cnt}, {chunks};"));
    k.line(format!("@{again} bra LOOP;"));

    // ---- out[token][row] ----
    let (row0, token_base) = (r(&mut k), r(&mut k));
    k.line(format!("add.u32 {token_base}, {t}, {t};"));
    k.line(format!("add.u32 {token_base}, {token_base}, {tok_base};"));
    k.line(format!(
        "mad.lo.u32 {token_base}, {wt}, {}, {token_base};",
        tf * 8
    ));
    let mut tiles = Vec::with_capacity(acc.len());
    for (i, row) in acc.iter().enumerate() {
        let row0 = if i == 0 { row0 } else { r(&mut k) };
        k.line(format!("mad.lo.u32 {row0}, {wr}, {}, {row_base};", rf * 16));
        k.line(format!("add.u32 {row0}, {row0}, {};", 16 * i as u32));
        k.line(format!("add.u32 {row0}, {row0}, {g};"));
        tiles.push((row0, row.as_slice()));
    }
    emit_output_stage_split(&mut k, &stage, &tiles, token_base)?;
    k.line("ret;");
    k.finish()
}

/// The launch of [`f16_gemm_wide`] for `m` tokens against `n` rows of `k` columns: `k` a whole number of the tiling's
/// stages.
#[must_use]
pub fn f16_gemm_wide_launch_config(
    tiling: &F16WideTiling,
    k: u32,
    n: u32,
    m: u32,
) -> Option<LaunchConfig> {
    (k > 0 && k.is_multiple_of(tiling.columns) && n > 0 && m > 0).then(|| LaunchConfig {
        grid: [m.div_ceil(tiling.tokens), n.div_ceil(tiling.rows), 1],
        block: [tiling.threads(), 1, 1],
        dynamic_shared_bytes: tiling.shared_bytes(),
    })
}

/// Most tokens the matrix-vector product takes: four groups of eight.
pub const F16W_MATVEC_MAX_TOKENS: u32 = 32;
/// 16-column steps one matrix-vector loop pass keeps in flight.
const MATVEC_STEPS: u32 = 16;

/// Builds `f16_matvec_tiled`: the product of [`f16_gemm_tiled`] for at most `8 * groups` tokens, one warp a 16-row
/// tile of the same tile-major weights read straight from global memory (no shared memory, no tile padding to 128 rows or
/// 64 tokens). Every output is the same ascending chain of `mma.m16n8k16` steps into one accumulator as the tiled
/// kernel's, so the bits are equal. Parameters as [`f16_gemm_tiled`]; block `(32, 1, 1)`, launch
/// [`f16_matvec_launch_config`].
///
/// # Errors
/// [`EmitError::BadOperand`] for a group count other than 1, 2 or 4, or a builder error.
#[allow(clippy::too_many_lines)]
pub fn f16_matvec_tiled(target: Target, groups: u32) -> Result<PtxKernel, EmitError> {
    if !matches!(groups, 1 | 2 | 4) {
        return Err(EmitError::BadOperand("matvec groups must be 1, 2 or 4"));
    }
    let mut k = KernelBuilder::new(target, &format!("f16_matvec_tiled_{groups}"))?;
    k.exact_block([32, 1, 1])?;
    for name in ["w", "x", "bias", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m", "flags", "seg_rows", "seg_stride"] {
        k.param(name, ArgKind::U32)?;
    }
    let (w, x, bias, out) = (
        k.ld_param("w")?,
        k.ld_param("x")?,
        k.ld_param("bias")?,
        k.ld_param("out")?,
    );
    let (kk, n, m, flags) = (
        k.ld_param("k")?,
        k.ld_param("n")?,
        k.ld_param("m")?,
        k.ld_param("flags")?,
    );
    let stage = OutputStage {
        bias,
        out,
        n,
        m,
        flags,
        seg_rows: k.ld_param("seg_rows")?,
        seg_stride: k.ld_param("seg_stride")?,
    };
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);

    let empty = pr(&mut k);
    k.line(format!("setp.eq.u32 {empty}, {m}, 0;"));
    k.line(format!("@{empty} ret;"));
    let (ksteps, m_less, lane, g, t, tile, tmp) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    k.line(format!("shr.u32 {ksteps}, {kk}, 4;"));
    k.line(format!("setp.eq.u32 {empty}, {ksteps}, 0;"));
    k.line(format!("@{empty} ret;"));
    k.line(format!("sub.u32 {m_less}, {m}, 1;"));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("shr.u32 {g}, {lane}, 2;"));
    k.line(format!("and.b32 {t}, {lane}, 3;"));
    k.line(format!("mov.u32 {tile}, %ctaid.x;"));
    // this lane's fragment in the tile's first step, advanced 512 bytes a step
    let (wp, wide) = (rd(&mut k), rd(&mut k));
    k.line(format!("shl.b32 {tmp}, {ksteps}, 9;"));
    k.line(format!("mul.wide.u32 {wp}, {tile}, {tmp};"));
    k.line(format!("add.u64 {wp}, {wp}, {w};"));
    k.line(format!("mul.wide.u32 {wide}, {lane}, 16;"));
    k.line(format!("add.u64 {wp}, {wp}, {wide};"));
    // the prefetch address of this lane: its own 128-byte share of the first 4,096 bytes of a pass, two passes ahead
    let pf = rd(&mut k);
    k.line(format!("mul.wide.u32 {wide}, {lane}, 112;"));
    k.line(format!("add.u64 {pf}, {wp}, {wide};"));
    k.line(format!("add.u64 {pf}, {pf}, {};", 2 * MATVEC_STEPS * 512));
    // the activation row of each group: token `8 j + g` clamped, byte `4 t` of the row
    let xp: Vec<Reg> = (0..groups).map(|_| rd(&mut k)).collect();
    {
        let (token, row_bytes) = (r(&mut k), r(&mut k));
        k.line(format!("shl.b32 {row_bytes}, {kk}, 1;"));
        for (j, xr) in xp.iter().enumerate() {
            k.line(format!("add.u32 {token}, {g}, {};", 8 * j));
            k.line(format!("min.u32 {token}, {token}, {m_less};"));
            k.line(format!("mul.wide.u32 {xr}, {token}, {row_bytes};"));
            k.line(format!("add.u64 {xr}, {xr}, {x};"));
            k.line(format!("mul.wide.u32 {wide}, {t}, 4;"));
            k.line(format!("add.u64 {xr}, {xr}, {wide};"));
        }
    }
    let acc: Vec<[Reg; 4]> = (0..groups)
        .map(|_| [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)])
        .collect();
    for c in &acc {
        for reg in c {
            k.line(format!("mov.b32 {reg}, 0f00000000;"));
        }
    }
    let a: Vec<[Reg; 4]> = (0..MATVEC_STEPS)
        .map(|_| [r(&mut k), r(&mut k), r(&mut k), r(&mut k)])
        .collect();
    let b: Vec<[Reg; 2]> = (0..groups).map(|_| [r(&mut k), r(&mut k)]).collect();
    let (step, more, ahead) = (r(&mut k), pr(&mut k), pr(&mut k));
    k.line(format!("mov.u32 {step}, 0;"));
    // main passes of MATVEC_STEPS steps, then the tail in pairs (the steps are always even)
    for (label, count) in [("MAIN", MATVEC_STEPS), ("TAIL", 2)] {
        k.label(&format!("{label}_TOP"))?;
        k.line(format!("add.u32 {tmp}, {step}, {count};"));
        k.line(format!("setp.gt.u32 {more}, {tmp}, {ksteps};"));
        k.line(format!("@{more} bra {label}_END;"));
        if count == MATVEC_STEPS {
            k.line(format!("add.u32 {tmp}, {step}, {};", 3 * MATVEC_STEPS));
            k.line(format!("setp.le.u32 {ahead}, {tmp}, {ksteps};"));
            k.line(format!("@{ahead} prefetch.global.L2 [{pf}];"));
        }
        for (u, frag) in a.iter().enumerate().take(count as usize) {
            k.line(format!(
                "ld.global.nc.v4.u32 {{{},{},{},{}}}, [{wp}+{}];",
                frag[0],
                frag[1],
                frag[2],
                frag[3],
                512 * u
            ));
        }
        for (u, frag) in a.iter().enumerate().take(count as usize) {
            for (j, xr) in xp.iter().enumerate() {
                k.line(format!("ld.global.nc.b32 {}, [{xr}+{}];", b[j][0], 32 * u));
                k.line(format!(
                    "ld.global.nc.b32 {}, [{xr}+{}];",
                    b[j][1],
                    32 * u + 16
                ));
            }
            for (j, c) in acc.iter().enumerate() {
                k.mma_f16_m16n8k16_to(*c, *frag, b[j], *c)?;
            }
        }
        k.line(format!("add.u64 {wp}, {wp}, {};", 512 * count));
        k.line(format!("add.u64 {pf}, {pf}, {};", 512 * count));
        for xr in &xp {
            k.line(format!("add.u64 {xr}, {xr}, {};", 32 * count));
        }
        k.line(format!("add.u32 {step}, {step}, {count};"));
        k.line(format!("bra {label}_TOP;"));
        k.label(&format!("{label}_END"))?;
    }

    // ---- out[token][row] ----
    let (row0, token_base) = (r(&mut k), r(&mut k));
    k.line(format!("mad.lo.u32 {row0}, {tile}, 16, {g};"));
    k.line(format!("add.u32 {token_base}, {t}, {t};"));
    emit_output_stage(&mut k, &stage, &acc, row0, token_base);
    k.line("ret;");
    k.finish()
}

/// The launch of `f16_matvec_tiled` for `m` tokens against `n` rows of `k` columns, with the group count whose kernel
/// to use; `None` when `m` is past [`F16W_MATVEC_MAX_TOKENS`] (use [`f16_gemm_tiled`]).
#[must_use]
pub fn f16_matvec_launch_config(k: u32, n: u32, m: u32) -> Option<(u32, LaunchConfig)> {
    (k > 0 && k.is_multiple_of(32) && n > 0 && m > 0 && m <= F16W_MATVEC_MAX_TOKENS).then(|| {
        (
            m.div_ceil(8).next_power_of_two(),
            LaunchConfig {
                grid: [n.div_ceil(16), 1, 1],
                block: [32, 1, 1],
                dynamic_shared_bytes: 0,
            },
        )
    })
}

/// The launch of `f16_gemm_tiled` for `m` tokens against `n` rows of `k` columns.
#[must_use]
pub fn f16_gemm_launch_config(k: u32, n: u32, m: u32) -> Option<LaunchConfig> {
    (k > 0 && k.is_multiple_of(32) && n > 0 && m > 0).then(|| LaunchConfig {
        grid: [m.div_ceil(F16W_TILE_TOKENS), n.div_ceil(F16W_TILE_ROWS), 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The bytes of `n` rows of `k` columns in the tile-major form (`n` rounded up to 16).
#[must_use]
pub fn f16_tile_major_bytes(n: usize, k: usize) -> usize {
    n.div_ceil(16) * 16 * k * 2
}

/// **The tile-major form of half-precision weights**: `rows` is `n` rows of `k` columns of little-endian `f16`
/// (`n * k * 2` bytes), padded with zero rows to a multiple of 16.
///
/// # Panics
/// If `k` is not a multiple of 16 or `rows` is not `n * k * 2` bytes.
#[must_use]
pub fn f16_tile_major_repack(rows: &[u8], n: usize, k: usize) -> Vec<u8> {
    assert!(k.is_multiple_of(16) && rows.len() == n * k * 2);
    let tiles = n.div_ceil(16);
    let steps = k / 16;
    let mut out = vec![0u8; f16_tile_major_bytes(n, k)];
    for tile in 0..tiles {
        for step in 0..steps {
            let base = (tile * steps + step) * 512;
            for lane in 0..32 {
                let (g, t) = (lane / 4, lane % 4);
                for (word, (row, col)) in [
                    (g, 2 * t),
                    (g + 8, 2 * t),
                    (g, 2 * t + 8),
                    (g + 8, 2 * t + 8),
                ]
                .into_iter()
                .enumerate()
                {
                    let r = tile * 16 + row;
                    if r >= n {
                        continue;
                    }
                    let from = (r * k + step * 16 + col) * 2;
                    let to = base + lane * 16 + word * 4;
                    out[to..to + 4].copy_from_slice(&rows[from..from + 4]);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_product_builds_and_its_launch_covers_every_tile() {
        let kernel = f16_gemm_tiled(Target::Sm121a).expect("builds");
        assert_eq!(kernel.descriptor.name, "f16_gemm_tiled");
        assert_eq!(
            f16_gemm_launch_config(64, 300, 65).expect("a launch").grid,
            [2, 3, 1]
        );
        assert!(f16_gemm_launch_config(48, 16, 1).is_none());
    }

    #[test]
    fn the_variants_build_and_only_a_3090_takes_two_stages() {
        let (stages, blocks) = f16_gemm_stages_for((8, 6));
        let kernel = f16_gemm_variant(Target::Sm86, stages, blocks).expect("builds");
        assert!(kernel.image.text().contains(".minnctapersm 3"));
        assert_eq!(kernel.descriptor.name, "f16_gemm_tiled");
        assert_eq!(f16_gemm_stages_for((8, 9)), (3, 0));
        assert_eq!(f16_gemm_stages_for((12, 1)), (3, 0));
        let plain = f16_gemm_tiled(Target::Sm86).expect("builds");
        assert!(!plain.image.text().contains(".minnctapersm"));
        assert!(f16_gemm_variant(Target::Sm86, 1, 0).is_err());
    }

    #[test]
    fn the_wide_product_builds_its_tilings_and_its_launch_covers_every_tile() {
        let kernel = f16_gemm_wide(Target::Sm121a, F16_WIDE_TILING).expect("builds");
        assert_eq!(kernel.descriptor.name, "f16_gemm_wide_128x128");
        assert_eq!(
            kernel.descriptor.bounds.max_dynamic_shared_bytes,
            F16_WIDE_TILING.shared_bytes()
        );
        assert_eq!(F16_WIDE_TILING.shared_bytes(), 4 * (8192 + 128 * 80));
        f16_gemm_wide(Target::Sm86, F16_WIDE_TILING).expect("builds");
        let config =
            f16_gemm_wide_launch_config(&F16_WIDE_TILING, 1280, 3840, 1500).expect("a launch");
        assert_eq!(config.grid, [12, 30, 1]);
        assert_eq!(config.block, [256, 1, 1]);
        assert_eq!(config.dynamic_shared_bytes, F16_WIDE_TILING.shared_bytes());
        // `k` must be a whole number of stages
        assert!(f16_gemm_wide_launch_config(&F16_WIDE_TILING, 48, 16, 200).is_none());
        // a tiling whose copies do not divide among the threads, or whose ring outgrows a block's shared memory
        let odd = F16WideTiling {
            rows: 48,
            ..F16_WIDE_TILING
        };
        assert!(f16_gemm_wide(Target::Sm121a, odd).is_err());
        let deep = F16WideTiling {
            stages: 6,
            ..F16_WIDE_TILING
        };
        assert!(f16_gemm_wide(Target::Sm121a, deep).is_err());
        assert_eq!(f16_gemm_wide_for((8, 6)), None);
    }

    #[test]
    fn the_matvec_builds_for_each_group_count_and_covers_every_row_tile() {
        for groups in [1, 2, 4] {
            f16_matvec_tiled(Target::Sm121a, groups).expect("builds");
            let kernel = f16_matvec_tiled(Target::Sm86, groups).expect("builds");
            assert_eq!(kernel.descriptor.name, format!("f16_matvec_tiled_{groups}"));
        }
        assert!(f16_matvec_tiled(Target::Sm86, 3).is_err());
        let (groups, config) = f16_matvec_launch_config(64, 300, 9).expect("a launch");
        assert_eq!((groups, config.grid), (2, [19, 1, 1]));
        assert_eq!(f16_matvec_launch_config(64, 300, 1).expect("a launch").0, 1);
        assert_eq!(
            f16_matvec_launch_config(64, 300, 32).expect("a launch").0,
            4
        );
        assert!(f16_matvec_launch_config(64, 300, 33).is_none());
        assert!(f16_matvec_launch_config(48, 16, 1).is_none());
    }

    #[test]
    fn the_repack_puts_a_lanes_fragment_where_the_kernel_reads_it() {
        // 16 rows of 16 columns, value = row * 16 + column as f16 bits
        let (n, k) = (16usize, 16usize);
        let rows: Vec<u8> = (0..n * k).flat_map(|i| (i as u16).to_le_bytes()).collect();
        let tiled = f16_tile_major_repack(&rows, n, k);
        assert_eq!(tiled.len(), 512);
        let word = |lane: usize, word: usize| {
            let at = lane * 16 + word * 4;
            (
                u16::from_le_bytes([tiled[at], tiled[at + 1]]),
                u16::from_le_bytes([tiled[at + 2], tiled[at + 3]]),
            )
        };
        // lane 5 = (g 1, t 1): row 1 columns 2, 3 / row 9 columns 2, 3 / row 1 columns 10, 11 / row 9 columns 10, 11
        assert_eq!(word(5, 0), (18, 19));
        assert_eq!(word(5, 1), (9 * 16 + 2, 9 * 16 + 3));
        assert_eq!(word(5, 2), (16 + 10, 16 + 11));
        assert_eq!(word(5, 3), (9 * 16 + 10, 9 * 16 + 11));
        // a ragged row count pads with zero rows
        let padded = f16_tile_major_repack(&rows[..10 * k * 2], 10, k);
        assert_eq!(padded.len(), 512);
        // lane 8 = (g 2, t 0): word 1 is row 10, past the ten real rows
        assert_eq!(&padded[8 * 16 + 4..8 * 16 + 8], &[0, 0, 0, 0]);
        assert_ne!(&padded[8 * 16..8 * 16 + 4], &[0, 0, 0, 0]);
    }
}
