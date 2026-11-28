// =============================================================================
// File: bf16_gemm.rs
// Description: The BF16 matrix product of the vocabulary head and the BF16 projections: weights are BF16 rows
//              `[N, K]`, activations are `f32` rows `[M, K]` rounded to BF16 (to nearest even) as they are
//              loaded, the product is the BF16 `mma` with `f32` accumulation. One warp a 16-weight-row x
//              8-token tile, `k` ascending in steps of 16 through one accumulator: no split-K, no atomics.
// Example: bf16_gemm(Target::Sm121a)?
// =============================================================================

//! **Row invariance**: a token is one column of the `mma`'s B operand, and its accumulation is a fixed
//! ascending chain over `k` whatever the other columns hold; the kernel never splits `K` and never depends
//! on `M` except through the token group a column sits in. The device test runs the same tokens as
//! `M = 1, 8, 16, 32, 64`, reversed and permuted, and demands identical bits.
//!
//! **Numerics**: the activation rounding is specified (BF16, to nearest even); the products are exact, and the
//! accumulation inside the `mma` is the hardware's (see the accumulation section of the baselines), so the
//! result is compared with the exact sum and bounded relative to the sum of the term magnitudes.
//!
//! Launch: block `(128, 1, 1)` (four warps, a tile of 16 weight rows each), grid `(ceil(M / 8), ceil(N / 64), 1)` (token groups fastest); `N` a multiple of 16 and `K` of 64, `M >= 1`,
//! `M * N <= 2^32`, `M * K <= 2^32`; [`launch_config`] refuses every other shape.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Weight tiles of 16 rows one warp of `bf16_gemm` computes from the same activation fragments.
const TILES: usize = 4;

/// Weight tiles and token groups of eight one warp of [`bf16_gemm_grouped`] computes: every weight fragment it
/// loads serves four token groups, every activation fragment two tiles.
const GROUPED_TILES: usize = 2;
/// Token groups of eight one warp of [`bf16_gemm_grouped`] computes.
pub const GROUPED_GROUPS: usize = 4;

/// Builds `bf16_gemm` for `target`.
///
/// # Errors
/// Only a builder error.
pub fn bf16_gemm(target: Target) -> Result<PtxKernel, EmitError> {
    build(target, "bf16_gemm", TILES, 1, false, 1)
}

/// Builds `bf16_gemm_g4` for `target`: [`bf16_gemm`] over activations already rounded to BF16 (`x` BF16 rows
/// `[M, K]`, [`round_rows_bf16`] of the `f32` rows), a warp [`GROUPED_TILES`] tiles of 16 weight rows by
/// [`GROUPED_GROUPS`] token groups of eight. **The same bits**: every output's accumulator is the same chain of
/// `mma` steps over `k` ascending from the same weight and activation values (the rounding is the same
/// `cvt.rn.bf16x2.f32`, done once instead of in every warp), and a token is still one column of the B operand. A
/// warp loads each weight fragment once for 32 tokens instead of once for eight, so a decode step of 32 rows reads
/// the vocabulary head from L2 once instead of four times. Launch: [`launch_config_grouped`].
///
/// # Errors
/// Only a builder error.
pub fn bf16_gemm_grouped(target: Target) -> Result<PtxKernel, EmitError> {
    build(
        target,
        "bf16_gemm_g4",
        GROUPED_TILES,
        GROUPED_GROUPS,
        true,
        1,
    )
}

/// The splits of the contraction [`bf16_gemm_split`] cuts into.
pub const SPLITS: u32 = 8;

/// Builds `bf16_gemm_split` for `target`: [`bf16_gemm_grouped`] with the contraction cut into [`SPLITS`] runs of
/// `K / 64 / SPLITS` chunks, one block-plane (`%ctaid.z`) each, every run's partial sum an ascending chain of `mma` steps
/// in its own plane of `parts` (`[SPLITS][M][N]` `f32`); [`bf16_sum_splits`] adds the planes in order. A projection of few
/// rows (the recurrence gates: 48 of 5,120) has one warp's chain of 80 chunks otherwise; the split makes it ten. One
/// kernel for every row count, so a row's bits are the same alone and in any batch. `K / 64` a multiple of [`SPLITS`].
///
/// # Errors
/// Only a builder error.
pub fn bf16_gemm_split(target: Target) -> Result<PtxKernel, EmitError> {
    build(
        target,
        "bf16_gemm_split",
        GROUPED_TILES,
        GROUPED_GROUPS,
        true,
        SPLITS,
    )
}

/// Builds `bf16_sum_splits(parts, out, count, stride)`: `out[i] = (((parts[i] + parts[stride + i]) + ...)` over the
/// [`SPLITS`] planes in ascending order (`add.rn`), `count` outputs.
///
/// # Errors
/// Only a builder error.
pub fn bf16_sum_splits(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "bf16_sum_splits")?;
    k.exact_block([256, 1, 1])?;
    for name in ["parts", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("count", ArgKind::U32)?;
    let (parts, out, count) = (
        k.ld_param("parts")?,
        k.ld_param("out")?,
        k.ld_param("count")?,
    );
    let (tid, idx) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    let (past, addr, step) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    let (acc, v) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, 256, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {count};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {parts};"));
    k.line(format!("mul.wide.u32 {step}, {count}, 4;"));
    k.line(format!("ld.global.f32 {acc}, [{addr}];"));
    for _ in 1..SPLITS {
        k.line(format!("add.u64 {addr}, {addr}, {step};"));
        k.line(format!("ld.global.f32 {v}, [{addr}];"));
        k.line(format!("add.rn.f32 {acc}, {acc}, {v};"));
    }
    k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
    k.line(format!("st.global.f32 [{addr}], {acc};"));
    k.line("ret;");
    k.finish()
}

/// The launch of [`bf16_gemm_split`] for `K`, `N` and `M`: [`launch_config_grouped`] with [`SPLITS`] planes.
///
/// # Errors
/// [`Bf16GemmShapeRefusal`] for the shapes of [`launch_config`] and a `K / 64` that [`SPLITS`] does not divide.
pub fn launch_config_split(k: u32, n: u32, m: u32) -> Result<LaunchConfig, Bf16GemmShapeRefusal> {
    let mut config = launch_config_grouped(k, n, m)?;
    if !(k / 64).is_multiple_of(SPLITS) || u64::from(m) * u64::from(n) * u64::from(SPLITS) > 1 << 32
    {
        return Err(Bf16GemmShapeRefusal::KNotAMultipleOf64(k));
    }
    config.grid[2] = SPLITS;
    Ok(config)
}

/// Builds `round_rows_bf16`: `out[i]` the BF16 rounding (to nearest even, `cvt.rn.bf16x2.f32`) of `x[i]`, two
/// values a thread, for `pairs` pairs. Launch: [`round_rows_launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn round_rows_bf16(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "round_rows_bf16")?;
    k.exact_block([256, 1, 1])?;
    for name in ["x", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("pairs", ArgKind::U32)?;
    let (x, out, pairs) = (k.ld_param("x")?, k.ld_param("out")?, k.ld_param("pairs")?);
    let (tid, idx) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    let (past, addr) = (k.reg(RegClass::Pred), k.reg(RegClass::B64));
    let (lo, hi, both) = (
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::B32),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, 256, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {pairs};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mad.wide.u32 {addr}, {idx}, 8, {x};"));
    k.line(format!("ld.global.v2.f32 {{{lo}, {hi}}}, [{addr}];"));
    k.line(format!("cvt.rn.bf16x2.f32 {both}, {hi}, {lo};"));
    k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
    k.line(format!("st.global.u32 [{addr}], {both};"));
    k.line("ret;");
    k.finish()
}

/// The launch of [`round_rows_bf16`] for `pairs` pairs.
#[must_use]
pub fn round_rows_launch_config(pairs: u32) -> Option<LaunchConfig> {
    (pairs > 0).then_some(LaunchConfig {
        grid: [pairs.div_ceil(256), 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The product of `tiles` weight tiles by `groups` token groups a warp, over `f32` activations rounded in the warp or
/// (`bf16_x`) over activations rounded already.
#[allow(clippy::too_many_lines)]
fn build(
    target: Target,
    name: &str,
    tiles: usize,
    groups: usize,
    bf16_x: bool,
    splits: u32,
) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([128, 1, 1])?;
    for name in ["w", "x", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (w, x, out) = (k.ld_param("w")?, k.ld_param("x")?, k.ld_param("out")?);
    let (kk, n, m) = (k.ld_param("k")?, k.ld_param("n")?, k.ld_param("m")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);

    let empty = p(&mut k);
    let steps = r(&mut k);
    k.line(format!("setp.eq.u32 {empty}, {m}, 0;"));
    k.line(format!("@{empty} ret;"));
    k.line(format!("shr.u32 {steps}, {kk}, 4;"));
    k.line(format!("setp.eq.u32 {empty}, {steps}, 0;"));
    k.line(format!("@{empty} ret;"));
    let (tid, wid, g, t, bx, by, base, tok, tokc, one_less, last_row) = (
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
    let past = p(&mut k);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("shr.u32 {g}, {tid}, 2;"));
    k.line(format!("and.b32 {g}, {g}, 7;"));
    k.line(format!("and.b32 {t}, {tid}, 3;"));
    // The token groups vary fastest across the grid: the blocks that read one weight tile run together, so the weights
    // (2.5 GB for the head, far past the L2) come from memory once however many groups of eight tokens there are.
    k.line(format!("mov.u32 {bx}, %ctaid.y;"));
    k.line(format!("mov.u32 {by}, %ctaid.x;"));
    // A warp covers `tiles` tiles of 16 weight rows from `base`; four warps a block. A warp past the last row leaves
    // at once (no barrier in the kernel).
    k.line(format!("mad.lo.u32 {bx}, {bx}, 4, {wid};"));
    k.line(format!("mul.lo.u32 {base}, {bx}, {};", 16 * tiles));
    k.line(format!("setp.ge.u32 {past}, {base}, {n};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("sub.u32 {last_row}, {n}, 1;"));
    if groups > 1 {
        k.line(format!("mul.lo.u32 {by}, {by}, {groups};"));
    }
    k.line(format!("mad.lo.u32 {tok}, {by}, 8, {g};"));
    k.line(format!("sub.u32 {one_less}, {m}, 1;"));
    k.line(format!("min.u32 {tokc}, {tok}, {one_less};"));
    let valid = p(&mut k);
    k.line(format!("setp.lt.u32 {valid}, {tok}, {m};"));

    // Weight pointers per tile: rows (base + 16 i + g) and (+8), clamped to the last row (their results are not stored),
    // at this thread's 32 bytes of each 64-element chunk; activations at the token's matching 64 bytes (32 of BF16).
    let (tw, tx, row_bytes, r64) = (rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k));
    k.line(format!("mul.wide.u32 {tw}, {t}, 32;"));
    k.line(format!(
        "mul.wide.u32 {tx}, {t}, {};",
        if bf16_x { 32 } else { 64 }
    ));
    k.line(format!("mul.wide.u32 {row_bytes}, {kk}, 2;"));
    let (row, rowc) = (r(&mut k), r(&mut k));
    let mut wp: Vec<[Reg; 2]> = Vec::new();
    for i in 0..tiles {
        let pair = [rd(&mut k), rd(&mut k)];
        for (half, ptr) in pair.iter().enumerate() {
            k.line(format!("add.u32 {row}, {base}, {};", 16 * i + 8 * half));
            k.line(format!("add.u32 {row}, {row}, {g};"));
            k.line(format!("min.u32 {rowc}, {row}, {last_row};"));
            k.line(format!("cvt.u64.u32 {r64}, {rowc};"));
            k.line(format!("mad.lo.u64 {ptr}, {r64}, {row_bytes}, {w};"));
            k.line(format!("add.u64 {ptr}, {ptr}, {tw};"));
        }
        wp.push(pair);
    }
    let elem = if bf16_x { 1 } else { 2 };
    let xp = rd(&mut k);
    k.line(format!("mul.wide.u32 {xp}, {tokc}, {kk};"));
    k.line(format!("shl.b64 {xp}, {xp}, {elem};"));
    k.line(format!("add.u64 {xp}, {xp}, {x};"));
    k.line(format!("add.u64 {xp}, {xp}, {tx};"));
    // the later token groups' tokens, validity and activation pointers
    let mut valids = vec![valid];
    let mut xps = vec![xp];
    for q in 1..groups {
        let (tq, tqc, vq, xq) = (r(&mut k), r(&mut k), p(&mut k), rd(&mut k));
        k.line(format!("add.u32 {tq}, {tok}, {};", 8 * q));
        k.line(format!("min.u32 {tqc}, {tq}, {one_less};"));
        k.line(format!("setp.lt.u32 {vq}, {tq}, {m};"));
        k.line(format!("mul.wide.u32 {xq}, {tqc}, {kk};"));
        k.line(format!("shl.b64 {xq}, {xq}, {elem};"));
        k.line(format!("add.u64 {xq}, {xq}, {x};"));
        k.line(format!("add.u64 {xq}, {xq}, {tx};"));
        valids.push(vq);
        xps.push(xq);
    }

    let c: Vec<Vec<[Reg; 4]>> = (0..groups)
        .map(|_| {
            (0..tiles)
                .map(|_| [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)])
                .collect()
        })
        .collect();
    let again = p(&mut k);
    for acc in c.iter().flatten() {
        for reg in acc {
            k.line(format!("mov.b32 {reg}, 0f00000000;"));
        }
    }
    // One iteration is a chunk of 64 k: thread `t` owns elements 16 t .. 16 t + 15 of it, in four mma steps of four
    // (elements 4 s .. 4 s + 3 of its sixteen: two to the register for k slot 2t, two for slot 2t + 8) - the same
    // assignment for the weights and the activations, so every product meets its partner. The loads are 16-byte vectors
    // of whole 32-byte sectors; each tile's accumulator is one chain over the steps in order.
    // Two register sets: the loads of the next chunk are issued before the products of the current one, so a warp
    // always has a chunk's worth of loads in flight. The chain of every accumulator is unchanged (the same mma
    // steps in the same order).
    struct Set {
        words: Vec<Vec<[Reg; 4]>>,
        words1: Vec<Vec<[Reg; 4]>>,
        /// Per token group: four `f32` quads, or (BF16 activations) two quads of BF16 pairs.
        xs: Vec<Vec<[Reg; 4]>>,
    }
    let quads = if bf16_x { 2 } else { 4 };
    let mut sets = Vec::new();
    for _ in 0..2 {
        let words: Vec<Vec<[Reg; 4]>> = (0..tiles)
            .map(|_| {
                (0..2)
                    .map(|_| [r(&mut k), r(&mut k), r(&mut k), r(&mut k)])
                    .collect()
            })
            .collect();
        let words1: Vec<Vec<[Reg; 4]>> = (0..tiles)
            .map(|_| {
                (0..2)
                    .map(|_| [r(&mut k), r(&mut k), r(&mut k), r(&mut k)])
                    .collect()
            })
            .collect();
        let xs: Vec<Vec<[Reg; 4]>> = (0..groups)
            .map(|_| {
                (0..quads)
                    .map(|_| {
                        if bf16_x {
                            [r(&mut k), r(&mut k), r(&mut k), r(&mut k)]
                        } else {
                            [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)]
                        }
                    })
                    .collect()
            })
            .collect();
        sets.push(Set { words, words1, xs });
    }
    let bregs: Vec<[Reg; 2]> = if bf16_x {
        Vec::new()
    } else {
        (0..4).map(|_| [r(&mut k), r(&mut k)]).collect()
    };
    let more = p(&mut k);
    let tmp_split = r(&mut k);
    let out_base = rd(&mut k);
    k.line(format!("mov.b64 {out_base}, {out};"));
    k.line(format!("shr.u32 {steps}, {kk}, 6;"));
    if splits > 1 {
        // a split is a contiguous run of `steps / splits` chunks of 64; its pointers start there and its partial sum goes
        // to its own plane of the output
        k.line(format!("div.u32 {steps}, {steps}, {splits};"));
        let (z, off, off_x, plane) = (r(&mut k), rd(&mut k), rd(&mut k), rd(&mut k));
        k.line(format!("mov.u32 {z}, %ctaid.z;"));
        k.line(format!("mul.lo.u32 {tmp_split}, {z}, {steps};"));
        k.line(format!("mul.wide.u32 {off}, {tmp_split}, 128;"));
        k.line(format!(
            "mul.wide.u32 {off_x}, {tmp_split}, {};",
            128 * elem
        ));
        for pair in &wp {
            for ptr in pair {
                k.line(format!("add.u64 {ptr}, {ptr}, {off};"));
            }
        }
        for xp in &xps {
            k.line(format!("add.u64 {xp}, {xp}, {off_x};"));
        }
        k.line(format!("mul.wide.u32 {plane}, {m}, {n};"));
        k.line(format!("mul.lo.u64 {plane}, {plane}, 4;"));
        k.line(format!("cvt.u64.u32 {off}, {z};"));
        k.line(format!("mad.lo.u64 {out_base}, {off}, {plane}, {out};"));
    }
    k.line(format!("setp.eq.u32 {again}, {steps}, 0;"));
    k.line(format!("@{again} bra DONE;"));
    // Issues the loads of the chunk at the pointers into `set` (under `guard`, when there is one) and moves on.
    let loads = |k: &mut KernelBuilder, set: &Set, guard: Option<Reg>| {
        let pre = guard.map_or(String::new(), |g| format!("@{g} "));
        for (i, tile) in wp.iter().enumerate() {
            for (half, rows) in [&set.words[i], &set.words1[i]].into_iter().enumerate() {
                let ptr = tile[half];
                let (lo, hi) = (&rows[0], &rows[1]);
                k.line(format!(
                    "{pre}ld.global.v4.u32 {{{}, {}, {}, {}}}, [{ptr}];",
                    lo[0], lo[1], lo[2], lo[3]
                ));
                k.line(format!(
                    "{pre}ld.global.v4.u32 {{{}, {}, {}, {}}}, [{ptr}+16];",
                    hi[0], hi[1], hi[2], hi[3]
                ));
            }
        }
        for (xs, xp) in set.xs.iter().zip(&xps) {
            for (q, quad) in xs.iter().enumerate() {
                let kind = if bf16_x { "u32" } else { "f32" };
                k.line(format!(
                    "{pre}ld.global.v4.{kind} {{{}, {}, {}, {}}}, [{xp}+{}];",
                    quad[0],
                    quad[1],
                    quad[2],
                    quad[3],
                    q * 16
                ));
            }
        }
        for pair in &wp {
            for ptr in pair {
                k.line(format!("{pre}add.u64 {ptr}, {ptr}, 128;"));
            }
        }
        for xp in &xps {
            k.line(format!("{pre}add.u64 {xp}, {xp}, {};", 128 * elem));
        }
    };
    // Step s uses elements 4 s .. 4 s + 3: activation quad s (two bf16x2) and weight words 2 s, 2 s + 1 of each row.
    let compute = |k: &mut KernelBuilder, set: &Set| -> Result<(), EmitError> {
        for (q, (xs, valid)) in set.xs.iter().zip(&valids).enumerate() {
            let b: Vec<[Reg; 2]> = if bf16_x {
                // BF16 pairs: word j holds elements 2 j (low half) and 2 j + 1, so step s is words 2 s, 2 s + 1
                let words: Vec<Reg> = xs.iter().flatten().copied().collect();
                for word in &words {
                    k.line(format!("@!{valid} mov.b32 {word}, 0;"));
                }
                (0..4).map(|s| [words[2 * s], words[2 * s + 1]]).collect()
            } else {
                for (s, quad) in xs.iter().enumerate() {
                    for (half, reg) in bregs[s].iter().enumerate() {
                        k.line(format!(
                            "cvt.rn.bf16x2.f32 {reg}, {}, {};",
                            quad[2 * half + 1],
                            quad[2 * half]
                        ));
                        k.line(format!("@!{valid} mov.b32 {reg}, 0;"));
                    }
                }
                bregs.clone()
            };
            for (s, b) in b.iter().enumerate() {
                for (i, acc) in c[q].iter().enumerate() {
                    // words[i]: row g (low then high 16 bytes = words 0..3, 4..7), words1[i]: row g + 8.
                    let (g0, g1) = (&set.words[i], &set.words1[i]);
                    let pick = |rows: &Vec<[Reg; 4]>, word: usize| rows[word / 4][word % 4];
                    let a = [
                        pick(g0, 2 * s),
                        pick(g1, 2 * s),
                        pick(g0, 2 * s + 1),
                        pick(g1, 2 * s + 1),
                    ];
                    k.mma_bf16_m16n8k16(*acc, a, *b)?;
                }
            }
        }
        Ok(())
    };
    loads(&mut k, &sets[0], None);
    k.label("LOOP")?;
    // Chunk 2i: prefetch 2i+1 (there is one when more than one chunk remains), then compute 2i.
    k.line(format!("setp.gt.u32 {more}, {steps}, 1;"));
    loads(&mut k, &sets[1], Some(more));
    compute(&mut k, &sets[0])?;
    k.line(format!("sub.u32 {steps}, {steps}, 1;"));
    k.line(format!("setp.eq.u32 {again}, {steps}, 0;"));
    k.line(format!("@{again} bra DONE;"));
    // Chunk 2i+1: prefetch 2i+2, then compute 2i+1.
    k.line(format!("setp.gt.u32 {more}, {steps}, 1;"));
    loads(&mut k, &sets[0], Some(more));
    compute(&mut k, &sets[1])?;
    k.line(format!("sub.u32 {steps}, {steps}, 1;"));
    k.line(format!("setp.ne.u32 {again}, {steps}, 0;"));
    k.line(format!("@{again} bra LOOP;"));
    k.label("DONE")?;

    // out[token][row]: c0,c1 row g, tokens 2t, 2t+1; c2,c3 row g+8 of each tile.
    let (tok0, tok1, idx, tmp) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (ok0, ok1, row_ok, store0, store1) =
        (p(&mut k), p(&mut k), p(&mut k), p(&mut k), p(&mut k));
    let addr = rd(&mut k);
    for (q, accs) in c.iter().enumerate() {
        k.line(format!("add.u32 {tmp}, {t}, {t};"));
        k.line(format!("mad.lo.u32 {tok0}, {by}, 8, {tmp};"));
        if q > 0 {
            k.line(format!("add.u32 {tok0}, {tok0}, {};", 8 * q));
        }
        k.line(format!("add.u32 {tok1}, {tok0}, 1;"));
        k.line(format!("setp.lt.u32 {ok0}, {tok0}, {m};"));
        k.line(format!("setp.lt.u32 {ok1}, {tok1}, {m};"));
        for (i, acc) in accs.iter().enumerate() {
            for (half, (v0, v1)) in [(acc[0], acc[1]), (acc[2], acc[3])].into_iter().enumerate() {
                k.line(format!("add.u32 {row}, {base}, {};", 16 * i + 8 * half));
                k.line(format!("add.u32 {row}, {row}, {g};"));
                k.line(format!("setp.lt.u32 {row_ok}, {row}, {n};"));
                k.line(format!("and.pred {store0}, {row_ok}, {ok0};"));
                k.line(format!("and.pred {store1}, {row_ok}, {ok1};"));
                for (value, token, store) in [(v0, tok0, store0), (v1, tok1, store1)] {
                    k.line(format!("mad.lo.u32 {idx}, {token}, {n}, {row};"));
                    k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out_base};"));
                    k.line(format!("@{store} st.global.f32 [{addr}], {value};"));
                }
            }
        }
    }
    k.line("ret;");
    k.finish()
}

/// Why a shape is refused before any driver call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bf16GemmShapeRefusal {
    /// `K` is zero or not a multiple of 64.
    KNotAMultipleOf64(u32),
    /// `N` is zero or not a multiple of 16 (the kernel has no row guard).
    NNotAMultipleOf16(u32),
    NoTokens,
    /// `M * N` outputs or `M * K` activations overflow the kernel's 32-bit index.
    IndexOverflow,
    /// More token groups of eight than a grid's x extent holds.
    TooManyTokenGroups,
}

/// The launch of `bf16_gemm` for `K`, `N` and `M` (tokens), or the reason the shape is refused.
///
/// # Errors
/// [`Bf16GemmShapeRefusal`] naming the violated part of the kernel's contract.
pub fn launch_config(k: u32, n: u32, m: u32) -> Result<LaunchConfig, Bf16GemmShapeRefusal> {
    if k == 0 || !k.is_multiple_of(64) {
        return Err(Bf16GemmShapeRefusal::KNotAMultipleOf64(k));
    }
    if n == 0 || !n.is_multiple_of(16) {
        return Err(Bf16GemmShapeRefusal::NNotAMultipleOf16(n));
    }
    if m == 0 {
        return Err(Bf16GemmShapeRefusal::NoTokens);
    }
    if u64::from(m) * u64::from(n).max(u64::from(k)) > 1 << 32 {
        return Err(Bf16GemmShapeRefusal::IndexOverflow);
    }
    let groups = m.div_ceil(8);
    if groups > 2_147_483_647 {
        return Err(Bf16GemmShapeRefusal::TooManyTokenGroups);
    }
    Ok(LaunchConfig {
        grid: [groups, (n / 16).div_ceil(4 * TILES as u32), 1],
        block: [128, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The launch of [`bf16_gemm_grouped`] for `K`, `N` and `M`: block `(128, 1, 1)`, grid `(ceil(M / 32), ceil(N / 128),
/// 1)`, the shapes of [`launch_config`].
///
/// # Errors
/// [`Bf16GemmShapeRefusal`] naming the violated part of the kernel's contract.
pub fn launch_config_grouped(k: u32, n: u32, m: u32) -> Result<LaunchConfig, Bf16GemmShapeRefusal> {
    let mut config = launch_config(k, n, m)?;
    config.grid = [
        m.div_ceil(8 * GROUPED_GROUPS as u32),
        (n / 16).div_ceil(4 * GROUPED_TILES as u32),
        1,
    ];
    Ok(config)
}

/// Rounds an `f32` to BF16 bits, to nearest even (NaN stays a NaN).
#[must_use]
pub fn f32_to_bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    (rounded >> 16) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_are_refused_by_name() {
        assert_eq!(launch_config(5120, 248_320, 8).unwrap().grid, [1, 970, 1]);
        assert_eq!(
            launch_config(100, 16, 1),
            Err(Bf16GemmShapeRefusal::KNotAMultipleOf64(100))
        );
        assert_eq!(
            launch_config(64, 17, 1),
            Err(Bf16GemmShapeRefusal::NNotAMultipleOf16(17))
        );
        assert_eq!(
            launch_config(64, 16, 0),
            Err(Bf16GemmShapeRefusal::NoTokens)
        );
    }

    #[test]
    fn builds_with_an_exact_block() {
        let kernel = bf16_gemm(Target::Sm121a).unwrap();
        assert_eq!(kernel.descriptor.bounds.exact_block, Some([128, 1, 1]));
        assert!(kernel.image.text().contains("m16n8k16"));
        for target in [Target::Sm86, Target::Sm121a] {
            let grouped = bf16_gemm_grouped(target).unwrap();
            assert_eq!(grouped.descriptor.name, "bf16_gemm_g4");
            assert_eq!(
                grouped.image.text().matches("mma.sync").count(),
                2 * 4 * 4 * 2
            );
            assert!(!grouped.image.text().contains("cvt.rn.bf16x2.f32"));
            let round = round_rows_bf16(target).unwrap();
            assert!(round.image.text().contains("cvt.rn.bf16x2.f32"));
        }
        assert_eq!(
            launch_config_grouped(5120, 248_320, 32).unwrap().grid,
            [1, 1940, 1]
        );
        assert_eq!(launch_config_grouped(5120, 248_320, 33).unwrap().grid[0], 2);
        assert_eq!(round_rows_launch_config(0), None);
    }

    #[test]
    fn bf16_rounding_is_to_nearest_even() {
        assert_eq!(f32_to_bf16_bits(1.0), 0x3f80);
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3f80_8000)), 0x3f80); // tie to even (down)
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3f81_8000)), 0x3f82); // tie to even (up)
        assert_eq!(f32_to_bf16_bits(f32::from_bits(0x3f80_8001)), 0x3f81);
        assert!(f32::from_bits(u32::from(f32_to_bf16_bits(f32::NAN)) << 16).is_nan());
    }
}
