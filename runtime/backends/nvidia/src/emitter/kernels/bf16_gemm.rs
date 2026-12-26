// =============================================================================
// File: bf16_gemm.rs
// Description: The BF16 matrix product of the vocabulary head and the BF16 projections: weights are BF16 rows
//              `[N, K]`, activations are `f32` rows `[M, K]` rounded to BF16 (to nearest even) as they are
//              loaded, the product is the BF16 `mma` with `f32` accumulation. One warp a 16-weight-row x
//              8-token tile, `k` ascending in steps of 16 through one accumulator, no atomics; the split forms cut
//              the contraction into fixed runs summed in order (`bf16_gemm_split`, and the Stream engine's
//              `bf16_gemm_sliced` and `bf16_gemm_tiled` over the slices of `k_slices`).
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

/// The chunks of 64 `k` a warp of `bf16_gemm_sliced` has in flight (a ring of register sets). Its products are
/// memory-bound: four chunks read the GB10's memory 4 to 7 % faster than two at Gemma 4 31B's attention shapes (226 to
/// 234 against 217 to 221 GB/s, eight rows, read cold), the same bits at every depth. `bf16_gemm`'s four tiles a warp
/// spill at four (172 against 223 GB/s at the head), so it and the grouped products keep two.
const SLICED_CHUNKS_IN_FLIGHT: usize = 4;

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
    build(target, "bf16_gemm", TILES, 1, false, false, false, 1, 2)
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
        false,
        false,
        1,
        2,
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
        false,
        true,
        SPLITS,
        2,
    )
}

/// Builds `bf16_gemm_sliced` for `target`: [`bf16_gemm`] (activations `f32`, rounded in the warp) of one tile of 16 weight
/// rows a warp over **one slice of the contraction a block-plane** (`%ctaid.z` of `%nctaid.z` equal slices of
/// `K / 64 / slices` chunks, [`super::k_slices::k_slices`]): plane `z`'s chain of `mma` steps is [`bf16_gemm`]'s over its
/// slice from zero, written to plane `z` of `out` (`[slices][M][N]` `f32`); [`super::k_slices::sum_slices`] adds the
/// planes in ascending order. One slice writes `out` itself. A tile a warp gives a narrow product four times the warps of
/// [`bf16_gemm`]; the prompt form is [`bf16_gemm_tiled`], the same bits. Launch [`launch_config_sliced`].
///
/// # Errors
/// Only a builder error.
pub fn bf16_gemm_sliced(target: Target) -> Result<PtxKernel, EmitError> {
    build(
        target,
        "bf16_gemm_sliced",
        1,
        1,
        false,
        false,
        true,
        0,
        SLICED_CHUNKS_IN_FLIGHT,
    )
}

/// Builds `bf16_gemm_sliced_bf16` for `target`: [`bf16_gemm_sliced`] over activations already rounded to BF16 (`x`
/// BF16 rows `[M, K]`, [`round_rows_bf16`] or `cvt.rn.bf16.f32` of the `f32` rows). **The same bits**: every slice's
/// accumulator is the same chain of `mma` steps over the same weight and activation values. Launch
/// [`launch_config_sliced`].
///
/// # Errors
/// Only a builder error.
pub fn bf16_gemm_sliced_bf16(target: Target) -> Result<PtxKernel, EmitError> {
    build(
        target,
        "bf16_gemm_sliced_bf16",
        1,
        1,
        true,
        false,
        true,
        0,
        SLICED_CHUNKS_IN_FLIGHT,
    )
}

/// Builds `bf16_gemm_sliced_bf16_out` for `target`: [`bf16_gemm_sliced_bf16`] storing its finished `f32` outputs
/// rounded to BF16 (`cvt.rn.bf16.f32`, 2 bytes an output) in `out` (for single-slice launches; multi-slice launches
/// keep `f32` partial planes in `bf16_gemm_sliced_bf16` and finish with `sum_slices_bf16`). Launch
/// [`launch_config_sliced`].
///
/// # Errors
/// Only a builder error.
pub fn bf16_gemm_sliced_bf16_out(target: Target) -> Result<PtxKernel, EmitError> {
    build(
        target,
        "bf16_gemm_sliced_bf16_out",
        1,
        1,
        true,
        true,
        true,
        0,
        SLICED_CHUNKS_IN_FLIGHT,
    )
}

/// The launch of [`bf16_gemm_sliced`] for `K`, `N`, `M` and `slices`: block `(128, 1, 1)`, grid `(ceil(M / 8),
/// ceil(N / 64), slices)`.
///
/// # Errors
/// [`Bf16GemmShapeRefusal`] for the shapes of [`launch_config`], and a `slices` that does not divide `K / 64` or whose
/// planes' outputs pass 32 bits.
pub fn launch_config_sliced(
    k: u32,
    n: u32,
    m: u32,
    slices: u32,
) -> Result<LaunchConfig, Bf16GemmShapeRefusal> {
    let mut config = launch_config(k, n, m)?;
    if slices == 0
        || !(k / 64).is_multiple_of(slices)
        || u64::from(m) * u64::from(n) * u64::from(slices) > 1 << 32
    {
        return Err(Bf16GemmShapeRefusal::KNotAMultipleOf64(k));
    }
    config.grid = [m.div_ceil(8), (n / 16).div_ceil(4), slices];
    Ok(config)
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
#[allow(clippy::too_many_arguments)]
fn build(
    target: Target,
    name: &str,
    tiles: usize,
    groups: usize,
    bf16_x: bool,
    bf16_out: bool,
    tile_major: bool,
    splits: u32,
    depth: usize,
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

    // Weight pointers per tile. Tile-major ([`bf16_tile_major_repack`], the projections): tile `base / 16 + i` (clamped
    // to the last tile; its results are not stored) is `K / 64` blocks of 2 KB, a block a chunk of 64 `k`, and this
    // thread's 32 bytes of row `g` are at `128 g + 32 t` of the block, of row `g + 8` 1 KB on. Row-major (a head or a word table, read as released): rows (base + 16 i + g) and
    // (+8), clamped to the last row, at this thread's 32 bytes of each 64-element chunk. Activations at the token's
    // matching 64 bytes (32 of BF16).
    let (tx, r64) = (rd(&mut k), rd(&mut k));
    let row = r(&mut k);
    k.line(format!(
        "mul.wide.u32 {tx}, {t}, {};",
        if bf16_x { 32 } else { 64 }
    ));
    let mut wp: Vec<[Reg; 2]> = Vec::new();
    if tile_major {
        let lane16 = rd(&mut k);
        let (tile_at, last_tile, chunks_all) = (r(&mut k), r(&mut k), r(&mut k));
        k.line(format!("shr.u32 {chunks_all}, {kk}, 6;"));
        k.line(format!("shr.u32 {last_tile}, {last_row}, 4;"));
        k.line(format!("mul.lo.u32 {tile_at}, {t}, 32;"));
        k.line(format!("mad.lo.u32 {tile_at}, {g}, 128, {tile_at};"));
        k.line(format!("cvt.u64.u32 {lane16}, {tile_at};"));
        for i in 0..tiles {
            let pair = [rd(&mut k), rd(&mut k)];
            k.line(format!("shr.u32 {tile_at}, {base}, 4;"));
            k.line(format!("add.u32 {tile_at}, {tile_at}, {i};"));
            k.line(format!("min.u32 {tile_at}, {tile_at}, {last_tile};"));
            k.line(format!("mul.wide.u32 {r64}, {tile_at}, {chunks_all};"));
            k.line(format!("shl.b64 {r64}, {r64}, 11;"));
            k.line(format!("add.u64 {}, {w}, {r64};", pair[0]));
            k.line(format!("add.u64 {}, {}, {lane16};", pair[0], pair[0]));
            k.line(format!("add.u64 {}, {}, 1024;", pair[1], pair[0]));
            wp.push(pair);
        }
    } else {
        let (tw, row_bytes) = (rd(&mut k), rd(&mut k));
        k.line(format!("mul.wide.u32 {tw}, {t}, 32;"));
        k.line(format!("mul.wide.u32 {row_bytes}, {kk}, 2;"));
        let rowc = r(&mut k);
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
    }
    // a chunk on: a 2 KB block tile-major, 128 bytes of a row; a thread's second 16 bytes of a row 16 on either way
    let (w_step, w_hi) = if tile_major { (2048, 16) } else { (128, 16) };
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
    for _ in 0..depth.max(2) {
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
    if splits != 1 {
        // a split is a contiguous run of `steps / splits` chunks of 64; its pointers start there and its partial sum goes
        // to its own plane of the output (splits 0: as many as the grid's planes)
        if splits == 0 {
            let planes = r(&mut k);
            k.line(format!("mov.u32 {planes}, %nctaid.z;"));
            k.line(format!("div.u32 {steps}, {steps}, {planes};"));
        } else {
            k.line(format!("div.u32 {steps}, {steps}, {splits};"));
        }
        let (z, off, off_x, plane) = (r(&mut k), rd(&mut k), rd(&mut k), rd(&mut k));
        k.line(format!("mov.u32 {z}, %ctaid.z;"));
        k.line(format!("mul.lo.u32 {tmp_split}, {z}, {steps};"));
        k.line(format!("mul.wide.u32 {off}, {tmp_split}, {w_step};"));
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
        k.line(format!(
            "mul.lo.u64 {plane}, {plane}, {};",
            if bf16_out { 2 } else { 4 }
        ));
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
                    "{pre}ld.global.v4.u32 {{{}, {}, {}, {}}}, [{ptr}+{w_hi}];",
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
                k.line(format!("{pre}add.u64 {ptr}, {ptr}, {w_step};"));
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
    // A ring of `depth` register sets: chunks i + 1 .. i + depth - 1 are in flight while chunk i computes (each issued
    // where the slice still has it). Every accumulator's chain is the same steps in the same order.
    let depth = sets.len();
    for (ahead, set) in sets.iter().enumerate().take(depth - 1) {
        if ahead == 0 {
            loads(&mut k, set, None);
        } else {
            k.line(format!("setp.gt.u32 {more}, {steps}, {ahead};"));
            loads(&mut k, set, Some(more));
        }
    }
    k.label("LOOP")?;
    for j in 0..depth {
        k.line(format!("setp.gt.u32 {more}, {steps}, {};", depth - 1));
        loads(&mut k, &sets[(j + depth - 1) % depth], Some(more));
        compute(&mut k, &sets[j])?;
        k.line(format!("sub.u32 {steps}, {steps}, 1;"));
        k.line(format!("setp.eq.u32 {again}, {steps}, 0;"));
        if j + 1 == depth {
            k.line(format!("@!{again} bra LOOP;"));
        } else {
            k.line(format!("@{again} bra DONE;"));
        }
    }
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
                let out_half = bf16_out.then(|| k.reg(RegClass::B16));
                for (value, token, store) in [(v0, tok0, store0), (v1, tok1, store1)] {
                    k.line(format!("mad.lo.u32 {idx}, {token}, {n}, {row};"));
                    if let Some(half) = out_half {
                        k.line(format!("mad.wide.u32 {addr}, {idx}, 2, {out_base};"));
                        k.line(format!("cvt.rn.bf16.f32 {half}, {value};"));
                        k.line(format!("@{store} st.global.b16 [{addr}], {half};"));
                    } else {
                        k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out_base};"));
                        k.line(format!("@{store} st.global.f32 [{addr}], {value};"));
                    }
                }
            }
        }
    }
    k.line("ret;");
    k.finish()
}

/// A staged row's pitch in the shared memory of [`bf16_gemm_tiled`]'s 32-row blocks (a weight row's or a token's 64 BF16
/// of a chunk, 128 bytes, and 16 of padding): the eight rows a quarter of a warp reads at once fall in distinct banks.
/// The 128 x 128 block swizzles its 128-byte rows instead ([`TiledBlock::pitch`]).
#[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))] // the engine that runs it is Linux and Windows only
const TILED_PITCH: u32 = 144;
/// Chunks of 64 `k` in the ring of [`bf16_gemm_tiled`]'s 32-row blocks: three in flight ahead of the products. The
/// 128 x 128 block keeps three ([`TiledBlock::stages`]).
#[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))] // the engine that runs it is Linux and Windows only
const TILED_STAGES: u32 = 4;

/// **The block shapes of [`bf16_gemm_tiled`]**: weight rows by tokens a block, every one the same bits for a row
/// (`card::the_tiled_product_is_the_plain_products_bits_at_every_row_count`). Measured on the GB10 at 128 rows (the
/// Stream engine's prompt pass; weights and activations in L2), against `bf16_gemm`'s 72 to 75, 42 to 48, 21, 14 and
/// 11 us for `k x n` 8192 x 272, 256 x 8192, 2048 x 512, 2048 x 128 and 2048 x 32: 32 x 32 answers 38 to 41, 32, 16 to
/// 17, 8 and 8 us, 32 x 16 answers 60, 43, 21 to 22, 8 and 6 (`round_rows_bf16` of the activations 2 to 6 us more, once
/// for every product of one input). A wide product (`n` 2,048 or more) takes 128 x 128: Gemma 4 31B's attention products
/// at 2,048 rows run 65 to 68 TFLOP/s in it where a 64 x 64 block of four warps ran 16 to 35 (the card's `mma` alone
/// 125, `f16_mma_peak`): the 64 x 64 block's ring of four chunks of 144-byte rows (73.7 KB) left one block of four
/// warps a multiprocessor, its warps waiting on their copies (8 % occupancy, `ncu`), and the products of a long
/// contraction read their tokens from memory at every wave; at 128 to 1,024 rows of the 31B's query 1.2 to 1.9x the 64
/// x 64 block, and at the Stream engine's 256 x 8192 the same or faster. Diagnostic figures of
/// `card::the_tiled_products_time_at_a_prompt_pass`; the evidence is
/// `evidence/TF-P02-104/gb10-gemma4-31b-nvfp4-bf16-tile-20261212.md`.
#[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))] // the engine that runs it is Linux and Windows only
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TiledBlock {
    /// 32 weight rows by 16 tokens: a warp one tile by one group.
    Rows32Tokens16,
    /// 32 weight rows by 32 tokens: a warp one tile by two groups.
    Rows32Tokens32,
    /// 64 weight rows by 64 tokens: a warp two tiles by four groups, its rows swizzled, a ring of three chunks in 48 KB,
    /// so two blocks fit a multiprocessor's shared memory.
    Rows64Tokens64,
    /// 128 weight rows by 128 tokens: eight warps, each two tiles by eight groups, its rows swizzled
    /// ([`Self::pitch`]) so a ring of three chunks fits a block's shared memory.
    Rows128Tokens128,
}

#[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))] // the engine that runs it is Linux and Windows only
impl TiledBlock {
    pub const ALL: [Self; 4] = [
        Self::Rows32Tokens16,
        Self::Rows32Tokens32,
        Self::Rows64Tokens64,
        Self::Rows128Tokens128,
    ];

    /// The block a product of `n` weight rows over `m` tokens takes (the measurements of the type's doc): the widest
    /// matrices (`n` 2,048 or more: the gated residual's `up`, a Gemma 4 release's `BF16` attention) the 128 x 128
    /// block, the narrowest (the recurrence gates, `n` 32 or 64) the 32 x 16 block, every other the 32 x 32 block, and on
    /// sm_86 a larger one once the product's output fills the card with it: 64 x 64 from 2^17 values, 128 x 128 from 2^20.
    /// The tokens choose the block, never a bit: every block answers the same bits
    /// (`card::the_tiled_product_is_the_plain_products_bits_at_every_row_count`,
    /// `k_slices`' `a_wide_passes_blocks_are_the_narrow_passes_bits`).
    #[must_use]
    pub const fn of(target: Target, n: u32, m: u32) -> Self {
        let values = n as u64 * m as u64;
        if n >= 2048 {
            Self::Rows128Tokens128
        } else if n <= 64 {
            Self::Rows32Tokens16
        } else if !matches!(target, Target::Sm86) || values < 1 << 17 {
            Self::Rows32Tokens32
        } else if values < 1 << 20 {
            Self::Rows64Tokens64
        } else {
            Self::Rows128Tokens128
        }
    }

    /// Tiles of 16 rows a warp, groups of 8 tokens a warp, warps along the rows, warps along the tokens.
    const fn warps(self) -> (usize, usize, u32, u32) {
        match self {
            Self::Rows32Tokens16 => (1, 1, 2, 2),
            Self::Rows32Tokens32 => (1, 2, 2, 2),
            Self::Rows64Tokens64 => (2, 4, 2, 2),
            Self::Rows128Tokens128 => (2, 8, 4, 2),
        }
    }

    /// Threads a block: a warp a tile column of its warps.
    #[must_use]
    pub const fn threads(self) -> u32 {
        let (_, _, wr, wc) = self.warps();
        32 * wr * wc
    }

    /// Weight rows a block computes.
    #[must_use]
    pub const fn rows(self) -> u32 {
        let (wt, _, wr, _) = self.warps();
        16 * wt as u32 * wr
    }

    /// Tokens a block computes.
    #[must_use]
    pub const fn tokens(self) -> u32 {
        let (_, wg, _, wc) = self.warps();
        8 * wg as u32 * wc
    }

    /// The chunks of 64 `k` in the block's ring.
    #[must_use]
    pub const fn stages(self) -> u32 {
        match self {
            Self::Rows32Tokens16 | Self::Rows32Tokens32 => TILED_STAGES,
            Self::Rows64Tokens64 | Self::Rows128Tokens128 => 3,
        }
    }

    /// A staged row's pitch in shared memory: [`TILED_PITCH`], or a chunk's 128 bytes alone where the block places
    /// each row's eight 16-byte pieces by the row's low three bits (piece `p` of row `r` at `p ^ (r & 7)`), which keeps
    /// the eight rows a quarter of a warp reads in distinct banks without the padding.
    #[must_use]
    pub const fn pitch(self) -> u32 {
        if self.swizzled() { 128 } else { TILED_PITCH }
    }

    /// Whether the block's rows are placed by [`Self::pitch`]'s swizzle.
    #[must_use]
    pub const fn swizzled(self) -> bool {
        matches!(self, Self::Rows64Tokens64 | Self::Rows128Tokens128)
    }

    /// The dynamic shared memory of a block: [`Self::stages`] chunks of its rows and tokens.
    #[must_use]
    pub const fn shared_bytes(self) -> u32 {
        self.stages() * (self.rows() + self.tokens()) * self.pitch()
    }
}

/// The launch of [`bf16_gemm_tiled`] of `block` for `K`, `N` and `M`: block `(128, 1, 1)`, grid `(ceil(M / tokens),
/// ceil(N / rows), 1)` (token blocks fastest), the dynamic shared memory of [`TiledBlock::shared_bytes`]; the shapes of
/// [`launch_config`].
///
/// # Errors
/// [`Bf16GemmShapeRefusal`] naming the violated part of the kernel's contract.
#[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))] // the engine that runs it is Linux and Windows only
pub(crate) fn launch_config_tiled(
    k: u32,
    n: u32,
    m: u32,
    block: TiledBlock,
) -> Result<LaunchConfig, Bf16GemmShapeRefusal> {
    let mut config = launch_config(k, n, m)?;
    config.grid = [m.div_ceil(block.tokens()), n.div_ceil(block.rows()), 1];
    config.block = [block.threads(), 1, 1];
    config.dynamic_shared_bytes = block.shared_bytes();
    Ok(config)
}

/// Builds `bf16_gemm_tiled_r{rows}_t{tokens}` for `target` and `block`: **the prompt form of [`bf16_gemm_sliced`], the
/// same bits for every row**, over activations already rounded to BF16 (`x` BF16 rows `[M, K]`, [`round_rows_bf16`] of
/// the `f32` rows, as for [`bf16_gemm_grouped`]); parameters `w`, `x`, `out`, `k`, `n`, `m` and the shape contract are
/// [`bf16_gemm`]'s, then `slice`, the chunks of 64 of a slice of the contraction ([`super::k_slices::k_slices`]; `k / 64`
/// is one slice, [`bf16_gemm`]'s product). A block of four or eight warps, each `wt` tiles of 16 weight rows by `wg` groups
/// of 8 tokens ([`TiledBlock`]), copies its weight rows and its tokens' rows 64 `k` at a time into a ring of
/// [`TiledBlock::stages`] chunks of shared memory (`cp.async`, all but one in flight ahead of the products), each row at
/// [`TiledBlock::pitch`]. Each thread then
/// reads from shared memory what [`bf16_gemm`] reads from memory (its 32 bytes `16 t .. 16 t + 15` of each weight row
/// and of each token of the chunk) and runs the same four `mma.m16n8k16` steps over them, so every slice's accumulator
/// is the same chain over the same operands in the same order: a weight row is still row `g` or `g + 8` of a tile that
/// starts at a multiple of 16, a token column `g` of a group that starts at a multiple of 8, and the activations are
/// rounded by the same `cvt.rn.bf16x2.f32`. At a slice's end its chain is added to the output's running total, which
/// starts at `-0` (the identity of the addition) and takes the slices in ascending order, and starts again from zero:
/// every output is [`bf16_gemm_sliced`]'s planes summed by [`super::k_slices::sum_slices`], bit for bit. Launch
/// [`launch_config_tiled`]; `slice` divides `k / 64`.
///
/// # Errors
/// Only a builder error.
#[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))] // the engine that runs it is Linux and Windows only
pub(crate) fn bf16_gemm_tiled(target: Target, block: TiledBlock) -> Result<PtxKernel, EmitError> {
    build_tiled(target, block, false)
}

/// Builds `bf16_gemm_tiled_r{rows}_t{tokens}_bf16`: [`bf16_gemm_tiled`] storing its finished `f32` outputs rounded to
/// BF16 (`cvt.rn.bf16.f32`, 2 bytes an output) in `out`. Launch [`launch_config_tiled`].
///
/// # Errors
/// Only a builder error.
#[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))] // the engine that runs it is Linux and Windows only
pub(crate) fn bf16_gemm_tiled_bf16(
    target: Target,
    block: TiledBlock,
) -> Result<PtxKernel, EmitError> {
    build_tiled(target, block, true)
}

#[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))] // the engine that runs it is Linux and Windows only
#[allow(clippy::too_many_lines)]
fn build_tiled(target: Target, block: TiledBlock, bf16_out: bool) -> Result<PtxKernel, EmitError> {
    let (wt, wg, wr, wc) = block.warps();
    let threads = 32 * wr * wc;
    let (tn, tm) = (block.rows(), block.tokens());
    let stages = block.stages();
    let pitch = block.pitch();
    let swizzled = block.swizzled();
    let stage = (tn + tm) * pitch;
    let x_area = tn * pitch;
    let suffix = if bf16_out { "_bf16" } else { "" };
    let mut k = KernelBuilder::new(target, &format!("bf16_gemm_tiled_r{tn}_t{tm}{suffix}"))?;
    k.exact_block([threads, 1, 1])?;
    k.shared(0, block.shared_bytes());
    for name in ["w", "x", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m", "slice"] {
        k.param(name, ArgKind::U32)?;
    }
    let (w, x, out) = (k.ld_param("w")?, k.ld_param("x")?, k.ld_param("out")?);
    let (kk, n, m) = (k.ld_param("k")?, k.ld_param("n")?, k.ld_param("m")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);

    let (tid, wid, g, t, wri, wci, row0, tok0, steps, sbase, last_row, one_less) = (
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
    let (q32, at, issued, put, cur) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (ahead, wrap) = (p(&mut k), p(&mut k));
    let wide = rd(&mut k);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("shr.u32 {g}, {tid}, 2;"));
    k.line(format!("and.b32 {g}, {g}, 7;"));
    k.line(format!("and.b32 {t}, {tid}, 3;"));
    k.line(format!("rem.u32 {wri}, {wid}, {wr};"));
    k.line(format!("div.u32 {wci}, {wid}, {wr};"));
    // token blocks fastest across the grid (as `bf16_gemm`): the blocks that read one block of weight rows run together
    k.line(format!("mov.u32 {row0}, %ctaid.y;"));
    k.line(format!("mul.lo.u32 {row0}, {row0}, {tn};"));
    k.line(format!("mov.u32 {tok0}, %ctaid.x;"));
    k.line(format!("mul.lo.u32 {tok0}, {tok0}, {tm};"));
    k.line(format!("shr.u32 {steps}, {kk}, 6;"));
    k.line(format!("mov.u32 {sbase}, smem;"));
    k.line(format!("sub.u32 {last_row}, {n}, 1;"));
    k.line(format!("sub.u32 {one_less}, {m}, 1;"));

    // A thread's copies: piece q of the weight rows (row q / 8, its 16 bytes q % 8 of the chunk's 128), clamped to the
    // last row, and of the tokens (token q / 8 the same), clamped to the last token (their outputs are not stored); each
    // the global address of the next chunk to copy and its place in a stage.
    let (piece, low) = (r(&mut k), r(&mut k));
    let mut pieces: Vec<(Reg, Reg, u32)> = Vec::new();
    for (base, count, first, last, area) in
        [(w, tn, row0, last_row, 0), (x, tm, tok0, one_less, x_area)]
    {
        for s in 0..8 * count / threads {
            let (ptr, place) = (rd(&mut k), r(&mut k));
            k.line(format!("add.u32 {q32}, {tid}, {};", threads * s));
            k.line(format!("shr.u32 {at}, {q32}, 3;"));
            k.line(format!("mad.lo.u32 {place}, {at}, {pitch}, {sbase};"));
            if area > 0 {
                k.line(format!("add.u32 {place}, {place}, {area};"));
            }
            // the piece's place in its row: `q % 8`, or swizzled by the row's low bits
            k.line(format!("and.b32 {piece}, {q32}, 7;"));
            if swizzled {
                k.line(format!("and.b32 {low}, {at}, 7;"));
                k.line(format!("xor.b32 {piece}, {piece}, {low};"));
            }
            k.line(format!("mad.lo.u32 {place}, {piece}, 16, {place};"));
            k.line(format!("add.u32 {at}, {at}, {first};"));
            k.line(format!("min.u32 {at}, {at}, {last};"));
            if area == 0 {
                // the weights tile-major ([`bf16_tile_major_repack`]): row `at`'s tile is `K / 64` blocks of 2 KB, its
                // piece `p` (the row's 16 bytes `16 p` of the chunk) at `128 (at % 16) + 16 p`; a chunk on is 2 KB on
                k.line(format!("shr.u32 {piece}, {at}, 4;"));
                k.line(format!("mul.wide.u32 {wide}, {piece}, {steps};"));
                k.line(format!("shl.b64 {wide}, {wide}, 11;"));
                k.line(format!("add.u64 {ptr}, {base}, {wide};"));
                k.line(format!("and.b32 {low}, {at}, 15;"));
                k.line(format!("and.b32 {piece}, {q32}, 7;"));
                k.line(format!("shl.b32 {piece}, {piece}, 4;"));
                k.line(format!("mad.lo.u32 {low}, {low}, 128, {piece};"));
                k.line(format!("cvt.u64.u32 {wide}, {low};"));
                k.line(format!("add.u64 {ptr}, {ptr}, {wide};"));
                pieces.push((ptr, place, 2048));
            } else {
                k.line(format!("mul.wide.u32 {wide}, {at}, {kk};"));
                k.line(format!("shl.b64 {wide}, {wide}, 1;"));
                k.line(format!("add.u64 {ptr}, {base}, {wide};"));
                k.line(format!("and.b32 {at}, {q32}, 7;"));
                k.line(format!("mad.wide.u32 {ptr}, {at}, 16, {ptr};"));
                pieces.push((ptr, place, 128));
            }
        }
    }
    // Copies the next chunk (where one is left) into the stage at `put` and moves on; one commit group either way.
    let issue = |k: &mut KernelBuilder| {
        k.line(format!("setp.lt.u32 {ahead}, {issued}, {steps};"));
        for &(ptr, place, on) in &pieces {
            k.line(format!("add.u32 {at}, {put}, {place};"));
            k.line(format!(
                "@{ahead} cp.async.cg.shared.global [{at}], [{ptr}], 16;"
            ));
            k.line(format!("@{ahead} add.u64 {ptr}, {ptr}, {on};"));
        }
        k.line("cp.async.commit_group;");
        k.line(format!("add.u32 {issued}, {issued}, 1;"));
        k.line(format!("add.u32 {put}, {put}, {stage};"));
        k.line(format!("setp.eq.u32 {wrap}, {put}, {};", stages * stage));
        k.line(format!("@{wrap} mov.u32 {put}, 0;"));
    };

    // The fragments' shared addresses in a stage: tile i's row g (row g + 8 is 8 pitches on), group q's token g, each
    // a row's start; this thread's 32 bytes are its pieces 2 t and 2 t + 1, at `first` and `second` in a row (every row
    // it reads is g modulo 8, so one swizzle serves them all).
    let (first, second) = (r(&mut k), r(&mut k));
    k.line(format!("shl.b32 {first}, {t}, 1;"));
    k.line(format!("add.u32 {second}, {first}, 1;"));
    if swizzled {
        k.line(format!("xor.b32 {first}, {first}, {g};"));
        k.line(format!("xor.b32 {second}, {second}, {g};"));
    }
    k.line(format!("shl.b32 {first}, {first}, 4;"));
    k.line(format!("shl.b32 {second}, {second}, 4;"));
    let mut a_at = Vec::new();
    for i in 0..wt {
        let a = r(&mut k);
        k.line(format!("mad.lo.u32 {a}, {wri}, {}, {g};", 16 * wt));
        k.line(format!("add.u32 {a}, {a}, {};", 16 * i));
        k.line(format!("mad.lo.u32 {a}, {a}, {pitch}, {sbase};"));
        a_at.push(a);
    }
    let mut b_at = Vec::new();
    for q in 0..wg {
        let b = r(&mut k);
        k.line(format!("mad.lo.u32 {b}, {wci}, {}, {g};", 8 * wg));
        k.line(format!("add.u32 {b}, {b}, {};", 8 * q));
        k.line(format!("mad.lo.u32 {b}, {b}, {pitch}, {sbase};"));
        b_at.push(b);
    }
    let c: Vec<Vec<[Reg; 4]>> = (0..wg)
        .map(|_| {
            (0..wt)
                .map(|_| [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)])
                .collect()
        })
        .collect();
    for acc in c.iter().flatten() {
        for reg in acc {
            k.line(format!("mov.b32 {reg}, 0f00000000;"));
        }
    }
    // tile i: rows g and g + 8, group q: token g; eight words each, word j the BF16 pair of elements 2 j, 2 j + 1 of the
    // thread's sixteen
    let a_words: Vec<[[Reg; 8]; 2]> = (0..wt)
        .map(|_| {
            [
                std::array::from_fn(|_| r(&mut k)),
                std::array::from_fn(|_| r(&mut k)),
            ]
        })
        .collect();
    let b_words: Vec<[Reg; 8]> = (0..wg)
        .map(|_| std::array::from_fn(|_| r(&mut k)))
        .collect();
    let (a_cur, b_cur, cur2) = (r(&mut k), r(&mut k), r(&mut k));
    // each output's running total over the slices (from `-0`), the chunks left in the slice
    let slice = k.ld_param("slice")?;
    let totals: Vec<Vec<[Reg; 4]>> = (0..wg)
        .map(|_| {
            (0..wt)
                .map(|_| [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)])
                .collect()
        })
        .collect();
    for reg in totals.iter().flatten().flatten() {
        k.line(format!("mov.b32 {reg}, 0f80000000;"));
    }
    let left = r(&mut k);
    k.line(format!("mov.u32 {left}, {slice};"));

    k.line(format!("mov.u32 {issued}, 0;"));
    k.line(format!("mov.u32 {put}, 0;"));
    k.line(format!("mov.u32 {cur}, 0;"));
    for _ in 0..stages - 1 {
        issue(&mut k);
    }
    k.label("CHUNK")?;
    // the chunk at `cur` has landed for every thread, and every thread is done with the stage the next copy takes
    k.line(format!("cp.async.wait_group {};", stages - 2));
    k.line("bar.sync 0;");
    issue(&mut k);
    let quad = |k: &mut KernelBuilder, regs: &[Reg], at: Reg, offset: u32| {
        k.line(format!(
            "ld.shared.v4.u32 {{{}, {}, {}, {}}}, [{at}+{offset}];",
            regs[0], regs[1], regs[2], regs[3]
        ));
    };
    for (rows, &a) in a_words.iter().zip(&a_at) {
        k.line(format!("add.u32 {a_cur}, {a}, {cur};"));
        k.line(format!("add.u32 {cur2}, {a_cur}, {second};"));
        k.line(format!("add.u32 {a_cur}, {a_cur}, {first};"));
        for (half, row) in rows.iter().enumerate() {
            let offset = 8 * pitch * half as u32;
            quad(&mut k, &row[..4], a_cur, offset);
            quad(&mut k, &row[4..], cur2, offset);
        }
    }
    for (token, &b) in b_words.iter().zip(&b_at) {
        k.line(format!("add.u32 {b_cur}, {b}, {cur};"));
        k.line(format!("add.u32 {cur2}, {b_cur}, {second};"));
        k.line(format!("add.u32 {b_cur}, {b_cur}, {first};"));
        quad(&mut k, &token[..4], b_cur, x_area);
        quad(&mut k, &token[4..], cur2, x_area);
    }
    // step s: elements 4 s .. 4 s + 3 of the thread's sixteen, the words 2 s, 2 s + 1 of each row and token
    for (q, token) in b_words.iter().enumerate() {
        for s in 0..4 {
            let b = [token[2 * s], token[2 * s + 1]];
            for (i, rows) in a_words.iter().enumerate() {
                let a = [
                    rows[0][2 * s],
                    rows[1][2 * s],
                    rows[0][2 * s + 1],
                    rows[1][2 * s + 1],
                ];
                k.mma_bf16_m16n8k16(c[q][i], a, b)?;
            }
        }
    }
    // the slice's last chunk: its chains join the totals in order and start again from zero
    k.line(format!("sub.u32 {left}, {left}, 1;"));
    k.line(format!("setp.ne.u32 {wrap}, {left}, 0;"));
    k.line(format!("@{wrap} bra SLICED;"));
    for (total, accs) in totals.iter().flatten().zip(c.iter().flatten()) {
        for (t_reg, a_reg) in total.iter().zip(accs) {
            k.line(format!("add.rn.f32 {t_reg}, {t_reg}, {a_reg};"));
            k.line(format!("mov.b32 {a_reg}, 0f00000000;"));
        }
    }
    k.line(format!("mov.u32 {left}, {slice};"));
    k.label("SLICED")?;
    k.line(format!("add.u32 {cur}, {cur}, {stage};"));
    k.line(format!("setp.eq.u32 {wrap}, {cur}, {};", stages * stage));
    k.line(format!("@{wrap} mov.u32 {cur}, 0;"));
    k.line(format!("sub.u32 {steps}, {steps}, 1;"));
    k.line(format!("sub.u32 {issued}, {issued}, 1;"));
    k.line(format!("setp.ne.u32 {ahead}, {steps}, 0;"));
    k.line(format!("@{ahead} bra CHUNK;"));

    // out[token][row]: c0, c1 row g, tokens 2 t, 2 t + 1; c2, c3 row g + 8 of each tile.
    let (tk0, tk1, row, idx) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (ok0, ok1, row_ok, store0, store1) =
        (p(&mut k), p(&mut k), p(&mut k), p(&mut k), p(&mut k));
    let addr = rd(&mut k);
    for (q, accs) in totals.iter().enumerate() {
        k.line(format!("mad.lo.u32 {tk0}, {wci}, {}, {tok0};", 8 * wg));
        k.line(format!("add.u32 {tk0}, {tk0}, {};", 8 * q));
        k.line(format!("mad.lo.u32 {tk0}, {t}, 2, {tk0};"));
        k.line(format!("add.u32 {tk1}, {tk0}, 1;"));
        k.line(format!("setp.lt.u32 {ok0}, {tk0}, {m};"));
        k.line(format!("setp.lt.u32 {ok1}, {tk1}, {m};"));
        for (i, acc) in accs.iter().enumerate() {
            for (half, (v0, v1)) in [(acc[0], acc[1]), (acc[2], acc[3])].into_iter().enumerate() {
                k.line(format!("mad.lo.u32 {row}, {wri}, {}, {row0};", 16 * wt));
                k.line(format!("add.u32 {row}, {row}, {};", 16 * i + 8 * half));
                k.line(format!("add.u32 {row}, {row}, {g};"));
                k.line(format!("setp.lt.u32 {row_ok}, {row}, {n};"));
                k.line(format!("and.pred {store0}, {row_ok}, {ok0};"));
                k.line(format!("and.pred {store1}, {row_ok}, {ok1};"));
                let out_half = bf16_out.then(|| k.reg(RegClass::B16));
                for (value, token, store) in [(v0, tk0, store0), (v1, tk1, store1)] {
                    k.line(format!("mad.lo.u32 {idx}, {token}, {n}, {row};"));
                    if let Some(half) = out_half {
                        k.line(format!("mad.wide.u32 {addr}, {idx}, 2, {out};"));
                        k.line(format!("cvt.rn.bf16.f32 {half}, {value};"));
                        k.line(format!("@{store} st.global.b16 [{addr}], {half};"));
                    } else {
                        k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
                        k.line(format!("@{store} st.global.f32 [{addr}], {value};"));
                    }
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

/// **A BF16 matrix's tile-major layout**, the one every BF16 product reads (`[N, K]` rows as released, `N` a multiple
/// of 16, `K` of 64): tile `r` (rows `16 r .. 16 r + 15`) is `K / 64` blocks of 2 KB, block `c` the chunk `64 c .. 64 c +
/// 63`, holding at `128 i` the chunk's 128 bytes of row `16 r + i`. A decode warp's chunk is one contiguous 2 KB read
/// (row-major, its 16 rows were 128 bytes each `2 K` apart) and a prompt block's copy keeps the row-major copy's lines:
/// a 128-byte global line is one row's piece of the chunk, written whole to its row of the stage (the lanes' order of
/// a first version, a thread's 32 bytes contiguous, split every line over two rows: a third of the sectors and half the
/// shared wavefronts in excess, the prompt product 27 % slower). The same bytes, placed; a product's operands, and so
/// its bits, are the row-major product's.
///
/// # Panics
/// If `n` is not a multiple of 16, `k` of 64, or `rows` is not `n * k * 2` bytes.
#[must_use]
pub fn bf16_tile_major_repack(rows: &[u8], n: usize, k: usize) -> Vec<u8> {
    assert!(n.is_multiple_of(16) && k.is_multiple_of(64) && rows.len() == n * k * 2);
    let chunks = k / 64;
    let mut out = vec![0u8; rows.len()];
    for tile in 0..n / 16 {
        for chunk in 0..chunks {
            let block = (tile * chunks + chunk) * 2048;
            for i in 0..16 {
                let from = (tile * 16 + i) * k * 2 + chunk * 128;
                let to = block + i * 128;
                out[to..to + 128].copy_from_slice(&rows[from..from + 128]);
            }
        }
    }
    out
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
            let sliced_bf16 = bf16_gemm_sliced_bf16(target).unwrap();
            assert_eq!(sliced_bf16.descriptor.name, "bf16_gemm_sliced_bf16");
            assert!(!sliced_bf16.image.text().contains("cvt.rn.bf16x2.f32"));
            assert!(sliced_bf16.image.text().contains("m16n8k16"));
            let sliced_bf16_out = bf16_gemm_sliced_bf16_out(target).unwrap();
            assert_eq!(sliced_bf16_out.descriptor.name, "bf16_gemm_sliced_bf16_out");
            assert!(sliced_bf16_out.image.text().contains("cvt.rn.bf16.f32"));
            assert!(sliced_bf16_out.image.text().contains("st.global.b16"));
            let tiled_bf16 = bf16_gemm_tiled_bf16(target, TiledBlock::Rows128Tokens128).unwrap();
            assert_eq!(tiled_bf16.descriptor.name, "bf16_gemm_tiled_r128_t128_bf16");
            assert!(tiled_bf16.image.text().contains("cvt.rn.bf16.f32"));
            assert!(tiled_bf16.image.text().contains("st.global.b16"));
        }
        assert_eq!(
            launch_config_grouped(5120, 248_320, 32).unwrap().grid,
            [1, 1940, 1]
        );
        assert_eq!(launch_config_grouped(5120, 248_320, 33).unwrap().grid[0], 2);
        assert_eq!(round_rows_launch_config(0), None);
    }

    /// The tiled prompt product builds for every target and block with `bf16_gemm`'s parameters, runs the same `mma`
    /// and rounds nothing (its activations are rounded already), and launches over the pass's tokens and the rows.
    #[test]
    fn the_tiled_product_builds_with_its_names_and_launch_shapes() {
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            for block in TiledBlock::ALL {
                let kernel = bf16_gemm_tiled(target, block).unwrap();
                assert_eq!(
                    kernel.descriptor.name,
                    format!("bf16_gemm_tiled_r{}_t{}", block.rows(), block.tokens())
                );
                let names: Vec<&str> = kernel
                    .descriptor
                    .args
                    .iter()
                    .map(|a| a.name.as_str())
                    .collect();
                assert_eq!(names, ["w", "x", "out", "k", "n", "m", "slice"]);
                assert_eq!(
                    kernel.descriptor.bounds.exact_block,
                    Some([block.threads(), 1, 1])
                );
                assert_eq!(
                    kernel.descriptor.bounds.max_dynamic_shared_bytes,
                    block.shared_bytes()
                );
                assert_eq!(kernel.descriptor.bounds.max_local_bytes, 0);
                let text = kernel.image.text();
                let (wt, wg, _, _) = block.warps();
                assert_eq!(
                    text.matches("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32")
                        .count(),
                    4 * wt * wg
                );
                assert!(!text.contains("cvt.rn.bf16x2.f32"));
                assert!(text.contains("cp.async.cg.shared.global"));
            }
        }
        for m in [16, 128, 2048] {
            for n in [128, 272, 512] {
                assert_eq!(
                    TiledBlock::of(Target::Sm121a, n, m),
                    TiledBlock::Rows32Tokens32
                );
            }
            for target in [Target::Sm86, Target::Sm121a] {
                assert_eq!(
                    TiledBlock::of(target, 8192, m),
                    TiledBlock::Rows128Tokens128
                );
                assert_eq!(TiledBlock::of(target, 32, m), TiledBlock::Rows32Tokens16);
            }
        }
        for (n, m, block) in [
            (272, 128, TiledBlock::Rows32Tokens32),
            (272, 512, TiledBlock::Rows64Tokens64),
            (272, 2048, TiledBlock::Rows64Tokens64),
            (128, 512, TiledBlock::Rows32Tokens32),
            (128, 1024, TiledBlock::Rows64Tokens64),
            (512, 256, TiledBlock::Rows64Tokens64),
            (512, 2048, TiledBlock::Rows128Tokens128),
        ] {
            assert_eq!(TiledBlock::of(Target::Sm86, n, m), block, "{n} x {m}");
        }
        let c = launch_config_tiled(2048, 512, 128, TiledBlock::Rows32Tokens32).unwrap();
        assert_eq!(c.grid, [4, 16, 1]);
        assert_eq!(c.block, [128, 1, 1]);
        assert_eq!(c.dynamic_shared_bytes, 4 * 64 * 144);
        let c = launch_config_tiled(256, 8192, 129, TiledBlock::Rows128Tokens128).unwrap();
        assert_eq!(c.grid, [2, 64, 1]);
        assert_eq!(c.block, [256, 1, 1]);
        assert_eq!(c.dynamic_shared_bytes, 3 * 256 * 128);
        assert_eq!(
            launch_config_tiled(8192, 272, 1, TiledBlock::Rows32Tokens16)
                .unwrap()
                .grid,
            [1, 9, 1]
        );
        assert_eq!(
            launch_config_tiled(100, 16, 1, TiledBlock::Rows32Tokens32),
            Err(Bf16GemmShapeRefusal::KNotAMultipleOf64(100))
        );
        assert_eq!(
            launch_config_tiled(64, 16, 0, TiledBlock::Rows32Tokens32),
            Err(Bf16GemmShapeRefusal::NoTokens)
        );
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

/// **Card tests**: [`bf16_gemm_tiled`] of every block over [`round_rows_bf16`]'s activations, the contraction one slice,
/// against [`bf16_gemm`] bit for bit (the slices of `k_slices` are held by its own card tests). Run: `cargo test --release -p tenta-backend-nvidia --features nvidia --lib bf16_gemm::card -- --ignored
/// --nocapture --test-threads=1`.
#[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
mod card {
    use super::*;
    use crate::driver::{Arg, Card, DeviceBuffer, Driver, Function};
    use crate::engine::load_kernel;
    use std::sync::Arc;

    /// The Stream engine's products: the QSA indexer's (`k` 2,048 to 512 and 128), the gated residual's
    /// `down_inject` (8,192 to 260 rows padded to 272) and `up` (256 to 8,192), the recurrence gates (2,048 to 32).
    const SHAPES: [(u32, u32); 5] = [
        (2048, 512),
        (2048, 128),
        (8192, 272),
        (256, 8192),
        (2048, 32),
    ];

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn unit(&mut self, scale: f32) -> f32 {
            ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        }
    }

    fn upload(card: &Arc<Card>, bytes: &[u8]) -> DeviceBuffer {
        let buffer = card.alloc(bytes.len().max(16)).expect("alloc");
        buffer.write(bytes).expect("write");
        buffer
    }

    fn read(buffer: &DeviceBuffer, bytes: usize) -> Vec<u8> {
        let mut out = vec![0u8; bytes];
        buffer.read(&mut out).expect("read");
        out
    }

    /// `m` rows of `k` activations, from the third row on holding zeros, huge values, subnormals, infinities and NaNs.
    fn activations(m: usize, k: usize, rng: &mut Rng) -> Vec<f32> {
        let mut x: Vec<f32> = (0..m * k).map(|_| rng.unit(2.0)).collect();
        if m > 2 {
            let row = &mut x[2 * k..3 * k];
            row[..64].fill(0.0);
            row[64] = 3.0e38;
            row[65] = -3.0e38;
            row[66] = f32::from_bits(1);
            row[67] = -f32::from_bits(0x0040_0000);
            row[68] = f32::INFINITY;
        }
        if m > 4 {
            x[4 * k + 129] = f32::NAN;
        }
        x
    }

    struct Kernels {
        plain: Function,
        sliced: Function,
        sliced_bf16: Function,
        round: Function,
        tiled: Vec<(TiledBlock, Function)>,
    }

    fn kernels(card: &Arc<Card>, keep: &mut Vec<Arc<crate::driver::LoadedModule>>) -> Kernels {
        let t = crate::engine::target_of(card).expect("a served card");
        Kernels {
            plain: load_kernel(card, bf16_gemm(t).unwrap(), keep).unwrap(),
            sliced: load_kernel(card, bf16_gemm_sliced(t).unwrap(), keep).unwrap(),
            sliced_bf16: load_kernel(card, bf16_gemm_sliced_bf16(t).unwrap(), keep).unwrap(),
            round: load_kernel(card, round_rows_bf16(t).unwrap(), keep).unwrap(),
            tiled: TiledBlock::ALL
                .iter()
                .map(|&b| {
                    (
                        b,
                        load_kernel(card, bf16_gemm_tiled(t, b).unwrap(), keep).unwrap(),
                    )
                })
                .collect(),
        }
    }

    impl Kernels {
        fn plain(
            &self,
            w: &DeviceBuffer,
            x: &DeviceBuffer,
            out: &DeviceBuffer,
            (k, n): (u32, u32),
            m: u32,
        ) {
            let c = launch_config(k, n, m).unwrap();
            self.plain
                .launch(
                    c.grid,
                    c.block,
                    0,
                    &[
                        Arg::Ptr(w),
                        Arg::Ptr(x),
                        Arg::Ptr(out),
                        Arg::U32(k),
                        Arg::U32(n),
                        Arg::U32(m),
                    ],
                    None,
                )
                .unwrap();
        }

        fn sliced(
            &self,
            bf16_x: bool,
            w: &DeviceBuffer,
            x: &DeviceBuffer,
            out: &DeviceBuffer,
            (k, n): (u32, u32),
            (m, slices): (u32, u32),
        ) {
            let f = if bf16_x {
                &self.sliced_bf16
            } else {
                &self.sliced
            };
            let c = launch_config_sliced(k, n, m, slices).unwrap();
            f.launch(
                c.grid,
                c.block,
                0,
                &[
                    Arg::Ptr(w),
                    Arg::Ptr(x),
                    Arg::Ptr(out),
                    Arg::U32(k),
                    Arg::U32(n),
                    Arg::U32(m),
                ],
                None,
            )
            .unwrap();
        }

        fn round(&self, x: &DeviceBuffer, xh: &DeviceBuffer, k: u32, m: u32) {
            let pairs = m * k / 2;
            let c = round_rows_launch_config(pairs).unwrap();
            self.round
                .launch(
                    c.grid,
                    c.block,
                    0,
                    &[Arg::Ptr(x), Arg::Ptr(xh), Arg::U32(pairs)],
                    None,
                )
                .unwrap();
        }

        #[allow(clippy::too_many_arguments)]
        fn tiled(
            &self,
            block: TiledBlock,
            w: &DeviceBuffer,
            xh: &DeviceBuffer,
            out: &DeviceBuffer,
            (k, n): (u32, u32),
            m: u32,
        ) {
            let f = &self.tiled.iter().find(|(b, _)| *b == block).unwrap().1;
            let c = launch_config_tiled(k, n, m, block).unwrap();
            f.launch(
                c.grid,
                c.block,
                c.dynamic_shared_bytes,
                &[
                    Arg::Ptr(w),
                    Arg::Ptr(xh),
                    Arg::Ptr(out),
                    Arg::U32(k),
                    Arg::U32(n),
                    Arg::U32(m),
                    // one slice: `bf16_gemm`'s product
                    Arg::U32(k / 64),
                ],
                None,
            )
            .unwrap();
        }
    }

    /// Every block of the tiled product answers `bf16_gemm`'s outputs bit for bit at 1, 8, 9, 128, 1,000 and 2,048 rows
    /// (a Stream engine's wide prompt pass) over every product of the Stream engine, activations holding zeros, huge
    /// values, subnormals, infinities and NaNs.
    #[test]
    #[ignore = "opens card 0"]
    fn the_tiled_product_is_the_plain_products_bits_at_every_row_count() {
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let mut keep = Vec::new();
        let ks = kernels(&card, &mut keep);
        let mut rng = Rng(0xbf16_7113_d000_0001);
        for (k, n) in SHAPES {
            let w: Vec<u8> = (0..(k * n) as usize)
                .flat_map(|_| f32_to_bf16_bits(rng.unit(0.5)).to_le_bytes())
                .collect();
            let wb = upload(&card, &w);
            // the plain kernel (a head's reader) reads the rows as released, the tiled and sliced ones tile-major
            let wt = upload(&card, &bf16_tile_major_repack(&w, n as usize, k as usize));
            for m in [1u32, 8, 9, 128, 1000, 2048] {
                let x = activations(m as usize, k as usize, &mut rng);
                let xb = upload(
                    &card,
                    &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
                );
                let xh = card.alloc((m * k * 2) as usize).expect("alloc");
                let bytes = (m * n * 4) as usize;
                let (want, got) = (card.alloc(bytes).unwrap(), card.alloc(bytes).unwrap());
                want.fill(0x5a).unwrap();
                ks.plain(&wb, &xb, &want, (k, n), m);
                ks.round(&xb, &xh, k, m);
                card.synchronize().unwrap();
                let want = read(&want, bytes);
                for block in TiledBlock::ALL {
                    got.fill(0xa5).unwrap();
                    ks.tiled(block, &wt, &xh, &got, (k, n), m);
                    card.synchronize().unwrap();
                    let got = read(&got, bytes);
                    let differ = want
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .zip(got.as_chunks::<4>().0)
                        .filter(|(a, b)| a != b)
                        .count();
                    assert_eq!(differ, 0, "k={k} n={n} m={m} {block:?}: outputs differ");
                }
                if m <= 8 {
                    let slices = crate::emitter::kernels::k_slices::k_slices(
                        crate::engine::target_of(&card).expect("a served card"),
                        k,
                        n,
                    );
                    let plane_bytes = (slices * m * n * 4) as usize;
                    let (want_s, got_s) = (
                        card.alloc(plane_bytes).unwrap(),
                        card.alloc(plane_bytes).unwrap(),
                    );
                    want_s.fill(0x5a).unwrap();
                    got_s.fill(0xa5).unwrap();
                    ks.sliced(false, &wt, &xb, &want_s, (k, n), (m, slices));
                    ks.sliced(true, &wt, &xh, &got_s, (k, n), (m, slices));
                    card.synchronize().unwrap();
                    assert_eq!(
                        read(&got_s, plane_bytes),
                        read(&want_s, plane_bytes),
                        "k={k} n={n} m={m} slices={slices}: sliced_bf16 differs"
                    );
                }
                let nan = want
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|c| f32::from_le_bytes(**c).is_nan())
                    .count();
                eprintln!("k={k} n={n} m={m}: every block bit-identical ({nan} NaN outputs)");
            }
        }
    }

    /// **Review Medium (2026-12-13)**: the scalar `cvt.rn.bf16.f32` conversion used by `ActivationBlocks::Bf16`
    /// and the BF16-output products equals `round_rows_bf16` (`cvt.rn.bf16x2.f32`) byte-for-byte across signed zeros,
    /// f32 and bf16 subnormals, rounding ties-to-even (down and up), overflow to infinity, ±infinity, and quiet and
    /// signaling NaNs with distinct payloads and signs.
    #[test]
    #[ignore = "opens card 0"]
    fn the_scalar_bf16_conversion_equals_round_rows_bf16_on_every_edge_value() {
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let t = crate::engine::target_of(&card).expect("a served card");
        let mut keep = Vec::new();
        let round_vec = load_kernel(&card, round_rows_bf16(t).unwrap(), &mut keep).unwrap();
        let mut sk = KernelBuilder::new(t, "scalar_round_bf16_test").unwrap();
        sk.exact_block([256, 1, 1]).unwrap();
        for name in ["x", "out"] {
            sk.param(name, ArgKind::Ptr).unwrap();
        }
        sk.param("n", ArgKind::U32).unwrap();
        let (x, out, n) = (
            sk.ld_param("x").unwrap(),
            sk.ld_param("out").unwrap(),
            sk.ld_param("n").unwrap(),
        );
        let idx = sk.reg(RegClass::B32);
        let past = sk.reg(RegClass::Pred);
        let addr = sk.reg(RegClass::B64);
        let val = sk.reg(RegClass::F32);
        let half = sk.reg(RegClass::B16);
        sk.line(format!("mov.u32 {idx}, %tid.x;"));
        sk.line(format!("setp.ge.u32 {past}, {idx}, {n};"));
        sk.line(format!("@{past} ret;"));
        sk.line(format!("mad.wide.u32 {addr}, {idx}, 4, {x};"));
        sk.line(format!("ld.global.f32 {val}, [{addr}];"));
        sk.line(format!("cvt.rn.bf16.f32 {half}, {val};"));
        sk.line(format!("mad.wide.u32 {addr}, {idx}, 2, {out};"));
        sk.line(format!("st.global.b16 [{addr}], {half};"));
        sk.line("ret;");
        let round_scalar = load_kernel(&card, sk.finish().unwrap(), &mut keep).unwrap();

        let bits: Vec<u32> = vec![
            // signed zeros
            0x0000_0000,
            0x8000_0000,
            // f32 subnormals (smallest, mid, tie, largest, negative)
            0x0000_0001,
            0x0000_8000,
            0x0000_ffff,
            0x0001_0000,
            0x0001_8000,
            0x007f_7fff,
            0x007f_8000,
            0x007f_ffff,
            0x8000_0001,
            0x8000_8000,
            0x807f_8000,
            0x807f_ffff,
            // normal boundary and bf16 ties-to-even (even down, odd up, just below/above tie)
            0x0080_0000,
            0x8080_0000,
            0x3f80_0000,
            0x3f80_7fff,
            0x3f80_8000,
            0x3f80_8001,
            0x3f81_7fff,
            0x3f81_8000,
            0x3f81_8001,
            0xbf80_8000,
            0xbf81_8000,
            0xbf80_8001,
            // largest finite and overflow to infinity
            0x7f7f_7fff,
            0x7f7f_8000,
            0x7f7f_ffff,
            0xff7f_7fff,
            0xff7f_8000,
            0xff7f_ffff,
            // +/- infinity
            0x7f80_0000,
            0xff80_0000,
            // quiet and signaling NaNs with distinct payloads and signs
            0x7fc0_0000,
            0x7fc0_0001,
            0x7fc1_2345,
            0x7fff_ffff,
            0x7f80_0001,
            0x7fbf_ffff,
            0xffc0_0000,
            0xffc0_abcd,
            0xff80_0001,
            0xffff_ffff,
        ];
        assert!(bits.len().is_multiple_of(2) && bits.len() <= 256);
        let input_bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let xb = upload(&card, &input_bytes);
        let out_bytes = bits.len() * 2;
        let (vec_out, scalar_out) = (
            card.alloc(out_bytes).unwrap(),
            card.alloc(out_bytes).unwrap(),
        );
        vec_out.fill(0x5a).unwrap();
        scalar_out.fill(0xa5).unwrap();
        let pairs = (bits.len() / 2) as u32;
        let vc = round_rows_launch_config(pairs).unwrap();
        round_vec
            .launch(
                vc.grid,
                vc.block,
                0,
                &[Arg::Ptr(&xb), Arg::Ptr(&vec_out), Arg::U32(pairs)],
                None,
            )
            .unwrap();
        round_scalar
            .launch(
                [1, 1, 1],
                [256, 1, 1],
                0,
                &[
                    Arg::Ptr(&xb),
                    Arg::Ptr(&scalar_out),
                    Arg::U32(bits.len() as u32),
                ],
                None,
            )
            .unwrap();
        card.synchronize().unwrap();
        let want = read(&vec_out, out_bytes);
        let got = read(&scalar_out, out_bytes);
        for (i, (&w, &g)) in want
            .as_chunks::<2>()
            .0
            .iter()
            .zip(got.as_chunks::<2>().0.iter())
            .enumerate()
        {
            assert_eq!(
                g,
                w,
                "edge value[{i}] f32=0x{:08x}: scalar 0x{:04x} != round_rows_bf16 0x{:04x}",
                bits[i],
                u16::from_le_bytes(g),
                u16::from_le_bytes(w),
            );
        }
        eprintln!(
            "SCALAR BF16 CONVERSION: {} edge values byte-identical to round_rows_bf16",
            bits.len()
        );
    }

    /// **Diagnostic**: the sliced decode product at Gemma 4 31B's attention shapes and eight rows, each depth of its
    /// ring ([`SLICED_CHUNKS_IN_FLIGHT`] the one built), read cold from 40 copies of each matrix, as GB/s of the weights; then the plain
    /// product at the head's shape (its four tiles a warp spill at depth 4, so it keeps two) and the sliced one there;
    /// every depth's answer the same bits.
    #[test]
    #[ignore = "opens card 0"]
    fn the_sliced_decode_products_depths_time() {
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let mut keep = Vec::new();
        let t = Target::Sm121a;
        let depths = [2_usize, 3, 4, 6, 8];
        let kernels: Vec<(usize, Function)> = depths
            .iter()
            .map(|&d| {
                (
                    d,
                    load_kernel(
                        &card,
                        build(
                            t,
                            &format!("bf16_gemm_sliced_d{d}"),
                            1,
                            1,
                            false,
                            false,
                            true,
                            0,
                            d,
                        )
                        .unwrap(),
                        &mut keep,
                    )
                    .unwrap(),
                )
            })
            .collect();
        let mut rng = Rng(0x7135_0000_0000_0099);
        let m = 8u32;
        for (k, n) in [
            (5376u32, 8192u32),
            (5376, 4096),
            (8192, 5376),
            (5376, 16384),
        ] {
            let w: Vec<u8> = (0..(k * n) as usize)
                .flat_map(|_| f32_to_bf16_bits(rng.unit(0.5)).to_le_bytes())
                .collect();
            let copies: Vec<DeviceBuffer> = (0..40)
                .map(|_| upload(&card, &bf16_tile_major_repack(&w, n as usize, k as usize)))
                .collect();
            let x = activations(m as usize, k as usize, &mut rng);
            let xb = upload(
                &card,
                &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
            );
            let slices = crate::emitter::kernels::k_slices::k_slices(t, k, n);
            let out = card.alloc((slices * m * n * 4) as usize).unwrap();
            let c = launch_config_sliced(k, n, m, slices).unwrap();
            let mut answers = Vec::new();
            let mut line = format!("k={k} n={n} m={m} slices={slices}:");
            for (d, f) in &kernels {
                let run = |wb: &DeviceBuffer| {
                    f.launch(
                        c.grid,
                        c.block,
                        c.dynamic_shared_bytes,
                        &[
                            Arg::Ptr(wb),
                            Arg::Ptr(&xb),
                            Arg::Ptr(&out),
                            Arg::U32(k),
                            Arg::U32(n),
                            Arg::U32(m),
                        ],
                        None,
                    )
                    .unwrap();
                };
                for wb in copies.iter().take(3) {
                    run(wb);
                }
                card.synchronize().unwrap();
                let start = std::time::Instant::now();
                for _ in 0..3 {
                    for wb in &copies {
                        run(wb);
                    }
                }
                card.synchronize().unwrap();
                let us = start.elapsed().as_secs_f64() * 1e6 / (3 * copies.len()) as f64;
                line += &format!(" d{d} {us:.1} us {:.1} GB/s", w.len() as f64 / us / 1e3);
                run(&copies[0]);
                let mut answer = vec![0_u8; (slices * m * n * 4) as usize];
                out.read(&mut answer).unwrap();
                answers.push(answer);
            }
            eprintln!("diagnostic: {line}");
            assert!(
                answers.windows(2).all(|p| p[0] == p[1]),
                "k={k} n={n}: depths differ"
            );
        }
        // the head: the plain kernel over 262,144 rows (2.8 GB), three copies
        let (k, n) = (5376u32, 262_144u32);
        let w: Vec<u8> = (0..(k as usize * n as usize))
            .flat_map(|_| f32_to_bf16_bits(rng.unit(0.5)).to_le_bytes())
            .collect();
        let copies: Vec<DeviceBuffer> = (0..3).map(|_| upload(&card, &w)).collect();
        let x = activations(m as usize, k as usize, &mut rng);
        let xb = upload(
            &card,
            &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
        );
        let out = card.alloc((m * n * 4) as usize).unwrap();
        let c = launch_config(k, n, m).unwrap();
        let mut answers = Vec::new();
        let mut line = format!("head k={k} n={n} m={m}:");
        for d in [2_usize, 3, 4] {
            let f = load_kernel(
                &card,
                build(
                    t,
                    &format!("bf16_gemm_d{d}"),
                    TILES,
                    1,
                    false,
                    false,
                    false,
                    1,
                    d,
                )
                .unwrap(),
                &mut keep,
            )
            .unwrap();
            let run = |wb: &DeviceBuffer| {
                f.launch(
                    c.grid,
                    c.block,
                    0,
                    &[
                        Arg::Ptr(wb),
                        Arg::Ptr(&xb),
                        Arg::Ptr(&out),
                        Arg::U32(k),
                        Arg::U32(n),
                        Arg::U32(m),
                    ],
                    None,
                )
                .unwrap();
            };
            run(&copies[0]);
            card.synchronize().unwrap();
            let start = std::time::Instant::now();
            for _ in 0..3 {
                for wb in &copies {
                    run(wb);
                }
            }
            card.synchronize().unwrap();
            let us = start.elapsed().as_secs_f64() * 1e6 / 9.0;
            line += &format!(" d{d} {us:.0} us {:.1} GB/s", w.len() as f64 / us / 1e3);
            run(&copies[0]);
            let mut answer = vec![0_u8; (m * n * 4) as usize];
            out.read(&mut answer).unwrap();
            answers.push(answer);
        }
        // the sliced kernel, one slice, at the head: the same rows tile-major
        let tiled_copies: Vec<DeviceBuffer> = {
            let tiled = bf16_tile_major_repack(&w, n as usize, k as usize);
            (0..3).map(|_| upload(&card, &tiled)).collect()
        };
        let cs = launch_config_sliced(k, n, m, 1).unwrap();
        for (d, f) in kernels.iter().filter(|(d, _)| [4, 6].contains(d)) {
            let run = |wb: &DeviceBuffer| {
                f.launch(
                    cs.grid,
                    cs.block,
                    0,
                    &[
                        Arg::Ptr(wb),
                        Arg::Ptr(&xb),
                        Arg::Ptr(&out),
                        Arg::U32(k),
                        Arg::U32(n),
                        Arg::U32(m),
                    ],
                    None,
                )
                .unwrap();
            };
            run(&tiled_copies[0]);
            card.synchronize().unwrap();
            let start = std::time::Instant::now();
            for _ in 0..3 {
                for wb in &tiled_copies {
                    run(wb);
                }
            }
            card.synchronize().unwrap();
            let us = start.elapsed().as_secs_f64() * 1e6 / 9.0;
            line += &format!(
                " sliced-d{d} {us:.0} us {:.1} GB/s",
                w.len() as f64 / us / 1e3
            );
            run(&tiled_copies[0]);
            let mut answer = vec![0_u8; (m * n * 4) as usize];
            out.read(&mut answer).unwrap();
            answers.push(answer);
        }
        eprintln!("diagnostic: {line}");
        assert!(
            answers.windows(2).all(|p| p[0] == p[1]),
            "the head: depths differ"
        );
    }

    /// **Diagnostic**: Gemma 4 31B's attention products at a verify pass's 16 to 128 rows, every block of the tiled
    /// product and the rounding, as GB/s of the weights read once (four copies of each matrix in turn, past the L2).
    #[test]
    #[ignore = "opens card 0"]
    fn the_tiled_products_time_at_a_verify_pass() {
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let target = crate::engine::target_of(&card).expect("a served card");
        let mut keep = Vec::new();
        let ks = kernels(&card, &mut keep);
        let mut rng = Rng(0x7135_0000_0000_0011);
        let gemma = [
            (5376, 8192),
            (5376, 4096),
            (8192, 5376),
            (5376, 16384),
            (5376, 2048),
            (16384, 5376),
        ];
        for (k, n) in gemma {
            let w: Vec<u8> = (0..(k * n) as usize)
                .flat_map(|_| f32_to_bf16_bits(rng.unit(0.5)).to_le_bytes())
                .collect();
            let copies: Vec<_> = (0..4)
                .map(|_| upload(&card, &bf16_tile_major_repack(&w, n as usize, k as usize)))
                .collect();
            let bytes = f64::from(k) * f64::from(n) * 2.0;
            for m in [16u32, 32, 64, 128] {
                let x = activations(m as usize, k as usize, &mut rng);
                let xb = upload(
                    &card,
                    &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
                );
                let xh = card.alloc((m * k * 2) as usize).unwrap();
                let out = card.alloc((m * n * 4) as usize).unwrap();
                let turn = std::cell::Cell::new(0usize);
                let time = |f: &dyn Fn(&DeviceBuffer)| {
                    for _ in 0..8 {
                        f(&copies[turn.get() % 4]);
                        turn.set(turn.get() + 1);
                    }
                    card.synchronize().unwrap();
                    let start = std::time::Instant::now();
                    for _ in 0..200 {
                        f(&copies[turn.get() % 4]);
                        turn.set(turn.get() + 1);
                    }
                    card.synchronize().unwrap();
                    start.elapsed().as_secs_f64() * 1e6 / 200.0
                };
                let round = time(&|_| ks.round(&xb, &xh, k, m));
                let mut line = format!("k={k} n={n} m={m}: round {round:.1} us");
                for block in TiledBlock::ALL {
                    let us = time(&|wb| ks.tiled(block, wb, &xh, &out, (k, n), m));
                    let chosen = if TiledBlock::of(target, n, m) == block {
                        " (chosen)"
                    } else {
                        ""
                    };
                    line += &format!(
                        ", {}x{} {us:.1} us {:.0} GB/s{chosen}",
                        block.rows(),
                        block.tokens(),
                        bytes / us / 1e3
                    );
                }
                eprintln!("diagnostic: {line}");
            }
        }
    }

    /// **Diagnostic**: each product of a 128-row pass, `bf16_gemm` against the rounding and every block of the tiled
    /// product (weights and activations in L2), and the kernels' registers.
    #[test]
    #[ignore = "opens card 0"]
    fn the_tiled_products_time_at_a_prompt_pass() {
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let target = crate::engine::target_of(&card).expect("a served card");
        let mut keep = Vec::new();
        let ks = kernels(&card, &mut keep);
        let mut rng = Rng(0x7135_0000_0000_0007);
        let time = |f: &dyn Fn()| {
            for _ in 0..10 {
                f();
            }
            card.synchronize().unwrap();
            let start = std::time::Instant::now();
            for _ in 0..500 {
                f();
            }
            card.synchronize().unwrap();
            start.elapsed().as_secs_f64() * 1e6 / 500.0
        };
        // the Stream engine's shapes at its 128-row pass, Gemma 4 31B's attention (a sliding layer's query, keys and
        // output, a full layer's query, keys and output) at a 2,048-row prompt pass
        let gemma = [
            (5376, 8192),
            (5376, 4096),
            (8192, 5376),
            (5376, 16384),
            (5376, 2048),
            (16384, 5376),
        ];
        let cells = SHAPES
            .iter()
            .map(|&shape| (shape, 128u32))
            .chain([256, 512, 1024, 2048].into_iter().flat_map(|m| {
                [
                    (8192, 272),
                    (2048, 512),
                    (2048, 128),
                    (2048, 1024),
                    (256, 8192),
                ]
                .map(|shape| (shape, m))
            }))
            .chain([128, 256, 512, 1024].map(|m| ((5376, 8192), m)))
            .chain(gemma.iter().map(|&shape| (shape, 2048u32)));
        for ((k, n), m) in cells {
            let w: Vec<u8> = (0..(k * n) as usize)
                .flat_map(|_| f32_to_bf16_bits(rng.unit(0.5)).to_le_bytes())
                .collect();
            let wb = upload(&card, &bf16_tile_major_repack(&w, n as usize, k as usize));
            let x = activations(m as usize, k as usize, &mut rng);
            let xb = upload(
                &card,
                &x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
            );
            let xh = card.alloc((m * k * 2) as usize).unwrap();
            let out = card.alloc((m * n * 4) as usize).unwrap();
            let plain = time(&|| ks.plain(&wb, &xb, &out, (k, n), m));
            let round = time(&|| ks.round(&xb, &xh, k, m));
            let flops = 2.0 * f64::from(k) * f64::from(n) * f64::from(m);
            let mut line =
                format!("k={k} n={n} m={m}: bf16_gemm {plain:.1} us, round {round:.1} us");
            for block in TiledBlock::ALL {
                let us = time(&|| ks.tiled(block, &wb, &xh, &out, (k, n), m));
                let chosen = if TiledBlock::of(target, n, m) == block {
                    " (chosen)"
                } else {
                    ""
                };
                line += &format!(
                    ", {}x{} {us:.1} ({:.1} TFLOP/s){chosen}",
                    block.rows(),
                    block.tokens(),
                    flops / us / 1e6
                );
            }
            eprintln!("diagnostic: {line}");
        }
        eprintln!("bf16_gemm {:?}", ks.plain.attributes().unwrap());
        for (block, f) in &ks.tiled {
            eprintln!("{block:?} {:?}", f.attributes().unwrap());
        }
    }
}
