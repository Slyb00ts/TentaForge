// =============================================================================
// File: dflash.rs
// Description: The kernels of the DFlash block-diffusion drafter (TF-P02-105): the product over its resident
//              `Q8_0` image (`q8_step_gemm`), the two-tap per-token convolution (`dflash_conv_f32`), the append of
//              keys and values to a seat's half-precision ring (`dflash_append_f16`) and the non-causal attention of
//              a block of rows over the ring (`dflash_attention_f16`). The drafter's own definition is
//              `tenta_backend_amd::kernels::dflash`; the Metal port (`hybrid/dflash.rs`) is the model.
// Example: q8_step_gemm(Target::Sm121a)?
// =============================================================================

//! **Nothing here has to be bit-exact with another engine**: the target's verify decides every token, so a
//! wrong or stale draft only costs speed. Every kernel still has one fixed order of operations (ascending sums,
//! explicit roundings), so a draft is a function of its inputs.
//!
//! **The resident image**: a matrix of `n` rows and `k` columns is `n / 32` groups, each `k / 256` steps, each step
//! 32 rows of 272 bytes (8 half-precision scales of 32 columns, then 256 biased codes `byte ^ 0x80` as `i8`); a
//! weight is `scale * code`, exact in `f32`.

use super::elementwise::emit_exp;
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Rows of an interleave group.
pub const Q8_GROUP_ROWS: u32 = 32;
/// Columns of a resident step.
pub const Q8_STEP_COLUMNS: u32 = 256;
/// Bytes of one row of a resident step.
const Q8_STEP_ROW_BYTES: u32 = 272;
/// Bytes of a step of a whole group.
const Q8_GROUP_STEP_BYTES: u32 = Q8_GROUP_ROWS * Q8_STEP_ROW_BYTES;
/// Tokens a block of `q8_step_gemm` computes.
pub const Q8_TOKEN_TILE: u32 = 64;

/// Threads of a `q8_step_gemm` block: four warps, a lane two rows (one of each group of the block), a warp sixteen tokens.
const Q8_THREADS: u32 = 128;
/// Groups of 32 rows a block of `q8_step_gemm` takes.
pub const Q8_BLOCK_GROUPS: u32 = 2;
/// Tokens a warp of `q8_step_gemm` holds in registers.
const Q8_WARP_TOKENS: u32 = 16;
/// Columns of a slice: the contraction goes through a step in four slices of 64 columns (two 32-column blocks).
const Q8_SLICE_COLUMNS: u32 = Q8_STEP_COLUMNS / 4;
/// Bytes of a row of the decoded weight tile (64 `f32`, padded by four so the lanes' rows meet different banks).
const Q8_DECODED_ROW_BYTES: u32 = (Q8_SLICE_COLUMNS + 4) * 4;
/// Bytes of the decoded weight tile: two groups of 32 rows of a slice.
const Q8_DECODED_TILE_BYTES: u32 = Q8_BLOCK_GROUPS * Q8_GROUP_ROWS * Q8_DECODED_ROW_BYTES;
/// Bytes of a token's row of the activation tile.
const Q8_X_ROW_BYTES: u32 = Q8_SLICE_COLUMNS * 4;
/// Bytes of the activation tile: 64 tokens of a slice.
const Q8_X_TILE_BYTES: u32 = Q8_TOKEN_TILE * Q8_X_ROW_BYTES;

/// Builds `q8_step_gemm`: `out[token][row] = sum over k ascending of x[token][k] * w[row][k]`, `f32` activations
/// against the resident `Q8_0` image, a fused multiply-add per term, the weight `scale * code` rounded once to `f32`
/// (exact for a half-precision scale and an 8-bit code).
///
/// A block takes two groups of 32 rows against 64 tokens and walks the contraction in slices of 64 columns: its
/// threads decode the slice's weights once into a shared `f32` tile and load the tokens' activations into another;
/// then a warp's lanes (a lane a row of each group) hold sixteen tokens' accumulators for both rows and run the slice's
/// columns in ascending order, one fused multiply-add per column and token. A (token, row) pair is therefore one chain
/// over the columns ascending whatever the tiling, which is what the CPU reference and the earlier kernel compute. A
/// second group past the image's last reads the last group and stores nothing.
///
/// Launch ([`q8_launch_config`]): block `(128, 1, 1)`, grid `(ceil(n / 64), ceil(m / 64), 1)`; `n` a multiple of 32 and
/// `k` of 256.
///
/// # Errors
/// Only a builder error.
pub fn q8_step_gemm(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "q8_step_gemm")?;
    k.exact_block([Q8_THREADS, 1, 1])?;
    k.shared(Q8_DECODED_TILE_BYTES + Q8_X_TILE_BYTES, 0);
    for name in ["w", "x", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (w, x, out) = (k.ld_param("w")?, k.ld_param("x")?, k.ld_param("out")?);
    let (kk, n, m) = (k.ld_param("k")?, k.ld_param("n")?, k.ld_param("m")?);
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let rd = |b: &mut KernelBuilder| b.reg(RegClass::B64);
    let f = |b: &mut KernelBuilder| b.reg(RegClass::F32);
    let (tid, lane, wp, group0, tb, steps, iters, it, step, slice) = (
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
    let (sbase, sx, tmp, tmp2, row, hq, blk, tok, c4, xr, widx, groups, wg, mygroup) = (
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
        r(&mut k),
    );
    let (gw, ga, gb, gx, gout) = (rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k));
    let (past, more) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    let acc0: Vec<_> = (0..Q8_WARP_TOKENS).map(|_| f(&mut k)).collect();
    let acc1: Vec<_> = (0..Q8_WARP_TOKENS).map(|_| f(&mut k)).collect();
    let (scale, scale_half) = (f(&mut k), k.reg(RegClass::B16));
    let codes: Vec<_> = (0..8).map(|_| r(&mut k)).collect();
    let (code, decoded) = (r(&mut k), (0..4).map(|_| f(&mut k)).collect::<Vec<_>>());
    let (w0, w1, xv) = (
        (0..4).map(|_| f(&mut k)).collect::<Vec<_>>(),
        (0..4).map(|_| f(&mut k)).collect::<Vec<_>>(),
        (0..4).map(|_| f(&mut k)).collect::<Vec<_>>(),
    );
    k.line(format!("setp.eq.u32 {past}, {m}, 0;"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {wp}, {tid}, 5;"));
    k.line(format!("mov.u32 {group0}, %ctaid.x;"));
    k.line(format!("shl.b32 {group0}, {group0}, 1;"));
    k.line(format!("mov.u32 {tb}, %ctaid.y;"));
    k.line(format!("shl.b32 {tb}, {tb}, 6;"));
    k.line(format!("shr.u32 {steps}, {kk}, 8;"));
    k.line(format!("setp.eq.u32 {past}, {steps}, 0;"));
    k.line(format!("@{past} ret;"));
    k.line(format!("shr.u32 {groups}, {n}, 5;"));
    k.line(format!("shl.b32 {iters}, {steps}, 2;"));
    k.line(format!("mov.u32 {sbase}, smem;"));
    k.line(format!("add.u32 {sx}, {sbase}, {Q8_DECODED_TILE_BYTES};"));
    for a in acc0.iter().chain(&acc1) {
        k.line(format!("mov.b32 {a}, 0f00000000;"));
    }
    // this thread's weights: group `tid / 64` of the block (the last group when the block's second is past the image),
    // row `(tid / 2) % 32`, the 32-column block `tid % 2` of the slice
    k.line(format!("shr.u32 {wg}, {tid}, 6;"));
    k.line(format!("add.u32 {mygroup}, {group0}, {wg};"));
    k.line(format!("sub.u32 {tmp}, {groups}, 1;"));
    k.line(format!("min.u32 {mygroup}, {mygroup}, {tmp};"));
    k.line(format!("mul.lo.u32 {tmp}, {mygroup}, {steps};"));
    k.line(format!(
        "mad.wide.u32 {gw}, {tmp}, {Q8_GROUP_STEP_BYTES}, {w};"
    ));
    k.line(format!("shr.u32 {row}, {tid}, 1;"));
    k.line(format!("and.b32 {row}, {row}, 31;"));
    k.line(format!("and.b32 {hq}, {tid}, 1;"));
    k.line(format!("mov.u32 {it}, 0;"));
    k.label("ITER")?;
    k.line(format!("shr.u32 {step}, {it}, 2;"));
    k.line(format!("and.b32 {slice}, {it}, 3;"));
    // ---- the weight tile: scale * code, decoded once for the block ----
    k.line(format!(
        "mad.wide.u32 {ga}, {step}, {Q8_GROUP_STEP_BYTES}, {gw};"
    ));
    k.line(format!(
        "mad.wide.u32 {ga}, {row}, {Q8_STEP_ROW_BYTES}, {ga};"
    ));
    k.line(format!("shl.b32 {blk}, {slice}, 1;"));
    k.line(format!("add.u32 {blk}, {blk}, {hq};"));
    k.line(format!("mad.wide.u32 {gb}, {blk}, 2, {ga};"));
    k.line(format!("ld.global.u16 {scale_half}, [{gb}];"));
    k.line(format!("cvt.f32.f16 {scale}, {scale_half};"));
    k.line(format!("mad.wide.u32 {gb}, {blk}, 32, {ga};"));
    k.line(format!(
        "ld.global.v4.u32 {{{},{},{},{}}}, [{gb}+16];",
        codes[0], codes[1], codes[2], codes[3]
    ));
    k.line(format!(
        "ld.global.v4.u32 {{{},{},{},{}}}, [{gb}+32];",
        codes[4], codes[5], codes[6], codes[7]
    ));
    // the tile's row: (group * 32 + row) rows of 272 bytes, the thread's 32 columns at 128 bytes a block
    k.line(format!("mad.lo.u32 {tmp}, {wg}, {}, {row};", Q8_GROUP_ROWS));
    k.line(format!(
        "mad.lo.u32 {tmp}, {tmp}, {Q8_DECODED_ROW_BYTES}, {sbase};"
    ));
    k.line(format!("mad.lo.u32 {tmp}, {hq}, {}, {tmp};", 32 * 4));
    for (j, word) in codes.iter().enumerate() {
        k.line(format!("xor.b32 {word}, {word}, 0x80808080;"));
        for (i, value) in decoded.iter().enumerate() {
            k.line(format!("bfe.s32 {code}, {word}, {}, 8;", 8 * i));
            k.line(format!("cvt.rn.f32.s32 {value}, {code};"));
            k.line(format!("mul.rn.f32 {value}, {value}, {scale};"));
        }
        k.line(format!(
            "st.shared.v4.f32 [{tmp}+{}], {{{},{},{},{}}};",
            16 * j,
            decoded[0],
            decoded[1],
            decoded[2],
            decoded[3]
        ));
    }
    // ---- the activation tile: 64 tokens x 64 columns of this slice, 1024 pieces of four ----
    let pieces = Q8_TOKEN_TILE * Q8_SLICE_COLUMNS / 4;
    for j in 0..pieces / Q8_THREADS {
        k.line(format!("add.u32 {widx}, {tid}, {};", Q8_THREADS * j));
        k.line(format!("shr.u32 {tok}, {widx}, 4;"));
        k.line(format!("and.b32 {c4}, {widx}, 15;"));
        k.line(format!("add.u32 {xr}, {tb}, {tok};"));
        for v in &xv {
            k.line(format!("mov.b32 {v}, 0f00000000;"));
        }
        k.line(format!("setp.lt.u32 {more}, {xr}, {m};"));
        k.line(format!("@!{more} bra XSKIP{j};"));
        // x + (xr * k + step * 256 + slice * 64 + c4 * 4) * 4
        k.line(format!("mul.lo.u32 {tmp}, {xr}, {kk};"));
        k.line(format!("shl.b32 {tmp2}, {step}, 8;"));
        k.line(format!("add.u32 {tmp}, {tmp}, {tmp2};"));
        k.line(format!("shl.b32 {tmp2}, {slice}, 6;"));
        k.line(format!("add.u32 {tmp}, {tmp}, {tmp2};"));
        k.line(format!("shl.b32 {tmp2}, {c4}, 2;"));
        k.line(format!("add.u32 {tmp}, {tmp}, {tmp2};"));
        k.line(format!("mad.wide.u32 {gx}, {tmp}, 4, {x};"));
        k.line(format!(
            "ld.global.v4.f32 {{{},{},{},{}}}, [{gx}];",
            xv[0], xv[1], xv[2], xv[3]
        ));
        k.label(&format!("XSKIP{j}"))?;
        k.line(format!("shl.b32 {tmp}, {widx}, 4;"));
        k.line(format!("add.u32 {tmp}, {tmp}, {sx};"));
        k.line(format!(
            "st.shared.v4.f32 [{tmp}], {{{},{},{},{}}};",
            xv[0], xv[1], xv[2], xv[3]
        ));
    }
    k.line("bar.sync 0;");
    // ---- compute: this lane's two rows against this warp's sixteen tokens, the slice's columns ascending ----
    let (wrow, xrow) = (r(&mut k), r(&mut k));
    k.line(format!(
        "mad.lo.u32 {wrow}, {lane}, {Q8_DECODED_ROW_BYTES}, {sbase};"
    ));
    k.line(format!(
        "mad.lo.u32 {xrow}, {wp}, {}, {sx};",
        Q8_WARP_TOKENS * Q8_X_ROW_BYTES
    ));
    let second = Q8_GROUP_ROWS * Q8_DECODED_ROW_BYTES;
    for col4 in 0..Q8_SLICE_COLUMNS / 4 {
        k.line(format!(
            "ld.shared.v4.f32 {{{},{},{},{}}}, [{wrow}+{}];",
            w0[0],
            w0[1],
            w0[2],
            w0[3],
            col4 * 16
        ));
        k.line(format!(
            "ld.shared.v4.f32 {{{},{},{},{}}}, [{wrow}+{}];",
            w1[0],
            w1[1],
            w1[2],
            w1[3],
            second + col4 * 16
        ));
        for t in 0..Q8_WARP_TOKENS {
            k.line(format!(
                "ld.shared.v4.f32 {{{},{},{},{}}}, [{xrow}+{}];",
                xv[0],
                xv[1],
                xv[2],
                xv[3],
                t * Q8_X_ROW_BYTES + col4 * 16
            ));
            for i in 0..4 {
                k.line(format!(
                    "fma.rn.f32 {}, {}, {}, {};",
                    acc0[t as usize], w0[i], xv[i], acc0[t as usize]
                ));
                k.line(format!(
                    "fma.rn.f32 {}, {}, {}, {};",
                    acc1[t as usize], w1[i], xv[i], acc1[t as usize]
                ));
            }
        }
    }
    k.line("bar.sync 0;");
    k.line(format!("add.u32 {it}, {it}, 1;"));
    k.line(format!("setp.lt.u32 {more}, {it}, {iters};"));
    k.line(format!("@{more} bra ITER;"));
    // ---- out[token][group * 32 + lane], the second group only when it is the image's ----
    let (valid, store) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    for (half, acc) in [(0u32, &acc0), (1u32, &acc1)] {
        k.line(format!("add.u32 {mygroup}, {group0}, {half};"));
        k.line(format!("setp.lt.u32 {valid}, {mygroup}, {groups};"));
        k.line(format!("mad.lo.u32 {row}, {mygroup}, 32, {lane};"));
        for t in 0..Q8_WARP_TOKENS {
            k.line(format!("mad.lo.u32 {tok}, {wp}, {Q8_WARP_TOKENS}, {t};"));
            k.line(format!("add.u32 {tok}, {tok}, {tb};"));
            k.line(format!("setp.lt.u32 {more}, {tok}, {m};"));
            k.line(format!("and.pred {store}, {more}, {valid};"));
            k.line(format!("mad.lo.u32 {tmp}, {tok}, {n}, {row};"));
            k.line(format!("mad.wide.u32 {gout}, {tmp}, 4, {out};"));
            k.line(format!(
                "@{store} st.global.f32 [{gout}], {};",
                acc[t as usize]
            ));
        }
    }
    k.line("ret;");
    k.finish()
}

/// The launch of `q8_step_gemm` for an image of `n` rows of `k` columns and `m` tokens, or `None` for a shape the kernel
/// does not run.
#[must_use]
pub fn q8_launch_config(k: u32, n: u32, m: u32) -> Option<LaunchConfig> {
    (k > 0
        && k.is_multiple_of(Q8_STEP_COLUMNS)
        && n > 0
        && n.is_multiple_of(Q8_GROUP_ROWS)
        && m > 0)
        .then(|| LaunchConfig {
            grid: [
                (n / Q8_GROUP_ROWS).div_ceil(Q8_BLOCK_GROUPS),
                m.div_ceil(Q8_TOKEN_TILE),
                1,
            ],
            block: [Q8_THREADS, 1, 1],
            dynamic_shared_bytes: 0,
        })
}

/// Tokens a block of `q8_step_gemm_small` computes.
pub const Q8_SMALL_TOKENS: u32 = 8;
/// Groups of 32 rows from which `q8_step_gemm_small` runs paired (a lane computing row `l` of two consecutive groups,
/// so an activation read from shared memory feeds both): a matrix of fewer groups runs a row a lane, twice the blocks
/// (the drafters' key and value projections of 1,024 rows; on a 3090 the paired form takes 15 % longer there and 23 to
/// 38 % less over the drafters' wider products).
pub const Q8_SMALL_PAIRED_GROUPS: u32 = 64;

/// Whether `q8_step_gemm_small`'s product of `n` rows runs paired (the kernel built with `paired`), a function of the
/// matrix alone.
#[must_use]
pub const fn q8_small_paired(n: u32) -> bool {
    n / Q8_GROUP_ROWS >= Q8_SMALL_PAIRED_GROUPS
}
/// Bytes of a warp's activation slice of a step: its block's 32 columns of every token of the tile.
const Q8_SMALL_SLICE_BYTES: u32 = Q8_SMALL_TOKENS * 32 * 4;
/// Bytes of the small kernel's shared memory: two slices a warp (the step computed and the next), then the eight warps'
/// partials of every token and row of the block.
const Q8_SMALL_SHARED_BYTES: u32 = 2 * 8 * Q8_SMALL_SLICE_BYTES;
const Q8_SMALL_PARTIAL_BYTES: u32 = 8 * Q8_SMALL_TOKENS * Q8_GROUP_ROWS * 2 * 4;

/// Builds `q8_step_gemm_small`: `q8_step_gemm` for up to [`Q8_SMALL_TOKENS`] tokens a block, with the contraction split
/// over the block's eight warps (warp `w` takes the 32-column block `w` of every step, lane `l` the row `l` of each of
/// the block's groups: one, or two `paired`, see [`Q8_SMALL_PAIRED_GROUPS`]). A
/// lane reads its rows' scale and 32 codes of the step straight from the image (the lanes' 32-byte pieces are whole
/// sectors) one step ahead of the one it computes, and a warp copies its own block's activations of every token into
/// its own two shared slices (`cp.async`, the next step's while this one is computed), so only the warp waits on them
/// and no barrier of the block stands between steps; a code becomes its float as `(2^23 + u) - (2^23 + 128)` over its
/// stored byte `u`, the integer's own value. A warp's partial for a token and row is the `fma` chain over the steps
/// ascending and its block's 32 columns ascending; the output is the eight partials added in warp order to zero.
///
/// Launch ([`q8_small_launch_config`]): block `(256, 1, 1)`, grid `(ceil(m / tokens), ceil(n / (32 * lane rows)), 1)`
/// (token tiles fastest, so the blocks that read one group's weights run together).
///
/// # Errors
/// Only a builder error.
pub fn q8_step_gemm_small(target: Target, paired: bool) -> Result<PtxKernel, EmitError> {
    let name = if paired {
        "q8_step_gemm_small_paired"
    } else {
        "q8_step_gemm_small"
    };
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([256, 1, 1])?;
    k.min_ctas(2);
    k.shared(Q8_SMALL_SHARED_BYTES.max(Q8_SMALL_PARTIAL_BYTES), 0);
    for name in ["w", "x", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (w, x, out) = (k.ld_param("w")?, k.ld_param("x")?, k.ld_param("out")?);
    let (kk, n, m) = (k.ld_param("k")?, k.ld_param("n")?, k.ld_param("m")?);
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let rd = |b: &mut KernelBuilder| b.reg(RegClass::B64);
    let f = |b: &mut KernelBuilder| b.reg(RegClass::F32);
    let (tid, lane, warp, tb, steps, step, tmp, tok, last, magic, groups) = (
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
    let (slice, dst, buffer, sbase, xs, first) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (wide, gout) = (rd(&mut k), rd(&mut k));
    let (past, more, ahead) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
    );
    let tokens = Q8_SMALL_TOKENS as usize;
    let lane_rows: usize = if paired { 2 } else { 1 };
    let block_rows = Q8_GROUP_ROWS * lane_rows as u32;
    // acc[r][t]: row r of the lane, token t
    let acc: Vec<Vec<_>> = (0..lane_rows)
        .map(|_| (0..tokens).map(|_| f(&mut k)).collect())
        .collect();
    let xp: Vec<_> = (0..tokens / 4).map(|_| rd(&mut k)).collect();
    // per row of the lane: its scale pointer, its codes pointer, the step's codes and scale, the next step's
    let gw: Vec<_> = (0..lane_rows).map(|_| rd(&mut k)).collect();
    let gc: Vec<_> = (0..lane_rows).map(|_| rd(&mut k)).collect();
    let codes: Vec<Vec<_>> = (0..lane_rows)
        .map(|_| (0..8).map(|_| r(&mut k)).collect())
        .collect();
    let next: Vec<Vec<_>> = (0..lane_rows)
        .map(|_| (0..8).map(|_| r(&mut k)).collect())
        .collect();
    let halves: Vec<_> = (0..lane_rows).map(|_| k.reg(RegClass::B16)).collect();
    let next_halves: Vec<_> = (0..lane_rows).map(|_| k.reg(RegClass::B16)).collect();
    let scales: Vec<_> = (0..lane_rows).map(|_| f(&mut k)).collect();
    k.line(format!("setp.eq.u32 {past}, {m}, 0;"));
    k.line(format!("@{past} ret;"));
    k.line(format!("shr.u32 {steps}, {kk}, 8;"));
    k.line(format!("setp.eq.u32 {past}, {steps}, 0;"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    k.line(format!("mov.u32 {tb}, %ctaid.x;"));
    k.line(format!("mul.lo.u32 {tb}, {tb}, {tokens};"));
    k.line(format!("mov.b32 {magic}, 0x4B000000;"));
    k.line(format!("shr.u32 {groups}, {n}, 5;"));
    k.line(format!("sub.u32 {groups}, {groups}, 1;"));
    // the block's first group
    k.line(format!("mov.u32 {first}, %ctaid.y;"));
    k.line(format!("mul.lo.u32 {first}, {first}, {lane_rows};"));
    for row in &acc {
        for a in row {
            k.line(format!("mov.b32 {a}, 0f00000000;"));
        }
    }
    // the lane's row of each group's first step: its scale at 2 * warp, its block's codes at 16 + 32 * warp (a group
    // past the image reads the last group's)
    for (i, (pw, pc)) in gw.iter().zip(&gc).enumerate() {
        k.line(format!("add.u32 {tmp}, {first}, {i};"));
        k.line(format!("min.u32 {tmp}, {tmp}, {groups};"));
        k.line(format!("mul.lo.u32 {tmp}, {tmp}, {steps};"));
        k.line(format!(
            "mad.wide.u32 {pw}, {tmp}, {Q8_GROUP_STEP_BYTES}, {w};"
        ));
        k.line(format!("mul.lo.u32 {tmp}, {lane}, {Q8_STEP_ROW_BYTES};"));
        k.line(format!("mad.lo.u32 {tmp}, {warp}, 2, {tmp};"));
        k.line(format!("cvt.u64.u32 {wide}, {tmp};"));
        k.line(format!("add.u64 {pw}, {pw}, {wide};"));
        k.line(format!("mul.lo.u32 {tmp}, {warp}, 30;"));
        k.line(format!("cvt.u64.u32 {wide}, {tmp};"));
        k.line(format!("add.u64 {pc}, {pw}, {wide};"));
    }
    // the warp's slice: the tile's tokens of 32 columns, pieces of 16 bytes, lane `l` copying pieces `l + 32 i` (token
    // `l / 8 + 4 i`, columns `4 (l % 8)`), a token past `m` reading the last token's
    k.line(format!("sub.u32 {last}, {m}, 1;"));
    for (i, p) in xp.iter().enumerate() {
        k.line(format!("shr.u32 {tok}, {lane}, 3;"));
        k.line(format!("add.u32 {tok}, {tok}, {tb};"));
        k.line(format!("add.u32 {tok}, {tok}, {};", 4 * i));
        k.line(format!("min.u32 {tok}, {tok}, {last};"));
        k.line(format!("mul.lo.u32 {tmp}, {tok}, {kk};"));
        k.line(format!("mad.lo.u32 {tmp}, {warp}, 32, {tmp};"));
        k.line(format!("and.b32 {dst}, {lane}, 7;"));
        k.line(format!("mad.lo.u32 {tmp}, {dst}, 4, {tmp};"));
        k.line(format!("mad.wide.u32 {p}, {tmp}, 4, {x};"));
    }
    k.line(format!("mov.u32 {sbase}, smem;"));
    k.line(format!(
        "mad.lo.u32 {slice}, {warp}, {}, {sbase};",
        2 * Q8_SMALL_SLICE_BYTES
    ));
    k.line(format!("shl.b32 {dst}, {lane}, 4;"));
    k.line(format!("add.u32 {dst}, {dst}, {slice};"));
    let copy = |k: &mut KernelBuilder, at: &Reg, pred: Option<&Reg>| {
        let guard = pred.map(|p| format!("@{p} ")).unwrap_or_default();
        for (i, p) in xp.iter().enumerate() {
            k.line(format!(
                "{guard}cp.async.cg.shared.global [{at}+{}], [{p}], 16;",
                512 * i
            ));
        }
        k.line("cp.async.commit_group;");
    };
    let load =
        |k: &mut KernelBuilder, into: &[Vec<Reg>], half: &[Reg], at: u32, pred: Option<&Reg>| {
            let guard = pred.map(|p| format!("@{p} ")).unwrap_or_default();
            for i in 0..lane_rows {
                k.line(format!(
                    "{guard}ld.global.nc.u16 {}, [{}+{at}];",
                    half[i], gw[i]
                ));
                for h in 0..2usize {
                    k.line(format!(
                        "{guard}ld.global.nc.v4.u32 {{{},{},{},{}}}, [{}+{}];",
                        into[i][4 * h],
                        into[i][4 * h + 1],
                        into[i][4 * h + 2],
                        into[i][4 * h + 3],
                        gc[i],
                        at + 16 + 16 * h as u32
                    ));
                }
            }
        };
    k.line(format!("mov.u32 {buffer}, 0;"));
    copy(&mut k, &dst, None);
    load(&mut k, &codes, &halves, 0, None);
    k.line(format!("mov.u32 {step}, 0;"));
    k.label("STEP")?;
    k.line(format!("add.u32 {step}, {step}, 1;"));
    k.line(format!("setp.lt.u32 {ahead}, {step}, {steps};"));
    load(
        &mut k,
        &next,
        &next_halves,
        Q8_GROUP_STEP_BYTES,
        Some(&ahead),
    );
    // the next step's slice into the other buffer, then wait for this step's
    for p in &xp {
        k.line(format!("add.u64 {p}, {p}, {};", Q8_STEP_COLUMNS * 4));
    }
    k.line(format!("xor.b32 {tmp}, {buffer}, 1;"));
    k.line(format!(
        "mad.lo.u32 {tmp}, {tmp}, {Q8_SMALL_SLICE_BYTES}, {dst};"
    ));
    copy(&mut k, &tmp, Some(&ahead));
    k.line("cp.async.wait_group 1;");
    k.line("bar.warp.sync 0xffffffff;");
    k.line(format!(
        "mad.lo.u32 {xs}, {buffer}, {Q8_SMALL_SLICE_BYTES}, {slice};"
    ));
    for (sc, h) in scales.iter().zip(&halves) {
        k.line(format!("cvt.f32.f16 {sc}, {h};"));
    }
    let wfs: Vec<Vec<_>> = (0..lane_rows)
        .map(|_| (0..4).map(|_| f(&mut k)).collect())
        .collect();
    let (v0, v1, v2, v3) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k));
    for q in 0..8usize {
        // byte i of the word over 2^23, less 2^23 + 128: the code, exactly, then its weight
        for ((row_wfs, row_codes), sc) in wfs.iter().zip(&codes).zip(&scales) {
            for (j, wf) in row_wfs.iter().enumerate() {
                k.line(format!(
                    "prmt.b32 {tmp}, {}, {magic}, {};",
                    row_codes[q],
                    0x7540 + j
                ));
                k.line(format!("mov.b32 {wf}, {tmp};"));
                k.line(format!("sub.rn.f32 {wf}, {wf}, 0f4B000080;"));
                k.line(format!("mul.rn.f32 {wf}, {wf}, {sc};"));
            }
        }
        for t in 0..tokens {
            k.line(format!(
                "ld.shared.v4.f32 {{{v0},{v1},{v2},{v3}}}, [{xs}+{}];",
                t * 128 + q * 16
            ));
            for (row_wfs, row_acc) in wfs.iter().zip(&acc) {
                let a = &row_acc[t];
                for (wf, val) in row_wfs.iter().zip([v0, v1, v2, v3]) {
                    k.line(format!("fma.rn.f32 {a}, {wf}, {val}, {a};"));
                }
            }
        }
    }
    // every lane is past this slice before the copy two steps on lands in it
    k.line("bar.warp.sync 0xffffffff;");
    k.line(format!("xor.b32 {buffer}, {buffer}, 1;"));
    for i in 0..lane_rows {
        k.line(format!(
            "add.u64 {}, {}, {Q8_GROUP_STEP_BYTES};",
            gw[i], gw[i]
        ));
        k.line(format!(
            "add.u64 {}, {}, {Q8_GROUP_STEP_BYTES};",
            gc[i], gc[i]
        ));
        for (c, nx) in codes[i].iter().zip(&next[i]) {
            k.line(format!("mov.b32 {c}, {nx};"));
        }
        k.line(format!("mov.b16 {}, {};", halves[i], next_halves[i]));
    }
    k.line(format!("@{ahead} bra STEP;"));
    // the slices are free once every warp is past its last step; partial of warp w, token t, block row b at
    // (w * tokens + t) * block_rows + b
    k.line("bar.sync 0;");
    for (i, row) in acc.iter().enumerate() {
        for (t, a) in row.iter().enumerate() {
            k.line(format!("mad.lo.u32 {tmp}, {warp}, {tokens}, {t};"));
            k.line(format!("mad.lo.u32 {tmp}, {tmp}, {block_rows}, {lane};"));
            k.line(format!("add.u32 {tmp}, {tmp}, {};", 32 * i));
            k.line(format!("shl.b32 {tmp}, {tmp}, 2;"));
            k.line(format!("add.u32 {tmp}, {tmp}, {sbase};"));
            k.line(format!("st.shared.f32 [{tmp}], {a};"));
        }
    }
    k.line("bar.sync 0;");
    // output o = tid + 256 j of the block (token o / block_rows, block row o % block_rows): its eight partials added in
    // warp order
    let total = f(&mut k);
    let outputs = tokens as u32 * block_rows;
    for j in 0..outputs / 256 {
        k.line(format!("add.u32 {dst}, {tid}, {};", 256 * j));
        k.line(format!("mov.b32 {total}, 0f00000000;"));
        for ws in 0..8u32 {
            k.line(format!("add.u32 {tmp}, {dst}, {};", ws * outputs));
            k.line(format!("shl.b32 {tmp}, {tmp}, 2;"));
            k.line(format!("add.u32 {tmp}, {tmp}, {sbase};"));
            k.line(format!("ld.shared.f32 {v0}, [{tmp}];"));
            k.line(format!("add.rn.f32 {total}, {total}, {v0};"));
        }
        k.line(format!("div.u32 {tok}, {dst}, {block_rows};"));
        k.line(format!("rem.u32 {xs}, {dst}, {block_rows};"));
        k.line(format!("add.u32 {tok}, {tok}, {tb};"));
        k.line(format!("mad.lo.u32 {xs}, {first}, 32, {xs};"));
        k.line(format!("setp.lt.u32 {more}, {tok}, {m};"));
        k.line(format!("setp.lt.and.u32 {more}, {xs}, {n}, {more};"));
        k.line(format!("mad.lo.u32 {tmp}, {tok}, {n}, {xs};"));
        k.line(format!("mad.wide.u32 {gout}, {tmp}, 4, {out};"));
        k.line(format!("@{more} st.global.f32 [{gout}], {total};"));
    }
    k.line("ret;");
    k.finish()
}

/// The launch of `q8_step_gemm_small` for an image of `n` rows of `k` columns and `m` tokens, of the kernel built with
/// [`q8_small_paired`]`(n)`.
#[must_use]
pub fn q8_small_launch_config(k: u32, n: u32, m: u32) -> Option<LaunchConfig> {
    (k > 0
        && k.is_multiple_of(Q8_STEP_COLUMNS)
        && n > 0
        && n.is_multiple_of(Q8_GROUP_ROWS)
        && m > 0)
        .then(|| LaunchConfig {
            grid: [
                m.div_ceil(Q8_SMALL_TOKENS),
                (n / Q8_GROUP_ROWS).div_ceil(if q8_small_paired(n) { 2 } else { 1 }),
                1,
            ],
            block: [256, 1, 1],
            dynamic_shared_bytes: 0,
        })
}

/// Builds `dflash_conv_f32`: the drafter's two-tap convolution with per-token coefficients,
/// `out[r][c] = (w[c][0] + previous[r][g]) * x[r - 1][c] + (w[c][1] + current[r][g]) * x[r][c]` with `g = c >> shift`,
/// the previous row zero at the first row of each block of `block` rows (a power of two). `w` holds `[previous,
/// current]` a channel; the coefficients of row `r` are the `stride` floats at `coef + r * stride + side_offset`: entry
/// `g` is the current tap's, entry `groups + g` the previous tap's. `out` must not alias `x`.
///
/// Launch: block `(256, 1, 1)`, grid `(ceil(rows * channels / 256), 1, 1)`.
///
/// # Errors
/// Only a builder error.
pub fn dflash_conv_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "dflash_conv_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["x", "taps", "coef", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in [
        "rows",
        "channels",
        "stride",
        "groups",
        "side_offset",
        "block_mask",
        "group_shift",
    ] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, taps, coef, out) = (
        k.ld_param("x")?,
        k.ld_param("taps")?,
        k.ld_param("coef")?,
        k.ld_param("out")?,
    );
    let (rows, channels, stride, groups, side, block_mask, shift) = (
        k.ld_param("rows")?,
        k.ld_param("channels")?,
        k.ld_param("stride")?,
        k.ld_param("groups")?,
        k.ld_param("side_offset")?,
        k.ld_param("block_mask")?,
        k.ld_param("group_shift")?,
    );
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let rd = |b: &mut KernelBuilder| b.reg(RegClass::B64);
    let f = |b: &mut KernelBuilder| b.reg(RegClass::F32);
    let (tid, index, total, row, channel, group, idx) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let a = rd(&mut k);
    let (past, first) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    let (current, previous, before, now, t0, t1) = (
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {index}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {index}, {index}, 256, {tid};"));
    k.line(format!("mul.lo.u32 {total}, {rows}, {channels};"));
    k.line(format!("setp.ge.u32 {past}, {index}, {total};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("div.u32 {row}, {index}, {channels};"));
    k.line(format!("mul.lo.u32 {channel}, {row}, {channels};"));
    k.line(format!("sub.u32 {channel}, {index}, {channel};"));
    k.line(format!("shr.u32 {group}, {channel}, {shift};"));
    // the coefficients of the row: coef[row * stride + side + group] (current) and [... + groups] (previous)
    k.line(format!("mad.lo.u32 {idx}, {row}, {stride}, {side};"));
    k.line(format!("add.u32 {idx}, {idx}, {group};"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 4, {coef};"));
    k.line(format!("ld.global.f32 {current}, [{a}];"));
    k.line(format!("mul.wide.u32 {a}, {groups}, 4;"));
    let b = rd(&mut k);
    k.line(format!("mad.wide.u32 {b}, {idx}, 4, {coef};"));
    k.line(format!("add.u64 {b}, {b}, {a};"));
    k.line(format!("ld.global.f32 {previous}, [{b}];"));
    // x[row][channel] and the row before it (zero at the first row of a block)
    k.line(format!("mad.wide.u32 {a}, {index}, 4, {x};"));
    k.line(format!("ld.global.f32 {now}, [{a}];"));
    k.line(format!("mov.b32 {before}, 0f00000000;"));
    k.line(format!("and.b32 {idx}, {row}, {block_mask};"));
    k.line(format!("setp.eq.u32 {first}, {idx}, 0;"));
    k.line(format!("sub.u32 {idx}, {index}, {channels};"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 4, {x};"));
    k.line(format!("@!{first} ld.global.f32 {before}, [{a}];"));
    // taps[2 * channel], taps[2 * channel + 1]
    k.line(format!("mul.wide.u32 {a}, {channel}, 8;"));
    k.line(format!("add.u64 {a}, {a}, {taps};"));
    k.line(format!("ld.global.f32 {t0}, [{a}];"));
    k.line(format!("ld.global.f32 {t1}, [{a}+4];"));
    k.line(format!("add.rn.f32 {t0}, {t0}, {previous};"));
    k.line(format!("add.rn.f32 {t1}, {t1}, {current};"));
    k.line(format!("mul.rn.f32 {t0}, {t0}, {before};"));
    k.line(format!("mul.rn.f32 {t1}, {t1}, {now};"));
    k.line(format!("add.rn.f32 {t0}, {t0}, {t1};"));
    k.line(format!("mad.wide.u32 {a}, {index}, 4, {out};"));
    k.line(format!("st.global.f32 [{a}], {t0};"));
    k.line("ret;");
    k.finish()
}

/// The launch of `dflash_conv_f32` for `rows` rows of `channels`.
#[must_use]
pub fn dflash_conv_launch_config(rows: u32, channels: u32) -> Option<LaunchConfig> {
    let threads = u64::from(rows) * u64::from(channels);
    (threads > 0 && threads <= u64::from(u32::MAX)).then(|| LaunchConfig {
        grid: [
            u32::try_from(threads.div_ceil(256)).unwrap_or(u32::MAX),
            1,
            1,
        ],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Builds `dflash_append_f16`: `ring[(first + r) * width + c] = half(source[r * width + c])` for `rows` rows.
///
/// Launch: block `(256, 1, 1)`, grid `(ceil(rows * width / 256), 1, 1)`.
///
/// # Errors
/// Only a builder error.
pub fn dflash_append_f16(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "dflash_append_f16")?;
    k.exact_block([256, 1, 1])?;
    for name in ["source", "ring"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["rows", "width", "first"] {
        k.param(name, ArgKind::U32)?;
    }
    let (source, ring) = (k.ld_param("source")?, k.ld_param("ring")?);
    let (rows, width, first) = (
        k.ld_param("rows")?,
        k.ld_param("width")?,
        k.ld_param("first")?,
    );
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let (tid, index, total, at) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (a, b) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let past = k.reg(RegClass::Pred);
    let (v, h) = (k.reg(RegClass::F32), k.reg(RegClass::B16));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {index}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {index}, {index}, 256, {tid};"));
    k.line(format!("mul.lo.u32 {total}, {rows}, {width};"));
    k.line(format!("setp.ge.u32 {past}, {index}, {total};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mad.wide.u32 {a}, {index}, 4, {source};"));
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    k.line(format!("cvt.rn.f16.f32 {h}, {v};"));
    k.line(format!("mad.lo.u32 {at}, {first}, {width}, {index};"));
    k.line(format!("mad.wide.u32 {b}, {at}, 2, {ring};"));
    k.line(format!("st.global.b16 [{b}], {h};"));
    k.line("ret;");
    k.finish()
}

/// Words of one entry of the item table of [`dflash_append_many_f16`]: the ring's address (low, high), the source row, the row count, the physical row.
pub const DFLASH_APPEND_ITEM_WORDS: u32 = 8;

/// Builds `dflash_append_many_f16`: [`dflash_append_f16`] for **several seats in one launch**. `items` is a table of
/// [`DFLASH_APPEND_ITEM_WORDS`] `u32` words an item (the ring's 64-bit address as two words, the first source row, the rows, the
/// physical position the ring takes them at), `item_base` the first item of this launch in the table; the grid's `y` is the item, its `x` covers
/// the item's `rows * width` words. The arithmetic is the single-item kernel's (`ring[(physical + r) * width + c] = half(source[(row + r) * width + c])`),
/// so the rings hold the same bits; what changes is one launch for a layer's keys (or values) of every seat instead of one for each.
///
/// Launch: block `(256, 1, 1)`, grid `(ceil(most_rows * width / 256), items, 1)`.
///
/// # Errors
/// Only a builder error.
pub fn dflash_append_many_f16(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "dflash_append_many_f16")?;
    k.exact_block([256, 1, 1])?;
    for name in ["source", "items"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["width", "item_base"] {
        k.param(name, ArgKind::U32)?;
    }
    let (source, items) = (k.ld_param("source")?, k.ld_param("items")?);
    let (width, item_base) = (k.ld_param("width")?, k.ld_param("item_base")?);
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let (tid, index, item, lo, hi, row, rows, physical, total, at) = (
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
    let (a, b, ring, cursor) = (
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    let past = k.reg(RegClass::Pred);
    let (v, h) = (k.reg(RegClass::F32), k.reg(RegClass::B16));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {index}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {index}, {index}, 256, {tid};"));
    k.line(format!("mov.u32 {item}, %ctaid.y;"));
    k.line(format!("add.u32 {item}, {item}, {item_base};"));
    k.line(format!(
        "mad.wide.u32 {cursor}, {item}, {}, {items};",
        4 * DFLASH_APPEND_ITEM_WORDS
    ));
    k.line(format!(
        "ld.global.v4.u32 {{{lo}, {hi}, {row}, {rows}}}, [{cursor}];"
    ));
    k.line(format!("ld.global.u32 {physical}, [{cursor}+16];"));
    k.line(format!("mul.lo.u32 {total}, {rows}, {width};"));
    k.line(format!("setp.ge.u32 {past}, {index}, {total};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mad.lo.u32 {at}, {row}, {width}, {index};"));
    k.line(format!("mad.wide.u32 {a}, {at}, 4, {source};"));
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    k.line(format!("cvt.rn.f16.f32 {h}, {v};"));
    k.line(format!("mov.b64 {ring}, {{{lo}, {hi}}};"));
    k.line(format!("mad.lo.u32 {at}, {physical}, {width}, {index};"));
    k.line(format!("mad.wide.u32 {b}, {at}, 2, {ring};"));
    k.line(format!("st.global.b16 [{b}], {h};"));
    k.line("ret;");
    k.finish()
}

/// The launch of `dflash_append_f16` for `rows` rows of `width`.
#[must_use]
pub fn dflash_append_launch_config(rows: u32, width: u32) -> Option<LaunchConfig> {
    dflash_conv_launch_config(rows, width)
}

/// Builds `copy_f32`: `dst[i] = src[i]` for `n` words, the capture of a target layer's residual rows.
///
/// Launch: block `(256, 1, 1)`, grid `(ceil(n / 256), 1, 1)`.
///
/// # Errors
/// Only a builder error.
pub fn copy_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "copy_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["src", "dst"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("n", ArgKind::U32)?;
    let (src, dst, n) = (k.ld_param("src")?, k.ld_param("dst")?, k.ld_param("n")?);
    let (tid, index) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    let (a, b) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let (past, v) = (k.reg(RegClass::Pred), k.reg(RegClass::F32));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {index}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {index}, {index}, 256, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {index}, {n};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mad.wide.u32 {a}, {index}, 4, {src};"));
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    k.line(format!("mad.wide.u32 {b}, {index}, 4, {dst};"));
    k.line(format!("st.global.f32 [{b}], {v};"));
    k.line("ret;");
    k.finish()
}

/// Builds `dflash_mask_words_f32`: **the words a draft never proposes written out of a head window's logits**
/// (ADR-0016 amendment of 2026-12-16): row `r` of `rows` (the grid's `x`), `[rows][window]` `f32` logits holding words
/// `from .. from + window`, each of the `count` words of `words` inside the window set to negative infinity, so the
/// window's greedy pick never takes it; a word that holds a `NaN` keeps it, so the row names no token as on every road
/// (the review of b2ccfeac1, its High 2). Launch: block `(32, 1, 1)`, grid `(rows, 1, 1)`.
///
/// # Errors
/// Only a builder error.
pub fn dflash_mask_words_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "dflash_mask_words_f32")?;
    k.exact_block([32, 1, 1])?;
    for name in ["logits", "words"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["count", "from", "window"] {
        k.param(name, ArgKind::U32)?;
    }
    let (logits, words) = (k.ld_param("logits")?, k.ld_param("words")?);
    let (count, from, window) = (
        k.ld_param("count")?,
        k.ld_param("from")?,
        k.ld_param("window")?,
    );
    let (i, row, word, at) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    let (a, b) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let (past, outside, nan) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
    );
    let (minus, held) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    k.line(format!("mov.u32 {i}, %tid.x;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mov.b32 {minus}, 0fFF800000;"));
    k.label("WORDS")?;
    k.line(format!("setp.ge.u32 {past}, {i}, {count};"));
    k.line(format!("@{past} bra DONE;"));
    k.line(format!("mad.wide.u32 {a}, {i}, 4, {words};"));
    k.line(format!("ld.global.u32 {word}, [{a}];"));
    // a word below the window wraps past it: one unsigned test holds both ends
    k.line(format!("sub.u32 {at}, {word}, {from};"));
    k.line(format!("setp.ge.u32 {outside}, {at}, {window};"));
    k.line(format!("@{outside} bra NEXT;"));
    k.line(format!("mad.lo.u32 {at}, {row}, {window}, {at};"));
    k.line(format!("mad.wide.u32 {b}, {at}, 4, {logits};"));
    k.line(format!("ld.global.f32 {held}, [{b}];"));
    k.line(format!("setp.nan.f32 {nan}, {held}, {held};"));
    k.line(format!("@!{nan} st.global.f32 [{b}], {minus};"));
    k.label("NEXT")?;
    k.line(format!("add.u32 {i}, {i}, 32;"));
    k.line("bra WORDS;");
    k.label("DONE")?;
    k.line("ret;");
    k.finish()
}

/// The head width `dflash_attention_f16` is written for.
pub const DFLASH_HEAD_WIDTH: u32 = 128;

/// Builds `dflash_attention_f16`: one block of `block` rows at logical positions `first .. first + block` over a seat's
/// ring of half keys and values (`kv_heads * 128` halves a physical position; physical = logical - `base`), non-causal:
/// row `i` sees every key `j` with `j < first + block` and `|j - (first + i)| <= radius`, the block's own keys included.
/// Scale `1 / sqrt(128)` is the caller's (`scale`). Grouped-query: head `h` reads key-value head `h / (heads /
/// kv_heads)`. The softmax is online per warp and the four warps merge in a fixed order.
///
/// Launch: block `(128, 1, 1)`, grid `(heads, block, 1)`; `query` and `output` are `[row][head][128]` `f32`.
///
/// # Errors
/// Only a builder error.
pub fn dflash_attention_f16(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "dflash_attention_f16")?;
    k.exact_block([128, 1, 1])?;
    k.shared(4 * 128 * 4 + 4 * 4 + 4 * 4, 0);
    for name in ["query", "keys", "values", "output"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in [
        "heads", "kv_heads", "first", "block", "radius", "base", "scale",
    ] {
        k.param(name, ArgKind::U32)?;
    }
    let (query, keys, values, output) = (
        k.ld_param("query")?,
        k.ld_param("keys")?,
        k.ld_param("values")?,
        k.ld_param("output")?,
    );
    let (heads, kv_heads, first, block, radius, base) = (
        k.ld_param("heads")?,
        k.ld_param("kv_heads")?,
        k.ld_param("first")?,
        k.ld_param("block")?,
        k.ld_param("radius")?,
        k.ld_param("base")?,
    );
    let scale = k.ld_param("scale")?;
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let rd = |b: &mut KernelBuilder| b.reg(RegClass::B64);
    let f = |b: &mut KernelBuilder| b.reg(RegClass::F32);
    let p = |b: &mut KernelBuilder| b.reg(RegClass::Pred);
    let (tid, lane, warp, head, row_index, kv_head, per_group) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (logical, low_l, high_l, low, high, position, tmp, tmp2) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (stride, sbase) = (r(&mut k), r(&mut k));
    let (qa, ka, va, oa, sa) = (rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k));
    let more = p(&mut k);
    let q: Vec<_> = (0..4).map(|_| f(&mut k)).collect();
    let acc: Vec<_> = (0..4).map(|_| f(&mut k)).collect();
    let (maximum, denominator, dot, kv, score, next_max, rescale, weight, shifted, t) = (
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
    );
    let (is_first, h16) = (p(&mut k), k.reg(RegClass::B16));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    k.line(format!("mov.u32 {head}, %ctaid.x;"));
    k.line(format!("mov.u32 {row_index}, %ctaid.y;"));
    k.line(format!("div.u32 {per_group}, {heads}, {kv_heads};"));
    k.line(format!("div.u32 {kv_head}, {head}, {per_group};"));
    k.line(format!(
        "mul.lo.u32 {stride}, {kv_heads}, {DFLASH_HEAD_WIDTH};"
    ));
    // the window of positions
    k.line(format!("add.u32 {logical}, {first}, {row_index};"));
    k.line(format!("setp.gt.u32 {more}, {logical}, {radius};"));
    k.line(format!("sub.u32 {low_l}, {logical}, {radius};"));
    k.line(format!("@!{more} mov.u32 {low_l}, 0;"));
    k.line(format!("add.u32 {high_l}, {logical}, {radius};"));
    k.line(format!("add.u32 {tmp}, {first}, {block};"));
    k.line(format!("sub.u32 {tmp}, {tmp}, 1;"));
    k.line(format!("min.u32 {high_l}, {high_l}, {tmp};"));
    k.line(format!("setp.gt.u32 {more}, {low_l}, {base};"));
    k.line(format!("sub.u32 {low}, {low_l}, {base};"));
    k.line(format!("@!{more} mov.u32 {low}, 0;"));
    k.line(format!("sub.u32 {high}, {high_l}, {base};"));
    // this lane's four query values: columns lane + 32 e
    k.line(format!("mad.lo.u32 {tmp}, {row_index}, {heads}, {head};"));
    k.line(format!("mul.lo.u32 {tmp}, {tmp}, {DFLASH_HEAD_WIDTH};"));
    k.line(format!("mad.wide.u32 {qa}, {tmp}, 4, {query};"));
    k.line(format!("mad.wide.u32 {oa}, {tmp}, 4, {output};"));
    for e in 0..4u32 {
        k.line(format!("mul.wide.u32 {sa}, {lane}, 4;"));
        k.line(format!("add.u64 {sa}, {sa}, {qa};"));
        k.line(format!(
            "ld.global.f32 {}, [{sa}+{}];",
            q[e as usize],
            128 * e
        ));
        k.line(format!("mov.b32 {}, 0f00000000;", acc[e as usize]));
    }
    k.line(format!("mov.b32 {maximum}, 0fFF800000;"));
    k.line(format!("mov.b32 {denominator}, 0f00000000;"));
    k.line(format!("add.u32 {position}, {low}, {warp};"));
    k.label("POSITIONS")?;
    k.line(format!("setp.gt.u32 {more}, {position}, {high};"));
    k.line(format!("@{more} bra POSITIONS_DONE;"));
    // key and value base of this position and kv head
    k.line(format!("mad.lo.u32 {tmp}, {position}, {stride}, 0;"));
    k.line(format!(
        "mad.lo.u32 {tmp2}, {kv_head}, {DFLASH_HEAD_WIDTH}, {tmp};"
    ));
    k.line(format!("mad.wide.u32 {ka}, {tmp2}, 2, {keys};"));
    k.line(format!("mad.wide.u32 {va}, {tmp2}, 2, {values};"));
    k.line(format!("mul.wide.u32 {sa}, {lane}, 2;"));
    k.line(format!("add.u64 {ka}, {ka}, {sa};"));
    k.line(format!("add.u64 {va}, {va}, {sa};"));
    k.line(format!("mov.b32 {dot}, 0f00000000;"));
    for e in 0..4u32 {
        k.line(format!("ld.global.b16 {h16}, [{ka}+{}];", 64 * e));
        k.line(format!("cvt.f32.f16 {kv}, {h16};"));
        k.line(format!("mul.rn.f32 {t}, {}, {kv};", q[e as usize]));
        k.line(format!("add.rn.f32 {dot}, {dot}, {t};"));
    }
    for offset in [16, 8, 4, 2, 1] {
        let bits = r(&mut k);
        let other = r(&mut k);
        k.line(format!("mov.b32 {bits}, {dot};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {other}, {bits}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {t}, {other};"));
        k.line(format!("add.rn.f32 {dot}, {dot}, {t};"));
    }
    k.line(format!("mov.b32 {t}, {scale};"));
    k.line(format!("mul.rn.f32 {score}, {dot}, {t};"));
    k.line(format!("max.f32 {next_max}, {maximum}, {score};"));
    // rescale of the earlier terms: exp(maximum - next_max), zero while nothing was seen
    k.line(format!("setp.eq.f32 {is_first}, {maximum}, 0fFF800000;"));
    k.line(format!("sub.rn.f32 {shifted}, {maximum}, {next_max};"));
    let e1 = emit_exp(&mut k, shifted);
    k.line(format!("mov.b32 {rescale}, {e1};"));
    k.line(format!("@{is_first} mov.b32 {rescale}, 0f00000000;"));
    k.line(format!("sub.rn.f32 {shifted}, {score}, {next_max};"));
    let e2 = emit_exp(&mut k, shifted);
    k.line(format!("mov.b32 {weight}, {e2};"));
    k.line(format!(
        "mul.rn.f32 {denominator}, {denominator}, {rescale};"
    ));
    k.line(format!(
        "add.rn.f32 {denominator}, {denominator}, {weight};"
    ));
    for e in 0..4u32 {
        k.line(format!("ld.global.b16 {h16}, [{va}+{}];", 64 * e));
        k.line(format!("cvt.f32.f16 {kv}, {h16};"));
        k.line(format!("mul.rn.f32 {t}, {}, {rescale};", acc[e as usize]));
        k.line(format!("mul.rn.f32 {kv}, {weight}, {kv};"));
        k.line(format!("add.rn.f32 {}, {t}, {kv};", acc[e as usize]));
    }
    k.line(format!("mov.b32 {maximum}, {next_max};"));
    k.line(format!("add.u32 {position}, {position}, 4;"));
    k.line("bra POSITIONS;");
    k.label("POSITIONS_DONE")?;
    // merge the four warps: each writes its sums, maximum and denominator; every thread then owns one column
    k.line(format!("mov.u32 {sbase}, smem;"));
    for e in 0..4u32 {
        k.line(format!("mad.lo.u32 {tmp}, {warp}, 128, {lane};"));
        k.line(format!("add.u32 {tmp}, {tmp}, {};", 32 * e));
        k.line(format!("shl.b32 {tmp}, {tmp}, 2;"));
        k.line(format!("add.u32 {tmp}, {tmp}, {sbase};"));
        k.line(format!("st.shared.f32 [{tmp}], {};", acc[e as usize]));
    }
    k.line(format!("setp.eq.u32 {more}, {lane}, 0;"));
    k.line(format!("shl.b32 {tmp}, {warp}, 2;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {sbase};"));
    k.line(format!("@{more} st.shared.f32 [{tmp}+2048], {maximum};"));
    k.line(format!(
        "@{more} st.shared.f32 [{tmp}+2064], {denominator};"
    ));
    k.line("bar.sync 0;");
    // thread tid is column tid
    let (overall, total, sum, factor, m_s, d_s) = (
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
    );
    k.line(format!("mov.b32 {overall}, 0fFF800000;"));
    for s in 0..4u32 {
        k.line(format!("ld.shared.f32 {m_s}, [{sbase}+{}];", 2048 + 4 * s));
        k.line(format!("max.f32 {overall}, {overall}, {m_s};"));
    }
    k.line(format!("mov.b32 {total}, 0f00000000;"));
    k.line(format!("mov.b32 {sum}, 0f00000000;"));
    for s in 0..4u32 {
        k.line(format!("ld.shared.f32 {m_s}, [{sbase}+{}];", 2048 + 4 * s));
        k.line(format!("ld.shared.f32 {d_s}, [{sbase}+{}];", 2064 + 4 * s));
        k.line(format!("setp.eq.f32 {is_first}, {m_s}, 0fFF800000;"));
        k.line(format!("sub.rn.f32 {shifted}, {m_s}, {overall};"));
        let ef = emit_exp(&mut k, shifted);
        k.line(format!("mov.b32 {factor}, {ef};"));
        k.line(format!("@{is_first} mov.b32 {factor}, 0f00000000;"));
        k.line(format!("mul.rn.f32 {t}, {d_s}, {factor};"));
        k.line(format!("add.rn.f32 {total}, {total}, {t};"));
        k.line(format!("shl.b32 {tmp}, {tid}, 2;"));
        k.line(format!("add.u32 {tmp}, {tmp}, {sbase};"));
        k.line(format!("ld.shared.f32 {t}, [{tmp}+{}];", s * 512));
        k.line(format!("mul.rn.f32 {t}, {t}, {factor};"));
        k.line(format!("add.rn.f32 {sum}, {sum}, {t};"));
    }
    k.line(format!("div.rn.f32 {sum}, {sum}, {total};"));
    k.line(format!("mul.wide.u32 {sa}, {tid}, 4;"));
    k.line(format!("add.u64 {sa}, {sa}, {oa};"));
    k.line(format!("st.global.f32 [{sa}], {sum};"));
    k.line("ret;");
    k.finish()
}

/// Words of a seat's record of [`dflash_paged_attention_f16`]: its row's first entry in the table, its block's position, the
/// first position its context holds, and a word unused.
pub const DFLASH_PAGED_RECORD_WORDS: u32 = 4;

/// Positions of a block of the paged context pool [`dflash_paged_attention_f16`] reads.
pub const DFLASH_PAGED_BLOCK: u32 = 16;

/// Warps of a block of [`dflash_paged_attention_f16`]: a tile's 128 dimensions land sixteen a warp.
pub const DFLASH_PAGED_WARPS: u32 = 8;
/// Rows of a seat's block one warp of [`dflash_paged_attention_f16`] takes, four queries.
pub const DFLASH_PAGED_ROWS_A_WARP: u32 = 4;

/// **The query heads one block of [`dflash_paged_attention_f16`] takes for a drafter of `heads` over `kv_heads`**, a warp
/// a head, all of one key-value head: eight where a key-value head's group is a multiple of eight (z-lab's Gemma 4 31B
/// drafter, 64 over 8), else four where it is a multiple of four (its 12B drafter, 32 over 8), the block's eight warps then
/// two row groups of four heads; zero where neither divides it.
#[must_use]
pub const fn dflash_paged_heads_a_block(heads: u32, kv_heads: u32) -> u32 {
    if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        return 0;
    }
    let group = heads / kv_heads;
    if group.is_multiple_of(8) {
        8
    } else if group.is_multiple_of(4) {
        4
    } else {
        0
    }
}
/// Positions of the key-value tile [`dflash_paged_attention_f16`] stages in shared memory, a lane each.
const DFLASH_PAGED_TILE: u32 = 32;
/// Words of a row of the transposed key tile (one dimension's 32 positions, padded by one so the stores meet several
/// banks).
const DFLASH_KT_STRIDE_WORDS: u32 = DFLASH_PAGED_TILE + 1;
/// Bytes of the transposed key tile: 128 dimensions of 33 `f32` words.
const DFLASH_KT_BYTES: u32 = DFLASH_HEAD_WIDTH * DFLASH_KT_STRIDE_WORDS * 4;
/// Bytes of a position's row of the value tile: 128 halves padded by eight, so a quarter-warp's 16-byte stores meet
/// every bank once.
const DFLASH_V_ROW_BYTES: u32 = (DFLASH_HEAD_WIDTH + 8) * 2;
/// Bytes of the value tile.
const DFLASH_V_BYTES: u32 = DFLASH_PAGED_TILE * DFLASH_V_ROW_BYTES;
/// Bytes of the block's queries: four rows a warp of 128 `f32` (four rows of eight heads, or eight rows of four).
const DFLASH_Q_BYTES: u32 = DFLASH_PAGED_ROWS_A_WARP * DFLASH_PAGED_WARPS * DFLASH_HEAD_WIDTH * 4;

/// **Whether [`dflash_paged_attention_f16`] takes a drafter of `heads` query heads over `kv_heads` key-value heads**:
/// every block's heads share one key-value head, so the group of a key-value head is a multiple of eight or of four
/// ([`dflash_paged_heads_a_block`]).
#[must_use]
pub const fn dflash_paged_attention_fits(heads: u32, kv_heads: u32) -> bool {
    dflash_paged_heads_a_block(heads, kv_heads) != 0
}

/// Builds `dflash_paged_attention_f16`: Gemma 4's DFlash drafter attention (ADR-0016 amendment of 2026-12-07) over **every
/// seat of a draft pass in one launch**, its keys and values in a paged pool of half-precision rows (`kv_heads * 128` halves
/// a physical position) shared by every seat. Seat `s` (the grid's `z`) reads its record at `records + 16 s`
/// ([`DFLASH_PAGED_RECORD_WORDS`] words: the entry its table row begins at, the position `P` of its block, the first
/// position `B` its context holds); a logical position `p` of the seat lies at physical `16 * table[row + p / 16] + p % 16`.
/// Row `i` of the seat's block (logical `q = P + i`, rows `s * block + i` of `query` and `output`) sees:
///
/// - `causal == 0` (a full layer): every key `B <= k < P + block`, the block's own keys included, non-causal;
/// - `causal == 1` (a sliding layer): every key `B <= k <= q` with `q - k <= radius` (z-lab's `sliding_window` of 2,048 is a
///   radius of 2,047);
/// - `causal == 2` (a non-causal layer under a radius, Meta's DFlash 2 drafter for Muse Glimmer, ADR-0016 amendment of
///   2026-12-19): every key `B <= k < P + block` with `q - k <= radius`, the block's later keys included (a block of at
///   most 16 rows lies within any radius of at least 15 on its other side).
///
/// Scale `1 / sqrt(128)` is the caller's (`scale`). Grouped-query: head `h` reads key-value head `h / (heads / kv_heads)`
/// ([`dflash_paged_attention_fits`]).
///
/// **One block reads a key-value head's positions once for 32 queries** (2026-12-13; the kernel before it read them once a
/// query and cost 2.2 ms a launch at eight seats of 2K, `evidence/TF-P02-104/gb10-gemma4-31b-nvfp4-prompt-packing-and-kernels-20261213.md`):
/// a block of eight warps takes `heads_a_block` heads of one key-value head (a warp a head, [`dflash_paged_heads_a_block`])
/// and four rows of one seat a warp: eight heads of four rows, or four heads of eight rows (warp `w` head `w % 4` of rows
/// `4 (w / 4)` on), each warp's four queries the same code either way. It walks the union of its rows' windows in tiles of 32 positions: the tile's keys land transposed in `f32` and its
/// values in half precision in shared memory, then each lane scores one position against each of its warp's four queries
/// (a fused multiply-add a dimension, ascending, then the scale), the warp keeps each query's online softmax (a butterfly
/// maximum and sum, the same on every lane), and each lane accumulates its four columns over the tile's positions
/// ascending. A position outside a query's own window weighs nothing and is never multiplied in (a NaN or infinity there
/// reaches no row that does not see it). The tiles stand at absolute multiples of 32 positions, so a query's tiles, and
/// with them its online softmax's rescale points, are the tiles over its own window whatever rows share its block: a
/// query's answer is a function of its own keys and its own order alone, whatever the seats, rows or heads beside it
/// (a tile wholly outside a query's window leaves its state as it was: a weight of nothing and a rescale of exactly one).
/// A query that sees a score that is not finite answers NaN in every column, as every other road does (the exponential's
/// clamp would otherwise turn a NaN score into a finite weight).
///
/// Launch ([`dflash_paged_attention_launch_config`]): block `(256, 1, 1)`, grid `(heads / H, ceil(block / (32 / H)), seats)`
/// for `H = heads_a_block`; `query` and `output` are `[seat][row][head][128]` `f32`. Named `dflash_paged_attention_f16` at
/// eight heads a block and `dflash_paged_attention_f16_h4` at four.
///
/// # Errors
/// [`EmitError::BadOperand`] for `heads_a_block` other than eight or four, or a builder error.
pub fn dflash_paged_attention_f16(
    target: Target,
    heads_a_block: u32,
) -> Result<PtxKernel, EmitError> {
    const WARPS: u32 = DFLASH_PAGED_WARPS;
    const QUERIES: u32 = DFLASH_PAGED_ROWS_A_WARP;
    let (heads_block, name) = match heads_a_block {
        8 => (8, "dflash_paged_attention_f16"),
        4 => (4, "dflash_paged_attention_f16_h4"),
        _ => {
            return Err(EmitError::BadOperand(
                "dflash_paged_attention_f16: eight or four heads a block",
            ));
        }
    };
    // the block's row groups (one at eight heads, two at four) and the rows it takes
    let groups = WARPS / heads_block;
    let block_rows = QUERIES * groups;
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([32 * WARPS, 1, 1])?;
    k.shared(DFLASH_KT_BYTES + DFLASH_V_BYTES + DFLASH_Q_BYTES, 0);
    for name in ["query", "keys", "values", "output", "table", "records"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["heads", "kv_heads", "block", "causal", "radius", "scale"] {
        k.param(name, ArgKind::U32)?;
    }
    let (query, keys, values, output) = (
        k.ld_param("query")?,
        k.ld_param("keys")?,
        k.ld_param("values")?,
        k.ld_param("output")?,
    );
    let (table, records) = (k.ld_param("table")?, k.ld_param("records")?);
    let (heads, kv_heads, block, causal, radius) = (
        k.ld_param("heads")?,
        k.ld_param("kv_heads")?,
        k.ld_param("block")?,
        k.ld_param("causal")?,
        k.ld_param("radius")?,
    );
    let scale = k.ld_param("scale")?;
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let rd = |b: &mut KernelBuilder| b.reg(RegClass::B64);
    let f = |b: &mut KernelBuilder| b.reg(RegClass::F32);
    let p = |b: &mut KernelBuilder| b.reg(RegClass::Pred);
    let (tid, lane, warp, head, kv_head, per_group, stride) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (seat, row_entry, first, base, unused, row0) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (head0, head_in, row_group, block_row0) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (lo, hi, tile, position, tmp, tmp2, entry, last_row) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (kt_base, v_base, q_base, at) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (ta, ka, va, ga) = (rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k));
    let (is_causal, more, inside, far) = (p(&mut k), p(&mut k), p(&mut k), p(&mut k));
    // the radius bounds a row's window from below in modes 1 and 2; only mode 1 bounds it by the row from above
    let windowed = p(&mut k);
    let column_in = p(&mut k);
    let (in_bit, absolute) = (r(&mut k), f(&mut k));
    let scale_f = f(&mut k);

    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    // the block's heads and their one key-value head; warp w takes head w % H of its row group w / H
    k.line(format!("mov.u32 {head0}, %ctaid.x;"));
    k.line(format!("mul.lo.u32 {head0}, {head0}, {heads_block};"));
    k.line(format!("div.u32 {per_group}, {heads}, {kv_heads};"));
    k.line(format!("div.u32 {kv_head}, {head0}, {per_group};"));
    k.line(format!("and.b32 {head_in}, {warp}, {};", heads_block - 1));
    k.line(format!(
        "shr.u32 {row_group}, {warp}, {};",
        heads_block.trailing_zeros()
    ));
    k.line(format!("add.u32 {head}, {head0}, {head_in};"));
    k.line(format!(
        "mul.lo.u32 {stride}, {kv_heads}, {DFLASH_HEAD_WIDTH};"
    ));
    // the seat's record: its table row, its block's position, its context's first position
    k.line(format!("mov.u32 {seat}, %ctaid.z;"));
    k.line(format!(
        "mad.wide.u32 {ta}, {seat}, {}, {records};",
        4 * DFLASH_PAGED_RECORD_WORDS
    ));
    k.line(format!(
        "ld.global.v4.u32 {{{row_entry}, {first}, {base}, {unused}}}, [{ta}];"
    ));
    k.line(format!("mov.u32 {block_row0}, %ctaid.y;"));
    k.line(format!(
        "mul.lo.u32 {block_row0}, {block_row0}, {block_rows};"
    ));
    k.line(format!(
        "mad.lo.u32 {row0}, {row_group}, {QUERIES}, {block_row0};"
    ));
    k.line(format!("setp.ne.u32 {windowed}, {causal}, 0;"));
    k.line(format!("setp.eq.u32 {is_causal}, {causal}, 1;"));
    k.line(format!("mov.u32 {kt_base}, smem;"));
    k.line(format!("add.u32 {v_base}, {kt_base}, {DFLASH_KT_BYTES};"));
    k.line(format!("add.u32 {q_base}, {v_base}, {DFLASH_V_BYTES};"));

    // each query's window: [low, high] of its own row; a row past the block weighs nothing and writes nothing
    let mut low = Vec::new();
    let mut high = Vec::new();
    let mut valid = Vec::new();
    for i in 0..QUERIES {
        let (l, h, v, logical, behind) = (r(&mut k), r(&mut k), p(&mut k), r(&mut k), r(&mut k));
        k.line(format!("add.u32 {tmp}, {row0}, {i};"));
        k.line(format!("setp.lt.u32 {v}, {tmp}, {block};"));
        k.line(format!("add.u32 {logical}, {first}, {tmp};"));
        k.line(format!("mov.u32 {l}, {base};"));
        k.line(format!("setp.gt.u32 {more}, {logical}, {radius};"));
        k.line(format!("sub.u32 {behind}, {logical}, {radius};"));
        k.line(format!("@!{more} mov.u32 {behind}, 0;"));
        k.line(format!("@{windowed} max.u32 {l}, {l}, {behind};"));
        k.line(format!("add.u32 {h}, {first}, {block};"));
        k.line(format!("sub.u32 {h}, {h}, 1;"));
        k.line(format!("@{is_causal} mov.u32 {h}, {logical};"));
        // a row past the block: an empty window
        k.line(format!("@!{v} mov.u32 {l}, 1;"));
        k.line(format!("@!{v} mov.u32 {h}, 0;"));
        low.push(l);
        high.push(h);
        valid.push(v);
    }
    // the union of the block's windows, the same in every warp: from the block's first row's low (the lowest, a row of the
    // block) to its last valid row's high (the highest)
    k.line(format!(
        "add.u32 {last_row}, {block_row0}, {};",
        block_rows - 1
    ));
    k.line(format!("sub.u32 {tmp}, {block}, 1;"));
    k.line(format!("min.u32 {last_row}, {last_row}, {tmp};"));
    k.line(format!("add.u32 {tmp}, {first}, {block_row0};"));
    k.line(format!("mov.u32 {lo}, {base};"));
    k.line(format!("setp.gt.u32 {more}, {tmp}, {radius};"));
    k.line(format!("sub.u32 {tmp2}, {tmp}, {radius};"));
    k.line(format!("@!{more} mov.u32 {tmp2}, 0;"));
    k.line(format!("@{windowed} max.u32 {lo}, {lo}, {tmp2};"));
    k.line(format!("add.u32 {hi}, {first}, {block};"));
    k.line(format!("sub.u32 {hi}, {hi}, 1;"));
    k.line(format!("@{is_causal} add.u32 {hi}, {first}, {last_row};"));

    // the block's queries into shared memory: [row][head][128] f32 over its rows and heads, a row past the block left zero
    for n in 0..(QUERIES * WARPS * DFLASH_HEAD_WIDTH) / (32 * WARPS) {
        let (idx, qi, qh, qd, rowq) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        let value = f(&mut k);
        k.line(format!("add.u32 {idx}, {tid}, {};", n * 32 * WARPS));
        k.line(format!(
            "shr.u32 {qi}, {idx}, {};",
            (heads_block * DFLASH_HEAD_WIDTH).trailing_zeros()
        ));
        k.line(format!("shr.u32 {qh}, {idx}, 7;"));
        k.line(format!("and.b32 {qh}, {qh}, {};", heads_block - 1));
        k.line(format!("and.b32 {qd}, {idx}, 127;"));
        k.line(format!("add.u32 {rowq}, {block_row0}, {qi};"));
        k.line(format!("mov.b32 {value}, 0f00000000;"));
        k.line(format!("setp.lt.u32 {inside}, {rowq}, {block};"));
        // global: ((seat * block + row) * heads + block's first head + h) * 128 + d
        k.line(format!("mad.lo.u32 {tmp}, {seat}, {block}, {rowq};"));
        k.line(format!("add.u32 {tmp2}, {head0}, {qh};"));
        k.line(format!("mad.lo.u32 {tmp}, {tmp}, {heads}, {tmp2};"));
        k.line(format!(
            "mad.lo.u32 {tmp}, {tmp}, {DFLASH_HEAD_WIDTH}, {qd};"
        ));
        k.line(format!("mad.wide.u32 {ga}, {tmp}, 4, {query};"));
        k.line(format!("@{inside} ld.global.f32 {value}, [{ga}];"));
        k.line(format!("shl.b32 {tmp}, {idx}, 2;"));
        k.line(format!("add.u32 {tmp}, {tmp}, {q_base};"));
        k.line(format!("st.shared.f32 [{tmp}], {value};"));
    }

    // each query's running maximum, denominator and this lane's four columns
    let mut maximum = Vec::new();
    let mut denominator = Vec::new();
    let mut acc = Vec::new();
    // each query's tile window (lane j's bit: position tile + j lies in its window) and whether it saw a score that is not
    // finite
    let masks: Vec<_> = (0..QUERIES).map(|_| r(&mut k)).collect();
    let not_finite: Vec<_> = (0..QUERIES).map(|_| p(&mut k)).collect();
    for flag in &not_finite {
        k.line(format!("setp.ne.u32 {flag}, {tid}, {tid};"));
    }
    for _ in 0..QUERIES {
        let (m, d) = (f(&mut k), f(&mut k));
        k.line(format!("mov.b32 {m}, 0fFF800000;"));
        k.line(format!("mov.b32 {d}, 0f00000000;"));
        let columns: Vec<_> = (0..4).map(|_| f(&mut k)).collect();
        for c in &columns {
            k.line(format!("mov.b32 {c}, 0f00000000;"));
        }
        maximum.push(m);
        denominator.push(d);
        acc.push(columns);
    }
    k.line(format!("mov.b32 {scale_f}, {scale};"));
    // the tiles stand at absolute multiples of 32: the first is the one holding the union's lowest position
    k.line(format!(
        "and.b32 {tile}, {lo}, {:#X};",
        !(DFLASH_PAGED_TILE - 1)
    ));
    k.label("TILES")?;
    k.line(format!("setp.gt.u32 {more}, {tile}, {hi};"));
    k.line(format!("@{more} bra TILES_DONE;"));
    // every warp is done with the tile before: the next one lands
    k.line("bar.sync 0;");
    // lane j stages position tile + j, warp w its sixteen dimensions w * 16 ..: keys transposed in f32, values in half
    k.line(format!("add.u32 {position}, {tile}, {lane};"));
    k.line(format!("setp.le.u32 {inside}, {position}, {hi};"));
    // a position of the first tile below the union is not read (it may lie before the seat's context)
    k.line(format!(
        "setp.ge.and.u32 {inside}, {position}, {lo}, {inside};"
    ));
    let words: Vec<_> = (0..8).map(|_| r(&mut k)).collect();
    let vwords: Vec<_> = (0..8).map(|_| r(&mut k)).collect();
    for w in words.iter().chain(&vwords) {
        k.line(format!("mov.b32 {w}, 0;"));
    }
    k.line(format!("@!{inside} bra STAGE_STORE;"));
    k.line(format!("shr.u32 {tmp}, {position}, 4;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {row_entry};"));
    k.line(format!("mad.wide.u32 {ta}, {tmp}, 4, {table};"));
    k.line(format!("ld.global.u32 {entry}, [{ta}];"));
    k.line(format!("and.b32 {tmp}, {position}, 15;"));
    k.line(format!(
        "mad.lo.u32 {entry}, {entry}, {DFLASH_PAGED_BLOCK}, {tmp};"
    ));
    k.line(format!("mul.lo.u32 {tmp}, {entry}, {stride};"));
    k.line(format!(
        "mad.lo.u32 {tmp}, {kv_head}, {DFLASH_HEAD_WIDTH}, {tmp};"
    ));
    k.line(format!("mad.lo.u32 {tmp}, {warp}, 16, {tmp};"));
    k.line(format!("mad.wide.u32 {ka}, {tmp}, 2, {keys};"));
    k.line(format!("mad.wide.u32 {va}, {tmp}, 2, {values};"));
    k.line(format!(
        "ld.global.v4.b32 {{{}, {}, {}, {}}}, [{ka}];",
        words[0], words[1], words[2], words[3]
    ));
    k.line(format!(
        "ld.global.v4.b32 {{{}, {}, {}, {}}}, [{ka}+16];",
        words[4], words[5], words[6], words[7]
    ));
    k.line(format!(
        "ld.global.v4.b32 {{{}, {}, {}, {}}}, [{va}];",
        vwords[0], vwords[1], vwords[2], vwords[3]
    ));
    k.line(format!(
        "ld.global.v4.b32 {{{}, {}, {}, {}}}, [{va}+16];",
        vwords[4], vwords[5], vwords[6], vwords[7]
    ));
    k.label("STAGE_STORE")?;
    {
        let (low_h, high_h) = (k.reg(RegClass::B16), k.reg(RegClass::B16));
        let (kv0, kv1) = (f(&mut k), f(&mut k));
        // dimension w * 16 + e of position j at word (w * 16 + e) * 33 + j
        k.line(format!(
            "mad.lo.u32 {at}, {warp}, {}, {lane};",
            16 * DFLASH_KT_STRIDE_WORDS
        ));
        k.line(format!("shl.b32 {at}, {at}, 2;"));
        k.line(format!("add.u32 {at}, {at}, {kt_base};"));
        for (n, word) in words.iter().enumerate() {
            k.line(format!("mov.b32 {{{low_h}, {high_h}}}, {word};"));
            k.line(format!("cvt.f32.f16 {kv0}, {low_h};"));
            k.line(format!("cvt.f32.f16 {kv1}, {high_h};"));
            let e = 2 * n as u32;
            k.line(format!(
                "st.shared.f32 [{at}+{}], {kv0};",
                e * DFLASH_KT_STRIDE_WORDS * 4
            ));
            k.line(format!(
                "st.shared.f32 [{at}+{}], {kv1};",
                (e + 1) * DFLASH_KT_STRIDE_WORDS * 4
            ));
        }
        // the values as they lie: position j's row, warp w's 32 bytes
        k.line(format!(
            "mad.lo.u32 {at}, {lane}, {DFLASH_V_ROW_BYTES}, {v_base};"
        ));
        k.line(format!("mad.lo.u32 {at}, {warp}, 32, {at};"));
        k.line(format!(
            "st.shared.v4.b32 [{at}], {{{}, {}, {}, {}}};",
            vwords[0], vwords[1], vwords[2], vwords[3]
        ));
        k.line(format!(
            "st.shared.v4.b32 [{at}+16], {{{}, {}, {}, {}}};",
            vwords[4], vwords[5], vwords[6], vwords[7]
        ));
    }
    k.line("bar.sync 0;");

    // the scores: lane j against each query, a fused multiply-add a dimension ascending
    let scores: Vec<_> = (0..QUERIES).map(|_| f(&mut k)).collect();
    for s in &scores {
        k.line(format!("mov.b32 {s}, 0f00000000;"));
    }
    {
        let kd: Vec<_> = (0..4).map(|_| f(&mut k)).collect();
        let qv: Vec<_> = (0..4).map(|_| f(&mut k)).collect();
        let (kt_at, q_at) = (r(&mut k), r(&mut k));
        k.line(format!("shl.b32 {kt_at}, {lane}, 2;"));
        k.line(format!("add.u32 {kt_at}, {kt_at}, {kt_base};"));
        // warp w's queries: row 4 g + i of head h (g = w / H, h = w % H) at q_base + (((4 g + i) * H + h) * 128) * 4
        k.line(format!(
            "mad.lo.u32 {q_at}, {row_group}, {}, {q_base};",
            QUERIES * heads_block * DFLASH_HEAD_WIDTH * 4
        ));
        k.line(format!(
            "mad.lo.u32 {q_at}, {head_in}, {}, {q_at};",
            DFLASH_HEAD_WIDTH * 4
        ));
        for g in 0..DFLASH_HEAD_WIDTH / 4 {
            for e in 0..4u32 {
                k.line(format!(
                    "ld.shared.f32 {}, [{kt_at}+{}];",
                    kd[e as usize],
                    (4 * g + e) * DFLASH_KT_STRIDE_WORDS * 4
                ));
            }
            for (i, s) in scores.iter().enumerate() {
                let offset = (i as u32 * heads_block * DFLASH_HEAD_WIDTH + 4 * g) * 4;
                k.line(format!(
                    "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{q_at}+{offset}];",
                    qv[0], qv[1], qv[2], qv[3]
                ));
                for e in 0..4 {
                    k.line(format!("fma.rn.f32 {s}, {}, {}, {s};", qv[e], kd[e]));
                }
            }
        }
    }
    // each query's online softmax over the tile, then its columns
    k.line(format!("add.u32 {position}, {tile}, {lane};"));
    let vh: Vec<_> = (0..4).map(|_| k.reg(RegClass::B16)).collect();
    let vf: Vec<_> = (0..4).map(|_| f(&mut k)).collect();
    let (vw0, vw1, v_at) = (r(&mut k), r(&mut k), r(&mut k));
    let mut weights = Vec::new();
    for i in 0..QUERIES as usize {
        let s = scores[i];
        let (score, tile_max, next_max, rescale, weight, shifted, sum, other) = (
            f(&mut k),
            f(&mut k),
            f(&mut k),
            f(&mut k),
            f(&mut k),
            f(&mut k),
            f(&mut k),
            f(&mut k),
        );
        let (seen, bits, obits) = (p(&mut k), r(&mut k), r(&mut k));
        k.line(format!("mul.rn.f32 {score}, {s}, {scale_f};"));
        // the position weighs in this query's window only
        k.line(format!("setp.ge.u32 {inside}, {position}, {};", low[i]));
        k.line(format!("setp.le.u32 {far}, {position}, {};", high[i]));
        k.line(format!("and.pred {inside}, {inside}, {far};"));
        k.line(format!(
            "vote.sync.ballot.b32 {}, {inside}, 0xffffffff;",
            masks[i]
        ));
        // a visible score that is not finite (NaN or an infinity) makes the query's row NaN
        k.line(format!("abs.f32 {absolute}, {score};"));
        k.line(format!(
            "setp.geu.and.f32 {far}, {absolute}, 0f7F800000, {inside};"
        ));
        k.line(format!("vote.sync.any.pred {far}, {far}, 0xffffffff;"));
        k.line(format!(
            "or.pred {}, {}, {far};",
            not_finite[i], not_finite[i]
        ));
        k.line(format!("@!{inside} mov.b32 {score}, 0fFF800000;"));
        k.line(format!("mov.b32 {tile_max}, {score};"));
        for offset in [16, 8, 4, 2, 1] {
            k.line(format!("mov.b32 {bits}, {tile_max};"));
            k.line(format!(
                "shfl.sync.bfly.b32 {obits}, {bits}, {offset}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("mov.b32 {other}, {obits};"));
            k.line(format!("max.f32 {tile_max}, {tile_max}, {other};"));
        }
        k.line(format!("max.f32 {next_max}, {}, {tile_max};", maximum[i]));
        // the earlier terms' rescale: exp(maximum - next), zero while nothing was seen
        k.line(format!("setp.eq.f32 {seen}, {}, 0fFF800000;", maximum[i]));
        k.line(format!("sub.rn.f32 {shifted}, {}, {next_max};", maximum[i]));
        let e1 = emit_exp(&mut k, shifted);
        k.line(format!("mov.b32 {rescale}, {e1};"));
        k.line(format!("@{seen} mov.b32 {rescale}, 0f00000000;"));
        // this lane's weight: exp(score - next), zero outside the window
        k.line(format!("sub.rn.f32 {shifted}, {score}, {next_max};"));
        let e2 = emit_exp(&mut k, shifted);
        k.line(format!("mov.b32 {weight}, {e2};"));
        k.line(format!("@!{inside} mov.b32 {weight}, 0f00000000;"));
        k.line(format!("mov.b32 {sum}, {weight};"));
        for offset in [16, 8, 4, 2, 1] {
            k.line(format!("mov.b32 {bits}, {sum};"));
            k.line(format!(
                "shfl.sync.bfly.b32 {obits}, {bits}, {offset}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("mov.b32 {other}, {obits};"));
            k.line(format!("add.rn.f32 {sum}, {sum}, {other};"));
        }
        k.line(format!(
            "mul.rn.f32 {}, {}, {rescale};",
            denominator[i], denominator[i]
        ));
        k.line(format!(
            "add.rn.f32 {}, {}, {sum};",
            denominator[i], denominator[i]
        ));
        k.line(format!("mov.b32 {}, {next_max};", maximum[i]));
        for c in &acc[i] {
            k.line(format!("mul.rn.f32 {c}, {c}, {rescale};"));
        }
        weights.push(weight);
    }
    // the columns: position j's weight from lane j, its values from the tile, ascending j
    k.line(format!("mad.lo.u32 {v_at}, {lane}, 8, {v_base};"));
    {
        let (wbits, wother) = (r(&mut k), r(&mut k));
        let wj = f(&mut k);
        for j in 0..DFLASH_PAGED_TILE {
            k.line(format!(
                "ld.shared.v2.b32 {{{vw0}, {vw1}}}, [{v_at}+{}];",
                j * DFLASH_V_ROW_BYTES
            ));
            k.line(format!("mov.b32 {{{}, {}}}, {vw0};", vh[0], vh[1]));
            k.line(format!("mov.b32 {{{}, {}}}, {vw1};", vh[2], vh[3]));
            for e in 0..4 {
                k.line(format!("cvt.f32.f16 {}, {};", vf[e], vh[e]));
            }
            for i in 0..QUERIES as usize {
                k.line(format!("mov.b32 {wbits}, {};", weights[i]));
                k.line(format!(
                    "shfl.sync.idx.b32 {wother}, {wbits}, {j}, 0x1f, 0xffffffff;"
                ));
                k.line(format!("mov.b32 {wj}, {wother};"));
                // position j is multiplied in only inside the query's window: a zero weight times a NaN is NaN
                k.line(format!(
                    "and.b32 {in_bit}, {}, {:#X};",
                    masks[i],
                    1_u32 << j
                ));
                k.line(format!("setp.ne.u32 {column_in}, {in_bit}, 0;"));
                for e in 0..4 {
                    let c = acc[i][e];
                    k.line(format!(
                        "@{column_in} fma.rn.f32 {c}, {wj}, {}, {c};",
                        vf[e]
                    ));
                }
            }
        }
    }
    k.line(format!("add.u32 {tile}, {tile}, {DFLASH_PAGED_TILE};"));
    k.line("bra TILES;");
    k.label("TILES_DONE")?;
    // each query's row: this lane's four columns over the denominator
    for i in 0..QUERIES as usize {
        let skip = format!("WRITTEN_{i}");
        k.line(format!("@!{} bra {skip};", valid[i]));
        k.line(format!("add.u32 {tmp}, {row0}, {i};"));
        k.line(format!("mad.lo.u32 {tmp}, {seat}, {block}, {tmp};"));
        k.line(format!("mad.lo.u32 {tmp}, {tmp}, {heads}, {head};"));
        k.line(format!("mul.lo.u32 {tmp}, {tmp}, {DFLASH_HEAD_WIDTH};"));
        k.line(format!("mad.lo.u32 {tmp}, {lane}, 4, {tmp};"));
        k.line(format!("mad.wide.u32 {ga}, {tmp}, 4, {output};"));
        for c in &acc[i] {
            k.line(format!("div.rn.f32 {c}, {c}, {};", denominator[i]));
            k.line(format!("@{} mov.b32 {c}, 0f7FC00000;", not_finite[i]));
        }
        k.line(format!(
            "st.global.v4.f32 [{ga}], {{{}, {}, {}, {}}};",
            acc[i][0], acc[i][1], acc[i][2], acc[i][3]
        ));
        k.label(&skip)?;
    }
    k.line("ret;");
    k.finish()
}

/// The launch of `dflash_paged_attention_f16` for `heads` heads over `kv_heads` (eight or four a block,
/// [`dflash_paged_heads_a_block`]; a shape it does not fit, [`dflash_paged_attention_fits`], is the caller's to refuse), a
/// block of `block` rows (four a warp) and `seats` seats.
#[must_use]
pub const fn dflash_paged_attention_launch_config(
    heads: u32,
    kv_heads: u32,
    block: u32,
    seats: u32,
) -> LaunchConfig {
    let heads_block = match dflash_paged_heads_a_block(heads, kv_heads) {
        0 => 8,
        h => h,
    };
    LaunchConfig {
        grid: [
            heads / heads_block,
            block.div_ceil(DFLASH_PAGED_ROWS_A_WARP * (DFLASH_PAGED_WARPS / heads_block)),
            seats,
        ],
        block: [32 * DFLASH_PAGED_WARPS, 1, 1],
        dynamic_shared_bytes: 0,
    }
}

/// The launch of `dflash_attention_f16` for `heads` heads and a block of `block` rows.
#[must_use]
pub const fn dflash_attention_launch_config(heads: u32, block: u32) -> LaunchConfig {
    LaunchConfig {
        grid: [heads, block, 1],
        block: [128, 1, 1],
        dynamic_shared_bytes: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kernels_build_and_the_launches_cover_their_shapes() {
        for kernel in [
            q8_step_gemm(Target::Sm121a),
            q8_step_gemm_small(Target::Sm121a, false),
            q8_step_gemm_small(Target::Sm121a, true),
            q8_step_gemm_small(Target::Sm86, true),
            dflash_conv_f32(Target::Sm121a),
            dflash_append_f16(Target::Sm121a),
            dflash_append_many_f16(Target::Sm121a),
            dflash_attention_f16(Target::Sm121a),
            dflash_paged_attention_f16(Target::Sm121a, 8),
            dflash_paged_attention_f16(Target::Sm86, 8),
            dflash_paged_attention_f16(Target::Sm121a, 4),
            dflash_paged_attention_f16(Target::Sm86, 4),
            dflash_mask_words_f32(Target::Sm121a),
            dflash_mask_words_f32(Target::Sm86),
        ] {
            assert!(kernel.is_ok());
        }
        assert!(dflash_paged_attention_f16(Target::Sm86, 2).is_err());
        // the 31B drafter (64 over 8, a pair's share 32 over 4) and the 12B's (32 over 8, a share 16 over 4)
        assert_eq!(dflash_paged_heads_a_block(64, 8), 8);
        assert_eq!(dflash_paged_heads_a_block(32, 4), 8);
        assert_eq!(dflash_paged_heads_a_block(32, 8), 4);
        assert_eq!(dflash_paged_heads_a_block(16, 4), 4);
        assert_eq!(dflash_paged_heads_a_block(16, 8), 0);
        assert!(!dflash_paged_attention_fits(24, 8));
        assert_eq!(
            dflash_paged_attention_launch_config(64, 8, 16, 3).grid,
            [8, 4, 3]
        );
        assert_eq!(
            dflash_paged_attention_launch_config(32, 8, 16, 3).grid,
            [8, 2, 3]
        );
        assert_eq!(q8_launch_config(5120, 5120, 8).unwrap().grid, [80, 1, 1]);
        assert_eq!(q8_launch_config(5120, 5120, 65).unwrap().grid, [80, 2, 1]);
        // an odd count of groups: the block's second group is past the image
        assert_eq!(q8_launch_config(512, 96, 8).unwrap().grid, [2, 1, 1]);
        assert!(q8_launch_config(5100, 5120, 8).is_none());
        assert!(q8_launch_config(5120, 5100, 8).is_none());
        assert_eq!(dflash_attention_launch_config(32, 8).grid, [32, 8, 1]);
    }
}
