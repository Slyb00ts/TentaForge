// =============================================================================
// File: q4k_token_gemm.rs
// Description: Muse Glimmer's trained product on sm_86 integer tensor cores: a Q4_K plane whose every super-block is one
//              affine run of 256 (all eight sub-scales equal, all eight sub-mins equal: meta's QAT file) against int8
//              activations of one f16 scale a token (meta's `INT8a`, the owner's default of 2026-12-19). The activation
//              quantiser (`q4k_token_quantize`), the load's repack into runs (`repack_q4k_runs`), the prompt tile
//              (`q4k_token_gemm_r{rt}_g{groups}`) and its gated epilogues (SwiGLU over an interleaved gate-and-up plane,
//              the attention's sigmoid gate) raising each token's maximum for the quantiser of a known maximum
//              (`q4k_token_quantize_known`), on the shared definition (`tenta_quant::token_int8`).
// Example: let runs = repack_q4k_runs(&raw, n, k)?; let tile = q4k_token_gemm(Target::Sm86, 8, 8)?;
// =============================================================================

//! **Numerics**: the shared definition, `tenta_quant::token_int8` (the quantiser `quantize_token_int8`, the run rule
//! `q4_k_one_run` and its plane's load rule `q4_k_plane_runs`, the product `q4_k_runs_int8_product`), which AMD's road and
//! the oracle hold to as well. The repack keeps, a row and a super-block, the shared rule's `ws` and `wm` and its 128 code
//! bytes in this tile's layout; a plane the shared rule refuses is refused by name ([`RunsRefusal`]).
//!
//! **Exact on the integer tensor cores.** A super-block is eight `mma.m16n8k32.u8.s8` into one `s32` accumulator that
//! starts at the bits of `1.5 * 2^23`; its result's bits are the f32 `1.5 * 2^23 + S` (the sum stays inside one binade),
//! so one exact subtraction is `f32(S)`. The integer sum is the same in any order, so every tiling answers the same bits,
//! and a token is one column of its group's `mma`, whose other columns cannot reach it: a token's outputs are the same
//! bits alone, in any batch, at any place. Nothing is atomic.
//!
//! **Layouts.** Activations (the quantiser's output): `xq` int8, token `i`'s 64-element pair `p` the 64 bytes at `i * K +
//! 64 p`, lane `t`'s 16 bytes at `+ 16 t`: elements `4t .. 4t+3` and `16+4t .. 16+4t+3` of block `2p`, then the same of
//! block `2p + 1` (the B fragments of both blocks' `m16n8k32`, the K-quant quantiser's layout); `xa` f32 `[M][K / 256]`
//! the code sums; `xs` f32 `[M]` the scales. Weights ([`repack_q4k_runs`]): for each 16-row tile and super-block a
//! [`RUN_TILE_BYTES`] record: the header, `g = 0..8` the four f32 `[ws(g), ws(g + 8), wm(g), wm(g + 8)]`, then four
//! 512-byte code chunks laid out as [`super::kquant_gemm::repack_q4k`] lays them (lane `(g, t)`'s 16 bytes the words
//! `qs[32c + 4t ..]` of rows `g` and `g + 8`, then `qs[32c + 16 + 4t ..]` of the same rows: chunk `c`'s low nibbles are
//! the A fragment of block `2c`, its high nibbles of block `2c + 1`).
//!
//! **The tile** (`q4k_token_gemm_r{rt}_g{groups}`): a block is `rt` warps, a warp one 16-row tile of `8 * groups` tokens,
//! the block's tokens shared; a stage is one super-block (every warp's tile record, the tokens' codes and code sums), its
//! copies `cp.async` into a ring of stages. Per stage and token group a warp runs its eight `mma` into one accumulator,
//! then each output takes its two `fma`s: no per-block conversion, factor or scale. The token tiles of a row block run
//! side by side in the grid, so its weights are read from memory once. Output `out[token][row]` f32.
//!
//! **Gated epilogues** ([`TileEpilogue`]). A product whose output is only a gate's operand writes the gated row itself,
//! and raises its token's maximum: each output `rn(acc * s)` as the plain tile forms it, the gate's instructions
//! [`token_gate_reference`]'s, so the row is its bits; the magnitude's bits (`bits & 0x7fffffff`,
//! whose order is the magnitudes' and puts a NaN past every number) folded over the warp's rows and raised into the
//! token's `u32` word by `red.global.max.u32`, an order-free maximum, so the word is the row's `amax`, a NaN kept. The
//! quantiser of a known maximum ([`q4k_token_quantize_known`]), or the next product reading the rows
//! ([`TileInput::Rows`]), then reads the word in place of a reduction: the same scale, codes and run sums. The SwiGLU reads a plane laid out by [`interleave_gate_up`] (a 16-row tile the gate's
//! eight rows over the up's same eight), so a lane holds a token's gate and up of one row in its own accumulators.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

use super::elementwise::{emit_exp, emit_silu_gate, exp_reference, silu_gate_reference};

use tenta_quant::{Q4_K_BLOCK_BYTES, Q4kRunsRefusal, q4_k_plane_runs};

/// Elements of a super-block, a run.
const RUN: usize = 256;
/// Bytes of one 16-row tile's run in the repacked layout: the 128-byte header and the 2,048 code bytes.
pub const RUN_TILE_BYTES: u32 = 128 + 2048;
/// Static shared memory a kernel may declare; past it the ring is dynamic.
const SHARED_STATIC_LIMIT: u32 = 48 * 1024;
/// The most shared memory a block of sm_86 may take.
const SHARED_MOST: u32 = 99 * 1024;
/// The bits of `1.5 * 2^23`, the accumulator's start.
const MAGIC: &str = "0x4B400000";
/// `1.5 * 2^23` as a PTX f32 literal.
const MAGIC_F32: &str = "0f4B400000";
/// Threads of the quantiser's block (one block a token).
const QUANTIZE_THREADS: u32 = 256;

/// Why a plane or a shape is refused before any driver call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunsRefusal {
    /// `K` is zero or not a multiple of 256.
    KNotWholeRuns(u32),
    /// `N` is zero or not a multiple of 16.
    NNotAMultipleOf16(u32),
    /// The plane's bytes are not `N * K / 256` blocks.
    PlaneSize {
        bytes: usize,
        want: usize,
    },
    /// A super-block whose eight sub-scales or eight sub-mins are not one value: not an affine run of 256.
    NotOneRun {
        row: usize,
        block: usize,
    },
    /// A tiling other than 1, 2, 4 or 8 row tiles and 1, 2, 4 or 8 token groups, or one whose stages do not fit.
    BadTiling,
    NoTokens,
    /// `M * N` outputs or `M * K` codes past a 32-bit index.
    IndexOverflow,
    /// More row blocks than a grid's y extent holds.
    TooManyRowBlocks,
    /// A fused quantiser's row past [`TOKEN_ROW_MOST`] elements.
    RowTooWide(u32),
}

fn check_k(k: u32) -> Result<(), RunsRefusal> {
    if k == 0 || !k.is_multiple_of(RUN as u32) {
        return Err(RunsRefusal::KNotWholeRuns(k));
    }
    Ok(())
}

/// Whether every super-block of a ggml Q4_K plane (`n` rows of `k`) is one affine run of 256: the road of this module.
#[must_use]
pub fn is_one_run_plane(raw: &[u8], n: usize, k: usize) -> bool {
    q4_k_plane_runs(raw, n, k).is_ok()
}

/// Repacks `n` rows of `k` of a ggml Q4_K plane into the tile-major runs the tile reads (module docs, *Layouts*).
///
/// # Errors
/// A shape that is not whole runs and tiles, a plane of another size, or a super-block that is not one run (by row and
/// block).
pub fn repack_q4k_runs(raw: &[u8], n: usize, k: usize) -> Result<Vec<u8>, RunsRefusal> {
    check_k(u32::try_from(k).map_err(|_| RunsRefusal::IndexOverflow)?)?;
    if n == 0 || !n.is_multiple_of(16) {
        return Err(RunsRefusal::NNotAMultipleOf16(
            u32::try_from(n).unwrap_or(u32::MAX),
        ));
    }
    let blocks = k / RUN;
    // the shared load rule: every block's run, or the first block that is not one
    let runs = q4_k_plane_runs(raw, n, k).map_err(|refusal| match refusal {
        Q4kRunsRefusal::NotWholeRuns { k } => {
            RunsRefusal::KNotWholeRuns(u32::try_from(k).unwrap_or(u32::MAX))
        }
        Q4kRunsRefusal::PlaneSize { bytes, want } => RunsRefusal::PlaneSize { bytes, want },
        Q4kRunsRefusal::NotOneRun { row, block } => RunsRefusal::NotOneRun { row, block },
    })?;
    let tile = RUN_TILE_BYTES as usize;
    let mut out = vec![0u8; n / 16 * blocks * tile];
    for t in 0..n / 16 {
        for b in 0..blocks {
            let rec = &mut out[(t * blocks + b) * tile..][..tile];
            for g in 0..8 {
                let mut words = [0f32; 4];
                for (h, row) in [t * 16 + g, t * 16 + g + 8].into_iter().enumerate() {
                    let (ws, wm) = runs[row * blocks + b];
                    words[h] = ws;
                    words[2 + h] = wm;
                }
                for (i, word) in words.iter().enumerate() {
                    rec[16 * g + 4 * i..][..4].copy_from_slice(&word.to_le_bytes());
                }
            }
            for c in 0..4 {
                for lane in 0..32 {
                    let (g, tq) = (lane / 4, lane % 4);
                    let at = 128 + 512 * c + 16 * lane;
                    for (slot, (row, off)) in [
                        (t * 16 + g, 0),
                        (t * 16 + g + 8, 0),
                        (t * 16 + g, 16),
                        (t * 16 + g + 8, 16),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let qs = (row * blocks + b) * Q4_K_BLOCK_BYTES + 16;
                        let from = qs + 32 * c + off + 4 * tq;
                        rec[at + 4 * slot..][..4].copy_from_slice(&raw[from..from + 4]);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// What the tile writes (module docs, *Gated epilogues*).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileEpilogue {
    /// `out[token][row] = rn(acc * s[token])`, `out` `[M][N]`.
    Plain,
    /// The feed-forward's SwiGLU over an [`interleave_gate_up`] plane of `N = 2 F` rows: `out[token][j]` (`[M][F]`)
    /// `silu_gate(gate_j, up_j)` ([`TokenGate::Silu`]), each operand `rn(acc * s[token])`; the token's maximum raised.
    Silu,
    /// The attention's output gate: `out[token][row]` (`[M][N]`) `v[token][row] * sigmoid(rn(acc * s[token]))`
    /// ([`TokenGate::Sigmoid`]), `v` the attended rows `[M][N]`; the token's maximum raised.
    Sigmoid,
}

impl TileEpilogue {
    const fn mark(self) -> &'static str {
        match self {
            Self::Plain => "",
            Self::Silu => "silu_",
            Self::Sigmoid => "sigmoid_",
        }
    }
}

/// What the tile reads as its tokens' activations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileInput {
    /// The codes, run sums and scales of [`q4k_token_quantize`] (or of a fused quantiser): `xq, xa, xs`.
    Codes,
    /// The `f32` rows `x` `[M][K]` and their maxima `xmax` `[M]` as a gated epilogue raised them: the block quantises
    /// each stage's run of its live tokens itself (a thread a word of four codes, its values loaded a stage ahead) into
    /// one codes region, and each lane sums the codes it reads by `dp4a` for the run sums: the codes, run sums and
    /// scale [`q4k_token_quantize_known`]'s, so the outputs are the same bits as the quantiser's and the codes tile's
    /// chain and no quantiser runs between the two products. Every row block quantises its tokens again, so it is the
    /// form of a few tokens (a decode or verify pass).
    Rows,
}

/// A ggml Q4_K plane of `2 f` rows from the gate's and the up's planes (`f` rows of `k` each) laid out for
/// [`TileEpilogue::Silu`]: rows `16 t .. 16 t + 8` the gate's rows `8 t .. 8 t + 8`, rows `16 t + 8 .. 16 t + 16` the up's
/// same rows; repack it with [`repack_q4k_runs`].
///
/// # Errors
/// An `f` that is not a multiple of 8 (`2 f` refused as not a multiple of 16), a `k` of no whole runs, or a plane of
/// another size.
pub fn interleave_gate_up(
    gate: &[u8],
    up: &[u8],
    f: usize,
    k: usize,
) -> Result<Vec<u8>, RunsRefusal> {
    check_k(u32::try_from(k).map_err(|_| RunsRefusal::IndexOverflow)?)?;
    if f == 0 || !f.is_multiple_of(8) {
        return Err(RunsRefusal::NNotAMultipleOf16(
            u32::try_from(2 * f).unwrap_or(u32::MAX),
        ));
    }
    let row = k / RUN * Q4_K_BLOCK_BYTES;
    for plane in [gate, up] {
        if plane.len() != f * row {
            return Err(RunsRefusal::PlaneSize {
                bytes: plane.len(),
                want: f * row,
            });
        }
    }
    let mut out = Vec::with_capacity(2 * f * row);
    for t in 0..f / 8 {
        out.extend_from_slice(&gate[8 * t * row..][..8 * row]);
        out.extend_from_slice(&up[8 * t * row..][..8 * row]);
    }
    Ok(out)
}

/// The launch of the quantiser for `K` and `M`: block `(256, 1, 1)`, grid `(M, 1, 1)`.
///
/// # Errors
/// [`RunsRefusal`] naming the violated part of the contract.
pub fn quantize_launch_config(k: u32, m: u32) -> Result<LaunchConfig, RunsRefusal> {
    check_k(k)?;
    if m == 0 {
        return Err(RunsRefusal::NoTokens);
    }
    if u64::from(m) * u64::from(k) > 1 << 32 {
        return Err(RunsRefusal::IndexOverflow);
    }
    Ok(LaunchConfig {
        grid: [m, 1, 1],
        block: [QUANTIZE_THREADS, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Builds `q4k_token_quantize` for `target`: parameters `x, xq, xa, xs, k, m` (`x` `[M][K]` f32, the rest as the module's
/// *Layouts*), one block of 256 threads a token: the row's `amax` reduced over the block, then each thread's 16-byte
/// pieces (one lane's B fragments of a pair of blocks) quantised and written, and each run's code sum reduced over the
/// sixteen threads of its pieces.
///
/// # Errors
/// A builder error.
pub fn q4k_token_quantize(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "q4k_token_quantize")?;
    k.exact_block([QUANTIZE_THREADS, 1, 1])?;
    k.shared(64, 0);
    for name in ["x", "xq", "xa", "xs"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, xq, xa, xs) = (
        k.ld_param("x")?,
        k.ld_param("xq")?,
        k.ld_param("xa")?,
        k.ld_param("xs")?,
    );
    let kk = k.ld_param("k")?;
    let token = emit_token(&mut k, kk);
    // the row's f32 at x + 4 * (tok * K)
    let (at, xrow) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    k.line(format!("shl.b64 {at}, {}, 2;", token.row));
    k.line(format!("add.u64 {xrow}, {x}, {at};"));
    // ---- amax: each thread its elements tid, tid + 256, ..; NaN kept ----
    let (amax, v, i) = (
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::B32),
    );
    let more = k.reg(RegClass::Pred);
    k.line(format!("mov.b32 {amax}, 0f00000000;"));
    k.line(format!("mov.u32 {i}, {};", token.tid));
    k.line(format!("setp.lt.u32 {more}, {i}, {kk};"));
    k.line(format!("@!{more} bra AMAX_DONE;"));
    k.label("AMAX")?;
    k.line(format!("mad.wide.u32 {at}, {i}, 4, {xrow};"));
    k.line(format!("ld.global.nc.f32 {v}, [{at}];"));
    k.line(format!("abs.f32 {v}, {v};"));
    k.line(format!("max.NaN.f32 {amax}, {amax}, {v};"));
    k.line(format!("add.u32 {i}, {i}, {QUANTIZE_THREADS};"));
    k.line(format!("setp.lt.u32 {more}, {i}, {kk};"));
    k.line(format!("@{more} bra AMAX;"));
    k.label("AMAX_DONE")?;
    emit_block_max(&mut k, amax, &token, 0, QUANTIZE_THREADS);
    let s = emit_token_scale(&mut k, amax, &token, xs);
    emit_units(
        &mut k,
        RowSource::Global(xrow),
        s,
        kk,
        &token,
        [xq, xa],
        Some(QUANTIZE_THREADS),
    )?;
    k.line("ret;");
    k.finish()
}

/// The launch of [`q4k_token_quantize_known`] for `K` and `M`: block `(256, 1, 1)`, grid `(ceil(K / 4096), M, 1)`, a
/// thread a 16-byte unit.
///
/// # Errors
/// [`RunsRefusal`] naming the violated part of the contract.
pub fn known_quantize_launch_config(k: u32, m: u32) -> Result<LaunchConfig, RunsRefusal> {
    let mut config = quantize_launch_config(k, m)?;
    if m > 65_535 {
        return Err(RunsRefusal::IndexOverflow);
    }
    config.grid = [(k / 16).div_ceil(QUANTIZE_THREADS), m, 1];
    Ok(config)
}

/// Builds `q4k_token_quantize_known` for `target`: parameters `x, amax, xq, xa, xs, k, m` (`x` `[M][K]` f32, `amax` `[M]`
/// the rows' maxima as a gated epilogue raised them, the magnitude's bits; the outputs as the module's *Layouts*): a
/// thread a 16-byte unit, the token's scale from its word (block 0's thread 0 stores it), its codes and run sums as
/// [`q4k_token_quantize`] forms them. The words are the caller's to zero before the product that raises them.
///
/// # Errors
/// A builder error.
pub fn q4k_token_quantize_known(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "q4k_token_quantize_known")?;
    k.exact_block([QUANTIZE_THREADS, 1, 1])?;
    for name in ["x", "amax", "xq", "xa", "xs"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, words, xq, xa, xs) = (
        k.ld_param("x")?,
        k.ld_param("amax")?,
        k.ld_param("xq")?,
        k.ld_param("xa")?,
        k.ld_param("xs")?,
    );
    let kk = k.ld_param("k")?;
    let token = TokenBlock {
        tid: k.reg(RegClass::B32),
        tok: k.reg(RegClass::B32),
        lane: k.reg(RegClass::B32),
        warp: k.reg(RegClass::B32),
        row: k.reg(RegClass::B64),
    };
    let tmp = k.reg(RegClass::B32);
    k.line(format!("mov.u32 {}, %tid.x;", token.tid));
    k.line(format!("mov.u32 {tmp}, %ctaid.x;"));
    k.line(format!(
        "mad.lo.u32 {}, {tmp}, {QUANTIZE_THREADS}, {};",
        token.tid, token.tid
    ));
    k.line(format!("mov.u32 {}, %ctaid.y;", token.tok));
    k.line(format!("and.b32 {}, {}, 31;", token.lane, token.tid));
    k.line(format!("shr.u32 {}, {}, 5;", token.warp, token.tid));
    k.line(format!("mul.wide.u32 {}, {}, {kk};", token.row, token.tok));
    let (at, xrow) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let amax = k.reg(RegClass::F32);
    k.line(format!("mul.wide.u32 {at}, {}, 4;", token.tok));
    k.line(format!("add.u64 {at}, {at}, {words};"));
    k.line(format!("ld.global.f32 {amax}, [{at}];"));
    k.line(format!("shl.b64 {at}, {}, 2;", token.row));
    k.line(format!("add.u64 {xrow}, {x}, {at};"));
    let s = emit_token_scale(&mut k, amax, &token, xs);
    emit_units(
        &mut k,
        RowSource::Global(xrow),
        s,
        kk,
        &token,
        [xq, xa],
        None,
    )?;
    k.line("ret;");
    k.finish()
}

/// A token's block: `tid`, `tok` (`%ctaid.x`), `lane`, `warp` and `row` (`tok * K`, the token's first code).
struct TokenBlock {
    tid: Reg,
    tok: Reg,
    lane: Reg,
    warp: Reg,
    row: Reg,
}

/// The registers of a token's block over rows of `kk` elements.
fn emit_token(k: &mut KernelBuilder, kk: Reg) -> TokenBlock {
    let token = TokenBlock {
        tid: k.reg(RegClass::B32),
        tok: k.reg(RegClass::B32),
        lane: k.reg(RegClass::B32),
        warp: k.reg(RegClass::B32),
        row: k.reg(RegClass::B64),
    };
    k.line(format!("mov.u32 {}, %tid.x;", token.tid));
    k.line(format!("mov.u32 {}, %ctaid.x;", token.tok));
    k.line(format!("and.b32 {}, {}, 31;", token.lane, token.tid));
    k.line(format!("shr.u32 {}, {}, 5;", token.warp, token.tid));
    k.line(format!("mul.wide.u32 {}, {}, {kk};", token.row, token.tok));
    token
}

/// Every thread's `amax` folded into the block's maximum, a NaN kept: the warp's butterfly, then the eight warps' words
/// through the shared words at `slot` in ascending order; every thread holds it after.
fn emit_block_max(k: &mut KernelBuilder, amax: Reg, token: &TokenBlock, slot: u32, threads: u32) {
    let v = k.reg(RegClass::F32);
    for off in [16, 8, 4, 2, 1] {
        k.line(format!(
            "shfl.sync.bfly.b32 {v}, {amax}, {off}, 31, 0xffffffff;"
        ));
        k.line(format!("max.NaN.f32 {amax}, {amax}, {v};"));
    }
    let (sb, tmp, first) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::Pred),
    );
    k.line(format!("mov.u32 {sb}, smem;"));
    k.line(format!("setp.eq.u32 {first}, {}, 0;", token.lane));
    k.line(format!("mad.lo.u32 {tmp}, {}, 4, {sb};", token.warp));
    k.line(format!("@{first} st.shared.f32 [{tmp}+{slot}], {amax};"));
    k.line("bar.sync 0;");
    // the warps' words read four at a time, every read issued before the first maximum
    let words = emit_shared_words(k, sb, slot, threads / 32);
    k.line(format!("mov.b32 {amax}, {};", words[0]));
    for word in &words[1..] {
        k.line(format!("max.NaN.f32 {amax}, {amax}, {word};"));
    }
}

/// The `count` f32 words at `base + slot` of shared memory read into registers four at a time (`count` a multiple of
/// four, `slot` 16-byte aligned), every read issued before any is used; the registers in the words' order.
fn emit_shared_words(k: &mut KernelBuilder, base: Reg, slot: u32, count: u32) -> Vec<Reg> {
    let words: Vec<Reg> = (0..count).map(|_| k.reg(RegClass::F32)).collect();
    for (i, four) in words.chunks(4).enumerate() {
        k.line(format!(
            "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{base}+{}];",
            four[0],
            four[1],
            four[2],
            four[3],
            slot + 16 * i as u32
        ));
    }
    words
}

/// The scale `s = f32(f16(max(amax / 127, 2^-24)))` of a row's maximum (`tenta_quant::token_int8_scale`); its register.
fn emit_scale(k: &mut KernelBuilder, amax: Reg) -> Reg {
    let (s, h) = (k.reg(RegClass::F32), k.reg(RegClass::B16));
    k.line(format!("div.rn.f32 {s}, {amax}, 0f42FE0000;"));
    k.line(format!("max.NaN.f32 {s}, {s}, 0f33800000;"));
    k.line(format!("cvt.rn.f16.f32 {h}, {s};"));
    k.line(format!("cvt.f32.f16 {s}, {h};"));
    s
}

/// The token's scale `s = f32(f16(max(amax / 127, 2^-24)))` (`tenta_quant::token_int8_scale`), stored by thread 0 at
/// `xs[tok]`; its register.
fn emit_token_scale(k: &mut KernelBuilder, amax: Reg, token: &TokenBlock, xs: Reg) -> Reg {
    let s = emit_scale(k, amax);
    let (first, at) = (k.reg(RegClass::Pred), k.reg(RegClass::B64));
    k.line(format!("setp.eq.u32 {first}, {}, 0;", token.tid));
    k.line(format!("mul.wide.u32 {at}, {}, 4;", token.tok));
    k.line(format!("add.u64 {at}, {at}, {xs};"));
    k.line(format!("@{first} st.global.f32 [{at}], {s};"));
    s
}

/// The inverse root of a row's mean square from every thread's `partial` (its elements' squares in ascending order): the
/// warp's butterfly by `add.rn`, the [`FUSED_THREADS`]` / 32` warp sums through the shared words at `slot` added in
/// ascending order from `+0`, `div.rn` by `float(W)`, `add.rn eps`, `sqrt.rn`, `div.rn 1 / root`
/// ([`token_rms_reference`]'s order); every thread holds it after.
fn emit_norm_inverse(
    k: &mut KernelBuilder,
    partial: Reg,
    token: &TokenBlock,
    count: Reg,
    eps: Reg,
    slot: u32,
) -> Reg {
    let (peer, total, value, inverse) = (
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
    );
    let (at, leader) = (k.reg(RegClass::B32), k.reg(RegClass::Pred));
    for offset in [16, 8, 4, 2, 1] {
        k.line(format!(
            "shfl.sync.bfly.b32 {peer}, {partial}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("add.rn.f32 {partial}, {partial}, {peer};"));
    }
    k.line(format!("setp.eq.u32 {leader}, {}, 0;", token.lane));
    k.line(format!("mov.u32 {at}, smem;"));
    k.line(format!("mad.lo.u32 {at}, {}, 4, {at};", token.warp));
    k.line(format!("@{leader} st.shared.f32 [{at}+{slot}], {partial};"));
    k.line("bar.sync 0;");
    k.line(format!("mov.u32 {at}, smem;"));
    k.line(format!("mov.b32 {total}, 0f00000000;"));
    for word in emit_shared_words(k, at, slot, FUSED_THREADS / 32) {
        k.line(format!("add.rn.f32 {total}, {total}, {word};"));
    }
    k.line(format!("cvt.rn.f32.u32 {value}, {count};"));
    k.line(format!("div.rn.f32 {total}, {total}, {value};"));
    k.line(format!("add.rn.f32 {total}, {total}, {eps};"));
    k.line(format!("sqrt.rn.f32 {total}, {total};"));
    k.line(format!("div.rn.f32 {inverse}, 0f3F800000, {total};"));
    inverse
}

/// **A row's norm as the fused quantisers form it**: thread `t` of [`FUSED_THREADS`] sums the squares of elements
/// `t, t + T, ..` in ascending order (each square rounded, then added), each warp's 32 partials folded by the butterfly
/// (offsets 16, 8, 4, 2, 1), the warp sums added in ascending order from `+0`, the mean `total / W`, then
/// `1 / sqrt(mean + eps)`, and each element `v * inverse`, then times its gain where one is given.
#[must_use]
pub fn token_rms_reference(row: &[f32], gain: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let threads = FUSED_THREADS as usize;
    let partial: Vec<f32> = (0..threads)
        .map(|t| {
            row.iter()
                .skip(t)
                .step_by(threads)
                .fold(0.0_f32, |sum, v| sum + v * v)
        })
        .collect();
    let total = partial
        .as_chunks::<32>()
        .0
        .iter()
        .fold(0.0_f32, |total, warp| {
            let mut lanes = warp.to_vec();
            for offset in [16usize, 8, 4, 2, 1] {
                let before = lanes.clone();
                for (l, lane) in lanes.iter_mut().enumerate() {
                    *lane = before[l] + before[l ^ offset];
                }
            }
            total + lanes[0]
        });
    let inverse = 1.0 / (total / row.len() as f32 + eps).sqrt();
    match gain {
        Some(gain) => row.iter().zip(gain).map(|(v, g)| v * inverse * g).collect(),
        None => row.iter().map(|v| v * inverse).collect(),
    }
}

/// Where a quantiser's units read the row's `f32` values.
#[derive(Clone, Copy)]
enum RowSource {
    /// The row's first element in global memory.
    Global(Reg),
    /// The row's first element in shared memory (a 32-bit shared address).
    Shared(Reg),
}

/// The row's codes and run sums under scale `s` (the module's *Layouts*): unit `u` (16 bytes) of `K / 16`, `tid + T j`
/// over the block's `threads` `T` (`None`: unit `tid` alone, the grid covering the row),
/// a run's sixteen units sixteen aligned lanes, each code `clamp(rni(x / s), ±127)` (`tenta_quant::token_int8_code`),
/// each run's sum reduced over its sixteen lanes.
fn emit_units(
    k: &mut KernelBuilder,
    source: RowSource,
    s: Reg,
    kk: Reg,
    token: &TokenBlock,
    [xq, xa]: [Reg; 2],
    threads: Option<u32>,
) -> Result<(), EmitError> {
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (units, u, piece, run, t4, base, tmp) = (r(k), r(k), r(k), r(k), r(k), r(k), r(k));
    let (ok, more) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    let at = k.reg(RegClass::B64);
    let tid = token.tid;
    k.line(format!("shr.u32 {units}, {kk}, 4;"));
    k.line(format!("mov.u32 {u}, {tid};"));
    k.label("UNIT")?;
    k.line(format!("setp.lt.u32 {ok}, {u}, {units};"));
    // element base of the unit: run * 256 + 64 (piece / 4) + 4 (piece % 4); its 16 values at +0, +16, +32, +48
    k.line(format!("shr.u32 {run}, {u}, 4;"));
    k.line(format!("and.b32 {piece}, {u}, 15;"));
    k.line(format!("shr.u32 {tmp}, {piece}, 2;"));
    k.line(format!("and.b32 {t4}, {piece}, 3;"));
    k.line(format!("shl.b32 {base}, {run}, 8;"));
    k.line(format!("mad.lo.u32 {base}, {tmp}, 64, {base};"));
    k.line(format!("mad.lo.u32 {base}, {t4}, 4, {base};"));
    let words = [0; 4].map(|_| r(k));
    let sum = r(k);
    let shared_at = r(k);
    k.line(format!("mov.u32 {sum}, 0;"));
    match source {
        RowSource::Global(xrow) => k.line(format!("mad.wide.u32 {at}, {base}, 4, {xrow};")),
        RowSource::Shared(srow) => k.line(format!("mad.lo.u32 {shared_at}, {base}, 4, {srow};")),
    };
    for (wi, word) in words.iter().enumerate() {
        let vals = [0; 4].map(|_| fr(k));
        let list = format!("{{{}, {}, {}, {}}}", vals[0], vals[1], vals[2], vals[3]);
        match source {
            RowSource::Global(_) => k.line(format!(
                "@{ok} ld.global.nc.v4.f32 {list}, [{at}+{}];",
                64 * wi
            )),
            RowSource::Shared(_) => k.line(format!(
                "@{ok} ld.shared.v4.f32 {list}, [{shared_at}+{}];",
                64 * wi
            )),
        };
        k.line(format!("mov.u32 {word}, 0;"));
        for (bi, val) in vals.iter().enumerate() {
            let (y, q) = (fr(k), r(k));
            k.line(format!("div.rn.f32 {y}, {val}, {s};"));
            k.line(format!("cvt.rni.s32.f32 {q}, {y};"));
            k.line(format!("min.s32 {q}, {q}, 127;"));
            k.line(format!("max.s32 {q}, {q}, -127;"));
            k.line(format!("@!{ok} mov.u32 {q}, 0;"));
            k.line(format!("add.s32 {sum}, {sum}, {q};"));
            k.line(format!("bfi.b32 {word}, {q}, {word}, {}, 8;", 8 * bi));
        }
    }
    // the unit's 16 bytes at xq + tok * K + 16 u
    k.line(format!("mul.wide.u32 {at}, {u}, 16;"));
    k.line(format!("add.u64 {at}, {at}, {};", token.row));
    k.line(format!("add.u64 {at}, {at}, {xq};"));
    k.line(format!(
        "@{ok} st.global.v4.u32 [{at}], {{{}, {}, {}, {}}};",
        words[0], words[1], words[2], words[3]
    ));
    let other = r(k);
    for off in [8, 4, 2, 1] {
        k.line(format!(
            "shfl.sync.bfly.b32 {other}, {sum}, {off}, 31, 0xffffffff;"
        ));
        k.line(format!("add.s32 {sum}, {sum}, {other};"));
    }
    let (lead, sf) = (k.reg(RegClass::Pred), fr(k));
    k.line(format!("and.b32 {tmp}, {u}, 15;"));
    k.line(format!("setp.eq.and.u32 {lead}, {tmp}, 0, {ok};"));
    k.line(format!("cvt.rn.f32.s32 {sf}, {sum};"));
    // xa[tok * (K / 256) + run]
    k.line(format!("shr.u32 {tmp}, {kk}, 8;"));
    k.line(format!("mad.lo.u32 {tmp}, {}, {tmp}, {run};", token.tok));
    k.line(format!("mad.wide.u32 {at}, {tmp}, 4, {xa};"));
    k.line(format!("@{lead} st.global.f32 [{at}], {sf};"));
    let Some(threads) = threads else {
        return Ok(());
    };
    // every thread turns together, so the shuffles see whole warps: the loop runs while any unit of the warp's turn is left
    k.line(format!("add.u32 {u}, {u}, {threads};"));
    k.line(format!("sub.u32 {tmp}, {u}, {tid};"));
    k.line(format!("setp.lt.u32 {more}, {tmp}, {units};"));
    k.line(format!("@{more} bra UNIT;"));
    Ok(())
}

/// The most elements of a row the fused quantisers ([`token_norm_quantize`], [`token_sigmoid_gate_quantize`]) take: 8,192, eight a
/// thread, so a norm holds its row in registers (Muse's hidden 6,656, the attention's 4,096), and the row's 32 KiB in
/// shared memory leave room for several blocks an SM.
pub const TOKEN_ROW_MOST: u32 = 8_192;

/// Threads of a fused quantiser's block (one block a token): 32 warps, so a lone decode token's row is walked by a whole
/// SM's warps and a prompt's blocks fill an SM though each holds its row in shared memory.
pub const FUSED_THREADS: u32 = 1024;

/// Bytes of one reduction's words: a word a warp of [`FUSED_THREADS`].
const WARP_WORDS: u32 = 4 * FUSED_THREADS / 32;

/// Bytes of reduction words ahead of a fused quantiser's row in shared memory: the two norms' (at 0 and
/// [`WARP_WORDS`]) and the maximum's (at `2 WARP_WORDS`).
const FUSED_WORDS: u32 = 3 * WARP_WORDS;

/// What [`token_norm_quantize`] quantises: a residual row's norm, after what update.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenNorm {
    /// `rms(x, eps) * gain`: the output norm before the head, or a layer's input norm of a stream already formed.
    Plain,
    /// `x = rms(x, eps)` written back (Muse's normed embedding, no gain), then `rms(x, eps) * gain`: the first layer.
    Entry,
    /// `x += rms(u, post_eps) * post_gain` written back (a sandwich norm's output added to the stream), then
    /// `rms(x, eps) * gain`: after the attention's output projection and after the feed-forward's down projection.
    Sandwich,
}

impl TokenNorm {
    const fn mark(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::Entry => "entry",
            Self::Sandwich => "sandwich",
        }
    }
}

/// A gated row of two operands, as the gated epilogues ([`TileEpilogue`]) and [`token_sigmoid_gate_quantize`] form it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenGate {
    /// `(g * sigmoid(g)) * v`: the feed-forward's SwiGLU, `g` the gate's and `v` the up projection's row
    /// (`super::elementwise::silu_gate_reference`).
    Silu,
    /// `v * sigmoid(g)`, `sigmoid(g) = 1 / (1 + exp(-g))`: the attention's output gate, `v` the attended row and `g` the
    /// gate projection's.
    Sigmoid,
}

/// The launch of a fused quantiser over `m` tokens of `w` elements: block `(1024, 1, 1)`, grid `(M, 1, 1)`, the row and
/// the reduction words in dynamic shared memory.
///
/// # Errors
/// [`RunsRefusal`]: a `w` that is not whole runs or past [`TOKEN_ROW_MOST`], no token, or codes past a 32-bit index.
pub fn fused_launch_config(w: u32, m: u32) -> Result<LaunchConfig, RunsRefusal> {
    check_k(w)?;
    if w > TOKEN_ROW_MOST {
        return Err(RunsRefusal::RowTooWide(w));
    }
    let mut config = quantize_launch_config(w, m)?;
    config.block = [FUSED_THREADS, 1, 1];
    config.dynamic_shared_bytes = FUSED_WORDS + 4 * w;
    Ok(config)
}

/// Builds `q4k_token_{plain,entry,sandwich}_norm` for `target`: parameters `x, u, post_gain, gain, xq, xa, xs, w, eps,
/// post_eps` (`x` and `u` `[M][W]` f32, the gains `[W]`, the outputs the module's *Layouts* over `W`), one block of
/// [`FUSED_THREADS`] threads a token. The norm's order is [`token_rms_reference`]'s (thread `t` sums the squares of
/// elements `t, t + 1024, ..` by `mul.rn` then `add.rn`, each warp's butterfly, the 32 warp sums ascending, `div.rn` by
/// `W`, `add.rn eps`, `sqrt.rn`, `div.rn 1 / root`, each element `(v * inverse) * gain`), so a row is its bits. A
/// thread holds its eight elements in registers, every load issued at once (the gains' while the stream's norm is
/// reduced); the normed row is put in shared memory, its maximum taken, and it is quantised as [`q4k_token_quantize`]
/// quantises a row: the shared definition's codes, run sums and scale of those values. `Plain` reads neither `u` nor `post_gain`; `Entry` reads no `u` and no `post_gain` and writes `x` back;
/// `Sandwich` writes `x` back. Launch [`fused_launch_config`].
///
/// # Errors
/// A builder error.
pub fn token_norm_quantize(target: Target, form: TokenNorm) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, &format!("q4k_token_{}_norm", form.mark()))?;
    k.exact_block([FUSED_THREADS, 1, 1])?;
    k.shared(0, FUSED_WORDS + 4 * TOKEN_ROW_MOST);
    for name in ["x", "u", "post_gain", "gain", "xq", "xa", "xs"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("w", ArgKind::U32)?;
    k.param("eps", ArgKind::F32)?;
    k.param("post_eps", ArgKind::F32)?;
    let (x, u, post_gain, gain) = (
        k.ld_param("x")?,
        k.ld_param("u")?,
        k.ld_param("post_gain")?,
        k.ld_param("gain")?,
    );
    let (xq, xa, xs) = (k.ld_param("xq")?, k.ld_param("xa")?, k.ld_param("xs")?);
    let (w, eps, post_eps) = (
        k.ld_param("w")?,
        k.ld_param("eps")?,
        k.ld_param("post_eps")?,
    );
    let token = emit_token(&mut k, w);
    let (xrow, urow, at) = (
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    // thread t's elements t + 1024 j, j < 8, in registers: the row's byte offset of element t, its shared address
    k.line(format!("shl.b64 {at}, {}, 2;", token.row));
    k.line(format!("add.u64 {xrow}, {x}, {at};"));
    k.line(format!("add.u64 {urow}, {u}, {at};"));
    k.line(format!("mul.wide.u32 {at}, {}, 4;", token.tid));
    k.line(format!("add.u64 {xrow}, {xrow}, {at};"));
    k.line(format!("add.u64 {urow}, {urow}, {at};"));
    let (post_gain_at, gain_at) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    k.line(format!("add.u64 {post_gain_at}, {post_gain}, {at};"));
    k.line(format!("add.u64 {gain_at}, {gain}, {at};"));
    let srow = k.reg(RegClass::B32);
    k.line(format!("mov.u32 {srow}, smem;"));
    k.line(format!("add.u32 {srow}, {srow}, {FUSED_WORDS};"));
    let sat = k.reg(RegClass::B32);
    k.line(format!("mad.lo.u32 {sat}, {}, 4, {srow};", token.tid));
    let per = (TOKEN_ROW_MOST / FUSED_THREADS) as usize;
    let inside: Vec<Reg> = (0..per)
        .map(|j| {
            let (p, i) = (k.reg(RegClass::Pred), k.reg(RegClass::B32));
            k.line(format!(
                "add.u32 {i}, {}, {};",
                token.tid,
                FUSED_THREADS as usize * j
            ));
            k.line(format!("setp.lt.u32 {p}, {i}, {w};"));
            p
        })
        .collect();
    let f =
        |k: &mut KernelBuilder| -> Vec<Reg> { (0..per).map(|_| k.reg(RegClass::F32)).collect() };
    // every load of the first norm issued at once, a missing element zero
    let load = |k: &mut KernelBuilder, into: &[Reg], from: Reg, cached: bool| {
        for (j, (reg, p)) in into.iter().zip(&inside).enumerate() {
            k.line(format!("mov.b32 {reg}, 0f00000000;"));
            k.line(format!(
                "@{p} ld.global{}.f32 {reg}, [{from}+{}];",
                if cached { ".nc" } else { "" },
                4 * FUSED_THREADS as usize * j
            ));
        }
    };
    // the squares in ascending order (each rounded, then added), only of elements inside the row
    let squares = |k: &mut KernelBuilder, of: &[Reg]| -> Reg {
        let (partial, square) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
        k.line(format!("mov.b32 {partial}, 0f00000000;"));
        for (v, p) in of.iter().zip(&inside) {
            k.line(format!("mul.rn.f32 {square}, {v}, {v};"));
            k.line(format!("@{p} add.rn.f32 {partial}, {partial}, {square};"));
        }
        partial
    };
    let xs_regs = f(&mut k);
    load(&mut k, &xs_regs, xrow, false);
    let stream = match form {
        TokenNorm::Plain => xs_regs,
        TokenNorm::Entry => {
            let inverse = {
                let partial = squares(&mut k, &xs_regs);
                emit_norm_inverse(&mut k, partial, &token, w, eps, 0)
            };
            for (j, (v, p)) in xs_regs.iter().zip(&inside).enumerate() {
                k.line(format!("mul.rn.f32 {v}, {v}, {inverse};"));
                k.line(format!(
                    "@{p} st.global.f32 [{xrow}+{}], {v};",
                    4 * FUSED_THREADS as usize * j
                ));
            }
            xs_regs
        }
        TokenNorm::Sandwich => {
            let (us, post) = (f(&mut k), f(&mut k));
            load(&mut k, &us, urow, false);
            load(&mut k, &post, post_gain_at, true);
            let inverse = {
                let partial = squares(&mut k, &us);
                emit_norm_inverse(&mut k, partial, &token, w, post_eps, 0)
            };
            for (j, (((v, uv), g), p)) in
                xs_regs.iter().zip(&us).zip(&post).zip(&inside).enumerate()
            {
                k.line(format!("mul.rn.f32 {uv}, {uv}, {inverse};"));
                k.line(format!("mul.rn.f32 {uv}, {uv}, {g};"));
                k.line(format!("add.rn.f32 {v}, {v}, {uv};"));
                k.line(format!(
                    "@{p} st.global.f32 [{xrow}+{}], {v};",
                    4 * FUSED_THREADS as usize * j
                ));
            }
            xs_regs
        }
    };
    // the gains, loaded while the stream's norm is reduced
    let gains = f(&mut k);
    load(&mut k, &gains, gain_at, true);
    let inverse = {
        let partial = squares(&mut k, &stream);
        emit_norm_inverse(&mut k, partial, &token, w, eps, WARP_WORDS)
    };
    // the normed row in shared memory and its maximum
    let (amax, magnitude) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    k.line(format!("mov.b32 {amax}, 0f00000000;"));
    for (j, ((v, g), p)) in stream.iter().zip(&gains).zip(&inside).enumerate() {
        k.line(format!("mul.rn.f32 {v}, {v}, {inverse};"));
        k.line(format!("mul.rn.f32 {v}, {v}, {g};"));
        k.line(format!(
            "@{p} st.shared.f32 [{sat}+{}], {v};",
            4 * FUSED_THREADS as usize * j
        ));
        k.line(format!("abs.f32 {magnitude}, {v};"));
        k.line(format!("@{p} max.NaN.f32 {amax}, {amax}, {magnitude};"));
    }
    emit_block_max(&mut k, amax, &token, 2 * WARP_WORDS, FUSED_THREADS);
    let s = emit_token_scale(&mut k, amax, &token, xs);
    emit_units(
        &mut k,
        RowSource::Shared(srow),
        s,
        w,
        &token,
        [xq, xa],
        Some(FUSED_THREADS),
    )?;
    k.line("ret;");
    k.finish()
}

/// Builds `q4k_token_sigmoid_gate` for `target`: parameters `g, v, xq, xa, xs, w, g_row, v_row` (token `t`'s operands the
/// `w` f32 at `g + 4 t g_row` and `v + 4 t v_row`; the outputs the module's *Layouts* over `W`), one block of
/// [`FUSED_THREADS`] threads a token: each element's gated value ([`TokenGate::Sigmoid`]; the exponential
/// `super::elementwise::exp_reference`'s instructions, a NaN kept) held in shared memory, its maximum taken, and the row
/// quantised as [`q4k_token_quantize`] quantises it: the prompt's road for the attention's gate, where the gate
/// projection's [`TileEpilogue::Sigmoid`] costs more than this pass (a decode's takes the epilogue). The SwiGLU has no
/// such pass: [`TileEpilogue::Silu`] is ahead at every token count. Launch [`fused_launch_config`].
///
/// # Errors
/// A builder error.
pub fn token_sigmoid_gate_quantize(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "q4k_token_sigmoid_gate")?;
    k.exact_block([FUSED_THREADS, 1, 1])?;
    k.shared(0, FUSED_WORDS + 4 * TOKEN_ROW_MOST);
    for name in ["g", "v", "xq", "xa", "xs"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["w", "g_row", "v_row"] {
        k.param(name, ArgKind::U32)?;
    }
    let (gp, vp) = (k.ld_param("g")?, k.ld_param("v")?);
    let (xq, xa, xs) = (k.ld_param("xq")?, k.ld_param("xa")?, k.ld_param("xs")?);
    let (w, g_row, v_row) = (k.ld_param("w")?, k.ld_param("g_row")?, k.ld_param("v_row")?);
    let token = emit_token(&mut k, w);
    let (grow, vrow, at) = (
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    k.line(format!("mul.wide.u32 {at}, {}, {g_row};", token.tok));
    k.line(format!("shl.b64 {at}, {at}, 2;"));
    k.line(format!("add.u64 {grow}, {gp}, {at};"));
    k.line(format!("mul.wide.u32 {at}, {}, {v_row};", token.tok));
    k.line(format!("shl.b64 {at}, {at}, 2;"));
    k.line(format!("add.u64 {vrow}, {vp}, {at};"));
    let (srow, sat, i) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    k.line(format!("mov.u32 {srow}, smem;"));
    k.line(format!("add.u32 {srow}, {srow}, {FUSED_WORDS};"));
    let (gv, vv, amax, mag) = (
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
    );
    let more = k.reg(RegClass::Pred);
    k.line(format!("mov.b32 {amax}, 0f00000000;"));
    k.line(format!("mov.u32 {i}, {};", token.tid));
    k.line(format!("setp.lt.u32 {more}, {i}, {w};"));
    k.line(format!("@!{more} bra GATED_DONE;"));
    k.label("GATED")?;
    k.line(format!("mad.wide.u32 {at}, {i}, 4, {grow};"));
    k.line(format!("ld.global.f32 {gv}, [{at}];"));
    k.line(format!("mad.wide.u32 {at}, {i}, 4, {vrow};"));
    k.line(format!("ld.global.f32 {vv}, [{at}];"));
    let value = {
        let (t, sig, out) = (
            k.reg(RegClass::F32),
            k.reg(RegClass::F32),
            k.reg(RegClass::F32),
        );
        k.line(format!("neg.f32 {t}, {gv};"));
        let e = emit_exp(&mut k, t);
        k.line(format!("add.rn.f32 {sig}, {e}, 0f3F800000;"));
        k.line(format!("div.rn.f32 {sig}, 0f3F800000, {sig};"));
        k.line(format!("mul.rn.f32 {out}, {vv}, {sig};"));
        out
    };
    k.line(format!("mad.lo.u32 {sat}, {i}, 4, {srow};"));
    k.line(format!("st.shared.f32 [{sat}], {value};"));
    k.line(format!("abs.f32 {mag}, {value};"));
    k.line(format!("max.NaN.f32 {amax}, {amax}, {mag};"));
    k.line(format!("add.u32 {i}, {i}, {FUSED_THREADS};"));
    k.line(format!("setp.lt.u32 {more}, {i}, {w};"));
    k.line(format!("@{more} bra GATED;"));
    k.label("GATED_DONE")?;
    emit_block_max(&mut k, amax, &token, 2 * WARP_WORDS, FUSED_THREADS);
    let s = emit_token_scale(&mut k, amax, &token, xs);
    emit_units(
        &mut k,
        RowSource::Shared(srow),
        s,
        w,
        &token,
        [xq, xa],
        Some(FUSED_THREADS),
    )?;
    k.line("ret;");
    k.finish()
}

/// The gated row as the gated epilogues and [`token_sigmoid_gate_quantize`] form it: [`TokenGate::Silu`]
/// `super::elementwise::silu_gate_reference(g, v)`, [`TokenGate::Sigmoid`] `v * (1 / (1 + exp(-g)))` with
/// `super::elementwise::exp_reference`.
#[must_use]
pub fn token_gate_reference(gate: TokenGate, g: &[f32], v: &[f32]) -> Vec<f32> {
    g.iter()
        .zip(v)
        .map(|(&g, &v)| match gate {
            TokenGate::Silu => silu_gate_reference(g, v),
            TokenGate::Sigmoid => v * (1.0 / (exp_reference(-g) + 1.0)),
        })
        .collect()
}

/// The normed row [`token_norm_quantize`] quantises and the stream it leaves in `x`, as the kernel forms them
/// ([`token_rms_reference`]'s order): `(normed, x after)`.
#[must_use]
pub fn token_norm_reference(
    form: TokenNorm,
    [x, u, post_gain, gain]: [&[f32]; 4],
    eps: f32,
    post_eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let stream = match form {
        TokenNorm::Plain => x.to_vec(),
        TokenNorm::Entry => token_rms_reference(x, None, eps),
        TokenNorm::Sandwich => x
            .iter()
            .zip(token_rms_reference(u, Some(post_gain), post_eps))
            .map(|(x, p)| x + p)
            .collect(),
    };
    (token_rms_reference(&stream, Some(gain), eps), stream)
}

/// A tile's shared memory: `act` and `sums` the codes (four 64-byte rows a token) and the tokens' `f32` run sums in each
/// ring buffer for [`TileInput::Codes`] (offsets within it); for [`TileInput::Rows`] the codes once past the ring
/// (`act` absolute) and no sums (the lanes sum the codes they read); `weights` the warps' records within a buffer,
/// `buffer` a stage's bytes, `depth` the stages, `total` the bytes.
#[derive(Clone, Copy)]
struct StageLayout {
    act: u32,
    sums: u32,
    weights: u32,
    buffer: u32,
    depth: u32,
    total: u32,
}

/// The layout of a tile of `row_tiles` warps and `groups` token groups reading `input`; `None` where two stages do not
/// fit a block's shared memory.
const fn stage_layout(row_tiles: u32, groups: usize, input: TileInput) -> Option<StageLayout> {
    let tokens = 8 * groups as u32;
    let codes = 256 * tokens + 4 * tokens;
    let weights_bytes = row_tiles * RUN_TILE_BYTES;
    match input {
        TileInput::Codes => {
            let buffer = codes + weights_bytes;
            let fits = SHARED_STATIC_LIMIT / buffer;
            let depth = if fits >= 4 {
                4
            } else if fits >= 2 {
                fits
            } else {
                2
            };
            if buffer * depth > SHARED_MOST {
                return None;
            }
            Some(StageLayout {
                act: 0,
                sums: 256 * tokens,
                weights: codes,
                buffer,
                depth,
                total: buffer * depth,
            })
        }
        TileInput::Rows => {
            let buffer = weights_bytes;
            let fits = (SHARED_STATIC_LIMIT - 256 * tokens) / buffer;
            let depth = if fits >= 4 {
                4
            } else if fits >= 2 {
                fits
            } else {
                2
            };
            let ring = buffer * depth;
            if ring + 256 * tokens > SHARED_MOST {
                return None;
            }
            Some(StageLayout {
                act: ring,
                sums: 0,
                weights: 0,
                buffer,
                depth,
                total: ring + 256 * tokens,
            })
        }
    }
}

/// The launch of the tile of `row_tiles` warps and `groups` token groups reading `input` for `K`, `N` and `M`: block
/// `(32 * row_tiles, 1, 1)`, grid `(ceil(M / (8 * groups)), ceil(N / (16 * row_tiles)), 1)`, and the shared bytes as
/// dynamic ones where they pass 48 KiB.
///
/// # Errors
/// [`RunsRefusal`] naming the violated part of the contract.
pub fn tile_launch_config(
    k: u32,
    n: u32,
    m: u32,
    row_tiles: u32,
    groups: usize,
    input: TileInput,
) -> Result<LaunchConfig, RunsRefusal> {
    if !matches!(row_tiles, 1 | 2 | 4 | 8) || !matches!(groups, 1 | 2 | 4 | 8) {
        return Err(RunsRefusal::BadTiling);
    }
    let Some(layout) = stage_layout(row_tiles, groups, input) else {
        return Err(RunsRefusal::BadTiling);
    };
    check_k(k)?;
    if n == 0 || !n.is_multiple_of(16) {
        return Err(RunsRefusal::NNotAMultipleOf16(n));
    }
    if m == 0 {
        return Err(RunsRefusal::NoTokens);
    }
    if u64::from(m) * u64::from(k) > 1 << 32 || u64::from(m) * u64::from(n) > 1 << 32 {
        return Err(RunsRefusal::IndexOverflow);
    }
    let row_blocks = (n / 16).div_ceil(row_tiles);
    if row_blocks > 65_535 {
        return Err(RunsRefusal::TooManyRowBlocks);
    }
    Ok(LaunchConfig {
        grid: [m.div_ceil(8 * groups as u32), row_blocks, 1],
        block: [32 * row_tiles, 1, 1],
        dynamic_shared_bytes: if layout.total > SHARED_STATIC_LIMIT {
            layout.total
        } else {
            0
        },
    })
}

/// Builds `q4k_token_{epilogue}gemm{_rows}_r{row_tiles}_g{groups}` for `target`: parameters `w, xq, xa, xs, out, k, n,
/// m` (`w` the [`repack_q4k_runs`] weights, the activations of [`q4k_token_quantize`], `out` `[M][N]` f32; `w` and `xq`
/// 16-byte aligned), the definition's bits at every tiling; [`TileInput::Rows`] takes `x, xmax` in place of `xq, xa,
/// xs` (`x` 16-byte aligned); a gated [`TileEpilogue`] takes `v, amax` after `out` (`v` the
/// sigmoid gate's attended rows `[M][N]`, read by no other form; `amax` `[M]` the tokens' `u32` words, zeroed by the
/// caller, raised to each gated row's maximum). Launch: [`tile_launch_config`] (`N` the plane's rows: `2 F` for the
/// SwiGLU).
///
/// # Panics
/// For `row_tiles` not 1, 2, 4 or 8, `groups` not 1, 2, 4 or 8, or stages past the block's shared memory.
///
/// # Errors
/// A builder error.
#[allow(clippy::too_many_lines)]
pub fn q4k_token_gemm(
    target: Target,
    row_tiles: u32,
    groups: usize,
    epilogue: TileEpilogue,
    input: TileInput,
) -> Result<PtxKernel, EmitError> {
    assert!(matches!(row_tiles, 1 | 2 | 4 | 8), "1, 2, 4 or 8 row tiles");
    assert!(matches!(groups, 1 | 2 | 4 | 8), "1, 2, 4 or 8 token groups");
    let rt = row_tiles;
    let tokens = 8 * groups as u32;
    let threads = 32 * rt;
    let rows = input == TileInput::Rows;
    let layout = stage_layout(rt, groups, input).expect("the stages fit a block's shared memory");
    let StageLayout {
        act: act_off,
        sums: sum_off,
        weights: w_off,
        buffer,
        depth,
        total,
    } = layout;
    let ring = buffer * depth;
    let mut k = KernelBuilder::new(
        target,
        &format!(
            "q4k_token_{}gemm{}_r{rt}_g{groups}",
            epilogue.mark(),
            if rows { "_rows" } else { "" }
        ),
    )?;
    k.exact_block([threads, 1, 1])?;
    if total > SHARED_STATIC_LIMIT {
        k.shared(0, total);
    } else {
        k.shared(total, 0);
    }
    let gated = epilogue != TileEpilogue::Plain;
    let inputs: &[&str] = if rows {
        &["x", "xmax"]
    } else {
        &["xq", "xa", "xs"]
    };
    k.param("w", ArgKind::Ptr)?;
    for name in inputs {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("out", ArgKind::Ptr)?;
    if gated {
        k.param("v", ArgKind::Ptr)?;
        k.param("amax", ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let w = k.ld_param("w")?;
    // rows: `xq` the f32 rows, `xa` their maxima' words; codes: the quantiser's codes, run sums and scales
    let (xq, xa, xs) = if rows {
        (k.ld_param("x")?, k.ld_param("xmax")?, None)
    } else {
        (
            k.ld_param("xq")?,
            k.ld_param("xa")?,
            Some(k.ld_param("xs")?),
        )
    };
    let out = k.ld_param("out")?;
    let gate_words = if gated {
        Some((k.ld_param("v")?, k.ld_param("amax")?))
    } else {
        None
    };
    let (kk, n, m) = (k.ld_param("k")?, k.ld_param("n")?, k.ld_param("m")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);

    let (tid, warp, lane, g, t) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {g}, {lane}, 2;"));
    k.line(format!("and.b32 {t}, {lane}, 3;"));
    let (nb, ntiles, tile, tilec, tok_base, one_less, tmp) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let live = pr(&mut k);
    k.line(format!("shr.u32 {nb}, {kk}, 8;"));
    k.line(format!("shr.u32 {ntiles}, {n}, 4;"));
    k.line(format!("mov.u32 {tmp}, %ctaid.x;"));
    k.line(format!("mul.lo.u32 {tok_base}, {tmp}, {tokens};"));
    k.line(format!("mov.u32 {tmp}, %ctaid.y;"));
    k.line(format!("mad.lo.u32 {tile}, {tmp}, {rt}, {warp};"));
    k.line(format!("sub.u32 {one_less}, {m}, 1;"));
    // a warp past the last tile copies and computes the last one and stores nothing
    k.line(format!("setp.lt.u32 {live}, {tile}, {ntiles};"));
    k.line(format!("sub.u32 {tmp}, {ntiles}, 1;"));
    k.line(format!("min.u32 {tilec}, {tile}, {tmp};"));
    let sbase = r(&mut k);
    k.line(format!("mov.u32 {sbase}, smem;"));

    // The copies a thread queues for a stage, their sources advanced a run at a time.
    // The warp's tile record: chunks `lane + 32 i` of its 136 sixteen-byte chunks.
    let w_src = rd(&mut k);
    k.line(format!("mul.lo.u32 {tmp}, {tilec}, {nb};"));
    k.line(format!("mul.wide.u32 {w_src}, {tmp}, {RUN_TILE_BYTES};"));
    k.line(format!("add.u64 {w_src}, {w_src}, {w};"));
    let off64 = rd(&mut k);
    k.line(format!("mul.wide.u32 {off64}, {lane}, 16;"));
    k.line(format!("add.u64 {w_src}, {w_src}, {off64};"));
    let w_dst = r(&mut k);
    k.line(format!(
        "mad.lo.u32 {w_dst}, {warp}, {RUN_TILE_BYTES}, {w_off};"
    ));
    k.line(format!("mad.lo.u32 {w_dst}, {lane}, 16, {w_dst};"));
    let chunks = RUN_TILE_BYTES / 16;
    let w_rounds = chunks.div_ceil(32);
    let w_ok: Vec<Reg> = (0..w_rounds)
        .map(|i| {
            let ok = pr(&mut k);
            k.line(format!("setp.lt.u32 {ok}, {lane}, {};", chunks - 32 * i));
            ok
        })
        .collect();
    // The token tile's codes: copy `c` of `16 tokens`, token `c / 16`, piece `c % 16` (pair `piece / 4`, lane quad
    // `piece % 4`) to `((piece / 4) * tokens + token) * 64 + 16 (piece % 4)`.
    let mut act = Vec::new();
    for h in 0..if rows {
        0
    } else {
        (16 * tokens).div_ceil(threads)
    } {
        let (c, tok, piece, tokc, dst) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        let (src, ok) = (rd(&mut k), pr(&mut k));
        k.line(format!("add.u32 {c}, {tid}, {};", threads * h));
        k.line(format!("shr.u32 {tok}, {c}, 4;"));
        k.line(format!("and.b32 {piece}, {c}, 15;"));
        k.line(format!("add.u32 {tokc}, {tok_base}, {tok};"));
        k.line(format!("setp.lt.u32 {ok}, {tokc}, {m};"));
        k.line(format!("setp.lt.and.u32 {ok}, {c}, {}, {ok};", 16 * tokens));
        k.line(format!("min.u32 {tokc}, {tokc}, {one_less};"));
        k.line(format!("mul.wide.u32 {src}, {tokc}, {kk};"));
        k.line(format!("add.u64 {src}, {src}, {xq};"));
        k.line(format!("mul.wide.u32 {off64}, {piece}, 16;"));
        k.line(format!("add.u64 {src}, {src}, {off64};"));
        k.line(format!("shr.u32 {tmp}, {piece}, 2;"));
        k.line(format!("mad.lo.u32 {tmp}, {tmp}, {tokens}, {tok};"));
        k.line(format!("shl.b32 {dst}, {tmp}, 6;"));
        k.line(format!("and.b32 {tmp}, {piece}, 3;"));
        k.line(format!("mad.lo.u32 {dst}, {tmp}, 16, {dst};"));
        k.line(format!("add.u32 {dst}, {dst}, {act_off};"));
        act.push((src, dst, ok));
    }
    // The token tile's code sums of the run: thread `tid + threads h` copies token `tid + threads h`'s.
    let mut sum_copies = Vec::new();
    for h in 0..if rows { 0 } else { tokens.div_ceil(threads) } {
        let (s_src, s_dst, s_ok) = (rd(&mut k), r(&mut k), pr(&mut k));
        let (v, tokc) = (r(&mut k), r(&mut k));
        k.line(format!("add.u32 {v}, {tid}, {};", threads * h));
        k.line(format!("add.u32 {tokc}, {tok_base}, {v};"));
        k.line(format!("setp.lt.u32 {s_ok}, {tokc}, {m};"));
        k.line(format!("setp.lt.and.u32 {s_ok}, {v}, {tokens}, {s_ok};"));
        k.line(format!("min.u32 {tokc}, {tokc}, {one_less};"));
        k.line(format!("mul.lo.u32 {tmp}, {tokc}, {nb};"));
        k.line(format!("mul.wide.u32 {s_src}, {tmp}, 4;"));
        k.line(format!("add.u64 {s_src}, {s_src}, {xa};"));
        k.line(format!("min.u32 {tmp}, {v}, {};", tokens - 1));
        k.line(format!("mad.lo.u32 {s_dst}, {tmp}, 4, {sum_off};"));
        sum_copies.push((s_src, s_dst, s_ok));
    }
    // Rows: the words a thread quantises each stage, word `u = tid + threads h` of `64 tokens`, token `u / 64`, its
    // elements `4 (u % 64) ..` of the run, prefetched a stage ahead into `values` from `source` (advanced a run a stage):
    // its codes' word to `codes` (the copy's layout: pair `wt / 16`, block `(wt % 16) / 8`, half `(wt % 8) / 4`, quad
    // `wt % 4`, `wt = u % 64`), its token's scale, whether it lies inside the tile's tokens, whether its token is live,
    // and whether its warp holds a live token.
    struct Word {
        source: Reg,
        codes: Reg,
        scale: Reg,
        values: [Reg; 4],
        inside: Reg,
        ok: Reg,
        any: Reg,
    }
    let mut words = Vec::new();
    for h in 0..if rows {
        (64 * tokens).div_ceil(threads)
    } else {
        0
    } {
        let (u, tok, wt, tokc) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        let word = Word {
            source: rd(&mut k),
            codes: r(&mut k),
            scale: fr(&mut k),
            values: [0; 4].map(|_| fr(&mut k)),
            inside: pr(&mut k),
            ok: pr(&mut k),
            any: pr(&mut k),
        };
        k.line(format!("add.u32 {u}, {tid}, {};", threads * h));
        k.line(format!("shr.u32 {tok}, {u}, 6;"));
        k.line(format!("and.b32 {wt}, {u}, 63;"));
        k.line(format!("add.u32 {tokc}, {tok_base}, {tok};"));
        k.line(format!(
            "setp.lt.u32 {}, {u}, {};",
            word.inside,
            64 * tokens
        ));
        k.line(format!(
            "setp.lt.and.u32 {}, {tokc}, {m}, {};",
            word.ok, word.inside
        ));
        k.line(format!(
            "vote.sync.any.pred {}, {}, 0xffffffff;",
            word.any, word.ok
        ));
        // the codes: act + ((wt / 16) tokens + tok) 64 + 16 (wt % 4) + 8 ((wt % 16) / 8) + 4 ((wt % 8) / 4), absolute
        k.line(format!("shr.u32 {tmp}, {wt}, 4;"));
        k.line(format!("mad.lo.u32 {tmp}, {tmp}, {tokens}, {tok};"));
        k.line(format!("shl.b32 {}, {tmp}, 6;", word.codes));
        k.line(format!("and.b32 {tmp}, {wt}, 3;"));
        k.line(format!(
            "mad.lo.u32 {}, {tmp}, 16, {};",
            word.codes, word.codes
        ));
        k.line(format!("bfe.u32 {tmp}, {wt}, 3, 1;"));
        k.line(format!(
            "mad.lo.u32 {}, {tmp}, 8, {};",
            word.codes, word.codes
        ));
        k.line(format!("bfe.u32 {tmp}, {wt}, 2, 1;"));
        k.line(format!(
            "mad.lo.u32 {}, {tmp}, 4, {};",
            word.codes, word.codes
        ));
        k.line(format!(
            "add.u32 {}, {}, {act_off};",
            word.codes, word.codes
        ));
        k.line(format!("add.u32 {}, {}, {sbase};", word.codes, word.codes));
        // the source: x + 4 (tok K + 4 wt), the first run's
        k.line(format!("min.u32 {tokc}, {tokc}, {one_less};"));
        k.line(format!("mul.wide.u32 {}, {tokc}, {kk};", word.source));
        k.line(format!("mul.wide.u32 {off64}, {wt}, 4;"));
        k.line(format!(
            "add.u64 {}, {}, {off64};",
            word.source, word.source
        ));
        k.line(format!("shl.b64 {}, {}, 2;", word.source, word.source));
        k.line(format!("add.u64 {}, {}, {xq};", word.source, word.source));
        // the token's scale from its word, and the first run's values
        let (maximum, at64) = (fr(&mut k), rd(&mut k));
        k.line(format!("mad.wide.u32 {at64}, {tokc}, 4, {xa};"));
        k.line(format!("ld.global.f32 {maximum}, [{at64}];"));
        let scale = emit_scale(&mut k, maximum);
        k.line(format!("mov.f32 {}, {scale};", word.scale));
        let v = word.values;
        k.line(format!(
            "@{} ld.global.v4.f32 {{{}, {}, {}, {}}}, [{}];",
            word.ok, v[0], v[1], v[2], v[3], word.source
        ));
        k.line(format!("add.u64 {}, {}, 1024;", word.source, word.source));
        words.push(word);
    }
    let at = r(&mut k);
    // Queues the stage the sources stand at into the buffer at `buf` (under `guard`) and advances them.
    let issue = |k: &mut KernelBuilder, guard: Reg, buf: Reg| {
        k.line(format!("add.u32 {at}, {buf}, {w_dst};"));
        for (i, ok) in w_ok.iter().enumerate() {
            let both = k.reg(RegClass::Pred);
            k.line(format!("and.pred {both}, {guard}, {ok};"));
            k.line(format!(
                "@{both} cp.async.cg.shared.global [{at}+{}], [{w_src}+{}], 16;",
                512 * i,
                512 * i
            ));
        }
        k.line(format!("add.u64 {w_src}, {w_src}, {RUN_TILE_BYTES};"));
        for &(src, dst, ok) in &act {
            let both = k.reg(RegClass::Pred);
            k.line(format!("and.pred {both}, {guard}, {ok};"));
            k.line(format!("add.u32 {at}, {buf}, {dst};"));
            k.line(format!(
                "@{both} cp.async.cg.shared.global [{at}], [{src}], 16;"
            ));
            k.line(format!("add.u64 {src}, {src}, 256;"));
        }
        for &(s_src, s_dst, s_ok) in &sum_copies {
            let both = k.reg(RegClass::Pred);
            k.line(format!("and.pred {both}, {guard}, {s_ok};"));
            k.line(format!("add.u32 {at}, {buf}, {s_dst};"));
            k.line(format!(
                "@{both} cp.async.ca.shared.global [{at}], [{s_src}], 4;"
            ));
            k.line(format!("add.u64 {s_src}, {s_src}, 4;"));
        }
        k.line("cp.async.commit_group;");
    };

    let (ib, cb) = (r(&mut k), r(&mut k));
    let guard = pr(&mut k);
    for s in 0..depth - 1 {
        k.line(format!("setp.lt.u32 {guard}, {s}, {nb};"));
        k.line(format!("add.u32 {ib}, {sbase}, {};", s * buffer));
        issue(&mut k, guard, ib);
    }
    let (ibo, cbo) = (r(&mut k), r(&mut k));
    k.line(format!("mov.u32 {ibo}, {};", (depth - 1) * buffer));
    k.line(format!("mov.u32 {cbo}, 0;"));

    // the outputs' f32 chains, and each stage's integer accumulators
    let acc: Vec<[Reg; 4]> = (0..groups).map(|_| [0; 4].map(|_| fr(&mut k))).collect();
    for reg in acc.iter().flatten() {
        k.line(format!("mov.b32 {reg}, 0f00000000;"));
    }
    let magic = [0; 4].map(|_| {
        let reg = r(&mut k);
        k.line(format!("mov.b32 {reg}, {MAGIC};"));
        reg
    });
    // where a lane reads within a buffer: its tile's header row `g` and code chunks, its tokens' fragments and sums
    let (w_rd, h_rd, b_rd, a_rd) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!(
        "mad.lo.u32 {w_rd}, {warp}, {RUN_TILE_BYTES}, {w_off};"
    ));
    k.line(format!("mad.lo.u32 {h_rd}, {g}, 16, {w_rd};"));
    k.line(format!("mad.lo.u32 {w_rd}, {lane}, 16, {w_rd};"));
    k.line(format!("add.u32 {w_rd}, {w_rd}, 128;"));
    k.line(format!("mad.lo.u32 {b_rd}, {g}, 64, {act_off};"));
    k.line(format!("mad.lo.u32 {b_rd}, {t}, 16, {b_rd};"));
    k.line(format!("mad.lo.u32 {a_rd}, {t}, 8, {sum_off};"));

    let (i_reg, more) = (r(&mut k), pr(&mut k));
    k.line(format!("mov.u32 {i_reg}, 0;"));
    k.label("STAGE")?;
    k.line(format!("cp.async.wait_group {};", depth - 2));
    k.line("bar.sync 0;");
    k.line(format!("add.u32 {tmp}, {i_reg}, {};", depth - 1));
    k.line(format!("setp.lt.u32 {more}, {tmp}, {nb};"));
    k.line(format!("add.u32 {ib}, {sbase}, {ibo};"));
    k.line(format!("add.u32 {cb}, {sbase}, {cbo};"));
    issue(&mut k, more, ib);
    // rows: this stage's words quantised into the codes (warps of no live token pass) and the next run's values
    // prefetched, then a barrier
    let ahead = pr(&mut k);
    if rows {
        k.line(format!("add.u32 {tmp}, {i_reg}, 1;"));
        k.line(format!("setp.lt.u32 {ahead}, {tmp}, {nb};"));
    }
    for (h, word) in words.iter().enumerate() {
        k.line(format!("@!{} bra WORD_{h}_DONE;", word.any));
        let packed = r(&mut k);
        k.line(format!("mov.u32 {packed}, 0;"));
        for (bi, val) in word.values.iter().enumerate() {
            let (y, q) = (fr(&mut k), r(&mut k));
            k.line(format!("div.rn.f32 {y}, {val}, {};", word.scale));
            k.line(format!("cvt.rni.s32.f32 {q}, {y};"));
            k.line(format!("min.s32 {q}, {q}, 127;"));
            k.line(format!("max.s32 {q}, {q}, -127;"));
            k.line(format!("@!{} mov.u32 {q}, 0;", word.ok));
            k.line(format!("bfi.b32 {packed}, {q}, {packed}, {}, 8;", 8 * bi));
        }
        k.line(format!(
            "@{} st.shared.u32 [{}], {packed};",
            word.inside, word.codes
        ));
        let next = pr(&mut k);
        let v = word.values;
        k.line(format!("and.pred {next}, {ahead}, {};", word.ok));
        k.line(format!(
            "@{next} ld.global.v4.f32 {{{}, {}, {}, {}}}, [{}];",
            v[0], v[1], v[2], v[3], word.source
        ));
        k.line(format!("add.u64 {}, {}, 1024;", word.source, word.source));
        k.label(&format!("WORD_{h}_DONE"))?;
    }
    if rows {
        k.line("bar.sync 0;");
    }
    {
        // the codes and sums: this stage's buffer (codes) or the one region past the ring (rows)
        let act_base = if rows { sbase } else { cb };
        let (wa, ha, ba, aa) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        k.line(format!("add.u32 {wa}, {cb}, {w_rd};"));
        k.line(format!("add.u32 {ha}, {cb}, {h_rd};"));
        k.line(format!("add.u32 {ba}, {act_base}, {b_rd};"));
        k.line(format!("add.u32 {aa}, {act_base}, {a_rd};"));
        let ints: Vec<[Reg; 4]> = (0..groups).map(|_| [0; 4].map(|_| r(&mut k))).collect();
        // rows: each group's token `g` code sum over the lane's fragments (the four lanes of `g` hold the run's codes)
        let parts: Vec<Reg> = (0..if rows { groups } else { 0 })
            .map(|_| {
                let part = r(&mut k);
                k.line(format!("mov.u32 {part}, 0;"));
                part
            })
            .collect();
        for c in 0..4u32 {
            let words = [0; 4].map(|_| r(&mut k));
            k.line(format!(
                "ld.shared.v4.u32 {{{}, {}, {}, {}}}, [{wa}+{}];",
                words[0],
                words[1],
                words[2],
                words[3],
                512 * c
            ));
            let lo = words.map(|wv| {
                let x = r(&mut k);
                k.line(format!("and.b32 {x}, {wv}, 0x0f0f0f0f;"));
                x
            });
            let hi = words.map(|wv| {
                let x = r(&mut k);
                k.line(format!("shr.u32 {x}, {wv}, 4;"));
                k.line(format!("and.b32 {x}, {x}, 0x0f0f0f0f;"));
                x
            });
            for (q, int) in ints.iter().enumerate() {
                let b = [0; 4].map(|_| r(&mut k));
                k.line(format!(
                    "ld.shared.v4.u32 {{{}, {}, {}, {}}}, [{ba}+{}];",
                    b[0],
                    b[1],
                    b[2],
                    b[3],
                    64 * (c * tokens + 8 * q as u32)
                ));
                if let Some(part) = parts.get(q) {
                    for word in b {
                        k.line(format!("dp4a.s32.s32 {part}, {word}, 0x01010101, {part};"));
                    }
                }
                let from = if c == 0 { magic } else { *int };
                k.mma_u8s8_m16n8k32_to(*int, lo, [b[0], b[1]], from)?;
                k.mma_u8s8_m16n8k32_to(*int, hi, [b[2], b[3]], *int)?;
            }
        }
        // the run's factors: [ws(g), ws(g + 8), wm(g), wm(g + 8)], and each group's tokens' code sums
        let hdr = [0; 4].map(|_| fr(&mut k));
        k.line(format!(
            "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{ha}];",
            hdr[0], hdr[1], hdr[2], hdr[3]
        ));
        for (q, (int, a)) in ints.iter().zip(&acc).enumerate() {
            let sums = [fr(&mut k), fr(&mut k)];
            if let Some(&part) = parts.get(q) {
                // token g's sum over its four lanes, then tokens 2t's and 2t + 1's (lanes 8t and 8t + 4)
                let (other, lane_of) = (r(&mut k), r(&mut k));
                for off in [1, 2] {
                    k.line(format!(
                        "shfl.sync.bfly.b32 {other}, {part}, {off}, 31, 0xffffffff;"
                    ));
                    k.line(format!("add.s32 {part}, {part}, {other};"));
                }
                for (h, sum) in sums.iter().enumerate() {
                    k.line(format!("mad.lo.u32 {lane_of}, {t}, 8, {};", 4 * h));
                    k.line(format!(
                        "shfl.sync.idx.b32 {other}, {part}, {lane_of}, 31, 0xffffffff;"
                    ));
                    k.line(format!("cvt.rn.f32.s32 {sum}, {other};"));
                }
            } else {
                k.line(format!(
                    "ld.shared.v2.f32 {{{}, {}}}, [{aa}+{}];",
                    sums[0],
                    sums[1],
                    32 * q
                ));
            }
            // outputs: (row g, token 2t), (g, 2t + 1), (g + 8, 2t), (g + 8, 2t + 1)
            for (i, ws, wm, asum) in [
                (0, hdr[0], hdr[2], sums[0]),
                (1, hdr[0], hdr[2], sums[1]),
                (2, hdr[1], hdr[3], sums[0]),
                (3, hdr[1], hdr[3], sums[1]),
            ] {
                let sum = fr(&mut k);
                k.line(format!("mov.b32 {sum}, {};", int[i]));
                k.line(format!("sub.rn.f32 {sum}, {sum}, {MAGIC_F32};"));
                k.line(format!("fma.rn.f32 {}, {ws}, {sum}, {};", a[i], a[i]));
                k.line(format!("fma.rn.f32 {}, {wm}, {asum}, {};", a[i], a[i]));
            }
        }
    }
    let wrap = pr(&mut k);
    for reg in [ibo, cbo] {
        k.line(format!("add.u32 {reg}, {reg}, {buffer};"));
        k.line(format!("setp.ge.u32 {wrap}, {reg}, {ring};"));
        k.line(format!("sub.u32 {tmp}, {reg}, {ring};"));
        k.line(format!("selp.b32 {reg}, {tmp}, {reg}, {wrap};"));
    }
    k.line(format!("add.u32 {i_reg}, {i_reg}, 1;"));
    k.line(format!("setp.lt.u32 {more}, {i_reg}, {nb};"));
    k.line(format!("@{more} bra STAGE;"));

    // out[token][row] = rn(acc * s[token]): c0, c1 row g, tokens 2t, 2t + 1; c2, c3 row g + 8
    let (row0, row1, tok0, tok1, idx, tc) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (ok0, ok1) = (pr(&mut k), pr(&mut k));
    let addr = rd(&mut k);
    k.line(format!("mad.lo.u32 {row0}, {tile}, 16, {g};"));
    k.line(format!("add.u32 {row1}, {row0}, 8;"));
    // the SwiGLU's output row (`8 tile + g`) and width (`N / 2`); the raise's leaders (`g == 0`)
    let (half_row, half_n) = (r(&mut k), r(&mut k));
    let leader = pr(&mut k);
    k.line(format!("mad.lo.u32 {half_row}, {tile}, 8, {g};"));
    k.line(format!("shr.u32 {half_n}, {n}, 1;"));
    k.line(format!("setp.eq.u32 {leader}, {g}, 0;"));
    for (q, a) in acc.iter().enumerate() {
        k.line(format!("add.u32 {tok0}, {tok_base}, {};", 8 * q));
        k.line(format!("mad.lo.u32 {tok0}, {t}, 2, {tok0};"));
        k.line(format!("add.u32 {tok1}, {tok0}, 1;"));
        k.line(format!("setp.lt.and.u32 {ok0}, {tok0}, {m}, {live};"));
        k.line(format!("setp.lt.and.u32 {ok1}, {tok1}, {m}, {live};"));
        let (s0, s1) = (fr(&mut k), fr(&mut k));
        for (sv, tok) in [(s0, tok0), (s1, tok1)] {
            k.line(format!("min.u32 {tc}, {tok}, {one_less};"));
            if let Some(xs) = xs {
                k.line(format!("mad.wide.u32 {addr}, {tc}, 4, {xs};"));
                k.line(format!("ld.global.nc.f32 {sv}, [{addr}];"));
            } else {
                // rows: the scale of the token's maximum, as the units formed it
                let word = fr(&mut k);
                k.line(format!("mad.wide.u32 {addr}, {tc}, 4, {xa};"));
                k.line(format!("ld.global.f32 {word}, [{addr}];"));
                let scale = emit_scale(&mut k, word);
                k.line(format!("mov.f32 {sv}, {scale};"));
            }
        }
        for (value, sv) in a.iter().zip([s0, s1, s0, s1]) {
            k.line(format!("mul.rn.f32 {value}, {value}, {sv};"));
        }
        let Some((v, words)) = gate_words else {
            for (value, token, row, ok) in [
                (a[0], tok0, row0, ok0),
                (a[1], tok1, row0, ok1),
                (a[2], tok0, row1, ok0),
                (a[3], tok1, row1, ok1),
            ] {
                k.line(format!("mad.lo.u32 {idx}, {token}, {n}, {row};"));
                k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
                k.line(format!("@{ok} st.global.f32 [{addr}], {value};"));
            }
            continue;
        };
        // each token's gated values, stored, and the magnitudes' bits of this lane's (zero past the tokens)
        let magnitudes = [r(&mut k), r(&mut k)];
        for bits in magnitudes {
            k.line(format!("mov.u32 {bits}, 0;"));
        }
        let outputs: Vec<(Reg, Reg, Reg, Reg, usize)> = match epilogue {
            TileEpilogue::Silu => vec![(a[0], a[2], tok0, ok0, 0), (a[1], a[3], tok1, ok1, 1)],
            _ => vec![
                (a[0], a[0], tok0, ok0, 0),
                (a[1], a[1], tok1, ok1, 1),
                (a[2], a[2], tok0, ok0, 0),
                (a[3], a[3], tok1, ok1, 1),
            ],
        };
        for (i, (first, second, token, ok, slot)) in outputs.into_iter().enumerate() {
            let value = if epilogue == TileEpilogue::Silu {
                k.line(format!("mad.lo.u32 {idx}, {token}, {half_n}, {half_row};"));
                emit_silu_gate(&mut k, first, second)
            } else {
                let row = if i < 2 { row0 } else { row1 };
                let (attended, negated, sigmoid, gated) =
                    (fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k));
                k.line(format!("mad.lo.u32 {idx}, {token}, {n}, {row};"));
                k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {v};"));
                k.line(format!("mov.b32 {attended}, 0f00000000;"));
                k.line(format!("@{ok} ld.global.f32 {attended}, [{addr}];"));
                k.line(format!("neg.f32 {negated}, {first};"));
                let e = emit_exp(&mut k, negated);
                k.line(format!("add.rn.f32 {sigmoid}, {e}, 0f3F800000;"));
                k.line(format!("div.rn.f32 {sigmoid}, 0f3F800000, {sigmoid};"));
                k.line(format!("mul.rn.f32 {gated}, {attended}, {sigmoid};"));
                gated
            };
            k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
            k.line(format!("@{ok} st.global.f32 [{addr}], {value};"));
            let bits = r(&mut k);
            k.line(format!("mov.b32 {bits}, {value};"));
            k.line(format!("and.b32 {bits}, {bits}, 0x7fffffff;"));
            k.line(format!("@!{ok} mov.u32 {bits}, 0;"));
            k.line(format!(
                "max.u32 {}, {}, {bits};",
                magnitudes[slot], magnitudes[slot]
            ));
        }
        // the warp's rows of each token (lanes of one `t`, `g` 0..8) folded, then raised by the leaders
        let other = r(&mut k);
        for (bits, (token, ok)) in magnitudes.into_iter().zip([(tok0, ok0), (tok1, ok1)]) {
            for offset in [4, 8, 16] {
                k.line(format!(
                    "shfl.sync.bfly.b32 {other}, {bits}, {offset}, 31, 0xffffffff;"
                ));
                k.line(format!("max.u32 {bits}, {bits}, {other};"));
            }
            let raise = pr(&mut k);
            k.line(format!("and.pred {raise}, {leader}, {ok};"));
            k.line(format!("mad.wide.u32 {addr}, {token}, 4, {words};"));
            k.line(format!("@{raise} red.global.max.u32 [{addr}], {bits};"));
        }
    }
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A ggml Q4_K block of one run: `d`, `dmin` the given half bits, every `sc` = `sc`, every `m` = `mv`, codes drawn.
    fn block(d: u16, dmin: u16, sc: u8, mv: u8, codes: &mut impl FnMut() -> u8) -> Vec<u8> {
        let mut b = vec![0u8; Q4_K_BLOCK_BYTES];
        b[0..2].copy_from_slice(&d.to_le_bytes());
        b[2..4].copy_from_slice(&dmin.to_le_bytes());
        for j in 0..4 {
            b[4 + j] = (sc & 63) | ((sc >> 4) << 6);
            b[8 + j] = (mv & 63) | ((mv >> 4) << 6);
        }
        for j in 4..8 {
            b[8 + j] = (sc & 0x0f) | ((mv & 0x0f) << 4);
        }
        for byte in &mut b[16..] {
            *byte = codes();
        }
        b
    }

    /// A plane with a block that is not one run is refused by its row and block.
    #[test]
    fn a_mixed_block_is_refused_by_row_and_block() {
        let mut state = 7u32;
        let mut codes = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        };
        let one = block(0x2c00, 0x2400, 1, 1, &mut codes);
        let mut mixed = one.clone();
        mixed[5] = 2;
        let mut plane: Vec<u8> = (0..32).flat_map(|_| one.clone()).collect();
        assert!(is_one_run_plane(&plane, 16, 512));
        assert_eq!(
            repack_q4k_runs(&plane, 16, 512).map(|r| r.len()),
            Ok(2 * 2176)
        );
        plane[(9 * 2 + 1) * Q4_K_BLOCK_BYTES..][..Q4_K_BLOCK_BYTES].copy_from_slice(&mixed);
        assert!(!is_one_run_plane(&plane, 16, 512));
        assert_eq!(
            repack_q4k_runs(&plane, 16, 512),
            Err(RunsRefusal::NotOneRun { row: 9, block: 1 })
        );
    }
}
