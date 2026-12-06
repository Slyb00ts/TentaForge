// =============================================================================
// File: gemma4_projection.rs
// Description: Gemma 4's F16 per-layer projection, bit for bit the CPU Gemma 4 oracle's exact product: sixteen lanes
//              by column, each a multiply then an add in column order, summed by the fixed tree. A matrix-vector product
//              for passes of up to eight tokens and a tiled product for prompt passes, the same bits.
// Example: let (lanes, rows) = gemv_build(Target::Sm86, 1)?; gemma4_f16_gemv(Target::Sm86, 1, lanes, rows)?
//          gemma4_f16_gemm_tiled(Target::Sm86)?
// =============================================================================

//! **Arithmetic** (the CPU oracle's `tenta_backend_cpu::gemma4_oracle::f16_product`, the dense decoder's exact
//! product, ADR-0016 amendment of 2026-12-02):
//! - A weight is the file's `f16`, widened to `f32` exactly.
//! - Lane `l` of an output (row, token) starts at `+0` and takes `acc = acc + w * x` for the columns `l, l + 16, ...`
//!   in ascending order, the product rounded, then the sum.
//! - The sixteen lanes are added by the fixed tree: `l` with `l + 8`, then the eight with `+ 4`, the four with `+ 2`, the
//!   two together.
//!
//! Every operation is `.rn` and none is fused, so an output is a function of its weight row and its token alone,
//! whatever the kernel, the tile or the batch: [`gemma4_f16_gemv`] and [`gemma4_f16_gemm_tiled`] answer the same bits.
//!
//! **Layouts.** Weights the file's, row-major `f16`, `K` a row; activations and outputs `f32`, a token's row `x_pitch`
//! and `out_pitch` elements after the one before it ([`ProjectionShape`]), so a launch can answer some of a matrix's
//! rows for some of a pass's tokens in place.

use super::gemma4_kernels::regs;
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// The most tokens [`gemma4_f16_gemv`] is built for.
pub const PROJECTION_MOST_TOKENS: u32 = 8;

/// Threads of a block of [`gemma4_f16_gemv`].
const GEMV_THREADS: u32 = 128;

/// Steps of sixteen columns a turn of [`gemma4_f16_gemv`] loads before it adds.
const GEMV_STEPS_A_TURN: u32 = 4;

/// The most rows a thread of [`gemma4_f16_gemv`] answers.
pub const GEMV_MOST_ROWS: u32 = 4;

/// The lanes a thread holds that [`gemma4_f16_gemv`] is built for.
pub const GEMV_LANES: [u32; 2] = [2, 4];

/// sm_86's build of [`gemma4_f16_gemv`] for each token count, `(lanes, rows)` a thread: the fastest of every build on
/// E2B's 8,960 rows of 1,536 columns (three runs within 3 %, `evidence/TF-P02-104/nvidia-gemma4-projection-20261202.md`).
/// Every build answers the same bits, so the choice moves no output.
const SM86_GEMV_BUILD_BY_TOKENS: [(u32, u32); PROJECTION_MOST_TOKENS as usize] = [
    (2, 1),
    (2, 2),
    (4, 3),
    (2, 4),
    (4, 3),
    (4, 2),
    (4, 2),
    (4, 2),
];

/// The GB10's (sm_121a) build of [`gemma4_f16_gemv`] for each token count, `(lanes, rows)` a thread: the fastest of
/// every build on E2B's 8,960 rows of 1,536 columns, the median of three runs, each count's winner the same in all three
/// (`evidence/TF-P02-104/gb10-gemma4-e2b-golden-20261205.md`). Every build answers the same bits.
const SM121A_GEMV_BUILD_BY_TOKENS: [(u32, u32); PROJECTION_MOST_TOKENS as usize] = [
    (2, 1),
    (4, 3),
    (4, 2),
    (2, 4),
    (2, 1),
    (4, 2),
    (2, 1),
    (4, 1),
];

/// The 4090's (sm_89) build of [`gemma4_f16_gemv`] for each token count, `(lanes, rows)` a thread: the fastest of every
/// build on E2B's 8,960 rows of 1,536 columns, the median of three runs, each count's winner the same in all three
/// (`evidence/TF-P02-104/nvidia-gemma4-sm89-20261206.md`). Every build answers the same bits.
const SM89_GEMV_BUILD_BY_TOKENS: [(u32, u32); PROJECTION_MOST_TOKENS as usize] = [
    (2, 1),
    (2, 1),
    (2, 1),
    (2, 1),
    (2, 1),
    (2, 1),
    (2, 1),
    (2, 3),
];

/// The build, `(lanes, rows)`, [`gemma4_f16_gemv`] runs on `target` for `tokens` tokens: the target's measured row.
/// `None` past [`PROJECTION_MOST_TOKENS`].
#[must_use]
pub fn gemv_build(target: Target, tokens: u32) -> Option<(u32, u32)> {
    let table = match target {
        Target::Sm86 => &SM86_GEMV_BUILD_BY_TOKENS,
        Target::Sm121a => &SM121A_GEMV_BUILD_BY_TOKENS,
        Target::Sm89 => &SM89_GEMV_BUILD_BY_TOKENS,
    };
    table
        .get(usize::try_from(tokens.checked_sub(1)?).ok()?)
        .copied()
}

/// The extents of one launch of the projection, in elements: `n` weight rows of `k` columns by `m` tokens, a token's
/// activations `x_pitch` after the one before it and its outputs `out_pitch` after.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProjectionShape {
    /// Columns: a weight row's and a token's activations.
    pub k: u32,
    /// Weight rows: a token's outputs.
    pub n: u32,
    /// Tokens.
    pub m: u32,
    /// Elements from a token's first activation to the next token's (`k` or more).
    pub x_pitch: u32,
    /// Elements from a token's first output to the next token's (`n` or more).
    pub out_pitch: u32,
}

impl ProjectionShape {
    /// `m` tokens of `k` columns into `m` rows of `n` outputs, each laid out whole after the one before.
    #[must_use]
    pub fn packed(k: u32, n: u32, m: u32) -> Self {
        Self {
            k,
            n,
            m,
            x_pitch: k,
            out_pitch: n,
        }
    }

    /// Whether every index a launch forms fits its 32 bits: `k` a whole number of `step` columns, the pitches at least
    /// a row, the weights' last element, a token's last activation and (a quarter of the range, as bytes) its last
    /// output.
    fn holds(self, step: u32) -> bool {
        let last = |pitch: u32, row: u32| u64::from(self.m - 1) * u64::from(pitch) + u64::from(row);
        self.k > 0
            && self.k.is_multiple_of(step)
            && self.n > 0
            && self.m > 0
            && self.x_pitch >= self.k
            && self.out_pitch >= self.n
            && u64::from(self.n) * u64::from(self.k) <= u64::from(u32::MAX)
            && last(self.x_pitch, self.k) <= u64::from(u32::MAX)
            && last(self.out_pitch, self.n) <= u64::from(u32::MAX) / 4
    }
}

/// Builds `gemma4_f16_gemv_t{tokens}_l{lanes}_r{rows}(w, x, out, k, n, m, x_pitch, out_pitch)`: the product of `n` rows
/// of `f16` weights by `m <= tokens` tokens of `k` columns (a multiple of 64), `out[token * out_pitch + row]`, token `t`'s
/// activations at `x[t * x_pitch]`, the module's arithmetic.
///
/// `16 / lanes` threads answer a row: thread `j` of them holds lanes `lanes * j ..`, the `lanes` consecutive columns it
/// loads as one word a step. A thread answers `rows` rows, `128 * lanes / 16` apart, and uses each token's activation
/// word for all of them; it keeps every (row, token)'s `lanes` sums. A turn of four steps loads the next turn's words
/// before it adds, so a warp keeps two turns of weights in flight. Each level `d` of the tree is a shuffle where `d`
/// reaches past a thread's lanes and an add inside the thread where it does not; the row's first thread stores. A token
/// past `m` reads the last one and stores nothing; a row past `n` reads the last row and stores nothing. Every build
/// answers the same bits. Block `(128, 1, 1)`, grid [`gemv_launch_config`]; `w` and `x` 16-byte aligned.
///
/// # Errors
/// A token count outside `1..=PROJECTION_MOST_TOKENS`, lanes outside [`GEMV_LANES`], rows outside
/// `1..=GEMV_MOST_ROWS`, or a builder error.
#[allow(clippy::too_many_lines)]
pub fn gemma4_f16_gemv(
    target: Target,
    tokens: u32,
    lanes: u32,
    rows: u32,
) -> Result<PtxKernel, EmitError> {
    if !(1..=PROJECTION_MOST_TOKENS).contains(&tokens) {
        return Err(EmitError::BadOperand(
            "an F16 matrix-vector product of 1 to 8 tokens",
        ));
    }
    if !GEMV_LANES.contains(&lanes) || !(1..=GEMV_MOST_ROWS).contains(&rows) {
        return Err(EmitError::BadOperand(
            "an F16 matrix-vector product of 2 or 4 lanes and 1 to 4 rows a thread",
        ));
    }
    let threads_a_row = 16 / lanes;
    let row_slots = GEMV_THREADS / threads_a_row;
    let width = lanes as usize;
    let mut k = KernelBuilder::new(
        target,
        &format!("gemma4_f16_gemv_t{tokens}_l{lanes}_r{rows}"),
    )?;
    k.exact_block([GEMV_THREADS, 1, 1])?;
    for name in ["w", "x", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m", "x_pitch", "out_pitch"] {
        k.param(name, ArgKind::U32)?;
    }
    let (weights, x, out) = (k.ld_param("w")?, k.ld_param("x")?, k.ld_param("out")?);
    let (kk, n, m) = (k.ld_param("k")?, k.ld_param("n")?, k.ld_param("m")?);
    let (x_pitch, out_pitch) = (k.ld_param("x_pitch")?, k.ld_param("out_pitch")?);
    let r = regs(&mut k, RegClass::B32, 7);
    let (tid, side, slot, turns, c, tmp, last) = (r[0], r[1], r[2], r[3], r[4], r[5], r[6]);
    let p = regs(&mut k, RegClass::Pred, 4);
    let (done, again, first, ok) = (p[0], p[1], p[2], p[3]);
    let at = k.reg(RegClass::B64);
    k.line(format!("setp.eq.u32 {done}, {m}, 0;"));
    k.line(format!("@{done} ret;"));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {side}, {tid}, {};", threads_a_row - 1));
    k.line(format!("setp.eq.u32 {first}, {side}, 0;"));
    // row `j` of this thread: `block * slots * rows + j * slots + tid / threads_a_row`
    k.line(format!("mov.u32 {slot}, %ctaid.x;"));
    k.line(format!(
        "shr.u32 {tmp}, {tid}, {};",
        threads_a_row.trailing_zeros()
    ));
    k.line(format!(
        "mad.lo.u32 {slot}, {slot}, {}, {tmp};",
        row_slots * rows
    ));
    let n_less = k.reg(RegClass::B32);
    k.line(format!("sub.u32 {n_less}, {n}, 1;"));
    // each row's first word: column `lanes * side` (a row past `n` reads the last row and stores nothing, so every
    // lane of a warp reaches the shuffles)
    let mut row_at = Vec::new();
    let mut row_index = Vec::new();
    for j in 0..rows {
        let (index, w_at) = (k.reg(RegClass::B32), k.reg(RegClass::B64));
        k.line(format!("add.u32 {index}, {slot}, {};", j * row_slots));
        k.line(format!("min.u32 {tmp}, {index}, {n_less};"));
        k.line(format!("mul.lo.u32 {tmp}, {tmp}, {kk};"));
        k.line(format!("mad.lo.u32 {tmp}, {side}, {lanes}, {tmp};"));
        k.line(format!("mad.wide.u32 {w_at}, {tmp}, 2, {weights};"));
        row_at.push(w_at);
        row_index.push(index);
    }
    k.line(format!("shr.u32 {turns}, {kk}, 6;"));
    k.line(format!("sub.u32 {last}, {m}, 1;"));
    let mut token_rows = Vec::new();
    for t in 0..tokens {
        let xt = k.reg(RegClass::B64);
        k.line(format!("min.u32 {tmp}, {last}, {t};"));
        k.line(format!("mul.lo.u32 {tmp}, {tmp}, {x_pitch};"));
        k.line(format!("mad.lo.u32 {tmp}, {side}, {lanes}, {tmp};"));
        k.line(format!("mad.wide.u32 {xt}, {tmp}, 4, {x};"));
        token_rows.push(xt);
    }
    // the sums of (row j, token t), `lanes` each
    let acc: Vec<Vec<Vec<Reg>>> = (0..rows)
        .map(|_| {
            (0..tokens)
                .map(|_| regs(&mut k, RegClass::F32, width))
                .collect()
        })
        .collect();
    for by_token in &acc {
        for sums in by_token {
            for lane in sums {
                k.line(format!("mov.b32 {lane}, 0f00000000;"));
            }
        }
    }
    // a step's word: `lanes` halves, one, two or four 32-bit words, a turn's of every row loaded before it adds
    let half_words = width / 2;
    let words: Vec<Vec<Vec<Reg>>> = (0..rows)
        .map(|_| {
            (0..GEMV_STEPS_A_TURN)
                .map(|_| regs(&mut k, RegClass::B32, half_words))
                .collect()
        })
        .collect();
    // the next turn's words, loaded before this turn adds
    let ahead: Vec<Vec<Vec<Reg>>> = (0..rows)
        .map(|_| {
            (0..GEMV_STEPS_A_TURN)
                .map(|_| regs(&mut k, RegClass::B32, half_words))
                .collect()
        })
        .collect();
    let wf: Vec<Vec<Reg>> = (0..rows)
        .map(|_| regs(&mut k, RegClass::F32, width))
        .collect();
    let xv = regs(&mut k, RegClass::F32, width);
    let product = k.reg(RegClass::F32);
    let (lo, hi) = (k.reg(RegClass::B16), k.reg(RegClass::B16));
    let vector = |count: usize| match count {
        1 => String::new(),
        2 => ".v2".to_string(),
        _ => ".v4".to_string(),
    };
    let list = |items: &[Reg]| {
        if items.len() == 1 {
            items[0].to_string()
        } else {
            format!(
                "{{{}}}",
                items
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(",")
            )
        }
    };
    k.line(format!("mov.u32 {c}, 0;"));
    let load_turn =
        |k: &mut KernelBuilder, into: &[Vec<Vec<Reg>>], from: u32, guard: Option<Reg>| {
            let guard = guard.map_or_else(String::new, |p| format!("@{p} "));
            for (w_at, by_step) in row_at.iter().zip(into) {
                for (step, word) in by_step.iter().enumerate() {
                    k.line(format!(
                        "{guard}ld.global.nc{}.u32 {}, [{w_at}+{}];",
                        vector(half_words),
                        list(word),
                        from + 32 * step as u32
                    ));
                }
            }
        };
    load_turn(&mut k, &words, 0, None);
    k.label("TURN")?;
    // the next turn's words, where there is one
    k.line(format!("add.u32 {tmp}, {c}, 1;"));
    k.line(format!("setp.lt.u32 {again}, {tmp}, {turns};"));
    load_turn(&mut k, &ahead, 32 * GEMV_STEPS_A_TURN, Some(again));
    for step in 0..GEMV_STEPS_A_TURN as usize {
        for (j, by_step) in words.iter().enumerate() {
            for (i, half_pair) in by_step[step].iter().enumerate() {
                k.line(format!("mov.b32 {{{lo}, {hi}}}, {half_pair};"));
                k.line(format!("cvt.f32.f16 {}, {lo};", wf[j][2 * i]));
                k.line(format!("cvt.f32.f16 {}, {hi};", wf[j][2 * i + 1]));
            }
        }
        for (t, xt) in token_rows.iter().enumerate() {
            for (part, chunk) in xv.chunks(4).enumerate() {
                k.line(format!(
                    "ld.global.nc{}.f32 {}, [{xt}+{}];",
                    vector(chunk.len()),
                    list(chunk),
                    64 * step + 16 * part
                ));
            }
            for (j, weights_f) in wf.iter().enumerate() {
                for i in 0..width {
                    k.line(format!(
                        "mul.rn.f32 {product}, {}, {};",
                        weights_f[i], xv[i]
                    ));
                    k.line(format!("add.rn.f32 {0}, {0}, {product};", acc[j][t][i]));
                }
            }
        }
    }
    for w_at in &row_at {
        k.line(format!(
            "add.u64 {w_at}, {w_at}, {};",
            32 * GEMV_STEPS_A_TURN
        ));
    }
    for xt in &token_rows {
        k.line(format!("add.u64 {xt}, {xt}, {};", 64 * GEMV_STEPS_A_TURN));
    }
    for (now, next) in words.iter().flatten().zip(ahead.iter().flatten()) {
        for (a, b) in now.iter().zip(next) {
            k.line(format!("mov.b32 {a}, {b};"));
        }
    }
    k.line(format!("add.u32 {c}, {c}, 1;"));
    k.line(format!("@{again} bra TURN;"));
    // the tree: lane `i` with `i + d` for d = 8, 4, 2, 1; a partner past this thread's lanes is `d / lanes` threads away
    let peer = k.reg(RegClass::F32);
    for (j, by_token) in acc.iter().enumerate() {
        k.line(format!("setp.lt.u32 {ok}, {}, {n};", row_index[j]));
        k.line(format!("and.pred {ok}, {ok}, {first};"));
        for (t, sums) in by_token.iter().enumerate() {
            let mut live = width;
            for d in [8_usize, 4, 2, 1] {
                if d >= width {
                    for lane in &sums[..live] {
                        k.line(format!(
                            "shfl.sync.bfly.b32 {peer}, {lane}, {}, 0x1f, 0xffffffff;",
                            d / width
                        ));
                        k.line(format!("add.rn.f32 {lane}, {lane}, {peer};"));
                    }
                } else {
                    for i in 0..d {
                        k.line(format!("add.rn.f32 {0}, {0}, {1};", sums[i], sums[i + d]));
                    }
                    live = d;
                }
            }
            k.line(format!("setp.lt.and.u32 {done}, {t}, {m}, {ok};"));
            k.line(format!(
                "mad.lo.u32 {tmp}, {t}, {out_pitch}, {};",
                row_index[j]
            ));
            k.line(format!("mad.wide.u32 {at}, {tmp}, 4, {out};"));
            k.line(format!("@{done} st.global.f32 [{at}], {};", sums[0]));
        }
    }
    k.line("ret;");
    k.finish()
}

/// The fewest tokens a pass gives [`gemma4_f16_gemm_tiled`]; fewer go to [`gemma4_f16_gemv`] in launches of at most
/// [`PROJECTION_MOST_TOKENS`]. On E2B's shape on sm_86 the launches of eight take 88 us at 16 tokens against the tiled
/// product's 96 us, and 123 us at 17 against 99 us (`examples/gemma4_projection_timing.rs`,
/// `evidence/TF-P02-104/nvidia-gemma4-f16-projection-tiled-20261203.md`). Both answer the same bits, so the choice moves
/// no output.
pub const TILED_FROM_TOKENS: u32 = 17;

/// Weight rows a block of [`gemma4_f16_gemm_tiled`] answers: eight warps of eight rows.
pub const TILED_ROWS: u32 = 64;

/// Tokens a block of [`gemma4_f16_gemm_tiled`] answers: four groups of eight a warp.
pub const TILED_TOKENS: u32 = 32;

/// Threads of a block of [`gemma4_f16_gemm_tiled`]: eight a group of eight rows by eight tokens.
const TILED_THREADS: u32 = 256;

/// Columns a stage of [`gemma4_f16_gemm_tiled`] holds: two steps of sixteen.
const TILED_COLUMNS: u32 = 32;

/// Floats a stage's column of weights takes: the block's rows, padded by four so that the eight columns a quarter-warp
/// reads at once fall in distinct banks.
const W_PITCH: u32 = TILED_ROWS + 4;

/// Floats a stage's column of activations takes, padded as [`W_PITCH`].
const X_PITCH: u32 = TILED_TOKENS + 4;

/// Bytes of a stage's weights (`f32`, column-major).
const W_STAGE_BYTES: u32 = TILED_COLUMNS * W_PITCH * 4;

/// Bytes of a stage: its weights, then its activations (`f32`, column-major).
const TILED_STAGE_BYTES: u32 = W_STAGE_BYTES + TILED_COLUMNS * X_PITCH * 4;

const _: () = assert!(2 * TILED_STAGE_BYTES <= 48 * 1024);

/// Builds `gemma4_f16_gemm_tiled(w, x, out, k, n, m, x_pitch, out_pitch)`: the product of [`gemma4_f16_gemv`] for passes of
/// [`TILED_FROM_TOKENS`] tokens or more, every output the module's arithmetic in the same order, so the same bits.
///
/// A block answers [`TILED_ROWS`] weight rows by [`TILED_TOKENS`] tokens, so a pass reads the weights once a 32-token
/// tile, not once every eight tokens. Two stages of [`TILED_COLUMNS`] columns in shared memory, the weights widened to
/// `f32` as they are stored, both operands column-major; a turn adds one stage while the other fills: a thread loads the
/// next stage's words before it adds the current one's, and stores them after. Warp `w` answers rows `8 w ..`; its thread `8 g + q` answers tokens `8 g ..` and
/// keeps lanes `q` and `q + 8` of those 64 outputs, adding a step's columns `16 s + q` and `16 s + q + 8` in ascending
/// `s`. The tree is the matrix-vector product's: lane `q` with `q + 8` inside the thread, then shuffles four, two and
/// one threads away; thread `q = 0` stores. A token past `m` reads the last one and stores nothing; a row past `n` reads
/// the last row and stores nothing. Block `(256, 1, 1)`, grid [`tiled_launch_config`] (token tiles fastest: the blocks
/// that share a weight tile run together and meet it in L2); `w` and `x` 16-byte aligned.
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn gemma4_f16_gemm_tiled(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "gemma4_f16_gemm_tiled")?;
    k.exact_block([TILED_THREADS, 1, 1])?;
    k.shared(2 * TILED_STAGE_BYTES, 0);
    for name in ["w", "x", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m", "x_pitch", "out_pitch"] {
        k.param(name, ArgKind::U32)?;
    }
    let (weights, x, out) = (k.ld_param("w")?, k.ld_param("x")?, k.ld_param("out")?);
    let (kk, n, m) = (k.ld_param("k")?, k.ld_param("n")?, k.ld_param("m")?);
    let (x_pitch, out_pitch) = (k.ld_param("x_pitch")?, k.ld_param("out_pitch")?);
    let r = regs(&mut k, RegClass::B32, 12);
    let (tid, q, group, warp, row_base, tok_base, turns, c, tmp, last, read_w, read_x) = (
        r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11],
    );
    let sr = regs(&mut k, RegClass::B32, 2);
    let (store_w, store_x) = (sr[0], sr[1]);
    let p = regs(&mut k, RegClass::Pred, 4);
    let (done, more, first, ok) = (p[0], p[1], p[2], p[3]);
    let d = regs(&mut k, RegClass::B64, 3);
    let (gw, gx, at) = (d[0], d[1], d[2]);
    k.line(format!("setp.eq.u32 {done}, {m}, 0;"));
    k.line(format!("@{done} ret;"));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {q}, {tid}, 7;"));
    k.line(format!("setp.eq.u32 {first}, {q}, 0;"));
    k.line(format!("shr.u32 {group}, {tid}, 3;"));
    k.line(format!("and.b32 {group}, {group}, 3;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    k.line(format!("mov.u32 {tmp}, %ctaid.y;"));
    k.line(format!("mul.lo.u32 {row_base}, {tmp}, {TILED_ROWS};"));
    k.line(format!("mov.u32 {tmp}, %ctaid.x;"));
    k.line(format!("mul.lo.u32 {tok_base}, {tmp}, {TILED_TOKENS};"));
    k.line(format!("shr.u32 {turns}, {kk}, 5;"));
    // the reads of a step: column `q` of the stage's weights at this warp's eight rows, and of its activations at this
    // thread's eight tokens
    k.line(format!("mov.u32 {read_w}, smem;"));
    k.line(format!(
        "mad.lo.u32 {read_w}, {q}, {}, {read_w};",
        W_PITCH * 4
    ));
    k.line(format!("mad.lo.u32 {read_w}, {warp}, 32, {read_w};"));
    k.line(format!("mov.u32 {read_x}, smem;"));
    k.line(format!("add.u32 {read_x}, {read_x}, {W_STAGE_BYTES};"));
    k.line(format!(
        "mad.lo.u32 {read_x}, {q}, {}, {read_x};",
        X_PITCH * 4
    ));
    k.line(format!("mad.lo.u32 {read_x}, {group}, 32, {read_x};"));
    // the loads of a stage: eight weights of row `tid % 64` from column `8 (tid / 64)`, four activations of token
    // `tid % 32` from column `4 (tid / 32)`
    k.line(format!("sub.u32 {last}, {n}, 1;"));
    k.line(format!("and.b32 {tmp}, {tid}, {};", TILED_ROWS - 1));
    k.line(format!("mov.u32 {store_w}, smem;"));
    k.line(format!("mad.lo.u32 {store_w}, {tmp}, 4, {store_w};"));
    k.line(format!("add.u32 {tmp}, {tmp}, {row_base};"));
    k.line(format!("min.u32 {tmp}, {tmp}, {last};"));
    k.line(format!("mul.lo.u32 {tmp}, {tmp}, {kk};"));
    k.line(format!("shr.u32 {c}, {tid}, 6;"));
    k.line(format!(
        "mad.lo.u32 {store_w}, {c}, {}, {store_w};",
        8 * W_PITCH * 4
    ));
    k.line(format!("mad.lo.u32 {tmp}, {c}, 8, {tmp};"));
    k.line(format!("mad.wide.u32 {gw}, {tmp}, 2, {weights};"));
    k.line(format!("sub.u32 {last}, {m}, 1;"));
    k.line(format!("and.b32 {tmp}, {tid}, {};", TILED_TOKENS - 1));
    k.line(format!("mov.u32 {store_x}, smem;"));
    k.line(format!("add.u32 {store_x}, {store_x}, {W_STAGE_BYTES};"));
    k.line(format!("mad.lo.u32 {store_x}, {tmp}, 4, {store_x};"));
    k.line(format!("add.u32 {tmp}, {tmp}, {tok_base};"));
    k.line(format!("min.u32 {tmp}, {tmp}, {last};"));
    k.line(format!("mul.lo.u32 {tmp}, {tmp}, {x_pitch};"));
    k.line(format!("shr.u32 {c}, {tid}, 5;"));
    k.line(format!(
        "mad.lo.u32 {store_x}, {c}, {}, {store_x};",
        4 * X_PITCH * 4
    ));
    k.line(format!("mad.lo.u32 {tmp}, {c}, 4, {tmp};"));
    k.line(format!("mad.wide.u32 {gx}, {tmp}, 4, {x};"));
    // the sums of lane `q` (`acc[0]`) and lane `q + 8` (`acc[1]`) of (row j, token t)
    let acc: Vec<Vec<Vec<Reg>>> = (0..2)
        .map(|_| (0..8).map(|_| regs(&mut k, RegClass::F32, 8)).collect())
        .collect();
    for lane in acc.iter().flatten().flatten() {
        k.line(format!("mov.b32 {lane}, 0f00000000;"));
    }
    let staged_w = regs(&mut k, RegClass::B32, 4);
    let staged_x = regs(&mut k, RegClass::F32, 4);
    let wf = regs(&mut k, RegClass::F32, 8);
    let xf = regs(&mut k, RegClass::F32, 8);
    let product = k.reg(RegClass::F32);
    let (lo, hi) = (k.reg(RegClass::B16), k.reg(RegClass::B16));
    let quad = |items: &[Reg]| {
        format!(
            "{{{}}}",
            items
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(",")
        )
    };
    let load = |k: &mut KernelBuilder, guard: &str| {
        k.line(format!(
            "{guard}ld.global.nc.v4.u32 {}, [{gw}];",
            quad(&staged_w)
        ));
        k.line(format!(
            "{guard}ld.global.nc.v4.f32 {}, [{gx}];",
            quad(&staged_x)
        ));
        k.line(format!("{guard}add.u64 {gw}, {gw}, {};", TILED_COLUMNS * 2));
        k.line(format!("{guard}add.u64 {gx}, {gx}, {};", TILED_COLUMNS * 4));
    };
    // the stage a turn reads (`flip` its offset) and the one it stores
    let stages = regs(&mut k, RegClass::B32, 5);
    let (flip, now_w, now_x, next_w, next_x) =
        (stages[0], stages[1], stages[2], stages[3], stages[4]);
    let store = |k: &mut KernelBuilder, guard: &str| {
        for (i, word) in staged_w.iter().enumerate() {
            k.line(format!("{guard}mov.b32 {{{lo}, {hi}}}, {word};"));
            for (half, h) in [(2 * i as u32, lo), (2 * i as u32 + 1, hi)] {
                k.line(format!("{guard}cvt.f32.f16 {product}, {h};"));
                k.line(format!(
                    "{guard}st.shared.f32 [{next_w}+{}], {product};",
                    half * W_PITCH * 4
                ));
            }
        }
        for (i, value) in staged_x.iter().enumerate() {
            k.line(format!(
                "{guard}st.shared.f32 [{next_x}+{}], {value};",
                i as u32 * X_PITCH * 4
            ));
        }
    };
    let compute = |k: &mut KernelBuilder| {
        for step in 0..TILED_COLUMNS / 16 {
            for (lane, sums) in acc.iter().enumerate() {
                let column = 16 * step + 8 * lane as u32;
                for (i, part) in wf.chunks(4).enumerate() {
                    k.line(format!(
                        "ld.shared.v4.f32 {}, [{now_w}+{}];",
                        quad(part),
                        column * W_PITCH * 4 + 16 * i as u32
                    ));
                }
                for (i, part) in xf.chunks(4).enumerate() {
                    k.line(format!(
                        "ld.shared.v4.f32 {}, [{now_x}+{}];",
                        quad(part),
                        column * X_PITCH * 4 + 16 * i as u32
                    ));
                }
                for (j, by_token) in sums.iter().enumerate() {
                    for (t, sum) in by_token.iter().enumerate() {
                        k.line(format!("mul.rn.f32 {product}, {}, {};", wf[j], xf[t]));
                        k.line(format!("add.rn.f32 {sum}, {sum}, {product};"));
                    }
                }
            }
        }
    };
    k.line(format!("mov.u32 {next_w}, {store_w};"));
    k.line(format!("mov.u32 {next_x}, {store_x};"));
    load(&mut k, "");
    store(&mut k, "");
    k.line("bar.sync 0;");
    k.line(format!("mov.u32 {c}, 0;"));
    k.line(format!("mov.u32 {flip}, 0;"));
    k.label("TURN")?;
    k.line(format!("add.u32 {now_w}, {read_w}, {flip};"));
    k.line(format!("add.u32 {now_x}, {read_x}, {flip};"));
    k.line(format!("xor.b32 {flip}, {flip}, {TILED_STAGE_BYTES};"));
    k.line(format!("add.u32 {next_w}, {store_w}, {flip};"));
    k.line(format!("add.u32 {next_x}, {store_x}, {flip};"));
    k.line(format!("add.u32 {c}, {c}, 1;"));
    k.line(format!("setp.lt.u32 {more}, {c}, {turns};"));
    let guard = format!("@{more} ");
    load(&mut k, &guard);
    compute(&mut k);
    store(&mut k, &guard);
    k.line("bar.sync 0;");
    k.line(format!("@{more} bra TURN;"));
    // the tree: lane `q` with `q + 8` here, then `d` = 4, 2, 1 threads away
    let peer = k.reg(RegClass::F32);
    let (row, token, index) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    for (j, (lows, highs)) in acc[0].iter().zip(&acc[1]).enumerate() {
        k.line(format!("mad.lo.u32 {row}, {warp}, 8, {row_base};"));
        k.line(format!("add.u32 {row}, {row}, {j};"));
        k.line(format!("setp.lt.u32 {ok}, {row}, {n};"));
        k.line(format!("and.pred {ok}, {ok}, {first};"));
        for (t, (&sum, &high)) in lows.iter().zip(highs).enumerate() {
            k.line(format!("add.rn.f32 {sum}, {sum}, {high};"));
            for distance in [4, 2, 1] {
                k.line(format!(
                    "shfl.sync.bfly.b32 {peer}, {sum}, {distance}, 0x1f, 0xffffffff;"
                ));
                k.line(format!("add.rn.f32 {sum}, {sum}, {peer};"));
            }
            k.line(format!("mad.lo.u32 {token}, {group}, 8, {tok_base};"));
            k.line(format!("add.u32 {token}, {token}, {t};"));
            k.line(format!("setp.lt.and.u32 {done}, {token}, {m}, {ok};"));
            k.line(format!("mad.lo.u32 {index}, {token}, {out_pitch}, {row};"));
            k.line(format!("mad.wide.u32 {at}, {index}, 4, {out};"));
            k.line(format!("@{done} st.global.f32 [{at}], {sum};"));
        }
    }
    k.line("ret;");
    k.finish()
}

/// The launch of [`gemma4_f16_gemm_tiled`] for `shape` (`k` a multiple of 64).
#[must_use]
pub fn tiled_launch_config(shape: ProjectionShape) -> Option<LaunchConfig> {
    let ProjectionShape { n, m, .. } = shape;
    (shape.holds(2 * TILED_COLUMNS) && n.div_ceil(TILED_ROWS) <= 65_535).then(|| LaunchConfig {
        grid: [m.div_ceil(TILED_TOKENS), n.div_ceil(TILED_ROWS), 1],
        block: [TILED_THREADS, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The launch of [`gemma4_f16_gemv`] built for `tokens`, `lanes` and `rows` for `shape`, `shape.m <= tokens`.
#[must_use]
pub fn gemv_launch_config(
    shape: ProjectionShape,
    tokens: u32,
    lanes: u32,
    rows: u32,
) -> Option<LaunchConfig> {
    let ProjectionShape { n, m, .. } = shape;
    (GEMV_LANES.contains(&lanes)
        && (1..=GEMV_MOST_ROWS).contains(&rows)
        && shape.holds(16 * GEMV_STEPS_A_TURN)
        && (1..=tokens).contains(&m)
        && tokens <= PROJECTION_MOST_TOKENS
        && u64::from(n) + u64::from(GEMV_THREADS * rows) <= u64::from(u32::MAX))
    .then(|| LaunchConfig {
        grid: [n.div_ceil(GEMV_THREADS * lanes / 16 * rows), 1, 1],
        block: [GEMV_THREADS, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_projection_builds_without_a_fused_step_and_refuses_what_it_has_no_build_for() {
        for tokens in 1..=PROJECTION_MOST_TOKENS {
            for lanes in GEMV_LANES {
                for rows in 1..=GEMV_MOST_ROWS {
                    let kernel =
                        gemma4_f16_gemv(Target::Sm86, tokens, lanes, rows).expect("projection");
                    assert!(!kernel.image.text().contains("fma."));
                }
            }
        }
        assert!(gemma4_f16_gemv(Target::Sm86, 9, 2, 1).is_err());
        assert!(gemma4_f16_gemv(Target::Sm86, 1, 8, 1).is_err());
        assert!(gemma4_f16_gemv(Target::Sm86, 1, 16, 1).is_err());
        assert!(gemma4_f16_gemv(Target::Sm86, 1, 2, 5).is_err());
        for (lanes, rows, blocks) in [(2, 1, 560), (4, 1, 280), (4, 3, 94), (2, 4, 140)] {
            assert_eq!(
                gemv_launch_config(ProjectionShape::packed(1536, 8960, 1), 1, lanes, rows)
                    .expect("E2B")
                    .grid,
                [blocks, 1, 1]
            );
        }
        assert!(gemv_launch_config(ProjectionShape::packed(1520, 8960, 1), 1, 4, 1).is_none());
        assert!(gemv_launch_config(ProjectionShape::packed(1536, 8960, 2), 1, 4, 1).is_none());
        assert!(gemv_launch_config(ProjectionShape::packed(1536, 8960, 1), 1, 8, 1).is_none());
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            for tokens in 1..=PROJECTION_MOST_TOKENS {
                let (lanes, rows) = gemv_build(target, tokens).expect("a build");
                assert!(GEMV_LANES.contains(&lanes) && (1..=GEMV_MOST_ROWS).contains(&rows));
            }
            assert_eq!(gemv_build(target, 0), None);
            assert_eq!(gemv_build(target, 9), None);
        }
        assert!(gemv_launch_config(ProjectionShape::packed(1536, 8960, 1), 1, 1, 1).is_none());
    }

    #[test]
    fn the_tiled_projection_builds_without_a_fused_step_and_holds_its_shapes() {
        let tiled = gemma4_f16_gemm_tiled(Target::Sm86).expect("tiled");
        let text = tiled.image.text();
        assert!(!text.contains("fma."), "no fused step");
        assert_eq!(
            tiled_launch_config(ProjectionShape::packed(1536, 8960, 256))
                .expect("E2B")
                .grid,
            [8, 140, 1]
        );
        assert_eq!(
            tiled_launch_config(ProjectionShape::packed(1536, 8960, 9))
                .expect("E2B")
                .grid,
            [1, 140, 1]
        );
        assert_eq!(
            tiled_launch_config(ProjectionShape::packed(1600, 515, 33))
                .expect("short")
                .grid,
            [2, 9, 1]
        );
        assert!(tiled_launch_config(ProjectionShape::packed(1520, 8960, 256)).is_none());
        assert!(tiled_launch_config(ProjectionShape::packed(1536, 8960, 0)).is_none());
        assert!(tiled_launch_config(ProjectionShape::packed(1536, 0, 256)).is_none());
        let tail = ProjectionShape {
            k: 1536,
            n: 5120,
            m: 3,
            x_pitch: 1024 * 1536,
            out_pitch: 1024 * 8960,
        };
        assert_eq!(tiled_launch_config(tail).expect("a tail").grid, [1, 80, 1]);
        assert!(gemv_launch_config(tail, 3, 4, 2).is_some());
        for short in [
            ProjectionShape {
                x_pitch: 1535,
                ..tail
            },
            ProjectionShape {
                out_pitch: 5119,
                ..tail
            },
            ProjectionShape { m: 1024, ..tail },
        ] {
            assert!(tiled_launch_config(short).is_none(), "{short:?}");
        }
    }
}
