// =============================================================================
// File: q4k_token_gemm.rs
// Description: Muse Glimmer's trained product on sm_86 integer tensor cores: a Q4_K plane whose every super-block is one
//              affine run of 256 (all eight sub-scales equal, all eight sub-mins equal: meta's QAT file) against int8
//              activations of one f16 scale a token (meta's `INT8a`, the owner's default of 2026-12-19). The activation
//              quantiser (`q4k_token_quantize`), the load's repack into runs (`repack_q4k_runs`), the prompt tile
//              (`q4k_token_gemm_r{rt}_g{groups}`) and the CPU definition (`q4k_token_reference`).
// Example: let runs = repack_q4k_runs(&raw, n, k)?; let tile = q4k_token_gemm(Target::Sm86, 8, 8)?;
// =============================================================================

//! **Numerics** (the definition; [`q4k_token_reference`] restates it in plain Rust).
//!
//! *Activations*, one row of `K` f32 a token: `amax = max |x|` (a NaN anywhere makes it NaN), `s = f32(f16(max(amax /
//! 127, 2^-24)))` (the division and the half rounding to nearest even; an `amax` past the half range gives an infinite
//! `s`), `q = clamp(rni(x / s), -127, 127)` (the division `.rn`), and `A_b` the exact integer sum of the 256 codes of
//! super-block `b`.
//!
//! *Weights*: a ggml `block_q4_K` whose eight `sc` are one value and whose eight `m` are one value is the affine run
//! `w = d * sc * q - dmin * m` (`q` 0..15). The load keeps, a row and a super-block, `ws = f32(d) * sc` and `wm =
//! -(f32(dmin) * m)` (both products exact: an 11-bit significand by a 6-bit integer) and the 128 code bytes; a plane with a
//! super-block of several sub-scales or sub-mins is refused by name ([`RunsRefusal`]).
//!
//! *Product*, an output `(row, token)`: `acc = +0`, then for every super-block `b` in order, `S` the exact integer sum
//! of its 256 products `q * qa`, `acc = fma(ws, f32(S), acc)`, `acc = fma(wm, f32(A_b), acc)`; the output is `rn(acc *
//! s)`. `|S| <= 256 * 15 * 127 < 2^22` and `|A_b| <= 256 * 127`, so both conversions are exact.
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

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

use super::attention::{f16_bits_to_f32, f32_to_f16_bits};

/// Elements of a super-block, a run.
const RUN: usize = 256;
/// Bytes of a ggml `block_q4_K`.
const Q4K_BLOCK: usize = 144;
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
    /// A tiling other than 1, 2, 4 or 8 row tiles and 1, 2, 4 or 8 token groups.
    BadTiling,
    NoTokens,
    /// `M * N` outputs or `M * K` codes past a 32-bit index.
    IndexOverflow,
    /// More row blocks than a grid's y extent holds.
    TooManyRowBlocks,
}

fn check_k(k: u32) -> Result<(), RunsRefusal> {
    if k == 0 || !k.is_multiple_of(RUN as u32) {
        return Err(RunsRefusal::KNotWholeRuns(k));
    }
    Ok(())
}

/// The eight 6-bit sub-scales and sub-mins of a ggml `block_q4_K`'s 12 packed bytes.
fn sub_scales(packed: &[u8]) -> ([u8; 8], [u8; 8]) {
    let (mut sc, mut m) = ([0u8; 8], [0u8; 8]);
    for j in 0..4 {
        sc[j] = packed[j] & 63;
        m[j] = packed[j + 4] & 63;
    }
    for j in 4..8 {
        sc[j] = (packed[j + 4] & 0x0f) | ((packed[j - 4] >> 6) << 4);
        m[j] = (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4);
    }
    (sc, m)
}

/// A block's run: `(ws, wm)` (`ws = f32(d) * sc`, `wm = -(f32(dmin) * m)`, both exact), or `None` where its sub-scales
/// or sub-mins differ.
fn run_of(block: &[u8]) -> Option<(f32, f32)> {
    let d = f16_bits_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = f16_bits_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let (sc, m) = sub_scales(&block[4..16]);
    if sc.iter().any(|&v| v != sc[0]) || m.iter().any(|&v| v != m[0]) {
        return None;
    }
    Some((d * f32::from(sc[0]), -(dmin * f32::from(m[0]))))
}

/// Whether every super-block of a ggml Q4_K plane (`n` rows of `k`) is one affine run of 256: the road of this module.
#[must_use]
pub fn is_one_run_plane(raw: &[u8], n: usize, k: usize) -> bool {
    raw.len() == n * k / RUN * Q4K_BLOCK
        && raw
            .as_chunks::<Q4K_BLOCK>()
            .0
            .iter()
            .all(|b| run_of(b).is_some())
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
    let want = n * blocks * Q4K_BLOCK;
    if raw.len() != want {
        return Err(RunsRefusal::PlaneSize {
            bytes: raw.len(),
            want,
        });
    }
    let tile = RUN_TILE_BYTES as usize;
    let mut out = vec![0u8; n / 16 * blocks * tile];
    for t in 0..n / 16 {
        for b in 0..blocks {
            let rec = &mut out[(t * blocks + b) * tile..][..tile];
            for g in 0..8 {
                let mut words = [0f32; 4];
                for (h, row) in [t * 16 + g, t * 16 + g + 8].into_iter().enumerate() {
                    let block = &raw[(row * blocks + b) * Q4K_BLOCK..][..Q4K_BLOCK];
                    let (ws, wm) = run_of(block).ok_or(RunsRefusal::NotOneRun { row, block: b })?;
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
                        let qs = (row * blocks + b) * Q4K_BLOCK + 16;
                        let from = qs + 32 * c + off + 4 * tq;
                        rec[at + 4 * slot..][..4].copy_from_slice(&raw[from..from + 4]);
                    }
                }
            }
        }
    }
    Ok(out)
}

/// The definition's quantisation of one token's row: its codes in element order, its runs' code sums and its scale.
#[must_use]
pub fn quantize_reference(x: &[f32]) -> (Vec<i8>, Vec<i32>, f32) {
    let amax = x.iter().fold(0f32, |a, &v| {
        if a.is_nan() || v.is_nan() {
            f32::NAN
        } else {
            a.max(v.abs())
        }
    });
    let floor = f32::from_bits(0x3380_0000); // 2^-24
    let raw = amax / 127.0;
    let raw = if raw.is_nan() { raw } else { raw.max(floor) };
    let s = f16_bits_to_f32(f32_to_f16_bits(raw));
    let codes: Vec<i8> = x
        .iter()
        .map(|&v| {
            let y = v / s;
            if y.is_nan() {
                0
            } else {
                y.round_ties_even().clamp(-127.0, 127.0) as i8
            }
        })
        .collect();
    let sums = codes
        .as_chunks::<RUN>()
        .0
        .iter()
        .map(|run| run.iter().map(|&q| i32::from(q)).sum())
        .collect();
    (codes, sums, s)
}

/// The definition's output `(row, token)` for every row of a ggml Q4_K plane of one runs (`n` rows of `k`) and every
/// token of `x` (`m` rows of `k`): `out[token][row]`.
///
/// # Panics
/// For a plane that is not one runs or shapes that disagree.
#[must_use]
pub fn q4k_token_reference(raw: &[u8], n: usize, k: usize, x: &[f32]) -> Vec<f32> {
    let blocks = k / RUN;
    let m = x.len() / k;
    let mut out = vec![0f32; m * n];
    for tok in 0..m {
        let (codes, sums, s) = quantize_reference(&x[tok * k..][..k]);
        for row in 0..n {
            let mut acc = 0f32;
            for b in 0..blocks {
                let block = &raw[(row * blocks + b) * Q4K_BLOCK..][..Q4K_BLOCK];
                let (ws, wm) = run_of(block).expect("one run");
                let qs = &block[16..];
                let mut sum = 0i32;
                for (e, &qa) in codes[b * RUN..][..RUN].iter().enumerate() {
                    let (c, l) = (e / 64, e % 64);
                    let byte = qs[32 * c + (l % 32)];
                    let q = if l < 32 { byte & 15 } else { byte >> 4 };
                    sum += i32::from(q) * i32::from(qa);
                }
                acc = ws.mul_add(sum as f32, acc);
                acc = wm.mul_add(sums[b] as f32, acc);
            }
            out[tok * n + row] = acc * s;
        }
    }
    out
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
#[allow(clippy::too_many_lines)]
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
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let (tid, tok, lane, warp, i, tmp) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {tok}, %ctaid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    let (row, at) = (rd(&mut k), rd(&mut k));
    k.line(format!("mul.wide.u32 {row}, {tok}, {kk};"));
    // the row's f32 at x + 4 * (tok * K)
    let xrow = rd(&mut k);
    k.line(format!("shl.b64 {at}, {row}, 2;"));
    k.line(format!("add.u64 {xrow}, {x}, {at};"));
    // ---- amax: each thread its elements tid, tid + 256, ..; NaN kept ----
    let (amax, v) = (fr(&mut k), fr(&mut k));
    let more = pr(&mut k);
    k.line(format!("mov.b32 {amax}, 0f00000000;"));
    k.line(format!("mov.u32 {i}, {tid};"));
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
    for off in [16, 8, 4, 2, 1] {
        k.line(format!(
            "shfl.sync.bfly.b32 {v}, {amax}, {off}, 31, 0xffffffff;"
        ));
        k.line(format!("max.NaN.f32 {amax}, {amax}, {v};"));
    }
    let (sb, first) = (r(&mut k), pr(&mut k));
    k.line(format!("mov.u32 {sb}, smem;"));
    k.line(format!("setp.eq.u32 {first}, {lane}, 0;"));
    k.line(format!("mad.lo.u32 {tmp}, {warp}, 4, {sb};"));
    k.line(format!("@{first} st.shared.f32 [{tmp}], {amax};"));
    k.line("bar.sync 0;");
    k.line(format!("ld.shared.f32 {amax}, [{sb}];"));
    for w in 1..QUANTIZE_THREADS / 32 {
        k.line(format!("ld.shared.f32 {v}, [{sb}+{}];", 4 * w));
        k.line(format!("max.NaN.f32 {amax}, {amax}, {v};"));
    }
    // s = f32(f16(max(amax / 127, 2^-24)))
    let (s, h) = (fr(&mut k), k.reg(RegClass::B16));
    k.line(format!("div.rn.f32 {s}, {amax}, 0f42FE0000;"));
    k.line(format!("max.NaN.f32 {s}, {s}, 0f33800000;"));
    k.line(format!("cvt.rn.f16.f32 {h}, {s};"));
    k.line(format!("cvt.f32.f16 {s}, {h};"));
    k.line(format!("setp.eq.u32 {first}, {tid}, 0;"));
    k.line(format!("mul.wide.u32 {at}, {tok}, 4;"));
    k.line(format!("add.u64 {at}, {at}, {xs};"));
    k.line(format!("@{first} st.global.f32 [{at}], {s};"));
    // ---- the pieces: unit u (16 bytes) of K / 16, tid + 256 j; a run's sixteen units are sixteen aligned lanes ----
    let (units, u, ok, piece, run, t4, base) = (
        r(&mut k),
        r(&mut k),
        pr(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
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
    let words = [0; 4].map(|_| r(&mut k));
    let sum = r(&mut k);
    k.line(format!("mov.u32 {sum}, 0;"));
    for (wi, word) in words.iter().enumerate() {
        let vals = [0; 4].map(|_| fr(&mut k));
        k.line(format!("mad.wide.u32 {at}, {base}, 4, {xrow};"));
        k.line(format!(
            "@{ok} ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{at}+{}];",
            vals[0],
            vals[1],
            vals[2],
            vals[3],
            64 * wi
        ));
        k.line(format!("mov.u32 {word}, 0;"));
        for (bi, val) in vals.iter().enumerate() {
            let (y, q) = (fr(&mut k), r(&mut k));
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
    k.line(format!("add.u64 {at}, {at}, {row};"));
    k.line(format!("add.u64 {at}, {at}, {xq};"));
    k.line(format!(
        "@{ok} st.global.v4.u32 [{at}], {{{}, {}, {}, {}}};",
        words[0], words[1], words[2], words[3]
    ));
    let other = r(&mut k);
    for off in [8, 4, 2, 1] {
        k.line(format!(
            "shfl.sync.bfly.b32 {other}, {sum}, {off}, 31, 0xffffffff;"
        ));
        k.line(format!("add.s32 {sum}, {sum}, {other};"));
    }
    let (lead, sf) = (pr(&mut k), fr(&mut k));
    k.line(format!("and.b32 {tmp}, {u}, 15;"));
    k.line(format!("setp.eq.and.u32 {lead}, {tmp}, 0, {ok};"));
    k.line(format!("cvt.rn.f32.s32 {sf}, {sum};"));
    // xa[tok * (K / 256) + run]
    k.line(format!("shr.u32 {tmp}, {kk}, 8;"));
    k.line(format!("mad.lo.u32 {tmp}, {tok}, {tmp}, {run};"));
    k.line(format!("mad.wide.u32 {at}, {tmp}, 4, {xa};"));
    k.line(format!("@{lead} st.global.f32 [{at}], {sf};"));
    // every thread turns together, so the shuffles see whole warps: the loop runs while any unit of the warp's turn is left
    k.line(format!("add.u32 {u}, {u}, {QUANTIZE_THREADS};"));
    k.line(format!("sub.u32 {tmp}, {u}, {tid};"));
    k.line(format!("setp.lt.u32 {more}, {tmp}, {units};"));
    k.line(format!("@{more} bra UNIT;"));
    k.line("ret;");
    k.finish()
}

/// The ring of a tile of `row_tiles` warps and `groups` token groups: `[act, sums, weights, buffer, depth]` (byte offsets in a
/// stage buffer, its size, the stages): four 64-byte rows a token of codes, a token's f32 code sum, the warps' records.
const fn stage_layout(row_tiles: u32, groups: usize) -> [u32; 5] {
    let tokens = 8 * groups as u32;
    let sums = 256 * tokens;
    let weights = sums + 4 * tokens;
    let buffer = weights + row_tiles * RUN_TILE_BYTES;
    let fits = SHARED_STATIC_LIMIT / buffer;
    let depth = if fits >= 4 {
        4
    } else if fits >= 2 {
        fits
    } else {
        2
    };
    [0, sums, weights, buffer, depth]
}

/// The launch of the tile of `row_tiles` warps and `groups` token groups for `K`, `N` and `M`: block `(32 * row_tiles, 1,
/// 1)`, grid `(ceil(M / (8 * groups)), ceil(N / (16 * row_tiles)), 1)`, and the ring's dynamic shared bytes where it
/// passes 48 KiB.
///
/// # Errors
/// [`RunsRefusal`] naming the violated part of the contract.
pub fn tile_launch_config(
    k: u32,
    n: u32,
    m: u32,
    row_tiles: u32,
    groups: usize,
) -> Result<LaunchConfig, RunsRefusal> {
    if !matches!(row_tiles, 1 | 2 | 4 | 8) || !matches!(groups, 1 | 2 | 4 | 8) {
        return Err(RunsRefusal::BadTiling);
    }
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
    let [.., buffer, depth] = stage_layout(row_tiles, groups);
    let ring = buffer * depth;
    Ok(LaunchConfig {
        grid: [m.div_ceil(8 * groups as u32), row_blocks, 1],
        block: [32 * row_tiles, 1, 1],
        dynamic_shared_bytes: if ring > SHARED_STATIC_LIMIT { ring } else { 0 },
    })
}

/// Builds `q4k_token_gemm_r{row_tiles}_g{groups}` for `target`: parameters `w, xq, xa, xs, out, k, n, m` (`w` the
/// [`repack_q4k_runs`] weights, the activations of [`q4k_token_quantize`], `out` `[M][N]` f32; `w` and `xq` 16-byte
/// aligned), the definition's bits at every tiling. Launch: [`tile_launch_config`].
///
/// # Panics
/// For `row_tiles` not 1, 2, 4 or 8, `groups` not 1, 2, 4 or 8, or a ring past the block's shared memory.
///
/// # Errors
/// A builder error.
#[allow(clippy::too_many_lines)]
pub fn q4k_token_gemm(
    target: Target,
    row_tiles: u32,
    groups: usize,
) -> Result<PtxKernel, EmitError> {
    assert!(matches!(row_tiles, 1 | 2 | 4 | 8), "1, 2, 4 or 8 row tiles");
    assert!(matches!(groups, 1 | 2 | 4 | 8), "1, 2, 4 or 8 token groups");
    let rt = row_tiles;
    let tokens = 8 * groups as u32;
    let threads = 32 * rt;
    let [act_off, sum_off, w_off, buffer, depth] = stage_layout(rt, groups);
    let ring = buffer * depth;
    assert!(ring <= SHARED_MOST, "the ring fits a block's shared memory");
    let mut k = KernelBuilder::new(target, &format!("q4k_token_gemm_r{rt}_g{groups}"))?;
    k.exact_block([threads, 1, 1])?;
    if ring > SHARED_STATIC_LIMIT {
        k.shared(0, ring);
    } else {
        k.shared(ring, 0);
    }
    for name in ["w", "xq", "xa", "xs", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (w, xq, xa, xs, out) = (
        k.ld_param("w")?,
        k.ld_param("xq")?,
        k.ld_param("xa")?,
        k.ld_param("xs")?,
        k.ld_param("out")?,
    );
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
    for h in 0..(16 * tokens).div_ceil(threads) {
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
    for h in 0..tokens.div_ceil(threads) {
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
    {
        let (wa, ha, ba, aa) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        k.line(format!("add.u32 {wa}, {cb}, {w_rd};"));
        k.line(format!("add.u32 {ha}, {cb}, {h_rd};"));
        k.line(format!("add.u32 {ba}, {cb}, {b_rd};"));
        k.line(format!("add.u32 {aa}, {cb}, {a_rd};"));
        let ints: Vec<[Reg; 4]> = (0..groups).map(|_| [0; 4].map(|_| r(&mut k))).collect();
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
            k.line(format!(
                "ld.shared.v2.f32 {{{}, {}}}, [{aa}+{}];",
                sums[0],
                sums[1],
                32 * q
            ));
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
    for (q, a) in acc.iter().enumerate() {
        k.line(format!("add.u32 {tok0}, {tok_base}, {};", 8 * q));
        k.line(format!("mad.lo.u32 {tok0}, {t}, 2, {tok0};"));
        k.line(format!("add.u32 {tok1}, {tok0}, 1;"));
        k.line(format!("setp.lt.and.u32 {ok0}, {tok0}, {m}, {live};"));
        k.line(format!("setp.lt.and.u32 {ok1}, {tok1}, {m}, {live};"));
        let (s0, s1) = (fr(&mut k), fr(&mut k));
        for (sv, tok) in [(s0, tok0), (s1, tok1)] {
            k.line(format!("min.u32 {tc}, {tok}, {one_less};"));
            k.line(format!("mad.wide.u32 {addr}, {tc}, 4, {xs};"));
            k.line(format!("ld.global.nc.f32 {sv}, [{addr}];"));
        }
        for (value, token, row, ok, sv) in [
            (a[0], tok0, row0, ok0, s0),
            (a[1], tok1, row0, ok1, s1),
            (a[2], tok0, row1, ok0, s0),
            (a[3], tok1, row1, ok1, s1),
        ] {
            k.line(format!("mul.rn.f32 {value}, {value}, {sv};"));
            k.line(format!("mad.lo.u32 {idx}, {token}, {n}, {row};"));
            k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
            k.line(format!("@{ok} st.global.f32 [{addr}], {value};"));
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
        let mut b = vec![0u8; Q4K_BLOCK];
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

    #[test]
    fn a_runs_blocks_scales_read_back_and_a_mixed_block_is_refused() {
        let mut state = 7u32;
        let mut codes = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        };
        for (sc, mv) in [(1, 1), (1, 7), (63, 63), (37, 2)] {
            let b = block(0x2c00, 0x2400, sc, mv, &mut codes);
            let (s, mm) = sub_scales(&b[4..16]);
            assert_eq!((s, mm), ([sc; 8], [mv; 8]));
            assert!(run_of(&b).is_some());
        }
        let mut mixed = block(0x2c00, 0x2400, 1, 1, &mut codes);
        mixed[5] = 2;
        assert!(run_of(&mixed).is_none());
        let plane: Vec<u8> = (0..16).flat_map(|_| mixed.clone()).collect();
        assert_eq!(
            repack_q4k_runs(&plane, 16, 256),
            Err(RunsRefusal::NotOneRun { row: 0, block: 0 })
        );
    }

    #[test]
    fn the_quantiser_keeps_a_nan_and_floors_a_zero_row() {
        let (codes, sums, s) = quantize_reference(&[0.0; 256]);
        assert_eq!(
            s,
            f16_bits_to_f32(f32_to_f16_bits(f32::from_bits(0x3380_0000)))
        );
        assert!(codes.iter().all(|&q| q == 0) && sums == [0]);
        let mut x = vec![1.0f32; 256];
        x[3] = f32::NAN;
        assert!(quantize_reference(&x).2.is_nan());
        let x: Vec<f32> = (0..256).map(|i| i as f32 - 128.0).collect();
        let (codes, _, s) = quantize_reference(&x);
        assert_eq!(s, f16_bits_to_f32(f32_to_f16_bits(128.0 / 127.0)));
        assert_eq!(codes[0], -127);
    }
}
