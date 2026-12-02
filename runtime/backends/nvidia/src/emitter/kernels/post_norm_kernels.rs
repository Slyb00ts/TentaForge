// =============================================================================
// File: post_norm_kernels.rs
// Description: The post-norm encoder's own kernels (profile kind 15, the Polish reranker, ADR-0043 amendment of 2026-12-01):
//              the exact `f32` linear product of token rows with a weight matrix as released (bias, then an optional residual
//              or GELU, its outputs optionally split into equal parts), the `f32` attention of one sequence over its own rows
//              and the embedding sum of a token row and a position row.
// Example: post_norm_linear_f32(Target::Sm86, linear_rows(521))?
// =============================================================================

//! **The product.** `out[t][o] = act(sum_k x[t][k] * w[o][k] + bias[o] (+ res[t][o]))`: `x` is `n` token rows of `k`
//! values, `w` is `m` rows of `k` values (the release's `[out][in]` matrix, row-major). Each output's sum starts at `+0`
//! and takes one `fma.rn` a column in ascending column order; the bias is added after the sum, then the residual, then the
//! GELU of [`super::whisper_kernels`]. **An output is a function of its own token row and weight row alone**: no tile,
//! token count or grid enters its order, so a sequence's rows are the same bits alone and beside another sequence.
//!
//! **Layout.** A block of 256 threads computes `16 r` tokens by 128 outputs ([`post_norm_linear_f32`], each thread `r`
//! tokens by two quads of outputs 64 apart) or by 64 ([`post_norm_linear_narrow_f32`], `r` tokens by one quad) in stages
//! of 16 columns, or by 64 in stages of 32 ([`post_norm_linear_deep_f32`]). `r`, the tokens a thread, is 5 to 8: the
//! fewest that keep a pass's row tiles as many as at 128 tokens a tile ([`linear_rows`]), so a pass of 521 rows computes
//! five tiles of 112 tokens, not of 128. A stage's token and weight values are staged transposed in shared memory (two
//! stages, so one barrier a stage; a token column holds eight slots a thread row, its own tokens first), the next stage's
//! loads in flight while this one's products run. The outputs of part `p` (columns `[p part, (p + 1) part)`) are written
//! as their own `n x part` row-major matrix at `p n part`, so one product can write the query, key and value rows to three
//! planes.

use super::whisper_kernels::emit_gelu_lockstep;
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Token slots of a block's tile: a block of any product computes at most this many tokens, eight a thread row.
pub const LINEAR_TILE_TOKENS: u32 = 128;
/// The fewest tokens a thread a product is built for ([`linear_rows`]).
pub const LINEAR_FEWEST_ROWS: u32 = 5;
/// The most tokens a thread: a tile of [`LINEAR_TILE_TOKENS`].
pub const LINEAR_MOST_ROWS: u32 = 8;
/// Outputs one block of the wide product computes ([`post_norm_linear_f32`]): `m` is a multiple of it.
pub const LINEAR_TILE_OUTPUTS: u32 = 128;
/// Outputs one block of the narrow product computes ([`post_norm_linear_narrow_f32`]).
pub const LINEAR_NARROW_OUTPUTS: u32 = 64;
/// Columns one stage of the wide and the narrow product takes: `k` is a multiple of it.
pub const LINEAR_STAGE: u32 = 16;
/// Columns one stage of the deep product takes ([`post_norm_linear_deep_f32`]): `k` is a multiple of it.
pub const LINEAR_DEEP_STAGE: u32 = 32;
/// Threads of a block of either product.
pub const LINEAR_THREADS: u32 = 256;
/// Flag: add `res[t][o]` after the bias.
pub const LINEAR_RESIDUAL: u32 = 1;
/// Flag: apply the GELU last.
pub const LINEAR_GELU: u32 = 2;

/// A staged token column: 128 token slots (eight a thread row, its tokens first) and four words against bank conflicts.
const A_ROW: u32 = LINEAR_TILE_TOKENS + 4;
const fn a_bytes(stage: u32) -> u32 {
    stage * A_ROW * 4
}
/// A staged weight column of a tile of `outputs`: the outputs and four words.
const fn b_row(outputs: u32) -> u32 {
    outputs + 4
}
const fn stage_bytes(outputs: u32, stage: u32) -> u32 {
    a_bytes(stage) + stage * b_row(outputs) * 4
}

/// **The tokens a thread of a product over `n` tokens** (`n > 0`): the fewest, at least [`LINEAR_FEWEST_ROWS`], whose tiles
/// of `16 r` tokens are as many as tiles of [`LINEAR_TILE_TOKENS`] (`ceil(n / 128)`). The last tile of 128 is the one that
/// runs short; at 112, 96 or 80 tokens a tile each tile computes fewer padding rows in the same grid. Only a pass of at
/// most 784 rows takes fewer than eight. A thread's tokens change no output's order, so this choice by `n` moves no bit
/// (`tests/post_norm_kernels` holds every choice to the same bits).
#[must_use]
pub const fn linear_rows(n: u32) -> u32 {
    let tiles = n.div_ceil(LINEAR_TILE_TOKENS);
    let rows = if tiles == 0 {
        LINEAR_MOST_ROWS
    } else {
        n.div_ceil(16 * tiles)
    };
    if rows < LINEAR_FEWEST_ROWS {
        LINEAR_FEWEST_ROWS
    } else {
        rows
    }
}

/// Builds `post_norm_linear_f32_r<rows>`, the wide product: `16 rows` tokens by 128 outputs a block, each thread `rows`
/// tokens ([`LINEAR_FEWEST_ROWS`] to [`LINEAR_MOST_ROWS`]) by two quads of outputs 64 apart. Parameters
/// `x, w, bias, res, out` (`f32`; `res` read only under [`LINEAR_RESIDUAL`], where `part == m`), `n` (tokens), `k`, `m`,
/// `part` (outputs a part, a multiple of four dividing `m`), `flags`; launch [`linear_launch_config`] with the same
/// `rows`. `k` is a multiple of [`LINEAR_STAGE`] and `m` of [`LINEAR_TILE_OUTPUTS`].
///
/// # Errors
/// Only a builder error.
pub fn post_norm_linear_f32(target: Target, rows: u32) -> Result<PtxKernel, EmitError> {
    build_linear(
        target,
        &format!("post_norm_linear_f32_r{rows}"),
        rows,
        2,
        LINEAR_STAGE,
    )
}

/// Builds `post_norm_linear_narrow_f32_r<rows>`, the narrow product: `16 rows` tokens by 64 outputs a block, each thread
/// `rows` tokens by one quad. The same parameters and the same bits as [`post_norm_linear_f32`] (an output's sum is the
/// same `fma`s in the same order on any tile); launch [`linear_narrow_launch_config`], `m` a multiple of
/// [`LINEAR_NARROW_OUTPUTS`].
///
/// # Errors
/// Only a builder error.
pub fn post_norm_linear_narrow_f32(target: Target, rows: u32) -> Result<PtxKernel, EmitError> {
    build_linear(
        target,
        &format!("post_norm_linear_narrow_f32_r{rows}"),
        rows,
        1,
        LINEAR_STAGE,
    )
}

/// Builds `post_norm_linear_deep_f32_r<rows>`, the deep product: the narrow tile in stages of [`LINEAR_DEEP_STAGE`]
/// columns, twice the products behind each stage's loads where a grid holds one block a multiprocessor. The same
/// parameters and the same bits as [`post_norm_linear_f32`]; launch [`linear_deep_launch_config`] (dynamic shared
/// memory), `k` a multiple of [`LINEAR_DEEP_STAGE`] and `m` of [`LINEAR_NARROW_OUTPUTS`].
///
/// # Errors
/// Only a builder error.
pub fn post_norm_linear_deep_f32(target: Target, rows: u32) -> Result<PtxKernel, EmitError> {
    build_linear(
        target,
        &format!("post_norm_linear_deep_f32_r{rows}"),
        rows,
        1,
        LINEAR_DEEP_STAGE,
    )
}

/// The product of `rows` tokens (5 to 8) by `quads` quads of outputs a thread (a tile of `16 rows` tokens by `64 quads`
/// outputs) in stages of `stage` columns (16 or 32).
#[allow(clippy::too_many_lines)]
fn build_linear(
    target: Target,
    name: &str,
    rows: u32,
    quads: u32,
    stage: u32,
) -> Result<PtxKernel, EmitError> {
    debug_assert!(stage == LINEAR_STAGE || stage == LINEAR_DEEP_STAGE);
    if !(LINEAR_FEWEST_ROWS..=LINEAR_MOST_ROWS).contains(&rows) {
        // a thread row's tokens share eight slots of a column: more would overwrite the next row's
        return Err(EmitError::UnsupportedOnTarget {
            target,
            what: "a product of other than 5 to 8 tokens a thread",
        });
    }
    let (tokens, outputs, a_row) = (16 * rows, 64 * quads, A_ROW);
    let a_bytes = a_bytes(stage);
    let (b_row, stage_bytes) = (b_row(outputs), stage_bytes(outputs, stage));
    let (quads_a_token, stage_shift) = (stage / 4, stage.trailing_zeros());
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([LINEAR_THREADS, 1, 1])?;
    if quads == 2 {
        // two blocks a multiprocessor: 128 registers a thread for the wide tile (one block of 132 hid too little latency)
        k.min_ctas(2);
    }
    if 2 * stage_bytes > 48 << 10 {
        k.shared(0, 2 * stage_bytes);
    } else {
        k.shared(2 * stage_bytes, 0);
    }
    for name in ["x", "w", "bias", "res", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["n", "k", "m", "part", "flags"] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, w, bias, res, out) = (
        k.ld_param("x")?,
        k.ld_param("w")?,
        k.ld_param("bias")?,
        k.ld_param("res")?,
        k.ld_param("out")?,
    );
    let (n, kdim, part, flags) = (
        k.ld_param("n")?,
        k.ld_param("k")?,
        k.ld_param("part")?,
        k.ld_param("flags")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (tid, tx, ty, bm, bn, tmp) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {tx}, {tid}, 15;"));
    k.line(format!("shr.u32 {ty}, {tid}, 4;"));
    k.line(format!("mov.u32 {bn}, %ctaid.x;"));
    k.line(format!("mul.lo.u32 {bn}, {bn}, {outputs};"));
    k.line(format!("mov.u32 {bm}, %ctaid.y;"));
    k.line(format!("mul.lo.u32 {bm}, {bm}, {tokens};"));
    let smem = r(&mut k);
    k.line(format!("mov.u32 {smem}, smem;"));

    // the loads of a stage: `16 rows stage / 1024` quads of token columns, rounded up (tile row `q / (stage / 4)`, columns
    // `4 (q % (stage / 4))..`)
    // and `quads stage / 16` quads of weight columns, the global addresses of column zero kept and advanced a stage at a
    // time
    let a_quads = (tokens * stage / 4).div_ceil(LINEAR_THREADS);
    let mut a_addr = Vec::new();
    let mut a_ok = Vec::new();
    let mut a_store = Vec::new();
    for j in 0..a_quads {
        let (q, row, quad, t) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        k.line(format!("add.u32 {q}, {tid}, {};", 256 * j));
        k.line(format!(
            "shr.u32 {row}, {q}, {};",
            quads_a_token.trailing_zeros()
        ));
        k.line(format!("and.b32 {quad}, {q}, {};", quads_a_token - 1));
        k.line(format!("shl.b32 {quad}, {quad}, 2;"));
        k.line(format!("add.u32 {t}, {bm}, {row};"));
        let (ok, inside) = (p(&mut k), p(&mut k));
        k.line(format!("setp.lt.u32 {ok}, {t}, {n};"));
        k.line(format!("setp.lt.u32 {inside}, {row}, {tokens};"));
        k.line(format!("and.pred {ok}, {ok}, {inside};"));
        // the token's slot: eight a thread row, its own tokens first; a load past the tile stores into the pad word
        let (group, slot) = (r(&mut k), r(&mut k));
        k.line(format!("div.u32 {group}, {row}, {rows};"));
        k.line(format!("rem.u32 {slot}, {row}, {rows};"));
        k.line(format!("mad.lo.u32 {slot}, {group}, 8, {slot};"));
        k.line(format!(
            "selp.u32 {slot}, {slot}, {LINEAR_TILE_TOKENS}, {inside};"
        ));
        let addr = rd(&mut k);
        k.line(format!("mad.lo.u32 {tmp}, {t}, {kdim}, {quad};"));
        k.line(format!("mul.wide.u32 {addr}, {tmp}, 4;"));
        k.line(format!("add.u64 {addr}, {addr}, {x};"));
        // shared byte offset of (column quad, token row) in a stage's token plane
        let store = r(&mut k);
        k.line(format!("mad.lo.u32 {store}, {quad}, {a_row}, {slot};"));
        k.line(format!("shl.b32 {store}, {store}, 2;"));
        k.line(format!("add.u32 {store}, {store}, {smem};"));
        a_addr.push(addr);
        a_ok.push(ok);
        a_store.push(store);
    }
    let mut b_addr = Vec::new();
    let mut b_store = Vec::new();
    for j in 0..quads * stage / 16 {
        let (q, row, quad, o) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        k.line(format!("add.u32 {q}, {tid}, {};", 256 * j));
        k.line(format!(
            "shr.u32 {row}, {q}, {};",
            quads_a_token.trailing_zeros()
        ));
        k.line(format!("and.b32 {quad}, {q}, {};", quads_a_token - 1));
        k.line(format!("shl.b32 {quad}, {quad}, 2;"));
        k.line(format!("add.u32 {o}, {bn}, {row};"));
        let addr = rd(&mut k);
        k.line(format!("mad.lo.u32 {tmp}, {o}, {kdim}, {quad};"));
        k.line(format!("mul.wide.u32 {addr}, {tmp}, 4;"));
        k.line(format!("add.u64 {addr}, {addr}, {w};"));
        let store = r(&mut k);
        k.line(format!("mad.lo.u32 {store}, {quad}, {b_row}, {row};"));
        k.line(format!("shl.b32 {store}, {store}, 2;"));
        k.line(format!("add.u32 {store}, {store}, {smem};"));
        k.line(format!("add.u32 {store}, {store}, {a_bytes};"));
        b_addr.push(addr);
        b_store.push(store);
    }
    let a_val: Vec<[Reg; 4]> = (0..a_quads)
        .map(|_| std::array::from_fn(|_| f(&mut k)))
        .collect();
    let b_val: Vec<[Reg; 4]> = (0..quads * stage / 16)
        .map(|_| std::array::from_fn(|_| f(&mut k)))
        .collect();
    let emit_loads = |k: &mut KernelBuilder| {
        for j in 0..a_quads as usize {
            for v in &a_val[j] {
                k.line(format!("mov.b32 {v}, 0f00000000;"));
            }
            let [v0, v1, v2, v3] = a_val[j];
            k.line(format!(
                "@{} ld.global.nc.v4.f32 {{{v0}, {v1}, {v2}, {v3}}}, [{}];",
                a_ok[j], a_addr[j]
            ));
        }
        for (addr, [v0, v1, v2, v3]) in b_addr.iter().zip(&b_val) {
            k.line(format!(
                "ld.global.nc.v4.f32 {{{v0}, {v1}, {v2}, {v3}}}, [{addr}];"
            ));
        }
        for addr in a_addr.iter().chain(&b_addr) {
            k.line(format!("add.u64 {addr}, {addr}, {};", stage * 4));
        }
    };
    // a stage's values stored transposed into the buffer at `buffer` bytes
    let emit_stores = |k: &mut KernelBuilder, buffer: Reg| {
        let at = r(k);
        for (store, values) in a_store.iter().zip(&a_val) {
            k.line(format!("add.u32 {at}, {store}, {buffer};"));
            for (e, v) in values.iter().enumerate() {
                k.line(format!(
                    "st.shared.f32 [{at}+{}], {v};",
                    e as u32 * a_row * 4
                ));
            }
        }
        for (store, values) in b_store.iter().zip(&b_val) {
            k.line(format!("add.u32 {at}, {store}, {buffer};"));
            for (e, v) in values.iter().enumerate() {
                k.line(format!(
                    "st.shared.f32 [{at}+{}], {v};",
                    e as u32 * b_row * 4
                ));
            }
        }
    };
    // `acc[i][q][j]`: token `rows ty + i` of the tile (its slot `8 ty + i`), output `64 q + 4 tx + j`
    let acc: Vec<Vec<[Reg; 4]>> = (0..rows)
        .map(|_| {
            (0..quads)
                .map(|_| std::array::from_fn(|_| f(&mut k)))
                .collect()
        })
        .collect();
    for v in acc.iter().flatten().flatten() {
        k.line(format!("mov.b32 {v}, 0f00000000;"));
    }
    // this thread's fragment reads: slots `8 ty..`, outputs `64 q + 4 tx..` of a column
    let (a_read, b_read) = (r(&mut k), r(&mut k));
    k.line(format!("shl.b32 {a_read}, {ty}, 5;"));
    k.line(format!("add.u32 {a_read}, {a_read}, {smem};"));
    k.line(format!("shl.b32 {b_read}, {tx}, 4;"));
    k.line(format!("add.u32 {b_read}, {b_read}, {smem};"));
    k.line(format!("add.u32 {b_read}, {b_read}, {a_bytes};"));
    let (stages, s, buffer, other, at_a, at_b) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (more, last) = (p(&mut k), p(&mut k));
    k.line(format!("shr.u32 {stages}, {kdim}, {stage_shift};"));
    k.line(format!("mov.u32 {s}, 0;"));
    k.line(format!("mov.u32 {buffer}, 0;"));
    emit_loads(&mut k);
    emit_stores(&mut k, buffer);
    k.line("bar.sync 0;");
    let a: Vec<Reg> = (0..4 * rows.div_ceil(4)).map(|_| f(&mut k)).collect();
    let b: Vec<[Reg; 4]> = (0..quads)
        .map(|_| std::array::from_fn(|_| f(&mut k)))
        .collect();
    k.label("STAGE")?;
    k.line(format!("add.u32 {tmp}, {s}, 1;"));
    k.line(format!("setp.lt.u32 {more}, {tmp}, {stages};"));
    k.line(format!("xor.b32 {other}, {buffer}, {stage_bytes};"));
    k.line(format!("@!{more} bra COMPUTE;"));
    emit_loads(&mut k);
    k.label("COMPUTE")?;
    k.line(format!("add.u32 {at_a}, {a_read}, {buffer};"));
    k.line(format!("add.u32 {at_b}, {b_read}, {buffer};"));
    for kk in 0..stage {
        let (oa, ob) = (kk * a_row * 4, kk * b_row * 4);
        for (g, quad) in a.chunks(4).enumerate() {
            k.line(format!(
                "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{at_a}+{}];",
                quad[0],
                quad[1],
                quad[2],
                quad[3],
                oa + 16 * g as u32
            ));
        }
        for (q, bq) in b.iter().enumerate() {
            k.line(format!(
                "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{at_b}+{}];",
                bq[0],
                bq[1],
                bq[2],
                bq[3],
                ob + q as u32 * 256
            ));
        }
        for (i, row) in acc.iter().enumerate() {
            for (bq, quad) in b.iter().zip(row) {
                for (j, c) in quad.iter().enumerate() {
                    k.line(format!("fma.rn.f32 {c}, {}, {}, {c};", a[i], bq[j]));
                }
            }
        }
    }
    k.line(format!("@!{more} bra STAGED;"));
    emit_stores(&mut k, other);
    k.label("STAGED")?;
    k.line("bar.sync 0;");
    k.line(format!("mov.u32 {buffer}, {other};"));
    k.line(format!("add.u32 {s}, {s}, 1;"));
    k.line(format!("setp.lt.u32 {last}, {s}, {stages};"));
    k.line(format!("@{last} bra STAGE;"));

    // the epilogue: outputs `bn + 64 q + 4 tx..` of tokens `bm + rows ty + i`, bias, residual, GELU, one quad a token
    let (t, idx) = (r(&mut k), r(&mut k));
    let (residual, gelu, ok) = (p(&mut k), p(&mut k), p(&mut k));
    k.line(format!("and.b32 {tmp}, {flags}, {LINEAR_RESIDUAL};"));
    k.line(format!("setp.ne.u32 {residual}, {tmp}, 0;"));
    k.line(format!("and.b32 {tmp}, {flags}, {LINEAR_GELU};"));
    k.line(format!("setp.ne.u32 {gelu}, {tmp}, 0;"));
    // each quad's part, offset in its part, the part's plane (`pi n` rows) and its bias
    let mut quad_at = Vec::new();
    for q in 0..quads {
        let (o, pi, po, plane) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        k.line(format!("shl.b32 {o}, {tx}, 2;"));
        k.line(format!("add.u32 {o}, {o}, {bn};"));
        k.line(format!("add.u32 {o}, {o}, {};", 64 * q));
        k.line(format!("div.u32 {pi}, {o}, {part};"));
        k.line(format!("rem.u32 {po}, {o}, {part};"));
        k.line(format!("mul.lo.u32 {plane}, {pi}, {n};"));
        let bias_v: [Reg; 4] = std::array::from_fn(|_| f(&mut k));
        let addr = rd(&mut k);
        k.line(format!("mul.wide.u32 {addr}, {o}, 4;"));
        k.line(format!("add.u64 {addr}, {addr}, {bias};"));
        k.line(format!(
            "ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{addr}];",
            bias_v[0], bias_v[1], bias_v[2], bias_v[3]
        ));
        quad_at.push((po, plane, bias_v));
    }
    let res_v: [Reg; 4] = std::array::from_fn(|_| f(&mut k));
    let out_v: [Reg; 4] = std::array::from_fn(|_| f(&mut k));
    let temps: Vec<([Reg; 4], Reg)> = (0..4)
        .map(|_| (std::array::from_fn(|_| f(&mut k)), p(&mut k)))
        .collect();
    let (addr, res_addr) = (rd(&mut k), rd(&mut k));
    for (i, row) in acc.iter().enumerate() {
        k.line(format!("mad.lo.u32 {t}, {ty}, {rows}, {bm};"));
        k.line(format!("add.u32 {t}, {t}, {i};"));
        k.line(format!("setp.lt.u32 {ok}, {t}, {n};"));
        for (q, (quad, (po, plane, bias_v))) in row.iter().zip(&quad_at).enumerate() {
            k.line(format!("add.u32 {idx}, {plane}, {t};"));
            k.line(format!("mad.lo.u32 {idx}, {idx}, {part}, {po};"));
            k.line(format!("mul.wide.u32 {addr}, {idx}, 4;"));
            k.line(format!("add.u64 {res_addr}, {addr}, {res};"));
            k.line(format!("add.u64 {addr}, {addr}, {out};"));
            for j in 0..4 {
                k.line(format!(
                    "add.rn.f32 {}, {}, {};",
                    out_v[j], quad[j], bias_v[j]
                ));
            }
            k.line(format!(
                "and.pred {tmp_p}, {residual}, {ok};",
                tmp_p = temps[0].1
            ));
            k.line(format!(
                "@{} ld.global.v4.f32 {{{}, {}, {}, {}}}, [{res_addr}];",
                temps[0].1, res_v[0], res_v[1], res_v[2], res_v[3]
            ));
            for j in 0..4 {
                k.line(format!(
                    "@{residual} add.rn.f32 {}, {}, {};",
                    out_v[j], out_v[j], res_v[j]
                ));
            }
            let gelu_label = format!("NOGELU{i}_{q}");
            k.line(format!("@!{gelu} bra {gelu_label};"));
            let values: Vec<(Reg, Reg, [Reg; 4], Reg)> = (0..4)
                .map(|j| (out_v[j], out_v[j], temps[j].0, temps[j].1))
                .collect();
            emit_gelu_lockstep(&mut k, &values);
            k.label(&gelu_label)?;
            k.line(format!(
                "@{ok} st.global.v4.f32 [{addr}], {{{}, {}, {}, {}}};",
                out_v[0], out_v[1], out_v[2], out_v[3]
            ));
        }
    }
    k.line("ret;");
    k.finish()
}

/// The launch of [`post_norm_linear_f32`] built for `rows` tokens a thread, for `n` tokens and `m` outputs, or `None` for
/// a shape it does not take.
#[must_use]
pub fn linear_launch_config(n: u32, m: u32, rows: u32) -> Option<LaunchConfig> {
    tiled_launch(n, m, rows, LINEAR_TILE_OUTPUTS)
}

/// The launch of [`post_norm_linear_narrow_f32`] built for `rows` tokens a thread, for `n` tokens and `m` outputs, or
/// `None` for a shape it does not take.
#[must_use]
pub fn linear_narrow_launch_config(n: u32, m: u32, rows: u32) -> Option<LaunchConfig> {
    tiled_launch(n, m, rows, LINEAR_NARROW_OUTPUTS)
}

/// The launch of [`post_norm_linear_deep_f32`] built for `rows` tokens a thread, for `n` tokens and `m` outputs, or
/// `None` for a shape it does not take.
#[must_use]
pub fn linear_deep_launch_config(n: u32, m: u32, rows: u32) -> Option<LaunchConfig> {
    tiled_launch(n, m, rows, LINEAR_NARROW_OUTPUTS).map(|c| LaunchConfig {
        dynamic_shared_bytes: 2 * stage_bytes(LINEAR_NARROW_OUTPUTS, LINEAR_DEEP_STAGE),
        ..c
    })
}

/// The tile a product runs ([`linear_tile`]).
#[cfg(any(target_os = "linux", target_os = "windows", test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LinearTile {
    /// [`post_norm_linear_f32`].
    Wide,
    /// [`post_norm_linear_narrow_f32`].
    Narrow,
    /// [`post_norm_linear_deep_f32`].
    Deep,
}

/// **The tile a product of `n` tokens and `m` outputs runs** on a card of `multiprocessors`: the wide tile where its grid
/// holds at least one and a half blocks a multiprocessor (each holds two); else the deep tile where the narrow tile's grid
/// holds at most one block a multiprocessor (one block's warps wait on every stage's loads, which the deep stage covers
/// with twice the products); else the narrow tile. Every tile gives an output the same bits (`tests/post_norm_kernels`
/// holds it on a card), so this choice by the pass's rows moves no bit. On sm_86 (82 multiprocessors,
/// `examples/post_norm_linear_rows`): the wide tile took the products of a pass of 7,981 rows 4 to 16 % below the narrow
/// one and lost 7 to 46 % on a grid of 40 to 120 blocks; at one pair of 521 rows the deep tile took the output and down
/// products 13 to 14 % below the narrow one (80 blocks) and lost 17 % on the query, key and value's 240.
#[cfg(any(target_os = "linux", target_os = "windows", test))]
#[must_use]
pub(crate) const fn linear_tile(n: u32, m: u32, multiprocessors: u32) -> LinearTile {
    let row_tiles = n.div_ceil(LINEAR_TILE_TOKENS) as u64;
    let multiprocessors = multiprocessors as u64;
    if 2 * (m / LINEAR_TILE_OUTPUTS) as u64 * row_tiles >= 3 * multiprocessors {
        LinearTile::Wide
    } else if (m / LINEAR_NARROW_OUTPUTS) as u64 * row_tiles <= multiprocessors {
        LinearTile::Deep
    } else {
        LinearTile::Narrow
    }
}

fn tiled_launch(n: u32, m: u32, rows: u32, outputs: u32) -> Option<LaunchConfig> {
    let built = (LINEAR_FEWEST_ROWS..=LINEAR_MOST_ROWS).contains(&rows);
    (built && n > 0 && m > 0 && m.is_multiple_of(outputs)).then_some(LaunchConfig {
        grid: [m / outputs, n.div_ceil(16 * rows), 1],
        block: [LINEAR_THREADS, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The head width [`post_norm_attention_f32`] computes.
pub const ATTENTION_HEAD: u32 = 64;
/// Queries one block of [`post_norm_attention_f32`] computes, and keys one of its tiles holds.
pub const ATTENTION_TILE: u32 = 64;
/// Threads of a block of [`post_norm_attention_f32`].
pub const ATTENTION_THREADS: u32 = 256;
/// The transposed queries `[d][query]` and the transposed keys `[d][column]` (the keys `c, c + 16, c + 32, c + 48` in
/// columns `4 (c % 16)..`), then the tile's weights `[key][query]` over the keys' bytes at rows of 68 words, then the
/// values `[key][d]`.
const ATTENTION_Q_BYTES: u32 = ATTENTION_HEAD * ATTENTION_TILE * 4;
const ATTENTION_P_ROW: u32 = ATTENTION_TILE + 4;
const ATTENTION_KP_BYTES: u32 = ATTENTION_TILE * ATTENTION_P_ROW * 4;
const ATTENTION_V_BYTES: u32 = ATTENTION_TILE * ATTENTION_HEAD * 4;
/// The shared memory of a block: two blocks fit a multiprocessor of 100 KiB.
pub const ATTENTION_SHARED_BYTES: u32 = ATTENTION_Q_BYTES + ATTENTION_KP_BYTES + ATTENTION_V_BYTES;

/// Builds `post_norm_attention_f32`: bidirectional attention of one sequence over its own rows, heads of
/// [`ATTENTION_HEAD`]. Parameters `q, k, v, out` (`f32`, each the sequence's first row of a plane of rows of `stride`
/// values, head `j` at column `64 j`), `length`, `stride`, `scale`; launch [`attention_launch_config`] with
/// [`ATTENTION_SHARED_BYTES`] of dynamic shared memory.
///
/// **Definition.** For a query row of head `j`, a key's score is `(sum_d q_d k_d) * scale`, the sum from `+0` one `fma`
/// a dimension in ascending order. The keys are taken in tiles of [`ATTENTION_TILE`] in ascending order (the last holds
/// what is left), with the running maximum `m` (from `-inf`), sum `l` and outputs `o` (from `+0`). For each tile:
/// `M = max(m, the tile's scores)`, `a = 2^((m - M) log2 e)`, a key's weight `p = 2^((s - M) log2 e)` (`sub.rn`, `mul.rn`,
/// `ex2.approx.ftz`); the tile's sum `t` is each of 16 lanes' four keys `c, c + 16, c + 32, c + 48` added in that order,
/// then the lanes' sums added in a butterfly over lane distances 8, 4, 2 and 1; `l = l a + t` (`mul.rn`, `add.rn`);
/// `o = o a` (`mul.rn`), then `o += p v` one `fma` a key in ascending order. The output is `o * (1 / l)` (`rcp.rn`,
/// `mul.rn`). **A row's bits are a function of its own sequence's rows and length alone**: no other sequence, pass size
/// or grid enters, so a sequence's rows are the same bits alone and beside others.
///
/// **Layout.** A block of 256 threads takes 64 queries of one head. A thread scores 4 queries by the keys `c, c + 16, c +
/// 32, c + 48` of a tile and then sums the outputs of 4 queries by 4 dimensions; a query's 16 lanes share their maximum
/// and sum through shuffles.
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn post_norm_attention_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "post_norm_attention_f32")?;
    k.exact_block([ATTENTION_THREADS, 1, 1])?;
    k.min_ctas(2);
    k.shared(0, ATTENTION_SHARED_BYTES);
    for name in ["q", "k", "v", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["length", "stride"] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("scale", ArgKind::F32)?;
    let (q, kp, v, out) = (
        k.ld_param("q")?,
        k.ld_param("k")?,
        k.ld_param("v")?,
        k.ld_param("out")?,
    );
    let (length, stride, scale) = (
        k.ld_param("length")?,
        k.ld_param("stride")?,
        k.ld_param("scale")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (tid, qg, lane16, q0, head_col, smem, tmp, tmp2) = (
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
    k.line(format!("shr.u32 {qg}, {tid}, 4;"));
    k.line(format!("and.b32 {lane16}, {tid}, 15;"));
    k.line(format!("mov.u32 {q0}, %ctaid.x;"));
    k.line(format!("mul.lo.u32 {q0}, {q0}, {ATTENTION_TILE};"));
    k.line(format!("mov.u32 {head_col}, %ctaid.y;"));
    k.line(format!(
        "mul.lo.u32 {head_col}, {head_col}, {ATTENTION_HEAD};"
    ));
    k.line(format!("mov.u32 {smem}, smem;"));
    let (kp_base, v_base) = (r(&mut k), r(&mut k));
    k.line(format!("add.u32 {kp_base}, {smem}, {ATTENTION_Q_BYTES};"));
    k.line(format!(
        "add.u32 {v_base}, {smem}, {};",
        ATTENTION_Q_BYTES + ATTENTION_KP_BYTES
    ));
    // the byte address in a plane of row `row` (of this sequence), dimension quad `dq` of this head
    let row_addr = |k: &mut KernelBuilder, base: Reg, row: Reg, dq: Reg, addr: Reg| {
        let t = k.reg(RegClass::B32);
        k.line(format!("mad.lo.u32 {t}, {row}, {stride}, {head_col};"));
        k.line(format!("mad.lo.u32 {t}, {dq}, 4, {t};"));
        k.line(format!("mul.wide.u32 {addr}, {t}, 4;"));
        k.line(format!("add.u64 {addr}, {addr}, {base};"));
    };
    let quad: [Reg; 4] = std::array::from_fn(|_| f(&mut k));
    let (row, dq, ok, addr) = (r(&mut k), r(&mut k), p(&mut k), rd(&mut k));
    let zero_quad = |k: &mut KernelBuilder| {
        for value in &quad {
            k.line(format!("mov.b32 {value}, 0f00000000;"));
        }
    };
    // the queries: quad `i` of a thread is query `x % 64`, dimensions `4 (x / 64)..` for `x = tid + 256 i`, stored
    // transposed (a warp's 32 queries of one dimension are 32 consecutive words)
    for i in 0..4_u32 {
        k.line(format!("add.u32 {tmp}, {tid}, {};", 256 * i));
        k.line(format!("and.b32 {row}, {tmp}, 63;"));
        k.line(format!("shr.u32 {dq}, {tmp}, 6;"));
        k.line(format!("add.u32 {tmp2}, {q0}, {row};"));
        k.line(format!("setp.lt.u32 {ok}, {tmp2}, {length};"));
        zero_quad(&mut k);
        row_addr(&mut k, q, tmp2, dq, addr);
        k.line(format!(
            "@{ok} ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{addr}];",
            quad[0], quad[1], quad[2], quad[3]
        ));
        for (e, value) in quad.iter().enumerate() {
            k.line(format!("mad.lo.u32 {tmp2}, {dq}, 4, {e};"));
            k.line(format!(
                "mad.lo.u32 {tmp2}, {tmp2}, {ATTENTION_TILE}, {row};"
            ));
            k.line(format!("shl.b32 {tmp2}, {tmp2}, 2;"));
            k.line(format!("add.u32 {tmp2}, {tmp2}, {smem};"));
            k.line(format!("st.shared.f32 [{tmp2}], {value};"));
        }
    }
    // the running state of this thread's four queries `4 qg + i` and its outputs `[i][4 lane16 + e]`
    let m: [Reg; 4] = std::array::from_fn(|_| f(&mut k));
    let l: [Reg; 4] = std::array::from_fn(|_| f(&mut k));
    let o: [[Reg; 4]; 4] = std::array::from_fn(|_| std::array::from_fn(|_| f(&mut k)));
    for i in 0..4 {
        k.line(format!("mov.b32 {}, 0fFF800000;", m[i]));
        k.line(format!("mov.b32 {}, 0f00000000;", l[i]));
        for value in &o[i] {
            k.line(format!("mov.b32 {value}, 0f00000000;"));
        }
    }
    let s: [[Reg; 4]; 4] = std::array::from_fn(|_| std::array::from_fn(|_| f(&mut k)));
    let (qv, kv): ([Reg; 4], [Reg; 4]) = (
        std::array::from_fn(|_| f(&mut k)),
        std::array::from_fn(|_| f(&mut k)),
    );
    let (t0, key, more) = (r(&mut k), r(&mut k), p(&mut k));
    let (q_read, k_read, p_write, p_read, v_read) =
        (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    // the scores read the queries `4 qg..` and the key columns `4 lane16..` of a dimension
    k.line(format!("shl.b32 {q_read}, {qg}, 4;"));
    k.line(format!("add.u32 {q_read}, {q_read}, {smem};"));
    k.line(format!("shl.b32 {k_read}, {lane16}, 4;"));
    k.line(format!("add.u32 {k_read}, {k_read}, {kp_base};"));
    // the weights are written at key row `lane16 + 16 c`, queries `4 qg..`; the sums read key row `j`, queries `4 qg..`,
    // and the values of key `j`, dimensions `4 lane16..`
    k.line(format!(
        "mad.lo.u32 {p_write}, {lane16}, {}, {kp_base};",
        ATTENTION_P_ROW * 4
    ));
    k.line(format!("shl.b32 {tmp}, {qg}, 4;"));
    k.line(format!("add.u32 {p_write}, {p_write}, {tmp};"));
    k.line(format!("add.u32 {p_read}, {kp_base}, {tmp};"));
    k.line(format!("shl.b32 {v_read}, {lane16}, 4;"));
    k.line(format!("add.u32 {v_read}, {v_read}, {v_base};"));
    k.line(format!("mov.u32 {t0}, 0;"));
    k.line("bar.sync 0;");
    k.label("TILE")?;
    // the tile's keys (transposed into the permuted columns) and values (rows as they are)
    for i in 0..4_u32 {
        k.line(format!("add.u32 {tmp}, {tid}, {};", 256 * i));
        k.line(format!("and.b32 {row}, {tmp}, 63;"));
        k.line(format!("shr.u32 {dq}, {tmp}, 6;"));
        k.line(format!("add.u32 {key}, {t0}, {row};"));
        k.line(format!("setp.lt.u32 {ok}, {key}, {length};"));
        zero_quad(&mut k);
        row_addr(&mut k, kp, key, dq, addr);
        k.line(format!(
            "@{ok} ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{addr}];",
            quad[0], quad[1], quad[2], quad[3]
        ));
        // column `4 (row % 16) + row / 16`
        let column = r(&mut k);
        k.line(format!("and.b32 {column}, {row}, 15;"));
        k.line(format!("shl.b32 {column}, {column}, 2;"));
        k.line(format!("shr.u32 {tmp2}, {row}, 4;"));
        k.line(format!("add.u32 {column}, {column}, {tmp2};"));
        for (e, value) in quad.iter().enumerate() {
            k.line(format!("mad.lo.u32 {tmp2}, {dq}, 4, {e};"));
            k.line(format!(
                "mad.lo.u32 {tmp2}, {tmp2}, {ATTENTION_TILE}, {column};"
            ));
            k.line(format!("shl.b32 {tmp2}, {tmp2}, 2;"));
            k.line(format!("add.u32 {tmp2}, {tmp2}, {kp_base};"));
            k.line(format!("st.shared.f32 [{tmp2}], {value};"));
        }
        // the values: quad `i` is key `x / 16`, dimensions `4 (x % 16)..`
        k.line(format!("shr.u32 {row}, {tmp}, 4;"));
        k.line(format!("and.b32 {dq}, {tmp}, 15;"));
        k.line(format!("add.u32 {key}, {t0}, {row};"));
        k.line(format!("setp.lt.u32 {ok}, {key}, {length};"));
        zero_quad(&mut k);
        row_addr(&mut k, v, key, dq, addr);
        k.line(format!(
            "@{ok} ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{addr}];",
            quad[0], quad[1], quad[2], quad[3]
        ));
        k.line(format!("mad.lo.u32 {tmp2}, {row}, {ATTENTION_HEAD}, {dq};"));
        k.line(format!("mad.lo.u32 {tmp2}, {dq}, 3, {tmp2};"));
        k.line(format!("shl.b32 {tmp2}, {tmp2}, 2;"));
        k.line(format!("add.u32 {tmp2}, {tmp2}, {v_base};"));
        k.line(format!(
            "st.shared.v4.f32 [{tmp2}], {{{}, {}, {}, {}}};",
            quad[0], quad[1], quad[2], quad[3]
        ));
    }
    k.line("bar.sync 0;");
    // the scores: one fma a dimension, ascending, from +0
    for row_s in &s {
        for value in row_s {
            k.line(format!("mov.b32 {value}, 0f00000000;"));
        }
    }
    for d in 0..ATTENTION_HEAD {
        let at = d * ATTENTION_TILE * 4;
        k.line(format!(
            "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{q_read}+{at}];",
            qv[0], qv[1], qv[2], qv[3]
        ));
        k.line(format!(
            "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{k_read}+{at}];",
            kv[0], kv[1], kv[2], kv[3]
        ));
        for i in 0..4 {
            for c in 0..4 {
                k.line(format!(
                    "fma.rn.f32 {v}, {}, {}, {v};",
                    qv[i],
                    kv[c],
                    v = s[i][c]
                ));
            }
        }
    }
    // the scale, and a key past the sequence weighs nothing
    let (minf, big, tile_sum, shuffled) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k));
    k.line(format!("mov.b32 {minf}, 0fFF800000;"));
    for c in 0..4_u32 {
        k.line(format!("mad.lo.u32 {key}, 16, {c}, {lane16};"));
        k.line(format!("add.u32 {key}, {key}, {t0};"));
        k.line(format!("setp.lt.u32 {ok}, {key}, {length};"));
        for row_s in &s {
            let value = row_s[c as usize];
            k.line(format!("mul.rn.f32 {value}, {value}, {scale};"));
            k.line(format!("selp.f32 {value}, {value}, {minf}, {ok};"));
        }
    }
    let alpha: [Reg; 4] = std::array::from_fn(|_| f(&mut k));
    for i in 0..4 {
        // the tile's maximum over the query's 16 lanes (exact in any order)
        k.line(format!("max.f32 {big}, {}, {};", s[i][0], s[i][1]));
        k.line(format!("max.f32 {big}, {big}, {};", s[i][2]));
        k.line(format!("max.f32 {big}, {big}, {};", s[i][3]));
        for distance in [8, 4, 2, 1] {
            k.line(format!(
                "shfl.sync.bfly.b32 {shuffled}, {big}, {distance}, 31, 0xffffffff;"
            ));
            k.line(format!("max.f32 {big}, {big}, {shuffled};"));
        }
        k.line(format!("max.f32 {big}, {big}, {};", m[i]));
        // a = 2^((m - M) log2 e), then the keys' weights
        k.line(format!("sub.rn.f32 {}, {}, {big};", alpha[i], m[i]));
        k.line(format!("mul.rn.f32 {a}, {a}, 0f3FB8AA3B;", a = alpha[i]));
        k.line(format!("ex2.approx.ftz.f32 {a}, {a};", a = alpha[i]));
        k.line(format!("mov.f32 {}, {big};", m[i]));
        for &value in &s[i] {
            k.line(format!("sub.rn.f32 {value}, {value}, {big};"));
            k.line(format!("mul.rn.f32 {value}, {value}, 0f3FB8AA3B;"));
            k.line(format!("ex2.approx.ftz.f32 {value}, {value};"));
        }
        k.line(format!("add.rn.f32 {tile_sum}, {}, {};", s[i][0], s[i][1]));
        k.line(format!("add.rn.f32 {tile_sum}, {tile_sum}, {};", s[i][2]));
        k.line(format!("add.rn.f32 {tile_sum}, {tile_sum}, {};", s[i][3]));
        for distance in [8, 4, 2, 1] {
            k.line(format!(
                "shfl.sync.bfly.b32 {shuffled}, {tile_sum}, {distance}, 31, 0xffffffff;"
            ));
            k.line(format!("add.rn.f32 {tile_sum}, {tile_sum}, {shuffled};"));
        }
        k.line(format!("mul.rn.f32 {li}, {li}, {};", alpha[i], li = l[i]));
        k.line(format!("add.rn.f32 {li}, {li}, {tile_sum};", li = l[i]));
    }
    // the weights over the keys' bytes once every score is read: key row `lane16 + 16 c`, this thread's queries
    k.line("bar.sync 0;");
    for c in 0..4_u32 {
        k.line(format!(
            "st.shared.v4.f32 [{p_write}+{}], {{{}, {}, {}, {}}};",
            16 * c * ATTENTION_P_ROW * 4,
            s[0][c as usize],
            s[1][c as usize],
            s[2][c as usize],
            s[3][c as usize]
        ));
    }
    k.line("bar.sync 0;");
    // o = o a, then one fma a key in ascending order
    for i in 0..4 {
        for value in &o[i] {
            k.line(format!("mul.rn.f32 {value}, {value}, {};", alpha[i]));
        }
    }
    for j in 0..ATTENTION_TILE {
        k.line(format!(
            "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{p_read}+{}];",
            qv[0],
            qv[1],
            qv[2],
            qv[3],
            j * ATTENTION_P_ROW * 4
        ));
        k.line(format!(
            "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{v_read}+{}];",
            kv[0],
            kv[1],
            kv[2],
            kv[3],
            j * ATTENTION_HEAD * 4
        ));
        for i in 0..4 {
            for e in 0..4 {
                k.line(format!(
                    "fma.rn.f32 {v}, {}, {}, {v};",
                    qv[i],
                    kv[e],
                    v = o[i][e]
                ));
            }
        }
    }
    k.line("bar.sync 0;");
    k.line(format!("add.u32 {t0}, {t0}, {ATTENTION_TILE};"));
    k.line(format!("setp.lt.u32 {more}, {t0}, {length};"));
    k.line(format!("@{more} bra TILE;"));
    // the outputs: o / l, the query's row if it is one of the sequence's
    for i in 0..4_u32 {
        let inverse = l[i as usize];
        k.line(format!("rcp.rn.f32 {inverse}, {inverse};"));
        for value in &o[i as usize] {
            k.line(format!("mul.rn.f32 {value}, {value}, {inverse};"));
        }
        k.line(format!("mad.lo.u32 {row}, {qg}, 4, {i};"));
        k.line(format!("add.u32 {row}, {row}, {q0};"));
        k.line(format!("setp.lt.u32 {ok}, {row}, {length};"));
        row_addr(&mut k, out, row, lane16, addr);
        let [o0, o1, o2, o3] = o[i as usize];
        k.line(format!(
            "@{ok} st.global.v4.f32 [{addr}], {{{o0}, {o1}, {o2}, {o3}}};"
        ));
    }
    k.line("ret;");
    k.finish()
}

/// The launch of [`post_norm_attention_f32`] for a sequence of `length` rows and `heads` heads, or `None` for none.
#[must_use]
pub fn attention_launch_config(length: u32, heads: u32) -> Option<LaunchConfig> {
    (length > 0 && heads > 0).then_some(LaunchConfig {
        grid: [length.div_ceil(ATTENTION_TILE), heads, 1],
        block: [ATTENTION_THREADS, 1, 1],
        dynamic_shared_bytes: ATTENTION_SHARED_BYTES,
    })
}

/// Builds `post_norm_embed_f32`: `out[t][c] = token[ids[t]][c] + position[t][c]` for `n` tokens of width `h`, one thread a
/// value. Parameters `ids` (`u32`), `token`, `position`, `out` (`f32`), `n`, `h`; launch [`embed_launch_config`]. The ids
/// are held to the vocabulary by the host.
///
/// # Errors
/// Only a builder error.
pub fn post_norm_embed_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "post_norm_embed_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["ids", "token", "position", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["n", "h"] {
        k.param(name, ArgKind::U32)?;
    }
    let (ids, token, position, out) = (
        k.ld_param("ids")?,
        k.ld_param("token")?,
        k.ld_param("position")?,
        k.ld_param("out")?,
    );
    let (n, h) = (k.ld_param("n")?, k.ld_param("h")?);
    let (idx, t, c, id, total) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    let (addr, tmp) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let (past, a, b) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
    );
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mov.u32 {t}, %tid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, 256, {t};"));
    k.line(format!("mul.lo.u32 {total}, {n}, {h};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {total};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("div.u32 {t}, {idx}, {h};"));
    k.line(format!("rem.u32 {c}, {idx}, {h};"));
    k.line(format!("mad.wide.u32 {addr}, {t}, 4, {ids};"));
    k.line(format!("ld.global.nc.u32 {id}, [{addr}];"));
    k.line(format!("mul.wide.u32 {addr}, {id}, {h};"));
    k.line(format!("cvt.u64.u32 {tmp}, {c};"));
    k.line(format!("add.u64 {addr}, {addr}, {tmp};"));
    k.line(format!("shl.b64 {addr}, {addr}, 2;"));
    k.line(format!("add.u64 {addr}, {addr}, {token};"));
    k.line(format!("ld.global.nc.f32 {a}, [{addr}];"));
    k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {position};"));
    k.line(format!("ld.global.nc.f32 {b}, [{addr}];"));
    k.line(format!("add.rn.f32 {a}, {a}, {b};"));
    k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
    k.line(format!("st.global.f32 [{addr}], {a};"));
    k.line("ret;");
    k.finish()
}

/// The launch of [`post_norm_embed_f32`] for `n` tokens of width `h`.
#[must_use]
pub fn embed_launch_config(n: u32, h: u32) -> Option<LaunchConfig> {
    let total = n.checked_mul(h)?;
    (total > 0).then_some(LaunchConfig {
        grid: [total.div_ceil(256), 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A stage is 16 columns of `8 r` `fma` a thread on the wide tile and `4 r` on the narrow, 32 columns of `4 r` on the
    /// deep (`r` tokens a thread), staged transposed in two buffers, and the epilogue adds the bias, the residual and the
    /// GELU in that order.**
    ///
    /// **Mutation caught.** A product that rounds between its multiply and add, a missing stage buffer, a bias added before
    /// the sum, a store that is not one quad a token or a thread that computes another count of tokens.
    #[test]
    fn the_product_is_one_fma_a_column_and_its_epilogue_in_order() {
        for rows in LINEAR_FEWEST_ROWS..=LINEAR_MOST_ROWS {
            for (kernel, quads, stage) in [
                (
                    post_norm_linear_f32(Target::Sm86, rows).expect("wide"),
                    2,
                    16,
                ),
                (
                    post_norm_linear_narrow_f32(Target::Sm86, rows).expect("narrow"),
                    1,
                    16,
                ),
                (
                    post_norm_linear_deep_f32(Target::Sm86, rows).expect("deep"),
                    1,
                    32,
                ),
            ] {
                let text = kernel.image.text();
                // a stage's columns of `rows` tokens by `4 quads` outputs, then the GELU's polynomial (six fma a value)
                assert_eq!(
                    text.matches("fma.rn.f32").count(),
                    (stage * rows * 4 * quads + rows * 4 * quads * 6) as usize
                );
                // the deep stage's two buffers pass 48 KiB: dynamic shared memory, its bytes the launch's
                if stage == 16 {
                    assert!(text.contains(&format!("smem[{}]", 2 * stage_bytes(64 * quads, 16))));
                } else {
                    assert_eq!(
                        linear_deep_launch_config(521, 1024, rows)
                            .map(|c| (c.grid, c.dynamic_shared_bytes)),
                        Some((
                            [16, 521_u32.div_ceil(16 * rows), 1],
                            2 * stage_bytes(64, 32)
                        ))
                    );
                    assert!(2 * stage_bytes(64, 32) > 48 << 10);
                }
                assert_eq!(
                    text.matches("st.global.v4.f32").count(),
                    (rows * quads) as usize
                );
                assert_eq!(text.matches("bar.sync 0;").count(), 2);
                // the products round once, in their fma: no multiply before the epilogue
                let stage_end = text.rfind("bra STAGE;").expect("the stage loop");
                assert!(!text[..stage_end].contains("mul.rn.f32"));
                // the epilogue: the bias, then the residual, then the GELU
                let epilogue = &text[stage_end..];
                let (bias, residual, gelu) = (
                    epilogue.find("add.rn.f32").expect("the bias"),
                    epilogue.find("ld.global.v4.f32").expect("the residual"),
                    epilogue.find("abs.f32").expect("the GELU"),
                );
                assert!(bias < residual && residual < gelu);
            }
        }
        assert_eq!(
            linear_launch_config(66, 3072, 5).map(|c| c.grid),
            Some([24, 1, 1])
        );
        assert_eq!(
            linear_launch_config(129, 1024, 5).map(|c| c.grid),
            Some([8, 2, 1])
        );
        assert_eq!(
            linear_narrow_launch_config(129, 1024, 8).map(|c| c.grid),
            Some([16, 2, 1])
        );
        assert_eq!(linear_launch_config(129, 1024, 4), None);
        assert_eq!(linear_launch_config(129, 1024, 9), None);
        // the reranker's passes on 82 multiprocessors: one pair of 521 rows runs the narrow tile for its query, key and
        // value, the wide for its 4096 outputs and the deep for its 1024; fifteen pairs of 7981 rows the wide everywhere
        assert_eq!(linear_tile(521, 3072, 82), LinearTile::Narrow);
        assert_eq!(linear_tile(521, 4096, 82), LinearTile::Wide);
        assert_eq!(linear_tile(521, 1024, 82), LinearTile::Deep);
        assert_eq!(linear_tile(7981, 1024, 82), LinearTile::Wide);
        assert_eq!(linear_tile(129, 4096, 32), LinearTile::Wide);
        assert_eq!(linear_tile(128, 4096, 32), LinearTile::Narrow);
        // 82 blocks of 64 outputs are deep on 82 multiprocessors, 83 narrow
        assert_eq!(linear_tile(41 * 128, 128, 82), LinearTile::Deep);
        assert_eq!(linear_tile(41 * 128 + 1, 128, 82), LinearTile::Narrow);
    }

    /// **A pass's tokens a thread keep its row tiles as many as at 128 tokens a tile, the fewest that do (but five).**
    ///
    /// **Mutation caught.** A rule that pads a tile past what the pass needs, takes more tiles than 128 tokens a tile would,
    /// or chooses fewer than five or more than eight tokens.
    #[test]
    fn a_pass_takes_the_fewest_tokens_a_thread_its_tiles_hold() {
        assert_eq!(linear_rows(521), 7);
        assert_eq!(linear_rows(1), 5);
        assert_eq!(linear_rows(128), 8);
        assert_eq!(linear_rows(129), 5);
        assert_eq!(linear_rows(200), 7);
        assert_eq!(linear_rows(784), 7);
        assert_eq!(linear_rows(785), 8);
        assert_eq!(linear_rows(7981), 8);
        for n in 1..20_000_u32 {
            let (rows, tiles) = (linear_rows(n), n.div_ceil(LINEAR_TILE_TOKENS));
            assert!(
                (LINEAR_FEWEST_ROWS..=LINEAR_MOST_ROWS).contains(&rows),
                "{n}"
            );
            assert_eq!(n.div_ceil(16 * rows), tiles, "{n}");
            assert!(
                rows == LINEAR_FEWEST_ROWS || n.div_ceil(16 * (rows - 1)) > tiles,
                "{n}"
            );
        }
        assert!(post_norm_linear_f32(Target::Sm86, 4).is_err());
        assert!(post_norm_linear_deep_f32(Target::Sm86, 9).is_err());
        assert!(linear_launch_config(10, 64, 8).is_none());
        assert!(linear_narrow_launch_config(10, 100, 8).is_none());
        assert!(linear_launch_config(0, 128, 8).is_none());
    }

    /// **A tile is 64 `fma` a score and 64 a value sum, in that order, and the softmax state moves by its definition**:
    /// four queries a thread, so 1,024 `fma` of each; five `ex2` a query (its rescale and its four keys); four maximum
    /// and four sum shuffles a query; the scale before the maximum; a key past the sequence weighed by `-inf`.
    ///
    /// **Mutation caught.** A score that rounds between its multiply and add, a softmax with no rescale of the running
    /// sums, a tile sum that is not a butterfly over the query's 16 lanes, or a launch that is not one block of 64 queries
    /// of one head.
    #[test]
    fn the_attention_is_its_definition_a_tile() {
        let kernel = post_norm_attention_f32(Target::Sm86).expect("kernel");
        let text = kernel.image.text();
        assert_eq!(text.matches("fma.rn.f32").count(), 2 * 64 * 16);
        assert_eq!(text.matches("ex2.approx.ftz.f32").count(), 4 * 5);
        assert_eq!(text.matches("shfl.sync.bfly.b32").count(), 4 * 8);
        assert_eq!(text.matches("rcp.rn.f32").count(), 4);
        assert_eq!(text.matches("selp.f32").count(), 16);
        // the scores, then the scale, the weights' exponentials, then the value sums
        let fmas: Vec<usize> = text.match_indices("fma.rn.f32").map(|(at, _)| at).collect();
        let (last_score, first_sum) = (fmas[1023], fmas[1024]);
        let scale = last_score + text[last_score..].find("mul.rn.f32").expect("the scale");
        let (first_exp, last_exp) = (
            text.find("ex2.approx").expect("an exponential"),
            text.rfind("ex2.approx").expect("an exponential"),
        );
        assert!(last_score < scale && scale < first_exp && last_exp < first_sum);
        assert!(text.contains("0fFF800000"));
        assert!(text.contains(".minnctapersm 2"));
        assert_eq!(ATTENTION_SHARED_BYTES, 16_384 + 17_408 + 16_384);
        let c = attention_launch_config(531, 16).expect("a launch");
        assert_eq!(
            (c.grid, c.block, c.dynamic_shared_bytes),
            ([9, 16, 1], [256, 1, 1], ATTENTION_SHARED_BYTES)
        );
        assert!(
            attention_launch_config(0, 16).is_none() && attention_launch_config(5, 0).is_none()
        );
    }

    #[test]
    fn the_embedding_is_one_add_a_value() {
        let kernel = post_norm_embed_f32(Target::Sm86).expect("kernel");
        let text = kernel.image.text();
        assert_eq!(text.matches("add.rn.f32").count(), 1);
        assert_eq!(
            embed_launch_config(3, 1024).map(|c| c.grid),
            Some([12, 1, 1])
        );
        assert!(embed_launch_config(0, 1024).is_none());
    }
}
