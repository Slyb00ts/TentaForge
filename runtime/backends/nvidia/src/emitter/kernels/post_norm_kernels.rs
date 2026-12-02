// =============================================================================
// File: post_norm_kernels.rs
// Description: The post-norm encoder's own kernels (profile kind 15, the Polish reranker, ADR-0043 amendment of 2026-12-01):
//              the exact `f32` linear product of token rows with a weight matrix as released (bias, then an optional residual
//              or GELU, its outputs optionally split into equal parts) and the embedding sum of a token row and a position row.
// Example: post_norm_linear_f32(Target::Sm86)?
// =============================================================================

//! **The product.** `out[t][o] = act(sum_k x[t][k] * w[o][k] + bias[o] (+ res[t][o]))`: `x` is `n` token rows of `k`
//! values, `w` is `m` rows of `k` values (the release's `[out][in]` matrix, row-major). Each output's sum starts at `+0`
//! and takes one `fma.rn` a column in ascending column order; the bias is added after the sum, then the residual, then the
//! GELU of [`super::whisper_kernels`]. **An output is a function of its own token row and weight row alone**: no tile,
//! token count or grid enters its order, so a sequence's rows are the same bits alone and beside another sequence.
//!
//! **Layout.** A block of 256 threads computes 128 tokens by 64 outputs in stages of 16 columns, each thread 8 tokens by 4
//! outputs. A stage's token and weight values are staged transposed in shared memory (two stages, so one barrier a
//! stage), the next stage's loads in flight while this one's products run. The outputs of part `p` (columns
//! `[p part, (p + 1) part)`) are written as their own `n x part` row-major matrix at `p n part`, so one product can write
//! the query, key and value rows to three planes.

use super::whisper_kernels::emit_gelu_lockstep;
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Tokens one block computes.
pub const LINEAR_TILE_TOKENS: u32 = 128;
/// Outputs one block computes: `m` is a multiple of it.
pub const LINEAR_TILE_OUTPUTS: u32 = 64;
/// Columns one stage takes: `k` is a multiple of it.
pub const LINEAR_STAGE: u32 = 16;
/// Threads of a block of [`post_norm_linear_f32`].
pub const LINEAR_THREADS: u32 = 256;
/// Flag: add `res[t][o]` after the bias.
pub const LINEAR_RESIDUAL: u32 = 1;
/// Flag: apply the GELU last.
pub const LINEAR_GELU: u32 = 2;

/// A staged token column: 128 tokens and four words against bank conflicts.
const A_ROW: u32 = LINEAR_TILE_TOKENS + 4;
/// A staged weight column: 64 outputs and four words.
const B_ROW: u32 = LINEAR_TILE_OUTPUTS + 4;
const A_BYTES: u32 = LINEAR_STAGE * A_ROW * 4;
const STAGE_BYTES: u32 = A_BYTES + LINEAR_STAGE * B_ROW * 4;

/// Builds `post_norm_linear_f32`. Parameters `x, w, bias, res, out` (`f32`; `res` read only under [`LINEAR_RESIDUAL`], where
/// `part == m`), `n` (tokens), `k`, `m`, `part` (outputs a part, a multiple of four dividing `m`), `flags`; launch
/// [`linear_launch_config`]. `k` is a multiple of [`LINEAR_STAGE`] and `m` of [`LINEAR_TILE_OUTPUTS`].
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn post_norm_linear_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "post_norm_linear_f32")?;
    k.exact_block([LINEAR_THREADS, 1, 1])?;
    k.shared(2 * STAGE_BYTES, 0);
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
    k.line(format!("mul.lo.u32 {bn}, {bn}, {LINEAR_TILE_OUTPUTS};"));
    k.line(format!("mov.u32 {bm}, %ctaid.y;"));
    k.line(format!("mul.lo.u32 {bm}, {bm}, {LINEAR_TILE_TOKENS};"));
    let smem = r(&mut k);
    k.line(format!("mov.u32 {smem}, smem;"));

    // the loads of a stage: two quads of token columns (token `q / 4`, columns `4 (q % 4)..`) and one quad of weight
    // columns, the global addresses of column zero kept and advanced a stage at a time
    let mut a_addr = Vec::new();
    let mut a_ok = Vec::new();
    let mut a_store = Vec::new();
    for j in 0..2_u32 {
        let (q, row, quad, t) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        k.line(format!("add.u32 {q}, {tid}, {};", 256 * j));
        k.line(format!("shr.u32 {row}, {q}, 2;"));
        k.line(format!("and.b32 {quad}, {q}, 3;"));
        k.line(format!("shl.b32 {quad}, {quad}, 2;"));
        k.line(format!("add.u32 {t}, {bm}, {row};"));
        let ok = p(&mut k);
        k.line(format!("setp.lt.u32 {ok}, {t}, {n};"));
        let addr = rd(&mut k);
        k.line(format!("mad.lo.u32 {tmp}, {t}, {kdim}, {quad};"));
        k.line(format!("mul.wide.u32 {addr}, {tmp}, 4;"));
        k.line(format!("add.u64 {addr}, {addr}, {x};"));
        // shared byte offset of (column quad, token row) in a stage's token plane
        let store = r(&mut k);
        k.line(format!("mad.lo.u32 {store}, {quad}, {A_ROW}, {row};"));
        k.line(format!("shl.b32 {store}, {store}, 2;"));
        k.line(format!("add.u32 {store}, {store}, {smem};"));
        a_addr.push(addr);
        a_ok.push(ok);
        a_store.push(store);
    }
    let (b_addr, b_store) = (rd(&mut k), r(&mut k));
    {
        let (row, quad, o) = (r(&mut k), r(&mut k), r(&mut k));
        k.line(format!("shr.u32 {row}, {tid}, 2;"));
        k.line(format!("and.b32 {quad}, {tid}, 3;"));
        k.line(format!("shl.b32 {quad}, {quad}, 2;"));
        k.line(format!("add.u32 {o}, {bn}, {row};"));
        k.line(format!("mad.lo.u32 {tmp}, {o}, {kdim}, {quad};"));
        k.line(format!("mul.wide.u32 {b_addr}, {tmp}, 4;"));
        k.line(format!("add.u64 {b_addr}, {b_addr}, {w};"));
        k.line(format!("mad.lo.u32 {b_store}, {quad}, {B_ROW}, {row};"));
        k.line(format!("shl.b32 {b_store}, {b_store}, 2;"));
        k.line(format!("add.u32 {b_store}, {b_store}, {smem};"));
        k.line(format!("add.u32 {b_store}, {b_store}, {A_BYTES};"));
    }
    let a_val: Vec<[Reg; 4]> = (0..2).map(|_| std::array::from_fn(|_| f(&mut k))).collect();
    let b_val: [Reg; 4] = std::array::from_fn(|_| f(&mut k));
    let emit_loads = |k: &mut KernelBuilder| {
        for j in 0..2 {
            for v in &a_val[j] {
                k.line(format!("mov.b32 {v}, 0f00000000;"));
            }
            let [v0, v1, v2, v3] = a_val[j];
            k.line(format!(
                "@{} ld.global.nc.v4.f32 {{{v0}, {v1}, {v2}, {v3}}}, [{}];",
                a_ok[j], a_addr[j]
            ));
        }
        let [v0, v1, v2, v3] = b_val;
        k.line(format!(
            "ld.global.nc.v4.f32 {{{v0}, {v1}, {v2}, {v3}}}, [{b_addr}];"
        ));
        for addr in a_addr.iter().chain([&b_addr]) {
            k.line(format!("add.u64 {addr}, {addr}, {};", LINEAR_STAGE * 4));
        }
    };
    // a stage's values stored transposed into the buffer at `buffer` bytes
    let emit_stores = |k: &mut KernelBuilder, buffer: Reg| {
        let at = r(k);
        for j in 0..2 {
            k.line(format!("add.u32 {at}, {}, {buffer};", a_store[j]));
            for (e, v) in a_val[j].iter().enumerate() {
                k.line(format!(
                    "st.shared.f32 [{at}+{}], {v};",
                    e as u32 * A_ROW * 4
                ));
            }
        }
        k.line(format!("add.u32 {at}, {b_store}, {buffer};"));
        for (e, v) in b_val.iter().enumerate() {
            k.line(format!(
                "st.shared.f32 [{at}+{}], {v};",
                e as u32 * B_ROW * 4
            ));
        }
    };
    let acc: Vec<[Reg; 4]> = (0..8).map(|_| std::array::from_fn(|_| f(&mut k))).collect();
    for row in &acc {
        for v in row {
            k.line(format!("mov.b32 {v}, 0f00000000;"));
        }
    }
    // this thread's fragment reads: tokens `8 ty..`, outputs `4 tx..` of a column
    let (a_read, b_read) = (r(&mut k), r(&mut k));
    k.line(format!("shl.b32 {a_read}, {ty}, 5;"));
    k.line(format!("add.u32 {a_read}, {a_read}, {smem};"));
    k.line(format!("shl.b32 {b_read}, {tx}, 4;"));
    k.line(format!("add.u32 {b_read}, {b_read}, {smem};"));
    k.line(format!("add.u32 {b_read}, {b_read}, {A_BYTES};"));
    let (stages, s, buffer, other, at_a, at_b) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (more, last) = (p(&mut k), p(&mut k));
    k.line(format!("shr.u32 {stages}, {kdim}, 4;"));
    k.line(format!("mov.u32 {s}, 0;"));
    k.line(format!("mov.u32 {buffer}, 0;"));
    emit_loads(&mut k);
    emit_stores(&mut k, buffer);
    k.line("bar.sync 0;");
    let a: [Reg; 8] = std::array::from_fn(|_| f(&mut k));
    let b: [Reg; 4] = std::array::from_fn(|_| f(&mut k));
    k.label("STAGE")?;
    k.line(format!("add.u32 {tmp}, {s}, 1;"));
    k.line(format!("setp.lt.u32 {more}, {tmp}, {stages};"));
    k.line(format!("xor.b32 {other}, {buffer}, {STAGE_BYTES};"));
    k.line(format!("@!{more} bra COMPUTE;"));
    emit_loads(&mut k);
    k.label("COMPUTE")?;
    k.line(format!("add.u32 {at_a}, {a_read}, {buffer};"));
    k.line(format!("add.u32 {at_b}, {b_read}, {buffer};"));
    for kk in 0..LINEAR_STAGE {
        let (oa, ob) = (kk * A_ROW * 4, kk * B_ROW * 4);
        k.line(format!(
            "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{at_a}+{oa}];",
            a[0], a[1], a[2], a[3]
        ));
        k.line(format!(
            "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{at_a}+{}];",
            a[4],
            a[5],
            a[6],
            a[7],
            oa + 16
        ));
        k.line(format!(
            "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{at_b}+{ob}];",
            b[0], b[1], b[2], b[3]
        ));
        for (i, row) in acc.iter().enumerate() {
            for (j, c) in row.iter().enumerate() {
                k.line(format!("fma.rn.f32 {c}, {}, {}, {c};", a[i], b[j]));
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

    // the epilogue: outputs `bn + 4 tx..` of tokens `bm + 8 ty + i`, bias, residual, GELU, one quad a token
    let (o, pi, po, t, idx) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (residual, gelu, ok) = (p(&mut k), p(&mut k), p(&mut k));
    k.line(format!("and.b32 {tmp}, {flags}, {LINEAR_RESIDUAL};"));
    k.line(format!("setp.ne.u32 {residual}, {tmp}, 0;"));
    k.line(format!("and.b32 {tmp}, {flags}, {LINEAR_GELU};"));
    k.line(format!("setp.ne.u32 {gelu}, {tmp}, 0;"));
    k.line(format!("shl.b32 {o}, {tx}, 2;"));
    k.line(format!("add.u32 {o}, {o}, {bn};"));
    k.line(format!("div.u32 {pi}, {o}, {part};"));
    k.line(format!("rem.u32 {po}, {o}, {part};"));
    let bias_v: [Reg; 4] = std::array::from_fn(|_| f(&mut k));
    let addr = rd(&mut k);
    k.line(format!("mul.wide.u32 {addr}, {o}, 4;"));
    k.line(format!("add.u64 {addr}, {addr}, {bias};"));
    k.line(format!(
        "ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{addr}];",
        bias_v[0], bias_v[1], bias_v[2], bias_v[3]
    ));
    let res_v: [Reg; 4] = std::array::from_fn(|_| f(&mut k));
    let out_v: [Reg; 4] = std::array::from_fn(|_| f(&mut k));
    let temps: Vec<([Reg; 4], Reg)> = (0..4)
        .map(|_| (std::array::from_fn(|_| f(&mut k)), p(&mut k)))
        .collect();
    let (res_addr, plane) = (rd(&mut k), r(&mut k));
    // the part's plane starts at `pi n part` values
    k.line(format!("mul.lo.u32 {plane}, {pi}, {n};"));
    for (i, row) in acc.iter().enumerate() {
        k.line(format!("mad.lo.u32 {t}, {ty}, 8, {bm};"));
        k.line(format!("add.u32 {t}, {t}, {i};"));
        k.line(format!("setp.lt.u32 {ok}, {t}, {n};"));
        k.line(format!("add.u32 {idx}, {plane}, {t};"));
        k.line(format!("mad.lo.u32 {idx}, {idx}, {part}, {po};"));
        k.line(format!("mul.wide.u32 {addr}, {idx}, 4;"));
        k.line(format!("add.u64 {res_addr}, {addr}, {res};"));
        k.line(format!("add.u64 {addr}, {addr}, {out};"));
        for j in 0..4 {
            k.line(format!(
                "add.rn.f32 {}, {}, {};",
                out_v[j], row[j], bias_v[j]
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
        let gelu_label = format!("NOGELU{i}");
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
    k.line("ret;");
    k.finish()
}

/// The launch of [`post_norm_linear_f32`] for `n` tokens and `m` outputs, or `None` for a shape it does not take.
#[must_use]
pub fn linear_launch_config(n: u32, m: u32) -> Option<LaunchConfig> {
    (n > 0 && m > 0 && m.is_multiple_of(LINEAR_TILE_OUTPUTS)).then_some(LaunchConfig {
        grid: [m / LINEAR_TILE_OUTPUTS, n.div_ceil(LINEAR_TILE_TOKENS), 1],
        block: [LINEAR_THREADS, 1, 1],
        dynamic_shared_bytes: 0,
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

    /// **A stage is 16 columns of 32 `fma` a thread, staged transposed in two buffers, and the epilogue adds the bias,
    /// the residual and the GELU in that order.**
    ///
    /// **Mutation caught.** A product that rounds between its multiply and add, a missing stage buffer, a bias added before
    /// the sum or a store that is not one quad a token.
    #[test]
    fn the_product_is_one_fma_a_column_and_its_epilogue_in_order() {
        let kernel = post_norm_linear_f32(Target::Sm86).expect("kernel");
        let text = kernel.image.text();
        // 16 columns x 32 products, then the GELU's polynomial (six fma a value, four values, eight tokens)
        assert_eq!(text.matches("fma.rn.f32").count(), 16 * 32 + 8 * 4 * 6);
        assert!(text.contains(&format!("smem[{}]", 2 * STAGE_BYTES)));
        assert_eq!(text.matches("st.global.v4.f32").count(), 8);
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
        assert_eq!(
            linear_launch_config(66, 3072).map(|c| c.grid),
            Some([48, 1, 1])
        );
        assert_eq!(
            linear_launch_config(129, 1024).map(|c| c.grid),
            Some([16, 2, 1])
        );
        assert!(linear_launch_config(10, 100).is_none());
        assert!(linear_launch_config(0, 64).is_none());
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
