// =============================================================================
// File: attention.rs
// Description: The full-attention step of one decode token: appending its key and value to the paged FP16 cache
//              and the grouped-query attention over the cache. One block per (query head, row), or per (query
//              head, tile of a seat's prompt rows) sharing their keys and values; every variant gives the decode
//              kernel's bits, and a row's bits depend on its own positions only, never on the other rows.
// Example: decode_attention_f16(Target::Sm121a, 256)?
// =============================================================================

//! **Pool layout** (parameterised, this backend's own): per layer one key pool and one value pool of `f16`,
//! `[block][kv_head][position_in_block][head_dim]`, `block_positions` positions a block; a seat's `table` row
//! lists its pool blocks (`u32`, `max_blocks` a row); position `j` lives in `table[j / block_positions]`.
//!
//! **Attention order** (the reference [`decode_attention_reference`] repeats it): stream `w` of `S` takes positions
//! `w, w + S, ...`; a score is `(sum over lanes of the ascending-strided partial products, butterfly) * scale`;
//! each stream keeps an online softmax state (running maximum, sum, value accumulators, `exp` as in
//! [`super::elementwise::exp_reference`]); the `S` states are combined in ascending stream order and divided
//! by the sum. No atomics, no split over blocks, nothing depends on the number of rows. `S` is eight for every
//! kernel of this file, so every row has one summation order.
//!
//! Launch of the attention: block `(256, 1, 1)`, grid `(query_heads, M, 1)`, `head_dim` a multiple of 32 up to 256.

use super::elementwise::{emit_exp, exp_reference};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

const WARPS: usize = 8;

/// The position streams of the decode, wide and prompt kernels: the order of [`decode_attention_reference`].
const DECODE_STREAMS: u32 = WARPS as u32;

/// Positions a warp loads and scores side by side before it applies them in order.
const ATTENTION_UNROLL: usize = 8;

/// The format of the key/value pool an attention kernel reads: half precision (the exact path) or the E4M3 cache of
/// [`super::kv_e4m3`] (one code byte an element under an `f32` scale a position and kv head).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KvFormat {
    F16,
    E4m3,
}

/// Why `decode_attention_f16` could not be built for a head width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadDimRefusal(pub u32);

/// Builds `kv_append_f16`: `k`/`v` (`f32`, `[M][kv_heads][head_dim]`) rounded to `f16` into the pools at each row's
/// position.
///
/// # Errors
/// Only a builder error.
pub fn kv_append_f16(target: Target) -> Result<PtxKernel, EmitError> {
    let mut kb = KernelBuilder::new(target, "kv_append_f16")?;
    kb.exact_block([256, 1, 1])?;
    for name in ["k", "v", "k_pool", "v_pool", "table", "positions"] {
        kb.param(name, ArgKind::Ptr)?;
    }
    for name in ["kv_heads", "head_dim", "block_positions", "max_blocks", "m"] {
        kb.param(name, ArgKind::U32)?;
    }
    let (k, v, kp, vp, table, positions) = (
        kb.ld_param("k")?,
        kb.ld_param("v")?,
        kb.ld_param("k_pool")?,
        kb.ld_param("v_pool")?,
        kb.ld_param("table")?,
        kb.ld_param("positions")?,
    );
    let (kvh, hd, bp, mb, m) = (
        kb.ld_param("kv_heads")?,
        kb.ld_param("head_dim")?,
        kb.ld_param("block_positions")?,
        kb.ld_param("max_blocks")?,
        kb.ld_param("m")?,
    );
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let rd = |b: &mut KernelBuilder| b.reg(RegClass::B64);
    let (tid, gid, per_token, total, token, rest, head, d, pos, blk, slot, idx, src) = (
        r(&mut kb),
        r(&mut kb),
        r(&mut kb),
        r(&mut kb),
        r(&mut kb),
        r(&mut kb),
        r(&mut kb),
        r(&mut kb),
        r(&mut kb),
        r(&mut kb),
        r(&mut kb),
        r(&mut kb),
        r(&mut kb),
    );
    let (a, b2) = (rd(&mut kb), rd(&mut kb));
    let past = kb.reg(RegClass::Pred);
    let (x, h16) = (kb.reg(RegClass::F32), kb.reg(RegClass::B16));
    kb.line(format!("mov.u32 {tid}, %tid.x;"));
    kb.line(format!("mov.u32 {gid}, %ctaid.x;"));
    kb.line(format!("mad.lo.u32 {gid}, {gid}, 256, {tid};"));
    kb.line(format!("mul.lo.u32 {per_token}, {kvh}, {hd};"));
    kb.line(format!("mul.lo.u32 {total}, {per_token}, {m};"));
    kb.line(format!("setp.ge.u32 {past}, {gid}, {total};"));
    kb.line(format!("@{past} ret;"));
    kb.line(format!("div.u32 {token}, {gid}, {per_token};"));
    kb.line(format!("mul.lo.u32 {rest}, {token}, {per_token};"));
    kb.line(format!("sub.u32 {rest}, {gid}, {rest};"));
    kb.line(format!("div.u32 {head}, {rest}, {hd};"));
    kb.line(format!("mul.lo.u32 {d}, {head}, {hd};"));
    kb.line(format!("sub.u32 {d}, {rest}, {d};"));
    kb.line(format!("mad.wide.u32 {a}, {token}, 4, {positions};"));
    kb.line(format!("ld.global.u32 {pos}, [{a}];"));
    // block = table[token * max_blocks + pos / bp], slot = pos % bp
    kb.line(format!("div.u32 {blk}, {pos}, {bp};"));
    kb.line(format!("mul.lo.u32 {slot}, {blk}, {bp};"));
    kb.line(format!("sub.u32 {slot}, {pos}, {slot};"));
    kb.line(format!("mad.lo.u32 {blk}, {token}, {mb}, {blk};"));
    kb.line(format!("mad.wide.u32 {a}, {blk}, 4, {table};"));
    kb.line(format!("ld.global.u32 {blk}, [{a}];"));
    // pool element index = ((block * kv_heads + head) * bp + slot) * hd + d
    kb.line(format!("mad.lo.u32 {idx}, {blk}, {kvh}, {head};"));
    kb.line(format!("mad.lo.u32 {idx}, {idx}, {bp}, {slot};"));
    kb.line(format!("mad.lo.u32 {src}, {token}, {per_token}, {rest};"));
    for (input, pool) in [(k, kp), (v, vp)] {
        kb.line(format!("mad.wide.u32 {a}, {src}, 4, {input};"));
        kb.line(format!("ld.global.f32 {x}, [{a}];"));
        kb.line(format!("cvt.rn.f16.f32 {h16}, {x};"));
        kb.line(format!("mul.wide.u32 {b2}, {idx}, {hd};"));
        kb.line(format!("cvt.u64.u32 {a}, {d};"));
        kb.line(format!("add.u64 {b2}, {b2}, {a};"));
        kb.line(format!("shl.b64 {b2}, {b2}, 1;"));
        kb.line(format!("add.u64 {b2}, {b2}, {pool};"));
        kb.line(format!("st.global.b16 [{b2}], {h16};"));
    }
    kb.line("ret;");
    kb.finish()
}

/// The launch of `kv_append_f16`.
#[must_use]
pub fn append_launch_config(m: u32, kv_heads: u32, head_dim: u32) -> Option<LaunchConfig> {
    let threads = u64::from(m) * u64::from(kv_heads) * u64::from(head_dim);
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

/// The butterfly's steps at `offsets`: `value = value + (value of the lane at xor offset)`.
fn butterfly_sum(k: &mut KernelBuilder, value: Reg, scratch: (Reg, Reg, Reg), offsets: &[u32]) {
    let (bits, other_bits, other) = scratch;
    for &offset in offsets {
        k.line(format!("mov.b32 {bits}, {value};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {other}, {other_bits};"));
        k.line(format!("add.rn.f32 {value}, {value}, {other};"));
    }
}

/// Builds `decode_attention_f16` for heads of `head_dim` (a multiple of 32, at most 256) over eight position
/// streams: warp `w` of 8 takes the stream `w`.
///
/// # Errors
/// [`EmitError::BadOperand`] for an unsupported head width, or a builder error.
pub fn decode_attention_f16(target: Target, head_dim: u32) -> Result<PtxKernel, EmitError> {
    decode_attention_in(target, head_dim, KvFormat::F16)
}

/// Builds `decode_attention_e4m3_d{head_dim}`: [`decode_attention_f16`] over an E4M3 cache
/// ([`super::kv_e4m3`]): the same positions, the same summation order, each key and value element read as its code's
/// value times its position's scale (`mul.rn`), where the f16 kernel widens a half. One more parameter, `block_bytes`
/// (after `scale`): the bytes of a pool block, `kv_heads * block_positions * (head_dim + 4)`.
///
/// # Errors
/// [`EmitError::BadOperand`] for an unsupported head width, or a builder error.
pub fn decode_attention_e4m3(target: Target, head_dim: u32) -> Result<PtxKernel, EmitError> {
    decode_attention_in(target, head_dim, KvFormat::E4m3)
}

#[allow(clippy::too_many_lines)]
fn decode_attention_in(
    target: Target,
    head_dim: u32,
    format: KvFormat,
) -> Result<PtxKernel, EmitError> {
    let streams = DECODE_STREAMS;
    if head_dim == 0 || !head_dim.is_multiple_of(32) || head_dim > 256 {
        return Err(EmitError::BadOperand(
            "head_dim must be a multiple of 32 up to 256",
        ));
    }
    let state_bytes = streams * head_dim * 4;
    let per_lane = (head_dim / 32) as usize;
    let mut k = KernelBuilder::new(
        target,
        &match format {
            KvFormat::F16 => format!("decode_attention_f16_d{head_dim}_s{streams}"),
            KvFormat::E4m3 => format!("decode_attention_e4m3_d{head_dim}_s{streams}"),
        },
    )?;
    k.exact_block([256, 1, 1])?;
    k.shared(state_bytes + 2 * streams * 4, 0);
    for name in ["q", "k_pool", "v_pool", "table", "lens", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["q_heads", "kv_heads", "block_positions", "max_blocks"] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("scale", ArgKind::F32)?;
    if format == KvFormat::E4m3 {
        k.param("block_bytes", ArgKind::U32)?;
    }
    let (q, kp, vp, table, lens, out) = (
        k.ld_param("q")?,
        k.ld_param("k_pool")?,
        k.ld_param("v_pool")?,
        k.ld_param("table")?,
        k.ld_param("lens")?,
        k.ld_param("out")?,
    );
    let (qh, kvh, bp, mb) = (
        k.ld_param("q_heads")?,
        k.ld_param("kv_heads")?,
        k.ld_param("block_positions")?,
        k.ld_param("max_blocks")?,
    );
    let scale = k.ld_param("scale")?;
    let block_bytes = (format == KvFormat::E4m3)
        .then(|| k.ld_param("block_bytes"))
        .transpose()?;
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let rd = |b: &mut KernelBuilder| b.reg(RegClass::B64);
    let p = |b: &mut KernelBuilder| b.reg(RegClass::Pred);
    let f = |b: &mut KernelBuilder| b.reg(RegClass::F32);
    let (tid, lane, wid, head, row, group, kv_head, len, j, blk, slot, idx) = (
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
    let (a, b2, qbase) = (rd(&mut k), rd(&mut k), rd(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("mov.u32 {head}, %ctaid.x;"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    k.line(format!("div.u32 {group}, {qh}, {kvh};"));
    k.line(format!("div.u32 {kv_head}, {head}, {group};"));
    k.line(format!("mad.wide.u32 {a}, {row}, 4, {lens};"));
    k.line(format!("ld.global.u32 {len}, [{a}];"));
    // q element offset = (row * q_heads + head) * head_dim + lane
    k.line(format!("mad.lo.u32 {idx}, {row}, {qh}, {head};"));
    k.line(format!("mul.lo.u32 {idx}, {idx}, {head_dim};"));
    k.line(format!("add.u32 {idx}, {idx}, {lane};"));
    k.line(format!("mad.wide.u32 {qbase}, {idx}, 4, {q};"));
    let qv: Vec<Reg> = (0..per_lane).map(|_| f(&mut k)).collect();
    for (i, reg) in qv.iter().enumerate() {
        k.line(format!("ld.global.f32 {reg}, [{qbase}+{}];", i * 128));
    }
    let acc: Vec<Reg> = (0..per_lane).map(|_| f(&mut k)).collect();
    for reg in &acc {
        k.line(format!("mov.b32 {reg}, 0f00000000;"));
    }
    let (m_run, l_run) = (f(&mut k), f(&mut k));
    k.line(format!("mov.b32 {m_run}, 0fFF800000;"));
    k.line(format!("mov.b32 {l_run}, 0f00000000;"));
    k.line(format!("mov.u32 {j}, {wid};"));
    let more = p(&mut k);
    let (s, term, m_new, t1, t2, alpha, pr, pv) = (
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
    );
    let h16 = k.reg(RegClass::B16);
    let scratch = (r(&mut k), r(&mut k), f(&mut k));
    // A warp takes ATTENTION_UNROLL of its positions at a time: their keys and values are loaded and their scores
    // computed side by side (so the loads overlap), then the online-softmax updates run one position after
    // another in ascending order, exactly as one position at a time would; a position past the length is loaded
    // from the warp's first position of the group (always inside) and not applied.
    let kb: Vec<Reg> = (0..ATTENTION_UNROLL).map(|_| rd(&mut k)).collect();
    // an E4M3 cache: the byte offset of each position's scale, the offset of the scale plane in a block, the byte of
    // a code and the scale being applied
    // (declared only for an E4M3 cache, so the half-precision kernel's text is what it was)
    let e4m3 = block_bytes.is_some();
    let sb: Vec<Reg> = if e4m3 {
        (0..ATTENTION_UNROLL).map(|_| rd(&mut k)).collect()
    } else {
        Vec::new()
    };
    let code32 = e4m3.then(|| r(&mut k));
    let byte_scale = e4m3.then(|| f(&mut k));
    let valid: Vec<Reg> = (0..ATTENTION_UNROLL).map(|_| p(&mut k)).collect();
    let scores: Vec<Reg> = (0..ATTENTION_UNROLL).map(|_| f(&mut k)).collect();
    let keys: Vec<Vec<Reg>> = (0..ATTENTION_UNROLL)
        .map(|_| (0..per_lane).map(|_| f(&mut k)).collect())
        .collect();
    let values: Vec<Vec<Reg>> = (0..ATTENTION_UNROLL)
        .map(|_| (0..per_lane).map(|_| f(&mut k)).collect())
        .collect();
    let ju = r(&mut k);
    k.label("positions")?;
    k.line(format!("setp.ge.u32 {more}, {j}, {len};"));
    k.line(format!("@{more} bra positions_done;"));
    for u in 0..ATTENTION_UNROLL {
        k.line(format!("add.u32 {ju}, {j}, {};", streams as usize * u));
        k.line(format!("setp.lt.u32 {}, {ju}, {len};", valid[u]));
        k.line(format!("selp.b32 {ju}, {ju}, {j}, {};", valid[u]));
        // pool index of (block of ju, kv_head, slot of ju)
        k.line(format!("div.u32 {blk}, {ju}, {bp};"));
        k.line(format!("mul.lo.u32 {slot}, {blk}, {bp};"));
        k.line(format!("sub.u32 {slot}, {ju}, {slot};"));
        k.line(format!("mad.lo.u32 {blk}, {row}, {mb}, {blk};"));
        k.line(format!("mad.wide.u32 {a}, {blk}, 4, {table};"));
        k.line(format!("ld.global.u32 {blk}, [{a}];"));
        if let Some(block_bytes) = block_bytes {
            // the row (block * block_bytes + (kv_head * bp + slot) * (head_dim + 4)): the codes, then at + head_dim the
            // scale; a lane reads the codes from its own index
            k.line(format!("mad.lo.u32 {idx}, {kv_head}, {bp}, {slot};"));
            k.line(format!("mul.wide.u32 {}, {idx}, {};", sb[u], head_dim + 4));
            k.line(format!("mul.wide.u32 {a}, {blk}, {block_bytes};"));
            k.line(format!("add.u64 {}, {}, {a};", sb[u], sb[u]));
            k.line(format!("cvt.u64.u32 {a}, {lane};"));
            k.line(format!("add.u64 {}, {}, {a};", kb[u], sb[u]));
            k.line(format!("add.u64 {}, {}, {head_dim};", sb[u], sb[u]));
        } else {
            k.line(format!("mad.lo.u32 {idx}, {blk}, {kvh}, {kv_head};"));
            k.line(format!("mad.lo.u32 {idx}, {idx}, {bp}, {slot};"));
            k.line(format!("mul.wide.u32 {}, {idx}, {head_dim};", kb[u]));
            k.line(format!("cvt.u64.u32 {a}, {lane};"));
            k.line(format!("add.u64 {}, {}, {a};", kb[u], kb[u]));
            k.line(format!("shl.b64 {}, {}, 1;", kb[u], kb[u]));
        }
    }
    for u in 0..ATTENTION_UNROLL {
        if let (Some(code32), Some(byte_scale)) = (code32, byte_scale) {
            for (pool, elements) in [(kp, &keys[u]), (vp, &values[u])] {
                k.line(format!("add.u64 {b2}, {}, {pool};", sb[u]));
                k.line(format!("ld.global.f32 {byte_scale}, [{b2}];"));
                k.line(format!("add.u64 {b2}, {}, {pool};", kb[u]));
                for (i, reg) in elements.iter().enumerate() {
                    k.line(format!("ld.global.u8 {code32}, [{b2}+{}];", i * 32));
                    super::kv_e4m3::emit_e4m3_decode_fast(&mut k, *reg, code32);
                    k.line(format!("mul.rn.f32 {reg}, {reg}, {byte_scale};"));
                }
            }
            continue;
        }
        for (i, reg) in keys[u].iter().enumerate() {
            k.line(format!("add.u64 {b2}, {}, {kp};", kb[u]));
            k.line(format!("ld.global.b16 {h16}, [{b2}+{}];", i * 64));
            k.line(format!("cvt.f32.f16 {reg}, {h16};"));
        }
        for (i, reg) in values[u].iter().enumerate() {
            k.line(format!("add.u64 {b2}, {}, {vp};", kb[u]));
            k.line(format!("ld.global.b16 {h16}, [{b2}+{}];", i * 64));
            k.line(format!("cvt.f32.f16 {reg}, {h16};"));
        }
    }
    // score: ascending-strided partial products, butterfly, scale
    for u in 0..ATTENTION_UNROLL {
        let su = scores[u];
        k.line(format!("mov.b32 {su}, 0f00000000;"));
        for (qreg, kval) in qv.iter().zip(&keys[u]) {
            k.line(format!("mul.rn.f32 {term}, {qreg}, {kval};"));
            k.line(format!("add.rn.f32 {su}, {su}, {term};"));
        }
        butterfly_sum(&mut k, su, scratch, &[16, 8, 4, 2, 1]);
        k.line(format!("mul.rn.f32 {su}, {su}, {scale};"));
    }
    // a group whose positions are all inside the row is applied without the per-position tests, so the compiler may
    // overlap the positions' exponentials (the updates still run in ascending order, the same operations)
    let all_valid = p(&mut k);
    k.line(format!(
        "add.u32 {ju}, {j}, {};",
        streams as usize * (ATTENTION_UNROLL - 1)
    ));
    k.line(format!("setp.lt.u32 {all_valid}, {ju}, {len};"));
    k.line(format!("@!{all_valid} bra guarded_apply;"));
    for guarded in [false, true] {
        for u in 0..ATTENTION_UNROLL {
            if guarded {
                k.line(format!("@!{} bra skip_{u};", valid[u]));
            }
            k.line(format!("mov.b32 {s}, {};", scores[u]));
            k.line(format!("max.f32 {m_new}, {m_run}, {s};"));
            k.line(format!("sub.rn.f32 {t1}, {m_run}, {m_new};"));
            k.line(format!("sub.rn.f32 {t2}, {s}, {m_new};"));
            let e1 = emit_exp(&mut k, t1);
            k.line(format!("mov.b32 {alpha}, {e1};"));
            let e2 = emit_exp(&mut k, t2);
            k.line(format!("mov.b32 {pr}, {e2};"));
            k.line(format!("mul.rn.f32 {l_run}, {l_run}, {alpha};"));
            k.line(format!("add.rn.f32 {l_run}, {l_run}, {pr};"));
            for (accum, vval) in acc.iter().zip(&values[u]) {
                k.line(format!("mul.rn.f32 {accum}, {accum}, {alpha};"));
                k.line(format!("mul.rn.f32 {pv}, {pr}, {vval};"));
                k.line(format!("add.rn.f32 {accum}, {accum}, {pv};"));
            }
            k.line(format!("mov.b32 {m_run}, {m_new};"));
            if guarded {
                k.label(&format!("skip_{u}"))?;
            }
        }
        if !guarded {
            k.line("bra applied;");
            k.label("guarded_apply")?;
        }
    }
    k.label("applied")?;
    k.line(format!(
        "add.u32 {j}, {j}, {};",
        streams as usize * ATTENTION_UNROLL
    ));
    k.line("bra positions;");
    k.label("positions_done")?;

    // Publish each warp's state, then combine in ascending warp order.
    let (sbase, soff) = (rd(&mut k), r(&mut k));
    k.line(format!("mov.u64 {sbase}, smem;"));
    k.line(format!("mul.lo.u32 {soff}, {wid}, {head_dim};"));
    k.line(format!("add.u32 {soff}, {soff}, {lane};"));
    k.line(format!("mad.wide.u32 {a}, {soff}, 4, {sbase};"));
    for (i, accum) in acc.iter().enumerate() {
        k.line(format!("st.shared.f32 [{a}+{}], {accum};", i * 128));
    }
    let leader = p(&mut k);
    k.line(format!("setp.eq.u32 {leader}, {lane}, 0;"));
    k.line(format!("mad.wide.u32 {a}, {wid}, 4, {sbase};"));
    k.line(format!(
        "@{leader} st.shared.f32 [{a}+{state_bytes}], {m_run};"
    ));
    k.line(format!(
        "@{leader} st.shared.f32 [{a}+{}], {l_run};",
        state_bytes + streams * 4
    ));
    k.line("bar.sync 0;");
    let idle = p(&mut k);
    k.line(format!("setp.ge.u32 {idle}, {tid}, {head_dim};"));
    k.line(format!("@{idle} ret;"));
    let (mx, wgt, l_tot, o_tot, mw, lw, aw, tmp) = (
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
    );
    k.line(format!("mov.u64 {sbase}, smem;"));
    k.line(format!("ld.shared.f32 {mx}, [{sbase}+{state_bytes}];"));
    for w in 1..streams as usize {
        k.line(format!(
            "ld.shared.f32 {mw}, [{sbase}+{}];",
            state_bytes as usize + 4 * w
        ));
        k.line(format!("max.f32 {mx}, {mx}, {mw};"));
    }
    k.line(format!("mov.b32 {l_tot}, 0f00000000;"));
    k.line(format!("mov.b32 {o_tot}, 0f00000000;"));
    k.line(format!("mad.wide.u32 {a}, {tid}, 4, {sbase};"));
    for w in 0..streams as usize {
        k.line(format!(
            "ld.shared.f32 {mw}, [{sbase}+{}];",
            state_bytes as usize + 4 * w
        ));
        k.line(format!(
            "ld.shared.f32 {lw}, [{sbase}+{}];",
            state_bytes as usize + 4 * streams as usize + 4 * w
        ));
        k.line(format!(
            "ld.shared.f32 {aw}, [{a}+{}];",
            w as u32 * head_dim * 4
        ));
        k.line(format!("sub.rn.f32 {tmp}, {mw}, {mx};"));
        let e = emit_exp(&mut k, tmp);
        k.line(format!("mov.b32 {wgt}, {e};"));
        k.line(format!("mul.rn.f32 {tmp}, {lw}, {wgt};"));
        k.line(format!("add.rn.f32 {l_tot}, {l_tot}, {tmp};"));
        k.line(format!("mul.rn.f32 {tmp}, {aw}, {wgt};"));
        k.line(format!("add.rn.f32 {o_tot}, {o_tot}, {tmp};"));
    }
    k.line(format!("div.rn.f32 {o_tot}, {o_tot}, {l_tot};"));
    k.line(format!("mad.lo.u32 {idx}, {row}, {qh}, {head};"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, {head_dim}, {tid};"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 4, {out};"));
    k.line(format!("st.global.f32 [{a}], {o_tot};"));
    k.line("ret;");
    k.finish()
}

/// The launch of `decode_attention_f16` for `m` rows of `q_heads` heads.
#[must_use]
pub fn attention_launch_config(m: u32, q_heads: u32) -> Option<LaunchConfig> {
    (m > 0 && q_heads > 0 && m <= 65_535).then_some(LaunchConfig {
        grid: [q_heads, m, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Positions of a warp's stream `decode_attention_wide_f16` takes a round.
const WIDE_GROUP: usize = 32;

/// Warps of `decode_attention_wide_f16` a stream.
const WIDE_SPLIT: usize = 2;

/// Builds `decode_attention_wide_f16` for heads of `head_dim` (a multiple of 64, at most 256): the bits of
/// `decode_attention_f16` (the order of [`decode_attention_reference`]) from twice the warps, for steps of few rows,
/// whose blocks are too few to keep the card's multiprocessors busy. Each of the eight position streams `w, w + 8,
/// ...` has two warps: a round takes the stream's next 32 positions; each warp scores 16 of them (the lane
/// partials of the decode kernel, the butterfly's lane tree computed for its 16 positions at once by halving: at
/// each step a lane keeps half of its positions and adds its partner's values of them), the scores and pool
/// indices go through shared memory, and both warps run the running maximum through the 32 in order, each
/// position's two exponentials in the lane of its index, and the sum and the accumulators of half the elements
/// one position after another with those factors broadcast: one position at a time's operations in the same
/// order. The eight states are combined in ascending warp order, as the decode kernel's.
///
/// Parameters as [`decode_attention_f16`]; launch [`wide_attention_launch_config`].
///
/// # Errors
/// [`EmitError::BadOperand`] for an unsupported head width, or a builder error.
#[allow(clippy::too_many_lines)]
pub fn decode_attention_wide_f16(target: Target, head_dim: u32) -> Result<PtxKernel, EmitError> {
    decode_attention_wide_in(target, head_dim, KvFormat::F16)
}

/// Builds `decode_attention_wide_e4m3_d{head_dim}`: [`decode_attention_wide_f16`] over an E4M3 cache
/// ([`super::kv_e4m3`], rows of `head_dim + 4` bytes: the codes, then the `f32` scale): the same streams, rounds and
/// summation order, each key and value element read as its code's value times its position's scale. The parameters
/// are the f16 kernel's: a row's address is `row_index * (head_dim + 4)`, so no block size is passed.
///
/// # Errors
/// [`EmitError::BadOperand`] for an unsupported head width, or a builder error.
pub fn decode_attention_wide_e4m3(target: Target, head_dim: u32) -> Result<PtxKernel, EmitError> {
    decode_attention_wide_in(target, head_dim, KvFormat::E4m3)
}

#[allow(clippy::too_many_lines)]
fn decode_attention_wide_in(
    target: Target,
    head_dim: u32,
    format: KvFormat,
) -> Result<PtxKernel, EmitError> {
    let e4m3 = format == KvFormat::E4m3;
    let warps_a_stream = WIDE_SPLIT;
    let streams = WARPS;
    if head_dim == 0 || !head_dim.is_multiple_of(64) || head_dim > 256 {
        return Err(EmitError::BadOperand(
            "head_dim must be a multiple of 64 up to 256",
        ));
    }
    let per_lane = (head_dim / 32) as usize;
    // elements of the accumulators a lane keeps: its warp's share of the head, a 32-element stride
    let acc_lane = per_lane / warps_a_stream;
    let scored = WIDE_GROUP / warps_a_stream;
    let halvings = scored.trailing_zeros() as usize;
    let threads = (32 * streams * warps_a_stream) as u32;
    let mut k = KernelBuilder::new(
        target,
        &match format {
            KvFormat::F16 => format!("decode_attention_wide_f16_d{head_dim}"),
            KvFormat::E4m3 => format!("decode_attention_wide_e4m3_d{head_dim}"),
        },
    )?;
    k.exact_block([threads, 1, 1])?;
    let state_bytes = WARPS as u32 * head_dim * 4;
    let ml_bytes = 2 * WARPS as u32 * 4;
    // a round's scores and pool indices, [buffer][stream][position], two buffers by round parity
    let round_bytes = (2 * streams * WIDE_GROUP * 4) as u32;
    let scores_at = state_bytes + ml_bytes;
    let idx_at = scores_at + round_bytes;
    k.shared(idx_at + round_bytes, 0);
    for name in ["q", "k_pool", "v_pool", "table", "lens", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["q_heads", "kv_heads", "block_positions", "max_blocks"] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("scale", ArgKind::F32)?;
    let (q, kp, vp, table, lens, out) = (
        k.ld_param("q")?,
        k.ld_param("k_pool")?,
        k.ld_param("v_pool")?,
        k.ld_param("table")?,
        k.ld_param("lens")?,
        k.ld_param("out")?,
    );
    let (qh, kvh, bp, mb) = (
        k.ld_param("q_heads")?,
        k.ld_param("kv_heads")?,
        k.ld_param("block_positions")?,
        k.ld_param("max_blocks")?,
    );
    let scale = k.ld_param("scale")?;
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let rd = |b: &mut KernelBuilder| b.reg(RegClass::B64);
    let p = |b: &mut KernelBuilder| b.reg(RegClass::Pred);
    let f = |b: &mut KernelBuilder| b.reg(RegClass::F32);
    let (tid, lane, warp, wid, part, head, row, group, kv_head, len, idx, tmp) = (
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
    let (a, b2) = (rd(&mut k), rd(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    // stream wid = warp % 8, part = warp / 8 (which half of the scored positions and of the elements)
    k.line(format!("and.b32 {wid}, {warp}, {};", WARPS - 1));
    k.line(format!(
        "shr.u32 {part}, {warp}, {};",
        WARPS.trailing_zeros()
    ));
    k.line(format!("mov.u32 {head}, %ctaid.x;"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    k.line(format!("div.u32 {group}, {qh}, {kvh};"));
    k.line(format!("div.u32 {kv_head}, {head}, {group};"));
    k.line(format!("mad.wide.u32 {a}, {row}, 4, {lens};"));
    k.line(format!("ld.global.u32 {len}, [{a}];"));
    // the query, lane `l` elements `l + 32 i` (the decode kernel's partials)
    k.line(format!("mad.lo.u32 {idx}, {row}, {qh}, {head};"));
    k.line(format!("mul.lo.u32 {idx}, {idx}, {head_dim};"));
    k.line(format!("add.u32 {idx}, {idx}, {lane};"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 4, {q};"));
    let qv: Vec<Reg> = (0..per_lane).map(|_| f(&mut k)).collect();
    for (i, reg) in qv.iter().enumerate() {
        k.line(format!("ld.global.f32 {reg}, [{a}+{}];", i * 128));
    }
    // the lane's accumulated elements: part * head_dim / warps_a_stream + lane + 32 i
    let elem = r(&mut k);
    k.line(format!(
        "mad.lo.u32 {elem}, {part}, {}, {lane};",
        head_dim / warps_a_stream as u32
    ));
    let acc: Vec<Reg> = (0..acc_lane).map(|_| f(&mut k)).collect();
    for reg in &acc {
        k.line(format!("mov.b32 {reg}, 0f00000000;"));
    }
    let (m_run, l_run) = (f(&mut k), f(&mut k));
    k.line(format!("mov.b32 {m_run}, 0fFF800000;"));
    k.line(format!("mov.b32 {l_run}, 0f00000000;"));
    let (gbase, nvalid, jt, jlast, blk, slot, table_row, barrier, buf) = (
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
    let (more, upper, mine) = (p(&mut k), p(&mut k), p(&mut k));
    let sbase = rd(&mut k);
    k.line(format!("mov.u64 {sbase}, smem;"));
    k.line(format!("mul.lo.u32 {table_row}, {row}, {mb};"));
    k.line(format!("add.u32 {barrier}, {wid}, 1;"));
    k.line(format!("mov.u32 {buf}, 0;"));
    k.line(format!("mov.u32 {gbase}, {wid};"));
    let lane_bytes = rd(&mut k);
    // bytes of a lane's first element: two for half precision, one for a code
    let width = if e4m3 { 1 } else { 2 };
    k.line(format!("mul.wide.u32 {lane_bytes}, {lane}, {width};"));
    let elem_bytes = rd(&mut k);
    k.line(format!("mul.wide.u32 {elem_bytes}, {elem}, {width};"));
    // this stream's row of the round buffers: (buf * 8 + wid) * 32 words
    let (srow, irow) = (rd(&mut k), rd(&mut k));
    let partials: Vec<Reg> = (0..scored).map(|_| f(&mut k)).collect();
    // the loaded keys: halves, or code bytes in 32-bit registers (declared only for the cache in use)
    let element_class = if e4m3 { RegClass::B32 } else { RegClass::B16 };
    let khalves: Vec<Reg> = (0..per_lane).map(|_| k.reg(element_class)).collect();
    let kscale = e4m3.then(|| f(&mut k));
    let (term, kval, send, keep, got, s, mr, my_prev, my_m, alpha, pr, ar, prr, pv, t1, t2) = (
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
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
    );
    let (sbits, gbits, it) = (r(&mut k), r(&mut k), r(&mut k));
    let round_scores: Vec<Reg> = (0..WIDE_GROUP).map(|_| f(&mut k)).collect();
    let vbatch = WIDE_GROUP / 2;
    let vhalves: Vec<Reg> = (0..vbatch * acc_lane)
        .map(|_| k.reg(element_class))
        .collect();
    let vscales: Vec<Reg> = if e4m3 {
        (0..vbatch).map(|_| f(&mut k)).collect()
    } else {
        Vec::new()
    };
    let vidx: Vec<Reg> = (0..vbatch).map(|_| r(&mut k)).collect();
    k.label("rounds")?;
    k.line(format!("setp.ge.u32 {more}, {gbase}, {len};"));
    k.line(format!("@{more} bra positions_done;"));
    // positions of the round inside the row: ceil((len - gbase) / 8), at most 32; one past them reads the last
    k.line(format!("sub.u32 {nvalid}, {len}, {gbase};"));
    k.line(format!("add.u32 {nvalid}, {nvalid}, 7;"));
    k.line(format!("shr.u32 {nvalid}, {nvalid}, 3;"));
    k.line(format!("min.u32 {nvalid}, {nvalid}, {WIDE_GROUP};"));
    k.line(format!("sub.u32 {jlast}, {nvalid}, 1;"));
    k.line(format!("mad.lo.u32 {jlast}, {jlast}, 8, {gbase};"));
    k.line(format!("mad.lo.u32 {tmp}, {buf}, {WARPS}, {wid};"));
    k.line(format!("mul.lo.u32 {tmp}, {tmp}, {};", WIDE_GROUP * 4));
    k.line(format!("cvt.u64.u32 {srow}, {tmp};"));
    k.line(format!("add.u64 {srow}, {srow}, {sbase};"));
    k.line(format!("add.u64 {irow}, {srow}, {idx_at};"));
    k.line(format!("add.u64 {srow}, {srow}, {scores_at};"));
    // this warp's positions: pool index (published), keys, partials
    for (u, ps) in partials.iter().enumerate() {
        // position t = part * scored + u
        k.line(format!("mad.lo.u32 {tmp}, {part}, {scored}, {u};"));
        k.line(format!("mad.lo.u32 {jt}, {tmp}, 8, {gbase};"));
        k.line(format!("min.u32 {jt}, {jt}, {jlast};"));
        k.line(format!("div.u32 {blk}, {jt}, {bp};"));
        k.line(format!("mul.lo.u32 {slot}, {blk}, {bp};"));
        k.line(format!("sub.u32 {slot}, {jt}, {slot};"));
        k.line(format!("add.u32 {blk}, {blk}, {table_row};"));
        k.line(format!("mad.wide.u32 {a}, {blk}, 4, {table};"));
        k.line(format!("ld.global.u32 {blk}, [{a}];"));
        k.line(format!("mad.lo.u32 {it}, {blk}, {kvh}, {kv_head};"));
        k.line(format!("mad.lo.u32 {it}, {it}, {bp}, {slot};"));
        k.line(format!("setp.eq.u32 {mine}, {lane}, 0;"));
        k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {irow};"));
        k.line(format!("@{mine} st.shared.u32 [{a}], {it};"));
        if let Some(kscale) = kscale {
            k.line(format!("mul.wide.u32 {b2}, {it}, {};", head_dim + 4));
            k.line(format!("add.u64 {a}, {b2}, {kp};"));
            k.line(format!("ld.global.f32 {kscale}, [{a}+{head_dim}];"));
            k.line(format!("add.u64 {b2}, {b2}, {lane_bytes};"));
            k.line(format!("add.u64 {b2}, {b2}, {kp};"));
            for (i, h) in khalves.iter().enumerate() {
                k.line(format!("ld.global.u8 {h}, [{b2}+{}];", i * 32));
            }
        } else {
            k.line(format!("mul.wide.u32 {b2}, {it}, {};", head_dim * 2));
            k.line(format!("add.u64 {b2}, {b2}, {lane_bytes};"));
            k.line(format!("add.u64 {b2}, {b2}, {kp};"));
            for (i, h) in khalves.iter().enumerate() {
                k.line(format!("ld.global.b16 {h}, [{b2}+{}];", i * 64));
            }
        }
        k.line(format!("mov.b32 {ps}, 0f00000000;"));
        for (qreg, h) in qv.iter().zip(&khalves) {
            if let Some(kscale) = kscale {
                super::kv_e4m3::emit_e4m3_decode_fast(&mut k, kval, *h);
                k.line(format!("mul.rn.f32 {kval}, {kval}, {kscale};"));
            } else {
                k.line(format!("cvt.f32.f16 {kval}, {h};"));
            }
            k.line(format!("mul.rn.f32 {term}, {qreg}, {kval};"));
            k.line(format!("add.rn.f32 {ps}, {ps}, {term};"));
        }
    }
    // the butterfly's lane tree by halving, then its last steps: lane l the score of position part * scored +
    // l / (32 / scored)
    let offsets = [16u32, 8, 4, 2, 1];
    let mut held = scored;
    for &offset in &offsets[..halvings] {
        let half = held / 2;
        k.line(format!("and.b32 {sbits}, {lane}, {offset};"));
        k.line(format!("setp.ne.u32 {upper}, {sbits}, 0;"));
        for t in 0..half {
            let (lo, hi) = (partials[t], partials[t + half]);
            k.line(format!("selp.f32 {send}, {lo}, {hi}, {upper};"));
            k.line(format!("selp.f32 {keep}, {hi}, {lo}, {upper};"));
            k.line(format!("mov.b32 {sbits}, {send};"));
            k.line(format!(
                "shfl.sync.bfly.b32 {gbits}, {sbits}, {offset}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("mov.b32 {got}, {gbits};"));
            k.line(format!("add.rn.f32 {lo}, {keep}, {got};"));
        }
        held = half;
    }
    butterfly_sum(
        &mut k,
        partials[0],
        (sbits, gbits, got),
        &offsets[halvings..],
    );
    k.line(format!("mul.rn.f32 {s}, {}, {scale};", partials[0]));
    k.line(format!(
        "and.b32 {tmp}, {lane}, {};",
        (1 << (5 - halvings)) - 1
    ));
    k.line(format!("setp.eq.u32 {mine}, {tmp}, 0;"));
    k.line(format!("shr.u32 {tmp}, {lane}, {};", 5 - halvings));
    k.line(format!("mad.lo.u32 {tmp}, {part}, {scored}, {tmp};"));
    k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {srow};"));
    k.line(format!("@{mine} st.shared.f32 [{a}], {s};"));
    k.line(format!("bar.sync {barrier}, {};", 32 * WIDE_SPLIT));
    // the running maximum through the round's positions in order; lane t keeps it before and after position t
    for (t, reg) in round_scores.iter().enumerate() {
        k.line(format!("ld.shared.f32 {reg}, [{srow}+{}];", 4 * t));
    }
    k.line(format!("mov.b32 {mr}, {m_run};"));
    k.line(format!("mov.b32 {my_prev}, {m_run};"));
    k.line(format!("mov.b32 {my_m}, {m_run};"));
    k.line(format!("mov.b32 {s}, {m_run};"));
    for (t, reg) in round_scores.iter().enumerate() {
        k.line(format!("setp.ge.u32 {more}, {nvalid}, {};", t + 1));
        k.line(format!("@!{more} bra maxima_done;"));
        k.line(format!("setp.eq.u32 {mine}, {lane}, {t};"));
        k.line(format!("selp.f32 {my_prev}, {mr}, {my_prev}, {mine};"));
        k.line(format!("selp.f32 {s}, {reg}, {s}, {mine};"));
        k.line(format!("max.f32 {mr}, {mr}, {reg};"));
        k.line(format!("selp.f32 {my_m}, {mr}, {my_m}, {mine};"));
    }
    k.label("maxima_done")?;
    k.line(format!("sub.rn.f32 {t1}, {my_prev}, {my_m};"));
    k.line(format!("sub.rn.f32 {t2}, {s}, {my_m};"));
    let e1 = emit_exp(&mut k, t1);
    k.line(format!("mov.b32 {alpha}, {e1};"));
    let e2 = emit_exp(&mut k, t2);
    k.line(format!("mov.b32 {pr}, {e2};"));
    // the sum and this warp's accumulators, one position after another
    for batch in 0..WIDE_GROUP / vbatch {
        for (u, vi) in vidx.iter().enumerate() {
            let t = batch * vbatch + u;
            k.line(format!("ld.shared.u32 {vi}, [{irow}+{}];", 4 * t));
        }
        for (u, vi) in vidx.iter().enumerate() {
            if e4m3 {
                k.line(format!("mul.wide.u32 {b2}, {vi}, {};", head_dim + 4));
                k.line(format!("add.u64 {a}, {b2}, {vp};"));
                k.line(format!("ld.global.f32 {}, [{a}+{head_dim}];", vscales[u]));
                k.line(format!("add.u64 {b2}, {b2}, {elem_bytes};"));
                k.line(format!("add.u64 {b2}, {b2}, {vp};"));
                for (i, h) in vhalves[u * acc_lane..(u + 1) * acc_lane].iter().enumerate() {
                    k.line(format!("ld.global.u8 {h}, [{b2}+{}];", i * 32));
                }
            } else {
                k.line(format!("mul.wide.u32 {b2}, {vi}, {};", head_dim * 2));
                k.line(format!("add.u64 {b2}, {b2}, {elem_bytes};"));
                k.line(format!("add.u64 {b2}, {b2}, {vp};"));
                for (i, h) in vhalves[u * acc_lane..(u + 1) * acc_lane].iter().enumerate() {
                    k.line(format!("ld.global.b16 {h}, [{b2}+{}];", i * 64));
                }
            }
        }
        for u in 0..vbatch {
            let t = batch * vbatch + u;
            k.line(format!("setp.ge.u32 {more}, {nvalid}, {};", t + 1));
            k.line(format!("@!{more} bra applied;"));
            k.line(format!("mov.b32 {sbits}, {alpha};"));
            k.line(format!(
                "shfl.sync.idx.b32 {gbits}, {sbits}, {t}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("mov.b32 {ar}, {gbits};"));
            k.line(format!("mov.b32 {sbits}, {pr};"));
            k.line(format!(
                "shfl.sync.idx.b32 {gbits}, {sbits}, {t}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("mov.b32 {prr}, {gbits};"));
            k.line(format!("mul.rn.f32 {l_run}, {l_run}, {ar};"));
            k.line(format!("add.rn.f32 {l_run}, {l_run}, {prr};"));
            for (accum, h) in acc.iter().zip(&vhalves[u * acc_lane..(u + 1) * acc_lane]) {
                if e4m3 {
                    super::kv_e4m3::emit_e4m3_decode_fast(&mut k, kval, *h);
                    k.line(format!("mul.rn.f32 {kval}, {kval}, {};", vscales[u]));
                } else {
                    k.line(format!("cvt.f32.f16 {kval}, {h};"));
                }
                k.line(format!("mul.rn.f32 {accum}, {accum}, {ar};"));
                k.line(format!("mul.rn.f32 {pv}, {prr}, {kval};"));
                k.line(format!("add.rn.f32 {accum}, {accum}, {pv};"));
            }
        }
    }
    k.label("applied")?;
    k.line(format!("mov.b32 {m_run}, {mr};"));
    k.line(format!("xor.b32 {buf}, {buf}, 1;"));
    k.line(format!("add.u32 {gbase}, {gbase}, {};", 8 * WIDE_GROUP));
    k.line("bra rounds;");
    k.label("positions_done")?;

    // Publish each stream's state, then combine in ascending warp order (the decode kernel's combine).
    k.line(format!("mad.lo.u32 {tmp}, {wid}, {head_dim}, {elem};"));
    k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {sbase};"));
    for (i, accum) in acc.iter().enumerate() {
        k.line(format!("st.shared.f32 [{a}+{}], {accum};", i * 128));
    }
    let leader = p(&mut k);
    // the stream's first warp's first lane
    k.line(format!("mul.lo.u32 {tmp}, {wid}, 32;"));
    k.line(format!("setp.eq.u32 {leader}, {tid}, {tmp};"));
    k.line(format!("mad.wide.u32 {a}, {wid}, 4, {sbase};"));
    k.line(format!(
        "@{leader} st.shared.f32 [{a}+{state_bytes}], {m_run};"
    ));
    k.line(format!(
        "@{leader} st.shared.f32 [{a}+{}], {l_run};",
        state_bytes + WARPS as u32 * 4
    ));
    k.line("bar.sync 0;");
    let idle = p(&mut k);
    k.line(format!("setp.ge.u32 {idle}, {tid}, {head_dim};"));
    k.line(format!("@{idle} ret;"));
    let states: Vec<[Reg; 3]> = (0..WARPS)
        .map(|_| [f(&mut k), f(&mut k), f(&mut k)])
        .collect();
    k.line(format!("mad.wide.u32 {a}, {tid}, 4, {sbase};"));
    for (w, [mw, lw, aw]) in states.iter().enumerate() {
        k.line(format!(
            "ld.shared.f32 {mw}, [{sbase}+{}];",
            state_bytes as usize + 4 * w
        ));
        k.line(format!(
            "ld.shared.f32 {lw}, [{sbase}+{}];",
            state_bytes as usize + 4 * WARPS + 4 * w
        ));
        k.line(format!(
            "ld.shared.f32 {aw}, [{a}+{}];",
            w as u32 * head_dim * 4
        ));
    }
    let o_tot = emit_combine(&mut k, &states);
    k.line(format!("mad.lo.u32 {idx}, {row}, {qh}, {head};"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, {head_dim}, {tid};"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 4, {out};"));
    k.line(format!("st.global.f32 [{a}], {o_tot};"));
    k.line("ret;");
    k.finish()
}

/// Emits the decode kernel's combine of the eight states `[maximum, sum, accumulator]` of one element, in
/// ascending order, returning the register of the output.
fn emit_combine(k: &mut KernelBuilder, states: &[[Reg; 3]]) -> Reg {
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (mx, wgt, l_tot, o_tot, tmp) = (f(k), f(k), f(k), f(k), f(k));
    k.line(format!("mov.b32 {mx}, {};", states[0][0]));
    for [mw, _, _] in &states[1..] {
        k.line(format!("max.f32 {mx}, {mx}, {mw};"));
    }
    k.line(format!("mov.b32 {l_tot}, 0f00000000;"));
    k.line(format!("mov.b32 {o_tot}, 0f00000000;"));
    for [mw, lw, aw] in states {
        k.line(format!("sub.rn.f32 {tmp}, {mw}, {mx};"));
        let e = emit_exp(k, tmp);
        k.line(format!("mov.b32 {wgt}, {e};"));
        k.line(format!("mul.rn.f32 {tmp}, {lw}, {wgt};"));
        k.line(format!("add.rn.f32 {l_tot}, {l_tot}, {tmp};"));
        k.line(format!("mul.rn.f32 {tmp}, {aw}, {wgt};"));
        k.line(format!("add.rn.f32 {o_tot}, {o_tot}, {tmp};"));
    }
    k.line(format!("div.rn.f32 {o_tot}, {o_tot}, {l_tot};"));
    o_tot
}
/// The launch of `decode_attention_wide_f16` for `m` rows of `q_heads` heads.
#[must_use]
pub fn wide_attention_launch_config(m: u32, q_heads: u32) -> Option<LaunchConfig> {
    (m > 0 && q_heads > 0 && m <= 65_535).then_some(LaunchConfig {
        grid: [q_heads, m, 1],
        block: [(32 * WARPS * WIDE_SPLIT) as u32, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The query rows a block of `prompt_attention_f16` takes for heads of `head_dim`: eight, so a pass's 32 scores
/// fill a warp (each key and value read serves eight rows); the warps' states are published a few rows at a time
/// ([`prompt_publish_rows`]) so they fit the static shared memory.
#[must_use]
pub const fn prompt_tile_rows(head_dim: u32) -> u32 {
    let _ = head_dim;
    8
}

/// Bytes of `prompt_attention_f16`'s static shared memory besides the warps' areas: the query tile, each warp's
/// `(alpha, p)` and the warps' maxima and sums.
const fn prompt_fixed_shared(head_dim: u32) -> u32 {
    let rows = prompt_tile_rows(head_dim);
    rows * head_dim * 4 + WARPS as u32 * rows * PROMPT_PASS as u32 * 8 + 2 * WARPS as u32 * rows * 4
}

/// The rows of the tile whose warp states `prompt_attention_f16` publishes and combines at a time: the most (a
/// divisor of the tile) whose areas fit the 48 KB of static shared memory beside the fixed parts.
const fn prompt_publish_rows(head_dim: u32) -> u32 {
    let rows = prompt_tile_rows(head_dim);
    let partials = 32 * (rows * PROMPT_PASS as u32 + 4) * 4;
    let mut publish = rows;
    while publish > 1 {
        let area = if publish * head_dim * 4 > partials {
            publish * head_dim * 4
        } else {
            partials
        };
        if WARPS as u32 * area + prompt_fixed_shared(head_dim) <= 48 * 1024 {
            break;
        }
        publish /= 2;
    }
    publish
}

/// Positions of its stream a warp of `prompt_attention_f16` takes a pass (`j, j + 8, j + 16, j + 24`).
const PROMPT_PASS: usize = 4;

/// Emits `count` `f32` or `b16` values starting at `base + offset` bytes: chunks of four (`ld/st .v4`), two and
/// one, as the alignment of a per-lane run of `count` values allows.
fn vector_chunks(count: usize) -> Vec<(usize, usize)> {
    let width = if count.is_multiple_of(4) {
        4
    } else if count.is_multiple_of(2) {
        2
    } else {
        1
    };
    (0..count / width).map(|c| (c * width, width)).collect()
}

/// Builds `prompt_attention_f16` for heads of `head_dim` (a multiple of 32, at most 256): the attention of a
/// prompt pass, whose rows are grouped by seat, `per_seat` consecutive positions each. A block takes one query
/// head and a tile of [`prompt_tile_rows`] rows of one seat; warp `w` of eight takes the positions `w, w + 8, ...`
/// (the decode kernel's streams), four of them a pass, reading their keys and values once for all the tile's rows.
/// Every row's output is the bits of `decode_attention_f16` at eight streams (the order of
/// [`decode_attention_reference`]):
///
/// - a lane `l` computes the lane partial of every (row, position) of the pass, `0 + q[l] k[l] + q[l + 32] k[l +
///   32] + ...` (started at the first product: the `0 +` changes only a zero's sign, which no output keeps; the
///   query rows from shared memory, the next row's read while a row is computed, a lane's elements in vectors that
///   adjacent lanes read without a bank conflict), and writes them to the warp's area; lane `x`
///   then reads the 32 partials of score `x` (row `x / 4`, the pass's position `x % 4`) and sums them over the
///   butterfly's tree (`(p0 + p16) + (p8 + p24)`, ...), which is the decode kernel's sum, then scales it;
/// - the lanes of a row run its running maximum through the pass's scores in order (each lane through those
///   before its own), so each lane has its position's `max`, the two `exp` and writes `(alpha, p)`, or `(1, -1)`
///   for a position past the row's length;
/// - every lane then applies the (row, position) updates in order to its `head_dim / 32` adjacent value
///   accumulators, and the lanes of each row to its sum: `l = l alpha + p`, `acc = acc alpha + p v`; a pass in which
///   every row's maximum stays (every `alpha` exactly 1, `exp` of an exact zero) leaves out the products by `alpha`,
///   which would return their operand bit for bit;
///
/// and the eight states are combined in ascending warp order, as the decode kernel's. The keys and values of the
/// next pass are loaded during this one into 32-bit registers (the values as words of two halves) and converted
/// when used.
///
/// Parameters `q, k_pool, v_pool, table, lens, out, q_heads, kv_heads, block_positions, max_blocks, scale,
/// per_seat`: as [`decode_attention_f16`] (`block_positions` a power of two, at least 16: a warp's positions `j` and
/// `j + 8` share a pool block), every row of a seat reading the seat's table row (that of its first row). Launch:
/// [`prompt_attention_launch_config`].
///
/// # Errors
/// [`EmitError::BadOperand`] for an unsupported head width, or a builder error.
pub fn prompt_attention_f16(target: Target, head_dim: u32) -> Result<PtxKernel, EmitError> {
    prompt_attention_in(target, head_dim, KvFormat::F16)
}

/// Builds `prompt_attention_e4m3_d{head_dim}`: [`prompt_attention_f16`] over an E4M3 cache ([`super::kv_e4m3`], rows of
/// `head_dim + 4` bytes: the codes, then the `f32` scale): the same tiles, passes and summation order, each key and
/// value element read as its code's value times its position's scale. The parameters are the f16 kernel's.
///
/// # Errors
/// [`EmitError::BadOperand`] for an unsupported head width, or a builder error.
pub fn prompt_attention_e4m3(target: Target, head_dim: u32) -> Result<PtxKernel, EmitError> {
    prompt_attention_in(target, head_dim, KvFormat::E4m3)
}

#[allow(clippy::too_many_lines)]
fn prompt_attention_in(
    target: Target,
    head_dim: u32,
    format: KvFormat,
) -> Result<PtxKernel, EmitError> {
    let e4m3 = format == KvFormat::E4m3;
    if head_dim == 0 || !head_dim.is_multiple_of(32) || head_dim > 256 {
        return Err(EmitError::BadOperand(
            "head_dim must be a multiple of 32 up to 256",
        ));
    }
    let rows = prompt_tile_rows(head_dim) as usize;
    let publish = prompt_publish_rows(head_dim) as usize;
    let per_lane = (head_dim / 32) as usize;
    let pass = PROMPT_PASS;
    let scores = rows * pass;
    let q_shift = pass.trailing_zeros();
    // shared memory: each warp's area (partials [lane][score], stride scores + 4 floats so neither the row
    // writes nor the column reads conflict; after the positions the warp's state [row][head_dim] of `publish`
    // rows at a time), the query tile, each warp's (alpha, p) and the warps' maxima and sums
    let area = (publish * head_dim as usize).max(32 * (scores + 4)) as u32 * 4;
    let stride = (scores + 4) as u32 * 4;
    let q_off = WARPS as u32 * area;
    let ap_off = q_off + rows as u32 * head_dim * 4;
    let m_off = ap_off + WARPS as u32 * scores as u32 * 8;
    let l_off = m_off + WARPS as u32 * rows as u32 * 4;
    let mut k = KernelBuilder::new(
        target,
        &match format {
            KvFormat::F16 => format!("prompt_attention_f16_d{head_dim}"),
            KvFormat::E4m3 => format!("prompt_attention_e4m3_d{head_dim}"),
        },
    )?;
    k.exact_block([256, 1, 1])?;
    k.shared(l_off + WARPS as u32 * rows as u32 * 4, 0);
    for name in ["q", "k_pool", "v_pool", "table", "lens", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["q_heads", "kv_heads", "block_positions", "max_blocks"] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("scale", ArgKind::F32)?;
    k.param("per_seat", ArgKind::U32)?;
    let (q, kp, vp, table, lens, out) = (
        k.ld_param("q")?,
        k.ld_param("k_pool")?,
        k.ld_param("v_pool")?,
        k.ld_param("table")?,
        k.ld_param("lens")?,
        k.ld_param("out")?,
    );
    let (qh, kvh, bp, mb) = (
        k.ld_param("q_heads")?,
        k.ld_param("kv_heads")?,
        k.ld_param("block_positions")?,
        k.ld_param("max_blocks")?,
    );
    let scale = k.ld_param("scale")?;
    let per_seat = k.ld_param("per_seat")?;
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let rd = |b: &mut KernelBuilder| b.reg(RegClass::B64);
    let p = |b: &mut KernelBuilder| b.reg(RegClass::Pred);
    let f = |b: &mut KernelBuilder| b.reg(RegClass::F32);
    let (tid, lane, wid, head, group, kv_head, tiles, seat, within, row0, count, tmp) = (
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
    let (a, b2) = (rd(&mut k), rd(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("mov.u32 {head}, %ctaid.x;"));
    k.line(format!("div.u32 {group}, {qh}, {kvh};"));
    k.line(format!("div.u32 {kv_head}, {head}, {group};"));
    // the tile: seat = y / tiles, its rows row0 .. row0 + count
    k.line(format!("add.u32 {tiles}, {per_seat}, {};", rows - 1));
    k.line(format!("div.u32 {tiles}, {tiles}, {rows};"));
    k.line(format!("mov.u32 {tmp}, %ctaid.y;"));
    k.line(format!("div.u32 {seat}, {tmp}, {tiles};"));
    k.line(format!("mul.lo.u32 {within}, {seat}, {tiles};"));
    k.line(format!("sub.u32 {within}, {tmp}, {within};"));
    k.line(format!("mul.lo.u32 {within}, {within}, {rows};"));
    k.line(format!("mad.lo.u32 {row0}, {seat}, {per_seat}, {within};"));
    k.line(format!("sub.u32 {count}, {per_seat}, {within};"));
    k.line(format!("min.u32 {count}, {count}, {rows};"));
    let sbase = r(&mut k);
    k.line(format!("mov.u32 {sbase}, smem;"));
    // each row's length (zero past the tile's rows): the longest bounds the positions, the shortest of the
    // tile's rows says which passes need no length checks; the lane's own row (lane / 4) and its length
    let (lmax, lmin, my_row, my_q, my_len) =
        (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (active, is_mine) = (p(&mut k), p(&mut k));
    let (row, idx, lr) = (r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("mov.u32 {lmax}, 0;"));
    k.line(format!("mov.u32 {lmin}, 0xffffffff;"));
    k.line(format!("mov.u32 {my_len}, 0;"));
    k.line(format!("shr.u32 {my_row}, {lane}, {q_shift};"));
    k.line(format!("and.b32 {my_q}, {lane}, {};", pass - 1));
    for t in 0..rows {
        k.line(format!("setp.lt.u32 {active}, {t}, {count};"));
        k.line(format!("add.u32 {row}, {row0}, {t};"));
        k.line(format!("selp.b32 {row}, {row}, {row0}, {active};"));
        k.line(format!("mad.wide.u32 {a}, {row}, 4, {lens};"));
        k.line(format!("ld.global.u32 {lr}, [{a}];"));
        k.line(format!("selp.b32 {lr}, {lr}, 0, {active};"));
        k.line(format!("max.u32 {lmax}, {lmax}, {lr};"));
        k.line(format!("selp.b32 {tmp}, {lr}, 0xffffffff, {active};"));
        k.line(format!("min.u32 {lmin}, {lmin}, {tmp};"));
        k.line(format!("setp.eq.u32 {is_mine}, {my_row}, {t};"));
        k.line(format!("selp.b32 {my_len}, {lr}, {my_len}, {is_mine};"));
    }
    // the query tile, element i of lane l of a row being q[row][head][l + 32 i] (a row past the tile's reads its
    // first)
    let q_vec = vector_chunks(per_lane)[0].1;
    let (e, rr, d, qv) = (r(&mut k), r(&mut k), r(&mut k), f(&mut k));
    let qskip = p(&mut k);
    let qa = r(&mut k);
    for c in 0..(rows * head_dim as usize).div_ceil(256) {
        k.line(format!("add.u32 {e}, {tid}, {};", 256 * c));
        k.line(format!(
            "setp.ge.u32 {qskip}, {e}, {};",
            rows * head_dim as usize
        ));
        k.line(format!("@{qskip} bra q_loaded_{c};"));
        k.line(format!("div.u32 {rr}, {e}, {head_dim};"));
        k.line(format!("mul.lo.u32 {d}, {rr}, {head_dim};"));
        k.line(format!("sub.u32 {d}, {e}, {d};"));
        k.line(format!("setp.lt.u32 {active}, {rr}, {count};"));
        k.line(format!("add.u32 {row}, {row0}, {rr};"));
        k.line(format!("selp.b32 {row}, {row}, {row0}, {active};"));
        k.line(format!("mad.lo.u32 {idx}, {row}, {qh}, {head};"));
        k.line(format!("mad.lo.u32 {idx}, {idx}, {head_dim}, {d};"));
        k.line(format!("mad.wide.u32 {a}, {idx}, 4, {q};"));
        k.line(format!("ld.global.f32 {qv}, [{a}];"));
        // a lane's elements i = d / 32 in vectors of q_vec: [row][vector][lane][element], so the eight lanes of a
        // wavefront read adjacent vectors (no bank conflict); (rr * head_dim + (i - i % q_vec) * 32 + (d % 32) *
        // q_vec + i % q_vec) * 4
        k.line(format!("and.b32 {tmp}, {d}, 31;"));
        k.line(format!("shr.u32 {d}, {d}, 5;"));
        k.line(format!("and.b32 {qa}, {d}, {};", q_vec - 1));
        k.line(format!("sub.u32 {d}, {d}, {qa};"));
        k.line(format!("shl.b32 {d}, {d}, 5;"));
        k.line(format!("add.u32 {d}, {d}, {qa};"));
        k.line(format!("mad.lo.u32 {d}, {tmp}, {q_vec}, {d};"));
        k.line(format!("mad.lo.u32 {d}, {rr}, {head_dim}, {d};"));
        k.line(format!("shl.b32 {d}, {d}, 2;"));
        k.line(format!("add.u32 {qa}, {d}, {sbase};"));
        k.line(format!("st.shared.f32 [{qa}+{q_off}], {qv};"));
        k.label(&format!("q_loaded_{c}"))?;
    }
    k.line("bar.sync 0;");

    // the warp's areas: partials (lane writes its row, lane x reads its column), (alpha, p), its query reads
    let (w_area, t_write, t_read, ap_write, ap_base, q_read) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    k.line(format!("mad.lo.u32 {w_area}, {wid}, {area}, {sbase};"));
    k.line(format!("mad.lo.u32 {t_write}, {lane}, {stride}, {w_area};"));
    // lanes past the scores (four rows of heads wider than 128) read a score's column and write nothing
    k.line(format!("and.b32 {tmp}, {lane}, {};", scores - 1));
    k.line(format!("mad.lo.u32 {t_read}, {tmp}, 4, {w_area};"));
    k.line(format!(
        "mad.lo.u32 {ap_base}, {wid}, {}, {sbase};",
        scores * 8
    ));
    k.line(format!("add.u32 {ap_base}, {ap_base}, {ap_off};"));
    k.line(format!("mad.lo.u32 {ap_write}, {lane}, 8, {ap_base};"));
    let ap_mine = r(&mut k);
    k.line(format!(
        "mad.lo.u32 {ap_mine}, {my_row}, {}, {ap_base};",
        pass * 8
    ));
    k.line(format!(
        "mad.lo.u32 {q_read}, {lane}, {}, {sbase};",
        q_vec * 4
    ));
    k.line(format!("add.u32 {q_read}, {q_read}, {q_off};"));
    let writer = p(&mut k);
    k.line(format!("setp.lt.u32 {writer}, {lane}, {scores};"));

    let acc: Vec<Vec<Reg>> = (0..rows)
        .map(|_| (0..per_lane).map(|_| f(&mut k)).collect())
        .collect();
    // the running sum of the lane's own row (lane / pass), which the row's lanes keep alike
    let l_mine = f(&mut k);
    for reg in acc.iter().flatten().chain([&l_mine]) {
        k.line(format!("mov.b32 {reg}, 0f00000000;"));
    }
    let m_run = f(&mut k);
    k.line(format!("mov.b32 {m_run}, 0fFF800000;"));
    let table_row = r(&mut k);
    k.line(format!("mul.lo.u32 {table_row}, {row0}, {mb};"));
    let (bp_shift, bp_mask) = (r(&mut k), r(&mut k));
    k.line(format!("bfind.u32 {bp_shift}, {bp};"));
    k.line(format!("sub.u32 {bp_mask}, {bp}, 1;"));
    // bytes of an element: two for half precision, one for an E4M3 code
    let width = if e4m3 { 1 } else { 2 };
    let lane_k = rd(&mut k);
    k.line(format!("mul.wide.u32 {lane_k}, {lane}, {width};"));
    let lane_v = rd(&mut k);
    k.line(format!(
        "mul.wide.u32 {lane_v}, {lane}, {};",
        per_lane * width
    ));
    // a half-precision lane's adjacent values as 32-bit words (two halves each) when its run of them is word aligned
    // (an even count), else as one half a register
    let v_words = !e4m3 && per_lane.is_multiple_of(2);
    let v_regs = if v_words { per_lane / 2 } else { per_lane };
    let v_chunks = if v_words {
        // a lane's run starts at lane * per_lane * 2 bytes: vectors only as wide as that alignment allows
        let width = if per_lane.is_multiple_of(8) {
            4
        } else if per_lane.is_multiple_of(4) {
            2
        } else {
            1
        };
        (0..v_regs / width).map(|c| (c * width, width)).collect()
    } else {
        vector_chunks(per_lane)
    };
    // the raw halves (or code bytes) of the next pass's positions in 32-bit registers, which nothing reads before the
    // next pass converts them (keys: dims lane + 32 i, one a register; values: the lane's adjacent dims, two halves a
    // word), and for an E4M3 cache their positions' scales
    let next_k: Vec<Vec<Reg>> = (0..pass)
        .map(|_| (0..per_lane).map(|_| k.reg(RegClass::B32)).collect())
        .collect();
    let next_v: Vec<Vec<Reg>> = (0..pass)
        .map(|_| (0..v_regs).map(|_| k.reg(RegClass::B32)).collect())
        .collect();
    let next_scales: Option<Vec<(Reg, Reg)>> =
        e4m3.then(|| (0..pass).map(|_| (f(&mut k), f(&mut k))).collect());
    let (jc, blk, slot, lm1) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (kaddr, vaddr, kl, vl) = (rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k));
    // a half-precision cache's value rows of the next pass's two pairs: their loads are queued later in the pass
    // than the keys' (after this pass's values are converted, beside the scores' serial steps)
    let v_pairs = [rd(&mut k), rd(&mut k)];
    let clamp = p(&mut k);
    // queues the loads of positions j0 + 8 qi. They come in pairs (j0 + 16 h, j0 + 16 h + 8) of one pool block: a
    // warp's positions are its index modulo 16 and a block holds at least 16, so the pair's second is eight rows on
    // in its first's block; a pair whose first is past the last position reloads the first pair (in bounds, never
    // used), and a second past it reads its block's row (written or not, in the pool, never used).
    let row_stride = if e4m3 { head_dim + 4 } else { 2 * head_dim } as usize;
    let load = |k: &mut KernelBuilder, j0: Reg| {
        for qi in 0..pass {
            let second = qi % 2 == 1;
            if !second {
                k.line(format!("add.u32 {jc}, {j0}, {};", WARPS * qi));
                if qi > 0 {
                    k.line(format!("setp.gt.u32 {clamp}, {jc}, {lm1};"));
                    k.line(format!("selp.b32 {jc}, {j0}, {jc}, {clamp};"));
                }
                k.line(format!("shr.u32 {blk}, {jc}, {bp_shift};"));
                k.line(format!("and.b32 {slot}, {jc}, {bp_mask};"));
                k.line(format!("add.u32 {blk}, {blk}, {table_row};"));
                k.line(format!("mad.wide.u32 {a}, {blk}, 4, {table};"));
                k.line(format!("ld.global.u32 {blk}, [{a}];"));
                k.line(format!("mad.lo.u32 {idx}, {blk}, {kvh}, {kv_head};"));
                k.line(format!("mad.lo.u32 {idx}, {idx}, {bp}, {slot};"));
            }
            // the byte offset of the pair's second position from its first
            let on = if second { WARPS * row_stride } else { 0 };
            if let Some(scales) = &next_scales {
                // the row (codes, then the scale at + head_dim); a lane reads its elements from its own offset
                if !second {
                    k.line(format!("mul.wide.u32 {b2}, {idx}, {};", head_dim + 4));
                    k.line(format!("add.u64 {kaddr}, {b2}, {kp};"));
                    k.line(format!("add.u64 {vaddr}, {b2}, {vp};"));
                }
                k.line(format!(
                    "ld.global.f32 {}, [{kaddr}+{}];",
                    scales[qi].0,
                    on + head_dim as usize
                ));
                k.line(format!(
                    "ld.global.f32 {}, [{vaddr}+{}];",
                    scales[qi].1,
                    on + head_dim as usize
                ));
                k.line(format!("add.u64 {kl}, {kaddr}, {lane_k};"));
                k.line(format!("add.u64 {vl}, {vaddr}, {lane_v};"));
                for (i, hk) in next_k[qi].iter().enumerate() {
                    k.line(format!("ld.global.u8 {hk}, [{kl}+{}];", on + i * 32));
                }
                for (t, hv) in next_v[qi].iter().enumerate() {
                    k.line(format!("ld.global.u8 {hv}, [{vl}+{}];", on + t));
                }
                continue;
            }
            if !second {
                k.line(format!("mul.wide.u32 {b2}, {idx}, {head_dim};"));
                k.line(format!("shl.b64 {b2}, {b2}, 1;"));
                k.line(format!("add.u64 {kaddr}, {b2}, {kp};"));
                k.line(format!("add.u64 {kaddr}, {kaddr}, {lane_k};"));
                k.line(format!("add.u64 {}, {b2}, {vp};", v_pairs[qi / 2]));
                k.line(format!(
                    "add.u64 {}, {}, {lane_v};",
                    v_pairs[qi / 2],
                    v_pairs[qi / 2]
                ));
            }
            for (i, hk) in next_k[qi].iter().enumerate() {
                k.line(format!("ld.global.u16 {hk}, [{kaddr}+{}];", on + i * 64));
            }
        }
    };
    // queues a half-precision cache's value loads of the positions `load` addressed
    let load_values = |k: &mut KernelBuilder| {
        for qi in 0..pass {
            let on = if qi % 2 == 1 { WARPS * row_stride } else { 0 };
            let vaddr = v_pairs[qi / 2];
            // bytes of a value register: a word of two halves, or one half
            let unit = if v_words { 4 } else { 2 };
            let ty = if v_words { "b32" } else { "u16" };
            for &(at, width) in &v_chunks {
                let hv = &next_v[qi][at..at + width];
                match width {
                    4 => k.line(format!(
                        "ld.global.v4.{ty} {{{}, {}, {}, {}}}, [{vaddr}+{}];",
                        hv[0],
                        hv[1],
                        hv[2],
                        hv[3],
                        on + at * unit
                    )),
                    2 => k.line(format!(
                        "ld.global.v2.{ty} {{{}, {}}}, [{vaddr}+{}];",
                        hv[0],
                        hv[1],
                        on + at * unit
                    )),
                    _ => k.line(format!(
                        "ld.global.{ty} {}, [{vaddr}+{}];",
                        hv[0],
                        on + at * unit
                    )),
                };
            }
        }
    };
    let (j, jn) = (r(&mut k), r(&mut k));
    let (more, live) = (p(&mut k), p(&mut k));
    k.line(format!("sub.u32 {lm1}, {lmax}, 1;"));
    k.line(format!("mov.u32 {j}, {wid};"));
    k.line(format!("setp.ge.u32 {more}, {j}, {lmax};"));
    k.line(format!("@{more} bra positions_done;"));
    load(&mut k, j);
    if !e4m3 {
        load_values(&mut k);
    }
    let keys: Vec<Vec<Reg>> = (0..pass)
        .map(|_| (0..per_lane).map(|_| f(&mut k)).collect())
        .collect();
    let values: Vec<Vec<Reg>> = (0..pass)
        .map(|_| (0..per_lane).map(|_| f(&mut k)).collect())
        .collect();
    // two query rows: the next row's elements are read from shared memory while this row's partials are computed
    let qrows: [Vec<Reg>; 2] = [
        (0..per_lane).map(|_| f(&mut k)).collect(),
        (0..per_lane).map(|_| f(&mut k)).collect(),
    ];
    let part: Vec<Reg> = (0..pass).map(|_| f(&mut k)).collect();
    let terms: Vec<Reg> = (0..pass).map(|_| f(&mut k)).collect();
    let (s, sbits, gbits, m_prev, m_new, t1, t2, alpha, pr, sv, pv) = (
        f(&mut k),
        r(&mut k),
        r(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
    );
    let tree: Vec<Reg> = (0..32).map(|_| f(&mut k)).collect();
    let (before, valid, past) = (p(&mut k), p(&mut k), p(&mut k));
    let (src_lane, jq) = (r(&mut k), r(&mut k));
    let (ar, prr, ar_next, pr_next) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k));
    k.label("positions")?;
    if let Some(scales) = &next_scales {
        for (qi, (ks, vs)) in scales.iter().enumerate() {
            for (regs, codes, scale) in
                [(&keys[qi], &next_k[qi], ks), (&values[qi], &next_v[qi], vs)]
            {
                for (reg, code) in regs.iter().zip(codes) {
                    super::kv_e4m3::emit_e4m3_decode_fast(&mut k, *reg, *code);
                    k.line(format!("mul.rn.f32 {reg}, {reg}, {scale};"));
                }
            }
        }
    } else {
        // a register's low half (a key, or a value loaded alone), or a word's two halves
        let (lo, hi) = (k.reg(RegClass::B16), k.reg(RegClass::B16));
        for (kr, hk) in keys.iter().flatten().zip(next_k.iter().flatten()) {
            k.line(format!("mov.b32 {{{lo}, {hi}}}, {hk};"));
            k.line(format!("cvt.f32.f16 {kr}, {lo};"));
        }
    }
    // the next pass's loads (this pass's again past the end: in bounds, never used)
    k.line(format!("add.u32 {jn}, {j}, {};", WARPS * pass));
    k.line(format!("setp.lt.u32 {live}, {jn}, {lmax};"));
    k.line(format!("selp.b32 {jn}, {jn}, {j}, {live};"));
    load(&mut k, jn);
    // the lane partials of every (row, position), as the decode kernel's, into the lane's row of the area; a row's
    // query elements are read while the row before it is computed
    let load_q = |k: &mut KernelBuilder, t: usize| {
        let qa = t * head_dim as usize * 4;
        for &(at, width) in &vector_chunks(per_lane) {
            let regs = &qrows[t % 2][at..at + width];
            let list = regs
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let ty = match width {
                4 => ".v4",
                2 => ".v2",
                _ => "",
            };
            let dst = if width == 1 {
                list
            } else {
                format!("{{{list}}}")
            };
            k.line(format!(
                "ld.shared{ty}.f32 {dst}, [{q_read}+{}];",
                qa + at * 32 * 4
            ));
        }
    };
    load_q(&mut k, 0);
    for t in 0..rows {
        if t + 1 < rows {
            load_q(&mut k, t + 1);
        }
        let qrow = &qrows[t % 2];
        // the decode kernel's lane partial starts at `0 + q[l] k[l]`, which is the product itself but for a product
        // of -0 (then +0): a sign of zero no output keeps (a score of either zero gives every maximum, difference and
        // `exp` the same value and `exp` of either zero is exactly 1), so the partial starts at the product
        // (the pass's positions side by side, each its own chain)
        for (i, qreg) in qrow.iter().enumerate() {
            for ((sr, kq), term) in part.iter().zip(&keys).zip(&terms) {
                if i == 0 {
                    k.line(format!("mul.rn.f32 {sr}, {qreg}, {};", kq[i]));
                } else {
                    k.line(format!("mul.rn.f32 {term}, {qreg}, {};", kq[i]));
                    k.line(format!("add.rn.f32 {sr}, {sr}, {term};"));
                }
            }
        }
        k.line(format!(
            "st.shared.v4.f32 [{t_write}+{}], {{{}, {}, {}, {}}};",
            t * pass * 4,
            part[0],
            part[1],
            part[2],
            part[3]
        ));
    }
    k.line("bar.warp.sync 0xffffffff;");
    // lane x: the 32 partials of score x summed over the butterfly's tree, scaled
    for (l, reg) in tree.iter().enumerate() {
        k.line(format!(
            "ld.shared.f32 {reg}, [{t_read}+{}];",
            l as u32 * stride
        ));
    }
    for half in [16usize, 8, 4, 2, 1] {
        for i in 0..half {
            k.line(format!(
                "add.rn.f32 {}, {}, {};",
                tree[i],
                tree[i],
                tree[i + half]
            ));
        }
    }
    k.line(format!("mul.rn.f32 {s}, {}, {scale};", tree[0]));
    // the row's running maximum through the pass's scores before the lane's own, then the lane's update
    k.line(format!("mov.f32 {m_prev}, {m_run};"));
    let mut svs = Vec::new();
    for qi in 0..pass {
        let got = f(&mut k);
        k.line(format!("mad.lo.u32 {src_lane}, {my_row}, {pass}, {qi};"));
        k.line(format!("mov.b32 {sbits}, {s};"));
        k.line(format!(
            "shfl.sync.idx.b32 {gbits}, {sbits}, {src_lane}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {got}, {gbits};"));
        k.line(format!("setp.lt.u32 {before}, {qi}, {my_q};"));
        k.line(format!("max.f32 {sv}, {m_prev}, {got};"));
        k.line(format!("selp.f32 {m_prev}, {sv}, {m_prev}, {before};"));
        svs.push(got);
    }
    k.line(format!("max.f32 {m_new}, {m_prev}, {s};"));
    k.line(format!("sub.rn.f32 {t1}, {m_prev}, {m_new};"));
    k.line(format!("sub.rn.f32 {t2}, {s}, {m_new};"));
    let e1 = emit_exp(&mut k, t1);
    k.line(format!("mov.b32 {alpha}, {e1};"));
    let e2 = emit_exp(&mut k, t2);
    k.line(format!("mov.b32 {pr}, {e2};"));
    k.line(format!("mad.lo.u32 {jq}, {my_q}, {WARPS}, {j};"));
    k.line(format!("setp.lt.u32 {valid}, {jq}, {my_len};"));
    k.line(format!("selp.f32 {alpha}, {alpha}, 0f3F800000, {valid};"));
    k.line(format!("selp.f32 {pr}, {pr}, 0fBF800000, {valid};"));
    k.line(format!(
        "@{writer} st.shared.v2.f32 [{ap_write}], {{{alpha}, {pr}}};"
    ));
    // the row's maximum after the pass: through every score inside the row, in order
    for (qi, got) in svs.iter().enumerate() {
        k.line(format!("add.u32 {jq}, {j}, {};", WARPS * qi));
        k.line(format!("setp.lt.u32 {valid}, {jq}, {my_len};"));
        k.line(format!("max.f32 {sv}, {m_run}, {got};"));
        k.line(format!("selp.f32 {m_run}, {sv}, {m_run}, {valid};"));
    }
    // a half-precision cache's values of this pass, then the next pass's value loads
    if !e4m3 {
        let (lo, hi) = (k.reg(RegClass::B16), k.reg(RegClass::B16));
        for (vals, raw) in values.iter().zip(&next_v) {
            if v_words {
                for (pair, word) in vals.as_chunks::<2>().0.iter().zip(raw) {
                    k.line(format!("mov.b32 {{{lo}, {hi}}}, {word};"));
                    k.line(format!("cvt.f32.f16 {}, {lo};", pair[0]));
                    k.line(format!("cvt.f32.f16 {}, {hi};", pair[1]));
                }
            } else {
                for (vr, hv) in vals.iter().zip(raw) {
                    k.line(format!("mov.b32 {{{lo}, {hi}}}, {hv};"));
                    k.line(format!("cvt.f32.f16 {vr}, {lo};"));
                }
            }
        }
        load_values(&mut k);
    }
    // whether every (row, position) of the pass keeps its row's maximum (alpha exactly 1: `exp` of an exact zero is
    // exactly one, and a position past its row's length writes 1 too); then `x alpha = x` for every accumulator and
    // sum, bit for bit, and those products are left out
    let (one, all_one) = (p(&mut k), p(&mut k));
    k.line(format!("setp.eq.f32 {one}, {alpha}, 0f3F800000;"));
    k.line(format!("or.pred {one}, {one}, !{writer};"));
    k.line(format!("vote.sync.all.pred {all_one}, {one}, 0xffffffff;"));
    k.line("bar.warp.sync 0xffffffff;");
    // every (row, position) update in order on the lane's accumulators: a pass whose positions are all inside
    // every row of the tile and whose maxima all stay skips the length check and the products by alpha
    k.line(format!("add.u32 {jq}, {j}, {};", WARPS * (pass - 1)));
    k.line(format!("setp.lt.u32 {past}, {jq}, {lmin};"));
    k.line(format!("and.pred {past}, {past}, {all_one};"));
    // the full pass falls through and loops back on its own; the checked pass is out of line
    k.line(format!("@!{past} bra.uni checked_pass;"));
    for checked in [false, true] {
        let tag = if checked { "c" } else { "f" };
        if checked {
            k.label("checked_pass")?;
        }
        // the lane's row's sum through the pass's positions in order, `l = l alpha + p` (alpha one on the full pass)
        for qi in 0..pass {
            k.line(format!(
                "ld.shared.v2.f32 {{{ar}, {prr}}}, [{ap_mine}+{}];",
                qi * 8
            ));
            if checked {
                k.line(format!("setp.ge.f32 {past}, {prr}, 0f00000000;"));
                k.line(format!("mul.rn.f32 {sv}, {l_mine}, {ar};"));
                k.line(format!("add.rn.f32 {sv}, {sv}, {prr};"));
                k.line(format!("selp.f32 {l_mine}, {sv}, {l_mine}, {past};"));
            } else {
                k.line(format!("add.rn.f32 {l_mine}, {l_mine}, {prr};"));
            }
        }
        for (t, accs) in acc.iter().enumerate() {
            for (qi, vals) in values.iter().enumerate() {
                if checked {
                    k.line(format!(
                        "ld.shared.v2.f32 {{{ar}, {prr}}}, [{ap_base}+{}];",
                        (t * pass + qi) * 8
                    ));
                } else if qi % 2 == 0 {
                    // the full pass reads two positions' p at a time
                    k.line(format!(
                        "ld.shared.v4.f32 {{{ar}, {prr}, {ar_next}, {pr_next}}}, [{ap_base}+{}];",
                        (t * pass + qi) * 8
                    ));
                } else {
                    k.line(format!("mov.f32 {prr}, {pr_next};"));
                }
                if checked {
                    k.line(format!("setp.lt.f32 {past}, {prr}, 0f00000000;"));
                    k.line(format!("@{past} bra skip_{tag}{t}_{qi};"));
                }
                for (accum, vval) in accs.iter().zip(vals) {
                    if checked {
                        k.line(format!("mul.rn.f32 {accum}, {accum}, {ar};"));
                    }
                    k.line(format!("mul.rn.f32 {pv}, {prr}, {vval};"));
                    k.line(format!("add.rn.f32 {accum}, {accum}, {pv};"));
                }
                if checked {
                    k.label(&format!("skip_{tag}{t}_{qi}"))?;
                }
            }
        }
        if !checked {
            k.label("pass_done")?;
            k.line(format!("add.u32 {j}, {j}, {};", WARPS * pass));
            k.line(format!("setp.lt.u32 {more}, {j}, {lmax};"));
            k.line(format!("@{more} bra positions;"));
            k.line("bra.uni positions_done;");
        } else {
            k.line("bra.uni pass_done;");
        }
    }
    k.label("positions_done")?;

    // Publish each (warp, row) state: maxima and sums [warp][row], and accumulators [row][head_dim] in the warp's
    // area, `publish` rows at a time, each round combined before the next overwrites the areas.
    k.line("bar.warp.sync 0xffffffff;");
    let leader = p(&mut k);
    k.line(format!("setp.eq.and.u32 {leader}, {my_q}, 0, {writer};"));
    k.line(format!("mad.lo.u32 {idx}, {wid}, {rows}, {my_row};"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, 4, {sbase};"));
    k.line(format!("@{leader} st.shared.f32 [{idx}+{m_off}], {m_run};"));
    k.line(format!(
        "@{leader} st.shared.f32 [{idx}+{l_off}], {l_mine};"
    ));
    // Combine: thread tid takes the round's outputs tid + 256 c (row o / head_dim of the round, element o %
    // head_dim) in ascending warp order, as the decode kernel.
    let (mx, wgt, l_tot, o_tot, mw, lw, aw) = (
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
    );
    let (o, orow, od, mlo) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let skip = p(&mut k);
    for round in 0..rows / publish {
        if round > 0 {
            // the previous round's areas are read
            k.line("bar.sync 0;");
        }
        k.line(format!(
            "mad.lo.u32 {tmp}, {lane}, {}, {w_area};",
            per_lane * 4
        ));
        for (t, accs) in acc[round * publish..(round + 1) * publish]
            .iter()
            .enumerate()
        {
            for (i, accum) in accs.iter().enumerate() {
                k.line(format!(
                    "st.shared.f32 [{tmp}+{}], {accum};",
                    (t * head_dim as usize + i) * 4
                ));
            }
        }
        k.line("bar.sync 0;");
        for c in 0..(publish * head_dim as usize).div_ceil(256) {
            let label = format!("combined_{round}_{c}");
            k.line(format!("add.u32 {o}, {tid}, {};", 256 * c));
            k.line(format!(
                "setp.ge.u32 {skip}, {o}, {};",
                publish * head_dim as usize
            ));
            k.line(format!("@{skip} bra {label};"));
            k.line(format!("div.u32 {orow}, {o}, {head_dim};"));
            k.line(format!("mul.lo.u32 {od}, {orow}, {head_dim};"));
            k.line(format!("sub.u32 {od}, {o}, {od};"));
            k.line(format!("add.u32 {orow}, {orow}, {};", round * publish));
            k.line(format!("setp.ge.u32 {skip}, {orow}, {count};"));
            k.line(format!("@{skip} bra {label};"));
            k.line(format!("mad.lo.u32 {mlo}, {orow}, 4, {sbase};"));
            k.line(format!("ld.shared.f32 {mx}, [{mlo}+{m_off}];"));
            for w in 1..WARPS as u32 {
                k.line(format!(
                    "ld.shared.f32 {mw}, [{mlo}+{}];",
                    m_off + 4 * w * rows as u32
                ));
                k.line(format!("max.f32 {mx}, {mx}, {mw};"));
            }
            k.line(format!("mov.b32 {l_tot}, 0f00000000;"));
            k.line(format!("mov.b32 {o_tot}, 0f00000000;"));
            k.line(format!("mad.lo.u32 {tmp}, {o}, 4, {sbase};"));
            for w in 0..WARPS as u32 {
                k.line(format!(
                    "ld.shared.f32 {mw}, [{mlo}+{}];",
                    m_off + 4 * w * rows as u32
                ));
                k.line(format!(
                    "ld.shared.f32 {lw}, [{mlo}+{}];",
                    l_off + 4 * w * rows as u32
                ));
                k.line(format!("ld.shared.f32 {aw}, [{tmp}+{}];", w * area));
                k.line(format!("sub.rn.f32 {t1}, {mw}, {mx};"));
                let e = emit_exp(&mut k, t1);
                k.line(format!("mov.b32 {wgt}, {e};"));
                k.line(format!("mul.rn.f32 {t2}, {lw}, {wgt};"));
                k.line(format!("add.rn.f32 {l_tot}, {l_tot}, {t2};"));
                k.line(format!("mul.rn.f32 {t2}, {aw}, {wgt};"));
                k.line(format!("add.rn.f32 {o_tot}, {o_tot}, {t2};"));
            }
            k.line(format!("div.rn.f32 {o_tot}, {o_tot}, {l_tot};"));
            k.line(format!("add.u32 {row}, {row0}, {orow};"));
            k.line(format!("mad.lo.u32 {idx}, {row}, {qh}, {head};"));
            k.line(format!("mad.lo.u32 {idx}, {idx}, {head_dim}, {od};"));
            k.line(format!("mad.wide.u32 {b2}, {idx}, 4, {out};"));
            k.line(format!("st.global.f32 [{b2}], {o_tot};"));
            k.label(&label)?;
        }
    }
    k.line("ret;");
    k.finish()
}

/// The launch of `prompt_attention_f16` for `m` rows of `per_seat` a seat, `q_heads` heads of `head_dim`: grid
/// `(q_heads, seats * ceil(per_seat / tile_rows), 1)`.
#[must_use]
pub fn prompt_attention_launch_config(
    m: u32,
    per_seat: u32,
    q_heads: u32,
    head_dim: u32,
) -> Option<LaunchConfig> {
    if m == 0 || per_seat == 0 || q_heads == 0 || !m.is_multiple_of(per_seat) {
        return None;
    }
    let tiles = u64::from(m / per_seat) * u64::from(per_seat.div_ceil(prompt_tile_rows(head_dim)));
    (tiles <= 65_535).then_some(LaunchConfig {
        grid: [q_heads, u32::try_from(tiles).ok()?, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// `f32` to `f16` bits, to nearest even (overflow to infinity, subnormals kept, NaN stays NaN).
#[must_use]
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 255 {
        return sign
            | 0x7c00
            | if mantissa != 0 {
                0x0200 | (mantissa >> 13) as u16
            } else {
                0
            };
    }
    let unbiased = exponent - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased >= -14 {
        let half_exp = (unbiased + 15) as u32;
        let mut h = (half_exp << 10) | (mantissa >> 13);
        let rest = mantissa & 0x1fff;
        if rest > 0x1000 || (rest == 0x1000 && (h & 1) == 1) {
            h += 1;
        }
        return sign | h as u16; // a carry into the exponent (up to infinity) is the correct rounding
    }
    if unbiased < -25 {
        return sign;
    }
    let full = mantissa | 0x0080_0000;
    let shift = (-unbiased - 14 + 13) as u32; // 14..=24
    let mut h = full >> shift;
    let rest = full & ((1 << shift) - 1);
    let halfway = 1u32 << (shift - 1);
    if rest > halfway || (rest == halfway && (h & 1) == 1) {
        h += 1;
    }
    sign | h as u16
}

/// `f16` bits widened to `f32` (exact).
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x03ff);
    let value = match (exponent, mantissa) {
        (0, 0) => sign,
        (0, m) => {
            let shift = m.leading_zeros() - 21; // normalise
            let m = (m << shift) & 0x03ff;
            sign | ((113 - shift) << 23) | (m << 13)
        }
        (31, m) => sign | 0x7f80_0000 | (m << 13),
        (e, m) => sign | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(value)
}

/// The CPU reference of one (row, query head): `q` is the head's query (`head_dim`), `keys` and `values` the cache's
/// rows (`f16` widened) of positions `0..len`. The kernel's order at eight position streams, step for step.
#[must_use]
pub fn decode_attention_reference(
    q: &[f32],
    keys: &[Vec<f32>],
    values: &[Vec<f32>],
    scale: f32,
) -> Vec<f32> {
    let hd = q.len();
    let streams = DECODE_STREAMS as usize;
    let mut states: Vec<(f32, f32, Vec<f32>)> = (0..streams)
        .map(|_| (f32::NEG_INFINITY, 0.0, vec![0.0; hd]))
        .collect();
    for (w, state) in states.iter_mut().enumerate() {
        let (m_run, l_run, acc) = state;
        let mut j = w;
        while j < keys.len() {
            let mut lanes = [0f32; 32];
            for (lane, slot) in lanes.iter_mut().enumerate() {
                let mut s = 0f32;
                for i in 0..hd / 32 {
                    s += q[lane + 32 * i] * keys[j][lane + 32 * i];
                }
                *slot = s;
            }
            for offset in [16usize, 8, 4, 2, 1] {
                let before = lanes;
                for (l, lane) in lanes.iter_mut().enumerate() {
                    *lane = before[l] + before[l ^ offset];
                }
            }
            let s = lanes[0] * scale;
            let m_new = m_run.max(s);
            let alpha = exp_reference(*m_run - m_new);
            let p = exp_reference(s - m_new);
            *l_run = *l_run * alpha + p;
            for (d, a) in acc.iter_mut().enumerate() {
                *a = *a * alpha + p * values[j][d];
            }
            *m_run = m_new;
            j += streams;
        }
    }
    let mx = states.iter().skip(1).fold(states[0].0, |a, s| a.max(s.0));
    let mut l_tot = 0f32;
    let mut o_tot = vec![0f32; hd];
    for (m_w, l_w, acc) in &states {
        let wgt = exp_reference(m_w - mx);
        l_tot += l_w * wgt;
        for (o, a) in o_tot.iter_mut().zip(acc) {
            *o += a * wgt;
        }
    }
    o_tot.iter().map(|o| o / l_tot).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_conversions_round_trip_and_round_to_even() {
        for bits in 0..=u16::MAX {
            let v = f16_bits_to_f32(bits);
            if !v.is_nan() {
                assert_eq!(f32_to_f16_bits(v), bits, "{bits:#06x}");
            }
        }
        assert_eq!(f32_to_f16_bits(1.0 + 1.0 / 2048.0), 0x3c00); // tie to even
        assert_eq!(f32_to_f16_bits(70000.0), 0x7c00);
        assert_eq!(f32_to_f16_bits(1e-9), 0);
    }

    #[test]
    fn kernels_build_and_bad_head_dims_are_refused() {
        kv_append_f16(Target::Sm121a).unwrap();
        decode_attention_f16(Target::Sm121a, 256).unwrap();
        decode_attention_f16(Target::Sm121a, 128).unwrap();
        assert!(decode_attention_f16(Target::Sm121a, 100).is_err());
        assert!(decode_attention_f16(Target::Sm121a, 288).is_err());
        for head_dim in [64, 128, 256] {
            decode_attention_wide_f16(Target::Sm86, head_dim).unwrap();
        }
        assert!(decode_attention_wide_f16(Target::Sm86, 96).is_err());
        for head_dim in [32, 96, 128, 256] {
            prompt_attention_f16(Target::Sm86, head_dim).unwrap();
        }
        assert!(prompt_attention_f16(Target::Sm86, 100).is_err());
        // 3 seats of 13 rows: two tiles of eight a seat
        assert_eq!(
            prompt_attention_launch_config(39, 13, 32, 128)
                .unwrap()
                .grid,
            [32, 6, 1]
        );
        assert!(prompt_attention_launch_config(40, 13, 32, 128).is_none());
    }

    #[test]
    fn one_position_attends_to_its_value() {
        let q = vec![0.5f32; 64];
        let keys = vec![vec![1.0f32; 64]];
        let values = vec![(0..64).map(|d| d as f32).collect::<Vec<_>>()];
        let out = decode_attention_reference(&q, &keys, &values, 0.125);
        assert!(
            out.iter()
                .zip(&values[0])
                .all(|(o, v)| (o - v).abs() < 1e-6)
        );
    }
}
