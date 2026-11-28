// =============================================================================
// File: encoder_attention.rs
// Description: Whole-input attention of an encoder: every query row of one input against the keys and values of the
//              same input (`f32`, `[row][heads][head_dim]`), causal, bidirectional or inside a sliding radius, with
//              grouped key/value heads. One block a (row, query head).
// Example: encoder_attention_f32(Target::Sm121a)?
// =============================================================================

//! **Order** ([`encoder_attention_reference`] repeats it): a score is the dot product of the query and the key over
//! `head_dim` in ascending order (one `fma` a step) times the scale; the maximum, the sum of `exp(score - maximum)`
//! and the output `sum(p * v) / sum` are accumulated in ascending key order by one thread each (the maximum and the
//! sum over per-thread partials folded in ascending thread order), so a row's bits depend on that row's input alone,
//! never on how many other inputs a call carries.
//!
//! **Launch**: block `(256, 1, 1)`, grid `(rows, q_heads, 1)`; an input has at most [`ENCODER_MAX_KEYS`] rows. The first
//! 128 threads score the keys and hold the partials whose order is defined above; every thread then takes output
//! elements.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// The most rows (keys) an input has: a block keeps its scores in shared memory.
pub const ENCODER_MAX_KEYS: u32 = 8192;
/// Threads of a block: the first [`PARTIAL_LANES`] score the keys and keep the partial maximum and sum, all of them
/// then take one output element each.
pub const ENCODER_ATTENTION_THREADS: u32 = 256;
/// Threads whose partials define the order of the maximum and the sum.
const PARTIAL_LANES: u32 = 128;
/// `radius` for "no sliding window".
pub const NO_RADIUS: u32 = u32::MAX;

/// Builds `encoder_attention_f32`. Parameters `q, k, v, out` (`f32`), `n` (rows), `q_heads`, `kv_heads`,
/// `head_dim`, `causal` (1 or 0), `radius` ([`NO_RADIUS`] or the keys either side a query sees), `scale`.
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn encoder_attention_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let threads = PARTIAL_LANES;
    let mut k = KernelBuilder::new(target, "encoder_attention_f32")?;
    k.exact_block([ENCODER_ATTENTION_THREADS, 1, 1])?;
    // scores, then four warp maxima and four warp sums
    k.shared(ENCODER_MAX_KEYS * 4 + 32, 0);
    for name in ["q", "k", "v", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["n", "q_heads", "kv_heads", "head_dim", "causal", "radius"] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("scale", ArgKind::F32)?;
    let (q, kk, v, out) = (
        k.ld_param("q")?,
        k.ld_param("k")?,
        k.ld_param("v")?,
        k.ld_param("out")?,
    );
    let (n, q_heads, kv_heads, d, causal, radius) = (
        k.ld_param("n")?,
        k.ld_param("q_heads")?,
        k.ld_param("kv_heads")?,
        k.ld_param("head_dim")?,
        k.ld_param("causal")?,
        k.ld_param("radius")?,
    );
    let scale = k.ld_param("scale")?;
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);

    let (tid, lane, wid, row, head, group, kvh) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mov.u32 {head}, %ctaid.y;"));
    k.line(format!("div.u32 {group}, {q_heads}, {kv_heads};"));
    k.line(format!("div.u32 {kvh}, {head}, {group};"));
    // the keys this row sees: [lo, hi)
    let (lo, hi, tmp) = (r(&mut k), r(&mut k), r(&mut k));
    let (windowed, is_causal) = (p(&mut k), p(&mut k));
    k.line(format!("mov.u32 {lo}, 0;"));
    k.line(format!("mov.u32 {hi}, {n};"));
    k.line(format!("setp.ne.u32 {is_causal}, {causal}, 0;"));
    k.line(format!("@{is_causal} add.u32 {hi}, {row}, 1;"));
    k.line(format!("setp.ne.u32 {windowed}, {radius}, {NO_RADIUS};"));
    // lo = row > radius ? row - radius : 0; hi = min(hi, row + radius + 1)
    k.line(format!("@{windowed} sub.u32 {tmp}, {row}, {radius};"));
    let behind = p(&mut k);
    k.line(format!(
        "setp.gt.and.u32 {behind}, {row}, {radius}, {windowed};"
    ));
    k.line(format!("@{behind} mov.u32 {lo}, {tmp};"));
    k.line(format!("@{windowed} add.u32 {tmp}, {row}, {radius};"));
    k.line(format!("@{windowed} add.u32 {tmp}, {tmp}, 1;"));
    k.line(format!("@{windowed} min.u32 {hi}, {hi}, {tmp};"));
    k.line(format!("min.u32 {hi}, {hi}, {n};"));

    // addresses: query row, key/value row stride
    let (qrow, kvstride, qrow_off) = (rd(&mut k), r(&mut k), r(&mut k));
    k.line(format!("mad.lo.u32 {qrow_off}, {row}, {q_heads}, {head};"));
    k.line(format!("mul.lo.u32 {qrow_off}, {qrow_off}, {d};"));
    k.line(format!("mul.wide.u32 {qrow}, {qrow_off}, 4;"));
    k.line(format!("add.u64 {qrow}, {qrow}, {q};"));
    k.line(format!("mul.lo.u32 {kvstride}, {kv_heads}, {d};"));
    let sbase = r(&mut k);
    k.line(format!("mov.u32 {sbase}, smem;"));
    let reduce = r(&mut k);
    k.line(format!(
        "add.u32 {reduce}, {sbase}, {};",
        ENCODER_MAX_KEYS * 4
    ));

    // ---- scores ----
    let (j, more, lmax) = (r(&mut k), p(&mut k), f(&mut k));
    let (idle, vector_ok) = (p(&mut k), p(&mut k));
    k.line(format!("mov.b32 {lmax}, 0fFF800000;"));
    k.line(format!("add.u32 {j}, {lo}, {tid};"));
    // the threads past the partial lanes take no key
    k.line(format!("setp.ge.u32 {idle}, {tid}, {threads};"));
    k.line(format!("@{idle} mov.u32 {j}, {hi};"));
    {
        let t = r(&mut k);
        k.line(format!("and.b32 {t}, {d}, 3;"));
        k.line(format!("setp.ne.u32 {vector_ok}, {t}, 0;"));
        k.line(format!("@{vector_ok} bra score_loop;"));
    }
    // four keys a round, each its own dot product in ascending order of the head width (four independent chains)
    k.label("score_loop4")?;
    {
        let (last, off, t) = (r(&mut k), r(&mut k), r(&mut k));
        let (again, saddr) = (p(&mut k), r(&mut k));
        let qa = rd(&mut k);
        let ka: Vec<_> = (0..4).map(|_| rd(&mut k)).collect();
        let acc: Vec<_> = (0..4).map(|_| f(&mut k)).collect();
        let qv: Vec<_> = (0..4).map(|_| f(&mut k)).collect();
        let kv: Vec<Vec<_>> = (0..4)
            .map(|_| (0..4).map(|_| f(&mut k)).collect())
            .collect();
        k.line(format!("add.u32 {last}, {j}, {};", 3 * threads));
        k.line(format!("setp.ge.u32 {more}, {last}, {hi};"));
        k.line(format!("@{more} bra score_loop;"));
        for (i, ka_i) in ka.iter().enumerate() {
            k.line(format!("add.u32 {off}, {j}, {};", i as u32 * threads));
            k.line(format!("mad.lo.u32 {off}, {off}, {kvstride}, 0;"));
            k.line(format!("mad.lo.u32 {off}, {kvh}, {d}, {off};"));
            k.line(format!("mul.wide.u32 {ka_i}, {off}, 4;"));
            k.line(format!("add.u64 {ka_i}, {ka_i}, {kk};"));
            k.line(format!("mov.b32 {}, 0f00000000;", acc[i]));
        }
        k.line(format!("mov.b64 {qa}, {qrow};"));
        k.line(format!("mov.u32 {t}, 0;"));
        k.label("dot_loop4")?;
        k.line(format!(
            "ld.global.v4.f32 {{{}, {}, {}, {}}}, [{qa}];",
            qv[0], qv[1], qv[2], qv[3]
        ));
        for i in 0..4 {
            k.line(format!(
                "ld.global.v4.f32 {{{}, {}, {}, {}}}, [{}];",
                kv[i][0], kv[i][1], kv[i][2], kv[i][3], ka[i]
            ));
        }
        for c in 0..4 {
            for i in 0..4 {
                k.line(format!(
                    "fma.rn.f32 {}, {}, {}, {};",
                    acc[i], qv[c], kv[i][c], acc[i]
                ));
            }
        }
        k.line(format!("add.u64 {qa}, {qa}, 16;"));
        for ka_i in &ka {
            k.line(format!("add.u64 {ka_i}, {ka_i}, 16;"));
        }
        k.line(format!("add.u32 {t}, {t}, 4;"));
        k.line(format!("setp.lt.u32 {again}, {t}, {d};"));
        k.line(format!("@{again} bra dot_loop4;"));
        for (i, acc_i) in acc.iter().enumerate() {
            k.line(format!("mul.rn.f32 {acc_i}, {acc_i}, {scale};"));
            k.line(format!("max.f32 {lmax}, {lmax}, {acc_i};"));
            k.line(format!("add.u32 {saddr}, {j}, {};", i as u32 * threads));
            k.line(format!("shl.b32 {saddr}, {saddr}, 2;"));
            k.line(format!("add.u32 {saddr}, {saddr}, {sbase};"));
            k.line(format!("st.shared.f32 [{saddr}], {acc_i};"));
        }
        k.line(format!("add.u32 {j}, {j}, {};", 4 * threads));
        k.line("bra score_loop4;");
    }
    k.label("score_loop")?;
    k.line(format!("setp.ge.u32 {more}, {j}, {hi};"));
    k.line(format!("@{more} bra score_done;"));
    {
        let (krow, off, t) = (rd(&mut k), r(&mut k), r(&mut k));
        let (acc, qv, kv) = (f(&mut k), f(&mut k), f(&mut k));
        let (qa, ka) = (rd(&mut k), rd(&mut k));
        let (again, saddr) = (p(&mut k), r(&mut k));
        k.line(format!("mad.lo.u32 {off}, {j}, {kvstride}, 0;"));
        k.line(format!("mad.lo.u32 {off}, {kvh}, {d}, {off};"));
        k.line(format!("mul.wide.u32 {krow}, {off}, 4;"));
        k.line(format!("add.u64 {krow}, {krow}, {kk};"));
        k.line(format!("mov.b64 {qa}, {qrow};"));
        k.line(format!("mov.b64 {ka}, {krow};"));
        k.line(format!("mov.b32 {acc}, 0f00000000;"));
        k.line(format!("mov.u32 {t}, 0;"));
        k.label("dot_loop")?;
        k.line(format!("ld.global.f32 {qv}, [{qa}];"));
        k.line(format!("ld.global.f32 {kv}, [{ka}];"));
        k.line(format!("fma.rn.f32 {acc}, {qv}, {kv}, {acc};"));
        k.line(format!("add.u64 {qa}, {qa}, 4;"));
        k.line(format!("add.u64 {ka}, {ka}, 4;"));
        k.line(format!("add.u32 {t}, {t}, 1;"));
        k.line(format!("setp.lt.u32 {again}, {t}, {d};"));
        k.line(format!("@{again} bra dot_loop;"));
        k.line(format!("mul.rn.f32 {acc}, {acc}, {scale};"));
        k.line(format!("max.f32 {lmax}, {lmax}, {acc};"));
        k.line(format!("shl.b32 {saddr}, {j}, 2;"));
        k.line(format!("add.u32 {saddr}, {saddr}, {sbase};"));
        k.line(format!("st.shared.f32 [{saddr}], {acc};"));
    }
    k.line(format!("add.u32 {j}, {j}, {threads};"));
    k.line("bra score_loop;");
    k.label("score_done")?;

    // ---- the maximum: warp butterfly, then the four warps' values in ascending order ----
    let (bits, other_bits, other, gmax, gsum) =
        (r(&mut k), r(&mut k), f(&mut k), f(&mut k), f(&mut k));
    let leader = p(&mut k);
    let fold = |k: &mut KernelBuilder, value: crate::emitter::Reg, max: bool| {
        for offset in [16u32, 8, 4, 2, 1] {
            k.line(format!("mov.b32 {bits}, {value};"));
            k.line(format!(
                "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("mov.b32 {other}, {other_bits};"));
            if max {
                k.line(format!("max.f32 {value}, {value}, {other};"));
            } else {
                k.line(format!("add.rn.f32 {value}, {value}, {other};"));
            }
        }
    };
    fold(&mut k, lmax, true);
    let (slot, slot_off) = (r(&mut k), r(&mut k));
    k.line(format!("setp.eq.u32 {leader}, {lane}, 0;"));
    k.line(format!(
        "setp.lt.and.u32 {leader}, {wid}, {}, {leader};",
        threads / 32
    ));
    k.line(format!("shl.b32 {slot_off}, {wid}, 2;"));
    k.line(format!("add.u32 {slot}, {reduce}, {slot_off};"));
    k.line(format!("@{leader} st.shared.f32 [{slot}], {lmax};"));
    k.line("bar.sync 0;");
    {
        let w = f(&mut k);
        k.line(format!("ld.shared.f32 {gmax}, [{reduce}];"));
        for i in 1..threads / 32 {
            k.line(format!("ld.shared.f32 {w}, [{reduce}+{}];", 4 * i));
            k.line(format!("max.f32 {gmax}, {gmax}, {w};"));
        }
    }
    k.line("bar.sync 0;");

    // ---- exponentials and their sum ----
    let lsum = f(&mut k);
    k.line(format!("mov.b32 {lsum}, 0f00000000;"));
    k.line(format!("add.u32 {j}, {lo}, {tid};"));
    k.line(format!("@{idle} mov.u32 {j}, {hi};"));
    k.label("exp_loop")?;
    k.line(format!("setp.ge.u32 {more}, {j}, {hi};"));
    k.line(format!("@{more} bra exp_done;"));
    {
        let (saddr, s) = (r(&mut k), f(&mut k));
        k.line(format!("shl.b32 {saddr}, {j}, 2;"));
        k.line(format!("add.u32 {saddr}, {saddr}, {sbase};"));
        k.line(format!("ld.shared.f32 {s}, [{saddr}];"));
        k.line(format!("sub.rn.f32 {s}, {s}, {gmax};"));
        k.line(format!("mul.rn.f32 {s}, {s}, 0f3FB8AA3B;"));
        k.line(format!("ex2.approx.ftz.f32 {s}, {s};"));
        k.line(format!("st.shared.f32 [{saddr}], {s};"));
        k.line(format!("add.rn.f32 {lsum}, {lsum}, {s};"));
    }
    k.line(format!("add.u32 {j}, {j}, {threads};"));
    k.line("bra exp_loop;");
    k.label("exp_done")?;
    fold(&mut k, lsum, false);
    k.line(format!("@{leader} st.shared.f32 [{slot}+16], {lsum};"));
    k.line("bar.sync 0;");
    {
        let w = f(&mut k);
        k.line(format!("ld.shared.f32 {gsum}, [{reduce}+16];"));
        for i in 1..threads / 32 {
            k.line(format!("ld.shared.f32 {w}, [{reduce}+{}];", 16 + 4 * i));
            k.line(format!("add.rn.f32 {gsum}, {gsum}, {w};"));
        }
    }
    let inverse = f(&mut k);
    k.line(format!("rcp.rn.f32 {inverse}, {gsum};"));

    // ---- output: thread t takes elements t, t + 128, ... ----
    let e = r(&mut k);
    k.line(format!("mov.u32 {e}, {tid};"));
    k.label("out_loop")?;
    k.line(format!("setp.ge.u32 {more}, {e}, {d};"));
    k.line(format!("@{more} bra out_done;"));
    {
        let (acc, pv, vv) = (f(&mut k), f(&mut k), f(&mut k));
        let (va, off, saddr) = (rd(&mut k), r(&mut k), r(&mut k));
        let (jj, stride_bytes) = (r(&mut k), rd(&mut k));
        k.line(format!("mov.b32 {acc}, 0f00000000;"));
        k.line(format!("mad.lo.u32 {off}, {lo}, {kvstride}, {e};"));
        k.line(format!("mad.lo.u32 {off}, {kvh}, {d}, {off};"));
        k.line(format!("mul.wide.u32 {va}, {off}, 4;"));
        k.line(format!("add.u64 {va}, {va}, {v};"));
        k.line(format!("mul.wide.u32 {stride_bytes}, {kvstride}, 4;"));
        k.line(format!("shl.b32 {saddr}, {lo}, 2;"));
        k.line(format!("add.u32 {saddr}, {saddr}, {sbase};"));
        k.line(format!("mov.u32 {jj}, {lo};"));
        let more_keys = p(&mut k);
        // four keys a round, folded into the accumulator in ascending key order
        let (ahead, strides) = (r(&mut k), rd(&mut k));
        let (pq, vq): (Vec<_>, Vec<_>) = (0..4).map(|_| (f(&mut k), f(&mut k))).unzip();
        let vaq = rd(&mut k);
        k.label("pv_loop4")?;
        k.line(format!("add.u32 {ahead}, {jj}, 4;"));
        k.line(format!("setp.gt.u32 {more_keys}, {ahead}, {hi};"));
        k.line(format!("@{more_keys} bra pv_tail;"));
        k.line(format!("mov.b64 {vaq}, {va};"));
        for i in 0..4 {
            k.line(format!("ld.shared.f32 {}, [{saddr}+{}];", pq[i], 4 * i));
            k.line(format!("ld.global.f32 {}, [{vaq}];", vq[i]));
            if i < 3 {
                k.line(format!("add.u64 {vaq}, {vaq}, {stride_bytes};"));
            }
        }
        for i in 0..4 {
            k.line(format!("fma.rn.f32 {acc}, {}, {}, {acc};", pq[i], vq[i]));
        }
        k.line(format!("shl.b64 {strides}, {stride_bytes}, 2;"));
        k.line(format!("add.u64 {va}, {va}, {strides};"));
        k.line(format!("add.u32 {saddr}, {saddr}, 16;"));
        k.line(format!("mov.u32 {jj}, {ahead};"));
        k.line("bra pv_loop4;");
        k.label("pv_tail")?;
        k.line(format!("setp.ge.u32 {more_keys}, {jj}, {hi};"));
        k.line(format!("@{more_keys} bra pv_done;"));
        k.label("pv_loop")?;
        k.line(format!("ld.shared.f32 {pv}, [{saddr}];"));
        k.line(format!("ld.global.f32 {vv}, [{va}];"));
        k.line(format!("fma.rn.f32 {acc}, {pv}, {vv}, {acc};"));
        k.line(format!("add.u32 {saddr}, {saddr}, 4;"));
        k.line(format!("add.u64 {va}, {va}, {stride_bytes};"));
        k.line(format!("add.u32 {jj}, {jj}, 1;"));
        k.line(format!("setp.lt.u32 {more_keys}, {jj}, {hi};"));
        k.line(format!("@{more_keys} bra pv_loop;"));
        k.label("pv_done")?;
        k.line(format!("mul.rn.f32 {acc}, {acc}, {inverse};"));
        let (oa, ooff) = (rd(&mut k), r(&mut k));
        k.line(format!("add.u32 {ooff}, {qrow_off}, {e};"));
        k.line(format!("mul.wide.u32 {oa}, {ooff}, 4;"));
        k.line(format!("add.u64 {oa}, {oa}, {out};"));
        k.line(format!("st.global.f32 [{oa}], {acc};"));
    }
    k.line(format!("add.u32 {e}, {e}, {};", ENCODER_ATTENTION_THREADS));
    k.line("bra out_loop;");
    k.label("out_done")?;
    k.line("ret;");
    k.finish()
}

/// Query rows a block of [`encoder_attention_tiled_f32`] covers.
pub const TILED_ROWS: u32 = 4;
/// The most rows (keys) an input has for [`encoder_attention_tiled_f32`]: its scores live in shared memory, a row of
/// the tile each.
pub const TILED_MAX_KEYS: u32 = 2048;

/// Builds `encoder_attention_tiled_f32`: [`encoder_attention_f32`] for [`TILED_ROWS`] consecutive query rows of one head
/// a block, each key row and value row read once for all of them. Every row computes exactly the operations of
/// [`encoder_attention_f32`] in the same order (its dot products, its per-lane partial maxima and sums over its own key
/// range, its output sums), so a row's bits are those of the one-row kernel's. Same parameters; launch
/// [`tiled_launch_config`]; an input has at most [`TILED_MAX_KEYS`] rows.
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines, clippy::needless_range_loop)]
pub fn encoder_attention_tiled_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let lanes = PARTIAL_LANES;
    let rows_n = TILED_ROWS as usize;
    let mut k = KernelBuilder::new(target, "encoder_attention_tiled_f32")?;
    k.exact_block([ENCODER_ATTENTION_THREADS, 1, 1])?;
    k.shared(TILED_ROWS * TILED_MAX_KEYS * 4 + TILED_ROWS * 32, 0);
    for name in ["q", "k", "v", "out", "kt"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["n", "q_heads", "kv_heads", "head_dim", "causal", "radius"] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("scale", ArgKind::F32)?;
    let (q, kk, v, out, kt) = (
        k.ld_param("q")?,
        k.ld_param("k")?,
        k.ld_param("v")?,
        k.ld_param("out")?,
        k.ld_param("kt")?,
    );
    let (n, q_heads, kv_heads, d, causal, radius) = (
        k.ld_param("n")?,
        k.ld_param("q_heads")?,
        k.ld_param("kv_heads")?,
        k.ld_param("head_dim")?,
        k.ld_param("causal")?,
        k.ld_param("radius")?,
    );
    let scale = k.ld_param("scale")?;
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);

    let (tid, lane, wid, tile, head, group, kvh) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("mov.u32 {tile}, %ctaid.x;"));
    k.line(format!("mov.u32 {head}, %ctaid.y;"));
    k.line(format!("div.u32 {group}, {q_heads}, {kv_heads};"));
    k.line(format!("div.u32 {kvh}, {head}, {group};"));
    let (is_causal, windowed, behind, tmp) = (p(&mut k), p(&mut k), p(&mut k), r(&mut k));
    k.line(format!("setp.ne.u32 {is_causal}, {causal}, 0;"));
    k.line(format!("setp.ne.u32 {windowed}, {radius}, {NO_RADIUS};"));
    // per row of the tile: its index, whether it exists, the keys it sees [lo, hi), its query address and its offset
    let row: Vec<_> = (0..rows_n).map(|_| r(&mut k)).collect();
    let valid: Vec<_> = (0..rows_n).map(|_| p(&mut k)).collect();
    let lo: Vec<_> = (0..rows_n).map(|_| r(&mut k)).collect();
    let hi: Vec<_> = (0..rows_n).map(|_| r(&mut k)).collect();
    let qrow: Vec<_> = (0..rows_n).map(|_| rd(&mut k)).collect();
    let qoff: Vec<_> = (0..rows_n).map(|_| r(&mut k)).collect();
    let n_less = r(&mut k);
    k.line(format!("sub.u32 {n_less}, {n}, 1;"));
    for i in 0..rows_n {
        k.line(format!("mad.lo.u32 {}, {tile}, {TILED_ROWS}, {i};", row[i]));
        k.line(format!("setp.lt.u32 {}, {}, {n};", valid[i], row[i]));
        k.line(format!("mov.u32 {}, 0;", lo[i]));
        k.line(format!("mov.u32 {}, {n};", hi[i]));
        k.line(format!("@{is_causal} add.u32 {}, {}, 1;", hi[i], row[i]));
        k.line(format!("@{windowed} sub.u32 {tmp}, {}, {radius};", row[i]));
        k.line(format!(
            "setp.gt.and.u32 {behind}, {}, {radius}, {windowed};",
            row[i]
        ));
        k.line(format!("@{behind} mov.u32 {}, {tmp};", lo[i]));
        k.line(format!("@{windowed} add.u32 {tmp}, {}, {radius};", row[i]));
        k.line(format!("@{windowed} add.u32 {tmp}, {tmp}, 1;"));
        k.line(format!("@{windowed} min.u32 {}, {}, {tmp};", hi[i], hi[i]));
        k.line(format!("min.u32 {}, {}, {n};", hi[i], hi[i]));
        k.line(format!("@!{} mov.u32 {}, 0;", valid[i], lo[i]));
        k.line(format!("@!{} mov.u32 {}, 0;", valid[i], hi[i]));
        // a row past the input reads the last row's query and writes nothing
        k.line(format!("min.u32 {tmp}, {}, {n_less};", row[i]));
        k.line(format!("mad.lo.u32 {}, {tmp}, {q_heads}, {head};", qoff[i]));
        k.line(format!("mul.lo.u32 {}, {}, {d};", qoff[i], qoff[i]));
        k.line(format!("mul.wide.u32 {}, {}, 4;", qrow[i], qoff[i]));
        k.line(format!("add.u64 {}, {}, {q};", qrow[i], qrow[i]));
    }
    // the keys any row of the tile sees
    let (ulo, uhi, kvstride) = (r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("mov.u32 {ulo}, {};", lo[0]));
    k.line(format!("mov.u32 {uhi}, {};", hi[0]));
    for i in 1..rows_n {
        k.line(format!("max.u32 {uhi}, {uhi}, {};", hi[i]));
    }
    k.line(format!("mul.lo.u32 {kvstride}, {kv_heads}, {d};"));
    let (sbase, reduce) = (r(&mut k), r(&mut k));
    k.line(format!("mov.u32 {sbase}, smem;"));
    k.line(format!(
        "add.u32 {reduce}, {sbase}, {};",
        TILED_ROWS * TILED_MAX_KEYS * 4
    ));
    let row_bytes = TILED_MAX_KEYS * 4;

    // ---- scores: a key's dot product with each row's query, ascending over the head width ----
    let (j, more, idle, vector_ok) = (r(&mut k), p(&mut k), p(&mut k), p(&mut k));
    let lmax: Vec<_> = (0..rows_n).map(|_| f(&mut k)).collect();
    for m in &lmax {
        k.line(format!("mov.b32 {m}, 0fFF800000;"));
    }
    k.line(format!("add.u32 {j}, {ulo}, {tid};"));
    k.line(format!("setp.ge.u32 {idle}, {tid}, {lanes};"));
    k.line(format!("@{idle} mov.u32 {j}, {uhi};"));
    {
        let t = r(&mut k);
        k.line(format!("and.b32 {t}, {d}, 3;"));
        k.line(format!("setp.ne.u32 {vector_ok}, {t}, 0;"));
        k.line(format!("@{vector_ok} bra score_loop;"));
    }
    // a score of key `jj` for row `i` is kept only when the row sees the key
    let keep = |k: &mut KernelBuilder,
                acc: crate::emitter::Reg,
                jj: crate::emitter::Reg,
                i: usize,
                (pa, pin, saddr): (
        crate::emitter::Reg,
        crate::emitter::Reg,
        crate::emitter::Reg,
    )| {
        k.line(format!("mul.rn.f32 {acc}, {acc}, {scale};"));
        k.line(format!("setp.ge.u32 {pa}, {jj}, {};", lo[i]));
        k.line(format!("setp.lt.and.u32 {pin}, {jj}, {}, {pa};", hi[i]));
        k.line(format!("@{pin} max.f32 {}, {}, {acc};", lmax[i], lmax[i]));
        k.line(format!("shl.b32 {saddr}, {jj}, 2;"));
        k.line(format!(
            "add.u32 {saddr}, {saddr}, {};",
            i as u32 * row_bytes
        ));
        k.line(format!("add.u32 {saddr}, {saddr}, {sbase};"));
        k.line(format!("@{pin} st.shared.f32 [{saddr}], {acc};"));
    };
    // the keys in blocks of four head elements: group g of key j at ((kvh * d / 4 + g) * n + j) * 16 bytes
    let (kblock, kstep) = (r(&mut k), rd(&mut k));
    k.line(format!("shr.u32 {kblock}, {d}, 2;"));
    k.line(format!("mul.lo.u32 {kblock}, {kblock}, {kvh};"));
    k.line(format!("mul.lo.u32 {kblock}, {kblock}, {n};"));
    k.line(format!("mul.wide.u32 {kstep}, {n}, 16;"));
    k.label("score_loop4")?;
    {
        let (last, off, t, again, jj, saddr) = (
            r(&mut k),
            r(&mut k),
            r(&mut k),
            p(&mut k),
            r(&mut k),
            r(&mut k),
        );
        let (pa, pin) = (p(&mut k), p(&mut k));
        let ka: Vec<_> = (0..4).map(|_| rd(&mut k)).collect();
        let qa: Vec<_> = (0..rows_n).map(|_| rd(&mut k)).collect();
        let acc: Vec<Vec<_>> = (0..4)
            .map(|_| (0..rows_n).map(|_| f(&mut k)).collect())
            .collect();
        let qv: Vec<Vec<_>> = (0..rows_n)
            .map(|_| (0..4).map(|_| f(&mut k)).collect())
            .collect();
        let kv: Vec<Vec<_>> = (0..4)
            .map(|_| (0..4).map(|_| f(&mut k)).collect())
            .collect();
        k.line(format!("add.u32 {last}, {j}, {};", 3 * lanes));
        k.line(format!("setp.ge.u32 {more}, {last}, {uhi};"));
        k.line(format!("@{more} bra score_loop;"));
        for i in 0..4usize {
            k.line(format!("add.u32 {off}, {j}, {};", i as u32 * lanes));
            k.line(format!("add.u32 {off}, {off}, {kblock};"));
            k.line(format!("mul.wide.u32 {}, {off}, 16;", ka[i]));
            k.line(format!("add.u64 {}, {}, {kt};", ka[i], ka[i]));
            for a in &acc[i] {
                k.line(format!("mov.b32 {a}, 0f00000000;"));
            }
        }
        for rr in 0..rows_n {
            k.line(format!("mov.b64 {}, {};", qa[rr], qrow[rr]));
        }
        k.line(format!("mov.u32 {t}, 0;"));
        k.label("dot_loop4")?;
        for rr in 0..rows_n {
            k.line(format!(
                "ld.global.v4.f32 {{{}, {}, {}, {}}}, [{}];",
                qv[rr][0], qv[rr][1], qv[rr][2], qv[rr][3], qa[rr]
            ));
        }
        for i in 0..4 {
            k.line(format!(
                "ld.global.v4.f32 {{{}, {}, {}, {}}}, [{}];",
                kv[i][0], kv[i][1], kv[i][2], kv[i][3], ka[i]
            ));
        }
        for c in 0..4 {
            for i in 0..4 {
                for rr in 0..rows_n {
                    k.line(format!(
                        "fma.rn.f32 {}, {}, {}, {};",
                        acc[i][rr], qv[rr][c], kv[i][c], acc[i][rr]
                    ));
                }
            }
        }
        for rr in 0..rows_n {
            k.line(format!("add.u64 {}, {}, 16;", qa[rr], qa[rr]));
        }
        for i in 0..4 {
            k.line(format!("add.u64 {}, {}, {kstep};", ka[i], ka[i]));
        }
        k.line(format!("add.u32 {t}, {t}, 4;"));
        k.line(format!("setp.lt.u32 {again}, {t}, {d};"));
        k.line(format!("@{again} bra dot_loop4;"));
        for i in 0..4usize {
            k.line(format!("add.u32 {jj}, {j}, {};", i as u32 * lanes));
            for rr in 0..rows_n {
                keep(&mut k, acc[i][rr], jj, rr, (pa, pin, saddr));
            }
        }
        k.line(format!("add.u32 {j}, {j}, {};", 4 * lanes));
        k.line("bra score_loop4;");
    }
    k.label("score_loop")?;
    k.line(format!("setp.ge.u32 {more}, {j}, {uhi};"));
    k.line(format!("@{more} bra score_done;"));
    {
        let (off, t, again, saddr) = (r(&mut k), r(&mut k), p(&mut k), r(&mut k));
        let (pa, pin) = (p(&mut k), p(&mut k));
        let (ka, kv, qv) = (rd(&mut k), f(&mut k), f(&mut k));
        let qa: Vec<_> = (0..rows_n).map(|_| rd(&mut k)).collect();
        let acc: Vec<_> = (0..rows_n).map(|_| f(&mut k)).collect();
        k.line(format!("mad.lo.u32 {off}, {j}, {kvstride}, 0;"));
        k.line(format!("mad.lo.u32 {off}, {kvh}, {d}, {off};"));
        k.line(format!("mul.wide.u32 {ka}, {off}, 4;"));
        k.line(format!("add.u64 {ka}, {ka}, {kk};"));
        for rr in 0..rows_n {
            k.line(format!("mov.b64 {}, {};", qa[rr], qrow[rr]));
            k.line(format!("mov.b32 {}, 0f00000000;", acc[rr]));
        }
        k.line(format!("mov.u32 {t}, 0;"));
        k.label("dot_loop")?;
        k.line(format!("ld.global.f32 {kv}, [{ka}];"));
        for rr in 0..rows_n {
            k.line(format!("ld.global.f32 {qv}, [{}];", qa[rr]));
            k.line(format!("fma.rn.f32 {}, {qv}, {kv}, {};", acc[rr], acc[rr]));
            k.line(format!("add.u64 {}, {}, 4;", qa[rr], qa[rr]));
        }
        k.line(format!("add.u64 {ka}, {ka}, 4;"));
        k.line(format!("add.u32 {t}, {t}, 1;"));
        k.line(format!("setp.lt.u32 {again}, {t}, {d};"));
        k.line(format!("@{again} bra dot_loop;"));
        for rr in 0..rows_n {
            keep(&mut k, acc[rr], j, rr, (pa, pin, saddr));
        }
    }
    k.line(format!("add.u32 {j}, {j}, {lanes};"));
    k.line("bra score_loop;");
    k.label("score_done")?;

    // ---- the maxima: warp butterfly, then the four warps' values in ascending order, a row each ----
    let (bits, other_bits, other, w) = (r(&mut k), r(&mut k), f(&mut k), f(&mut k));
    let leader = p(&mut k);
    let fold = |k: &mut KernelBuilder, value: crate::emitter::Reg, max: bool| {
        for offset in [16u32, 8, 4, 2, 1] {
            k.line(format!("mov.b32 {bits}, {value};"));
            k.line(format!(
                "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("mov.b32 {other}, {other_bits};"));
            if max {
                k.line(format!("max.f32 {value}, {value}, {other};"));
            } else {
                k.line(format!("add.rn.f32 {value}, {value}, {other};"));
            }
        }
    };
    let (slot, slot_off) = (r(&mut k), r(&mut k));
    k.line(format!("setp.eq.u32 {leader}, {lane}, 0;"));
    k.line(format!(
        "setp.lt.and.u32 {leader}, {wid}, {}, {leader};",
        lanes / 32
    ));
    k.line(format!("shl.b32 {slot_off}, {wid}, 2;"));
    k.line(format!("add.u32 {slot}, {reduce}, {slot_off};"));
    for rr in 0..rows_n {
        fold(&mut k, lmax[rr], true);
        k.line(format!(
            "@{leader} st.shared.f32 [{slot}+{}], {};",
            rr as u32 * 32,
            lmax[rr]
        ));
    }
    k.line("bar.sync 0;");
    let gmax: Vec<_> = (0..rows_n).map(|_| f(&mut k)).collect();
    for rr in 0..rows_n {
        k.line(format!(
            "ld.shared.f32 {}, [{reduce}+{}];",
            gmax[rr],
            rr * 32
        ));
        for i in 1..lanes / 32 {
            k.line(format!(
                "ld.shared.f32 {w}, [{reduce}+{}];",
                rr as u32 * 32 + 4 * i
            ));
            k.line(format!("max.f32 {}, {}, {w};", gmax[rr], gmax[rr]));
        }
    }
    k.line("bar.sync 0;");

    // ---- exponentials and their sums, a row at a time over its own keys ----
    let lsum = f(&mut k);
    for rr in 0..rows_n {
        let (saddr, s) = (r(&mut k), f(&mut k));
        k.line(format!("mov.b32 {lsum}, 0f00000000;"));
        k.line(format!("add.u32 {j}, {}, {tid};", lo[rr]));
        k.line(format!("@{idle} mov.u32 {j}, {};", hi[rr]));
        k.label(&format!("exp_loop{rr}"))?;
        k.line(format!("setp.ge.u32 {more}, {j}, {};", hi[rr]));
        k.line(format!("@{more} bra exp_done{rr};"));
        k.line(format!("shl.b32 {saddr}, {j}, 2;"));
        k.line(format!(
            "add.u32 {saddr}, {saddr}, {};",
            rr as u32 * row_bytes
        ));
        k.line(format!("add.u32 {saddr}, {saddr}, {sbase};"));
        k.line(format!("ld.shared.f32 {s}, [{saddr}];"));
        k.line(format!("sub.rn.f32 {s}, {s}, {};", gmax[rr]));
        k.line(format!("mul.rn.f32 {s}, {s}, 0f3FB8AA3B;"));
        k.line(format!("ex2.approx.ftz.f32 {s}, {s};"));
        k.line(format!("st.shared.f32 [{saddr}], {s};"));
        k.line(format!("add.rn.f32 {lsum}, {lsum}, {s};"));
        k.line(format!("add.u32 {j}, {j}, {lanes};"));
        k.line(format!("bra exp_loop{rr};"));
        k.label(&format!("exp_done{rr}"))?;
        fold(&mut k, lsum, false);
        k.line(format!(
            "@{leader} st.shared.f32 [{slot}+{}], {lsum};",
            rr as u32 * 32 + 16
        ));
    }
    k.line("bar.sync 0;");
    let inverse: Vec<_> = (0..rows_n).map(|_| f(&mut k)).collect();
    for rr in 0..rows_n {
        let gsum = f(&mut k);
        k.line(format!(
            "ld.shared.f32 {gsum}, [{reduce}+{}];",
            rr as u32 * 32 + 16
        ));
        for i in 1..lanes / 32 {
            k.line(format!(
                "ld.shared.f32 {w}, [{reduce}+{}];",
                rr as u32 * 32 + 16 + 4 * i
            ));
            k.line(format!("add.rn.f32 {gsum}, {gsum}, {w};"));
        }
        k.line(format!("rcp.rn.f32 {}, {gsum};", inverse[rr]));
    }

    // ---- output: thread t takes elements t, t + 256, ...; one value read feeds every row's sum ----
    let e = r(&mut k);
    k.line(format!("mov.u32 {e}, {tid};"));
    k.label("out_loop")?;
    k.line(format!("setp.ge.u32 {more}, {e}, {d};"));
    k.line(format!("@{more} bra out_done;"));
    {
        let acc: Vec<_> = (0..rows_n).map(|_| f(&mut k)).collect();
        let (pv, vv) = (f(&mut k), f(&mut k));
        let (va, off, saddr, jj, stride_bytes) =
            (rd(&mut k), r(&mut k), r(&mut k), r(&mut k), rd(&mut k));
        let (pa, pin, again) = (p(&mut k), p(&mut k), p(&mut k));
        for a in &acc {
            k.line(format!("mov.b32 {a}, 0f00000000;"));
        }
        k.line(format!("mad.lo.u32 {off}, {ulo}, {kvstride}, {e};"));
        k.line(format!("mad.lo.u32 {off}, {kvh}, {d}, {off};"));
        k.line(format!("mul.wide.u32 {va}, {off}, 4;"));
        k.line(format!("add.u64 {va}, {va}, {v};"));
        k.line(format!("mul.wide.u32 {stride_bytes}, {kvstride}, 4;"));
        k.line(format!("shl.b32 {saddr}, {ulo}, 2;"));
        k.line(format!("add.u32 {saddr}, {saddr}, {sbase};"));
        k.line(format!("mov.u32 {jj}, {ulo};"));
        // the keys every row of the tile sees run without range tests; the keys before and after them, with a test a row
        let (clo, chi, hic, stop, ahead) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        let quad: Vec<(crate::emitter::Reg, crate::emitter::Reg)> =
            (0..4).map(|_| (f(&mut k), f(&mut k))).collect();
        let vq = rd(&mut k);
        k.line(format!("mov.u32 {clo}, {};", lo[0]));
        k.line(format!("mov.u32 {chi}, 0xffffffff;"));
        for rr in 0..rows_n {
            k.line(format!("max.u32 {clo}, {clo}, {};", lo[rr]));
            k.line(format!(
                "selp.b32 {hic}, {}, 0xffffffff, {};",
                hi[rr], valid[rr]
            ));
            k.line(format!("min.u32 {chi}, {chi}, {hic};"));
        }
        k.line(format!("max.u32 {chi}, {chi}, {clo};"));
        // the tested keys end at the first multiple of four at or after `clo`, so the core's reads of four scores are aligned
        k.line(format!("add.u32 {stop}, {clo}, 3;"));
        k.line(format!("and.b32 {stop}, {stop}, 0xfffffffc;"));
        k.line(format!("min.u32 {stop}, {stop}, {uhi};"));
        let tested = |k: &mut KernelBuilder,
                      name: &str,
                      end: crate::emitter::Reg|
         -> Result<(), EmitError> {
            k.label(&format!("{name}_loop"))?;
            k.line(format!("setp.ge.u32 {again}, {jj}, {end};"));
            k.line(format!("@{again} bra {name}_done;"));
            k.line(format!("ld.global.f32 {vv}, [{va}];"));
            for rr in 0..rows_n {
                k.line(format!("setp.ge.u32 {pa}, {jj}, {};", lo[rr]));
                k.line(format!("setp.lt.and.u32 {pin}, {jj}, {}, {pa};", hi[rr]));
                k.line(format!(
                    "ld.shared.f32 {pv}, [{saddr}+{}];",
                    rr as u32 * row_bytes
                ));
                k.line(format!(
                    "@{pin} fma.rn.f32 {}, {pv}, {vv}, {};",
                    acc[rr], acc[rr]
                ));
            }
            k.line(format!("add.u32 {saddr}, {saddr}, 4;"));
            k.line(format!("add.u64 {va}, {va}, {stride_bytes};"));
            k.line(format!("add.u32 {jj}, {jj}, 1;"));
            k.line(format!("bra {name}_loop;"));
            k.label(&format!("{name}_done"))?;
            Ok(())
        };
        tested(&mut k, "pre", stop)?;
        k.label("core4_loop")?;
        k.line(format!("add.u32 {ahead}, {jj}, 4;"));
        k.line(format!("setp.gt.u32 {again}, {ahead}, {chi};"));
        k.line(format!("@{again} bra core1_loop;"));
        k.line(format!("mov.b64 {vq}, {va};"));
        for i in 0..4 {
            k.line(format!("ld.global.f32 {}, [{vq}];", quad[i].1));
            if i < 3 {
                k.line(format!("add.u64 {vq}, {vq}, {stride_bytes};"));
            }
        }
        for rr in 0..rows_n {
            k.line(format!(
                "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{saddr}+{}];",
                quad[0].0,
                quad[1].0,
                quad[2].0,
                quad[3].0,
                rr as u32 * row_bytes
            ));
            for i in 0..4 {
                k.line(format!(
                    "fma.rn.f32 {}, {}, {}, {};",
                    acc[rr], quad[i].0, quad[i].1, acc[rr]
                ));
            }
        }
        k.line(format!("shl.b64 {vq}, {stride_bytes}, 2;"));
        k.line(format!("add.u64 {va}, {va}, {vq};"));
        k.line(format!("add.u32 {saddr}, {saddr}, 16;"));
        k.line(format!("mov.u32 {jj}, {ahead};"));
        k.line("bra core4_loop;");
        k.label("core1_loop")?;
        k.line(format!("setp.ge.u32 {again}, {jj}, {chi};"));
        k.line(format!("@{again} bra core1_done;"));
        k.line(format!("ld.global.f32 {vv}, [{va}];"));
        for rr in 0..rows_n {
            k.line(format!(
                "ld.shared.f32 {pv}, [{saddr}+{}];",
                rr as u32 * row_bytes
            ));
            k.line(format!("fma.rn.f32 {}, {pv}, {vv}, {};", acc[rr], acc[rr]));
        }
        k.line(format!("add.u32 {saddr}, {saddr}, 4;"));
        k.line(format!("add.u64 {va}, {va}, {stride_bytes};"));
        k.line(format!("add.u32 {jj}, {jj}, 1;"));
        k.line("bra core1_loop;");
        k.label("core1_done")?;
        tested(&mut k, "post", uhi)?;
        let (oa, ooff) = (rd(&mut k), r(&mut k));
        for rr in 0..rows_n {
            k.line(format!(
                "mul.rn.f32 {}, {}, {};",
                acc[rr], acc[rr], inverse[rr]
            ));
            k.line(format!("add.u32 {ooff}, {}, {e};", qoff[rr]));
            k.line(format!("mul.wide.u32 {oa}, {ooff}, 4;"));
            k.line(format!("add.u64 {oa}, {oa}, {out};"));
            k.line(format!("@{} st.global.f32 [{oa}], {};", valid[rr], acc[rr]));
        }
    }
    k.line(format!("add.u32 {e}, {e}, {};", ENCODER_ATTENTION_THREADS));
    k.line("bra out_loop;");
    k.label("out_done")?;
    k.line("ret;");
    k.finish()
}

/// Builds `encoder_k_blocks_f32`: the keys `[n][kv_heads][d]` regrouped as `[kv_head][d / 4][n][4]`, so that the lanes of
/// a warp, one key each, read four consecutive head elements from consecutive 16 bytes. A copy: no value changes.
/// Parameters `k, out, n, kv_heads, d` (`d` a multiple of four); launch [`k_blocks_launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn encoder_k_blocks_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "encoder_k_blocks_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["k", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["n", "kv_heads", "d"] {
        k.param(name, ArgKind::U32)?;
    }
    let (src, dst) = (k.ld_param("k")?, k.ld_param("out")?);
    let (n, kv_heads, d) = (k.ld_param("n")?, k.ld_param("kv_heads")?, k.ld_param("d")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let (idx, total, quads, key, rest, g, kvh, off) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let past = k.reg(RegClass::Pred);
    let (sa, da) = (rd(&mut k), rd(&mut k));
    let v: Vec<_> = (0..4).map(|_| k.reg(RegClass::F32)).collect();
    k.line(format!("mov.u32 {idx}, %tid.x;"));
    k.line(format!("mov.u32 {off}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {off}, 256, {idx};"));
    k.line(format!("shr.u32 {quads}, {d}, 2;"));
    k.line(format!("mul.lo.u32 {total}, {n}, {kv_heads};"));
    k.line(format!("mul.lo.u32 {total}, {total}, {quads};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {total};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("rem.u32 {key}, {idx}, {n};"));
    k.line(format!("div.u32 {rest}, {idx}, {n};"));
    k.line(format!("rem.u32 {g}, {rest}, {quads};"));
    k.line(format!("div.u32 {kvh}, {rest}, {quads};"));
    k.line(format!("mad.lo.u32 {off}, {key}, {kv_heads}, {kvh};"));
    k.line(format!("mul.lo.u32 {off}, {off}, {d};"));
    k.line(format!("shl.b32 {g}, {g}, 2;"));
    k.line(format!("add.u32 {off}, {off}, {g};"));
    k.line(format!("mul.wide.u32 {sa}, {off}, 4;"));
    k.line(format!("add.u64 {sa}, {sa}, {src};"));
    k.line(format!("mul.wide.u32 {da}, {idx}, 16;"));
    k.line(format!("add.u64 {da}, {da}, {dst};"));
    k.line(format!(
        "ld.global.v4.f32 {{{}, {}, {}, {}}}, [{sa}];",
        v[0], v[1], v[2], v[3]
    ));
    k.line(format!(
        "st.global.v4.f32 [{da}], {{{}, {}, {}, {}}};",
        v[0], v[1], v[2], v[3]
    ));
    k.line("ret;");
    k.finish()
}

/// The launch of [`encoder_k_blocks_f32`] for `n` keys of `kv_heads` heads of `d` elements.
#[must_use]
pub fn k_blocks_launch_config(n: u32, kv_heads: u32, d: u32) -> Option<LaunchConfig> {
    let elements = u64::from(n) * u64::from(kv_heads) * u64::from(d);
    (n > 0
        && kv_heads > 0
        && d >= 4
        && d.is_multiple_of(4)
        && elements < u64::from(u32::MAX) - 1024)
        .then_some(LaunchConfig {
            grid: [u32::try_from((elements / 4).div_ceil(256)).ok()?, 1, 1],
            block: [256, 1, 1],
            dynamic_shared_bytes: 0,
        })
}

/// The launch of [`encoder_attention_tiled_f32`] for `rows` rows of `q_heads` heads.
#[must_use]
pub fn tiled_launch_config(rows: u32, q_heads: u32) -> Option<LaunchConfig> {
    (rows > 0 && rows <= TILED_MAX_KEYS && q_heads > 0).then_some(LaunchConfig {
        grid: [rows.div_ceil(TILED_ROWS), q_heads, 1],
        block: [ENCODER_ATTENTION_THREADS, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Builds `mean_rows_f32`: `dst[c]` is the mean of `src[r][c]` over `rows` rows, summed in ascending row order by
/// `add.rn` and divided by `float(rows)` by `div.rn`; one thread a column. Parameters `src, dst, rows, width`; launch
/// [`mean_launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn mean_rows_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "mean_rows_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["src", "dst"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["rows", "width"] {
        k.param(name, ArgKind::U32)?;
    }
    let (src, dst) = (k.ld_param("src")?, k.ld_param("dst")?);
    let (rows, width) = (k.ld_param("rows")?, k.ld_param("width")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let (tid, col, i) = (r(&mut k), r(&mut k), r(&mut k));
    let (past, more) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    let (acc, v, count) = (
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
    );
    let (a, stride) = (rd(&mut k), rd(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {col}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {col}, {col}, 256, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {col}, {width};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mad.wide.u32 {a}, {col}, 4, {src};"));
    k.line(format!("mul.wide.u32 {stride}, {width}, 4;"));
    k.line(format!("mov.b32 {acc}, 0f00000000;"));
    k.line(format!("mov.u32 {i}, 0;"));
    k.label("rows_loop")?;
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    k.line(format!("add.rn.f32 {acc}, {acc}, {v};"));
    k.line(format!("add.u64 {a}, {a}, {stride};"));
    k.line(format!("add.u32 {i}, {i}, 1;"));
    k.line(format!("setp.lt.u32 {more}, {i}, {rows};"));
    k.line(format!("@{more} bra rows_loop;"));
    k.line(format!("cvt.rn.f32.u32 {count}, {rows};"));
    k.line(format!("div.rn.f32 {acc}, {acc}, {count};"));
    k.line(format!("mad.wide.u32 {a}, {col}, 4, {dst};"));
    k.line(format!("st.global.f32 [{a}], {acc};"));
    k.line("ret;");
    k.finish()
}

/// The launch of `mean_rows_f32` for `width` columns.
#[must_use]
pub fn mean_launch_config(width: u32) -> Option<LaunchConfig> {
    (width > 0).then_some(LaunchConfig {
        grid: [width.div_ceil(256), 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The launch for `rows` rows of `q_heads` heads.
#[must_use]
pub fn launch_config(rows: u32, q_heads: u32) -> Option<LaunchConfig> {
    (rows > 0 && rows <= ENCODER_MAX_KEYS && q_heads > 0).then_some(LaunchConfig {
        grid: [rows, q_heads, 1],
        block: [ENCODER_ATTENTION_THREADS, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The CPU definition: one input's attention, `q` `[n][q_heads][d]`, `k` and `v` `[n][kv_heads][d]`, in
/// the kernel's accumulation order (partials by thread, folded in ascending thread order). `exp` is the host's
/// `f32::exp`, so the kernel's `ex2.approx` is held to a few ulps of it, not to its bits.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn encoder_attention_reference(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n: usize,
    q_heads: usize,
    kv_heads: usize,
    d: usize,
    causal: bool,
    radius: Option<usize>,
    scale: f32,
) -> Vec<f32> {
    let group = q_heads / kv_heads;
    let mut out = vec![0f32; n * q_heads * d];
    for row in 0..n {
        for head in 0..q_heads {
            let kvh = head / group;
            let mut hi = if causal { row + 1 } else { n };
            let mut lo = 0;
            if let Some(radius) = radius {
                lo = row.saturating_sub(radius);
                hi = hi.min(row + radius + 1);
            }
            hi = hi.min(n);
            let qv = &q[(row * q_heads + head) * d..][..d];
            let scores: Vec<f32> = (lo..hi)
                .map(|j| {
                    let kr = &k[(j * kv_heads + kvh) * d..][..d];
                    let mut acc = 0f32;
                    for t in 0..d {
                        acc = qv[t].mul_add(kr[t], acc);
                    }
                    acc * scale
                })
                .collect();
            let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|s| (s - maximum).exp()).collect();
            let sum: f32 = weights.iter().sum();
            for e in 0..d {
                let mut acc = 0f32;
                for (i, j) in (lo..hi).enumerate() {
                    acc = weights[i].mul_add(v[(j * kv_heads + kvh) * d + e], acc);
                }
                out[(row * q_heads + head) * d + e] = acc / sum;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_attention_kernels_build_for_both_targets() {
        for target in [Target::Sm86, Target::Sm121a] {
            for kernel in [
                encoder_attention_f32(target).expect("one-row kernel"),
                encoder_attention_tiled_f32(target).expect("tiled kernel"),
                encoder_k_blocks_f32(target).expect("key regrouping kernel"),
            ] {
                assert!(kernel.image.text().contains(".entry"));
            }
        }
    }

    #[test]
    fn the_tiled_launch_covers_every_row_and_stays_inside_its_shared_memory() {
        let launch = tiled_launch_config(565, 4).expect("a launch");
        assert_eq!(launch.grid, [565_u32.div_ceil(TILED_ROWS), 4, 1]);
        assert_eq!(launch.block, [ENCODER_ATTENTION_THREADS, 1, 1]);
        assert!(tiled_launch_config(TILED_MAX_KEYS, 4).is_some());
        assert!(tiled_launch_config(TILED_MAX_KEYS + 1, 4).is_none());
        assert!(tiled_launch_config(0, 4).is_none());
        const { assert!(TILED_ROWS * TILED_MAX_KEYS * 4 + TILED_ROWS * 32 <= 48 * 1024) };
    }

    #[test]
    fn the_key_regrouping_launch_needs_a_head_width_of_four_multiples() {
        let launch = k_blocks_launch_config(565, 1, 256).expect("a launch");
        assert_eq!(launch.grid, [(565 * 64_u32).div_ceil(256), 1, 1]);
        assert!(k_blocks_launch_config(565, 1, 70).is_none());
        assert!(k_blocks_launch_config(0, 1, 256).is_none());
    }
}
