// =============================================================================
// File: attention_prep.rs
// Description: One kernel for the work an attention layer does between its products and its attention: the split of
//              the query product into query and gate, the head norms of the queries and the keys, the rotary of both
//              and the append of the rotated keys and the values to the paged f16 pools. A block is one head of one
//              token, a thread one element of a 256-wide head.
// Example: attention_prep_f16(Target::Sm86)?
// =============================================================================

//! Every output has the bits of the kernels it replaces, `split_query_gate_f32`, two `rms_norm_f32`, two
//! `rotary_f32` and `kv_append_f16`, one after another: the norm sums `x^2` in the order of
//! [`super::rms_norm`] (a head of 256 is one element a thread; the three zero squares of its other unrolled loads are
//! added all the same), the normed element is `(x * inverse) * gain`, and the rotary of `(lo, hi)` by `(c, s)` is the
//! `mul.rn` / `sub.rn` / `add.rn` of [`super::rotary`] on the normed values, which the block exchanges through
//! shared memory.
//!
//! Launch: block `(256, 1, 1)`, grid `(m * (q_heads + kv_heads), 1, 1)` ([`launch_config`]); the head is 256 wide.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// The width of a head the kernel works on.
pub const HEAD_WIDTH: u32 = 256;

/// Builds `attention_prep_f16` for `target`. Parameters `qfull, qrow, qgate, kproj, vproj, q_gain, k_gain, cos, sin,
/// positions, k_pool, v_pool, table, q_heads, kv_heads, half, block_positions, max_blocks, eps`: `qfull` is the query
/// product (`[token][q_head][2][256]`), `qrow` and `qgate` receive the normed, rotated queries and the gates, `kproj`
/// and `vproj` are the key and value products (`[token][kv_head][256]`, read only), the pools are those of
/// `kv_append_f16`.
///
/// # Errors
/// Only a builder error.
pub fn attention_prep_f16(target: Target) -> Result<PtxKernel, EmitError> {
    attention_prep(target, false)
}

/// Builds `attention_prep_e4m3` for `target`: [`attention_prep_f16`] over pools of E4M3 codes, a byte an element in
/// the same `[block][kv_head][slot][256]` layout ([`super::kv_e4m3::block_bytes`]), each element the code of
/// `x / scale` under its layer's static scale ([`super::kv_e4m3::kv_code`], as `kv_append_e4m3` writes it), the
/// scales `k_scale, v_scale` appended after `eps`. Every other output has the f16 kernel's bits.
///
/// # Errors
/// Only a builder error.
pub fn attention_prep_e4m3(target: Target) -> Result<PtxKernel, EmitError> {
    attention_prep(target, true)
}

#[allow(clippy::too_many_lines)]
fn attention_prep(target: Target, codes: bool) -> Result<PtxKernel, EmitError> {
    let name = if codes {
        "attention_prep_e4m3"
    } else {
        "attention_prep_f16"
    };
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([256, 1, 1])?;
    // 32 bytes of warp sums, then the normed head
    k.shared(32 + 4 * HEAD_WIDTH, 0);
    for name in [
        "qfull",
        "qrow",
        "qgate",
        "kproj",
        "vproj",
        "q_gain",
        "k_gain",
        "cos",
        "sin",
        "positions",
        "k_pool",
        "v_pool",
        "table",
    ] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in [
        "q_heads",
        "kv_heads",
        "half",
        "block_positions",
        "max_blocks",
    ] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("eps", ArgKind::F32)?;
    if codes {
        k.param("k_scale", ArgKind::F32)?;
        k.param("v_scale", ArgKind::F32)?;
    }
    let (qfull, qrow, qgate, kproj, vproj) = (
        k.ld_param("qfull")?,
        k.ld_param("qrow")?,
        k.ld_param("qgate")?,
        k.ld_param("kproj")?,
        k.ld_param("vproj")?,
    );
    let (q_gain, k_gain, cos, sin, positions) = (
        k.ld_param("q_gain")?,
        k.ld_param("k_gain")?,
        k.ld_param("cos")?,
        k.ld_param("sin")?,
        k.ld_param("positions")?,
    );
    let (k_pool, v_pool, table) = (
        k.ld_param("k_pool")?,
        k.ld_param("v_pool")?,
        k.ld_param("table")?,
    );
    let (qh, kvh, half, bp, mb) = (
        k.ld_param("q_heads")?,
        k.ld_param("kv_heads")?,
        k.ld_param("half")?,
        k.ld_param("block_positions")?,
        k.ld_param("max_blocks")?,
    );
    let eps = k.ld_param("eps")?;
    let scales = if codes {
        Some((k.ld_param("k_scale")?, k.ld_param("v_scale")?))
    } else {
        None
    };
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);

    let (tid, lane, wid, block, heads, token, j, row, e) = (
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
    let (a, gptr) = (rd(&mut k), rd(&mut k));
    let (is_query, leader) = (p(&mut k), p(&mut k));
    let (x, gate, g) = (f(&mut k), f(&mut k), f(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("mov.u32 {block}, %ctaid.x;"));
    k.line(format!("add.u32 {heads}, {qh}, {kvh};"));
    k.line(format!("div.u32 {token}, {block}, {heads};"));
    k.line(format!("mul.lo.u32 {j}, {token}, {heads};"));
    k.line(format!("sub.u32 {j}, {block}, {j};"));
    k.line(format!("setp.lt.u32 {is_query}, {j}, {qh};"));
    k.line(format!("@!{is_query} bra key_load;"));
    // a query head: its `[2][256]` slab holds the query, then the gate
    k.line(format!("mad.lo.u32 {row}, {token}, {qh}, {j};"));
    k.line(format!("mul.lo.u32 {e}, {row}, {};", 2 * HEAD_WIDTH));
    k.line(format!("add.u32 {e}, {e}, {tid};"));
    k.line(format!("mad.wide.u32 {a}, {e}, 4, {qfull};"));
    k.line(format!("ld.global.f32 {x}, [{a}];"));
    k.line(format!("ld.global.f32 {gate}, [{a}+{}];", 4 * HEAD_WIDTH));
    k.line(format!("mad.lo.u32 {e}, {row}, {HEAD_WIDTH}, {tid};"));
    k.line(format!("mad.wide.u32 {a}, {e}, 4, {qgate};"));
    k.line(format!("st.global.f32 [{a}], {gate};"));
    k.line(format!("mov.b64 {gptr}, {q_gain};"));
    k.line("bra loaded;");
    k.label("key_load")?;
    k.line(format!("sub.u32 {j}, {j}, {qh};"));
    k.line(format!("mad.lo.u32 {row}, {token}, {kvh}, {j};"));
    k.line(format!("mad.lo.u32 {e}, {row}, {HEAD_WIDTH}, {tid};"));
    k.line(format!("mad.wide.u32 {a}, {e}, 4, {kproj};"));
    k.line(format!("ld.global.f32 {x}, [{a}];"));
    k.line(format!("mov.b64 {gptr}, {k_gain};"));
    k.label("loaded")?;
    k.line(format!("mad.wide.u32 {a}, {tid}, 4, {gptr};"));
    k.line(format!("ld.global.f32 {g}, [{a}];"));

    // the norm, as rms_norm_f32: the square of the thread's element, three zero squares, the warp's butterfly, the eight
    // warp sums in ascending order
    let (acc, sq, zero) = (f(&mut k), f(&mut k), f(&mut k));
    k.line(format!("mov.b32 {acc}, 0f00000000;"));
    k.line(format!("mov.b32 {zero}, 0f00000000;"));
    k.line(format!("mul.rn.f32 {sq}, {x}, {x};"));
    k.line(format!("add.rn.f32 {acc}, {acc}, {sq};"));
    for _ in 0..3 {
        k.line(format!("mul.rn.f32 {sq}, {zero}, {zero};"));
        k.line(format!("add.rn.f32 {acc}, {acc}, {sq};"));
    }
    let (bits, other_bits, other) = (r(&mut k), r(&mut k), f(&mut k));
    for offset in [16, 8, 4, 2, 1] {
        k.line(format!("mov.b32 {bits}, {acc};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {other}, {other_bits};"));
        k.line(format!("add.rn.f32 {acc}, {acc}, {other};"));
    }
    let (saddr, soff, taddr) = (rd(&mut k), r(&mut k), rd(&mut k));
    k.line(format!("setp.eq.u32 {leader}, {lane}, 0;"));
    k.line(format!("shl.b32 {soff}, {wid}, 2;"));
    k.line(format!("mov.u64 {saddr}, smem;"));
    k.line(format!("cvt.u64.u32 {taddr}, {soff};"));
    k.line(format!("add.u64 {saddr}, {saddr}, {taddr};"));
    k.line(format!("@{leader} st.shared.f32 [{saddr}], {acc};"));
    k.line("bar.sync 0;");
    let (total, v) = (f(&mut k), f(&mut k));
    k.line(format!("mov.u64 {saddr}, smem;"));
    k.line(format!("mov.b32 {total}, 0f00000000;"));
    for word in 0..8 {
        k.line(format!("ld.shared.f32 {v}, [{saddr}+{}];", word * 4));
        k.line(format!("add.rn.f32 {total}, {total}, {v};"));
    }
    let (wf, mean, root, inverse, y) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k), f(&mut k));
    k.line(format!(
        "mov.b32 {wf}, 0f{:08X};",
        (HEAD_WIDTH as f32).to_bits()
    ));
    k.line(format!("div.rn.f32 {mean}, {total}, {wf};"));
    k.line(format!("add.rn.f32 {mean}, {mean}, {eps};"));
    k.line(format!("sqrt.rn.f32 {root}, {mean};"));
    k.line(format!("div.rn.f32 {inverse}, 0f3F800000, {root};"));
    k.line(format!("mul.rn.f32 {y}, {x}, {inverse};"));
    k.line(format!("mul.rn.f32 {y}, {y}, {g};"));

    // the normed head to shared memory, for the pairs of the rotary
    let (hbase, hslot) = (rd(&mut k), rd(&mut k));
    k.line(format!("mov.u64 {hbase}, smem;"));
    k.line(format!("add.u64 {hbase}, {hbase}, 32;"));
    k.line(format!("mad.wide.u32 {hslot}, {tid}, 4, {hbase};"));
    k.line(format!("st.shared.f32 [{hslot}], {y};"));
    k.line("bar.sync 0;");
    let (twice, pos, tab, partner) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (rotates, passes, writes) = (p(&mut k), p(&mut k), p(&mut k));
    let (c, s, hi, o_lo, o_hi, t0, t1) = (
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
    );
    k.line(format!("shl.b32 {twice}, {half}, 1;"));
    k.line(format!("setp.lt.u32 {rotates}, {tid}, {half};"));
    k.line(format!("setp.ge.u32 {passes}, {tid}, {twice};"));
    k.line(format!("or.pred {writes}, {rotates}, {passes};"));
    k.line(format!("mad.wide.u32 {a}, {token}, 4, {positions};"));
    k.line(format!("ld.global.u32 {pos}, [{a}];"));
    k.line(format!("mov.b32 {c}, 0f00000000;"));
    k.line(format!("mov.b32 {s}, 0f00000000;"));
    k.line(format!("mov.b32 {hi}, 0f00000000;"));
    k.line(format!("mad.lo.u32 {tab}, {pos}, {half}, {tid};"));
    k.line(format!("@{rotates} mad.wide.u32 {a}, {tab}, 4, {cos};"));
    k.line(format!("@{rotates} ld.global.f32 {c}, [{a}];"));
    k.line(format!("@{rotates} mad.wide.u32 {a}, {tab}, 4, {sin};"));
    k.line(format!("@{rotates} ld.global.f32 {s}, [{a}];"));
    k.line(format!("add.u32 {partner}, {tid}, {half};"));
    k.line(format!(
        "@{rotates} mad.wide.u32 {a}, {partner}, 4, {hbase};"
    ));
    k.line(format!("@{rotates} ld.shared.f32 {hi}, [{a}];"));
    // (lo, hi) -> (lo c - hi s, lo s + hi c), each product a mul.rn and each sum never fused
    k.line(format!("mul.rn.f32 {t0}, {y}, {c};"));
    k.line(format!("mul.rn.f32 {t1}, {hi}, {s};"));
    k.line(format!("sub.rn.f32 {o_lo}, {t0}, {t1};"));
    k.line(format!("mul.rn.f32 {t0}, {y}, {s};"));
    k.line(format!("mul.rn.f32 {t1}, {hi}, {c};"));
    k.line(format!("add.rn.f32 {o_hi}, {t0}, {t1};"));
    // the element this thread writes: the rotated low half, or the normed element past the rotary
    let first = f(&mut k);
    k.line(format!("mov.b32 {first}, {y};"));
    k.line(format!("@{rotates} mov.b32 {first}, {o_lo};"));
    k.line(format!("@!{is_query} bra key_store;"));
    k.line(format!("mad.lo.u32 {e}, {row}, {HEAD_WIDTH}, {tid};"));
    k.line(format!("mad.wide.u32 {a}, {e}, 4, {qrow};"));
    k.line(format!("@{writes} st.global.f32 [{a}], {first};"));
    k.line(format!("add.u32 {e}, {e}, {half};"));
    k.line(format!("mad.wide.u32 {a}, {e}, 4, {qrow};"));
    k.line(format!("@{rotates} st.global.f32 [{a}], {o_hi};"));
    k.line("ret;");

    // a key head: the rotated key and the value rounded to f16 into the pools, as kv_append_f16
    k.label("key_store")?;
    let (blk, slot, idx) = (r(&mut k), r(&mut k), r(&mut k));
    let (b2, ofs) = (rd(&mut k), rd(&mut k));
    let (h0, h1) = (k.reg(RegClass::B16), k.reg(RegClass::B16));
    k.line(format!("div.u32 {blk}, {pos}, {bp};"));
    k.line(format!("mul.lo.u32 {slot}, {blk}, {bp};"));
    k.line(format!("sub.u32 {slot}, {pos}, {slot};"));
    k.line(format!("mad.lo.u32 {blk}, {token}, {mb}, {blk};"));
    k.line(format!("mad.wide.u32 {a}, {blk}, 4, {table};"));
    k.line(format!("ld.global.u32 {blk}, [{a}];"));
    // pool element ((block * kv_heads + head) * bp + slot) * 256 + d
    k.line(format!("mad.lo.u32 {idx}, {blk}, {kvh}, {j};"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, {bp}, {slot};"));
    k.line(format!("mul.wide.u32 {b2}, {idx}, {HEAD_WIDTH};"));
    if let Some((k_scale, v_scale)) = scales {
        // a byte an element: the code of `x / scale` of the value, the key's first element and its rotated partner
        let (q, code) = (f(&mut k), r(&mut k));
        k.line(format!("mad.lo.u32 {e}, {row}, {HEAD_WIDTH}, {tid};"));
        k.line(format!("mad.wide.u32 {a}, {e}, 4, {vproj};"));
        k.line(format!("ld.global.f32 {v}, [{a}];"));
        k.line(format!("div.rn.f32 {q}, {v}, {v_scale};"));
        super::kv_e4m3::emit_e4m3_encode(&mut k, code, q);
        k.line(format!("cvt.u64.u32 {ofs}, {tid};"));
        k.line(format!("add.u64 {a}, {b2}, {ofs};"));
        k.line(format!("add.u64 {a}, {a}, {v_pool};"));
        k.line(format!("st.global.u8 [{a}], {code};"));
        k.line(format!("div.rn.f32 {q}, {first}, {k_scale};"));
        super::kv_e4m3::emit_e4m3_encode(&mut k, code, q);
        k.line(format!("add.u64 {a}, {b2}, {ofs};"));
        k.line(format!("add.u64 {a}, {a}, {k_pool};"));
        k.line(format!("@{writes} st.global.u8 [{a}], {code};"));
        k.line(format!("div.rn.f32 {q}, {o_hi}, {k_scale};"));
        super::kv_e4m3::emit_e4m3_encode(&mut k, code, q);
        k.line(format!("cvt.u64.u32 {ofs}, {half};"));
        k.line(format!("add.u64 {a}, {a}, {ofs};"));
        k.line(format!("@{rotates} st.global.u8 [{a}], {code};"));
        k.line("ret;");
        return k.finish();
    }
    k.line(format!("shl.b64 {b2}, {b2}, 1;"));
    // the value of this thread's element
    k.line(format!("mad.lo.u32 {e}, {row}, {HEAD_WIDTH}, {tid};"));
    k.line(format!("mad.wide.u32 {a}, {e}, 4, {vproj};"));
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    k.line(format!("cvt.rn.f16.f32 {h0}, {v};"));
    k.line(format!("mul.wide.u32 {ofs}, {tid}, 2;"));
    k.line(format!("add.u64 {a}, {b2}, {ofs};"));
    k.line(format!("add.u64 {a}, {a}, {v_pool};"));
    k.line(format!("st.global.b16 [{a}], {h0};"));
    k.line(format!("cvt.rn.f16.f32 {h0}, {first};"));
    k.line(format!("add.u64 {a}, {b2}, {ofs};"));
    k.line(format!("add.u64 {a}, {a}, {k_pool};"));
    k.line(format!("@{writes} st.global.b16 [{a}], {h0};"));
    k.line(format!("cvt.rn.f16.f32 {h1}, {o_hi};"));
    k.line(format!("mul.wide.u32 {ofs}, {half}, 2;"));
    k.line(format!("add.u64 {a}, {a}, {ofs};"));
    k.line(format!("@{rotates} st.global.b16 [{a}], {h1};"));
    k.line("ret;");
    k.finish()
}

/// The launch of `attention_prep_f16` for `m` tokens of `q_heads` query and `kv_heads` key heads.
#[must_use]
pub fn launch_config(m: u32, q_heads: u32, kv_heads: u32) -> Option<LaunchConfig> {
    let blocks = u64::from(m) * u64::from(q_heads + kv_heads);
    (blocks > 0 && blocks <= u64::from(u32::MAX)).then(|| LaunchConfig {
        grid: [u32::try_from(blocks).unwrap_or(u32::MAX), 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kernel_builds_for_every_target_with_its_parameters() {
        for target in [Target::Sm86, Target::Sm121a] {
            let kernel = attention_prep_f16(target).unwrap();
            assert_eq!(kernel.descriptor.name, "attention_prep_f16");
            assert_eq!(kernel.descriptor.args.len(), 19);
            assert_eq!(kernel.descriptor.bounds.exact_block, Some([256, 1, 1]));
            let codes = attention_prep_e4m3(target).unwrap();
            assert_eq!(codes.descriptor.name, "attention_prep_e4m3");
            assert_eq!(codes.descriptor.args.len(), 21);
            assert!(codes.image.text().contains("st.global.u8"));
            assert!(!codes.image.text().contains("st.global.b16"));
        }
    }

    #[test]
    fn a_block_is_a_head_of_a_token() {
        assert_eq!(launch_config(1, 6, 1).unwrap().grid, [7, 1, 1]);
        assert_eq!(launch_config(8, 6, 1).unwrap().grid, [56, 1, 1]);
        assert!(launch_config(0, 6, 1).is_none());
    }
}
