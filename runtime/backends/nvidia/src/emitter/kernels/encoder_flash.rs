// =============================================================================
// File: encoder_flash.rs
// Description: Tiled whole-input attention for encoders on the matrix unit: the keys and values of an input in half
//              precision, a tile of 64 query rows a block, QK^T and P V as `mma.m16n8k16.f16` with an online softmax
//              over key tiles, causal, bidirectional or inside a sliding radius, grouped key/value heads, head widths
//              64, 80, 128, 256 and 512 (a head wider than 128 is cut into output slices of 128 columns).
// Example: encoder_flash_attention_f16(Target::Sm121a, 128)?
// =============================================================================

//! **Arithmetic.** Queries, keys and values are `f32` values rounded to nearest-even `f16` (by
//! [`f32_to_f16_rows`]); `S = Q K^T` is accumulated in `f32` by the matrix unit over `head_dim` in 16-element
//! steps; the score is `S * scale * log2(e)`; a row's running maximum, running sum and output follow the usual online
//! softmax over key tiles of 64, the probabilities rounded to `f16` as they enter `P V` (`f32` accumulation), the
//! output divided by the sum at the end. It agrees with [`super::encoder_attention::encoder_attention_reference`]
//! to the rounding of the half operands (about `2^-11` relative per product), not bit for bit; a row's bits depend on
//! its own input alone (a row's result never depends on the other query rows of its block, or on the number of
//! inputs a call carries).
//!
//! **Layout.** `q` `[row][q_heads][head_dim]`, `k`/`v` `[row][kv_heads][head_dim]` as `f16` (two bytes), `out` `f32`
//! `[row][q_heads][head_dim]`. Launch [`flash_launch_config`]: block `(128, 1, 1)`, grid `(ceil(rows / 64), q_heads, slices)` with
//! `slices` = [`flash_slices`] (1 up to a head of 128 columns, `head_dim / 128` above: the launch config's z is 1, the
//! caller sets it). **Wide heads.** Block `(q, h, z)` scores `Q K^T` over the whole head in chunks of 128 columns (a key chunk
//! staged with `cp.async`, its query fragments read from global memory, the `mma` accumulating into the same score registers)
//! and accumulates only the output columns `[128 z, 128 z + 128)`; every slice of a row computes the same softmax.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Query rows a block covers.
pub const FLASH_BLOCK_ROWS: u32 = 64;
/// Keys a tile covers.
const KEY_TILE: u32 = 64;

/// Builds `f32_to_f16_rows`: `out[i] = f16(x[i])` for `n` elements. Parameters `x, out, n`; block 256.
///
/// # Errors
/// Only a builder error.
pub fn f32_to_f16_rows(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "f32_to_f16_rows")?;
    k.exact_block([256, 1, 1])?;
    for name in ["x", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("n", ArgKind::U32)?;
    let (x, out, n) = (k.ld_param("x")?, k.ld_param("out")?, k.ld_param("n")?);
    let (tid, idx) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    let (past, a, v) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::B64),
        k.reg(RegClass::F32),
    );
    let h = k.reg(RegClass::B16);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, 256, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {n};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 4, {x};"));
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    k.line(format!("cvt.rn.f16.f32 {h}, {v};"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 2, {out};"));
    k.line(format!("st.global.b16 [{a}], {h};"));
    k.line("ret;");
    k.finish()
}

/// The launch of `f32_to_f16_rows` for `n` elements.
#[must_use]
pub fn convert_launch_config(n: u32) -> Option<LaunchConfig> {
    (n > 0).then_some(LaunchConfig {
        grid: [n.div_ceil(256), 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The launch of the flash kernel for `rows` rows of `q_heads` heads.
#[must_use]
pub fn flash_launch_config(rows: u32, q_heads: u32) -> Option<LaunchConfig> {
    (rows > 0 && q_heads > 0).then_some(LaunchConfig {
        grid: [rows.div_ceil(FLASH_BLOCK_ROWS), q_heads, 1],
        block: [128, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Whether [`encoder_flash_attention_f16`] is built for heads of `head_dim`.
#[must_use]
pub const fn flash_supports(head_dim: u32) -> bool {
    head_dim == 64 || head_dim == 80 || head_dim == 128 || head_dim == 256 || head_dim == 512
}

/// Output slices of 128 columns a head of `head_dim` is cut into (grid z).
#[must_use]
pub const fn flash_slices(head_dim: u32) -> u32 {
    if head_dim > 128 { head_dim / 128 } else { 1 }
}

/// Builds `encoder_flash_attention_f16` for heads of `head_dim` (64, 80, 128, 256 or 512). Parameters `q, k, v` (`f16`), `out`
/// (`f32`), `n`, `q_heads`, `kv_heads`, `causal`, `radius` (`u32::MAX` for none), `scale` (`f32`), `first`.
///
/// **A pass of a longer input.** The call's query rows are the input's positions `first..n` (`q` and `out` hold `n - first`
/// rows), its keys and values the positions `0..n`. A block covers the positions `first + 64 x` on, so with `first` a
/// multiple of [`FLASH_BLOCK_ROWS`] a row's block, its key tiles and its masks are those of the same position in one pass
/// of the whole input, and its bits are that pass's (`first` 0 is one pass).
///
/// # Errors
/// [`EmitError::BadOperand`] for another head width, or a builder error.
pub fn encoder_flash_attention_f16(target: Target, head_dim: u32) -> Result<PtxKernel, EmitError> {
    encoder_flash_attention(target, head_dim, false)
}

/// [`encoder_flash_attention_f16`] storing its output rounded to `f16` (`cvt.rn.f16.f32` of the value the `f32` kernel
/// stores, which is what `f32_to_f16_rows` would make of it): `encoder_flash_attention_f16_d{head_dim}_h`, the same
/// parameters with `out` a half buffer, the next product's input.
///
/// # Errors
/// [`EmitError::BadOperand`] for another head width, or a builder error.
pub fn encoder_flash_attention_f16_half_out(
    target: Target,
    head_dim: u32,
) -> Result<PtxKernel, EmitError> {
    encoder_flash_attention(target, head_dim, true)
}

#[allow(clippy::too_many_lines)]
fn encoder_flash_attention(
    target: Target,
    head_dim: u32,
    half_out: bool,
) -> Result<PtxKernel, EmitError> {
    if !flash_supports(head_dim) {
        return Err(EmitError::BadOperand(
            "head_dim must be 64, 80, 128, 256 or 512",
        ));
    }
    let d = head_dim;
    let w = d.min(128);
    let nch = d / w;
    let ksteps = w / 16;
    let ntiles_d = w / 8;
    let pitch = w * 2 + 16;
    let tile_bytes = KEY_TILE * pitch;
    let mut k = KernelBuilder::new(
        target,
        &format!(
            "encoder_flash_attention_f16_d{d}{}",
            if half_out { "_h" } else { "" }
        ),
    )?;
    k.exact_block([128, 1, 1])?;
    k.shared(2 * tile_bytes, 0);
    for name in ["q", "k", "v", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["n", "q_heads", "kv_heads", "causal", "radius"] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("scale", ArgKind::F32)?;
    k.param("first", ArgKind::U32)?;
    let (q, kp, vp, out) = (
        k.ld_param("q")?,
        k.ld_param("k")?,
        k.ld_param("v")?,
        k.ld_param("out")?,
    );
    let (n, q_heads, kv_heads, causal, radius) = (
        k.ld_param("n")?,
        k.ld_param("q_heads")?,
        k.ld_param("kv_heads")?,
        k.ld_param("causal")?,
        k.ld_param("radius")?,
    );
    let scale = k.ld_param("scale")?;
    let first = k.ld_param("first")?;
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);

    let (tid, lane, wid, g, t) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (qblk, head, group, kvh) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {g}, {lane}, 2;"));
    k.line(format!("and.b32 {t}, {lane}, 3;"));
    k.line(format!("mov.u32 {qblk}, %ctaid.x;"));
    k.line(format!("mov.u32 {head}, %ctaid.y;"));
    k.line(format!("div.u32 {group}, {q_heads}, {kv_heads};"));
    k.line(format!("div.u32 {kvh}, {head}, {group};"));
    let (row_base, row0, row1, n_less, tmp, tmp2) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    k.line(format!("sub.u32 {n_less}, {n}, 1;"));
    k.line(format!(
        "mad.lo.u32 {row_base}, {qblk}, {KEY_TILE}, {first};"
    ));
    k.line(format!("mad.lo.u32 {row_base}, {wid}, 16, {row_base};"));
    k.line(format!("add.u32 {row0}, {row_base}, {g};"));
    k.line(format!("add.u32 {row1}, {row0}, 8;"));
    // Q fragments, rows clamped to the input
    let afr: Vec<[Reg; 4]> = (0..ksteps)
        .map(|_| [r(&mut k), r(&mut k), r(&mut k), r(&mut k)])
        .collect();
    let (qa0, qa1) = (rd(&mut k), rd(&mut k));
    let zslice = if nch > 1 { r(&mut k) } else { qa0 };
    if nch > 1 {
        k.line(format!("mov.u32 {zslice}, %ctaid.z;"));
    }
    {
        let (c0, c1, a0, a1) = (r(&mut k), r(&mut k), qa0, qa1);
        k.line(format!("min.u32 {c0}, {row0}, {n_less};"));
        k.line(format!("min.u32 {c1}, {row1}, {n_less};"));
        for (c, a) in [(c0, a0), (c1, a1)] {
            // the call's own row of the position
            k.line(format!("sub.u32 {c}, {c}, {first};"));
            k.line(format!("mad.lo.u32 {tmp}, {c}, {q_heads}, {head};"));
            k.line(format!("mul.lo.u32 {tmp}, {tmp}, {d};"));
            k.line(format!("mad.lo.u32 {tmp}, {t}, 2, {tmp};"));
            k.line(format!("mad.wide.u32 {a}, {tmp}, 2, {q};"));
        }
    }
    let load_q = |k: &mut KernelBuilder, chunk: u32| {
        for (ks, f) in afr.iter().enumerate() {
            let off = ks as u32 * 32 + chunk * w * 2;
            k.line(format!("ld.global.b32 {}, [{qa0}+{off}];", f[0]));
            k.line(format!("ld.global.b32 {}, [{qa1}+{off}];", f[1]));
            k.line(format!("ld.global.b32 {}, [{qa0}+{}];", f[2], off + 16));
            k.line(format!("ld.global.b32 {}, [{qa1}+{}];", f[3], off + 16));
        }
    };
    if nch == 1 {
        load_q(&mut k, 0);
    }
    // the keys this block's rows see: [key_lo, key_hi)
    let (blk_lo, blk_hi, key_lo, key_hi) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (windowed, is_causal, behind) = (p(&mut k), p(&mut k), p(&mut k));
    k.line(format!("mad.lo.u32 {blk_lo}, {qblk}, {KEY_TILE}, {first};"));
    k.line(format!("add.u32 {blk_hi}, {blk_lo}, {};", KEY_TILE - 1));
    k.line(format!("min.u32 {blk_hi}, {blk_hi}, {n_less};"));
    k.line(format!("mov.u32 {key_lo}, 0;"));
    k.line(format!("mov.u32 {key_hi}, {n};"));
    k.line(format!("setp.ne.u32 {is_causal}, {causal}, 0;"));
    k.line(format!("@{is_causal} add.u32 {key_hi}, {blk_hi}, 1;"));
    k.line(format!("setp.ne.u32 {windowed}, {radius}, 0xffffffff;"));
    k.line(format!("@{windowed} sub.u32 {tmp}, {blk_lo}, {radius};"));
    k.line(format!(
        "setp.gt.and.u32 {behind}, {blk_lo}, {radius}, {windowed};"
    ));
    k.line(format!("@{behind} mov.u32 {key_lo}, {tmp};"));
    k.line(format!("@{windowed} add.u32 {tmp}, {blk_hi}, {radius};"));
    k.line(format!("@{windowed} add.u32 {tmp}, {tmp}, 1;"));
    k.line(format!("@{windowed} min.u32 {key_hi}, {key_hi}, {tmp};"));
    k.line(format!("min.u32 {key_hi}, {key_hi}, {n};"));
    let tile = r(&mut k);
    k.line(format!("shr.u32 {tile}, {key_lo}, 6;"));
    k.line(format!("shl.b32 {tile}, {tile}, 6;"));

    // ---- state: output, running maximum and sum ----
    let o: Vec<[Reg; 4]> = (0..ntiles_d)
        .map(|_| [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)])
        .collect();
    for c in &o {
        for reg in c {
            k.line(format!("mov.b32 {reg}, 0f00000000;"));
        }
    }
    let (m0, m1, l0, l1) = (fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k));
    k.line(format!("mov.b32 {m0}, 0fFF800000;"));
    k.line(format!("mov.b32 {m1}, 0fFF800000;"));
    k.line(format!("mov.b32 {l0}, 0f00000000;"));
    k.line(format!("mov.b32 {l1}, 0f00000000;"));
    let sbase = r(&mut k);
    k.line(format!("mov.u32 {sbase}, smem;"));
    let vbase = r(&mut k);
    k.line(format!("add.u32 {vbase}, {sbase}, {tile_bytes};"));
    // scores in the exp2 domain
    let scale2 = fr(&mut k);
    k.line(format!("mul.rn.f32 {scale2}, {scale}, 0f3FB8AA3B;"));
    let s: Vec<[Reg; 4]> = (0..8)
        .map(|_| [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)])
        .collect();
    let pfr: Vec<[Reg; 4]> = (0..4)
        .map(|_| [r(&mut k), r(&mut k), r(&mut k), r(&mut k)])
        .collect();
    let (more, mask_needed) = (p(&mut k), p(&mut k));
    let bfr = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
    let zero4 = [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)];
    for z in zero4 {
        k.line(format!("mov.b32 {z}, 0f00000000;"));
    }
    let (bits, other_bits, other) = (r(&mut k), r(&mut k), fr(&mut k));

    k.label("TILES")?;
    k.line(format!("setp.ge.u32 {more}, {tile}, {key_hi};"));
    k.line(format!("@{more} bra FINISH;"));
    // ---- load the key and value tiles, S = Q K^T over the head width in chunks of 128 ----
    {
        let pieces_per_tile = KEY_TILE * w / 8; // 16-byte pieces
        let per_thread = pieces_per_tile / 128;
        let (piece, key, part, kr, dst, wide) = (
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            rd(&mut k),
        );
        let (src_k, src_v) = (rd(&mut k), rd(&mut k));
        let kaddr = r(&mut k);
        for chunk in 0..nch {
            if chunk > 0 {
                k.line("bar.sync 0;");
            }
            for j in 0..per_thread {
                k.line(format!("add.u32 {piece}, {tid}, {};", 128 * j));
                if (w / 8).is_power_of_two() {
                    k.line(format!(
                        "shr.u32 {key}, {piece}, {};",
                        (w / 8).trailing_zeros()
                    ));
                    k.line(format!("and.b32 {part}, {piece}, {};", w / 8 - 1));
                } else {
                    k.line(format!("div.u32 {key}, {piece}, {};", w / 8));
                    k.line(format!("rem.u32 {part}, {piece}, {};", w / 8));
                }
                k.line(format!("add.u32 {kr}, {tile}, {key};"));
                // a key row past the input wraps to a live one (masked by index below)
                k.line(format!("rem.u32 {kr}, {kr}, {n};"));
                k.line(format!("mad.lo.u32 {kr}, {kr}, {kv_heads}, {kvh};"));
                k.line(format!("mul.lo.u32 {kr}, {kr}, {d};"));
                k.line(format!("mad.lo.u32 {kr}, {part}, 8, {kr};"));
                if nch == 1 {
                    k.line(format!("mul.wide.u32 {wide}, {kr}, 2;"));
                    k.line(format!("add.u64 {src_k}, {wide}, {kp};"));
                    k.line(format!("add.u64 {src_v}, {wide}, {vp};"));
                    k.line(format!("mad.lo.u32 {dst}, {key}, {pitch}, {sbase};"));
                    k.line(format!("mad.lo.u32 {dst}, {part}, 16, {dst};"));
                    k.line(format!("cp.async.cg.shared.global [{dst}], [{src_k}], 16;"));
                    k.line(format!("add.u32 {dst}, {dst}, {tile_bytes};"));
                    k.line(format!("cp.async.cg.shared.global [{dst}], [{src_v}], 16;"));
                } else {
                    k.line(format!("mad.lo.u32 {dst}, {key}, {pitch}, {sbase};"));
                    k.line(format!("mad.lo.u32 {dst}, {part}, 16, {dst};"));
                    k.line(format!("add.u32 {tmp}, {kr}, {};", chunk * w));
                    k.line(format!("mul.wide.u32 {wide}, {tmp}, 2;"));
                    k.line(format!("add.u64 {src_k}, {wide}, {kp};"));
                    k.line(format!("cp.async.cg.shared.global [{dst}], [{src_k}], 16;"));
                    if chunk == 0 {
                        k.line(format!("mad.lo.u32 {tmp}, {zslice}, {w}, {kr};"));
                        k.line(format!("mul.wide.u32 {wide}, {tmp}, 2;"));
                        k.line(format!("add.u64 {src_v}, {wide}, {vp};"));
                        k.line(format!("add.u32 {dst}, {dst}, {tile_bytes};"));
                        k.line(format!("cp.async.cg.shared.global [{dst}], [{src_v}], 16;"));
                    }
                }
            }
            k.line("cp.async.commit_group;");
            k.line("cp.async.wait_group 0;");
            k.line("bar.sync 0;");
            if chunk == 0 {
                for c in &s {
                    for reg in c {
                        k.line(format!("mov.b32 {reg}, 0f00000000;"));
                    }
                }
            }
            if nch > 1 {
                load_q(&mut k, chunk);
            }
            k.line(format!("mad.lo.u32 {kaddr}, {g}, {pitch}, {sbase};"));
            k.line(format!("mad.lo.u32 {kaddr}, {t}, 4, {kaddr};"));
            for ks in 0..ksteps {
                for (nt, c) in s.iter().enumerate() {
                    let off = nt as u32 * 8 * pitch + ks * 32;
                    k.line(format!("ld.shared.b32 {}, [{kaddr}+{off}];", bfr[0]));
                    k.line(format!("ld.shared.b32 {}, [{kaddr}+{}];", bfr[1], off + 16));
                    k.mma_f16_m16n8k16_to(*c, afr[ks as usize], [bfr[0], bfr[1]], *c)?;
                }
            }
        }
    }
    // scores times scale * log2(e)
    for c in &s {
        for reg in c {
            k.line(format!("mul.rn.f32 {reg}, {reg}, {scale2};"));
        }
    }
    // ---- masks, only where a tile is not wholly inside every row's range ----
    {
        // inside = tile + 64 <= n && (!causal || tile + 63 <= blk_lo) && (!windowed || (tile + radius >= blk_hi
        //          && tile + 63 <= blk_lo + radius))
        let (inner, c1) = (p(&mut k), p(&mut k));
        k.line(format!("add.u32 {tmp}, {tile}, {};", KEY_TILE));
        k.line(format!("setp.le.u32 {inner}, {tmp}, {n};"));
        k.line(format!("add.u32 {tmp}, {tile}, {};", KEY_TILE - 1));
        k.line(format!("setp.le.u32 {c1}, {tmp}, {blk_lo};"));
        k.line(format!("@{is_causal} and.pred {inner}, {inner}, {c1};"));
        k.line(format!("@{windowed} add.u32 {tmp2}, {tile}, {radius};"));
        k.line(format!("@{windowed} setp.ge.u32 {c1}, {tmp2}, {blk_hi};"));
        k.line(format!("@{windowed} and.pred {inner}, {inner}, {c1};"));
        k.line(format!("@{windowed} add.u32 {tmp2}, {blk_lo}, {radius};"));
        k.line(format!("@{windowed} setp.le.u32 {c1}, {tmp}, {tmp2};"));
        k.line(format!("@{windowed} and.pred {inner}, {inner}, {c1};"));
        k.line(format!("not.pred {mask_needed}, {inner};"));
        k.line(format!("@!{mask_needed} bra MASK_DONE;"));
        let (key_col, bad, ok, rowv, lim) = (r(&mut k), p(&mut k), p(&mut k), r(&mut k), r(&mut k));
        for (nt, c) in s.iter().enumerate() {
            for (i, reg) in c.iter().enumerate() {
                k.line(format!("mad.lo.u32 {key_col}, {t}, 2, {tile};"));
                k.line(format!(
                    "add.u32 {key_col}, {key_col}, {};",
                    nt as u32 * 8 + (i as u32 & 1)
                ));
                k.line(format!(
                    "mov.u32 {rowv}, {};",
                    if i < 2 { row0 } else { row1 }
                ));
                // valid = key < n && (!causal || key <= row) && (!windowed || (key + radius >= row && key <= row + radius))
                k.line(format!("setp.ge.u32 {bad}, {key_col}, {n};"));
                k.line(format!("setp.gt.u32 {ok}, {key_col}, {rowv};"));
                k.line(format!("@{is_causal} or.pred {bad}, {bad}, {ok};"));
                k.line(format!("@{windowed} add.u32 {lim}, {key_col}, {radius};"));
                k.line(format!("@{windowed} setp.lt.u32 {ok}, {lim}, {rowv};"));
                k.line(format!("@{windowed} or.pred {bad}, {bad}, {ok};"));
                k.line(format!("@{windowed} add.u32 {lim}, {rowv}, {radius};"));
                k.line(format!("@{windowed} setp.gt.u32 {ok}, {key_col}, {lim};"));
                k.line(format!("@{windowed} or.pred {bad}, {bad}, {ok};"));
                k.line(format!("@{bad} mov.b32 {reg}, 0fFF800000;"));
            }
        }
        k.label("MASK_DONE")?;
    }
    // ---- online softmax ----
    let (tmax0, tmax1, mnew0, mnew1, alpha0, alpha1, msafe0, msafe1) = (
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
    );
    k.line(format!("mov.b32 {tmax0}, 0fFF800000;"));
    k.line(format!("mov.b32 {tmax1}, 0fFF800000;"));
    for c in &s {
        k.line(format!("max.f32 {tmax0}, {tmax0}, {};", c[0]));
        k.line(format!("max.f32 {tmax0}, {tmax0}, {};", c[1]));
        k.line(format!("max.f32 {tmax1}, {tmax1}, {};", c[2]));
        k.line(format!("max.f32 {tmax1}, {tmax1}, {};", c[3]));
    }
    for tm in [tmax0, tmax1] {
        for offset in [1u32, 2] {
            k.line(format!("mov.b32 {bits}, {tm};"));
            k.line(format!(
                "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("mov.b32 {other}, {other_bits};"));
            k.line(format!("max.f32 {tm}, {tm}, {other};"));
        }
    }
    let neg_inf_p = p(&mut k);
    for (tmax, m, mnew, msafe, alpha) in [
        (tmax0, m0, mnew0, msafe0, alpha0),
        (tmax1, m1, mnew1, msafe1, alpha1),
    ] {
        k.line(format!("max.f32 {mnew}, {m}, {tmax};"));
        k.line(format!("setp.eq.f32 {neg_inf_p}, {mnew}, 0fFF800000;"));
        k.line(format!(
            "selp.f32 {msafe}, 0f00000000, {mnew}, {neg_inf_p};"
        ));
        k.line(format!("sub.rn.f32 {alpha}, {m}, {msafe};"));
        k.line(format!("ex2.approx.ftz.f32 {alpha}, {alpha};"));
        k.line(format!("mov.b32 {m}, {mnew};"));
    }
    // probabilities, the running sums and the output rescaled
    for c in &s {
        for (i, reg) in c.iter().enumerate() {
            let msafe = if i < 2 { msafe0 } else { msafe1 };
            k.line(format!("sub.rn.f32 {reg}, {reg}, {msafe};"));
            k.line(format!("ex2.approx.ftz.f32 {reg}, {reg};"));
        }
    }
    k.line(format!("mul.rn.f32 {l0}, {l0}, {alpha0};"));
    k.line(format!("mul.rn.f32 {l1}, {l1}, {alpha1};"));
    for c in &s {
        k.line(format!("add.rn.f32 {l0}, {l0}, {};", c[0]));
        k.line(format!("add.rn.f32 {l0}, {l0}, {};", c[1]));
        k.line(format!("add.rn.f32 {l1}, {l1}, {};", c[2]));
        k.line(format!("add.rn.f32 {l1}, {l1}, {};", c[3]));
    }
    for c in &o {
        k.line(format!("mul.rn.f32 {}, {}, {alpha0};", c[0], c[0]));
        k.line(format!("mul.rn.f32 {}, {}, {alpha0};", c[1], c[1]));
        k.line(format!("mul.rn.f32 {}, {}, {alpha1};", c[2], c[2]));
        k.line(format!("mul.rn.f32 {}, {}, {alpha1};", c[3], c[3]));
    }
    // ---- P as half A fragments ----
    for (kk, frag) in pfr.iter().enumerate() {
        let (lo, hi) = (&s[2 * kk], &s[2 * kk + 1]);
        k.line(format!(
            "cvt.rn.f16x2.f32 {}, {}, {};",
            frag[0], lo[1], lo[0]
        ));
        k.line(format!(
            "cvt.rn.f16x2.f32 {}, {}, {};",
            frag[1], lo[3], lo[2]
        ));
        k.line(format!(
            "cvt.rn.f16x2.f32 {}, {}, {};",
            frag[2], hi[1], hi[0]
        ));
        k.line(format!(
            "cvt.rn.f16x2.f32 {}, {}, {};",
            frag[3], hi[3], hi[2]
        ));
    }
    // ---- O += P V ----
    {
        let (m, rr, vaddr, base) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        k.line(format!("shr.u32 {m}, {lane}, 3;"));
        k.line(format!("and.b32 {rr}, {lane}, 7;"));
        // key row of this lane's matrix address: (m & 1) * 8 + rr; column group: m >> 1
        k.line(format!("and.b32 {tmp}, {m}, 1;"));
        k.line(format!("mad.lo.u32 {tmp}, {tmp}, 8, {rr};"));
        k.line(format!("mad.lo.u32 {base}, {tmp}, {pitch}, {vbase};"));
        k.line(format!("shr.u32 {tmp}, {m}, 1;"));
        k.line(format!("mad.lo.u32 {base}, {tmp}, 16, {base};"));
        for (kk, frag) in pfr.iter().enumerate() {
            for ndp in 0..w / 16 {
                let off = kk as u32 * 16 * pitch + ndp * 32;
                k.line(format!("add.u32 {vaddr}, {base}, {off};"));
                k.line(format!(
                    "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{{},{},{},{}}}, [{vaddr}];",
                    bfr[0], bfr[1], bfr[2], bfr[3]
                ));
                k.mma_f16_m16n8k16_to(
                    o[2 * ndp as usize],
                    *frag,
                    [bfr[0], bfr[1]],
                    o[2 * ndp as usize],
                )?;
                k.mma_f16_m16n8k16_to(
                    o[2 * ndp as usize + 1],
                    *frag,
                    [bfr[2], bfr[3]],
                    o[2 * ndp as usize + 1],
                )?;
            }
        }
    }
    k.line("bar.sync 0;");
    k.line(format!("add.u32 {tile}, {tile}, {KEY_TILE};"));
    k.line("bra TILES;");

    // ---- finish: the sums over the quad, the output divided, stored ----
    k.label("FINISH")?;
    for l in [l0, l1] {
        for offset in [1u32, 2] {
            k.line(format!("mov.b32 {bits}, {l};"));
            k.line(format!(
                "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("mov.b32 {other}, {other_bits};"));
            k.line(format!("add.rn.f32 {l}, {l}, {other};"));
        }
    }
    let (inv0, inv1) = (fr(&mut k), fr(&mut k));
    k.line(format!("rcp.rn.f32 {inv0}, {l0};"));
    k.line(format!("rcp.rn.f32 {inv1}, {l1};"));
    {
        let (ok0, ok1, a0, a1) = (p(&mut k), p(&mut k), rd(&mut k), rd(&mut k));
        k.line(format!("setp.lt.u32 {ok0}, {row0}, {n};"));
        k.line(format!("setp.lt.u32 {ok1}, {row1}, {n};"));
        for (row, a) in [(row0, a0), (row1, a1)] {
            k.line(format!("sub.u32 {tmp}, {row}, {first};"));
            k.line(format!("mad.lo.u32 {tmp}, {tmp}, {q_heads}, {head};"));
            k.line(format!("mul.lo.u32 {tmp}, {tmp}, {d};"));
            k.line(format!("mad.lo.u32 {tmp}, {t}, 2, {tmp};"));
            if nch > 1 {
                k.line(format!("mad.lo.u32 {tmp}, {zslice}, {w}, {tmp};"));
            }
            k.line(format!(
                "mad.wide.u32 {a}, {tmp}, {}, {out};",
                if half_out { 2 } else { 4 }
            ));
        }
        // allocated only for the half output, so the `f32` kernel's text is unchanged
        let halves = half_out.then(|| (k.reg(RegClass::B16), k.reg(RegClass::B16)));
        for (nd, c) in o.iter().enumerate() {
            k.line(format!("mul.rn.f32 {}, {}, {inv0};", c[0], c[0]));
            k.line(format!("mul.rn.f32 {}, {}, {inv0};", c[1], c[1]));
            k.line(format!("mul.rn.f32 {}, {}, {inv1};", c[2], c[2]));
            k.line(format!("mul.rn.f32 {}, {}, {inv1};", c[3], c[3]));
            if let Some((h0, h1)) = halves {
                // two neighbouring columns as one f16x2 word, the lower column low
                let off = nd as u32 * 16;
                for (ok, a, lo, hi) in [(ok0, a0, c[0], c[1]), (ok1, a1, c[2], c[3])] {
                    k.line(format!("cvt.rn.f16.f32 {h0}, {lo};"));
                    k.line(format!("cvt.rn.f16.f32 {h1}, {hi};"));
                    k.line(format!(
                        "@{ok} st.global.v2.b16 [{a}+{off}], {{{h0},{h1}}};"
                    ));
                }
            } else {
                let off = nd as u32 * 32;
                k.line(format!(
                    "@{ok0} st.global.v2.f32 [{a0}+{off}], {{{},{}}};",
                    c[0], c[1]
                ));
                k.line(format!(
                    "@{ok1} st.global.v2.f32 [{a1}+{off}], {{{},{}}};",
                    c[2], c[3]
                ));
            }
        }
    }
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_flash_kernel_builds_for_the_head_widths_it_is_cut_for() {
        for d in [64, 80, 128, 256, 512] {
            let kernel = encoder_flash_attention_f16(Target::Sm121a, d).expect("builds");
            let half = encoder_flash_attention_f16_half_out(Target::Sm121a, d).expect("builds");
            assert_eq!(
                half.descriptor.name,
                format!("encoder_flash_attention_f16_d{d}_h")
            );
            assert_eq!(kernel.descriptor.bounds.exact_block, Some([128, 1, 1]));
            assert!(flash_supports(d));
        }
        for d in [32, 72, 96, 192, 640] {
            assert!(encoder_flash_attention_f16(Target::Sm121a, d).is_err());
            assert!(!flash_supports(d));
        }
    }

    #[test]
    fn a_wide_head_is_cut_into_slices_of_128_columns() {
        for (head_dim, slices) in [(64, 1), (80, 1), (128, 1), (256, 2), (512, 4)] {
            assert_eq!(flash_slices(head_dim), slices, "{head_dim}");
        }
    }

    #[test]
    fn the_launches_cover_every_row_and_head() {
        assert_eq!(
            flash_launch_config(130, 16).expect("a launch").grid,
            [3, 16, 1]
        );
        assert_eq!(
            convert_launch_config(513).expect("a launch").grid,
            [3, 1, 1]
        );
        assert!(flash_launch_config(0, 4).is_none());
        assert!(f32_to_f16_rows(Target::Sm121a).is_ok());
    }
}
