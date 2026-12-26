// =============================================================================
// File: stream_qsa.rs
// Description: The QSA indexer of the `qwen4exp` family (Qwen4-35B-A3B, its ten sparse-attention layers) on the Stream
//              engine: the indexer's queries normed and rotated and every block that closes in the pass pooled into the
//              block-key lane (`qsa_index_prep`), the seats' open tails kept in the ring of raw keys (`qsa_index_ring`),
//              the blocks' scores (`qsa_index_scores`, a tile of a seat's rows; `qsa_index_scores_row`, one row) and
//              the top 512 blocks of each row as a bit mask (`qsa_index_select`).
// Example: qsa_index_scores(Target::Sm121a)?
// =============================================================================

//! **Definition** (`tenta_reference::qwen4_exp`, `SparseAttention::select` and `chosen_blocks`): four index heads of 128
//! and one raw key of 128 a token; blocks of four positions; a budget of 512 blocks. For a row at position `p`:
//!
//! - `q_h = rotate(norm_q(iq_h), p)`; the norm is `(x * inverse) * gain` with `inverse = 1 / sqrt(mean(x^2) + eps)`
//!   summed in [`super::rms_norm`]'s order (a head of 128 is one element a thread of the norm's 256, so the sum is the
//!   butterfly of each of four warps, the four warp sums added in ascending order from `+0`), the gain the file's
//!   stored `1 + w`; the rotary is the first 64 of 128 (rotate-half, `half = 32`), `(lo, hi) -> (lo c - hi s, lo s + hi
//!   c)`, each product a `mul.rn` and each sum an `add.rn`/`sub.rn`, the tables' `cos[p * 32 + i]`, `sin[p * 32 + i]`.
//! - When `(p + 1) % 4 == 0`, block `b = p / 4` closes: its key is the raw keys of positions `4b .. 4b + 3` summed from
//!   `+0` in index order, times `0.25` (the oracle's `/ 4`, the same bits), normed with `k_norm`, rotated to position
//!   `4b` and stored as `f16` (`cvt.rn`).
//! - `nb = (p + 1) / 4` blocks are visible. Block `j`'s score is `s_j = (((((+0 + max(d_0, 0)) + max(d_1, 0)) +
//!   max(d_2, 0)) + max(d_3, 0)) / sqrt(128)`, `d_h = q_h . k_j` an `f32` fused multiply-add chain over `k = 0 .. 127`
//!   ascending from `+0` (`fma.rn`, the host's `mul_add`), the key's `f16` widened exactly; `max` returns the number
//!   of a NaN and a number (PTX `max.f32`, Rust's `f32::max`), and the `+0` start makes a zero `+0`.
//! - The selection is the top `min(512, nb)` blocks by the 64-bit key `(ordered(s_j) << 32) | (2^32 - 1 - j)`:
//!   `ordered` is `bits | 0x8000_0000` for a clear sign bit, `!bits` for a set one, and `0` for every NaN (below
//!   `-inf`); a larger key wins, so equal scores go to the lower block. With `nb <= 512` every visible block is
//!   selected.
//!
//! Every output of a row is a function of its own position, its own queries and its seat's keys alone: no sum crosses
//! rows, no tile, chunk or grid shape enters an order, and the two score kernels give the same bits (one
//! per-`(row, block)` chain each).
//!
//! **Buffers** (pass layout of `stream::step`: `m` rows, `seats` seats of `per` consecutive rows at consecutive
//! positions): `iq: f32[m][4][128]` and `ik: f32[m][128]` (the products), `pos: u32[m]`, `table: u32[m][max_blocks]`
//! (the rows of one seat hold the seat's table), `pages: u32[seats]`, `iqr: f32[m][4][128]` (out),
//! `index_keys: f16[pool_blocks][4][128]` (block key of position `q` in pool block `table[row][q / 16]`, slot
//! `(q % 16) / 4`), `index_ring: f32[pages][4][128]` (page `P`, slot `q % 4`: the raw key of position `q` of a seat's
//! open block), `scores: f32[m][score_stride]`, `select: u32[m][select_words]` (bit `j % 32` of word `j / 32`).
//!
//! **Order of a pass's launches**: [`qsa_index_prep`] (reads the ring), [`qsa_index_ring`] (writes it), then
//! [`qsa_index_scores`] or [`qsa_index_scores_row`], then [`qsa_index_select`], all on one stream.

use super::attention::{f16_bits_to_f32, f32_to_f16_bits};
use super::recurrence::{PageStride, emit_page};
use super::rms_norm::rms_norm_reference;
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, CUDA_POOL_BLOCK_POSITIONS, LaunchConfig, Target};

/// The indexer's query heads.
pub const INDEX_HEADS: u32 = 4;
/// The width of an index head and of the raw key.
pub const INDEX_WIDTH: u32 = 128;
/// The rotary's half: elements `i < 32` pair with `i + 32`; elements from 64 pass unrotated.
pub const INDEX_ROTARY_HALF: u32 = 32;
/// Positions a block of the indexer pools.
pub const INDEX_BLOCK_POSITIONS: u32 = 4;
/// The blocks a row selects at most (a budget of 2,048 positions).
pub const INDEX_BUDGET_BLOCKS: u32 = 512;
/// Block keys a pool block holds (its 16 positions in blocks of four).
pub const INDEX_KEYS_PER_POOL_BLOCK: u32 = CUDA_POOL_BLOCK_POSITIONS / INDEX_BLOCK_POSITIONS;

// The kernels address the table by `q >> 4` and a pool block's key slot by `(q >> 2) & 3`.
const _: () = assert!(CUDA_POOL_BLOCK_POSITIONS == 16 && INDEX_KEYS_PER_POOL_BLOCK == 4);

/// Threads of `qsa_index_prep`: one element of each of the four query heads and of the block key.
const PREP_THREADS: u32 = (INDEX_HEADS + 1) * INDEX_WIDTH;
/// Byte offset of the prep's normed heads in its shared memory (the 20 warp sums come first).
const PREP_SLABS: u32 = 128;

/// Rows of a seat one `qsa_index_scores` block holds.
pub const SCORE_TILE_ROWS: u32 = 32;
/// Blocks of one key tile of `qsa_index_scores`.
pub const SCORE_TILE_BLOCKS: u32 = 64;
/// Blocks one `qsa_index_scores` block walks with its rows' queries held (four tiles). Measured on a 3090 (diagnostic
/// `the_scores_time_over_a_long_prompt`, 2,048 rows ending at 32,768 positions as the 16 launches of 128 rows a served
/// pass's scores buffer takes): 1.66 ms where chunks of 1,024 blocks took 3.11 (a launch's 32 blocks filled 32 of the
/// 82 multiprocessors), 1.76 by chunks of 128; one launch of the 2,048 rows 1.30 ms against 1.31.
pub const SCORE_BLOCK_SPAN: u32 = 256;
/// Threads of a score block.
const SCORE_THREADS: u32 = 256;
/// Words between two blocks' keys in shared memory (128 and one, so the four blocks a thread reads fall in distinct
/// banks).
const KEY_STRIDE_WORDS: u32 = INDEX_WIDTH + 1;
/// Bytes of the queries of a tile: `[k][row][head]` in `f32`.
const SCORE_QUERY_BYTES: u32 = INDEX_WIDTH * SCORE_TILE_ROWS * INDEX_HEADS * 4;
/// Dynamic shared bytes of `qsa_index_scores`: the tile's queries, then a key tile `[block][129]` widened to `f32`.
pub const SCORE_SHARED_BYTES: u32 = SCORE_QUERY_BYTES + SCORE_TILE_BLOCKS * KEY_STRIDE_WORDS * 4;
const _: () = assert!(SCORE_SHARED_BYTES <= 99 * 1024);
/// Blocks one `qsa_index_scores_row` block scores (one a thread).
pub const SCORE_ROW_BLOCKS: u32 = 256;

/// Threads of `qsa_index_select`.
const SELECT_THREADS: u32 = 512;
/// Ordered scores a select block keeps in shared memory; a row past it reads the rest from `scores` at each pass.
pub const SELECT_CACHE: u32 = 8192;
/// Bins of the select's widest radix digit.
const SELECT_BINS: u32 = 2048;
/// The radix digits, high to low: (shift, width).
const SELECT_DIGITS: [(u32, u32); 3] = [(21, 11), (10, 11), (0, 10)];
const SELECT_HIST: u32 = SELECT_CACHE * 4;
const SELECT_WARPS: u32 = SELECT_HIST + SELECT_BINS * 4;
const SELECT_FOUND: u32 = SELECT_WARPS + (SELECT_THREADS / 32) * 4;
const SELECT_SHARED_BYTES: u32 = SELECT_FOUND + 16;
const _: () = assert!(SELECT_SHARED_BYTES <= 48 * 1024);

/// `sqrt(128)` as `f32`, the score's divisor.
fn score_root() -> f32 {
    (INDEX_WIDTH as f32).sqrt()
}

fn hex(value: f32) -> String {
    format!("0f{:08X}", value.to_bits())
}

/// Builds `qsa_index_prep` for `target`: **the indexer's queries and the blocks that close in the pass**. Parameters
/// `iq, ik, q_gain, k_gain, cos, sin, pos, table, pages, ring, iqr, index_keys, per, max_blocks, eps`: `iq` and `ik`
/// the products (`[m][4][128]`, `[m][128]`, read only), `q_gain` and `k_gain` the stored `1 + w` (128 each), `cos` and
/// `sin` the rotary tables (`[position][32]`), `ring` the ring of raw keys (read only here: positions of a closing
/// block before the seat's first row), `iqr` (out, `[m][4][128]`), `index_keys` (out: the closing blocks' keys);
/// `per` rows a seat. Block `(640, 1, 1)`: five groups of four warps, the four query heads and the block key; grid
/// [`prep_launch_config`].
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn qsa_index_prep(target: Target, stride: PageStride) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "qsa_index_prep")?;
    k.exact_block([PREP_THREADS, 1, 1])?;
    k.shared(PREP_SLABS + PREP_THREADS * 4, 0);
    for name in [
        "iq",
        "ik",
        "q_gain",
        "k_gain",
        "cos",
        "sin",
        "pos",
        "table",
        "pages",
        "ring",
        "iqr",
        "index_keys",
    ] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["per", "max_blocks"] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("eps", ArgKind::F32)?;
    let (iq, ik, q_gain, k_gain, cos, sin) = (
        k.ld_param("iq")?,
        k.ld_param("ik")?,
        k.ld_param("q_gain")?,
        k.ld_param("k_gain")?,
        k.ld_param("cos")?,
        k.ld_param("sin")?,
    );
    let (pos, table, pages, ring, iqr, index_keys) = (
        k.ld_param("pos")?,
        k.ld_param("table")?,
        k.ld_param("pages")?,
        k.ld_param("ring")?,
        k.ld_param("iqr")?,
        k.ld_param("index_keys")?,
    );
    let (per, max_blocks, eps) = (
        k.ld_param("per")?,
        k.ld_param("max_blocks")?,
        k.ld_param("eps")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let w = INDEX_WIDTH;

    let (tid, lane, wid, head, e, row, seat, row0) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (position, first, page, q0, t, idx) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let a = rd(&mut k);
    let (is_query, closes, inpass) = (p(&mut k), p(&mut k), p(&mut k));
    let (x, g, v) = (f(&mut k), f(&mut k), f(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("shr.u32 {head}, {tid}, 7;"));
    k.line(format!("and.b32 {e}, {tid}, {};", w - 1));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("div.u32 {seat}, {row}, {per};"));
    k.line(format!("mul.lo.u32 {row0}, {seat}, {per};"));
    k.line(format!("mad.wide.u32 {a}, {row}, 4, {pos};"));
    k.line(format!("ld.global.u32 {position}, [{a}];"));
    k.line(format!("mad.wide.u32 {a}, {row0}, 4, {pos};"));
    k.line(format!("ld.global.u32 {first}, [{a}];"));
    k.line(format!("mad.wide.u32 {a}, {seat}, 4, {pages};"));
    k.line(format!("ld.global.u32 {page}, [{a}];"));
    let ring = emit_page(&mut k, stride, page, ring);
    k.line(format!("setp.lt.u32 {is_query}, {head}, {INDEX_HEADS};"));
    k.line(format!("add.u32 {t}, {position}, 1;"));
    k.line(format!("and.b32 {t}, {t}, {};", INDEX_BLOCK_POSITIONS - 1));
    k.line(format!("setp.eq.u32 {closes}, {t}, 0;"));
    k.line(format!(
        "sub.u32 {q0}, {position}, {};",
        INDEX_BLOCK_POSITIONS - 1
    ));
    k.line(format!("mov.b32 {x}, 0f00000000;"));
    k.line(format!("@!{is_query} bra key_load;"));
    // a query head: `iq[row][head][e]`, the row's element `tid`
    k.line(format!(
        "mad.lo.u32 {idx}, {row}, {}, {tid};",
        INDEX_HEADS * w
    ));
    k.line(format!("mad.wide.u32 {a}, {idx}, 4, {iq};"));
    k.line(format!("ld.global.f32 {x}, [{a}];"));
    k.line(format!("mad.wide.u32 {a}, {e}, 4, {q_gain};"));
    k.line(format!("ld.global.f32 {g}, [{a}];"));
    k.line("bra loaded;");
    k.label("key_load")?;
    k.line(format!("mad.wide.u32 {a}, {e}, 4, {k_gain};"));
    k.line(format!("ld.global.f32 {g}, [{a}];"));
    k.line(format!("@!{closes} bra loaded;"));
    // the closing block's four raw keys, from +0 in index order: this pass's rows, or the ring before the seat's first
    let (rr, slot_idx) = (r(&mut k), r(&mut k));
    for step in 0..INDEX_BLOCK_POSITIONS {
        k.line(format!("add.u32 {t}, {q0}, {step};"));
        k.line(format!("setp.ge.u32 {inpass}, {t}, {first};"));
        // the row of position q0 + step: row - 3 + step
        k.line(format!("add.u32 {rr}, {row}, {step};"));
        k.line(format!(
            "sub.u32 {rr}, {rr}, {};",
            INDEX_BLOCK_POSITIONS - 1
        ));
        k.line(format!("mad.lo.u32 {idx}, {rr}, {w}, {e};"));
        k.line(format!("@{inpass} mad.wide.u32 {a}, {idx}, 4, {ik};"));
        // ring slot q % 4 = step (q0 is a multiple of four)
        k.line(format!(
            "mad.lo.u32 {slot_idx}, {page}, {INDEX_KEYS_PER_POOL_BLOCK}, {step};"
        ));
        k.line(format!("mad.lo.u32 {slot_idx}, {slot_idx}, {w}, {e};"));
        k.line(format!(
            "@!{inpass} mad.wide.u32 {a}, {slot_idx}, 4, {ring};"
        ));
        k.line(format!("ld.global.f32 {v}, [{a}];"));
        k.line(format!("add.rn.f32 {x}, {x}, {v};"));
    }
    k.line(format!("mul.rn.f32 {x}, {x}, {};", hex(0.25)));
    k.label("loaded")?;

    // the norm: the element's square from +0, each warp's butterfly, the group's four warp sums ascending from +0
    let (acc, sq) = (f(&mut k), f(&mut k));
    k.line(format!("mul.rn.f32 {sq}, {x}, {x};"));
    k.line(format!("mov.b32 {acc}, 0f00000000;"));
    k.line(format!("add.rn.f32 {acc}, {acc}, {sq};"));
    let (bits, other_bits, other) = (r(&mut k), r(&mut k), f(&mut k));
    for offset in [16, 8, 4, 2, 1] {
        k.line(format!("mov.b32 {bits}, {acc};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {other}, {other_bits};"));
        k.line(format!("add.rn.f32 {acc}, {acc}, {other};"));
    }
    let (sbase, saddr) = (rd(&mut k), rd(&mut k));
    let leader = p(&mut k);
    k.line(format!("mov.u64 {sbase}, smem;"));
    k.line(format!("setp.eq.u32 {leader}, {lane}, 0;"));
    k.line(format!("mad.wide.u32 {saddr}, {wid}, 4, {sbase};"));
    k.line(format!("@{leader} st.shared.f32 [{saddr}], {acc};"));
    k.line("bar.sync 0;");
    let total = f(&mut k);
    k.line(format!("mad.wide.u32 {saddr}, {head}, 16, {sbase};"));
    k.line(format!("mov.b32 {total}, 0f00000000;"));
    for word in 0..4 {
        k.line(format!("ld.shared.f32 {v}, [{saddr}+{}];", word * 4));
        k.line(format!("add.rn.f32 {total}, {total}, {v};"));
    }
    let (mean, root, inverse, y) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k));
    k.line(format!("div.rn.f32 {mean}, {total}, {};", hex(w as f32)));
    k.line(format!("add.rn.f32 {mean}, {mean}, {eps};"));
    k.line(format!("sqrt.rn.f32 {root}, {mean};"));
    k.line(format!("div.rn.f32 {inverse}, 0f3F800000, {root};"));
    k.line(format!("mul.rn.f32 {y}, {x}, {inverse};"));
    k.line(format!("mul.rn.f32 {y}, {y}, {g};"));
    // the normed heads to shared memory (head h's element e at slab + tid * 4), for the rotary's pairs
    let slab = rd(&mut k);
    k.line(format!("add.u64 {slab}, {sbase}, {PREP_SLABS};"));
    k.line(format!("mad.wide.u32 {slab}, {tid}, 4, {slab};"));
    k.line(format!("st.shared.f32 [{slab}], {y};"));
    k.line("bar.sync 0;");

    // the rotary: a query at its position, the block key at its block's first
    let (rp, tab) = (r(&mut k), r(&mut k));
    let (rotates, passes, writes, live, loads) =
        (p(&mut k), p(&mut k), p(&mut k), p(&mut k), p(&mut k));
    let (c, s, hi, o_lo, o_hi, t0, t1) = (
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
        f(&mut k),
    );
    let half = INDEX_ROTARY_HALF;
    k.line(format!("setp.lt.u32 {rotates}, {e}, {half};"));
    k.line(format!("setp.ge.u32 {passes}, {e}, {};", 2 * half));
    k.line(format!("or.pred {writes}, {rotates}, {passes};"));
    k.line(format!("or.pred {live}, {is_query}, {closes};"));
    k.line(format!("and.pred {loads}, {rotates}, {live};"));
    k.line(format!("selp.b32 {rp}, {position}, {q0}, {is_query};"));
    k.line(format!("mov.b32 {c}, 0f00000000;"));
    k.line(format!("mov.b32 {s}, 0f00000000;"));
    k.line(format!("mov.b32 {hi}, 0f00000000;"));
    k.line(format!("mad.lo.u32 {tab}, {rp}, {half}, {e};"));
    k.line(format!("@{loads} mad.wide.u32 {a}, {tab}, 4, {cos};"));
    k.line(format!("@{loads} ld.global.f32 {c}, [{a}];"));
    k.line(format!("@{loads} mad.wide.u32 {a}, {tab}, 4, {sin};"));
    k.line(format!("@{loads} ld.global.f32 {s}, [{a}];"));
    k.line(format!(
        "@{rotates} ld.shared.f32 {hi}, [{slab}+{}];",
        4 * half
    ));
    // (lo, hi) -> (lo c - hi s, lo s + hi c), each product a mul.rn and each sum never fused
    k.line(format!("mul.rn.f32 {t0}, {y}, {c};"));
    k.line(format!("mul.rn.f32 {t1}, {hi}, {s};"));
    k.line(format!("sub.rn.f32 {o_lo}, {t0}, {t1};"));
    k.line(format!("mul.rn.f32 {t0}, {y}, {s};"));
    k.line(format!("mul.rn.f32 {t1}, {hi}, {c};"));
    k.line(format!("add.rn.f32 {o_hi}, {t0}, {t1};"));
    let low = f(&mut k);
    k.line(format!("mov.b32 {low}, {y};"));
    k.line(format!("@{rotates} mov.b32 {low}, {o_lo};"));
    k.line(format!("@!{is_query} bra key_store;"));
    k.line(format!(
        "mad.lo.u32 {idx}, {row}, {}, {tid};",
        INDEX_HEADS * w
    ));
    k.line(format!("mad.wide.u32 {a}, {idx}, 4, {iqr};"));
    k.line(format!("@{writes} st.global.f32 [{a}], {low};"));
    k.line(format!(
        "@{rotates} st.global.f32 [{a}+{}], {o_hi};",
        4 * half
    ));
    k.line("ret;");

    // the block key, rounded to f16, into pool block table[row][q0 / 16], slot (q0 % 16) / 4
    k.label("key_store")?;
    k.line(format!("@!{closes} bra done;"));
    let (entry, block, slot) = (r(&mut k), r(&mut k), r(&mut k));
    let (h0, h1) = (k.reg(RegClass::B16), k.reg(RegClass::B16));
    k.line(format!("shr.u32 {entry}, {q0}, 4;"));
    k.line(format!("mad.lo.u32 {entry}, {row}, {max_blocks}, {entry};"));
    k.line(format!("mad.wide.u32 {a}, {entry}, 4, {table};"));
    k.line(format!("ld.global.u32 {block}, [{a}];"));
    k.line(format!("shr.u32 {slot}, {q0}, 2;"));
    k.line(format!("and.b32 {slot}, {slot}, 3;"));
    k.line(format!(
        "mad.lo.u32 {idx}, {block}, {INDEX_KEYS_PER_POOL_BLOCK}, {slot};"
    ));
    k.line(format!("mad.lo.u32 {idx}, {idx}, {w}, {e};"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 2, {index_keys};"));
    k.line(format!("cvt.rn.f16.f32 {h0}, {low};"));
    k.line(format!("@{writes} st.global.b16 [{a}], {h0};"));
    k.line(format!("cvt.rn.f16.f32 {h1}, {o_hi};"));
    k.line(format!(
        "@{rotates} st.global.b16 [{a}+{}], {h1};",
        2 * half
    ));
    k.label("done")?;
    k.line("ret;");
    k.finish()
}

/// Builds `qsa_index_ring` for `target`: **each seat's open block into the ring**, after [`qsa_index_prep`] (which
/// reads the slots this kernel writes). Parameters `ik, pos, pages, ring, per`: for seat `s` with last row `l` at
/// position `last`, the raw keys `ik[l - (last - q)]` of the positions `q` from `max(4 * floor((last + 1) / 4), first)`
/// to `last` go to `ring[pages[s]][q % 4]` (a position of the open block before the seat's first row is in its slot
/// already). Block `(128, 1, 1)`, grid [`ring_launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn qsa_index_ring(target: Target, stride: PageStride) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "qsa_index_ring")?;
    k.exact_block([INDEX_WIDTH, 1, 1])?;
    for name in ["ik", "pos", "pages", "ring"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("per", ArgKind::U32)?;
    let (ik, pos, pages, ring, per) = (
        k.ld_param("ik")?,
        k.ld_param("pos")?,
        k.ld_param("pages")?,
        k.ld_param("ring")?,
        k.ld_param("per")?,
    );
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (e, seat, row0, last_row, first, last, page, q, back, idx, slot) = (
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
    let a = k.reg(RegClass::B64);
    let past = k.reg(RegClass::Pred);
    let v = k.reg(RegClass::F32);
    let w = INDEX_WIDTH;
    k.line(format!("mov.u32 {e}, %tid.x;"));
    k.line(format!("mov.u32 {seat}, %ctaid.x;"));
    k.line(format!("mul.lo.u32 {row0}, {seat}, {per};"));
    k.line(format!("add.u32 {last_row}, {row0}, {per};"));
    k.line(format!("sub.u32 {last_row}, {last_row}, 1;"));
    k.line(format!("mad.wide.u32 {a}, {row0}, 4, {pos};"));
    k.line(format!("ld.global.u32 {first}, [{a}];"));
    k.line(format!("mad.wide.u32 {a}, {last_row}, 4, {pos};"));
    k.line(format!("ld.global.u32 {last}, [{a}];"));
    k.line(format!("mad.wide.u32 {a}, {seat}, 4, {pages};"));
    k.line(format!("ld.global.u32 {page}, [{a}];"));
    let ring = emit_page(&mut k, stride, page, ring);
    k.line(format!("add.u32 {q}, {last}, 1;"));
    k.line(format!(
        "and.b32 {q}, {q}, 0x{:08x};",
        !(INDEX_BLOCK_POSITIONS - 1)
    ));
    k.line(format!("max.u32 {q}, {q}, {first};"));
    k.label("tail")?;
    k.line(format!("setp.gt.u32 {past}, {q}, {last};"));
    k.line(format!("@{past} bra done;"));
    k.line(format!("sub.u32 {back}, {last}, {q};"));
    k.line(format!("sub.u32 {idx}, {last_row}, {back};"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, {w}, {e};"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 4, {ik};"));
    k.line(format!("ld.global.f32 {v}, [{a}];"));
    k.line(format!(
        "and.b32 {slot}, {q}, {};",
        INDEX_BLOCK_POSITIONS - 1
    ));
    k.line(format!(
        "mad.lo.u32 {idx}, {page}, {INDEX_BLOCK_POSITIONS}, {slot};"
    ));
    k.line(format!("mad.lo.u32 {idx}, {idx}, {w}, {e};"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 4, {ring};"));
    k.line(format!("st.global.f32 [{a}], {v};"));
    k.line(format!("add.u32 {q}, {q}, 1;"));
    k.line("bra tail;");
    k.label("done")?;
    k.line("ret;");
    k.finish()
}

/// Emits `acc[h] = fma(q[h], key, acc[h])` for the four heads.
fn emit_fma4(k: &mut KernelBuilder, acc: &[Reg], q: &[Reg], key: Reg) {
    for h in 0..INDEX_HEADS as usize {
        k.line(format!(
            "fma.rn.f32 {}, {}, {key}, {};",
            acc[h], q[h], acc[h]
        ));
    }
}

/// Emits `score = ((((+0 + max(d0, 0)) + max(d1, 0)) + max(d2, 0)) + max(d3, 0)) / sqrt(128)`.
fn emit_score(k: &mut KernelBuilder, score: Reg, dots: &[Reg], clipped: Reg) {
    k.line(format!("mov.b32 {score}, 0f00000000;"));
    for dot in dots {
        k.line(format!("max.f32 {clipped}, {dot}, 0f00000000;"));
        k.line(format!("add.rn.f32 {score}, {score}, {clipped};"));
    }
    k.line(format!(
        "div.rn.f32 {score}, {score}, {};",
        hex(score_root())
    ));
}

/// **The block ids whose lanes lie in the lane arena** (ADR-0069 amendment of 2026-12-13): the `u32` at `lane_reach`,
/// `tier_from` where the pointer is null (no store, a staged pass). Read once a thread: the host writes the word between
/// passes on the pass's stream.
fn emit_lane_reach(k: &mut KernelBuilder, tier_from: Reg) -> Result<Reg, EmitError> {
    let pointer = k.ld_param("lane_reach")?;
    let (reach, some) = (k.reg(RegClass::B32), k.reg(RegClass::Pred));
    k.line(format!("mov.u32 {reach}, {tier_from};"));
    k.line(format!("setp.ne.u64 {some}, {pointer}, 0;"));
    k.line(format!("@{some} ld.global.u32 {reach}, [{pointer}];"));
    Ok(reach)
}

/// **Where a lane's block lies**: an entry at or past the reach reads the store's slot `entry - tier_from` from `tier`,
/// any other the arena (`pool`) at the entry itself, a store slot below the reach included; the bits are the lane's
/// wherever it lies.
fn emit_lane_select(
    k: &mut KernelBuilder,
    (blk, deep, base): (Reg, Reg, Reg),
    (reach, tier_from): (Reg, Reg),
    (tier, pool): (Reg, Reg),
) {
    k.line(format!("setp.ge.u32 {deep}, {blk}, {reach};"));
    k.line(format!("@{deep} sub.u32 {blk}, {blk}, {tier_from};"));
    k.line(format!("selp.b64 {base}, {tier}, {pool}, {deep};"));
}

/// Builds `qsa_index_scores` for `target`: **the scores of a tile of one seat's rows**, its queries held in shared
/// memory and its seat's block keys streamed once a tile, 64 blocks a step, over a chunk of [`SCORE_BLOCK_SPAN`] blocks. Parameters
/// `iqr, index_keys, pos, table, scores, per, max_blocks, score_stride`, then the lane's tier `lanes_tier`, `tier_from`
/// and the reach word `lane_reach` ([`emit_lane_reach`]; a stored entry below it reads the arena at its own id):
/// a table entry at or past `tier_from` names slot `entry - tier_from` of a host store read in place, whose slots hold
/// the layer's lane at the pool's own bytes a block from `lanes_tier` (`u32::MAX` for none; only the base moves, so the
/// bits do not depend on where a block lies). Writes `scores[row][j]` for every `j < nb(row)` of the chunk, nothing
/// else. A thread holds two rows (`rt`, `rt + 16`) by four heads by four blocks (`bt + 16 i`).
/// Block `(256, 1, 1)`, [`SCORE_SHARED_BYTES`] of dynamic shared memory, grid [`scores_launch_config`] (`x` the seats'
/// tiles of 32 rows, `y` the chunks). The bits are [`qsa_index_scores_row`]'s.
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn qsa_index_scores(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "qsa_index_scores")?;
    k.exact_block([SCORE_THREADS, 1, 1])?;
    k.shared(0, SCORE_SHARED_BYTES);
    for name in ["iqr", "index_keys", "pos", "table", "scores"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["per", "max_blocks", "score_stride"] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("lanes_tier", ArgKind::Ptr)?;
    k.param("tier_from", ArgKind::U32)?;
    k.param("lane_reach", ArgKind::Ptr)?;
    let (iqr, index_keys, pos, table, scores) = (
        k.ld_param("iqr")?,
        k.ld_param("index_keys")?,
        k.ld_param("pos")?,
        k.ld_param("table")?,
        k.ld_param("scores")?,
    );
    let (per, max_blocks, stride) = (
        k.ld_param("per")?,
        k.ld_param("max_blocks")?,
        k.ld_param("score_stride")?,
    );
    let (lanes_tier, tier_from) = (k.ld_param("lanes_tier")?, k.ld_param("tier_from")?);
    let reach = emit_lane_reach(&mut k, tier_from)?;
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (w, rows, blocks) = (INDEX_WIDTH, SCORE_TILE_ROWS, SCORE_TILE_BLOCKS);

    let (tid, lane, wid, tiles, tile, seat, row0, here, last_row) = (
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
    let (nb_max, chunk0, chunk_end, tmp) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (a, qbase, kbase) = (rd(&mut k), rd(&mut k), rd(&mut k));
    let idle = p(&mut k);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    // the tile: seat = tile / tiles, rows row0 .. row0 + here of the seat's
    k.line(format!("add.u32 {tiles}, {per}, {};", rows - 1));
    k.line(format!("div.u32 {tiles}, {tiles}, {rows};"));
    k.line(format!("mov.u32 {tile}, %ctaid.x;"));
    k.line(format!("div.u32 {seat}, {tile}, {tiles};"));
    k.line(format!("mul.lo.u32 {tmp}, {seat}, {tiles};"));
    k.line(format!("sub.u32 {tile}, {tile}, {tmp};"));
    k.line(format!("mul.lo.u32 {tile}, {tile}, {rows};"));
    k.line(format!("sub.u32 {here}, {per}, {tile};"));
    k.line(format!("min.u32 {here}, {here}, {rows};"));
    k.line(format!("mad.lo.u32 {row0}, {seat}, {per}, {tile};"));
    k.line(format!("add.u32 {last_row}, {row0}, {here};"));
    k.line(format!("sub.u32 {last_row}, {last_row}, 1;"));
    // the tile's most blocks: its last row's (consecutive positions)
    k.line(format!("mad.wide.u32 {a}, {last_row}, 4, {pos};"));
    k.line(format!("ld.global.u32 {nb_max}, [{a}];"));
    k.line(format!("add.u32 {nb_max}, {nb_max}, 1;"));
    k.line(format!("shr.u32 {nb_max}, {nb_max}, 2;"));
    k.line(format!("mov.u32 {chunk0}, %ctaid.y;"));
    k.line(format!(
        "mul.lo.u32 {chunk0}, {chunk0}, {SCORE_BLOCK_SPAN};"
    ));
    k.line(format!("setp.ge.u32 {idle}, {chunk0}, {nb_max};"));
    k.line(format!("@{idle} bra done;"));
    k.line(format!(
        "add.u32 {chunk_end}, {chunk0}, {SCORE_BLOCK_SPAN};"
    ));
    k.line(format!("min.u32 {chunk_end}, {chunk_end}, {nb_max};"));
    k.line(format!("mov.u64 {qbase}, smem;"));
    k.line(format!("add.u64 {kbase}, {qbase}, {SCORE_QUERY_BYTES};"));

    // the tile's queries to shared memory as [k][row][head]: lane -> (row lane / 4 + 8 a, head lane % 4), warp -> the
    // four k from 4 (wid + 8 b); a store's 32 lanes fall in 32 banks
    {
        let (qrow, qhead, gi, si) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        let (gaddr, saddr) = (rd(&mut k), rd(&mut k));
        let valid: Vec<Reg> = (0..4).map(|_| p(&mut k)).collect();
        let vs: Vec<Reg> = (0..4).map(|_| f(&mut k)).collect();
        k.line(format!("shr.u32 {qrow}, {lane}, 2;"));
        k.line(format!("and.b32 {qhead}, {lane}, 3;"));
        for (step, valid) in valid.iter().enumerate() {
            k.line(format!("add.u32 {tmp}, {qrow}, {};", 8 * step));
            k.line(format!("setp.lt.u32 {valid}, {tmp}, {here};"));
        }
        // global element ((row0 + qrow) * 4 + head) * 128 + 4 wid; shared byte ((4 wid * 32 + qrow) * 4 + head) * 4
        k.line(format!("add.u32 {gi}, {row0}, {qrow};"));
        k.line(format!("mad.lo.u32 {gi}, {gi}, {INDEX_HEADS}, {qhead};"));
        k.line(format!("mul.lo.u32 {gi}, {gi}, {w};"));
        k.line(format!("shl.b32 {tmp}, {wid}, 2;"));
        k.line(format!("add.u32 {gi}, {gi}, {tmp};"));
        k.line(format!("mad.wide.u32 {gaddr}, {gi}, 4, {iqr};"));
        k.line(format!("mul.lo.u32 {si}, {wid}, {};", 4 * rows));
        k.line(format!("add.u32 {si}, {si}, {qrow};"));
        k.line(format!("mad.lo.u32 {si}, {si}, {INDEX_HEADS}, {qhead};"));
        k.line(format!("mad.wide.u32 {saddr}, {si}, 4, {qbase};"));
        for (step, valid) in valid.iter().enumerate() {
            for b in 0..4u32 {
                let goff = step as u32 * 8 * INDEX_HEADS * w * 4 + b * 8 * 4 * 4;
                for v in &vs {
                    k.line(format!("mov.b32 {v}, 0f00000000;"));
                }
                k.line(format!(
                    "@{valid} ld.global.v4.f32 {{{}, {}, {}, {}}}, [{gaddr}+{goff}];",
                    vs[0], vs[1], vs[2], vs[3]
                ));
                for (j, v) in vs.iter().enumerate() {
                    let soff = step as u32 * 8 * INDEX_HEADS * 4
                        + b * 32 * rows * INDEX_HEADS * 4
                        + j as u32 * rows * INDEX_HEADS * 4;
                    k.line(format!("st.shared.f32 [{saddr}+{soff}], {v};"));
                }
            }
        }
    }

    // the thread's rows (rt, rt + 16) and their blocks; its blocks of a tile are bt + 16 i
    let (rt, bt, nb_a, nb_b) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let row_valid = p(&mut k);
    k.line(format!("shr.u32 {rt}, {tid}, 4;"));
    k.line(format!("and.b32 {bt}, {tid}, 15;"));
    for (offset, nb) in [(0u32, nb_a), (16, nb_b)] {
        k.line(format!("add.u32 {tmp}, {rt}, {offset};"));
        k.line(format!("setp.lt.u32 {row_valid}, {tmp}, {here};"));
        k.line(format!("add.u32 {tmp}, {row0}, {tmp};"));
        k.line(format!("mov.u32 {nb}, 0;"));
        k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {pos};"));
        k.line(format!("@{row_valid} ld.global.u32 {nb}, [{a}];"));
        k.line(format!("@{row_valid} add.u32 {nb}, {nb}, 1;"));
        k.line(format!("shr.u32 {nb}, {nb}, 2;"));
    }

    // the key tile's staging: block kb = tid % 64 of the tile, halves 16 (kp0 + 4 i) .. + 15 for i in 0..2 (32 bytes a
    // load pair), prefetched into registers a tile ahead
    let (kb, kp0, j, entry, pool_block, kidx) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (kaddr, kstore, lane_base) = (rd(&mut k), rd(&mut k), rd(&mut k));
    let (kvalid, deep) = (p(&mut k), p(&mut k));
    let prefetch: Vec<Reg> = (0..16).map(|_| r(&mut k)).collect();
    k.line(format!("and.b32 {kb}, {tid}, {};", blocks - 1));
    k.line(format!("shr.u32 {kp0}, {tid}, 6;"));
    // shared byte (kb * 129 + 16 kp0) * 4
    k.line(format!("mul.lo.u32 {tmp}, {kb}, {KEY_STRIDE_WORDS};"));
    k.line(format!("shl.b32 {kidx}, {kp0}, 4;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {kidx};"));
    k.line(format!("mad.wide.u32 {kstore}, {tmp}, 4, {kbase};"));
    let emit_prefetch = |k: &mut KernelBuilder, start: Reg| {
        k.line(format!("add.u32 {j}, {start}, {kb};"));
        k.line(format!("setp.lt.u32 {kvalid}, {j}, {chunk_end};"));
        k.line(format!("shr.u32 {entry}, {j}, 2;"));
        k.line(format!(
            "mad.lo.u32 {entry}, {row0}, {max_blocks}, {entry};"
        ));
        k.line(format!("mov.u32 {pool_block}, 0;"));
        k.line(format!(
            "@{kvalid} mad.wide.u32 {kaddr}, {entry}, 4, {table};"
        ));
        k.line(format!("@{kvalid} ld.global.u32 {pool_block}, [{kaddr}];"));
        emit_lane_select(
            k,
            (pool_block, deep, lane_base),
            (reach, tier_from),
            (lanes_tier, index_keys),
        );
        k.line(format!("and.b32 {kidx}, {j}, 3;"));
        k.line(format!(
            "mad.lo.u32 {kidx}, {pool_block}, {INDEX_KEYS_PER_POOL_BLOCK}, {kidx};"
        ));
        k.line(format!("mul.lo.u32 {kidx}, {kidx}, {w};"));
        k.line(format!("shl.b32 {entry}, {kp0}, 4;"));
        k.line(format!("add.u32 {kidx}, {kidx}, {entry};"));
        k.line(format!("mad.wide.u32 {kaddr}, {kidx}, 2, {lane_base};"));
        for (quad, regs) in prefetch.chunks(4).enumerate() {
            for reg in regs {
                k.line(format!("mov.u32 {reg}, 0;"));
            }
            // quad q: i = q / 2, the 16 bytes q % 2 of its 32
            let offset = (quad / 2) * 64 * 2 + (quad % 2) * 16;
            k.line(format!(
                "@{kvalid} ld.global.v4.b32 {{{}, {}, {}, {}}}, [{kaddr}+{offset}];",
                regs[0], regs[1], regs[2], regs[3]
            ));
        }
    };

    let start = r(&mut k);
    let next = r(&mut k);
    let more = p(&mut k);
    k.line(format!("mov.u32 {start}, {chunk0};"));
    emit_prefetch(&mut k, start);
    let acc: Vec<Reg> = (0..32).map(|_| f(&mut k)).collect();
    let (qa_regs, qb_regs): (Vec<Reg>, Vec<Reg>) = (
        (0..4).map(|_| f(&mut k)).collect(),
        (0..4).map(|_| f(&mut k)).collect(),
    );
    let kv: Vec<Reg> = (0..4).map(|_| f(&mut k)).collect();
    let (qa, ka) = (rd(&mut k), rd(&mut k));
    let kc = r(&mut k);
    let more_k = p(&mut k);
    let (h_lo, h_hi) = (k.reg(RegClass::B16), k.reg(RegClass::B16));
    let widened = f(&mut k);
    k.label("tile_loop")?;
    // every thread is done with the last tile (and the queries are staged), then the prefetched tile lands
    k.line("bar.sync 0;");
    for (word, reg) in prefetch.iter().enumerate() {
        // word -> (i, element pair): i = word / 8, halves 2 (word % 8), +1 of the i-th 16
        let base = (word / 8) as u32 * 64 + (word % 8) as u32 * 2;
        k.line(format!("mov.b32 {{{h_lo}, {h_hi}}}, {reg};"));
        k.line(format!("cvt.f32.f16 {widened}, {h_lo};"));
        k.line(format!("st.shared.f32 [{kstore}+{}], {widened};", base * 4));
        k.line(format!("cvt.f32.f16 {widened}, {h_hi};"));
        k.line(format!(
            "st.shared.f32 [{kstore}+{}], {widened};",
            (base + 1) * 4
        ));
    }
    k.line("bar.sync 0;");
    k.line(format!("add.u32 {next}, {start}, {blocks};"));
    k.line(format!("setp.lt.u32 {more}, {next}, {chunk_end};"));
    k.line(format!("@!{more} bra prefetched;"));
    emit_prefetch(&mut k, next);
    k.label("prefetched")?;
    for reg in &acc {
        k.line(format!("mov.b32 {reg}, 0f00000000;"));
    }
    // qa: row rt, head 0, k 0 (16 bytes a row); ka: block bt, k 0
    k.line(format!("mad.wide.u32 {qa}, {rt}, 16, {qbase};"));
    k.line(format!("mul.lo.u32 {tmp}, {bt}, {};", KEY_STRIDE_WORDS * 4));
    k.line(format!("cvt.u64.u32 {ka}, {tmp};"));
    k.line(format!("add.u64 {ka}, {ka}, {kbase};"));
    k.line(format!("mov.u32 {kc}, 0;"));
    k.label("k_loop")?;
    let k_bytes = rows * INDEX_HEADS * 4;
    for u in 0..4u32 {
        let (qa0, qa1, qa2, qa3) = (qa_regs[0], qa_regs[1], qa_regs[2], qa_regs[3]);
        let (qb0, qb1, qb2, qb3) = (qb_regs[0], qb_regs[1], qb_regs[2], qb_regs[3]);
        k.line(format!(
            "ld.shared.v4.f32 {{{qa0}, {qa1}, {qa2}, {qa3}}}, [{qa}+{}];",
            u * k_bytes
        ));
        k.line(format!(
            "ld.shared.v4.f32 {{{qb0}, {qb1}, {qb2}, {qb3}}}, [{qa}+{}];",
            u * k_bytes + 16 * INDEX_HEADS * 4
        ));
        for (i, key) in kv.iter().enumerate() {
            k.line(format!(
                "ld.shared.f32 {key}, [{ka}+{}];",
                u * 4 + i as u32 * 16 * KEY_STRIDE_WORDS * 4
            ));
        }
        // acc[x][h][i] at x * 16 + h * 4 + i
        for (i, key) in kv.iter().enumerate() {
            for (x, q) in [&qa_regs, &qb_regs].iter().enumerate() {
                for h in 0..4 {
                    let slot = acc[x * 16 + h * 4 + i];
                    k.line(format!("fma.rn.f32 {slot}, {}, {key}, {slot};", q[h]));
                }
            }
        }
    }
    k.line(format!("add.u64 {qa}, {qa}, {};", 4 * k_bytes));
    k.line(format!("add.u64 {ka}, {ka}, 16;"));
    k.line(format!("add.u32 {kc}, {kc}, 1;"));
    k.line(format!("setp.lt.u32 {more_k}, {kc}, {};", w / 4));
    k.line(format!("@{more_k} bra k_loop;"));
    // the scores of the thread's two rows and four blocks, each where the block is visible to the row
    let (score, clipped) = (f(&mut k), f(&mut k));
    let (srow, sj) = (r(&mut k), r(&mut k));
    let (saddr, wide) = (rd(&mut k), rd(&mut k));
    let visible = p(&mut k);
    for (x, (offset, nb)) in [(0u32, nb_a), (16, nb_b)].into_iter().enumerate() {
        k.line(format!("add.u32 {srow}, {row0}, {rt};"));
        k.line(format!("add.u32 {srow}, {srow}, {offset};"));
        k.line(format!("mul.wide.u32 {wide}, {srow}, {stride};"));
        k.line(format!("shl.b64 {wide}, {wide}, 2;"));
        k.line(format!("add.u64 {wide}, {wide}, {scores};"));
        for i in 0..4usize {
            let dots: Vec<Reg> = (0..4).map(|h| acc[x * 16 + h * 4 + i]).collect();
            emit_score(&mut k, score, &dots, clipped);
            k.line(format!("add.u32 {sj}, {start}, {bt};"));
            k.line(format!("add.u32 {sj}, {sj}, {};", 16 * i));
            k.line(format!("setp.lt.u32 {visible}, {sj}, {nb};"));
            k.line(format!("mad.wide.u32 {saddr}, {sj}, 4, {wide};"));
            k.line(format!("@{visible} st.global.f32 [{saddr}], {score};"));
        }
    }
    k.line(format!("mov.u32 {start}, {next};"));
    k.line(format!("@{more} bra tile_loop;"));
    k.label("done")?;
    k.line("ret;");
    k.finish()
}

/// Builds `qsa_index_scores_row` for `target`: **one row's scores, a block a thread**, for a pass whose seats hold a
/// row or a few (a decode, a verify). Parameters `iqr, index_keys, pos, table, scores, max_blocks, score_stride`, then
/// [`qsa_index_scores`]' lane tier (`lanes_tier`, `tier_from`): the
/// row's queries staged as `[k][head]`, each thread's block key read whole (sixteen 16-byte loads) and its four chains
/// run in [`qsa_index_scores`]'s order, so the bits are that kernel's. Block `(256, 1, 1)`, grid
/// [`scores_row_launch_config`] (`x` the rows, `y` the chunks of 256 blocks).
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn qsa_index_scores_row(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "qsa_index_scores_row")?;
    k.exact_block([SCORE_THREADS, 1, 1])?;
    k.shared(INDEX_WIDTH * INDEX_HEADS * 4, 0);
    for name in ["iqr", "index_keys", "pos", "table", "scores"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["max_blocks", "score_stride"] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("lanes_tier", ArgKind::Ptr)?;
    k.param("tier_from", ArgKind::U32)?;
    k.param("lane_reach", ArgKind::Ptr)?;
    let (iqr, index_keys, pos, table, scores) = (
        k.ld_param("iqr")?,
        k.ld_param("index_keys")?,
        k.ld_param("pos")?,
        k.ld_param("table")?,
        k.ld_param("scores")?,
    );
    let (max_blocks, stride) = (k.ld_param("max_blocks")?, k.ld_param("score_stride")?);
    let (lanes_tier, tier_from) = (k.ld_param("lanes_tier")?, k.ld_param("tier_from")?);
    let reach = emit_lane_reach(&mut k, tier_from)?;
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let w = INDEX_WIDTH;
    let (tid, row, chunk, nb, idx, j, block) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (a, qbase, saddr) = (rd(&mut k), rd(&mut k), rd(&mut k));
    let idle = k.reg(RegClass::Pred);
    let v = f(&mut k);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mov.u32 {chunk}, %ctaid.y;"));
    k.line(format!("mul.lo.u32 {chunk}, {chunk}, {SCORE_ROW_BLOCKS};"));
    k.line(format!("mad.wide.u32 {a}, {row}, 4, {pos};"));
    k.line(format!("ld.global.u32 {nb}, [{a}];"));
    k.line(format!("add.u32 {nb}, {nb}, 1;"));
    k.line(format!("shr.u32 {nb}, {nb}, 2;"));
    k.line(format!("setp.ge.u32 {idle}, {chunk}, {nb};"));
    k.line(format!("@{idle} bra done;"));
    // the row's queries as [k][head]: element hk = head * 128 + k at (k * 4 + head) * 4
    k.line(format!("mov.u64 {qbase}, smem;"));
    for half in 0..2u32 {
        let (head, kk) = (r(&mut k), r(&mut k));
        k.line(format!("add.u32 {idx}, {tid}, {};", half * SCORE_THREADS));
        k.line(format!("shr.u32 {head}, {idx}, 7;"));
        k.line(format!("and.b32 {kk}, {idx}, {};", w - 1));
        k.line(format!(
            "mad.lo.u32 {idx}, {row}, {}, {idx};",
            INDEX_HEADS * w
        ));
        k.line(format!("mad.wide.u32 {a}, {idx}, 4, {iqr};"));
        k.line(format!("ld.global.f32 {v}, [{a}];"));
        k.line(format!("mad.lo.u32 {idx}, {kk}, {INDEX_HEADS}, {head};"));
        k.line(format!("mad.wide.u32 {saddr}, {idx}, 4, {qbase};"));
        k.line(format!("st.shared.f32 [{saddr}], {v};"));
    }
    k.line("bar.sync 0;");
    k.line(format!("add.u32 {j}, {chunk}, {tid};"));
    k.line(format!("setp.ge.u32 {idle}, {j}, {nb};"));
    k.line(format!("@{idle} bra done;"));
    k.line(format!("shr.u32 {idx}, {j}, 2;"));
    k.line(format!("mad.lo.u32 {idx}, {row}, {max_blocks}, {idx};"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 4, {table};"));
    k.line(format!("ld.global.u32 {block}, [{a}];"));
    let (deep, lane_base) = (k.reg(RegClass::Pred), rd(&mut k));
    emit_lane_select(
        &mut k,
        (block, deep, lane_base),
        (reach, tier_from),
        (lanes_tier, index_keys),
    );
    k.line(format!("and.b32 {idx}, {j}, 3;"));
    k.line(format!(
        "mad.lo.u32 {idx}, {block}, {INDEX_KEYS_PER_POOL_BLOCK}, {idx};"
    ));
    k.line(format!("mul.lo.u32 {idx}, {idx}, {w};"));
    k.line(format!("mad.wide.u32 {a}, {idx}, 2, {lane_base};"));
    let acc: Vec<Reg> = (0..4).map(|_| f(&mut k)).collect();
    for reg in &acc {
        k.line(format!("mov.b32 {reg}, 0f00000000;"));
    }
    let words: Vec<Reg> = (0..32).map(|_| r(&mut k)).collect();
    let q: Vec<Reg> = (0..4).map(|_| f(&mut k)).collect();
    let (h_lo, h_hi) = (k.reg(RegClass::B16), k.reg(RegClass::B16));
    let key = f(&mut k);
    // two batches of eight 16-byte loads (64 halves each), then their 64 steps of k
    for batch in 0..2u32 {
        for (quad, regs) in words.chunks(4).enumerate() {
            k.line(format!(
                "ld.global.v4.b32 {{{}, {}, {}, {}}}, [{a}+{}];",
                regs[0],
                regs[1],
                regs[2],
                regs[3],
                batch * 128 + quad as u32 * 16
            ));
        }
        for (word, reg) in words.iter().enumerate() {
            k.line(format!("mov.b32 {{{h_lo}, {h_hi}}}, {reg};"));
            for (part, half) in [h_lo, h_hi].into_iter().enumerate() {
                let kk = batch * 64 + word as u32 * 2 + part as u32;
                k.line(format!("cvt.f32.f16 {key}, {half};"));
                k.line(format!(
                    "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{qbase}+{}];",
                    q[0],
                    q[1],
                    q[2],
                    q[3],
                    kk * INDEX_HEADS * 4
                ));
                emit_fma4(&mut k, &acc, &q, key);
            }
        }
    }
    let (score, clipped) = (f(&mut k), f(&mut k));
    emit_score(&mut k, score, &acc, clipped);
    k.line(format!("mul.wide.u32 {a}, {row}, {stride};"));
    k.line(format!("shl.b64 {a}, {a}, 2;"));
    k.line(format!("add.u64 {a}, {a}, {scores};"));
    k.line(format!("mad.wide.u32 {a}, {j}, 4, {a};"));
    k.line(format!("st.global.f32 [{a}], {score};"));
    k.label("done")?;
    k.line("ret;");
    k.finish()
}

/// Emits `key = ordered(bits)`: `bits | 0x8000_0000` for a clear sign bit, `!bits` for a set one, `0` for a NaN.
fn emit_ordered(k: &mut KernelBuilder, key: Reg, bits: Reg) {
    let (magnitude, flipped) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    let (nan, negative) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    k.line(format!("and.b32 {magnitude}, {bits}, 0x7fffffff;"));
    k.line(format!("setp.gt.u32 {nan}, {magnitude}, 0x7f800000;"));
    k.line(format!("setp.lt.s32 {negative}, {bits}, 0;"));
    k.line(format!("not.b32 {flipped}, {bits};"));
    k.line(format!("or.b32 {key}, {bits}, 0x80000000;"));
    k.line(format!("@{negative} mov.b32 {key}, {flipped};"));
    k.line(format!("@{nan} mov.b32 {key}, 0;"));
}

/// Builds `qsa_index_select` for `target`: **each row's top 512 blocks**, one block a row. Parameters `scores, pos,
/// select, score_stride, select_words`: writes every word of `select[row]`, bit `j` set iff block `j` is selected
/// (bits `j >= nb` clear); a row with `nb <= 512` sets every bit below `nb` and reads no score. Otherwise a radix select
/// on the ordered score (digits of 11, 11 and 10 bits, high to low, a histogram of shared integer adds each) finds the
/// 512th key's score `T` and how many blocks scoring `T` it takes; the blocks above `T` are taken, and those at `T` in
/// ascending `j` up to that count. The first `SELECT_CACHE` ordered scores stay in shared memory, so a row reads its
/// scores once (a row past 8,192 blocks reads the rest at each of its four passes). The words are a warp's ballot each
/// up to the row's last block, and past it zero, a thread a word: a decode row of a short context writes the engine's
/// whole selection width (2,048 words at 256K positions) without a ballot and two barriers every 512 blocks it does not
/// see. Block `(512, 1, 1)`, grid [`select_launch_config`].
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn qsa_index_select(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "qsa_index_select")?;
    k.exact_block([SELECT_THREADS, 1, 1])?;
    k.shared(SELECT_SHARED_BYTES, 0);
    for name in ["scores", "pos", "select"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["score_stride", "select_words"] {
        k.param(name, ArgKind::U32)?;
    }
    let (scores, pos, select) = (
        k.ld_param("scores")?,
        k.ld_param("pos")?,
        k.ld_param("select")?,
    );
    let (stride, select_words) = (k.ld_param("score_stride")?, k.ld_param("select_words")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let (tid, lane, wid, row, nb, prefix, mask, remaining) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (j, key, bits, tmp) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (a, row_scores, sbase, saddr) = (rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k));
    let (all, leader, last_lane, end, cached, uncached) = (
        p(&mut k),
        p(&mut k),
        p(&mut k),
        p(&mut k),
        p(&mut k),
        p(&mut k),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("setp.eq.u32 {leader}, {lane}, 0;"));
    k.line(format!("setp.eq.u32 {last_lane}, {lane}, 31;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mad.wide.u32 {a}, {row}, 4, {pos};"));
    k.line(format!("ld.global.u32 {nb}, [{a}];"));
    k.line(format!("add.u32 {nb}, {nb}, 1;"));
    k.line(format!("shr.u32 {nb}, {nb}, 2;"));
    k.line(format!("mul.wide.u32 {row_scores}, {row}, {stride};"));
    k.line(format!("shl.b64 {row_scores}, {row_scores}, 2;"));
    k.line(format!("add.u64 {row_scores}, {row_scores}, {scores};"));
    k.line(format!("mov.u64 {sbase}, smem;"));
    k.line(format!("mov.u32 {prefix}, 0;"));
    k.line(format!("mov.u32 {mask}, 0;"));
    k.line(format!("mov.u32 {remaining}, {INDEX_BUDGET_BLOCKS};"));
    let (hist, warps, found) = (rd(&mut k), rd(&mut k), rd(&mut k));
    k.line(format!("add.u64 {hist}, {sbase}, {SELECT_HIST};"));
    k.line(format!("add.u64 {warps}, {sbase}, {SELECT_WARPS};"));
    k.line(format!("add.u64 {found}, {sbase}, {SELECT_FOUND};"));
    k.line(format!("setp.le.u32 {all}, {nb}, {INDEX_BUDGET_BLOCKS};"));
    k.line(format!("@{all} bra final;"));

    // the key of block j (j < nb): from the cache below SELECT_CACHE, else from scores; `fill` stores it in the cache
    let load_key = |k: &mut KernelBuilder, guard: Option<Reg>, fill: bool| {
        let both = |k: &mut KernelBuilder, extra: Reg, out: Reg| {
            match guard {
                Some(g) => k.line(format!("and.pred {out}, {g}, {extra};")),
                None => k.line(format!("mov.pred {out}, {extra};")),
            };
        };
        k.line(format!("setp.lt.u32 {cached}, {j}, {SELECT_CACHE};"));
        k.line(format!("mad.wide.u32 {saddr}, {j}, 4, {sbase};"));
        if fill {
            k.line(format!("mad.wide.u32 {a}, {j}, 4, {row_scores};"));
            match guard {
                Some(g) => k.line(format!("@{g} ld.global.b32 {bits}, [{a}];")),
                None => k.line(format!("ld.global.b32 {bits}, [{a}];")),
            };
            emit_ordered(k, key, bits);
            both(k, cached, uncached);
            k.line(format!("@{uncached} st.shared.u32 [{saddr}], {key};"));
        } else {
            k.line(format!("not.pred {uncached}, {cached};"));
            both(k, uncached, uncached);
            k.line(format!("mov.u32 {bits}, 0;"));
            k.line(format!("mad.wide.u32 {a}, {j}, 4, {row_scores};"));
            k.line(format!("@{uncached} ld.global.b32 {bits}, [{a}];"));
            emit_ordered(k, key, bits);
            both(k, cached, cached);
            k.line(format!("@{cached} ld.shared.u32 {key}, [{saddr}];"));
        }
    };

    let (bin, matched) = (r(&mut k), p(&mut k));
    let hv: Vec<Reg> = (0..4).map(|_| r(&mut k)).collect();
    let (sum, incl, before, total, above, upto, other) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (valid, lower, reaches, hit) = (p(&mut k), p(&mut k), p(&mut k), p(&mut k));
    for (pass, &(shift, width)) in SELECT_DIGITS.iter().enumerate() {
        let digit = (1u32 << width) - 1;
        for c in 0..SELECT_BINS / SELECT_THREADS {
            k.line(format!("mad.wide.u32 {saddr}, {tid}, 4, {hist};"));
            k.line(format!(
                "st.shared.u32 [{saddr}+{}], 0;",
                c * SELECT_THREADS * 4
            ));
        }
        k.line("bar.sync 0;");
        k.line(format!("mov.u32 {j}, {tid};"));
        k.label(&format!("hist_loop_{pass}"))?;
        k.line(format!("setp.ge.u32 {end}, {j}, {nb};"));
        k.line(format!("@{end} bra hist_done_{pass};"));
        load_key(&mut k, None, pass == 0);
        k.line(format!("and.b32 {tmp}, {key}, {mask};"));
        k.line(format!("setp.eq.u32 {matched}, {tmp}, {prefix};"));
        k.line(format!("shr.u32 {bin}, {key}, {shift};"));
        k.line(format!("and.b32 {bin}, {bin}, {digit};"));
        k.line(format!("mad.wide.u32 {saddr}, {bin}, 4, {hist};"));
        k.line(format!("@{matched} red.shared.add.u32 [{saddr}], 1;"));
        k.line(format!("add.u32 {j}, {j}, {SELECT_THREADS};"));
        k.line(format!("bra hist_loop_{pass};"));
        k.label(&format!("hist_done_{pass}"))?;
        k.line("bar.sync 0;");
        // thread t holds bins 4t .. 4t + 3; the count above a bin is the total less the inclusive prefix
        k.line(format!("mad.wide.u32 {saddr}, {tid}, 16, {hist};"));
        k.line(format!(
            "ld.shared.v4.u32 {{{}, {}, {}, {}}}, [{saddr}];",
            hv[0], hv[1], hv[2], hv[3]
        ));
        k.line(format!("add.u32 {sum}, {}, {};", hv[0], hv[1]));
        k.line(format!("add.u32 {sum}, {sum}, {};", hv[2]));
        k.line(format!("add.u32 {sum}, {sum}, {};", hv[3]));
        k.line(format!("mov.u32 {incl}, {sum};"));
        for offset in [1, 2, 4, 8, 16] {
            k.line(format!(
                "shfl.sync.up.b32 {other}|{valid}, {incl}, {offset}, 0, 0xffffffff;"
            ));
            k.line(format!("@{valid} add.u32 {incl}, {incl}, {other};"));
        }
        k.line(format!("mad.wide.u32 {saddr}, {wid}, 4, {warps};"));
        k.line(format!("@{last_lane} st.shared.u32 [{saddr}], {incl};"));
        k.line("bar.sync 0;");
        k.line(format!("mov.u32 {before}, 0;"));
        k.line(format!("mov.u32 {total}, 0;"));
        for word in 0..SELECT_THREADS / 32 {
            k.line(format!("ld.shared.u32 {other}, [{warps}+{}];", word * 4));
            k.line(format!("add.u32 {total}, {total}, {other};"));
            k.line(format!("setp.gt.u32 {lower}, {wid}, {word};"));
            k.line(format!("@{lower} add.u32 {before}, {before}, {other};"));
        }
        k.line(format!("add.u32 {above}, {before}, {incl};"));
        k.line(format!("sub.u32 {above}, {total}, {above};"));
        for b in (0..4).rev() {
            k.line(format!("setp.lt.u32 {lower}, {above}, {remaining};"));
            k.line(format!("add.u32 {upto}, {above}, {};", hv[b]));
            k.line(format!("setp.le.u32 {reaches}, {remaining}, {upto};"));
            k.line(format!("and.pred {hit}, {lower}, {reaches};"));
            k.line(format!("shl.b32 {tmp}, {tid}, 2;"));
            k.line(format!("add.u32 {tmp}, {tmp}, {b};"));
            k.line(format!("@{hit} st.shared.u32 [{found}], {tmp};"));
            k.line(format!("sub.u32 {tmp}, {remaining}, {above};"));
            k.line(format!("@{hit} st.shared.u32 [{found}+4], {tmp};"));
            k.line(format!("mov.u32 {above}, {upto};"));
        }
        k.line("bar.sync 0;");
        k.line(format!("ld.shared.u32 {bin}, [{found}];"));
        k.line(format!("ld.shared.u32 {remaining}, [{found}+4];"));
        k.line(format!("shl.b32 {bin}, {bin}, {shift};"));
        k.line(format!("or.b32 {prefix}, {prefix}, {bin};"));
        k.line(format!("or.b32 {mask}, {mask}, 0x{:08x};", digit << shift));
    }

    // the words: a warp's ballot is a word; the blocks at T are taken in ascending j while the count lasts
    k.label("final")?;
    let (carry, base, elements, gt_word, eq_word, count, take, low, word) = (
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
    let (inside, ranked, greater, equal, none, stores) = (
        p(&mut k),
        p(&mut k),
        p(&mut k),
        p(&mut k),
        p(&mut k),
        p(&mut k),
    );
    k.line(format!("mov.u32 {carry}, 0;"));
    k.line(format!("mov.u32 {base}, 0;"));
    k.line(format!("shl.b32 {elements}, {select_words}, 5;"));
    k.line(format!("mov.u32 {key}, 0;"));
    k.label("word_loop")?;
    k.line(format!("setp.ge.u32 {end}, {base}, {elements};"));
    k.line(format!("@{end} bra done;"));
    // past the blocks the row sees every word is zero: no more ballots
    k.line(format!("setp.ge.u32 {end}, {base}, {nb};"));
    k.line(format!("@{end} bra zeros;"));
    k.line(format!("add.u32 {j}, {base}, {tid};"));
    k.line(format!("setp.lt.u32 {inside}, {j}, {nb};"));
    k.line(format!("not.pred {ranked}, {all};"));
    k.line(format!("and.pred {ranked}, {ranked}, {inside};"));
    load_key(&mut k, Some(ranked), false);
    k.line(format!("setp.gt.u32 {greater}, {key}, {prefix};"));
    k.line(format!("or.pred {greater}, {greater}, {all};"));
    k.line(format!("and.pred {greater}, {greater}, {inside};"));
    k.line(format!("setp.eq.u32 {equal}, {key}, {prefix};"));
    k.line(format!("and.pred {equal}, {equal}, {ranked};"));
    k.line(format!(
        "vote.sync.ballot.b32 {gt_word}, {greater}, 0xffffffff;"
    ));
    k.line(format!(
        "vote.sync.ballot.b32 {eq_word}, {equal}, 0xffffffff;"
    ));
    k.line(format!("popc.b32 {count}, {eq_word};"));
    k.line(format!("mad.wide.u32 {saddr}, {wid}, 4, {warps};"));
    k.line(format!("@{leader} st.shared.u32 [{saddr}], {count};"));
    k.line("bar.sync 0;");
    k.line(format!("mov.u32 {before}, {carry};"));
    k.line(format!("mov.u32 {total}, 0;"));
    for w in 0..SELECT_THREADS / 32 {
        k.line(format!("ld.shared.u32 {other}, [{warps}+{}];", w * 4));
        k.line(format!("add.u32 {total}, {total}, {other};"));
        k.line(format!("setp.gt.u32 {lower}, {wid}, {w};"));
        k.line(format!("@{lower} add.u32 {before}, {before}, {other};"));
    }
    // take = min(remaining - before, count) where remaining > before, else 0
    k.line(format!("setp.gt.u32 {lower}, {remaining}, {before};"));
    k.line(format!("sub.u32 {take}, {remaining}, {before};"));
    k.line(format!("min.u32 {take}, {take}, {count};"));
    k.line(format!("selp.b32 {take}, {take}, 0, {lower};"));
    k.label("take_loop")?;
    k.line(format!("setp.eq.u32 {none}, {take}, 0;"));
    k.line(format!("@{none} bra taken;"));
    k.line(format!("neg.s32 {low}, {eq_word};"));
    k.line(format!("and.b32 {low}, {low}, {eq_word};"));
    k.line(format!("or.b32 {gt_word}, {gt_word}, {low};"));
    k.line(format!("xor.b32 {eq_word}, {eq_word}, {low};"));
    k.line(format!("sub.u32 {take}, {take}, 1;"));
    k.line("bra take_loop;");
    k.label("taken")?;
    k.line(format!("shr.u32 {word}, {base}, 5;"));
    k.line(format!("add.u32 {word}, {word}, {wid};"));
    k.line(format!("setp.lt.u32 {stores}, {word}, {select_words};"));
    k.line(format!("and.pred {stores}, {stores}, {leader};"));
    k.line(format!("mad.lo.u32 {tmp}, {row}, {select_words}, {word};"));
    k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {select};"));
    k.line(format!("@{stores} st.global.b32 [{a}], {gt_word};"));
    k.line(format!("add.u32 {carry}, {carry}, {total};"));
    k.line("bar.sync 0;");
    k.line(format!("add.u32 {base}, {base}, {SELECT_THREADS};"));
    k.line("bra word_loop;");
    // the words past the row's blocks, a thread a word
    k.label("zeros")?;
    k.line(format!("mov.u32 {key}, 0;"));
    k.line(format!("shr.u32 {word}, {base}, 5;"));
    k.line(format!("add.u32 {word}, {word}, {tid};"));
    k.label("zero_loop")?;
    k.line(format!("setp.ge.u32 {end}, {word}, {select_words};"));
    k.line(format!("@{end} bra done;"));
    k.line(format!("mad.lo.u32 {tmp}, {row}, {select_words}, {word};"));
    k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {select};"));
    k.line(format!("st.global.b32 [{a}], {key};"));
    k.line(format!("add.u32 {word}, {word}, {SELECT_THREADS};"));
    k.line("bra zero_loop;");
    k.label("done")?;
    k.line("ret;");
    k.finish()
}

/// The launch of [`qsa_index_prep`] for `m` rows.
#[must_use]
pub fn prep_launch_config(m: u32) -> Option<LaunchConfig> {
    (m > 0).then_some(LaunchConfig {
        grid: [m, 1, 1],
        block: [PREP_THREADS, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The launch of [`qsa_index_ring`] for `seats` seats.
#[must_use]
pub fn ring_launch_config(seats: u32) -> Option<LaunchConfig> {
    (seats > 0).then_some(LaunchConfig {
        grid: [seats, 1, 1],
        block: [INDEX_WIDTH, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The launch of [`qsa_index_scores`] for `seats` seats of `per` rows, `most_blocks` the most blocks a row of the pass
/// sees (`(last position + 1) / 4` of its furthest row). A pass whose rows see no block still launches one chunk, which
/// returns at once.
#[must_use]
pub fn scores_launch_config(seats: u32, per: u32, most_blocks: u32) -> Option<LaunchConfig> {
    let tiles = u64::from(seats) * u64::from(per.div_ceil(SCORE_TILE_ROWS));
    let chunks = most_blocks.div_ceil(SCORE_BLOCK_SPAN).max(1);
    (tiles > 0 && tiles < 1 << 31 && chunks <= 65_535).then(|| LaunchConfig {
        grid: [u32::try_from(tiles).unwrap_or(u32::MAX), chunks, 1],
        block: [SCORE_THREADS, 1, 1],
        dynamic_shared_bytes: SCORE_SHARED_BYTES,
    })
}

/// The launch of [`qsa_index_scores_row`] for `m` rows, `most_blocks` as in [`scores_launch_config`].
#[must_use]
pub fn scores_row_launch_config(m: u32, most_blocks: u32) -> Option<LaunchConfig> {
    let chunks = most_blocks.div_ceil(SCORE_ROW_BLOCKS).max(1);
    (m > 0 && chunks <= 65_535).then_some(LaunchConfig {
        grid: [m, chunks, 1],
        block: [SCORE_THREADS, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The launch of [`qsa_index_select`] for `m` rows.
#[must_use]
pub fn select_launch_config(m: u32) -> Option<LaunchConfig> {
    (m > 0).then_some(LaunchConfig {
        grid: [m, 1, 1],
        block: [SELECT_THREADS, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The rotary of a head at position `position`, the kernels' order: `(lo, hi) -> (lo c - hi s, lo s + hi c)` over the
/// first `2 * INDEX_ROTARY_HALF` elements.
fn rotate_reference(head: &mut [f32], cos: &[f32], sin: &[f32], position: usize) {
    let half = INDEX_ROTARY_HALF as usize;
    for i in 0..half {
        let (c, s) = (cos[position * half + i], sin[position * half + i]);
        let (lo, hi) = (head[i], head[i + half]);
        head[i] = lo * c - hi * s;
        head[i + half] = lo * s + hi * c;
    }
}

/// **A block key by the definition**: the four raw keys summed from `+0` in order, times `0.25`, normed with `k_gain`,
/// rotated to `first` (the block's first position) and rounded to `f16`.
#[must_use]
pub fn block_key_reference(
    raw: [&[f32]; 4],
    k_gain: &[f32],
    cos: &[f32],
    sin: &[f32],
    first: usize,
    eps: f32,
) -> Vec<u16> {
    let width = INDEX_WIDTH as usize;
    let mut pooled = vec![0.0_f32; width];
    for (e, slot) in pooled.iter_mut().enumerate() {
        let mut sum = 0.0_f32;
        for key in raw {
            sum += key[e];
        }
        *slot = sum * 0.25;
    }
    let mut key = rms_norm_reference(&pooled, k_gain, eps);
    rotate_reference(&mut key, cos, sin, first);
    key.into_iter().map(f32_to_f16_bits).collect()
}

/// One pass's inputs to [`prep_reference`], the buffers of [`qsa_index_prep`] and [`qsa_index_ring`].
#[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
pub(crate) struct PrepPass<'a> {
    pub(crate) iq: &'a [f32],
    pub(crate) ik: &'a [f32],
    pub(crate) q_gain: &'a [f32],
    pub(crate) k_gain: &'a [f32],
    pub(crate) cos: &'a [f32],
    pub(crate) sin: &'a [f32],
    pub(crate) pos: &'a [u32],
    pub(crate) table: &'a [u32],
    pub(crate) pages: &'a [u32],
    pub(crate) per: usize,
    pub(crate) max_blocks: usize,
    pub(crate) eps: f32,
}

#[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
/// **The host definition of [`qsa_index_prep`] then [`qsa_index_ring`]** over one pass: returns `iqr`, writes the
/// blocks that close into `index_keys` (`f16` bits) and each seat's open tail into `ring`.
#[must_use]
pub(crate) fn prep_reference(
    pass: &PrepPass<'_>,
    ring: &mut [f32],
    index_keys: &mut [u16],
) -> Vec<f32> {
    let (width, heads) = (INDEX_WIDTH as usize, INDEX_HEADS as usize);
    let m = pass.pos.len();
    let raw = |row: usize| &pass.ik[row * width..(row + 1) * width];
    let mut iqr = vec![0.0_f32; m * heads * width];
    for row in 0..m {
        let position = pass.pos[row] as usize;
        let seat = row / pass.per;
        let first = pass.pos[seat * pass.per] as usize;
        for h in 0..heads {
            let at = (row * heads + h) * width;
            let mut q = rms_norm_reference(&pass.iq[at..at + width], pass.q_gain, pass.eps);
            rotate_reference(&mut q, pass.cos, pass.sin, position);
            iqr[at..at + width].copy_from_slice(&q);
        }
        if (position + 1).is_multiple_of(4) {
            let q0 = position - 3;
            let page = pass.pages[seat] as usize;
            let keys: [&[f32]; 4] = std::array::from_fn(|t| {
                if q0 + t >= first {
                    raw(row + t - 3)
                } else {
                    &ring[(page * 4 + t) * width..(page * 4 + t + 1) * width]
                }
            });
            let key = block_key_reference(keys, pass.k_gain, pass.cos, pass.sin, q0, pass.eps);
            let block = pass.table[row * pass.max_blocks + q0 / 16] as usize;
            let at = (block * 4 + (q0 % 16) / 4) * width;
            index_keys[at..at + width].copy_from_slice(&key);
        }
    }
    for seat in 0..m / pass.per {
        let last_row = seat * pass.per + pass.per - 1;
        let (first, last) = (
            pass.pos[seat * pass.per] as usize,
            pass.pos[last_row] as usize,
        );
        let page = pass.pages[seat] as usize;
        for q in ((last + 1) / 4 * 4).max(first)..=last {
            let at = (page * 4 + q % 4) * width;
            ring[at..at + width].copy_from_slice(raw(last_row - (last - q)));
        }
    }
    iqr
}

/// **Block `j`'s score for a row's queries** (`[4][128]`) and the block's `f16` key: the kernels' chains, step for step.
#[must_use]
pub fn block_score_reference(queries: &[f32], key: &[u16]) -> f32 {
    let width = INDEX_WIDTH as usize;
    let mut score = 0.0_f32;
    for query in queries.chunks(width).take(INDEX_HEADS as usize) {
        let mut dot = 0.0_f32;
        for (q, k) in query.iter().zip(key) {
            dot = q.mul_add(f16_bits_to_f32(*k), dot);
        }
        score += dot.max(0.0);
    }
    score / score_root()
}

/// **The host definition of the score kernels**: each row's `nb = (pos + 1) / 4` scores.
#[must_use]
pub fn scores_reference(
    iqr: &[f32],
    index_keys: &[u16],
    pos: &[u32],
    table: &[u32],
    max_blocks: usize,
) -> Vec<Vec<f32>> {
    let width = (INDEX_WIDTH * INDEX_HEADS) as usize;
    let key_width = INDEX_WIDTH as usize;
    pos.iter()
        .enumerate()
        .map(|(row, &position)| {
            let queries = &iqr[row * width..(row + 1) * width];
            (0..(position as usize + 1) / 4)
                .map(|j| {
                    let block = table[row * max_blocks + j / 4] as usize;
                    let at = (block * 4 + j % 4) * key_width;
                    block_score_reference(queries, &index_keys[at..at + key_width])
                })
                .collect()
        })
        .collect()
}

/// `ordered(x)`: a map of `f32` to `u32` that keeps the order, every NaN at `0` (below `-inf`).
#[must_use]
pub fn ordered_score(x: f32) -> u32 {
    let bits = x.to_bits();
    if x.is_nan() {
        0
    } else if bits & 0x8000_0000 == 0 {
        bits | 0x8000_0000
    } else {
        !bits
    }
}

/// Block `j`'s 64-bit selection key: the larger wins, an equal score going to the lower block.
#[must_use]
pub fn selection_key(score: f32, j: u32) -> u64 {
    (u64::from(ordered_score(score)) << 32) | u64::from(u32::MAX - j)
}

/// **The host definition of [`qsa_index_select`]**: a row's `nb` scores to its `select_words` words, the top
/// `min(512, nb)` blocks by [`selection_key`].
#[must_use]
pub fn select_reference(scores: &[f32], select_words: usize) -> Vec<u32> {
    let mut keys: Vec<(u64, usize)> = scores
        .iter()
        .enumerate()
        .map(|(j, &s)| (selection_key(s, j as u32), j))
        .collect();
    keys.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
    let mut words = vec![0_u32; select_words];
    for &(_, j) in keys.iter().take(INDEX_BUDGET_BLOCKS as usize) {
        words[j / 32] |= 1 << (j % 32);
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kernel_builds_for_every_target_with_its_parameters() {
        for target in Target::ALL {
            let prep = qsa_index_prep(target, PageStride::Packed).unwrap();
            assert_eq!(prep.descriptor.args.len(), 15);
            assert_eq!(prep.descriptor.bounds.exact_block, Some([640, 1, 1]));
            assert_eq!(
                qsa_index_ring(target, PageStride::Packed)
                    .unwrap()
                    .descriptor
                    .args
                    .len(),
                5
            );
            let tile = qsa_index_scores(target).unwrap();
            assert_eq!(tile.descriptor.args.len(), 11);
            assert_eq!(
                tile.descriptor.bounds.max_dynamic_shared_bytes,
                SCORE_SHARED_BYTES
            );
            assert_eq!(
                qsa_index_scores_row(target).unwrap().descriptor.args.len(),
                10
            );
            assert_eq!(qsa_index_select(target).unwrap().descriptor.args.len(), 5);
        }
    }

    #[test]
    fn the_launches_cover_the_rows_and_the_chunks() {
        let c = scores_launch_config(3, 45, 2001).unwrap();
        assert_eq!(c.grid, [6, 8, 1]);
        assert_eq!(c.dynamic_shared_bytes, SCORE_SHARED_BYTES);
        assert_eq!(scores_launch_config(1, 1, 0).unwrap().grid, [1, 1, 1]);
        assert!(scores_launch_config(0, 1, 5).is_none());
        assert_eq!(scores_row_launch_config(7, 513).unwrap().grid, [7, 3, 1]);
        assert_eq!(select_launch_config(9).unwrap().grid, [9, 1, 1]);
        assert_eq!(prep_launch_config(4).unwrap().block, [640, 1, 1]);
        assert!(ring_launch_config(0).is_none());
    }

    #[test]
    fn the_ordered_map_keeps_the_order_and_puts_nan_below_minus_infinity() {
        let sorted = [
            f32::NEG_INFINITY,
            -3.0e38,
            -1.0,
            -1.0e-40,
            -0.0,
            0.0,
            1.0e-40,
            1.0,
            3.0e38,
            f32::INFINITY,
        ];
        for pair in sorted.windows(2) {
            assert!(ordered_score(pair[0]) < ordered_score(pair[1]), "{pair:?}");
        }
        assert_eq!(ordered_score(f32::NAN), 0);
        assert_eq!(ordered_score(-f32::NAN), 0);
        assert!(ordered_score(f32::NEG_INFINITY) > 0);
        // the 64-bit key: the score first, then the lower block
        assert!(selection_key(2.0, 9) > selection_key(1.0, 0));
        assert!(selection_key(1.0, 3) > selection_key(1.0, 4));
        assert!(selection_key(f32::NEG_INFINITY, 1000) > selection_key(f32::NAN, 0));
    }

    fn selected(words: &[u32]) -> Vec<usize> {
        (0..words.len() * 32)
            .filter(|j| words[j / 32] >> (j % 32) & 1 == 1)
            .collect()
    }

    #[test]
    fn equal_scores_go_to_the_lower_blocks() {
        let scores = vec![1.0_f32; 600];
        assert_eq!(
            selected(&select_reference(&scores, 19)),
            (0..512).collect::<Vec<_>>()
        );
        // one better block late in the row takes the place of block 511
        let mut scores = vec![1.0_f32; 600];
        scores[599] = 1.5;
        let mut expected: Vec<usize> = (0..511).collect();
        expected.push(599);
        assert_eq!(selected(&select_reference(&scores, 19)), expected);
    }

    #[test]
    fn a_nan_is_selected_last() {
        let mut scores = vec![f32::NEG_INFINITY; 513];
        scores[0] = f32::NAN;
        let chosen = selected(&select_reference(&scores, 17));
        assert_eq!(chosen, (1..513).collect::<Vec<_>>());
        // a NaN among fewer blocks than the budget is selected: every block is
        let mut scores = vec![0.5_f32; 300];
        scores[7] = f32::NAN;
        assert_eq!(
            selected(&select_reference(&scores, 10)),
            (0..300).collect::<Vec<_>>()
        );
    }

    #[test]
    fn up_to_512_blocks_select_every_block_and_none_past_nb() {
        for nb in [0usize, 1, 2, 31, 32, 33, 511, 512] {
            let scores: Vec<f32> = (0..nb).map(|j| (j as f32 * 0.37).sin()).collect();
            let words = select_reference(&scores, 20);
            assert_eq!(selected(&words), (0..nb).collect::<Vec<_>>());
        }
        let scores: Vec<f32> = (0..513).map(|j| j as f32).collect();
        assert_eq!(
            selected(&select_reference(&scores, 20)),
            (1..513).collect::<Vec<_>>()
        );
    }

    #[test]
    fn the_selection_is_the_set_of_blocks_fewer_than_512_keys_beat() {
        // an independent definition: block j is selected iff fewer than 512 keys are larger than its own
        let mut state = 0x9e37_79b9_u32;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let palette = [0.0_f32, -0.0, 1.0, 2.0, f32::NAN, f32::INFINITY, -1.0];
        for nb in [513usize, 700, 1024, 2000] {
            for tied in [false, true] {
                let scores: Vec<f32> = (0..nb)
                    .map(|_| {
                        if tied {
                            palette[next() as usize % palette.len()]
                        } else {
                            f32::from_bits(next())
                        }
                    })
                    .collect();
                let keys: Vec<u64> = scores
                    .iter()
                    .enumerate()
                    .map(|(j, &s)| selection_key(s, j as u32))
                    .collect();
                let expected: Vec<usize> = (0..nb)
                    .filter(|&j| keys.iter().filter(|&&other| other > keys[j]).count() < 512)
                    .collect();
                let words = select_reference(&scores, nb.div_ceil(32) + 1);
                assert_eq!(selected(&words), expected, "nb {nb}, tied {tied}");
                assert_eq!(expected.len(), 512);
            }
        }
    }

    #[test]
    fn a_score_is_the_sum_of_the_clipped_dots_over_the_root() {
        // head 0 dots to 2, head 1 to -3 (clipped), heads 2 and 3 to 1: (2 + 0 + 1 + 1) / sqrt(128)
        let mut queries = vec![0.0_f32; 512];
        queries[0] = 2.0;
        queries[128] = -3.0;
        queries[256] = 1.0;
        queries[384] = 0.5;
        let mut key = vec![f32_to_f16_bits(0.0); 128];
        key[0] = f32_to_f16_bits(1.0);
        queries[384 + 1] = 0.25;
        key[1] = f32_to_f16_bits(2.0);
        assert_eq!(block_score_reference(&queries, &key), 4.0 / 128f32.sqrt());
        // a NaN dot is clipped to zero; a zero score is +0
        queries[128] = f32::NAN;
        assert_eq!(block_score_reference(&queries, &key), 4.0 / 128f32.sqrt());
        let zero = block_score_reference(&vec![-1.0; 512], &vec![f32_to_f16_bits(1.0); 128]);
        assert_eq!(zero.to_bits(), 0);
    }
}

/// **Card tests**: each kernel against the host definition, bit for bit. Run:
/// `cargo test --release -p tenta-backend-nvidia --features nvidia --lib stream_qsa::card -- --ignored --nocapture
/// --test-threads=1`.
#[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
mod card {
    use super::*;
    use crate::driver::{Arg, Driver};
    use crate::engine::load_kernel;

    struct Rng(u64);
    impl Rng {
        fn unit(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 33) as usize % n
        }
    }

    fn bytes_f32(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    fn bytes_u32(values: &[u32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    fn bytes_u16(values: &[u16]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    fn read_bytes(buffer: &crate::driver::DeviceBuffer, len: usize) -> Vec<u8> {
        let mut bytes = vec![0_u8; len];
        buffer.read(&mut bytes).expect("read");
        bytes
    }
    fn read_f32(buffer: &crate::driver::DeviceBuffer, n: usize) -> Vec<f32> {
        read_bytes(buffer, n * 4)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }
    fn read_u32(buffer: &crate::driver::DeviceBuffer, n: usize) -> Vec<u32> {
        read_bytes(buffer, n * 4)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    }
    fn read_u16(buffer: &crate::driver::DeviceBuffer, n: usize) -> Vec<u16> {
        read_bytes(buffer, n * 2)
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect()
    }

    /// The rotary tables of the 64-of-256 rotary (`[position][32]`) for `positions` positions.
    fn rotary_tables(positions: usize) -> (Vec<f32>, Vec<f32>) {
        let half = INDEX_ROTARY_HALF as usize;
        let (mut cos, mut sin) = (Vec::new(), Vec::new());
        for p in 0..positions {
            for i in 0..half {
                let angle = p as f64 * 1.0e7_f64.powf(-(2.0 * i as f64) / 64.0);
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
        (cos, sin)
    }

    /// A pass's seats: `firsts` the seats' first positions, `per` rows each; the table of seat `s` maps entry `b` to
    /// pool block `b * seats + (seats - 1 - s)`, its page is `seats - 1 - s`.
    struct Layout {
        pos: Vec<u32>,
        table: Vec<u32>,
        pages: Vec<u32>,
        per: usize,
        max_blocks: usize,
        pool_blocks: usize,
    }

    fn layout(firsts: &[u32], per: usize, max_blocks: usize) -> Layout {
        let seats = firsts.len();
        let pos: Vec<u32> = firsts
            .iter()
            .flat_map(|&f| (0..per as u32).map(move |r| f + r))
            .collect();
        assert!(pos.iter().all(|&p| (p as usize) < max_blocks * 16));
        let table = (0..seats * per)
            .flat_map(|row| {
                let seat = row / per;
                (0..max_blocks).map(move |b| (b * seats + (seats - 1 - seat)) as u32)
            })
            .collect();
        let pages = (0..seats).map(|s| (seats - 1 - s) as u32).collect();
        Layout {
            pos,
            table,
            pages,
            per,
            max_blocks,
            pool_blocks: seats * max_blocks,
        }
    }

    struct Prep {
        card: std::sync::Arc<crate::driver::Card>,
        _keep: Vec<std::sync::Arc<crate::driver::LoadedModule>>,
        prep: crate::driver::Function,
        ring: crate::driver::Function,
    }

    fn prep_kernels() -> Prep {
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let t = crate::engine::target_of(&card).expect("a served card");
        let mut keep = Vec::new();
        let prep = load_kernel(
            &card,
            qsa_index_prep(t, PageStride::Packed).expect("builds"),
            &mut keep,
        )
        .expect("loads");
        let ring = load_kernel(
            &card,
            qsa_index_ring(t, PageStride::Packed).expect("builds"),
            &mut keep,
        )
        .expect("loads");
        Prep {
            card,
            _keep: keep,
            prep,
            ring,
        }
    }

    /// Runs one pass's prep and ring on the card over `ring` and `keys` (the device's state before the pass) and
    /// returns `iqr` and the state after.
    #[allow(clippy::too_many_arguments)]
    fn run_prep(
        kernels: &Prep,
        pass: &PrepPass<'_>,
        ring: &[f32],
        keys: &[u16],
    ) -> (Vec<f32>, Vec<f32>, Vec<u16>) {
        let card = &kernels.card;
        let up = |bytes: &[u8]| {
            let b = card.alloc(bytes.len().max(16)).expect("alloc");
            b.write(bytes).expect("write");
            b
        };
        let m = pass.pos.len();
        let seats = m / pass.per;
        let iq = up(&bytes_f32(pass.iq));
        let ik = up(&bytes_f32(pass.ik));
        let q_gain = up(&bytes_f32(pass.q_gain));
        let k_gain = up(&bytes_f32(pass.k_gain));
        let cos = up(&bytes_f32(pass.cos));
        let sin = up(&bytes_f32(pass.sin));
        let pos = up(&bytes_u32(pass.pos));
        let table = up(&bytes_u32(pass.table));
        let pages = up(&bytes_u32(pass.pages));
        let ring_buf = up(&bytes_f32(ring));
        let keys_buf = up(&bytes_u16(keys));
        let iqr = card.alloc(m * 512 * 4).expect("alloc");
        let c = prep_launch_config(m as u32).unwrap();
        kernels
            .prep
            .launch(
                c.grid,
                c.block,
                0,
                &[
                    Arg::Ptr(&iq),
                    Arg::Ptr(&ik),
                    Arg::Ptr(&q_gain),
                    Arg::Ptr(&k_gain),
                    Arg::Ptr(&cos),
                    Arg::Ptr(&sin),
                    Arg::Ptr(&pos),
                    Arg::Ptr(&table),
                    Arg::Ptr(&pages),
                    Arg::Ptr(&ring_buf),
                    Arg::Ptr(&iqr),
                    Arg::Ptr(&keys_buf),
                    Arg::U32(pass.per as u32),
                    Arg::U32(pass.max_blocks as u32),
                    Arg::U32(pass.eps.to_bits()),
                ],
                None,
            )
            .unwrap();
        let c = ring_launch_config(seats as u32).unwrap();
        kernels
            .ring
            .launch(
                c.grid,
                c.block,
                0,
                &[
                    Arg::Ptr(&ik),
                    Arg::Ptr(&pos),
                    Arg::Ptr(&pages),
                    Arg::Ptr(&ring_buf),
                    Arg::U32(pass.per as u32),
                ],
                None,
            )
            .unwrap();
        card.synchronize().unwrap();
        (
            read_f32(&iqr, m * 512),
            read_f32(&ring_buf, ring.len()),
            read_u16(&keys_buf, keys.len()),
        )
    }

    fn same_bits_f32(device: &[f32], host: &[f32], what: &str) {
        assert_eq!(device.len(), host.len(), "{what}");
        for (i, (d, h)) in device.iter().zip(host).enumerate() {
            assert_eq!(
                d.to_bits(),
                h.to_bits(),
                "{what} at {i}: device {d} host {h}"
            );
        }
    }

    #[test]
    #[ignore = "opens card 0"]
    fn the_prep_answers_the_host_definition_at_every_offset_of_a_block() {
        let kernels = prep_kernels();
        let mut rng = Rng(0x51a5_eed5_0000_0001);
        let (cos, sin) = rotary_tables(4200);
        let gain =
            |rng: &mut Rng| -> Vec<f32> { (0..128).map(|_| 1.0 + 0.5 * rng.unit()).collect() };
        let (q_gain, k_gain) = (gain(&mut rng), gain(&mut rng));
        // a prompt pass whose seats start at each offset of a block, and a decode pass
        for (firsts, per) in [
            (vec![0_u32, 1, 2, 3, 13, 4090], 7_usize),
            (vec![3, 6, 7, 1000, 4095, 2], 1),
        ] {
            let l = layout(&firsts, per, 4200 / 16 + 1);
            let m = l.pos.len();
            let iq: Vec<f32> = (0..m * 512).map(|_| 3.0 * rng.unit()).collect();
            let ik: Vec<f32> = (0..m * 128).map(|_| 2.0 * rng.unit()).collect();
            let ring: Vec<f32> = (0..firsts.len() * 4 * 128)
                .map(|_| 2.0 * rng.unit())
                .collect();
            let keys: Vec<u16> = (0..l.pool_blocks * 4 * 128)
                .map(|_| f32_to_f16_bits(rng.unit()))
                .collect();
            let pass = PrepPass {
                iq: &iq,
                ik: &ik,
                q_gain: &q_gain,
                k_gain: &k_gain,
                cos: &cos,
                sin: &sin,
                pos: &l.pos,
                table: &l.table,
                pages: &l.pages,
                per: l.per,
                max_blocks: l.max_blocks,
                eps: 1e-6,
            };
            let (iqr, ring_after, keys_after) = run_prep(&kernels, &pass, &ring, &keys);
            let (mut host_ring, mut host_keys) = (ring.clone(), keys.clone());
            let host_iqr = prep_reference(&pass, &mut host_ring, &mut host_keys);
            same_bits_f32(&iqr, &host_iqr, "iqr");
            same_bits_f32(&ring_after, &host_ring, "ring");
            assert_eq!(keys_after, host_keys, "index keys");
            assert_ne!(keys_after, keys, "some block closes");
        }
    }

    #[test]
    #[ignore = "opens card 0"]
    fn a_block_straddling_passes_pools_the_keys_of_every_pass() {
        let kernels = prep_kernels();
        let mut rng = Rng(0x0dd5_7a1e_0000_0002);
        let (cos, sin) = rotary_tables(64);
        let q_gain: Vec<f32> = (0..128).map(|_| 1.0 + 0.5 * rng.unit()).collect();
        let k_gain: Vec<f32> = (0..128).map(|_| 1.0 + 0.5 * rng.unit()).collect();
        // one seat over passes [0, 6), [6, 14), [14], [15]: blocks 1 and 3 straddle
        let positions = 16_usize;
        let raw: Vec<f32> = (0..positions * 128).map(|_| 2.0 * rng.unit()).collect();
        let iq_all: Vec<f32> = (0..positions * 512).map(|_| rng.unit()).collect();
        let max_blocks = 2;
        let mut ring = vec![0.0_f32; 4 * 128];
        let mut keys = vec![0_u16; max_blocks * 4 * 128];
        for (from, to) in [(0_usize, 6_usize), (6, 14), (14, 15), (15, 16)] {
            let l = layout(&[from as u32], to - from, max_blocks);
            let pass = PrepPass {
                iq: &iq_all[from * 512..to * 512],
                ik: &raw[from * 128..to * 128],
                q_gain: &q_gain,
                k_gain: &k_gain,
                cos: &cos,
                sin: &sin,
                pos: &l.pos,
                table: &l.table,
                pages: &l.pages,
                per: l.per,
                max_blocks,
                eps: 1e-6,
            };
            let (_, ring_after, keys_after) = run_prep(&kernels, &pass, &ring, &keys);
            ring = ring_after;
            keys = keys_after;
        }
        // each block's key by the definition, from every raw key at once (no ring)
        for block in 0..4 {
            let four: [&[f32]; 4] =
                std::array::from_fn(|t| &raw[(4 * block + t) * 128..(4 * block + t + 1) * 128]);
            let expected = block_key_reference(four, &k_gain, &cos, &sin, 4 * block, 1e-6);
            assert_eq!(
                &keys[block * 128..(block + 1) * 128],
                expected.as_slice(),
                "block {block}"
            );
        }
    }

    /// Where a test's lanes lie: the pool alone, the store, or the store with its first slots' lanes on the card.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Lanes {
        Pool,
        Store,
        Cached,
    }

    /// Runs both score kernels and the select over one layout; checks every visible score's bits against the host
    /// and the select's words against the host's selection of the host's scores. `stored`: every odd pool block's lane
    /// lies in a mapped host store at slot `id / 2` (slots of the lane's 1,024 bytes from the lane region's base), the
    /// table naming the store's id `pool_blocks + id / 2` and the pool's copy NaN, so a lane read from the pool reaches a
    /// score; the host's scores are the pool's. [`Lanes::Cached`]: the same store, its first half of slots' lanes also on
    /// the card at the store's ids (their host copies NaN) below a reach word, the rest on the card NaN.
    fn check_scores(firsts: &[u32], per: usize, rng: &mut Rng, lanes: Lanes) {
        let (stored, cached) = (lanes != Lanes::Pool, lanes == Lanes::Cached);
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let t = crate::engine::target_of(&card).expect("a served card");
        let mut keep = Vec::new();
        let tile_kernel = load_kernel(&card, qsa_index_scores(t).unwrap(), &mut keep).unwrap();
        let row_kernel = load_kernel(&card, qsa_index_scores_row(t).unwrap(), &mut keep).unwrap();
        let select_kernel = load_kernel(&card, qsa_index_select(t).unwrap(), &mut keep).unwrap();
        let last = firsts.iter().max().unwrap() + per as u32;
        let max_blocks = (last as usize).div_ceil(16);
        let l = layout(firsts, per, max_blocks);
        let m = l.pos.len();
        let stride = max_blocks * 4;
        let select_words = stride.div_ceil(32);
        let iqr: Vec<f32> = (0..m * 512).map(|_| rng.unit()).collect();
        let keys: Vec<u16> = (0..l.pool_blocks * 512)
            .map(|_| f32_to_f16_bits(rng.unit()))
            .collect();
        let up = |bytes: &[u8]| {
            let b = card.alloc(bytes.len().max(16)).expect("alloc");
            b.write(bytes).expect("write");
            b
        };
        let (iqr_buf, keys_buf, pos_buf, table_buf) = (
            up(&bytes_f32(&iqr)),
            up(&bytes_u16(&keys)),
            up(&bytes_u32(&l.pos)),
            up(&bytes_u32(&l.table)),
        );
        let host = scores_reference(&iqr, &keys, &l.pos, &l.table, max_blocks);
        let most = host.iter().map(Vec::len).max().unwrap() as u32;
        // the odd blocks' lanes in the store, their pool copies NaN and their entries the store's ids
        let lane = 4 * 128;
        let pool_blocks = l.pool_blocks as u32;
        let (mut store, lanes_tier) = card
            .alloc_pinned_mapped(l.pool_blocks.div_ceil(2) * lane * 2)
            .expect("a mapped store");
        let slots = l.pool_blocks.div_ceil(2);
        let covered = if cached { slots / 2 } else { 0 };
        let reach_buf = up(&bytes_u32(&[pool_blocks + covered as u32]));
        let reach_at = if cached { reach_buf.address() } else { 0 };
        let (keys_buf, table_buf, tier_from) = if stored {
            let mut pool = keys.clone();
            if cached {
                pool.resize((l.pool_blocks + slots) * lane, 0x7e00);
            }
            let nan = bytes_u16(&vec![0x7e00; lane]);
            for id in (1..l.pool_blocks).step_by(2) {
                let lane_bytes = bytes_u16(&keys[id * lane..(id + 1) * lane]);
                let slot = id / 2;
                if slot < covered {
                    // below the reach: the card's copy at the store's id is read, the host's never
                    let at = (l.pool_blocks + slot) * lane;
                    pool[at..at + lane].copy_from_slice(&keys[id * lane..(id + 1) * lane]);
                    store
                        .copy_in(slot * lane * 2, &nan)
                        .expect("the store's slot");
                } else {
                    store
                        .copy_in(slot * lane * 2, &lane_bytes)
                        .expect("the store's slot");
                }
                pool[id * lane..(id + 1) * lane].fill(0x7e00);
            }
            let table: Vec<u32> = l
                .table
                .iter()
                .map(|&id| {
                    if id % 2 == 1 {
                        pool_blocks + id / 2
                    } else {
                        id
                    }
                })
                .collect();
            (up(&bytes_u16(&pool)), up(&bytes_u32(&table)), pool_blocks)
        } else {
            (keys_buf, table_buf, u32::MAX)
        };
        let sentinel = f32::from_bits(0x7fc0_dead);
        for tile in [true, false] {
            let scores = up(&bytes_f32(&vec![sentinel; m * stride]));
            if tile {
                let c = scores_launch_config(firsts.len() as u32, per as u32, most).unwrap();
                tile_kernel
                    .launch(
                        c.grid,
                        c.block,
                        c.dynamic_shared_bytes,
                        &[
                            Arg::Ptr(&iqr_buf),
                            Arg::Ptr(&keys_buf),
                            Arg::Ptr(&pos_buf),
                            Arg::Ptr(&table_buf),
                            Arg::Ptr(&scores),
                            Arg::U32(per as u32),
                            Arg::U32(max_blocks as u32),
                            Arg::U32(stride as u32),
                            Arg::U64(lanes_tier),
                            Arg::U32(tier_from),
                            Arg::U64(reach_at),
                        ],
                        None,
                    )
                    .unwrap();
            } else {
                let c = scores_row_launch_config(m as u32, most).unwrap();
                row_kernel
                    .launch(
                        c.grid,
                        c.block,
                        0,
                        &[
                            Arg::Ptr(&iqr_buf),
                            Arg::Ptr(&keys_buf),
                            Arg::Ptr(&pos_buf),
                            Arg::Ptr(&table_buf),
                            Arg::Ptr(&scores),
                            Arg::U32(max_blocks as u32),
                            Arg::U32(stride as u32),
                            Arg::U64(lanes_tier),
                            Arg::U32(tier_from),
                            Arg::U64(reach_at),
                        ],
                        None,
                    )
                    .unwrap();
            }
            let select = card.alloc(m * select_words * 4).expect("alloc");
            select.fill(0xa5).unwrap();
            let c = select_launch_config(m as u32).unwrap();
            select_kernel
                .launch(
                    c.grid,
                    c.block,
                    0,
                    &[
                        Arg::Ptr(&scores),
                        Arg::Ptr(&pos_buf),
                        Arg::Ptr(&select),
                        Arg::U32(stride as u32),
                        Arg::U32(select_words as u32),
                    ],
                    None,
                )
                .unwrap();
            card.synchronize().unwrap();
            let device = read_f32(&scores, m * stride);
            let words = read_u32(&select, m * select_words);
            let kernel = match (tile, lanes) {
                (true, Lanes::Pool) => "tile",
                (false, Lanes::Pool) => "row",
                (true, Lanes::Store) => "tile over the store",
                (false, Lanes::Store) => "row over the store",
                (true, Lanes::Cached) => "tile over the store's lanes on the card",
                (false, Lanes::Cached) => "row over the store's lanes on the card",
            };
            for (row, expected) in host.iter().enumerate() {
                let got = &device[row * stride..(row + 1) * stride];
                same_bits_f32(
                    &got[..expected.len()],
                    expected,
                    &format!("{kernel} row {row}"),
                );
                assert!(
                    got[expected.len()..]
                        .iter()
                        .all(|v| v.to_bits() == sentinel.to_bits()),
                    "{kernel} row {row} writes past its blocks"
                );
                assert_eq!(
                    &words[row * select_words..(row + 1) * select_words],
                    select_reference(expected, select_words).as_slice(),
                    "{kernel} row {row}'s selection"
                );
            }
        }
    }

    #[test]
    #[ignore = "opens card 0"]
    fn the_scores_answer_the_host_from_no_block_to_two_thousand() {
        let mut rng = Rng(0x5c0e_5000_0000_0003);
        // nb 0 .. 128, 511 .. 639, 1023 .. 1151, 1871 .. 1999 over whole tiles
        check_scores(&[0, 2045, 4094, 7487], 512, &mut rng, Lanes::Pool);
        // tiles cut short (45 rows a seat), a lone row a seat
        check_scores(&[0, 1998, 7000], 45, &mut rng, Lanes::Pool);
        check_scores(&[2, 3, 2047, 2048, 7999], 1, &mut rng, Lanes::Pool);
    }

    /// **A block's lane read from a host store mapped in place answers the pool's bits** (ignored: a card): both score
    /// kernels over tables whose every odd block lies in a mapped store's lane region (`check_scores`' `stored`), the
    /// pool's copy NaN, answer the host's scores of the pool bit for bit and its selection word for word: whole tiles of
    /// 512 rows, tiles cut short, and lone rows a seat (a decode's).
    #[test]
    #[ignore = "opens card 0"]
    fn a_lane_read_from_the_store_answers_the_pools_bits() {
        let mut rng = Rng(0x5c0e_5000_0000_0007);
        check_scores(&[0, 2045, 4094, 7487], 512, &mut rng, Lanes::Store);
        check_scores(&[0, 1998, 7000], 45, &mut rng, Lanes::Store);
        check_scores(&[2, 3, 2047, 2048, 7999], 1, &mut rng, Lanes::Store);
    }

    /// **A stored lane kept on the card below the reach answers the pool's bits** (ADR-0069 amendment of 2026-12-13):
    /// the odd blocks in the store, the first half of its slots' lanes on the card at their store ids with their host
    /// copies NaN, the rest on the host with their card copies NaN, so a lane read on the wrong side reaches a score;
    /// whole tiles, tiles cut short and lone rows a seat.
    ///
    /// **Mutation caught:** the reach not read (every stored lane over the host: NaN scores below it), the reach read
    /// as the tier's first id (the card's NaN copies past it).
    #[test]
    #[ignore = "opens card 0"]
    fn a_stored_lane_kept_on_the_card_answers_the_pools_bits() {
        let mut rng = Rng(0x5c0e_5000_0000_000b);
        check_scores(&[0, 2045, 4094, 7487], 512, &mut rng, Lanes::Cached);
        check_scores(&[0, 1998, 7000], 45, &mut rng, Lanes::Cached);
        check_scores(&[2, 3, 2047, 2048, 7999], 1, &mut rng, Lanes::Cached);
    }

    /// Runs the select over rows of the given `(nb, scores)` and compares every word with the host's.
    fn check_select(rows: &[Vec<f32>], stride: usize) {
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let t = crate::engine::target_of(&card).expect("a served card");
        let mut keep = Vec::new();
        let kernel = load_kernel(&card, qsa_index_select(t).unwrap(), &mut keep).unwrap();
        let m = rows.len();
        let select_words = stride.div_ceil(32);
        // nb = (p + 1) / 4 with p = 4 nb + row % 3; the scores past nb are garbage the kernel must not read
        let pos: Vec<u32> = rows
            .iter()
            .enumerate()
            .map(|(r, s)| (4 * s.len() + r % 3) as u32)
            .collect();
        let mut flat = vec![f32::INFINITY; m * stride];
        for (r, s) in rows.iter().enumerate() {
            flat[r * stride..r * stride + s.len()].copy_from_slice(s);
        }
        let up = |bytes: &[u8]| {
            let b = card.alloc(bytes.len().max(16)).expect("alloc");
            b.write(bytes).expect("write");
            b
        };
        let (scores, pos_buf) = (up(&bytes_f32(&flat)), up(&bytes_u32(&pos)));
        let select = card.alloc(m * select_words * 4).expect("alloc");
        select.fill(0x5a).unwrap();
        let c = select_launch_config(m as u32).unwrap();
        kernel
            .launch(
                c.grid,
                c.block,
                0,
                &[
                    Arg::Ptr(&scores),
                    Arg::Ptr(&pos_buf),
                    Arg::Ptr(&select),
                    Arg::U32(stride as u32),
                    Arg::U32(select_words as u32),
                ],
                None,
            )
            .unwrap();
        card.synchronize().unwrap();
        let words = read_u32(&select, m * select_words);
        for (r, s) in rows.iter().enumerate() {
            assert_eq!(
                &words[r * select_words..(r + 1) * select_words],
                select_reference(s, select_words).as_slice(),
                "row {r} of {} blocks",
                s.len()
            );
        }
    }

    #[test]
    #[ignore = "opens card 0"]
    fn the_selection_is_exact_from_no_block_to_two_thousand() {
        let mut rng = Rng(0x5e1e_c700_0000_0004);
        let mut nbs: Vec<usize> = (0..=2000).step_by(7).collect();
        nbs.extend([511, 512, 513, 514, 1024, 2000]);
        let rows: Vec<Vec<f32>> = nbs
            .iter()
            .map(|&nb| (0..nb).map(|_| 10.0 * rng.unit()).collect())
            .collect();
        check_select(&rows, 2048);
    }

    #[test]
    #[ignore = "opens card 0"]
    fn the_selection_is_exact_over_ties_nans_and_signed_zeros() {
        let mut rng = Rng(0x7135_0000_0000_0005);
        let palette = [
            0.0_f32,
            -0.0,
            1.0,
            1.0,
            2.0,
            0.5,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -1.0,
        ];
        let mut rows: Vec<Vec<f32>> = Vec::new();
        for nb in [0usize, 5, 512, 513, 600, 1000, 2000] {
            for width in [1usize, 2, 3, palette.len()] {
                rows.push((0..nb).map(|_| palette[rng.below(width)]).collect());
            }
        }
        // every score equal; every score NaN; one bin's worth of near-equal scores
        rows.push(vec![1.0; 2000]);
        rows.push(vec![f32::NAN; 1500]);
        rows.push(
            (0..1800)
                .map(|j| f32::from_bits(1.0f32.to_bits() + (j % 7) as u32))
                .collect(),
        );
        check_select(&rows, 2048);
    }

    /// A short row of an engine's wide selection (2,048 words, a 256K-position window): every word past its blocks is
    /// written zero (the buffer starts as `0x5a` bytes), the words up to them the host's.
    #[test]
    #[ignore = "opens card 0"]
    fn a_short_row_of_a_wide_selection_zeroes_every_word_past_its_blocks() {
        let mut rng = Rng(0x2e40_5000_0000_0007);
        let rows: Vec<Vec<f32>> = [0usize, 3, 511, 512, 600, 2000, 2047]
            .iter()
            .map(|&nb| (0..nb).map(|_| rng.unit()).collect())
            .collect();
        check_select(&rows, 65_536);
    }

    #[test]
    #[ignore = "opens card 0"]
    fn a_row_past_the_select_cache_reads_its_scores_from_the_buffer() {
        let mut rng = Rng(0xcac4_e000_0000_0006);
        let rows: Vec<Vec<f32>> = [8191usize, 8192, 8193, 9000, 12000]
            .iter()
            .map(|&nb| {
                (0..nb)
                    .map(|j| if j % 5 == 0 { 3.0 } else { rng.unit() })
                    .collect()
            })
            .collect();
        check_select(&rows, 12_032);
    }

    /// **Diagnostic**: the tile scores of one seat's pass of 2,048 rows ending at 32,768 and at 65,536 positions (the
    /// served prompt's last pass), as one launch and as 16 launches of 128 rows (the slices a scores buffer of 32 rows
    /// at a 128K reach holds; each slice here the pass's last), and the bits of a launch's first and last rows against
    /// the host's.
    #[test]
    #[ignore = "opens card 0"]
    fn the_scores_time_over_a_long_prompt() {
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let t = crate::engine::target_of(&card).expect("a served card");
        let mut keep = Vec::new();
        let kernel = load_kernel(&card, qsa_index_scores(t).unwrap(), &mut keep).unwrap();
        let mut rng = Rng(0x5c0e_5000_0000_0011);
        for (last, per) in [
            (32_768_u32, 2048_usize),
            (32_768, 128),
            (65_536, 2048),
            (65_536, 128),
        ] {
            let launches = 2048 / per;
            let first = last - per as u32;
            let max_blocks = (last as usize).div_ceil(16);
            let l = layout(&[first], per, max_blocks);
            let stride = max_blocks * 4;
            let iqr: Vec<f32> = (0..per * 512).map(|_| rng.unit()).collect();
            let keys: Vec<u16> = (0..l.pool_blocks * 512)
                .map(|_| f32_to_f16_bits(rng.unit()))
                .collect();
            let up = |bytes: &[u8]| {
                let b = card.alloc(bytes.len().max(16)).expect("alloc");
                b.write(bytes).expect("write");
                b
            };
            let (iqr_buf, keys_buf, pos_buf, table_buf) = (
                up(&bytes_f32(&iqr)),
                up(&bytes_u16(&keys)),
                up(&bytes_u32(&l.pos)),
                up(&bytes_u32(&l.table)),
            );
            let scores = card.alloc(per * stride * 4).expect("alloc");
            let most = (last as usize / 4) as u32;
            let c = scores_launch_config(1, per as u32, most).unwrap();
            let run = || {
                kernel
                    .launch(
                        c.grid,
                        c.block,
                        c.dynamic_shared_bytes,
                        &[
                            Arg::Ptr(&iqr_buf),
                            Arg::Ptr(&keys_buf),
                            Arg::Ptr(&pos_buf),
                            Arg::Ptr(&table_buf),
                            Arg::Ptr(&scores),
                            Arg::U32(per as u32),
                            Arg::U32(max_blocks as u32),
                            Arg::U32(stride as u32),
                            Arg::U64(0),
                            Arg::U32(u32::MAX),
                            Arg::U64(0),
                        ],
                        None,
                    )
                    .unwrap();
            };
            run();
            card.synchronize().unwrap();
            let start = std::time::Instant::now();
            for _ in 0..5 * launches {
                run();
            }
            card.synchronize().unwrap();
            let ms = start.elapsed().as_secs_f64() * 1e3 / 5.0;
            let device = read_f32(&scores, per * stride);
            for row in [0, per - 1] {
                let one = |v: &[u32]| v[row..=row].to_vec();
                let host = scores_reference(
                    &iqr[row * 512..(row + 1) * 512],
                    &keys,
                    &one(&l.pos),
                    &l.table[row * max_blocks..(row + 1) * max_blocks],
                    max_blocks,
                );
                same_bits_f32(
                    &device[row * stride..row * stride + host[0].len()],
                    &host[0],
                    &format!("row {row} of the pass ending at {last}"),
                );
            }
            let pairs: f64 = l.pos.iter().map(|&p| f64::from((p + 1) / 4)).sum();
            eprintln!(
                "diagnostic: the scores of 2,048 rows ending at {last} as {launches} launches of {per}: {ms:.3} ms, {:.1} G \
                 multiply-adds a second",
                pairs * launches as f64 * 512.0 / ms / 1e6
            );
        }
    }
}
