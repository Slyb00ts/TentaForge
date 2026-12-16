// =============================================================================
// File: stream_routed.rs
// Description: The routed feed-forward of a class-5 (`qwen4exp`) model on sm_86, sm_89 and sm_121a (TF-P02-140,
//              slice F1a): `stream_route_logits` (the router's f32 product, tiled) and `stream_route_rule` (the router
//              rule a row), `stream_group` (the pass's
//              counting sort into the slot order and the work list), the grouped Q4_K products over a stack of
//              experts (gate and up as one launch of two halves, then down), and `stream_combine` (a row's routed
//              sum in the schedule's order, then the sigmoid-gated shared expert). Every order is
//              `tenta_schedule::routed`'s; the products are `kquant_gemm`'s Q4_K definition, a row's own bits.
// Example: let k = stream_route_logits(Target::Sm89, 256)?; let c = route_logits_launch_config(rows, 2048, 256)?;
// =============================================================================

//! **The device half of `tenta_schedule::routed`** (ADR-0068 amendment of 2026-12-08, decisions 3, 5(a) and 6;
//! `evidence/TF-P02-140/nvidia-stream-engine-design-20261208.md`, "The routed feed-forward (F1)"). A pass of `m` rows:
//!
//! 1. [`stream_route_logits`], a block a tile of 8 rows by 32 columns: the router's logits (`router` `[experts][hidden]`
//!    f32, ggml's `ffn_gate_inp`), each `sum_j f32(w[e][j] * x[j])` in ascending `j` from `+0` by one thread's own
//!    chain, and the shared expert's gate logit (`[hidden]` f32) the same as one more column, into `logits[row][e]`
//!    and `gate_logits[row]`; then [`stream_route_rule`], a block a row, the router rule of
//!    `tenta_schedule::routed::route_row` bit for bit: the largest logit, `e_i = f32(tenta_exp(f64(l_i - mx)))` (the
//!    graph engine's exact exponential), `Z` summed in ascending order from `+0`, `p_i = e_i / Z` (`div.rn`), the top
//!    `k` of the `p_i` by `ranks_above` (as 64-bit keys: a probability's ordered bits above the inverted index, a NaN
//!    the lowest value), the chosen sorted ascending, `Zk` their ascending sum and each weight `p_i / Zk`.
//!    It writes `ids[row][k]` and `weights[row][k]`.
//! 2. [`stream_group`], one block: a bitmap of each expert's rows (a row holds an expert at most once), the counts
//!    and the work items' counts as one exclusive scan, and each slot's position `offset[e] + |rows of e below its
//!    row|`: `tenta_schedule::routed::routed_order`'s `order`, `slot_of`, `offsets` and work list, bit for bit.
//! 3. [`stream_gate_up`]: the grouped Q4_K product of each item's expert's `[gate | up]` rows (`2 * width`, each
//!    expert's gate rows then its up rows, as a merged `ffn_gate_up_exps` stores them) against the activations of
//!    `kquant_quantize_f32` of the `m` block inputs, gathered by `order[position] / k`; `gate[position][width]` and
//!    `up[position][width]`.
//! 4. `kquant_silu_quantize_f32` of `(gate, up)` over the `k m` positions (`K = width`).
//! 5. [`stream_down`]: the grouped Q4_K product of each item's expert's down rows against the positions' own
//!    activations; `o[position][hidden]`.
//! 6. [`stream_combine`]: for each row and channel, `y = +0`, each rank's `w * o[slot_of[row k + rank]][c]` added in
//!    rank order, then `shared[row][c] * sigmoid(gate_logits[row])` (`sigmoid_mul_f32`'s instructions); nothing
//!    fused. `shared` is the shared expert's output from the `Q8_0` products.
//!
//! Each grouped output is computed by `kquant_gemm`'s chain of its own row and token, so every slot's product is
//! the ungrouped `q4k_gemm`'s bits, and a row's output is the same alone and in any batch.

use super::elementwise::{emit_exp, emit_silu_gate, exp_reference};
use super::graph_program::emit_exp_f32;
use super::kquant_gemm::{
    GROUPED_WORK_HEADER_BYTES, KQuantShapeRefusal, product_launch_config, q4k_gemm_grouped,
};
use super::stream_residual::{emit_planes_sum, emit_q8_block};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};
use tenta_schedule::routed::{RoutedOrder, RouterPick, max_work_items, route_row, router_logits};

/// The most experts [`stream_route_logits`] and [`stream_route_rule`] take (the rule a thread an expert in a block of at
/// most 1,024).
pub const ROUTE_MAX_EXPERTS: u32 = 992;
/// The most experts a row chooses.
pub const MAX_TOP_K: u32 = 32;
/// The most rows of a pass [`stream_group`] orders: a wide prompt pass's (the Stream engine's chunk run, ABI 72), the
/// pass ceiling's 128 rows of every other pass (CLAUDE.md) included.
pub const GROUP_MAX_ROWS: u32 = 2048;
/// The most experts [`stream_group`] orders: four a thread of its 256.
pub const GROUP_MAX_EXPERTS: u32 = 1024;
/// The most bitmap words [`stream_group`]'s dynamic shared memory holds (`experts x ceil(rows / 32)`): 2,048 rows of 256
/// experts, or 128 rows of 1,024.
pub const GROUP_MAX_BITMAP_WORDS: u32 = 16_384;

/// **The most slots (`rows * top_k`) one `stream_group` pass orders**: each expert's count and the running total are
/// packed in the low 16 bits of a word.
pub const GROUP_MAX_SLOTS: u32 = 0xffff;
/// Threads of [`stream_group`]'s one block and of [`stream_combine`]'s blocks.
const BLOCK: u32 = 256;
/// Static shared memory a kernel may declare.
const SHARED_LIMIT: u32 = 48 * 1024;

/// [`stream_route_rule`]'s shared memory: two rounds of warp keys (31 warps of 8 bytes, padded to 32), the warps'
/// maxima, the chosen experts and the sorted ones; then the probabilities.
const ROUTE_KEYS: u32 = 0;
const ROUTE_WARP_MAX: u32 = 512;
const ROUTE_CHOSEN: u32 = 640;
const ROUTE_SORTED: u32 = 768;
const ROUTE_FIXED: u32 = 896;

/// [`stream_group`]'s dynamic shared memory: the packed exclusive prefix an expert, the warps' totals, then the bitmap
/// of `ceil(rows / 32)` words an expert, then each expert's rows below every fourth of its words
/// ([`group_shared_bytes`]).
const GROUP_PACKED: u32 = 0;
const GROUP_TOTALS: u32 = GROUP_PACKED + GROUP_MAX_EXPERTS * 4;
const GROUP_BITMAP: u32 = GROUP_TOTALS + 32;
/// The words of the bitmap one entry of the rows below counts ahead of.
const GROUP_PREFIX_WORDS: u32 = 4;
const GROUP_MAX_SHARED: u32 = GROUP_BITMAP
    + GROUP_MAX_BITMAP_WORDS * 4
    + (GROUP_MAX_BITMAP_WORDS / GROUP_PREFIX_WORDS + GROUP_MAX_EXPERTS) * 4;
/// The most dynamic shared memory a block takes on every target this backend runs (sm_86's opt-in bound).
const DYNAMIC_SHARED_LIMIT: u32 = 99 * 1024;
const _: () = assert!(
    GROUP_MAX_SHARED <= DYNAMIC_SHARED_LIMIT
        && GROUP_BITMAP.is_multiple_of(16)
        && LOGIT_TILES[0].shared_bytes() <= SHARED_LIMIT
        && LOGIT_TILES[1].shared_bytes() <= SHARED_LIMIT
        && ROUTE_FIXED + 4 * ROUTE_MAX_EXPERTS <= SHARED_LIMIT
);

/// Why a routed launch is refused before any driver call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoutedShapeRefusal {
    NoRows,
    /// More rows than [`GROUP_MAX_ROWS`].
    TooManyRows(u32),
    /// Experts not a multiple of 32, or above the kernel's bound.
    BadExperts(u32),
    /// `top_k` zero, above [`MAX_TOP_K`] or above the experts.
    BadTopK(u32),
    /// `hidden` zero or not a multiple of the router tile's `chunk` ([`LogitTile`]).
    BadHidden(u32),
    /// A token tile of zero.
    BadTokens,
    /// The grouped product's own refusal.
    Product(KQuantShapeRefusal),
}

impl From<KQuantShapeRefusal> for RoutedShapeRefusal {
    fn from(refusal: KQuantShapeRefusal) -> Self {
        Self::Product(refusal)
    }
}

fn r32(k: &mut KernelBuilder) -> Reg {
    k.reg(RegClass::B32)
}
fn r64(k: &mut KernelBuilder) -> Reg {
    k.reg(RegClass::B64)
}
fn f32r(k: &mut KernelBuilder) -> Reg {
    k.reg(RegClass::F32)
}
fn pred(k: &mut KernelBuilder) -> Reg {
    k.reg(RegClass::Pred)
}

/// The registers [`emit_route_rule`] reads: the block's own figures, the thread's logit `acc` (expert `tid`'s where
/// `is_expert`), scratch registers, the outputs and `top_k`.
struct RuleRegs {
    experts: u32,
    tid: Reg,
    row: Reg,
    warp: Reg,
    lane: Reg,
    sbase: Reg,
    sa: Reg,
    tmp: Reg,
    a: Reg,
    acc: Reg,
    t: Reg,
    v: [Reg; 4],
    is_expert: Reg,
    gt: Reg,
    ids: Reg,
    weights: Reg,
    top_k: Reg,
}

/// **The router rule of one row** over the logits the block's threads hold (thread `e < experts` expert `e`'s in
/// `acc`), `tenta_schedule::routed::route_row` bit for bit (the module comment), into `ids[row]` and `weights[row]`;
/// it ends the kernel. The shared memory from `smem` holds [`ROUTE_FIXED`] bytes and the `experts` probabilities. Every
/// warp of the block takes part in its shuffles and barriers.
#[allow(clippy::too_many_lines)]
fn emit_route_rule(k: &mut KernelBuilder, regs: &RuleRegs) -> Result<(), EmitError> {
    let RuleRegs {
        experts,
        tid,
        row,
        warp,
        lane,
        sbase,
        sa,
        tmp,
        a,
        acc,
        t,
        ref v,
        is_expert,
        gt,
        ids,
        weights,
        top_k,
    } = *regs;
    let warps = experts / 32;
    let probabilities = ROUTE_FIXED;
    // the largest logit: a NaN is never larger, -inf where none is a number (the warps' in ascending order)
    let (mv, other, bits) = (f32r(&mut *k), f32r(&mut *k), r32(&mut *k));
    k.line(format!("mov.b32 {mv}, 0fFF800000;"));
    k.line(format!("setp.gt.and.f32 {gt}, {acc}, {mv}, {is_expert};"));
    k.line(format!("@{gt} mov.f32 {mv}, {acc};"));
    for offset in [16, 8, 4, 2, 1] {
        k.line(format!("mov.b32 {bits}, {mv};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {other}, {bits};"));
        k.line(format!("setp.gt.f32 {gt}, {other}, {mv};"));
        k.line(format!("@{gt} mov.f32 {mv}, {other};"));
    }
    let (lead, lead_expert) = (pred(&mut *k), pred(&mut *k));
    k.line(format!("setp.eq.u32 {lead}, {lane}, 0;"));
    k.line(format!(
        "setp.lt.and.u32 {lead_expert}, {warp}, {warps}, {lead};"
    ));
    k.line(format!("mad.lo.u32 {sa}, {warp}, 4, {sbase};"));
    k.line(format!(
        "@{lead_expert} st.shared.f32 [{sa}+{ROUTE_WARP_MAX}], {mv};"
    ));
    k.line("bar.sync 0;");
    let top = f32r(&mut *k);
    k.line(format!("mov.b32 {top}, 0fFF800000;"));
    for w in 0..warps {
        k.line(format!(
            "ld.shared.f32 {other}, [{sbase}+{}];",
            ROUTE_WARP_MAX + 4 * w
        ));
        k.line(format!("setp.gt.f32 {gt}, {other}, {top};"));
        k.line(format!("@{gt} mov.f32 {top}, {other};"));
    }
    // the exponentials, their sum in ascending order from +0, the probabilities
    let (d, e) = (f32r(&mut *k), f32r(&mut *k));
    k.line(format!("sub.rn.f32 {d}, {acc}, {top};"));
    emit_exp_f32(k, d, e, "R")?;
    k.line(format!("mad.lo.u32 {sa}, {tid}, 4, {sbase};"));
    k.line(format!(
        "@{is_expert} st.shared.f32 [{sa}+{probabilities}], {e};"
    ));
    k.line("bar.sync 0;");
    let z = f32r(&mut *k);
    k.line(format!("mov.b32 {z}, 0f00000000;"));
    for j in (0..experts).step_by(4) {
        k.line(format!(
            "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{sbase}+{}];",
            v[0],
            v[1],
            v[2],
            v[3],
            probabilities + 4 * j
        ));
        for value in v {
            k.line(format!("add.rn.f32 {z}, {z}, {value};"));
        }
    }
    let p = f32r(&mut *k);
    k.line(format!("div.rn.f32 {p}, {e}, {z};"));
    k.line("bar.sync 0;");
    k.line(format!(
        "@{is_expert} st.shared.f32 [{sa}+{probabilities}], {p};"
    ));
    // the key: a NaN the lowest value, a number its ordered bits (a zero as +0), above the inverted index
    let (ord, lo, key, nan, negative) = (
        r32(&mut *k),
        r32(&mut *k),
        r64(&mut *k),
        pred(&mut *k),
        pred(&mut *k),
    );
    k.line(format!("add.rn.f32 {t}, {p}, 0f00000000;"));
    k.line(format!("mov.b32 {ord}, {t};"));
    k.line(format!("setp.lt.s32 {negative}, {ord}, 0;"));
    k.line(format!("not.b32 {tmp}, {ord};"));
    k.line(format!("or.b32 {ord}, {ord}, 0x80000000;"));
    k.line(format!("selp.b32 {ord}, {tmp}, {ord}, {negative};"));
    k.line(format!("testp.notanumber.f32 {nan}, {p};"));
    k.line(format!("selp.b32 {ord}, 0, {ord}, {nan};"));
    k.line(format!("not.b32 {lo}, {tid};"));
    k.line(format!("mov.b64 {key}, {{{lo}, {ord}}};"));
    k.line(format!("selp.b64 {key}, {key}, 0, {is_expert};"));
    // top_k rounds: the warps' largest keys, the block's, the winner's key cleared
    let (round, best, held, ob, hi_bits, lo_bits) = (
        r32(&mut *k),
        r64(&mut *k),
        r64(&mut *k),
        r64(&mut *k),
        r32(&mut *k),
        r32(&mut *k),
    );
    let (winner, mine, first_thread) = (r32(&mut *k), pred(&mut *k), pred(&mut *k));
    k.line(format!("setp.eq.u32 {first_thread}, {tid}, 0;"));
    k.line(format!("mov.u32 {round}, 0;"));
    k.label("PICK")?;
    k.line(format!("mov.b64 {held}, {key};"));
    for offset in [16, 8, 4, 2, 1] {
        k.line(format!("mov.b64 {{{lo_bits}, {hi_bits}}}, {held};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {lo_bits}, {lo_bits}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!(
            "shfl.sync.bfly.b32 {hi_bits}, {hi_bits}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b64 {ob}, {{{lo_bits}, {hi_bits}}};"));
        k.line(format!("max.u64 {held}, {held}, {ob};"));
    }
    // round r writes buffer r % 2, so the next round's writes cannot meet this round's reads
    let buffer = r32(&mut *k);
    k.line(format!("and.b32 {buffer}, {round}, 1;"));
    k.line(format!("mad.lo.u32 {buffer}, {buffer}, 256, {sbase};"));
    k.line(format!("mad.lo.u32 {sa}, {warp}, 8, {buffer};"));
    k.line(format!(
        "@{lead_expert} st.shared.u64 [{sa}+{ROUTE_KEYS}], {held};"
    ));
    k.line("bar.sync 0;");
    k.line(format!("mov.b64 {best}, 0;"));
    for w in 0..warps {
        k.line(format!(
            "ld.shared.u64 {ob}, [{buffer}+{}];",
            ROUTE_KEYS + 8 * w
        ));
        k.line(format!("max.u64 {best}, {best}, {ob};"));
    }
    k.line(format!("mov.b64 {{{lo_bits}, {hi_bits}}}, {best};"));
    k.line(format!("not.b32 {winner}, {lo_bits};"));
    k.line(format!("setp.eq.u32 {mine}, {winner}, {tid};"));
    k.line(format!("@{mine} mov.b64 {key}, 0;"));
    k.line(format!("mad.lo.u32 {sa}, {round}, 4, {sbase};"));
    k.line(format!(
        "@{first_thread} st.shared.u32 [{sa}+{ROUTE_CHOSEN}], {winner};"
    ));
    k.line(format!("add.u32 {round}, {round}, 1;"));
    k.line(format!("setp.lt.u32 {gt}, {round}, {top_k};"));
    k.line(format!("@{gt} bra PICK;"));
    k.line("bar.sync 0;");
    // thread t < top_k: the rank of chosen[t] among the chosen by index, its place in the sorted list
    let (pick, j, c, cj, rank) = (
        pred(&mut *k),
        r32(&mut *k),
        r32(&mut *k),
        r32(&mut *k),
        r32(&mut *k),
    );
    k.line(format!("setp.lt.u32 {pick}, {tid}, {top_k};"));
    k.line(format!("@!{pick} bra SORTED;"));
    k.line(format!("mad.lo.u32 {sa}, {tid}, 4, {sbase};"));
    k.line(format!("ld.shared.u32 {c}, [{sa}+{ROUTE_CHOSEN}];"));
    k.line(format!("mov.u32 {rank}, 0;"));
    k.line(format!("mov.u32 {j}, 0;"));
    k.label("RANK")?;
    k.line(format!("mad.lo.u32 {sa}, {j}, 4, {sbase};"));
    k.line(format!("ld.shared.u32 {cj}, [{sa}+{ROUTE_CHOSEN}];"));
    k.line(format!("setp.lt.u32 {gt}, {cj}, {c};"));
    k.line(format!("@{gt} add.u32 {rank}, {rank}, 1;"));
    k.line(format!("add.u32 {j}, {j}, 1;"));
    k.line(format!("setp.lt.u32 {gt}, {j}, {top_k};"));
    k.line(format!("@{gt} bra RANK;"));
    k.line(format!("mad.lo.u32 {sa}, {rank}, 4, {sbase};"));
    k.line(format!("st.shared.u32 [{sa}+{ROUTE_SORTED}], {c};"));
    k.label("SORTED")?;
    k.line("bar.sync 0;");
    k.line(format!("@!{pick} bra ROUTED;"));
    // Zk: the chosen probabilities in ascending expert order from +0; each weight p / Zk
    let (zk, pj) = (f32r(&mut *k), f32r(&mut *k));
    k.line(format!("mov.b32 {zk}, 0f00000000;"));
    k.line(format!("mov.u32 {j}, 0;"));
    k.label("RENORM")?;
    k.line(format!("mad.lo.u32 {sa}, {j}, 4, {sbase};"));
    k.line(format!("ld.shared.u32 {cj}, [{sa}+{ROUTE_SORTED}];"));
    k.line(format!("mad.lo.u32 {sa}, {cj}, 4, {sbase};"));
    k.line(format!("ld.shared.f32 {pj}, [{sa}+{probabilities}];"));
    k.line(format!("add.rn.f32 {zk}, {zk}, {pj};"));
    k.line(format!("add.u32 {j}, {j}, 1;"));
    k.line(format!("setp.lt.u32 {gt}, {j}, {top_k};"));
    k.line(format!("@{gt} bra RENORM;"));
    k.line(format!("mad.lo.u32 {sa}, {tid}, 4, {sbase};"));
    k.line(format!("ld.shared.u32 {c}, [{sa}+{ROUTE_SORTED}];"));
    k.line(format!("mad.lo.u32 {sa}, {c}, 4, {sbase};"));
    k.line(format!("ld.shared.f32 {pj}, [{sa}+{probabilities}];"));
    k.line(format!("div.rn.f32 {pj}, {pj}, {zk};"));
    k.line(format!("mad.lo.u32 {tmp}, {row}, {top_k}, {tid};"));
    k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {ids};"));
    k.line(format!("st.global.u32 [{a}], {c};"));
    k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {weights};"));
    k.line(format!("st.global.f32 [{a}], {pj};"));
    k.label("ROUTED")?;
    k.line("ret;");
    Ok(())
}

/// **A tile of [`stream_route_logits`]**: each thread `thread_rows` rows by `thread_columns` columns of the block's 32
/// columns, `threads` threads a block (a block's tile [`LogitTile::rows`] rows by 32 columns). Every tile computes each
/// logit by the same chain, so every tile answers the same bits; a pass takes its tile by its row count
/// ([`logit_wide`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LogitTile {
    pub(crate) thread_rows: u32,
    pub(crate) thread_columns: u32,
    pub(crate) threads: u32,
    /// The `k` of one shared-memory chunk; `hidden` a multiple of it.
    pub(crate) chunk: u32,
}

impl LogitTile {
    /// Rows of a block's tile.
    #[must_use]
    pub(crate) const fn rows(self) -> u32 {
        self.threads / (LOGIT_TILE_EXPERTS / self.thread_columns) * self.thread_rows
    }

    /// The block's static shared memory: a chunk of the tile's router rows transposed `[32 j][32 columns]`, then the
    /// rows' `x` transposed `[32 j][rows]`, so a thread reads its columns and its rows of one `j` as two vectors.
    #[must_use]
    pub(crate) const fn shared_bytes(self) -> u32 {
        self.chunk * (LOGIT_TILE_EXPERTS + self.rows()) * 4
    }
}

/// **[`stream_route_logits`]' tiles**: 16 rows by 32 columns (two warps, a thread four rows by two columns, chunks of
/// 64 `k`) and 64 rows by 32 columns (four warps, a thread four rows by four columns: sixteen chains from two shared
/// loads a `j`, chunks of 32 `k`). Measured on a 3090 (256 experts of 2,048 and the gate, logits and rule, diagnostic
/// `the_routers_time_over_a_long_prompt`): 28,888 rows in one launch 4.25 ms by the wide tile, 6.08 by the narrow one,
/// where the tile of eight rows a thread four rows of one column took 7.49; passes of 512 rows 5.44 ms by the wide
/// tile against 7.35, of 256 rows 10.00 against 8.39, of 128 rows 20.50 against 11.66 (the tile of eight rows 11.25).
/// Every candidate of four rows by one, two or four columns, 32 to 128 threads and chunks of 32 to 128 was slower at
/// its row counts.
pub(crate) const LOGIT_TILES: [LogitTile; 2] = [
    LogitTile {
        thread_rows: 4,
        thread_columns: 2,
        threads: 64,
        chunk: 64,
    },
    LogitTile {
        thread_rows: 4,
        thread_columns: 4,
        threads: 128,
        chunk: 32,
    },
];
/// The fewest rows of a pass [`LOGIT_TILES`]' wide tile computes.
pub const LOGIT_WIDE_ROWS: u32 = 512;

/// **Whether a pass of `rows` rows takes [`stream_route_logits`]' wide tile** (from [`LOGIT_WIDE_ROWS`]; the narrow one
/// below it).
#[must_use]
pub const fn logit_wide(rows: u32) -> bool {
    rows >= LOGIT_WIDE_ROWS
}

/// The tile of [`LOGIT_TILES`] `wide` names.
const fn logit_tile(wide: bool) -> LogitTile {
    LOGIT_TILES[wide as usize]
}

/// Columns (experts, the shared gate last) of a [`stream_route_logits`] block's tile.
pub const LOGIT_TILE_EXPERTS: u32 = 32;

/// Bytes of [`stream_route_logits`]' output for a pass of `rows` rows: `[rows][experts]` `f32`.
#[must_use]
pub const fn route_logits_bytes(rows: u32, experts: u32) -> u64 {
    rows as u64 * experts as u64 * 4
}

/// The launch of [`stream_route_logits`] of the wide tile or the narrow one (`wide`) for `rows` rows: grid
/// `(experts / 32 + 1, ceil(rows / tile rows), 1)` (the last column of tiles the shared gate's), block `(tile threads,
/// 1, 1)`, no dynamic shared memory.
///
/// # Errors
/// [`RoutedShapeRefusal`] naming the violated part of the kernel's contract.
pub fn route_logits_launch_config(
    rows: u32,
    hidden: u32,
    experts: u32,
    wide: bool,
) -> Result<LaunchConfig, RoutedShapeRefusal> {
    let tile = logit_tile(wide);
    if rows == 0 {
        return Err(RoutedShapeRefusal::NoRows);
    }
    if rows.div_ceil(tile.rows()) > 65_535 {
        return Err(RoutedShapeRefusal::TooManyRows(rows));
    }
    if experts == 0 || !experts.is_multiple_of(32) || experts > ROUTE_MAX_EXPERTS {
        return Err(RoutedShapeRefusal::BadExperts(experts));
    }
    if hidden == 0 || !hidden.is_multiple_of(tile.chunk) {
        return Err(RoutedShapeRefusal::BadHidden(hidden));
    }
    Ok(LaunchConfig {
        grid: [
            experts / LOGIT_TILE_EXPERTS + 1,
            rows.div_ceil(tile.rows()),
            1,
        ],
        block: [tile.threads, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The launch of [`stream_route_rule`] for `rows` rows: grid `(rows, 1, 1)`, block `(experts, 1, 1)`, no dynamic
/// shared memory.
///
/// # Errors
/// [`RoutedShapeRefusal`] naming the violated part of the kernel's contract.
pub fn route_rule_launch_config(
    rows: u32,
    experts: u32,
    top_k: u32,
) -> Result<LaunchConfig, RoutedShapeRefusal> {
    if rows == 0 {
        return Err(RoutedShapeRefusal::NoRows);
    }
    if experts == 0 || !experts.is_multiple_of(32) || experts > ROUTE_MAX_EXPERTS {
        return Err(RoutedShapeRefusal::BadExperts(experts));
    }
    if top_k == 0 || top_k > MAX_TOP_K || top_k > experts {
        return Err(RoutedShapeRefusal::BadTopK(top_k));
    }
    Ok(LaunchConfig {
        grid: [rows, 1, 1],
        block: [experts, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Builds `stream_route_logits_e{experts}_r{rows}` for `target`: **the router's logits of a pass of any number of
/// rows**, a block the wide tile or the narrow one (`wide`, [`LOGIT_TILES`]) of its rows by 32 columns (expert `e`, and column `experts` the
/// shared gate, none where `shared_gate` is null). The tile's router rows and `x` rows go through shared memory 32 `k`
/// at a time, loaded as vectors of four `k` and stored transposed (the next chunk's loads issued before the current
/// chunk's products); each logit is one thread's own chain `acc = add.rn(acc, mul.rn(w[e][j], x[j]))` from `+0` in
/// ascending `j`, so every logit is `tenta_schedule::routed::router_logits`' bits whatever the tile, the pass or its
/// row count. Parameters `x` (`[rows][hidden]` f32), `router` (`[experts][hidden]` f32), `shared_gate` (`[hidden]` f32
/// or null), `logits` (`[rows][experts]` f32, [`route_logits_bytes`]), `gate_logits` (`[rows]` f32, written only where
/// `shared_gate` is not null), words `hidden`, `rows`; every pointer 16-byte aligned. Launch
/// [`route_logits_launch_config`] of the same tile; then [`stream_route_rule`] over `logits`.
///
/// # Panics
/// For `experts` zero, not a multiple of 32 or above [`ROUTE_MAX_EXPERTS`].
///
/// # Errors
/// A builder error.
#[allow(clippy::too_many_lines)]
pub fn stream_route_logits(
    target: Target,
    experts: u32,
    wide: bool,
) -> Result<PtxKernel, EmitError> {
    let tile = logit_tile(wide);
    assert!(
        experts > 0 && experts.is_multiple_of(32) && experts <= ROUTE_MAX_EXPERTS,
        "experts a multiple of 32 up to {ROUTE_MAX_EXPERTS}"
    );
    let (threads, tile_rows, tile_cols) = (tile.threads, tile.rows(), LOGIT_TILE_EXPERTS);
    let (t_rows, t_cols, chunk) = (tile.thread_rows, tile.thread_columns, tile.chunk);
    let x_area = chunk * tile_cols * 4;
    assert!(
        tile_rows.is_power_of_two()
            && [1, 2, 4].contains(&t_cols)
            && t_rows == 4
            && chunk.is_power_of_two()
            && (tile_cols * chunk / 4).is_multiple_of(threads)
            && (tile_rows * chunk / 4).is_multiple_of(threads),
        "a tile whose loads divide among its threads"
    );
    let mut k = KernelBuilder::new(
        target,
        &format!("stream_route_logits_e{experts}_r{tile_rows}"),
    )?;
    k.exact_block([threads, 1, 1])?;
    k.shared(tile.shared_bytes(), 0);
    for name in ["x", "router", "shared_gate", "logits", "gate_logits"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["hidden", "rows"] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, router, shared_gate) = (
        k.ld_param("x")?,
        k.ld_param("router")?,
        k.ld_param("shared_gate")?,
    );
    let (logits, gate_logits) = (k.ld_param("logits")?, k.ld_param("gate_logits")?);
    let (hidden, rows) = (k.ld_param("hidden")?, k.ld_param("rows")?);
    let (tid, tc, tr, e0, r0, sbase, tmp, chunks, idx) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    let (has_gate, ok, more) = (pred(&mut k), pred(&mut k), pred(&mut k));
    let a = r64(&mut k);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {tc}, {tid}, {};", tile_cols / t_cols - 1));
    k.line(format!(
        "shr.u32 {tr}, {tid}, {};",
        (tile_cols / t_cols).trailing_zeros()
    ));
    k.line(format!("mov.u32 {e0}, %ctaid.x;"));
    k.line(format!("mul.lo.u32 {e0}, {e0}, {tile_cols};"));
    k.line(format!("mov.u32 {r0}, %ctaid.y;"));
    k.line(format!("mul.lo.u32 {r0}, {r0}, {tile_rows};"));
    k.line(format!("mov.u32 {sbase}, smem;"));
    k.line(format!("setp.ne.u64 {has_gate}, {shared_gate}, 0;"));
    let row_off = r64(&mut k);
    // The router rows a thread loads: slot s is the vector `idx = tid + threads s` of the chunk's `32 x 32`, column
    // `idx % 32` and its four `j` from `4 (idx / 32)`: a warp reads one `j` group of 32 consecutive router rows. A column
    // past the experts is the shared gate's (column `experts`) or none. Stored transposed, `[j][column]`.
    let (col, jq, ex, is_gate) = (r32(&mut k), r32(&mut k), r32(&mut k), pred(&mut k));
    let mut w_ptr = Vec::new();
    let mut w_ok = Vec::new();
    let mut w_smem = Vec::new();
    for s in 0..tile_cols * chunk / 4 / threads {
        let (ptr, valid, at) = (r64(&mut k), pred(&mut k), r32(&mut k));
        k.line(format!("add.u32 {idx}, {tid}, {};", threads * s));
        k.line(format!("and.b32 {col}, {idx}, {};", tile_cols - 1));
        k.line(format!(
            "shr.u32 {jq}, {idx}, {};",
            tile_cols.trailing_zeros()
        ));
        k.line(format!("add.u32 {ex}, {e0}, {col};"));
        k.line(format!("setp.lt.u32 {valid}, {ex}, {experts};"));
        k.line(format!(
            "setp.eq.and.u32 {is_gate}, {ex}, {experts}, {has_gate};"
        ));
        k.line(format!("mul.wide.u32 {row_off}, {ex}, {hidden};"));
        k.line(format!("shl.b64 {row_off}, {row_off}, 2;"));
        k.line(format!("add.u64 {ptr}, {router}, {row_off};"));
        k.line(format!("selp.b64 {ptr}, {shared_gate}, {ptr}, {is_gate};"));
        k.line(format!("mad.wide.u32 {ptr}, {jq}, 16, {ptr};"));
        k.line(format!("or.pred {valid}, {valid}, {is_gate};"));
        // element (4 jq + q, col) at ((4 jq + q) * 32 + col) * 4
        k.line(format!("mul.lo.u32 {at}, {jq}, {};", 16 * tile_cols));
        k.line(format!("mad.lo.u32 {at}, {col}, 4, {at};"));
        k.line(format!("add.u32 {at}, {at}, {sbase};"));
        w_ptr.push(ptr);
        w_ok.push(valid);
        w_smem.push(at);
    }
    // The x rows a thread loads: slot s is the vector `idx = tid + threads s` of the chunk's `64 x 32`, row `idx % 64`
    // and its four `j` from `4 (idx / 64)`; stored transposed, `[j][row]`.
    let (xr, xrow) = (r32(&mut k), r32(&mut k));
    let mut x_ptr = Vec::new();
    let mut x_ok = Vec::new();
    let mut x_smem = Vec::new();
    for s in 0..tile_rows * chunk / 4 / threads {
        let (ptr, valid, at) = (r64(&mut k), pred(&mut k), r32(&mut k));
        k.line(format!("add.u32 {idx}, {tid}, {};", threads * s));
        k.line(format!("and.b32 {xrow}, {idx}, {};", tile_rows - 1));
        k.line(format!(
            "shr.u32 {jq}, {idx}, {};",
            tile_rows.trailing_zeros()
        ));
        k.line(format!("add.u32 {xr}, {r0}, {xrow};"));
        k.line(format!("setp.lt.u32 {valid}, {xr}, {rows};"));
        k.line(format!("mul.wide.u32 {row_off}, {xr}, {hidden};"));
        k.line(format!("shl.b64 {row_off}, {row_off}, 2;"));
        k.line(format!("add.u64 {ptr}, {x}, {row_off};"));
        k.line(format!("mad.wide.u32 {ptr}, {jq}, 16, {ptr};"));
        k.line(format!("mul.lo.u32 {at}, {jq}, {};", 16 * tile_rows));
        k.line(format!("mad.lo.u32 {at}, {xrow}, 4, {at};"));
        k.line(format!("add.u32 {at}, {at}, {sbase};"));
        x_ptr.push(ptr);
        x_ok.push(valid);
        x_smem.push(at);
    }
    let w_vals: Vec<[Reg; 4]> = (0..w_ptr.len())
        .map(|_| [f32r(&mut k), f32r(&mut k), f32r(&mut k), f32r(&mut k)])
        .collect();
    let x_vals: Vec<[Reg; 4]> = (0..x_ptr.len())
        .map(|_| [f32r(&mut k), f32r(&mut k), f32r(&mut k), f32r(&mut k)])
        .collect();
    for reg in w_vals.iter().chain(&x_vals).flatten() {
        k.line(format!("mov.b32 {reg}, 0f00000000;"));
    }
    let issue = |k: &mut KernelBuilder| {
        for ((ptr, valid), vals) in w_ptr.iter().zip(&w_ok).zip(&w_vals) {
            k.line(format!(
                "@{valid} ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{ptr}];",
                vals[0], vals[1], vals[2], vals[3]
            ));
        }
        for ((ptr, valid), vals) in x_ptr.iter().zip(&x_ok).zip(&x_vals) {
            k.line(format!(
                "@{valid} ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{ptr}];",
                vals[0], vals[1], vals[2], vals[3]
            ));
        }
        for ptr in w_ptr.iter().chain(&x_ptr) {
            k.line(format!("add.u64 {ptr}, {ptr}, {};", 4 * chunk));
        }
    };
    // accs[i][c]: row 4 tr + i, column 4 tc + c
    let accs: Vec<Vec<Reg>> = (0..t_rows)
        .map(|_| (0..t_cols).map(|_| f32r(&mut k)).collect())
        .collect();
    for acc in accs.iter().flatten() {
        k.line(format!("mov.b32 {acc}, 0f00000000;"));
    }
    let t = f32r(&mut k);
    let wv: Vec<Reg> = (0..t_cols).map(|_| f32r(&mut k)).collect();
    let xv: Vec<Reg> = (0..t_rows).map(|_| f32r(&mut k)).collect();
    let (wbase, xbase) = (r32(&mut k), r32(&mut k));
    k.line(format!(
        "mad.lo.u32 {wbase}, {tc}, {}, {sbase};",
        4 * t_cols
    ));
    k.line(format!(
        "mad.lo.u32 {xbase}, {tr}, {}, {sbase};",
        4 * t_rows
    ));
    k.line(format!(
        "shr.u32 {chunks}, {hidden}, {};",
        chunk.trailing_zeros()
    ));
    issue(&mut k);
    k.label("CHUNK")?;
    // the chunk in registers into shared memory, transposed
    for (at, vals) in w_smem.iter().zip(&w_vals) {
        for (q, val) in vals.iter().enumerate() {
            k.line(format!(
                "st.shared.f32 [{at}+{}], {val};",
                4 * tile_cols * q as u32
            ));
        }
    }
    for (at, vals) in x_smem.iter().zip(&x_vals) {
        for (q, val) in vals.iter().enumerate() {
            k.line(format!(
                "st.shared.f32 [{at}+{}], {val};",
                x_area + 4 * tile_rows * q as u32
            ));
        }
    }
    k.line("bar.sync 0;");
    k.line(format!("sub.u32 {chunks}, {chunks}, 1;"));
    k.line(format!("setp.ne.u32 {more}, {chunks}, 0;"));
    k.line(format!("@!{more} bra LAST;"));
    issue(&mut k);
    k.label("LAST")?;
    // each logit's chain over the chunk's 32 j in ascending order, nothing fused
    let vector = |n: u32| match n {
        1 => "",
        2 => ".v2",
        _ => ".v4",
    };
    let names = |regs: &[Reg]| -> String {
        let list = regs
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        if regs.len() == 1 {
            list
        } else {
            format!("{{{list}}}")
        }
    };
    for j in 0..chunk {
        k.line(format!(
            "ld.shared{}.f32 {}, [{wbase}+{}];",
            vector(t_cols),
            names(&wv),
            4 * tile_cols * j
        ));
        k.line(format!(
            "ld.shared.v4.f32 {}, [{xbase}+{}];",
            names(&xv),
            x_area + 4 * tile_rows * j
        ));
        for (row_accs, xval) in accs.iter().zip(&xv) {
            for (acc, w) in row_accs.iter().zip(&wv) {
                k.line(format!("mul.rn.f32 {t}, {w}, {xval};"));
                k.line(format!("add.rn.f32 {acc}, {acc}, {t};"));
            }
        }
    }
    k.line("bar.sync 0;");
    k.line(format!("@{more} bra CHUNK;"));
    // the tile's logits: columns e0 + 4 tc .. of rows r0 + 4 tr + i (the four columns all experts', or the first the
    // shared gate's: the experts are a multiple of 32)
    let (row, first, is_expert, gate_col) = (r32(&mut k), r32(&mut k), pred(&mut k), pred(&mut k));
    k.line(format!("mad.lo.u32 {first}, {tc}, {t_cols}, {e0};"));
    k.line(format!("setp.lt.u32 {is_expert}, {first}, {experts};"));
    k.line(format!(
        "setp.eq.and.u32 {gate_col}, {first}, {experts}, {has_gate};"
    ));
    for (i, row_accs) in accs.iter().enumerate() {
        k.line(format!("mad.lo.u32 {row}, {tr}, {t_rows}, {r0};"));
        k.line(format!("add.u32 {row}, {row}, {i};"));
        k.line(format!("setp.lt.u32 {ok}, {row}, {rows};"));
        k.line(format!("@!{ok} bra STORED;"));
        k.line(format!("mad.lo.u32 {tmp}, {row}, {experts}, {first};"));
        k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {logits};"));
        k.line(format!(
            "@{is_expert} st.global{}.f32 [{a}], {};",
            vector(t_cols),
            names(row_accs)
        ));
        k.line(format!("mad.wide.u32 {a}, {row}, 4, {gate_logits};"));
        k.line(format!("@{gate_col} st.global.f32 [{a}], {};", row_accs[0]));
    }
    k.label("STORED")?;
    k.line("ret;");
    k.finish()
}

/// The most rows of a pass [`stream_route_logits_rows`] computes (a decode pass's).
pub const LOGIT_ROW_ROWS: u32 = 8;
/// **The `k` of a [`stream_route_logits_rows`] chunk**: 512, a lane's four router loads of 16 bytes a chunk.
pub const LOGIT_ROW_CHUNK: u32 = 512;
/// The chunks of a [`stream_route_logits_rows`] warp's ring of router loads: four, a 2,048-wide router row's 8 KB in
/// flight from the start, each chunk's chain run while the chunks behind it are still arriving.
const LOGIT_ROW_RING: u32 = 4;
/// A lane's 16-byte pieces of a router chunk.
const LOGIT_ROW_LOADS: u32 = LOGIT_ROW_CHUNK / 4 / 32;
/// The `j` of one pass of a chain's inner loop (unrolled).
const LOGIT_ROW_UNROLL: u32 = 64;
/// The groups of four `j` a [`stream_route_logits_rows`] chain reads from shared memory ahead of its additions.
const LOGIT_ROW_AHEAD: usize = 4;
/// The bytes of a router chunk in shared memory.
const LOGIT_ROW_W_BYTES: u32 = LOGIT_ROW_CHUNK * 4;
/// The pitch of an `x` row's chunk in shared memory: 16 bytes past the chunk, so the rows' lanes reading one `j` meet
/// in different banks.
const LOGIT_ROW_X_PITCH: u32 = LOGIT_ROW_CHUNK * 4 + 16;

/// The shared memory of [`stream_route_logits_rows`] for a pass of `rows` rows: the router chunk, then two buffers of
/// the rows' `x` chunks.
const fn route_rows_shared(rows: u32) -> u32 {
    LOGIT_ROW_W_BYTES + 2 * rows * LOGIT_ROW_X_PITCH
}

/// The launch of [`stream_route_logits_rows`] for a pass of `rows` rows (at most [`LOGIT_ROW_ROWS`]): grid
/// `(experts + 1, 1, 1)` (a warp a column, the last the shared gate's), block `(32, 1, 1)`, the rows' dynamic shared
/// memory.
///
/// # Errors
/// [`RoutedShapeRefusal`] naming the violated part of the kernel's contract.
pub fn route_logits_rows_launch_config(
    rows: u32,
    hidden: u32,
    experts: u32,
) -> Result<LaunchConfig, RoutedShapeRefusal> {
    if rows == 0 {
        return Err(RoutedShapeRefusal::NoRows);
    }
    if rows > LOGIT_ROW_ROWS {
        return Err(RoutedShapeRefusal::TooManyRows(rows));
    }
    if experts == 0 || !experts.is_multiple_of(32) || experts > ROUTE_MAX_EXPERTS {
        return Err(RoutedShapeRefusal::BadExperts(experts));
    }
    if hidden == 0 || !hidden.is_multiple_of(LOGIT_ROW_CHUNK) {
        return Err(RoutedShapeRefusal::BadHidden(hidden));
    }
    Ok(LaunchConfig {
        grid: [experts + 1, 1, 1],
        block: [32, 1, 1],
        dynamic_shared_bytes: route_rows_shared(rows),
    })
}

/// Builds `stream_route_logits_rows_e{experts}` for `target`: **[`stream_route_logits`] for a decode pass** of up to
/// [`LOGIT_ROW_ROWS`] rows, **a warp a column** (expert `e`, and column `experts` the shared gate, none where
/// `shared_gate` is null), lane `r` the logit of row `r`: the 257 columns of a 256-expert router are 257 warps, so a
/// decode pass reads the 2 MB router over the whole card at once. A warp's lanes load its router row
/// [`LOGIT_ROW_CHUNK`] `k` a chunk into registers, a ring of four chunks in flight, each chunk stored to shared memory
/// as its turn comes; the rows' `x` chunks are copied to shared memory (`cp.async`, two buffers) a chunk ahead. Each
/// logit is one thread's own chain `acc = add.rn(acc, mul.rn(w[e][j], x[j]))` from `+0` in ascending `j`,
/// [`stream_route_logits`]' chain, so the same bits (`tenta_schedule::routed::router_logits`') at every row count.
/// Measured on the GB10 (diagnostic, `nsys` over `tests/stream_routed.rs`' `the_decode_router_times`, one row, 256
/// experts and the gate of 2,048, median of 24,000 launches): 16.3 us a launch, against 18.0 us for the warp of four
/// columns by eight rows it replaces; 12.3 us with the router in the L2, the floor of a logit's 2,048 dependent
/// additions (llama.cpp's `mul_mat_vec_f`, 11.2 us, sums a row in a tree of its threads, another order).
/// Parameters and outputs as [`stream_route_logits`]'; launch [`route_logits_rows_launch_config`] (its dynamic shared
/// memory the rows').
///
/// # Panics
/// For `experts` zero, not a multiple of 32 or above [`ROUTE_MAX_EXPERTS`].
///
/// # Errors
/// A builder error.
#[allow(clippy::too_many_lines)]
pub fn stream_route_logits_rows(target: Target, experts: u32) -> Result<PtxKernel, EmitError> {
    assert!(
        experts > 0 && experts.is_multiple_of(32) && experts <= ROUTE_MAX_EXPERTS,
        "experts a multiple of 32 up to {ROUTE_MAX_EXPERTS}"
    );
    let mut k = KernelBuilder::new(target, &format!("stream_route_logits_rows_e{experts}"))?;
    k.exact_block([32, 1, 1])?;
    k.shared(0, route_rows_shared(LOGIT_ROW_ROWS));
    for name in ["x", "router", "shared_gate", "logits", "gate_logits"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["hidden", "rows"] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, router, shared_gate) = (
        k.ld_param("x")?,
        k.ld_param("router")?,
        k.ld_param("shared_gate")?,
    );
    let (logits, gate_logits) = (k.ld_param("logits")?, k.ld_param("gate_logits")?);
    let (hidden, rows) = (k.ld_param("hidden")?, k.ld_param("rows")?);
    let (lane, col, sbase, tmp, chunks, at, inner, sptr) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    let (xbuf, xother, xrow, buf_bytes) = (r32(&mut k), r32(&mut k), r32(&mut k), r32(&mut k));
    let (has_gate, is_gate, active, more, past) = (
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
    );
    let (wp, a, row_off) = (r64(&mut k), r64(&mut k), r64(&mut k));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {col}, %ctaid.x;"));
    k.line(format!("mov.u32 {sbase}, smem;"));
    k.line(format!("setp.ne.u64 {has_gate}, {shared_gate}, 0;"));
    k.line(format!("setp.eq.u32 {is_gate}, {col}, {experts};"));
    // the gate's column of a router with no shared gate has nothing to do
    k.line(format!("not.pred {more}, {has_gate};"));
    k.line(format!("and.pred {past}, {is_gate}, {more};"));
    k.line(format!("@{past} ret;"));
    // the column's router row; a lane's pieces of a chunk at `16 (lane + 32 s)`
    k.line(format!("min.u32 {tmp}, {col}, {};", experts - 1));
    k.line(format!("mul.wide.u32 {row_off}, {tmp}, {hidden};"));
    k.line(format!("shl.b64 {row_off}, {row_off}, 2;"));
    k.line(format!("add.u64 {wp}, {router}, {row_off};"));
    k.line(format!("selp.b64 {wp}, {shared_gate}, {wp}, {is_gate};"));
    k.line(format!("mad.wide.u32 {wp}, {lane}, 16, {wp};"));
    k.line(format!("setp.lt.u32 {active}, {lane}, {rows};"));
    k.line(format!(
        "shr.u32 {chunks}, {hidden}, {};",
        LOGIT_ROW_CHUNK.trailing_zeros()
    ));
    // the `x` buffers: `rows` chunks of pitch `LOGIT_ROW_X_PITCH` each; this lane's row in the one being read
    k.line(format!(
        "mul.lo.u32 {buf_bytes}, {rows}, {LOGIT_ROW_X_PITCH};"
    ));
    k.line(format!("add.u32 {xbuf}, {sbase}, {LOGIT_ROW_W_BYTES};"));
    k.line(format!("add.u32 {xother}, {xbuf}, {buf_bytes};"));
    k.line(format!("mul.lo.u32 {xrow}, {lane}, {LOGIT_ROW_X_PITCH};"));
    // a lane's `x` copies: of each row below `rows`, the 16-byte pieces `lane + 32 q` of the chunk (`q < 4`), from
    // `xsrc` (this lane's first piece of row 0 of the next chunk to copy) at `row * hidden * 4 + 512 q`
    let pieces_per_lane = LOGIT_ROW_CHUNK / 4 / 32;
    let (xsrc, row_bytes, src) = (r64(&mut k), r64(&mut k), r64(&mut k));
    let (lane16, row_ok) = (r32(&mut k), pred(&mut k));
    k.line(format!("mul.wide.u32 {row_bytes}, {hidden}, 4;"));
    k.line(format!("mad.wide.u32 {xsrc}, {lane}, 16, {x};"));
    k.line(format!("mul.lo.u32 {lane16}, {lane}, 16;"));
    let copy_rows = |k: &mut KernelBuilder, into: Reg| {
        k.line(format!("add.u32 {tmp}, {into}, {lane16};"));
        k.line(format!("mov.u64 {src}, {xsrc};"));
        for row in 0..LOGIT_ROW_ROWS {
            k.line(format!("setp.lt.u32 {row_ok}, {row}, {rows};"));
            for q in 0..pieces_per_lane {
                k.line(format!(
                    "@{row_ok} cp.async.cg.shared.global [{tmp}+{}], [{src}+{}], 16;",
                    row * LOGIT_ROW_X_PITCH + 512 * q,
                    512 * q
                ));
            }
            k.line(format!("add.u64 {src}, {src}, {row_bytes};"));
        }
        k.line(format!("add.u64 {xsrc}, {xsrc}, {};", 4 * LOGIT_ROW_CHUNK));
    };
    // copies the next `x` chunk into the buffer at `into`, one commit group whether or not one is left
    let copy_x = |k: &mut KernelBuilder, into: Reg, left: Reg, ok_more: Reg, tag: usize| {
        k.line(format!("setp.gt.u32 {ok_more}, {left}, 1;"));
        k.line(format!("@!{ok_more} bra.uni XNONE{tag};"));
        copy_rows(k, into);
        k.label(&format!("XNONE{tag}"))?;
        k.line("cp.async.commit_group;");
        Ok::<(), EmitError>(())
    };
    // the first `x` chunk
    copy_rows(&mut k, xbuf);
    k.line("cp.async.commit_group;");
    // the ring: chunk `c`'s router pieces in `ring[c % LOGIT_ROW_RING]`
    let ring: Vec<Vec<[Reg; 4]>> = (0..LOGIT_ROW_RING)
        .map(|_| {
            (0..LOGIT_ROW_LOADS)
                .map(|_| [f32r(&mut k), f32r(&mut k), f32r(&mut k), f32r(&mut k)])
                .collect()
        })
        .collect();
    let chunk_bytes = 4 * LOGIT_ROW_CHUNK;
    // loads the chunk `ahead` chunks past the pointer into `slot`, where it is a chunk of the row
    let load = |k: &mut KernelBuilder, slot: &[[Reg; 4]], ahead: u32, ok: Reg| {
        k.line(format!("setp.gt.u32 {ok}, {chunks}, {ahead};"));
        for (s, v) in slot.iter().enumerate() {
            k.line(format!(
                "@{ok} ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{wp}+{}];",
                v[0],
                v[1],
                v[2],
                v[3],
                ahead * chunk_bytes + 512 * s as u32
            ));
        }
    };
    for (d, slot) in ring.iter().enumerate() {
        load(&mut k, slot, d as u32, more);
    }
    let (acc, t) = (f32r(&mut k), f32r(&mut k));
    let operands: Vec<([Reg; 4], [Reg; 4])> = (0..LOGIT_ROW_AHEAD)
        .map(|_| {
            (
                [f32r(&mut k), f32r(&mut k), f32r(&mut k), f32r(&mut k)],
                [f32r(&mut k), f32r(&mut k), f32r(&mut k), f32r(&mut k)],
            )
        })
        .collect();
    let xptr = r32(&mut k);
    k.line(format!("mov.b32 {acc}, 0f00000000;"));
    k.line(format!("mad.lo.u32 {at}, {lane}, 16, {sbase};"));
    k.label("RING")?;
    for (d, slot) in ring.iter().enumerate() {
        k.line(format!("setp.eq.u32 {past}, {chunks}, 0;"));
        k.line(format!("@{past} bra DONE;"));
        // every lane's chain has read the chunk before: its router chunk and its `x` buffer may be written
        k.line("bar.warp.sync 0xffffffff;");
        for (s, v) in slot.iter().enumerate() {
            k.line(format!(
                "st.shared.v4.f32 [{at}+{}], {{{}, {}, {}, {}}};",
                512 * s,
                v[0],
                v[1],
                v[2],
                v[3]
            ));
        }
        copy_x(&mut k, xother, chunks, more, d)?;
        load(&mut k, slot, LOGIT_ROW_RING, more);
        k.line(format!("add.u64 {wp}, {wp}, {chunk_bytes};"));
        // this chunk's `x` (every group but the next chunk's landed), seen by every lane
        k.line("cp.async.wait_group 1;");
        k.line("bar.warp.sync 0xffffffff;");
        // the logit's chain over the chunk's j in ascending order, nothing fused
        k.line(format!("@!{active} bra SKIP{d};"));
        k.line(format!("mov.u32 {sptr}, {sbase};"));
        k.line(format!("add.u32 {xptr}, {xbuf}, {xrow};"));
        k.line(format!(
            "mov.u32 {inner}, {};",
            LOGIT_ROW_CHUNK / LOGIT_ROW_UNROLL
        ));
        k.label(&format!("INNER{d}"))?;
        // the shared reads four groups of four `j` ahead of the chain
        let groups = (LOGIT_ROW_UNROLL / 4) as usize;
        let read = |k: &mut KernelBuilder, g: usize| {
            let (w, xx) = &operands[g % LOGIT_ROW_AHEAD];
            k.line(format!(
                "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{sptr}+{}];",
                w[0],
                w[1],
                w[2],
                w[3],
                16 * g
            ));
            k.line(format!(
                "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{xptr}+{}];",
                xx[0],
                xx[1],
                xx[2],
                xx[3],
                16 * g
            ));
        };
        for g in 0..LOGIT_ROW_AHEAD {
            read(&mut k, g);
        }
        for g in 0..groups {
            let (w, xx) = &operands[g % LOGIT_ROW_AHEAD];
            for q in 0..4 {
                k.line(format!("mul.rn.f32 {t}, {}, {};", w[q], xx[q]));
                k.line(format!("add.rn.f32 {acc}, {acc}, {t};"));
            }
            if g + LOGIT_ROW_AHEAD < groups {
                read(&mut k, g + LOGIT_ROW_AHEAD);
            }
        }
        k.line(format!("add.u32 {sptr}, {sptr}, {};", 4 * LOGIT_ROW_UNROLL));
        k.line(format!("add.u32 {xptr}, {xptr}, {};", 4 * LOGIT_ROW_UNROLL));
        k.line(format!("sub.u32 {inner}, {inner}, 1;"));
        k.line(format!("setp.ne.u32 {more}, {inner}, 0;"));
        k.line(format!("@{more} bra INNER{d};"));
        k.label(&format!("SKIP{d}"))?;
        // the buffers swap
        k.line(format!("mov.u32 {tmp}, {xbuf};"));
        k.line(format!("mov.u32 {xbuf}, {xother};"));
        k.line(format!("mov.u32 {xother}, {tmp};"));
        k.line(format!("sub.u32 {chunks}, {chunks}, 1;"));
    }
    k.line("bra.uni RING;");
    k.label("DONE")?;
    k.line("cp.async.wait_all;");
    k.line(format!("@!{active} bra STORED;"));
    k.line(format!("setp.lt.u32 {more}, {col}, {experts};"));
    k.line(format!("mad.lo.u32 {tmp}, {lane}, {experts}, {col};"));
    k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {logits};"));
    k.line(format!("@{more} st.global.f32 [{a}], {acc};"));
    k.line(format!("mad.wide.u32 {a}, {lane}, 4, {gate_logits};"));
    k.line(format!("@{is_gate} st.global.f32 [{a}], {acc};"));
    k.label("STORED")?;
    k.line("ret;");
    k.finish()
}

/// Builds `stream_route_rule_e{experts}` for `target`: **the router rule of a pass's rows over their logits**, a
/// block a row, thread `e` expert `e`'s logit read from `logits[row][e]` ([`stream_route_logits`]' output), then the
/// router rule of the module comment (`tenta_schedule::routed::route_row` bit for bit). Parameters
/// `logits` (`[rows][experts]` f32), `ids` (`[rows][top_k]` u32, ascending), `weights` (`[rows][top_k]` f32), word
/// `top_k`; launch [`route_rule_launch_config`].
///
/// # Panics
/// For `experts` zero, not a multiple of 32 or above [`ROUTE_MAX_EXPERTS`].
///
/// # Errors
/// A builder error.
pub fn stream_route_rule(target: Target, experts: u32) -> Result<PtxKernel, EmitError> {
    assert!(
        experts > 0 && experts.is_multiple_of(32) && experts <= ROUTE_MAX_EXPERTS,
        "experts a multiple of 32 up to {ROUTE_MAX_EXPERTS}"
    );
    let mut k = KernelBuilder::new(target, &format!("stream_route_rule_e{experts}"))?;
    k.exact_block([experts, 1, 1])?;
    k.shared(ROUTE_FIXED + 4 * experts, 0);
    for name in ["logits", "ids", "weights"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("top_k", ArgKind::U32)?;
    let (logits, ids, weights) = (
        k.ld_param("logits")?,
        k.ld_param("ids")?,
        k.ld_param("weights")?,
    );
    let top_k = k.ld_param("top_k")?;
    let (tid, row, warp, lane, sbase, sa, tmp) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    let a = r64(&mut k);
    let (is_expert, gt) = (pred(&mut k), pred(&mut k));
    let (acc, t) = (f32r(&mut k), f32r(&mut k));
    let v = [f32r(&mut k), f32r(&mut k), f32r(&mut k), f32r(&mut k)];
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("mov.u32 {sbase}, smem;"));
    k.line(format!("setp.lt.u32 {is_expert}, {tid}, {experts};"));
    k.line(format!("mad.lo.u32 {tmp}, {row}, {experts}, {tid};"));
    k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {logits};"));
    k.line(format!("ld.global.f32 {acc}, [{a}];"));
    emit_route_rule(
        &mut k,
        &RuleRegs {
            experts,
            tid,
            row,
            warp,
            lane,
            sbase,
            sa,
            tmp,
            a,
            acc,
            t,
            v,
            is_expert,
            gt,
            ids,
            weights,
            top_k,
        },
    )?;
    k.finish()
}

/// **The dynamic shared memory [`stream_group`] takes for `rows` rows over `experts` experts**: the packed prefixes and
/// the warps' totals ([`GROUP_BITMAP`] bytes), then a bitmap of `ceil(rows / 32)` words an expert, then an expert's rows
/// below each fourth word of its bitmap.
#[must_use]
pub const fn group_shared_bytes(rows: u32, experts: u32) -> u32 {
    let words = rows.div_ceil(32);
    GROUP_BITMAP + experts * words * 4 + experts * words.div_ceil(GROUP_PREFIX_WORDS) * 4
}

/// The launch of [`stream_group`] for a pass of `rows` rows: one block of 256 threads, [`group_shared_bytes`] of dynamic
/// shared memory.
///
/// # Errors
/// [`RoutedShapeRefusal`] naming the violated part of the kernel's contract.
pub fn group_launch_config(
    rows: u32,
    experts: u32,
    top_k: u32,
    tokens: u32,
) -> Result<LaunchConfig, RoutedShapeRefusal> {
    if rows == 0 {
        return Err(RoutedShapeRefusal::NoRows);
    }
    if rows > GROUP_MAX_ROWS {
        return Err(RoutedShapeRefusal::TooManyRows(rows));
    }
    if experts == 0 || experts > GROUP_MAX_EXPERTS {
        return Err(RoutedShapeRefusal::BadExperts(experts));
    }
    if experts * rows.div_ceil(32) > GROUP_MAX_BITMAP_WORDS {
        return Err(RoutedShapeRefusal::TooManyRows(rows));
    }
    if top_k == 0 || top_k > MAX_TOP_K || top_k > experts {
        return Err(RoutedShapeRefusal::BadTopK(top_k));
    }
    if rows * top_k > GROUP_MAX_SLOTS {
        return Err(RoutedShapeRefusal::TooManyRows(rows));
    }
    if tokens == 0 {
        return Err(RoutedShapeRefusal::BadTokens);
    }
    Ok(LaunchConfig {
        grid: [1, 1, 1],
        block: [BLOCK, 1, 1],
        dynamic_shared_bytes: group_shared_bytes(rows, experts),
    })
}

/// Builds `stream_group` for `target`: one block orders a pass's slots as `tenta_schedule::routed::routed_order`
/// does, bit for bit (the module comment). Parameters `ids` (`[rows][top_k]` u32, each row's experts strictly
/// ascending, as [`stream_route_rule`] writes them), `order` and `slot_of` (`[rows * top_k]` u32), `offsets`
/// (`[experts + 1]` u32), `work` (the work list, [`work_list_bytes`] bytes, `work` 16-byte aligned), words `rows`,
/// `top_k`, `experts`, `tokens` (the grouped product's token tile, `8 * groups`) and `first`: each id is read as
/// `id - first` (wrapping), so a tensor group's rank orders its own experts `[first, first + experts)` alone (design A,
/// whole experts a rank; zero on one card). An id outside them is left out, its `slot_of` written `0xffffffff`, which
/// [`stream_combine`] skips. The bitmap holds `ceil(rows / 32)` words an expert in dynamic shared memory, so one
/// kernel orders a decode pass of one row and a wide prompt pass of [`GROUP_MAX_ROWS`]; launch [`group_launch_config`].
///
/// # Errors
/// A builder error.
#[allow(clippy::too_many_lines)]
pub fn stream_group(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "stream_group")?;
    k.exact_block([BLOCK, 1, 1])?;
    k.shared(0, GROUP_MAX_SHARED);
    for name in ["ids", "order", "slot_of", "offsets", "work"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["rows", "top_k", "experts", "tokens", "first"] {
        k.param(name, ArgKind::U32)?;
    }
    let (ids, order, slot_of) = (
        k.ld_param("ids")?,
        k.ld_param("order")?,
        k.ld_param("slot_of")?,
    );
    let (offsets, work) = (k.ld_param("offsets")?, k.ld_param("work")?);
    let (rows, top_k, experts, tokens) = (
        k.ld_param("rows")?,
        k.ld_param("top_k")?,
        k.ld_param("experts")?,
        k.ld_param("tokens")?,
    );
    let first_expert = k.ld_param("first")?;
    let (tid, warp, lane, sbase, slots, s, e, row, sa, tmp, bit) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    // the bitmap's words an expert, and its base (past the packed prefixes and the totals); the rows below every fourth
    // word of an expert's bitmap past it (`groups` entries an expert)
    let (words, bitmap, below, groups) = (r32(&mut k), r32(&mut k), r32(&mut k), r32(&mut k));
    let a = r64(&mut k);
    let (done, inside, ok) = (pred(&mut k), pred(&mut k), pred(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("mov.u32 {sbase}, smem;"));
    k.line(format!("add.u32 {bitmap}, {sbase}, {GROUP_BITMAP};"));
    k.line(format!("mul.lo.u32 {slots}, {rows}, {top_k};"));
    k.line(format!("add.u32 {words}, {rows}, 31;"));
    k.line(format!("shr.u32 {words}, {words}, 5;"));
    k.line(format!(
        "add.u32 {groups}, {words}, {};",
        GROUP_PREFIX_WORDS - 1
    ));
    k.line(format!(
        "shr.u32 {groups}, {groups}, {};",
        GROUP_PREFIX_WORDS.trailing_zeros()
    ));
    k.line(format!("mul.lo.u32 {below}, {experts}, {words};"));
    k.line(format!("mad.lo.u32 {below}, {below}, 4, {bitmap};"));
    // the bitmap cleared: `words` words an expert
    k.line(format!("mov.u32 {s}, {tid};"));
    k.line(format!("mul.lo.u32 {tmp}, {experts}, {words};"));
    k.label("CLEAR")?;
    k.line(format!("setp.ge.u32 {done}, {s}, {tmp};"));
    k.line(format!("@{done} bra CLEARED;"));
    k.line(format!("mad.lo.u32 {sa}, {s}, 4, {bitmap};"));
    k.line(format!("st.shared.u32 [{sa}], 0;"));
    k.line(format!("add.u32 {s}, {s}, {BLOCK};"));
    k.line("bra CLEAR;");
    k.label("CLEARED")?;
    k.line("bar.sync 0;");
    // each slot marks its row in its expert's bitmap
    k.line(format!("mov.u32 {s}, {tid};"));
    k.label("MARK")?;
    k.line(format!("setp.ge.u32 {done}, {s}, {slots};"));
    k.line(format!("@{done} bra MARKED;"));
    k.line(format!("mad.wide.u32 {a}, {s}, 4, {ids};"));
    k.line(format!("ld.global.u32 {e}, [{a}];"));
    k.line(format!("sub.u32 {e}, {e}, {first_expert};"));
    k.line(format!("setp.lt.u32 {inside}, {e}, {experts};"));
    k.line(format!("div.u32 {row}, {s}, {top_k};"));
    k.line(format!("shr.u32 {tmp}, {row}, 5;"));
    k.line(format!("mad.lo.u32 {tmp}, {e}, {words}, {tmp};"));
    k.line(format!("mad.lo.u32 {sa}, {tmp}, 4, {bitmap};"));
    k.line(format!("and.b32 {tmp}, {row}, 31;"));
    k.line(format!("shl.b32 {bit}, 1, {tmp};"));
    k.line(format!(
        "@{inside} atom.shared.or.b32 {tmp}, [{sa}], {bit};"
    ));
    k.line(format!("add.u32 {s}, {s}, {BLOCK};"));
    k.line("bra MARK;");
    k.label("MARKED")?;
    k.line("bar.sync 0;");
    // thread t's experts 4t .. 4t + 3: each one's count and items, packed `count | items << 16`
    let packed: Vec<Reg> = (0..4).map(|_| r32(&mut k)).collect();
    let (total, count, items, w, word, prefix_at) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    k.line(format!("mov.u32 {total}, 0;"));
    for (q, value) in packed.iter().enumerate() {
        k.line(format!("mad.lo.u32 {e}, {tid}, 4, {q};"));
        k.line(format!("setp.lt.u32 {inside}, {e}, {experts};"));
        k.line(format!("mov.u32 {count}, 0;"));
        k.line(format!("@!{inside} bra COUNTED{q};"));
        k.line(format!("mul.lo.u32 {tmp}, {e}, {words};"));
        k.line(format!("mad.lo.u32 {sa}, {tmp}, 4, {bitmap};"));
        k.line(format!("mov.u32 {w}, 0;"));
        k.line(format!("mad.lo.u32 {prefix_at}, {e}, {groups}, 0;"));
        k.line(format!("mad.lo.u32 {prefix_at}, {prefix_at}, 4, {below};"));
        k.label(&format!("COUNT{q}"))?;
        k.line(format!("setp.ge.u32 {done}, {w}, {words};"));
        k.line(format!("@{done} bra COUNTED{q};"));
        // every fourth word: the expert's rows below it
        k.line(format!("and.b32 {tmp}, {w}, {};", GROUP_PREFIX_WORDS - 1));
        k.line(format!("setp.eq.u32 {ok}, {tmp}, 0;"));
        k.line(format!("@{ok} st.shared.u32 [{prefix_at}], {count};"));
        k.line(format!("@{ok} add.u32 {prefix_at}, {prefix_at}, 4;"));
        k.line(format!("ld.shared.u32 {word}, [{sa}];"));
        k.line(format!("popc.b32 {tmp}, {word};"));
        k.line(format!("add.u32 {count}, {count}, {tmp};"));
        k.line(format!("add.u32 {sa}, {sa}, 4;"));
        k.line(format!("add.u32 {w}, {w}, 1;"));
        k.line(format!("bra COUNT{q};"));
        k.label(&format!("COUNTED{q}"))?;
        k.line(format!("add.u32 {items}, {count}, {tokens};"));
        k.line(format!("sub.u32 {items}, {items}, 1;"));
        k.line(format!("div.u32 {items}, {items}, {tokens};"));
        k.line(format!("shl.b32 {items}, {items}, 16;"));
        k.line(format!("or.b32 {value}, {count}, {items};"));
        k.line(format!("add.u32 {total}, {total}, {value};"));
    }
    // the block's exclusive scan of the packed totals: a warp's inclusive scan, then the warps before
    let (inclusive, up) = (r32(&mut k), r32(&mut k));
    k.line(format!("mov.u32 {inclusive}, {total};"));
    for distance in [1, 2, 4, 8, 16] {
        k.line(format!(
            "shfl.sync.up.b32 {up}, {inclusive}, {distance}, 0, 0xffffffff;"
        ));
        k.line(format!("setp.ge.u32 {ok}, {lane}, {distance};"));
        k.line(format!("@{ok} add.u32 {inclusive}, {inclusive}, {up};"));
    }
    k.line(format!("setp.eq.u32 {ok}, {lane}, 31;"));
    k.line(format!("mad.lo.u32 {sa}, {warp}, 4, {sbase};"));
    k.line(format!(
        "@{ok} st.shared.u32 [{sa}+{GROUP_TOTALS}], {inclusive};"
    ));
    k.line("bar.sync 0;");
    let (running, grand, before) = (r32(&mut k), r32(&mut k), pred(&mut k));
    k.line(format!("mov.u32 {running}, 0;"));
    k.line(format!("mov.u32 {grand}, 0;"));
    for w in 0..BLOCK / 32 {
        k.line(format!(
            "ld.shared.u32 {up}, [{sbase}+{}];",
            GROUP_TOTALS + 4 * w
        ));
        k.line(format!("setp.lt.u32 {before}, {w}, {warp};"));
        k.line(format!("@{before} add.u32 {running}, {running}, {up};"));
        k.line(format!("add.u32 {grand}, {grand}, {up};"));
    }
    k.line(format!("add.u32 {running}, {running}, {inclusive};"));
    k.line(format!("sub.u32 {running}, {running}, {total};"));
    // each expert's prefix: shared memory, `offsets`, and its items of the work list
    let (first, left, item, slot_count, zero) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    let more = pred(&mut k);
    k.line(format!("mov.u32 {zero}, 0;"));
    for (q, value) in packed.iter().enumerate() {
        k.line(format!("mad.lo.u32 {e}, {tid}, 4, {q};"));
        k.line(format!("setp.lt.u32 {inside}, {e}, {experts};"));
        k.line(format!("mad.lo.u32 {sa}, {e}, 4, {sbase};"));
        k.line(format!(
            "@{inside} st.shared.u32 [{sa}+{GROUP_PACKED}], {running};"
        ));
        k.line(format!("and.b32 {first}, {running}, 0xffff;"));
        k.line(format!("mad.wide.u32 {a}, {e}, 4, {offsets};"));
        k.line(format!("@{inside} st.global.u32 [{a}], {first};"));
        // the expert's items: (e, first + i tokens, min(tokens, count - i tokens)), from item `running >> 16`
        k.line(format!("and.b32 {left}, {value}, 0xffff;"));
        k.line(format!("shr.u32 {item}, {running}, 16;"));
        k.label(&format!("ITEMS{q}"))?;
        k.line(format!("setp.ne.u32 {more}, {left}, 0;"));
        k.line(format!("@!{more} bra ITEMSDONE{q};"));
        k.line(format!("min.u32 {slot_count}, {left}, {tokens};"));
        k.line(format!("mad.wide.u32 {a}, {item}, 16, {work};"));
        k.line(format!(
            "st.global.v4.u32 [{a}+{GROUPED_WORK_HEADER_BYTES}], {{{e}, {first}, {slot_count}, {zero}}};"
        ));
        k.line(format!("add.u32 {first}, {first}, {slot_count};"));
        k.line(format!("sub.u32 {left}, {left}, {slot_count};"));
        k.line(format!("add.u32 {item}, {item}, 1;"));
        k.line(format!("bra ITEMS{q};"));
        k.label(&format!("ITEMSDONE{q}"))?;
        k.line(format!("add.u32 {running}, {running}, {value};"));
    }
    // thread 0: the last offset and the list's header
    k.line(format!("setp.eq.u32 {ok}, {tid}, 0;"));
    k.line(format!("and.b32 {first}, {grand}, 0xffff;"));
    k.line(format!("mad.wide.u32 {a}, {experts}, 4, {offsets};"));
    k.line(format!("@{ok} st.global.u32 [{a}], {first};"));
    k.line(format!("shr.u32 {item}, {grand}, 16;"));
    k.line(format!(
        "@{ok} st.global.v4.u32 [{work}], {{{item}, {zero}, {zero}, {zero}}};"
    ));
    k.line("bar.sync 0;");
    // each slot's position: its expert's offset and the expert's rows below its row (the words below the row's whole,
    // the row's own word below its bit)
    let (row_word, row_bit, position, full) = (r32(&mut k), r32(&mut k), r32(&mut k), r32(&mut k));
    k.line(format!("mov.u32 {s}, {tid};"));
    k.label("PLACE")?;
    k.line(format!("setp.ge.u32 {done}, {s}, {slots};"));
    k.line(format!("@{done} bra PLACED;"));
    k.line(format!("mad.wide.u32 {a}, {s}, 4, {ids};"));
    k.line(format!("ld.global.u32 {e}, [{a}];"));
    k.line(format!("sub.u32 {e}, {e}, {first_expert};"));
    k.line(format!("setp.lt.u32 {inside}, {e}, {experts};"));
    // a slot of another rank's expert: no position of this rank's
    k.line(format!("mad.wide.u32 {a}, {s}, 4, {slot_of};"));
    k.line(format!("@!{inside} st.global.u32 [{a}], 0xffffffff;"));
    k.line(format!("@!{inside} bra PLACENEXT;"));
    k.line(format!("div.u32 {row}, {s}, {top_k};"));
    k.line(format!("shr.u32 {row_word}, {row}, 5;"));
    k.line(format!("and.b32 {row_bit}, {row}, 31;"));
    k.line(format!("shl.b32 {full}, 1, {row_bit};"));
    k.line(format!("sub.u32 {full}, {full}, 1;"));
    k.line(format!("mad.lo.u32 {sa}, {e}, 4, {sbase};"));
    k.line(format!("ld.shared.u32 {position}, [{sa}+{GROUP_PACKED}];"));
    k.line(format!("and.b32 {position}, {position}, 0xffff;"));
    // the rows below the row's word's group of four, then the group's words below the row's word
    k.line(format!(
        "shr.u32 {w}, {row_word}, {};",
        GROUP_PREFIX_WORDS.trailing_zeros()
    ));
    k.line(format!("mad.lo.u32 {tmp}, {e}, {groups}, {w};"));
    k.line(format!("mad.lo.u32 {sa}, {tmp}, 4, {below};"));
    k.line(format!("ld.shared.u32 {tmp}, [{sa}];"));
    k.line(format!("add.u32 {position}, {position}, {tmp};"));
    k.line(format!(
        "shl.b32 {w}, {w}, {};",
        GROUP_PREFIX_WORDS.trailing_zeros()
    ));
    k.line(format!("mad.lo.u32 {tmp}, {e}, {words}, {w};"));
    k.line(format!("mad.lo.u32 {sa}, {tmp}, 4, {bitmap};"));
    k.label("BELOW")?;
    k.line(format!("setp.ge.u32 {done}, {w}, {row_word};"));
    k.line(format!("@{done} bra OWN;"));
    k.line(format!("ld.shared.u32 {word}, [{sa}];"));
    k.line(format!("popc.b32 {tmp}, {word};"));
    k.line(format!("add.u32 {position}, {position}, {tmp};"));
    k.line(format!("add.u32 {sa}, {sa}, 4;"));
    k.line(format!("add.u32 {w}, {w}, 1;"));
    k.line("bra BELOW;");
    k.label("OWN")?;
    k.line(format!("ld.shared.u32 {word}, [{sa}];"));
    k.line(format!("and.b32 {word}, {word}, {full};"));
    k.line(format!("popc.b32 {tmp}, {word};"));
    k.line(format!("add.u32 {position}, {position}, {tmp};"));
    k.line(format!("mad.wide.u32 {a}, {position}, 4, {order};"));
    k.line(format!("st.global.u32 [{a}], {s};"));
    k.line(format!("mad.wide.u32 {a}, {s}, 4, {slot_of};"));
    k.line(format!("st.global.u32 [{a}], {position};"));
    k.label("PLACENEXT")?;
    k.line(format!("add.u32 {s}, {s}, {BLOCK};"));
    k.line("bra PLACE;");
    k.label("PLACED")?;
    k.line("ret;");
    k.finish()
}

/// The bytes of a work list a pass of `slots` slots over `experts` experts cut by `8 * groups` tokens can need: the
/// header and [`max_work_items`] items of 16 bytes.
#[must_use]
pub const fn work_list_bytes(slots: u32, experts: u32, groups: usize) -> u32 {
    GROUPED_WORK_HEADER_BYTES
        + 16 * max_work_items(slots as usize, experts as usize, 8 * groups) as u32
}

/// **A routed order's work list in the device's layout** ([`GROUPED_WORK_HEADER_BYTES`]): the words
/// [`stream_group`] writes, for comparing them.
#[must_use]
pub fn work_words(order: &RoutedOrder) -> Vec<u32> {
    let mut words = vec![order.work.len() as u32, 0, 0, 0];
    for item in &order.work {
        words.extend([item.expert, item.first, item.count, 0]);
    }
    words
}

/// The `(row_tiles, groups)` of the grouped products for a pass of `slots` slots over `experts` experts: one token
/// group up to eight positions an expert on average, two up to sixteen, four above; two row tiles a block for one
/// group, four otherwise (as `product_tiling`). Every tiling answers the same bits.
#[must_use]
pub const fn grouped_tiling(slots: u32, experts: u32) -> (u32, usize) {
    let busy = if experts < slots { experts } else { slots };
    let busy = if busy == 0 { 1 } else { busy };
    let average = slots.div_ceil(busy);
    if average <= 8 {
        (2, 1)
    } else if average <= 16 {
        (4, 2)
    } else {
        (4, 4)
    }
}

/// The launch of a grouped product ([`stream_gate_up`], [`stream_down`]) of `n` rows (gate and up together:
/// `2 * width`) over `K` for `slots` positions and `experts` experts: [`product_launch_config`]'s blocks and row
/// blocks, the grid's `x` the most work items ([`max_work_items`] of tiles of `8 * groups` tokens).
///
/// # Errors
/// [`RoutedShapeRefusal`] naming the violated part of the kernel's contract.
pub fn grouped_launch_config(
    k: u32,
    n: u32,
    slots: u32,
    experts: u32,
    row_tiles: u32,
    groups: usize,
) -> Result<LaunchConfig, RoutedShapeRefusal> {
    if experts == 0 {
        return Err(RoutedShapeRefusal::BadExperts(experts));
    }
    let mut config = product_launch_config(k, n, slots, row_tiles, groups)?;
    let items = max_work_items(slots as usize, experts as usize, 8 * groups);
    config.grid[0] = u32::try_from(items.max(1))
        .map_err(|_| RoutedShapeRefusal::Product(KQuantShapeRefusal::IndexOverflow))?;
    Ok(config)
}

/// Builds `kquant_q4k_gemm_grouped_gather_split_r{row_tiles}_g{groups}`: the experts' gate and up products in one
/// launch, `w` the stack of every expert's `[gate | up]` rows repacked by `repack_q4k` (`2 * width` rows of
/// `hidden` an expert), the activations `kquant_quantize_f32`'s of the pass's rows, gathered by `order`. Parameters
/// `w, xq, xd, xa, gate, up, unused, work, order, k, n, m, n0, n1, top_k` with `k = hidden`, `n = 2 * width`, `m` the
/// positions, `n0 = n1 = width`; the third output takes no row (pass any buffer). Launch [`grouped_launch_config`].
///
/// # Panics
/// For `row_tiles` not 1, 2, 4 or 8, or `groups` not 1, 2, 4 or 8.
///
/// # Errors
/// A builder error.
pub fn stream_gate_up(
    target: Target,
    row_tiles: u32,
    groups: usize,
) -> Result<PtxKernel, EmitError> {
    q4k_gemm_grouped(target, row_tiles, groups, true, true)
}

/// Builds `kquant_q4k_gemm_grouped_r{row_tiles}_g{groups}`: the experts' down products, `w` the stack of every
/// expert's down rows repacked by `repack_q4k` (`hidden` rows of `width` an expert), the activations
/// `kquant_silu_quantize_f32`'s of the positions (`K = width`). Parameters `w, xq, xd, xa, o, work, k, n, m` with
/// `k = width`, `n = hidden`, `m` the positions; `o[position][hidden]`. Launch [`grouped_launch_config`].
///
/// # Panics
/// As [`stream_gate_up`].
///
/// # Errors
/// A builder error.
pub fn stream_down(target: Target, row_tiles: u32, groups: usize) -> Result<PtxKernel, EmitError> {
    q4k_gemm_grouped(target, row_tiles, groups, false, false)
}

/// The launch of [`stream_combine`] for `rows` rows of `hidden`: block `(256, 1, 1)`, grid `(rows, ceil(hidden /
/// 256), 1)`.
///
/// # Errors
/// [`RoutedShapeRefusal`] naming the violated part of the kernel's contract.
pub fn combine_launch_config(
    rows: u32,
    hidden: u32,
    top_k: u32,
) -> Result<LaunchConfig, RoutedShapeRefusal> {
    if rows == 0 {
        return Err(RoutedShapeRefusal::NoRows);
    }
    if hidden == 0 {
        return Err(RoutedShapeRefusal::BadHidden(hidden));
    }
    if top_k == 0 || top_k > MAX_TOP_K {
        return Err(RoutedShapeRefusal::BadTopK(top_k));
    }
    if u64::from(rows) * u64::from(top_k) * u64::from(hidden) > 1 << 32 {
        return Err(RoutedShapeRefusal::TooManyRows(rows));
    }
    Ok(LaunchConfig {
        grid: [rows, hidden.div_ceil(BLOCK), 1],
        block: [BLOCK, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Builds `stream_combine` for `target`: `out[row][c] = (sum over ranks ascending from +0 of w * o[slot_of[row k +
/// rank]][c]) + shared[row][c] * sigmoid(gate_logits[row])`, each product and sum `.rn`, the sigmoid
/// `sigmoid_mul_f32`'s. Parameters `o` (`[positions][hidden]` f32), `slot_of` (`[rows][top_k]` u32), `weights`
/// (`[rows][top_k]` f32), `shared` (`[rows][hidden]` f32), `gate_logits` (`[rows]` f32), `out` (`[rows][hidden]`
/// f32), words `hidden`, `top_k`, `slices` and `plane`; a slot whose `slot_of` is `0xffffffff` (another rank's expert,
/// [`stream_group`]) is skipped, so a tensor group's rank sums its own experts alone: `shared` is the shared expert's down product as `slices` planes of
/// `plane` values (a decode product's slices, `[slices][rows][hidden]`), each value their ascending sum
/// (`k_slices::sum_slices`' chain; one slice the output itself). Launch [`combine_launch_config`].
///
/// # Errors
/// A builder error.
pub fn stream_combine(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "stream_combine")?;
    k.exact_block([BLOCK, 1, 1])?;
    for name in ["o", "slot_of", "weights", "shared", "gate_logits", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["hidden", "top_k", "slices", "plane"] {
        k.param(name, ArgKind::U32)?;
    }
    let (o, slot_of, weights) = (
        k.ld_param("o")?,
        k.ld_param("slot_of")?,
        k.ld_param("weights")?,
    );
    let (shared, gate_logits, out) = (
        k.ld_param("shared")?,
        k.ld_param("gate_logits")?,
        k.ld_param("out")?,
    );
    let (hidden, top_k) = (k.ld_param("hidden")?, k.ld_param("top_k")?);
    let planes = [k.ld_param("slices")?, k.ld_param("plane")?];
    let (row, c, rank, entry, position, tmp) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    let a = r64(&mut k);
    let (past, more) = (pred(&mut k), pred(&mut k));
    let (y, w, value, t, g) = (
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
        f32r(&mut k),
    );
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mov.u32 {c}, %ctaid.y;"));
    k.line(format!("mov.u32 {tmp}, %tid.x;"));
    k.line(format!("mad.lo.u32 {c}, {c}, {BLOCK}, {tmp};"));
    k.line(format!("setp.ge.u32 {past}, {c}, {hidden};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mov.b32 {y}, 0f00000000;"));
    k.line(format!("mul.lo.u32 {entry}, {row}, {top_k};"));
    k.line(format!("mov.u32 {rank}, 0;"));
    k.label("RANK")?;
    k.line(format!("mad.wide.u32 {a}, {entry}, 4, {slot_of};"));
    k.line(format!("ld.global.nc.u32 {position}, [{a}];"));
    k.line(format!("setp.eq.u32 {past}, {position}, 0xffffffff;"));
    k.line(format!("@{past} bra SKIPPED;"));
    k.line(format!("mad.wide.u32 {a}, {entry}, 4, {weights};"));
    k.line(format!("ld.global.nc.f32 {w}, [{a}];"));
    k.line(format!("mad.lo.u32 {tmp}, {position}, {hidden}, {c};"));
    k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {o};"));
    k.line(format!("ld.global.nc.f32 {value}, [{a}];"));
    k.line(format!("mul.rn.f32 {t}, {w}, {value};"));
    k.line(format!("add.rn.f32 {y}, {y}, {t};"));
    k.label("SKIPPED")?;
    k.line(format!("add.u32 {entry}, {entry}, 1;"));
    k.line(format!("add.u32 {rank}, {rank}, 1;"));
    k.line(format!("setp.lt.u32 {more}, {rank}, {top_k};"));
    k.line(format!("@{more} bra RANK;"));
    // the shared expert's term, as `sigmoid_mul_f32` computes it, added last
    k.line(format!("mad.wide.u32 {a}, {row}, 4, {gate_logits};"));
    k.line(format!("ld.global.nc.f32 {g}, [{a}];"));
    k.line(format!("neg.f32 {t}, {g};"));
    let e = emit_exp(&mut k, t);
    k.line(format!("add.rn.f32 {e}, {e}, 0f3F800000;"));
    k.line(format!("div.rn.f32 {e}, 0f3F800000, {e};"));
    k.line(format!("mad.lo.u32 {tmp}, {row}, {hidden}, {c};"));
    let shared_value = emit_planes_sum(&mut k, shared, tmp, planes, "SHARED_PLANES")?;
    k.line(format!("mul.rn.f32 {value}, {shared_value}, {e};"));
    k.line(format!("add.rn.f32 {y}, {y}, {value};"));
    k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {out};"));
    k.line(format!("st.global.f32 [{a}], {y};"));
    k.line("ret;");
    k.finish()
}

/// Builds `stream_shared_act_q8`: **the shared expert's activations** `silu(gate) * up` and their `Q8_0` codes for its
/// down product, one thread an element. Parameters `gate` and `up` (the shared expert's gate and up products, each as
/// `slices` planes of `plane` values, `[slices][rows][width]`, each value their ascending sum: `k_slices::sum_slices`'
/// chain, one slice the output itself), `codes` and `scale` (out, `q8_quantize_f32`'s layout), words `count` (`rows *
/// width`), `slices` and `plane`. Each value is `silu_gate_f32`'s instructions over the two sums, its codes
/// `q8_quantize_f32`'s ([`emit_q8_block`]): the bits of the sums, `silu_gate_f32` and `q8_quantize_f32` launched in turn.
/// `width` a multiple of 32 (a warp one activation block). Launch [`shared_act_launch_config`].
///
/// # Errors
/// A builder error.
pub fn stream_shared_act_q8(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "stream_shared_act_q8")?;
    k.exact_block([BLOCK, 1, 1])?;
    for name in ["gate", "up", "codes", "scale"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["count", "slices", "plane"] {
        k.param(name, ArgKind::U32)?;
    }
    let (gate, up) = (k.ld_param("gate")?, k.ld_param("up")?);
    let (codes, scale) = (k.ld_param("codes")?, k.ld_param("scale")?);
    let count = k.ld_param("count")?;
    let planes = [k.ld_param("slices")?, k.ld_param("plane")?];
    let (tid, idx, lane) = (r32(&mut k), r32(&mut k), r32(&mut k));
    let past = pred(&mut k);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, {BLOCK}, {tid};"));
    // `count` a multiple of 32: a warp is inside or past it whole
    k.line(format!("setp.ge.u32 {past}, {idx}, {count};"));
    k.line(format!("@{past} ret;"));
    let g = emit_planes_sum(&mut k, gate, idx, planes, "GATE_PLANES")?;
    let u = emit_planes_sum(&mut k, up, idx, planes, "UP_PLANES")?;
    let act = emit_silu_gate(&mut k, g, u);
    emit_q8_block(&mut k, act, lane, idx, [codes, scale]);
    k.line("ret;");
    k.finish()
}

/// The launch of [`stream_shared_act_q8`] for `rows` rows of `width` activations.
///
/// # Errors
/// [`RoutedShapeRefusal`] for no rows, a width not a multiple of 32, or a count past 32 bits.
pub fn shared_act_launch_config(rows: u32, width: u32) -> Result<LaunchConfig, RoutedShapeRefusal> {
    if rows == 0 {
        return Err(RoutedShapeRefusal::NoRows);
    }
    if width == 0 || !width.is_multiple_of(32) {
        return Err(RoutedShapeRefusal::BadHidden(width));
    }
    let count = u64::from(rows) * u64::from(width);
    if count > u64::from(u32::MAX) {
        return Err(RoutedShapeRefusal::TooManyRows(rows));
    }
    Ok(LaunchConfig {
        grid: [(count as u32).div_ceil(BLOCK), 1, 1],
        block: [BLOCK, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

// ---- the host's definitions, for the card tests --------------------------------------------------------------

/// **The shared expert's gate factor** as [`stream_combine`] computes it: `1 / (1 + exp(-g))` with the engine's
/// `f32` exponential (`sigmoid_mul_f32`'s).
#[must_use]
pub fn shared_gate_factor(logit: f32) -> f32 {
    1.0 / (1.0 + exp_reference(-logit))
}

/// **One row's route and gate logit** as [`stream_route_logits`] and [`stream_route_rule`] compute them: `tenta_schedule::routed::route_row` of
/// `router_logits(router, x)`, and the shared gate's ascending product.
#[must_use]
pub fn route_reference(
    x: &[f32],
    router: &[f32],
    shared_gate: &[f32],
    top_k: usize,
) -> (RouterPick, f32) {
    let logits = router_logits(router, x);
    (
        route_row(&logits, top_k),
        tenta_schedule::routed::dot_ascending(shared_gate, x),
    )
}

/// **A pass's combine** as [`stream_combine`] computes it: `tenta_schedule::routed::combine` with each row's gate
/// factor [`shared_gate_factor`] of its logit.
///
/// # Errors
/// The schedule's refusal for buffers of other lengths than the order gives.
pub fn combine_reference(
    order: &RoutedOrder,
    weights: &[f32],
    o: &[f32],
    hidden: usize,
    shared: &[f32],
    gate_logits: &[f32],
) -> Result<Vec<f32>, tenta_schedule::routed::RoutedRefusal> {
    let gates: Vec<f32> = gate_logits.iter().map(|&g| shared_gate_factor(g)).collect();
    tenta_schedule::routed::combine(order, weights, o, hidden, shared, &gates)
}

/// One row's activations quantised as `kquant_quantize_f32` does (the module comment of `kquant_gemm`): codes,
/// a block's `da` and its exact code sum.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantisedRow {
    pub q: Vec<i8>,
    pub da: Vec<f32>,
    pub asum: Vec<i32>,
}

/// `kquant_quantize_f32`'s definition of one row (`x.len()` a multiple of 32).
#[must_use]
pub fn quantise_row(x: &[f32]) -> QuantisedRow {
    let mut out = QuantisedRow {
        q: vec![0; x.len()],
        da: Vec::new(),
        asum: Vec::new(),
    };
    for (b, block) in x.chunks(32).enumerate() {
        let amax = block.iter().fold(0f32, |held, v| {
            if held.is_nan() || v.is_nan() {
                f32::NAN
            } else {
                held.max(v.abs())
            }
        });
        let mut sum = 0;
        let da = if amax == 0.0 {
            0.0
        } else {
            let da = amax / 127.0;
            for (e, &v) in block.iter().enumerate() {
                let q = (v / da).round_ties_even().clamp(-127.0, 127.0) as i32;
                if let Some(slot) = out.q.get_mut(32 * b + e) {
                    *slot = q as i8;
                }
                sum += q;
            }
            da
        };
        out.da.push(da);
        out.asum.push(sum);
    }
    out
}

/// The scale and minimum of sub-block `j` of a Q4_K block's 12 scale bytes (ggml `get_scale_min_k4`).
fn scale_min(s: &[u8], j: usize) -> (u8, u8) {
    let at = |i: usize| s.get(i).copied().unwrap_or(0);
    if j < 4 {
        (at(j) & 63, at(j + 4) & 63)
    } else {
        (
            (at(j + 4) & 15) | ((at(j - 4) >> 6) << 4),
            (at(j + 4) >> 4) | ((at(j) >> 6) << 4),
        )
    }
}

/// **The Q4_K product of one ggml row and one quantised row**, exactly as `kquant_gemm` defines it: for every
/// super-block and sub-block in order, `acc = fma(w1, S, acc)`, `acc = fma(-w2, A, acc)`.
#[must_use]
pub fn q4k_row_product(row: &[u8], x: &QuantisedRow) -> f32 {
    let mut acc = 0f32;
    for (b, block) in row.as_chunks::<144>().0.iter().enumerate() {
        let half = |at: usize| {
            tenta_quant::fp16_to_f32(u16::from_le_bytes([
                block.get(at).copied().unwrap_or(0),
                block.get(at + 1).copied().unwrap_or(0),
            ]))
        };
        let (d, dmin) = (half(0), half(2));
        for j in 0..8 {
            let mut s = 0i32;
            for e in 0..32 {
                let element = 32 * j + e;
                let byte = block
                    .get(16 + 32 * (element / 64) + element % 32)
                    .copied()
                    .unwrap_or(0);
                let code = if element % 64 < 32 {
                    byte & 15
                } else {
                    byte >> 4
                };
                let xq = x.q.get(256 * b + element).copied().unwrap_or(0);
                s += i32::from(code) * i32::from(xq);
            }
            let (sc, m) = scale_min(block.get(4..16).unwrap_or(&[]), j);
            let da = x.da.get(8 * b + j).copied().unwrap_or(0.0);
            let a = x.asum.get(8 * b + j).copied().unwrap_or(0);
            let w1 = (d * f32::from(sc)) * da;
            let w2 = (dmin * f32::from(m)) * da;
            acc = w1.mul_add(s as f32, acc);
            acc = (-w2).mul_add(a as f32, acc);
        }
    }
    acc
}

/// **The grouped product's definition**: for every sorted position `s` of `order` and output row `r` of the
/// expert's `n`, `out[s][r] = q4k_row_product(stack[expert][r], x[row_of(s)])`, where `stack` is the ggml bytes of
/// every expert's `n` rows of `k` one after another and `x` the quantised activations a position reads (`gather`:
/// the row `order[s] / top_k`; otherwise the position's own). The same as the ungrouped product of that expert's
/// matrix and that row.
#[must_use]
pub fn grouped_reference(
    stack: &[u8],
    n: usize,
    k: usize,
    order: &RoutedOrder,
    top_k: usize,
    x: &[QuantisedRow],
    gather: bool,
) -> Vec<f32> {
    let row_bytes = k / 256 * 144;
    let mut out = vec![0.0_f32; order.order.len() * n];
    for item in &order.work {
        for position in item.first..item.first + item.count {
            let position = position as usize;
            let activations = if gather {
                order.order.get(position).map(|&slot| slot as usize / top_k)
            } else {
                Some(position)
            };
            let Some(quantised) = activations.and_then(|i| x.get(i)) else {
                continue;
            };
            for r in 0..n {
                let at = (item.expert as usize * n + r) * row_bytes;
                if let (Some(row), Some(slot)) =
                    (stack.get(at..at + row_bytes), out.get_mut(position * n + r))
                {
                    *slot = q4k_row_product(row, quantised);
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_schedule::routed::routed_order;

    #[test]
    fn the_route_and_group_kernels_build_within_their_shared_memory() {
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            for experts in [32, 64, 256, ROUTE_MAX_EXPERTS] {
                for wide in [false, true] {
                    let tile = logit_tile(wide);
                    let logits = stream_route_logits(target, experts, wide).unwrap();
                    assert_eq!(
                        logits.descriptor.bounds.static_shared_bytes,
                        tile.shared_bytes()
                    );
                    assert_eq!(logits.descriptor.bounds.max_local_bytes, 0);
                }
                let rule = stream_route_rule(target, experts).unwrap();
                // the router rule's correctly rounded division
                assert!(rule.image.text().contains("div.rn.f32"));
                assert_eq!(
                    rule.descriptor.bounds.static_shared_bytes,
                    ROUTE_FIXED + 4 * experts
                );
                assert_eq!(rule.descriptor.bounds.max_local_bytes, 0);
            }
            let group = stream_group(target).unwrap();
            assert_eq!(group.descriptor.bounds.static_shared_bytes, 0);
            assert_eq!(
                group.descriptor.bounds.max_dynamic_shared_bytes,
                GROUP_MAX_SHARED
            );
            let text = group.image.text();
            assert!(text.contains("atom.shared.or.b32"));
            assert_eq!(text.matches("st.global.v4.u32").count(), 5);
            stream_combine(target).unwrap();
        }
    }

    /// The logits' chain is a separate multiply and add (no `fma` in the dot's loop), the probabilities a correctly
    /// rounded division, and Sm89 takes the exponential in binary64.
    #[test]
    fn the_router_writes_the_definitions_operations() {
        for wide in [false, true] {
            let tile = logit_tile(wide);
            let text = stream_route_logits(Target::Sm89, 256, wide)
                .unwrap()
                .image
                .text()
                .to_string();
            let dot = &text[text.find("LAST:").unwrap()..];
            let dot = &dot[..dot.find("bar.sync").unwrap()];
            let chains = (tile.thread_rows * tile.thread_columns * tile.chunk) as usize;
            assert_eq!(dot.matches("mul.rn.f32").count(), chains);
            assert_eq!(dot.matches("add.rn.f32").count(), chains);
            assert!(!text.contains("fma"));
        }
        let rule = stream_route_rule(Target::Sm89, 256).unwrap();
        assert!(rule.image.text().contains("mul.rn.f64"));
        let combine = stream_combine(Target::Sm89)
            .unwrap()
            .image
            .text()
            .to_string();
        let ranks = &combine[combine.find("RANK:").unwrap()..];
        let ranks = &ranks[..ranks.find("bra RANK").unwrap()];
        assert!(!ranks.contains("fma"));
    }

    /// The tiled logits and the rule build for every target and expert count, take their parameters in order, keep
    /// every logit a separate multiply and add (no `fma`) and spill nothing.
    #[test]
    fn the_tiled_router_builds_with_its_names_and_parameters() {
        let names = |kernel: &PtxKernel| -> Vec<String> {
            kernel
                .descriptor
                .args
                .iter()
                .map(|a| a.name.clone())
                .collect()
        };
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            for experts in [32, 64, 256, ROUTE_MAX_EXPERTS] {
                for wide in [false, true] {
                    let tile = logit_tile(wide);
                    let logits = stream_route_logits(target, experts, wide).unwrap();
                    assert_eq!(
                        logits.descriptor.name,
                        format!("stream_route_logits_e{experts}_r{}", tile.rows())
                    );
                    assert_eq!(
                        names(&logits),
                        [
                            "x",
                            "router",
                            "shared_gate",
                            "logits",
                            "gate_logits",
                            "hidden",
                            "rows"
                        ]
                    );
                    assert_eq!(
                        logits.descriptor.bounds.exact_block,
                        Some([tile.threads, 1, 1])
                    );
                    assert_eq!(logits.descriptor.bounds.max_local_bytes, 0);
                    let text = logits.image.text();
                    assert!(!text.contains("fma"));
                    let chains = (tile.thread_rows * tile.thread_columns * tile.chunk) as usize;
                    assert_eq!(text.matches("mul.rn.f32").count(), chains);
                    assert_eq!(text.matches("add.rn.f32").count(), chains);
                }
                let rule = stream_route_rule(target, experts).unwrap();
                assert_eq!(
                    rule.descriptor.name,
                    format!("stream_route_rule_e{experts}")
                );
                assert_eq!(names(&rule), ["logits", "ids", "weights", "top_k"]);
                assert_eq!(rule.descriptor.bounds.exact_block, Some([experts, 1, 1]));
                assert_eq!(
                    rule.descriptor.bounds.static_shared_bytes,
                    ROUTE_FIXED + 4 * experts
                );
            }
        }
    }

    #[test]
    fn the_tiled_routers_launch_shapes_follow_the_pass() {
        assert_eq!(
            (logit_tile(false).rows(), logit_tile(true).rows()),
            (16, 64)
        );
        assert!(!logit_wide(LOGIT_WIDE_ROWS - 1));
        assert!(logit_wide(LOGIT_WIDE_ROWS));
        let (narrow, wide) = (false, true);
        let logits = route_logits_launch_config(128, 2048, 256, narrow).unwrap();
        assert_eq!(logits.grid, [9, 8, 1]);
        assert_eq!(logits.block, [64, 1, 1]);
        assert_eq!(logits.dynamic_shared_bytes, 0);
        let logits = route_logits_launch_config(128, 2048, 256, wide).unwrap();
        assert_eq!(logits.grid, [9, 2, 1]);
        assert_eq!(logits.block, [128, 1, 1]);
        assert_eq!(
            route_logits_launch_config(1, 2048, 256, narrow)
                .unwrap()
                .grid,
            [9, 1, 1]
        );
        assert_eq!(
            route_logits_launch_config(129, 2048, 256, narrow)
                .unwrap()
                .grid,
            [9, 9, 1]
        );
        assert_eq!(
            route_logits_launch_config(28_888, 2048, 256, wide)
                .unwrap()
                .grid,
            [9, 452, 1]
        );
        assert_eq!(route_logits_bytes(128, 256), 131_072);
        assert_eq!(
            route_logits_launch_config(0, 2048, 256, wide),
            Err(RoutedShapeRefusal::NoRows)
        );
        assert_eq!(
            route_logits_launch_config(1, 2048 + 16, 256, narrow),
            Err(RoutedShapeRefusal::BadHidden(2064))
        );
        assert_eq!(
            route_logits_launch_config(1, 2048, 250, narrow),
            Err(RoutedShapeRefusal::BadExperts(250))
        );
        assert_eq!(
            route_logits_launch_config(16 * 65_535 + 1, 2048, 256, narrow),
            Err(RoutedShapeRefusal::TooManyRows(16 * 65_535 + 1))
        );
        assert!(route_logits_launch_config(16 * 65_535 + 1, 2048, 256, wide).is_ok());
        let rule = route_rule_launch_config(1000, 256, 8).unwrap();
        assert_eq!(rule.grid, [1000, 1, 1]);
        assert_eq!(rule.block, [256, 1, 1]);
        assert_eq!(rule.dynamic_shared_bytes, 0);
        assert_eq!(
            route_rule_launch_config(1, 256, 33),
            Err(RoutedShapeRefusal::BadTopK(33))
        );
    }

    #[test]
    fn the_grouped_products_build_for_every_tiling() {
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            for (rt, groups) in [(1, 1), (2, 1), (4, 2), (4, 4), (8, 2)] {
                let gate_up = stream_gate_up(target, rt, groups).unwrap();
                assert_eq!(
                    gate_up.descriptor.name,
                    format!("kquant_q4k_gemm_grouped_gather_split_r{rt}_g{groups}")
                );
                let text = gate_up.image.text();
                assert_eq!(text.matches("mma.sync.aligned").count(), 4 * groups);
                assert!(text.contains("div.u32"));
                let down = stream_down(target, rt, groups).unwrap();
                assert_eq!(
                    down.descriptor.name,
                    format!("kquant_q4k_gemm_grouped_r{rt}_g{groups}")
                );
                assert!(!down.image.text().contains("div.u32"));
                assert_eq!(down.descriptor.bounds.max_local_bytes, 0);
            }
        }
    }

    /// The grouped product's parameters follow the ungrouped ones, `work` (and `order`) after the outputs, `top_k`
    /// last.
    #[test]
    fn the_grouped_products_take_their_parameters_in_order() {
        let names = |kernel: &PtxKernel| -> Vec<String> {
            kernel
                .descriptor
                .args
                .iter()
                .map(|a| a.name.clone())
                .collect()
        };
        assert_eq!(
            names(&stream_gate_up(Target::Sm89, 2, 1).unwrap()),
            [
                "w", "xq", "xd", "xa", "out", "out1", "out2", "work", "order", "k", "n", "m", "n0",
                "n1", "top_k"
            ]
        );
        assert_eq!(
            names(&stream_down(Target::Sm89, 2, 1).unwrap()),
            ["w", "xq", "xd", "xa", "out", "work", "k", "n", "m"]
        );
    }

    #[test]
    fn the_launch_shapes_follow_the_pass() {
        let logits = route_logits_launch_config(5, 2048, 256, logit_wide(5)).unwrap();
        assert_eq!(logits.grid, [9, 1, 1]);
        assert_eq!(logits.block, [64, 1, 1]);
        let rule = route_rule_launch_config(5, 256, 8).unwrap();
        assert_eq!(rule.grid, [5, 1, 1]);
        assert_eq!(rule.block, [256, 1, 1]);
        assert_eq!(
            route_logits_launch_config(1, 2048, 250, false),
            Err(RoutedShapeRefusal::BadExperts(250))
        );
        assert_eq!(
            route_rule_launch_config(1, 250, 8),
            Err(RoutedShapeRefusal::BadExperts(250))
        );
        assert_eq!(
            route_rule_launch_config(1, 256, 33),
            Err(RoutedShapeRefusal::BadTopK(33))
        );
        assert_eq!(
            route_logits_launch_config(1, 20_008, 256, false),
            Err(RoutedShapeRefusal::BadHidden(20_008))
        );
        assert_eq!(group_launch_config(128, 256, 8, 8).unwrap().grid, [1, 1, 1]);
        // the bitmap a pass's own: a decode row's one word an expert, a wide prompt pass's 64
        assert_eq!(
            group_launch_config(1, 256, 8, 8)
                .unwrap()
                .dynamic_shared_bytes,
            GROUP_BITMAP + 256 * 4 + 256 * 4
        );
        assert_eq!(
            group_launch_config(2048, 256, 8, 32)
                .unwrap()
                .dynamic_shared_bytes,
            GROUP_BITMAP + 256 * 64 * 4 + 256 * 16 * 4
        );
        assert_eq!(
            group_launch_config(2049, 256, 8, 8),
            Err(RoutedShapeRefusal::TooManyRows(2049))
        );
        // past the bitmap's words: 2,048 rows of 1,024 experts
        assert_eq!(
            group_launch_config(2048, 1024, 8, 8),
            Err(RoutedShapeRefusal::TooManyRows(2048))
        );
        assert!(group_launch_config(128, 1024, 8, 8).is_ok());
        // a pass's slots are counted in 16 bits: 2,048 rows at top-k 32 (65,536 slots) would wrap the total
        assert_eq!(
            group_launch_config(2048, 256, 32, 8),
            Err(RoutedShapeRefusal::TooManyRows(2048))
        );
        assert!(group_launch_config(2047, 256, 32, 8).is_ok());
        // decode at one row: 8 items, 1,024 rows of gate and up in two-tile blocks; down 2,048 rows
        let (rt, groups) = grouped_tiling(8, 256);
        assert_eq!((rt, groups), (2, 1));
        let gate_up = grouped_launch_config(2048, 1024, 8, 256, rt, groups).unwrap();
        assert_eq!(gate_up.grid, [8, 32, 1]);
        assert_eq!(gate_up.block, [64, 1, 1]);
        assert_eq!(gate_up.grid[0] * gate_up.grid[1] * 2, 512);
        let down = grouped_launch_config(512, 2048, 8, 256, rt, groups).unwrap();
        assert_eq!(down.grid[0] * down.grid[1] * 2, 1024);
        // a prompt pass of 128 rows: 1,024 slots, four on average an expert
        assert_eq!(grouped_tiling(1024, 256), (2, 1));
        assert_eq!(grouped_tiling(4096, 256), (4, 2));
        assert_eq!(grouped_tiling(8192, 256), (4, 4));
        assert_eq!(
            work_list_bytes(1024, 256, 1),
            16 + 16 * max_work_items(1024, 256, 8) as u32
        );
        let combine = combine_launch_config(3, 2048, 8).unwrap();
        assert_eq!(combine.grid, [3, 8, 1]);
    }

    /// The work words are the header and the items in the device's layout.
    #[test]
    fn the_work_words_are_the_devices_layout() {
        let order = routed_order(&[1, 3, 1, 2], 2, 4, 8).unwrap();
        assert_eq!(
            work_words(&order),
            vec![3, 0, 0, 0, 1, 0, 2, 0, 2, 2, 1, 0, 3, 3, 1, 0]
        );
    }

    /// The grouped definition is each slot's ungrouped product: every position of an expert's item answers the
    /// product of that expert's rows and its own row's activations, gathered or per position.
    #[test]
    fn the_grouped_definition_is_the_ungrouped_product_of_each_slot() {
        let (experts, top_k, rows, n, k) = (6usize, 2usize, 5usize, 16usize, 256usize);
        let mut state = 0x1234_5678_u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut stack = vec![0u8; experts * n * 144];
        for byte in &mut stack {
            *byte = (next() >> 24) as u8;
        }
        // finite halves for d and dmin
        for block in stack.as_chunks_mut::<144>().0 {
            block[1] &= 0x3b;
            block[3] &= 0x3b;
        }
        let x: Vec<QuantisedRow> = (0..rows)
            .map(|_| {
                let row: Vec<f32> = (0..k)
                    .map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) - 0.5)
                    .collect();
                quantise_row(&row)
            })
            .collect();
        let ids = [0u32, 3, 1, 3, 3, 5, 0, 1, 2, 5];
        let order = routed_order(&ids, top_k, experts, 8).unwrap();
        let got = grouped_reference(&stack, n, k, &order, top_k, &x, true);
        for (slot, &expert) in ids.iter().enumerate() {
            let position = order.slot_of[slot] as usize;
            for r in 0..n {
                let at = (expert as usize * n + r) * 144;
                let want = q4k_row_product(&stack[at..at + 144], &x[slot / top_k]);
                assert_eq!(got[position * n + r].to_bits(), want.to_bits());
            }
        }
        // per position: the positions' own activations
        let per_position: Vec<QuantisedRow> = order
            .order
            .iter()
            .map(|&slot| x[slot as usize / top_k].clone())
            .collect();
        let own = grouped_reference(&stack, n, k, &order, top_k, &per_position, false);
        assert_eq!(
            own.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    /// The shared gate factor is `sigmoid_mul_f32`'s.
    #[test]
    fn the_gate_factor_is_the_sigmoid_of_the_elementwise_kernel() {
        for g in [-20.0_f32, -1.5, 0.0, 0.25, 3.0, 40.0] {
            let x = 1.75_f32;
            assert_eq!(
                (x * shared_gate_factor(g)).to_bits(),
                super::super::elementwise::sigmoid_mul_reference(x, g).to_bits()
            );
        }
    }
}

/// **Card tests** of the tiled router: [`stream_route_logits`] then [`stream_route_rule`] against the host definition, bit
/// for bit. Run:
/// `cargo test --release -p tenta-backend-nvidia --features nvidia --lib stream_routed::card -- --ignored --nocapture
/// --test-threads=1`.
#[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
mod card {
    use super::*;
    use crate::driver::{Arg, Card, DeviceBuffer, Driver, Function};
    use crate::engine::load_kernel;
    use std::sync::Arc;

    const HIDDEN: u32 = 2048;
    const TOP_K: u32 = 8;

    struct Rng(u64);
    impl Rng {
        fn unit(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    fn upload(card: &Arc<Card>, values: &[f32]) -> DeviceBuffer {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let buffer = card.alloc(bytes.len().max(16)).expect("alloc");
        buffer.write(&bytes).expect("write");
        buffer
    }

    fn filled(card: &Arc<Card>, words: usize) -> DeviceBuffer {
        let buffer = card.alloc((4 * words).max(16)).expect("alloc");
        buffer.fill(0xff).expect("fill");
        buffer
    }

    fn words(buffer: &DeviceBuffer, count: usize) -> Vec<u32> {
        let mut bytes = vec![0u8; 4 * count];
        buffer.read(&mut bytes).expect("read");
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    }

    /// The same value: equal bits, or two NaNs (the host's NaN payload is not the card's).
    fn same(a: u32, b: u32) -> bool {
        a == b || (f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan())
    }

    struct Router {
        experts: u32,
        router: Vec<f32>,
        shared_gate: Vec<f32>,
        router_card: DeviceBuffer,
        gate_card: DeviceBuffer,
        tiles: Vec<bool>,
        logits: Vec<Function>,
        rule: Function,
    }

    impl Router {
        /// A router of `experts` with two pairs of equal rows (ties on every row) and the three kernels.
        fn new(
            card: &Arc<Card>,
            keep: &mut Vec<Arc<crate::driver::LoadedModule>>,
            experts: u32,
            tiles: &[bool],
        ) -> Self {
            let t = crate::engine::target_of(card).expect("a served card");
            let mut rng = Rng(0x7e57 ^ u64::from(experts));
            let h = HIDDEN as usize;
            let mut router: Vec<f32> = (0..experts as usize * h)
                .map(|_| 0.05 * rng.unit())
                .collect();
            for (from, to) in [(3usize, 5usize), (17, experts as usize - 1)] {
                let row = router[from * h..(from + 1) * h].to_vec();
                router[to * h..(to + 1) * h].copy_from_slice(&row);
            }
            let shared_gate: Vec<f32> = (0..h).map(|_| 0.05 * rng.unit()).collect();
            Self {
                experts,
                router_card: upload(card, &router),
                gate_card: upload(card, &shared_gate),
                router,
                shared_gate,
                tiles: tiles.to_vec(),
                logits: tiles
                    .iter()
                    .map(|&wide| {
                        load_kernel(card, stream_route_logits(t, experts, wide).unwrap(), keep)
                            .unwrap()
                    })
                    .collect(),
                rule: load_kernel(card, stream_route_rule(t, experts).unwrap(), keep).unwrap(),
            }
        }

        /// The tiled road of the router's tile `tile`: `out` ids, weights, gate logits; `logits` the `[m][experts]` buffer.
        fn tiled(
            &self,
            tile: usize,
            x: &DeviceBuffer,
            m: u32,
            gate: bool,
            logits: &DeviceBuffer,
            out: [&DeviceBuffer; 3],
        ) {
            let c = route_logits_launch_config(m, HIDDEN, self.experts, self.tiles[tile]).unwrap();
            let gate_arg = if gate {
                Arg::Ptr(&self.gate_card)
            } else {
                Arg::U64(0)
            };
            self.logits[tile]
                .launch(
                    c.grid,
                    c.block,
                    0,
                    &[
                        Arg::Ptr(x),
                        Arg::Ptr(&self.router_card),
                        gate_arg,
                        Arg::Ptr(logits),
                        Arg::Ptr(out[2]),
                        Arg::U32(HIDDEN),
                        Arg::U32(m),
                    ],
                    None,
                )
                .unwrap();
            let c = route_rule_launch_config(m, self.experts, TOP_K).unwrap();
            self.rule
                .launch(
                    c.grid,
                    c.block,
                    0,
                    &[
                        Arg::Ptr(logits),
                        Arg::Ptr(out[0]),
                        Arg::Ptr(out[1]),
                        Arg::U32(TOP_K),
                    ],
                    None,
                )
                .unwrap();
        }
    }

    /// `m` rows of `x`: random, and from the third row on a zero row (every logit equal: the lowest experts chosen),
    /// a row holding a NaN (every logit and weight NaN), a row of `-0` and a row of huge values (infinite logits).
    fn rows(m: usize, seed: u64) -> Vec<f32> {
        let h = HIDDEN as usize;
        let mut rng = Rng(seed);
        let mut x: Vec<f32> = (0..m * h).map(|_| rng.unit()).collect();
        if m > 5 {
            x[h..2 * h].fill(0.0);
            x[2 * h + 17] = f32::NAN;
            x[3 * h..4 * h].fill(-0.0);
            for v in &mut x[4 * h..5 * h] {
                *v *= 3.0e38;
            }
        }
        x
    }

    /// The tiled road answers the host's logits, route (ids and weights) and gate logits bit for bit, at 1, 7, 128,
    /// 129, 1,000 and 1,024 rows by each of `LOGIT_TILES`, over 64 and 256 experts; without a shared gate it writes no
    /// gate logit and routes the same.
    #[test]
    #[ignore = "opens card 0"]
    fn the_tiled_router_is_the_hosts_bits() {
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let mut keep = Vec::new();
        let h = HIDDEN as usize;
        let k = TOP_K as usize;
        for experts in [64u32, 256] {
            let r = Router::new(&card, &mut keep, experts, &[false, true]);
            let e = experts as usize;
            for (m, tile) in [1usize, 7, 128, 129, 1000, 1024]
                .into_iter()
                .flat_map(|m| (0..LOGIT_TILES.len()).map(move |tile| (m, tile)))
            {
                let x = rows(m, 0xa11ce ^ (m * 131 + e) as u64);
                let xb = upload(&card, &x);
                let new = [filled(&card, m * k), filled(&card, m * k), filled(&card, m)];
                let logits = filled(&card, m * e);
                r.tiled(
                    tile,
                    &xb,
                    m as u32,
                    true,
                    &logits,
                    [&new[0], &new[1], &new[2]],
                );
                card.synchronize().unwrap();
                let (ids, weights, gates, got_logits) = (
                    words(&new[0], m * k),
                    words(&new[1], m * k),
                    words(&new[2], m),
                    words(&logits, m * e),
                );
                for row in 0..m {
                    let xr = &x[row * h..(row + 1) * h];
                    let want_logits = tenta_schedule::routed::router_logits(&r.router, xr);
                    for (j, l) in want_logits.iter().enumerate() {
                        assert!(
                            same(got_logits[row * e + j], l.to_bits()),
                            "experts {experts} m={m}: row {row} logit {j}"
                        );
                    }
                    let (want, gate) = route_reference(xr, &r.router, &r.shared_gate, k);
                    assert_eq!(
                        &ids[row * k..(row + 1) * k],
                        want.experts.as_slice(),
                        "experts {experts} m={m}: row {row}'s experts"
                    );
                    for (rank, w) in want.weights.iter().enumerate() {
                        assert!(
                            same(weights[row * k + rank], w.to_bits()),
                            "experts {experts} m={m}: row {row} rank {rank}"
                        );
                    }
                    assert!(same(gates[row], gate.to_bits()), "row {row}'s gate logit");
                }
                if m == 7 {
                    let alone = [filled(&card, m * k), filled(&card, m * k), filled(&card, m)];
                    r.tiled(
                        tile,
                        &xb,
                        m as u32,
                        false,
                        &logits,
                        [&alone[0], &alone[1], &alone[2]],
                    );
                    card.synchronize().unwrap();
                    assert_eq!(words(&alone[0], m * k), ids);
                    assert_eq!(words(&alone[1], m * k), weights);
                    assert!(words(&alone[2], m).iter().all(|&w| w == u32::MAX));
                }
                eprintln!(
                    "experts {experts} m={m} tile {tile}: the tiled router is the host's bits"
                );
            }
        }
    }

    /// **Diagnostic**: the tiled road over a 28,888-row prompt by each of `LOGIT_TILES`, as one launch and as passes
    /// of 128 to 2,048 rows (the engine's), and the rule alone over the passes of 128; 256 experts of 2,048.
    #[test]
    #[ignore = "opens card 0"]
    fn the_routers_time_over_a_long_prompt() {
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let mut keep = Vec::new();
        let r = Router::new(&card, &mut keep, 256, &[false, true]);
        let total = 28_888usize;
        let x = rows(total, 0x51de);
        let xb = upload(&card, &x);
        let k = TOP_K as usize;
        let out = [
            filled(&card, total * k),
            filled(&card, total * k),
            filled(&card, total),
        ];
        let logits = filled(&card, total * 256);
        let outs = [&out[0], &out[1], &out[2]];
        let time = |f: &dyn Fn()| {
            f();
            card.synchronize().unwrap();
            let start = std::time::Instant::now();
            for _ in 0..3 {
                f();
            }
            card.synchronize().unwrap();
            start.elapsed().as_secs_f64() * 1e3 / 3.0
        };
        for (tile, shape) in r.tiles.iter().enumerate() {
            let one = time(&|| r.tiled(tile, &xb, total as u32, true, &logits, outs));
            eprintln!(
                "diagnostic, tile of {} rows, one layer of 28,888 rows: one launch {one:.2} ms",
                logit_tile(*shape).rows()
            );
            // passes from the prompt's start: each a view would be the engine's; here the pass's rows are the first
            // (the cost is the same at every offset)
            for width in [128usize, 256, 512, 1024, 2048] {
                let passes = total.div_ceil(width);
                let per = time(&|| {
                    for p in 0..passes {
                        let m = (total - width * p).min(width) as u32;
                        r.tiled(tile, &xb, m, true, &logits, outs);
                    }
                });
                eprintln!(
                    "diagnostic, tile of {} rows: {passes} passes of {width} {per:.2} ms",
                    logit_tile(*shape).rows()
                );
            }
        }
        let passes = total.div_ceil(128);
        let per_rule = time(&|| {
            for p in 0..passes {
                let m = (total - 128 * p).min(128) as u32;
                let c = route_rule_launch_config(m, 256, TOP_K).unwrap();
                r.rule
                    .launch(
                        c.grid,
                        c.block,
                        0,
                        &[
                            Arg::Ptr(&logits),
                            Arg::Ptr(outs[0]),
                            Arg::Ptr(outs[1]),
                            Arg::U32(TOP_K),
                        ],
                        None,
                    )
                    .unwrap();
            }
        });
        eprintln!("diagnostic: of the passes of 128, the rule {per_rule:.2} ms");
        let attrs = |f: &Function| f.attributes().unwrap();
        for (tile, f) in r.logits.iter().enumerate() {
            eprintln!("registers: logits of tile {tile} {:?}", attrs(f));
        }
        eprintln!("registers: rule {:?}", attrs(&r.rule));
    }
}
