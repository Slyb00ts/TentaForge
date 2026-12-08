// =============================================================================
// File: stream_routed.rs
// Description: The routed feed-forward of a class-5 (`qwen4exp`) model on sm_86, sm_89 and sm_121a (TF-P02-140,
//              slice F1a): `stream_route` (the router's f32 product and the router rule), `stream_group` (the pass's
//              counting sort into the slot order and the work list), the grouped Q4_K products over a stack of
//              experts (gate and up as one launch of two halves, then down), and `stream_combine` (a row's routed
//              sum in the schedule's order, then the sigmoid-gated shared expert). Every order is
//              `tenta_schedule::routed`'s; the products are `kquant_gemm`'s Q4_K definition, a row's own bits.
// Example: let k = stream_route(Target::Sm89, 256)?; let c = route_launch_config(rows, 2048, 256, 8)?;
// =============================================================================

//! **The device half of `tenta_schedule::routed`** (ADR-0068 amendment of 2026-12-08, decisions 3, 5(a) and 6;
//! `evidence/TF-P02-140/nvidia-stream-engine-design-20261208.md`, "The routed feed-forward (F1)"). A pass of `m` rows:
//!
//! 1. [`stream_route`], a block a row: the router's logits (`router` `[experts][hidden]` f32, ggml's `ffn_gate_inp`),
//!    each `sum_j f32(w[e][j] * x[j])` in ascending `j` from `+0` by one thread an expert, and the shared expert's
//!    gate logit (`[hidden]` f32) the same by one more thread; then the router rule of
//!    `tenta_schedule::routed::route_row` bit for bit: the largest logit, `e_i = f32(tenta_exp(f64(l_i - mx)))` (the
//!    graph engine's exact exponential), `Z` summed in ascending order from `+0`, `p_i = e_i / Z` (`div.rn`), the top
//!    `k` of the `p_i` by `ranks_above` (as 64-bit keys: a probability's ordered bits above the inverted index, a NaN
//!    the lowest value), the chosen sorted ascending, `Zk` their ascending sum and each weight `p_i / Zk`.
//!    It writes `ids[row][k]`, `weights[row][k]` and `gate_logits[row]`.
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

use super::elementwise::{emit_exp, exp_reference};
use super::graph_program::emit_exp_f32;
use super::kquant_gemm::{
    GROUPED_WORK_HEADER_BYTES, KQuantShapeRefusal, product_launch_config, q4k_gemm_grouped,
};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};
use tenta_schedule::routed::{RoutedOrder, RouterPick, max_work_items, route_row, router_logits};

/// The most experts [`stream_route`] takes: a thread an expert and one warp more in a block of at most 1,024.
pub const ROUTE_MAX_EXPERTS: u32 = 992;
/// The most experts a row chooses.
pub const MAX_TOP_K: u32 = 32;
/// The most rows of a pass [`stream_group`] orders (the pass ceiling, CLAUDE.md).
pub const GROUP_MAX_ROWS: u32 = 128;
/// The most experts [`stream_group`] orders: four a thread of its 256.
pub const GROUP_MAX_EXPERTS: u32 = 1024;
/// Threads of [`stream_group`]'s one block and of [`stream_combine`]'s blocks.
const BLOCK: u32 = 256;
/// Static shared memory a kernel may declare, and the dynamic shared memory [`stream_route`] may take.
const SHARED_LIMIT: u32 = 48 * 1024;

/// [`stream_route`]'s shared memory: two rounds of warp keys (31 warps of 8 bytes, padded to 32), the warps' maxima,
/// the chosen experts and the sorted ones; then the probabilities, then the row's `x`.
const ROUTE_KEYS: u32 = 0;
const ROUTE_WARP_MAX: u32 = 512;
const ROUTE_CHOSEN: u32 = 640;
const ROUTE_SORTED: u32 = 768;
const ROUTE_FIXED: u32 = 896;

/// [`stream_group`]'s shared memory: four bitmap words an expert, the packed exclusive prefix an expert, the warps'
/// totals.
const GROUP_BITMAP: u32 = 0;
const GROUP_PACKED: u32 = GROUP_MAX_EXPERTS * 16;
const GROUP_TOTALS: u32 = GROUP_PACKED + GROUP_MAX_EXPERTS * 4;
const GROUP_SHARED: u32 = GROUP_TOTALS + 32;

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
    /// `hidden` zero, not a multiple of 4, or past the shared memory of [`stream_route`].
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

/// The dynamic shared memory of [`stream_route`] for `experts` and `hidden`.
#[must_use]
pub const fn route_shared_bytes(experts: u32, hidden: u32) -> u32 {
    ROUTE_FIXED + 4 * experts + 4 * hidden
}

/// The launch of [`stream_route`] for `rows` rows: grid `(rows, 1, 1)`, block `(experts + 32, 1, 1)`, the dynamic
/// shared memory of [`route_shared_bytes`].
///
/// # Errors
/// [`RoutedShapeRefusal`] naming the violated part of the kernel's contract.
pub fn route_launch_config(
    rows: u32,
    hidden: u32,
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
    if hidden == 0
        || !hidden.is_multiple_of(4)
        || u64::from(ROUTE_FIXED) + 4 * u64::from(experts) + 4 * u64::from(hidden)
            > u64::from(SHARED_LIMIT)
    {
        return Err(RoutedShapeRefusal::BadHidden(hidden));
    }
    Ok(LaunchConfig {
        grid: [rows, 1, 1],
        block: [experts + 32, 1, 1],
        dynamic_shared_bytes: route_shared_bytes(experts, hidden),
    })
}

/// Builds `stream_route_e{experts}` for `target`: a block a row, thread `e < experts` expert `e`'s logit, thread
/// `experts` the shared gate's (none where `shared_gate` is null), then the router rule (the module comment), bit for
/// bit `tenta_schedule::routed::route_row` of the logits `tenta_schedule::routed::router_logits` gives. Parameters
/// `x` (`[rows][hidden]` f32), `router` (`[experts][hidden]` f32), `shared_gate` (`[hidden]` f32 or null), `ids`
/// (`[rows][top_k]` u32, ascending), `weights` (`[rows][top_k]` f32), `gate_logits` (`[rows]` f32), words `hidden`,
/// `top_k`; every pointer 16-byte aligned. Launch [`route_launch_config`].
///
/// # Panics
/// For `experts` zero, not a multiple of 32 or above [`ROUTE_MAX_EXPERTS`].
///
/// # Errors
/// A builder error.
#[allow(clippy::too_many_lines)]
pub fn stream_route(target: Target, experts: u32) -> Result<PtxKernel, EmitError> {
    assert!(
        experts > 0 && experts.is_multiple_of(32) && experts <= ROUTE_MAX_EXPERTS,
        "experts a multiple of 32 up to {ROUTE_MAX_EXPERTS}"
    );
    let threads = experts + 32;
    let warps = experts / 32;
    let probabilities = ROUTE_FIXED;
    let x_area = ROUTE_FIXED + 4 * experts;
    let mut k = KernelBuilder::new(target, &format!("stream_route_e{experts}"))?;
    k.exact_block([threads, 1, 1])?;
    k.shared(0, SHARED_LIMIT);
    for name in [
        "x",
        "router",
        "shared_gate",
        "ids",
        "weights",
        "gate_logits",
    ] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["hidden", "top_k"] {
        k.param(name, ArgKind::U32)?;
    }
    let (x, router, shared_gate) = (
        k.ld_param("x")?,
        k.ld_param("router")?,
        k.ld_param("shared_gate")?,
    );
    let (ids, weights, gate_logits) = (
        k.ld_param("ids")?,
        k.ld_param("weights")?,
        k.ld_param("gate_logits")?,
    );
    let (hidden, top_k) = (k.ld_param("hidden")?, k.ld_param("top_k")?);
    let (tid, row, warp, lane, sbase, i, sa, tmp) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    let (xrow, a, wrow) = (r64(&mut k), r64(&mut k), r64(&mut k));
    let (done, is_expert, is_gate, has_gate, does, gt) = (
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
        pred(&mut k),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("mov.u32 {sbase}, smem;"));
    // the row's x into shared memory, four elements a thread a turn
    k.line(format!("mul.wide.u32 {xrow}, {row}, {hidden};"));
    k.line(format!("shl.b64 {xrow}, {xrow}, 2;"));
    k.line(format!("add.u64 {xrow}, {xrow}, {x};"));
    let v: Vec<Reg> = (0..4).map(|_| f32r(&mut k)).collect();
    let xs: Vec<Reg> = (0..4).map(|_| f32r(&mut k)).collect();
    k.line(format!("shl.b32 {i}, {tid}, 2;"));
    k.label("XLOAD")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {hidden};"));
    k.line(format!("@{done} bra XLOADED;"));
    k.line(format!("mul.wide.u32 {a}, {i}, 4;"));
    k.line(format!("add.u64 {a}, {a}, {xrow};"));
    k.line(format!(
        "ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{a}];",
        v[0], v[1], v[2], v[3]
    ));
    k.line(format!("mad.lo.u32 {sa}, {i}, 4, {sbase};"));
    k.line(format!(
        "st.shared.v4.f32 [{sa}+{x_area}], {{{}, {}, {}, {}}};",
        v[0], v[1], v[2], v[3]
    ));
    k.line(format!("add.u32 {i}, {i}, {};", 4 * threads));
    k.line("bra XLOAD;");
    k.label("XLOADED")?;
    k.line("bar.sync 0;");
    // the thread's row of the product: expert `tid`'s, or (thread `experts`) the shared gate's
    k.line(format!("setp.lt.u32 {is_expert}, {tid}, {experts};"));
    k.line(format!("setp.ne.u64 {has_gate}, {shared_gate}, 0;"));
    k.line(format!(
        "setp.eq.and.u32 {is_gate}, {tid}, {experts}, {has_gate};"
    ));
    k.line(format!("or.pred {does}, {is_expert}, {is_gate};"));
    k.line(format!("mul.wide.u32 {wrow}, {tid}, {hidden};"));
    k.line(format!("shl.b64 {wrow}, {wrow}, 2;"));
    k.line(format!("add.u64 {wrow}, {wrow}, {router};"));
    k.line(format!(
        "selp.b64 {wrow}, {shared_gate}, {wrow}, {is_gate};"
    ));
    let (acc, t) = (f32r(&mut k), f32r(&mut k));
    k.line(format!("mov.b32 {acc}, 0f00000000;"));
    k.line(format!("@!{does} bra DOTTED;"));
    k.line(format!("mov.u32 {i}, 0;"));
    k.label("DOT")?;
    k.line(format!("setp.ge.u32 {done}, {i}, {hidden};"));
    k.line(format!("@{done} bra DOTTED;"));
    k.line(format!("mul.wide.u32 {a}, {i}, 4;"));
    k.line(format!("add.u64 {a}, {a}, {wrow};"));
    k.line(format!(
        "ld.global.nc.v4.f32 {{{}, {}, {}, {}}}, [{a}];",
        v[0], v[1], v[2], v[3]
    ));
    k.line(format!("mad.lo.u32 {sa}, {i}, 4, {sbase};"));
    k.line(format!(
        "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{sa}+{x_area}];",
        xs[0], xs[1], xs[2], xs[3]
    ));
    for (w, xv) in v.iter().zip(&xs) {
        k.line(format!("mul.rn.f32 {t}, {w}, {xv};"));
        k.line(format!("add.rn.f32 {acc}, {acc}, {t};"));
    }
    k.line(format!("add.u32 {i}, {i}, 4;"));
    k.line("bra DOT;");
    k.label("DOTTED")?;
    k.line(format!("mad.wide.u32 {a}, {row}, 4, {gate_logits};"));
    k.line(format!("@{is_gate} st.global.f32 [{a}], {acc};"));

    // the largest logit: a NaN is never larger, -inf where none is a number (the warps' in ascending order)
    let (mv, other, bits) = (f32r(&mut k), f32r(&mut k), r32(&mut k));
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
    let (lead, lead_expert) = (pred(&mut k), pred(&mut k));
    k.line(format!("setp.eq.u32 {lead}, {lane}, 0;"));
    k.line(format!(
        "setp.lt.and.u32 {lead_expert}, {warp}, {warps}, {lead};"
    ));
    k.line(format!("mad.lo.u32 {sa}, {warp}, 4, {sbase};"));
    k.line(format!(
        "@{lead_expert} st.shared.f32 [{sa}+{ROUTE_WARP_MAX}], {mv};"
    ));
    k.line("bar.sync 0;");
    let top = f32r(&mut k);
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
    let (d, e) = (f32r(&mut k), f32r(&mut k));
    k.line(format!("sub.rn.f32 {d}, {acc}, {top};"));
    emit_exp_f32(&mut k, d, e, "R")?;
    k.line(format!("mad.lo.u32 {sa}, {tid}, 4, {sbase};"));
    k.line(format!(
        "@{is_expert} st.shared.f32 [{sa}+{probabilities}], {e};"
    ));
    k.line("bar.sync 0;");
    let z = f32r(&mut k);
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
        for value in &v {
            k.line(format!("add.rn.f32 {z}, {z}, {value};"));
        }
    }
    let p = f32r(&mut k);
    k.line(format!("div.rn.f32 {p}, {e}, {z};"));
    k.line("bar.sync 0;");
    k.line(format!(
        "@{is_expert} st.shared.f32 [{sa}+{probabilities}], {p};"
    ));
    // the key: a NaN the lowest value, a number its ordered bits (a zero as +0), above the inverted index
    let (ord, lo, key, nan, negative) = (
        r32(&mut k),
        r32(&mut k),
        r64(&mut k),
        pred(&mut k),
        pred(&mut k),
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
        r32(&mut k),
        r64(&mut k),
        r64(&mut k),
        r64(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    let (winner, mine, first_thread) = (r32(&mut k), pred(&mut k), pred(&mut k));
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
    let buffer = r32(&mut k);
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
        pred(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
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
    let (zk, pj) = (f32r(&mut k), f32r(&mut k));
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
    k.finish()
}

/// The launch of [`stream_group`] for a pass of `rows` rows: one block of 256 threads.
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
    if top_k == 0 || top_k > MAX_TOP_K || top_k > experts {
        return Err(RoutedShapeRefusal::BadTopK(top_k));
    }
    if tokens == 0 {
        return Err(RoutedShapeRefusal::BadTokens);
    }
    Ok(LaunchConfig {
        grid: [1, 1, 1],
        block: [BLOCK, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Builds `stream_group` for `target`: one block orders a pass's slots as `tenta_schedule::routed::routed_order`
/// does, bit for bit (the module comment). Parameters `ids` (`[rows][top_k]` u32, each row's experts strictly
/// ascending, as [`stream_route`] writes them), `order` and `slot_of` (`[rows * top_k]` u32), `offsets`
/// (`[experts + 1]` u32), `work` (the work list, [`work_list_bytes`] bytes, `work` 16-byte aligned), words `rows`,
/// `top_k`, `experts`, `tokens` (the grouped product's token tile, `8 * groups`). An id at or above `experts` is
/// left out (the host refuses it). Launch [`group_launch_config`].
///
/// # Errors
/// A builder error.
#[allow(clippy::too_many_lines)]
pub fn stream_group(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "stream_group")?;
    k.exact_block([BLOCK, 1, 1])?;
    k.shared(GROUP_SHARED, 0);
    for name in ["ids", "order", "slot_of", "offsets", "work"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["rows", "top_k", "experts", "tokens"] {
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
    let a = r64(&mut k);
    let (done, inside, ok) = (pred(&mut k), pred(&mut k), pred(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("mov.u32 {sbase}, smem;"));
    k.line(format!("mul.lo.u32 {slots}, {rows}, {top_k};"));
    // the bitmap cleared: four words an expert
    k.line(format!("mov.u32 {s}, {tid};"));
    k.line(format!("shl.b32 {tmp}, {experts}, 2;"));
    k.label("CLEAR")?;
    k.line(format!("setp.ge.u32 {done}, {s}, {tmp};"));
    k.line(format!("@{done} bra CLEARED;"));
    k.line(format!("mad.lo.u32 {sa}, {s}, 4, {sbase};"));
    k.line(format!("st.shared.u32 [{sa}+{GROUP_BITMAP}], 0;"));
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
    k.line(format!("setp.lt.u32 {inside}, {e}, {experts};"));
    k.line(format!("div.u32 {row}, {s}, {top_k};"));
    k.line(format!("shr.u32 {tmp}, {row}, 5;"));
    k.line(format!("mad.lo.u32 {tmp}, {e}, 4, {tmp};"));
    k.line(format!("mad.lo.u32 {sa}, {tmp}, 4, {sbase};"));
    k.line(format!("and.b32 {tmp}, {row}, 31;"));
    k.line(format!("shl.b32 {bit}, 1, {tmp};"));
    k.line(format!(
        "@{inside} atom.shared.or.b32 {tmp}, [{sa}+{GROUP_BITMAP}], {bit};"
    ));
    k.line(format!("add.u32 {s}, {s}, {BLOCK};"));
    k.line("bra MARK;");
    k.label("MARKED")?;
    k.line("bar.sync 0;");
    // thread t's experts 4t .. 4t + 3: each one's count and items, packed `count | items << 16`
    let words: Vec<Reg> = (0..4).map(|_| r32(&mut k)).collect();
    let packed: Vec<Reg> = (0..4).map(|_| r32(&mut k)).collect();
    let (total, count, items) = (r32(&mut k), r32(&mut k), r32(&mut k));
    k.line(format!("mov.u32 {total}, 0;"));
    for (q, value) in packed.iter().enumerate() {
        k.line(format!("mad.lo.u32 {e}, {tid}, 4, {q};"));
        k.line(format!("setp.lt.u32 {inside}, {e}, {experts};"));
        k.line(format!("mad.lo.u32 {sa}, {e}, 16, {sbase};"));
        k.line(format!(
            "@{inside} ld.shared.v4.u32 {{{}, {}, {}, {}}}, [{sa}+{GROUP_BITMAP}];",
            words[0], words[1], words[2], words[3]
        ));
        k.line(format!("mov.u32 {count}, 0;"));
        for word in &words {
            k.line(format!("popc.b32 {tmp}, {word};"));
            k.line(format!("@{inside} add.u32 {count}, {count}, {tmp};"));
        }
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
    // each slot's position: its expert's offset and the expert's rows below its row
    let (row_word, row_bit, mask, position, full) = (
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
        r32(&mut k),
    );
    let (below, at) = (pred(&mut k), pred(&mut k));
    k.line(format!("mov.u32 {s}, {tid};"));
    k.label("PLACE")?;
    k.line(format!("setp.ge.u32 {done}, {s}, {slots};"));
    k.line(format!("@{done} bra PLACED;"));
    k.line(format!("mad.wide.u32 {a}, {s}, 4, {ids};"));
    k.line(format!("ld.global.u32 {e}, [{a}];"));
    k.line(format!("setp.lt.u32 {inside}, {e}, {experts};"));
    k.line(format!("@!{inside} bra PLACENEXT;"));
    k.line(format!("div.u32 {row}, {s}, {top_k};"));
    k.line(format!("shr.u32 {row_word}, {row}, 5;"));
    k.line(format!("and.b32 {row_bit}, {row}, 31;"));
    k.line(format!("shl.b32 {full}, 1, {row_bit};"));
    k.line(format!("sub.u32 {full}, {full}, 1;"));
    k.line(format!("mad.lo.u32 {sa}, {e}, 16, {sbase};"));
    k.line(format!(
        "ld.shared.v4.u32 {{{}, {}, {}, {}}}, [{sa}+{GROUP_BITMAP}];",
        words[0], words[1], words[2], words[3]
    ));
    k.line(format!("mad.lo.u32 {sa}, {e}, 4, {sbase};"));
    k.line(format!("ld.shared.u32 {position}, [{sa}+{GROUP_PACKED}];"));
    k.line(format!("and.b32 {position}, {position}, 0xffff;"));
    for (q, word) in words.iter().enumerate() {
        // a word below the row's counts whole, the row's own word below its bit, a word above none
        k.line(format!("setp.gt.u32 {below}, {row_word}, {q};"));
        k.line(format!("setp.eq.u32 {at}, {row_word}, {q};"));
        k.line(format!("selp.b32 {mask}, {full}, 0, {at};"));
        k.line(format!("selp.b32 {mask}, 0xffffffff, {mask}, {below};"));
        k.line(format!("and.b32 {mask}, {mask}, {word};"));
        k.line(format!("popc.b32 {mask}, {mask};"));
        k.line(format!("add.u32 {position}, {position}, {mask};"));
    }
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
/// f32), words `hidden`, `top_k`. Launch [`combine_launch_config`].
///
/// # Errors
/// A builder error.
pub fn stream_combine(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "stream_combine")?;
    k.exact_block([BLOCK, 1, 1])?;
    for name in ["o", "slot_of", "weights", "shared", "gate_logits", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["hidden", "top_k"] {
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
    k.line(format!("mad.wide.u32 {a}, {entry}, 4, {weights};"));
    k.line(format!("ld.global.nc.f32 {w}, [{a}];"));
    k.line(format!("mad.lo.u32 {tmp}, {position}, {hidden}, {c};"));
    k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {o};"));
    k.line(format!("ld.global.nc.f32 {value}, [{a}];"));
    k.line(format!("mul.rn.f32 {t}, {w}, {value};"));
    k.line(format!("add.rn.f32 {y}, {y}, {t};"));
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
    k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {shared};"));
    k.line(format!("ld.global.nc.f32 {value}, [{a}];"));
    k.line(format!("mul.rn.f32 {value}, {value}, {e};"));
    k.line(format!("add.rn.f32 {y}, {y}, {value};"));
    k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {out};"));
    k.line(format!("st.global.f32 [{a}], {y};"));
    k.line("ret;");
    k.finish()
}

// ---- the host's definitions, for the card tests --------------------------------------------------------------

/// **The shared expert's gate factor** as [`stream_combine`] computes it: `1 / (1 + exp(-g))` with the engine's
/// `f32` exponential (`sigmoid_mul_f32`'s).
#[must_use]
pub fn shared_gate_factor(logit: f32) -> f32 {
    1.0 / (1.0 + exp_reference(-logit))
}

/// **One row's route and gate logit** as [`stream_route`] computes them: `tenta_schedule::routed::route_row` of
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
                let kernel = stream_route(target, experts).unwrap();
                assert_eq!(kernel.descriptor.name, format!("stream_route_e{experts}"));
                let text = kernel.image.text();
                // the exact exponential of the router rule, and no fused product in the logits
                assert!(text.contains("div.rn.f32"));
                assert_eq!(kernel.descriptor.bounds.max_local_bytes, 0);
            }
            let group = stream_group(target).unwrap();
            assert_eq!(group.descriptor.bounds.static_shared_bytes, GROUP_SHARED);
            const { assert!(GROUP_SHARED <= SHARED_LIMIT) };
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
        let text = stream_route(Target::Sm89, 256)
            .unwrap()
            .image
            .text()
            .to_string();
        let dot = &text[text.find("DOT:").unwrap()..text.find("DOTTED:").unwrap()];
        assert_eq!(dot.matches("mul.rn.f32").count(), 4);
        assert_eq!(dot.matches("add.rn.f32").count(), 4);
        assert!(!dot.contains("fma"));
        assert!(text.contains("mul.rn.f64"));
        let combine = stream_combine(Target::Sm89)
            .unwrap()
            .image
            .text()
            .to_string();
        let ranks = &combine[combine.find("RANK:").unwrap()..];
        let ranks = &ranks[..ranks.find("bra RANK").unwrap()];
        assert!(!ranks.contains("fma"));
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
        let route = route_launch_config(5, 2048, 256, 8).unwrap();
        assert_eq!(route.grid, [5, 1, 1]);
        assert_eq!(route.block, [288, 1, 1]);
        assert_eq!(route.dynamic_shared_bytes, ROUTE_FIXED + 1024 + 8192);
        assert_eq!(
            route_launch_config(1, 2048, 250, 8),
            Err(RoutedShapeRefusal::BadExperts(250))
        );
        assert_eq!(
            route_launch_config(1, 2048, 256, 33),
            Err(RoutedShapeRefusal::BadTopK(33))
        );
        assert_eq!(
            route_launch_config(1, 20_000, 256, 8),
            Err(RoutedShapeRefusal::BadHidden(20_000))
        );
        assert_eq!(group_launch_config(128, 256, 8, 8).unwrap().grid, [1, 1, 1]);
        assert_eq!(
            group_launch_config(129, 256, 8, 8),
            Err(RoutedShapeRefusal::TooManyRows(129))
        );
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
