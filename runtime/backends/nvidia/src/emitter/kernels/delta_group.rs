// =============================================================================
// File: delta_group.rs
// Description: The gated delta rule's prompt form in 16-token groups on the matrix unit (the FLA/WY design note of
//              2026-11-21, `evidence/TF-P02-104/nvidia-fla-chunked-prompt-delta-rule-design-20261121.md`, steps 1
//              and 2a of its order of work): `delta_group_f32`, one block a (value head, seat, column part), the
//              part's value columns of the head's state held in the warps' `mma` fragments across the whole launch,
//              every group's state-independent part (norms, gates, the decay ratios, `K Kᵀ`, `Q Kᵀ`, the forward
//              substitution for `[Û | W]`) in shared memory, the state's chain a group at a time (`U = Û − W S`, the
//              output, the state update) on `mma.sync`, each instruction with `C = 0` and its result added in
//              `f32`; then the head's RMS norm with its gain and the SiLU output gate in `delta_finish_f32`'s own
//              operations (or the raw outputs, for column parts). Two roads by the stored state: f16 (operands f16,
//              `m16n8k16`) and f32 (operands TF32, `m16n8k8`). Not wired into the engine. `delta_group_reference` is
//              the host form of the same algorithm, operand roundings included; `delta_group_column_parts` the
//              per-target table of the grid's column parts.
// Example: delta_group_f32(Target::Sm121a, 128, StateFormat::F16, DeltaGroupOutput::Final, OutputGate::Silu)?
// =============================================================================

//! **The algorithm** (the design note's section "The algorithm"). Tokens are grouped by their index in the launch:
//! group `c` is tokens `[16c, 16c + 16)` of each seat, so a launch must start on a group origin (the engine's guard,
//! not this kernel's). A short last group is padded with tokens whose `q`, `k`, `v`, beta and log-decay are zero, so
//! it answers the first rows of a full group (tested), and its state is that of its real tokens by construction: a
//! padded token's solve row, `U` row and update are exactly zero (not tested apart, since every card cut falls on a
//! multiple of 16). The exponentials are `emit_exp`'s, clamped below at −87, so a cumulative decay past that answers
//! about 1.6e-38 rather than zero, as today's kernels do. With `g_t` the log-decay cumulated from the group's
//! start through token `t` (its own included), `D_ts = exp(g_t − g_s)`, `b_t = exp(g_t)`, `c_t = exp(g_15 − g_t)`:
//!
//! 1. `A_ts = (beta_t D_ts) (k_t · k_s)` for `s < t`; `(I + A) X = R`, `R_t = [beta_t v_t | (beta_t b_t) k_t]`, solved
//!    by forward substitution in `f32` (`X_t = fma(−A_t(t−1), X_(t−1), … fma(−A_t0, X_0, R_t))`, ascending, a column a
//!    thread): `X = [Û | W]`.
//! 2. `U = Û − W S`; `o_t = (b_t q_t)ᵀ S + Σ_{s ≤ t} (D_ts (q_t · k_s)) u_s`; `S ← fma(S, b_15, Σ_s (c_s k_s) u_sᵀ)`,
//!    the state `f32` inside the group and rounded to its stored format at its end (f16, or kept `f32`).
//! 3. Under [`DeltaGroupOutput::Final`], `out_t = ((o_t · r_t) · norm) · (z_t · (1 / (exp(−z_t) + 1)))` with
//!    `r_t = 1 / sqrt(Σ_j o_tj² / 128 + eps)`, the sum of squares in `delta_finish_f32`'s order (each 32 consecutive
//!    values a warp butterfly 16, 8, 4, 2, 1, the four sums added ascending from +0): the same bits as
//!    `delta_finish_f32` over the raw rows (card test).
//!
//! **Operands.** Every matrix product runs on the matrix unit: `k`, `q` (the L2-normalised rows), `b_t q_t`, `c_s k_s`,
//! `W`, `U`, `P_ts = D_ts (q_t · k_s)` (`s ≤ t`, else zero) and `S`. Over an f16 state they are f16 (`m16n8k16`, a
//! 16-wide k step; `S` is already an f16 value at a group's start, so lossless); over an `f32` state they are TF32
//! (`m16n8k8`, an 8-wide step), each converted by `cvt.rna.tf32.f32` (to nearest, ties away from zero), never raw
//! `f32` bits for the unit to truncate. Each `mma` instruction runs with `C = 0` and its 16×8 result is added to its
//! destination with `add.rn.f32`, steps ascending; the sum inside a step is the architecture's. The solve, the gates,
//! the norms and the decay ratios are `f32` SIMT, in the order [`delta_group_reference`] repeats.
//!
//! **Layout.** The state is held transposed, values by keys: warp `w` holds values `v0 .. v0 + 16` (`v0` = its part's
//! first column plus `16w`) of every key as the A fragments of `Sᵀ` (f16: eight 16-key steps of four packed pairs, 32
//! registers; TF32: sixteen 8-key steps of four `f32` values, 64 registers, converted at each use), so `Sᵀ Wᵀ` and
//! `Sᵀ (b q)ᵀ` read the state from registers, the result `Uᵀ` (values by tokens) is already the A fragment of
//! `Uᵀ Pᵀ` and `Uᵀ (c K)`, and the update's result `ΔSᵀ` lands in the state's own fragment layout (on the TF32 road a
//! step's k slot `tq` holds key `8ks + 2tq` and slot `tq + 4` key `8ks + 2tq + 1`, the C fragment's own pair, with
//! every operand of a product in the same order). Value columns are independent, so a warp's chain never waits for
//! another warp's. The raw outputs go through shared memory (over `Û`), and every warp then writes two tokens' rows
//! whole (the norm and gate first under [`DeltaGroupOutput::Final`]). The next group's raw rows are copied into
//! shared memory by `cp.async` while a group's chain runs. Every f16 operand row holds its 16-wide k blocks permuted
//! ([`slot`]) so each fragment register pair is one 8-byte load, at pitches that keep a half-warp's loads in distinct
//! banks; the TF32 rows are natural, at pitches with the same property.
//!
//! **Column parts** (the design note's "The grid"). A head's 128 value columns may be cut into 1, 2 or 4 parts, a
//! block each (`grid.z`): a part holds `128 / parts` columns of the state, its `128 / (16 · parts)` chain warps run
//! their columns, the others only the column-free work, which every part repeats whole (`A`, `W`, `Q Kᵀ`, `P`, `b q`,
//! `c K`). A column's arithmetic is the same whatever part holds it (its operands, its instruction and its position
//! in the instruction's tile), so the parts move no bit (card test). The RMS norm spans a row's 128 values, so a launch
//! of several parts writes the raw outputs ([`DeltaGroupOutput::Raw`]) and `delta_finish_f32` runs after it.
//!
//! **Speed** (GB10, 48 heads, one seat): at a thousand tokens and more the final kernel moves `conv_out`, `z` and the
//! outputs at 224-232 GB/s on both roads, the machine's measured copy bandwidth (227.7 GB/s,
//! `evidence/TF-P02-105/spark-baselines.md`), so its time is the bytes it must read and write (3.2 ms at 8,192
//! tokens, 2.9-3.2x today's `delta_rule_chunk_f32`). With fewer heads than SMs (a rank's 24 or 12) a block's own
//! group step bounds it: about 4.1 us (f16) and 5.1 us (TF32), the forward substitution 9-17 % of it.

use super::attention::{f16_bits_to_f32, f32_to_f16_bits};
use super::elementwise::{emit_exp, emit_ln, exp_reference, ln_reference};
use super::recurrence::{
    OutputGate, PageStride, StateFormat, delta_finish_reference, emit_gate_value, emit_page,
};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// The tokens of a group: the one origin rule of the prompt delta rule (`tenta_schedule::DELTA_GROUP_TOKENS`).
const G: u32 = tenta_schedule::DELTA_GROUP_TOKENS as u32;
/// The one state width the kernel is written for.
const GROUP_STATE_WIDTH: u32 = 128;
/// Eight warps: warp `w` owns value columns `16w .. 16w + 16` of its part.
const DELTA_GROUP_THREADS: u32 = 256;
/// The softplus threshold above which the argument is returned (as `recurrence.rs`).
const SOFTPLUS_LINEAR: f32 = 20.0;
/// The column parts a launch may cut a head into.
const DELTA_GROUP_PART_COUNTS: [u32; 3] = [1, 2, 4];

/// What [`delta_group_f32`] writes into `out`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeltaGroupOutput {
    /// The raw outputs `o`, before the head's RMS norm and the gate (`delta_finish_f32` runs after it); a launch of
    /// any column parts.
    Raw,
    /// The final outputs, the RMS norm with the `norm` gain times the output gate of `z`, in `delta_finish_f32`'s
    /// operations; one column part only (the norm spans the row).
    Final,
}

/// Which kernel [`build`] emits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Road {
    /// [`delta_group_f32`]: each group's state-free part, then its chain, in one block a (head, seat, part).
    Whole,
    /// [`delta_group_products_f32`]: one group's state-free part, written as its record.
    Products,
    /// [`delta_group_chain_f32`]: the chain over the records.
    Chain,
}

// ---- shared memory (bytes, dynamic) ----
// Every f16 operand row holds its 16-wide k blocks permuted by [`slot`], so the pair of registers a fragment takes
// from a row (`k = 2tq, 2tq + 1` and `k = 2tq + 8, 2tq + 9`) is one 8-byte load.
/// Row pitch of a `[16 tokens][128 keys]` f16 array: 256 bytes and 32 of padding (eight banks a row, so the four rows
/// of a half-warp's 8-byte loads fall in distinct banks).
const HALF_PITCH: u32 = 288;
/// Row pitch of a `[rows][16 tokens]` f16 array (`(c K)ᵀ`, `P`): 32 bytes, no padding (the same reason).
const PAIR_PITCH: u32 = 32;
/// Row pitch of a `[16 tokens][128 keys]` TF32 or `f32` operand array: 512 bytes and 32 of padding (a row 136 words,
/// 8 modulo 32, so a half-warp's 8-byte loads at rows `g`, words `2tq` fall in distinct banks).
const TF32_ROW_PITCH: u32 = 544;
/// Row pitch of a `[rows][16 tokens]` TF32 array (`(c K)ᵀ`, `P`): 64 bytes and 32 of padding (24 words a row).
const TF32_PAIR_PITCH: u32 = 96;
/// Row pitch of `Û` and then the raw outputs (`[16 tokens][128]` f32): 512 bytes and 16 of padding.
const U_PITCH: u32 = 528;
/// Row pitch of an f32 `[16][128]` array (the f16 road's normalised keys, the staged raw rows).
const ROW_PITCH: u32 = 512;
/// Row pitch of a `[16][16]` f32 matrix.
const SQ_PITCH: u32 = 64;

/// Where every array of a road sits in the block's shared memory.
#[derive(Clone, Copy, Debug)]
struct Layout {
    /// Row pitch of the `[16][128]` operand arrays (`kh`, `qh`, `qb`, `wh`).
    op_pitch: u32,
    /// Row pitch of `(c K)ᵀ` and `P`.
    pair_pitch: u32,
    /// Row pitch of the `f32` normalised keys.
    kf_pitch: u32,
    /// The keys as operands (f16: rounded and permuted; TF32: the `f32` normalised keys, rounded at each load).
    kh: u32,
    /// The queries (scaled) as operands, as `kh`.
    qh: u32,
    /// `b_t q_t`, rounded.
    qb: u32,
    /// `W`, rounded.
    wh: u32,
    /// `(c K)ᵀ`, rounded.
    kct: u32,
    /// `P`, rounded.
    p: u32,
    /// `Û`, then the raw outputs.
    uh: u32,
    /// The `f32` normalised keys (the TF32 road's `kh`).
    kf: u32,
    kk: u32,
    qk: u32,
    /// `−A`, negated so the solve's step is one `fma`.
    am: u32,
    log: u32,
    beta: u32,
    b: u32,
    c: u32,
    /// The next group's raw rows, written by `cp.async` while this group's chain runs: queries, keys, values, then
    /// the raw alpha and beta of each token.
    stage_q: u32,
    stage_k: u32,
    stage_v: u32,
    stage_alpha: u32,
    stage_beta: u32,
    /// The block's dynamic shared memory.
    bytes: u32,
}

const fn layout(tf32: bool) -> Layout {
    let (op_pitch, pair_pitch) = if tf32 {
        (TF32_ROW_PITCH, TF32_PAIR_PITCH)
    } else {
        (HALF_PITCH, PAIR_PITCH)
    };
    let kh = 0;
    let qh = kh + G * op_pitch;
    let qb = qh + G * op_pitch;
    let wh = qb + G * op_pitch;
    let kct = wh + G * op_pitch;
    let p = kct + GROUP_STATE_WIDTH * pair_pitch;
    let uh = p + G * pair_pitch;
    // the TF32 road reads its operand keys from the `f32` normalised keys (one array for both)
    let (kf, kf_pitch, kk) = if tf32 {
        (kh, op_pitch, uh + G * U_PITCH)
    } else {
        (
            uh + G * U_PITCH,
            ROW_PITCH,
            uh + G * U_PITCH + G * ROW_PITCH,
        )
    };
    let qk = kk + G * SQ_PITCH;
    let am = qk + G * SQ_PITCH;
    let log = am + G * SQ_PITCH;
    let beta = log + G * 4;
    let b = beta + G * 4;
    let c = b + G * 4;
    let stage_q = c + G * 4;
    let stage_k = stage_q + G * ROW_PITCH;
    let stage_v = stage_k + G * ROW_PITCH;
    let stage_alpha = stage_v + G * ROW_PITCH;
    let stage_beta = stage_alpha + G * 4;
    Layout {
        op_pitch,
        pair_pitch,
        kf_pitch,
        kh,
        qh,
        qb,
        wh,
        kct,
        p,
        uh,
        kf,
        kk,
        qk,
        am,
        log,
        beta,
        b,
        c,
        stage_q,
        stage_k,
        stage_v,
        stage_alpha,
        stage_beta,
        bytes: stage_beta + G * 4,
    }
}

/// The dynamic shared memory of a [`delta_group_f32`] block over a state stored in `format` (f16 or f32).
#[must_use]
pub const fn delta_group_shared_bytes(format: StateFormat) -> u32 {
    layout(matches!(format, StateFormat::F32)).bytes
}

/// The dynamic shared memory of a [`delta_group_products_f32`] block: [`delta_group_f32`]'s and a second value stage
/// past it (the next item's values are copied while this item's solve reads its own).
#[must_use]
pub const fn delta_group_products_shared_bytes(format: StateFormat) -> u32 {
    delta_group_shared_bytes(format) + G * ROW_PITCH
}

/// The bytes of a group's record before its tail: `b q`, `W`, `(c K)ᵀ`, `P` and `Û`, laid out as the block's shared
/// arrays from `qb` on, their padding included.
const fn record_body(tf32: bool) -> u32 {
    let l = layout(tf32);
    l.uh + G * U_PITCH - l.qb
}

/// **A group's record** over a state stored in `format`: what [`delta_group_products_f32`] writes for one (seat,
/// group, value head) and [`delta_group_chain_f32`] reads, the body ([`record_body`]) and a 16-byte tail whose first
/// word is `b_15`. Records lie `[seat][group][value head]`, a seat's groups `tokens.div_ceil(16)`.
#[must_use]
pub const fn delta_group_record_bytes(format: StateFormat) -> u32 {
    record_body(matches!(format, StateFormat::F32)) + 16
}

/// The TF32 chain's exchange of `U` between a part's two roles ([`ChainRole`]): eight `f32` a lane of each of the two
/// U warps, past the two record buffers.
const CHAIN_EXCHANGE_BYTES: u32 = 2 * 32 * 8 * 4;

/// The chain's shared memory: two record buffers, each holding the record's arrays at their offsets in it, with `b`
/// placed so that `b_15` (`b + 4 (G - 1)`) is the tail's first word, then (TF32) the roles' exchange
/// ([`CHAIN_EXCHANGE_BYTES`]). The fields the chain never reads are zero.
const fn chain_layout(tf32: bool) -> Layout {
    let l = layout(tf32);
    let body = record_body(tf32);
    Layout {
        op_pitch: l.op_pitch,
        pair_pitch: l.pair_pitch,
        kf_pitch: l.kf_pitch,
        kh: 0,
        qh: 0,
        qb: 0,
        wh: l.wh - l.qb,
        kct: l.kct - l.qb,
        p: l.p - l.qb,
        uh: l.uh - l.qb,
        kf: 0,
        kk: 0,
        qk: 0,
        am: 0,
        log: 0,
        beta: 0,
        b: body - 4 * (G - 1),
        c: 0,
        stage_q: 0,
        stage_k: 0,
        stage_v: 0,
        stage_alpha: 0,
        stage_beta: 0,
        bytes: 2 * (body + 16) + if tf32 { CHAIN_EXCHANGE_BYTES } else { 0 },
    }
}

/// `products + 16`-byte-aligned address of the record of (`seat`, `group`, `head`): `((seat · groups + group) ·
/// value_heads + head) · bytes`.
fn emit_record_at(
    k: &mut KernelBuilder,
    products: Reg,
    (seat, groups, value_heads, head): (Reg, Reg, Reg, Reg),
    group: Reg,
    bytes: u32,
) -> Reg {
    let (idx, at) = (k.reg(RegClass::B32), k.reg(RegClass::B64));
    k.line(format!("mad.lo.u32 {idx}, {seat}, {groups}, {group};"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, {value_heads}, {head};"));
    k.line(format!("mul.wide.u32 {at}, {idx}, {bytes};"));
    k.line(format!("add.u64 {at}, {at}, {products};"));
    at
}

/// The `cp.async` copies of the `bytes` at `src` (global) to the shared address `dst`, 16 bytes a copy, copy `c` by
/// thread `c % 256`, committed as one group.
fn emit_record_fetch(k: &mut KernelBuilder, tid: Reg, src: Reg, dst: Reg, bytes: u32) {
    let chunks = bytes / 16;
    let (c, off, d) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    let (a, live) = (k.reg(RegClass::B64), k.reg(RegClass::Pred));
    for i in 0..chunks.div_ceil(DELTA_GROUP_THREADS) {
        k.line(format!("add.u32 {c}, {tid}, {};", DELTA_GROUP_THREADS * i));
        k.line(format!("setp.lt.u32 {live}, {c}, {chunks};"));
        k.line(format!("shl.b32 {off}, {c}, 4;"));
        k.line(format!("add.u32 {d}, {dst}, {off};"));
        k.line(format!("cvt.u64.u32 {a}, {off};"));
        k.line(format!("add.u64 {a}, {a}, {src};"));
        k.line(format!(
            "@{live} cp.async.cg.shared.global [{d}], [{a}], 16;"
        ));
    }
    k.line("cp.async.commit_group;");
}

/// Where position `j` of a 16-wide k block is held: `k = 2t + l` at `4t + l` and `k = 8 + 2t + l` at `4t + 2 + l`.
const fn slot(j: u32) -> u32 {
    4 * ((j % 8) / 2) + 2 * (j / 8) + j % 2
}

/// The registers the staging emission shares.
struct Stage {
    tid: Reg,
    wid: Reg,
    lane: Reg,
    head: Reg,
    tokens: Reg,
    channels: Reg,
    key_span: Reg,
    q_off: Reg,
    v_off: Reg,
    seat_row: Reg,
    coef_stride: Reg,
    conv_out: Reg,
    alpha: Reg,
    beta: Reg,
    sbase: Reg,
    /// This lane's four values are in the block's part (the values of other parts are not read).
    value_in_part: Reg,
}

/// The tokens of a group's raw rows under the fused convolution: the three inputs before the group's first token,
/// then its sixteen.
const RAW_ROWS: u32 = G + CONV_TAPS - 1;
/// The taps of the convolution [`delta_group_conv_f32`] fuses (Qwen 3.5's and 3.8's `ssm_conv1d`).
pub const CONV_TAPS: u32 = 4;
/// The shared bytes of one array's raw rows under the fused convolution.
const RAW_BYTES: u32 = RAW_ROWS * ROW_PITCH;

/// The fused convolution's inputs a stage reads: the raw rows' place in shared memory (queries, keys, values, each
/// [`RAW_BYTES`]), the seat's convolution window and its slot, and whether the three inputs before the launch's first
/// row are the window's (`from_window` nonzero) or the rows before it in `mixed`.
#[derive(Clone, Copy)]
struct RawStage {
    at: u32,
}

/// Emits the `cp.async` copies of the group starting at token `base` into the stage (zero-filled past `tokens`, and
/// for the values outside the block's part) and commits them as one group. Under `raw` (the fused convolution) the
/// queries, keys and values copied are the group's [`RAW_ROWS`] inputs `base - 3 .. base + 16` of `mixed`
/// (`st.conv_out`), the three before a launch's first row from the window or from the rows before it.
fn emit_stage(
    k: &mut KernelBuilder,
    lay: &Layout,
    st: &Stage,
    base: Reg,
    v_shift: Option<Reg>,
    raw: Option<RawStage>,
) {
    if let Some(raw) = raw {
        emit_raw_rows(k, st, base, raw);
    } else {
        emit_conv_rows(k, lay, st, base, v_shift);
    }
    emit_coefficients(k, lay, st, base);
}

/// The fused convolution's raw rows of the group at `base`: copy `c = tid + 256 i` is array `c / 608`, row `c / 32 %
/// 19` (input `base + row - 3`), chunk `c % 32` (16 bytes). An input before the launch's first row is the window's
/// slot `4 + (base + row - 3)` where `from_window`, else the row of `mixed` that many rows before the launch's (a
/// launch of one seat); an input past `tokens` is zero.
fn emit_raw_rows(k: &mut KernelBuilder, st: &Stage, base: Reg, raw: RawStage) {
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (c, arr, row, chunk, col, xi, idx, dst, bytes) =
        (r(k), r(k), r(k), r(k), r(k), r(k), r(k), r(k), r(k));
    let (inside, live, halo, windowed, is_k, is_v) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
        k.reg(RegClass::Pred),
    );
    let (addr, waddr, wide) = (
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    // the window, its slot and `from_window` are read here, at each group, for registers kept across the kernel spill
    let (window, slots, from_window, wslot) =
        (k.reg(RegClass::B64), k.reg(RegClass::B64), r(k), r(k));
    k.line(format!("ld.param.u64 {window}, [window];"));
    k.line(format!("ld.param.u64 {slots}, [slots];"));
    k.line(format!("ld.param.u32 {from_window}, [from_window];"));
    k.line(format!("mov.u32 {wslot}, %ctaid.y;"));
    k.line(format!("mad.wide.u32 {slots}, {wslot}, 4, {slots};"));
    k.line(format!("ld.global.u32 {wslot}, [{slots}];"));
    let copies = 3 * RAW_ROWS * 32;
    for i in 0..copies.div_ceil(DELTA_GROUP_THREADS) {
        k.line(format!(
            "add.u32 {c}, {}, {};",
            st.tid,
            DELTA_GROUP_THREADS * i
        ));
        k.line(format!("setp.lt.u32 {inside}, {c}, {copies};"));
        k.line(format!("mov.pred {live}, {inside};"));
        k.line(format!("div.u32 {arr}, {c}, {};", RAW_ROWS * 32));
        k.line(format!("shr.u32 {row}, {c}, 5;"));
        k.line(format!("rem.u32 {row}, {row}, {RAW_ROWS};"));
        k.line(format!("and.b32 {chunk}, {c}, 31;"));
        // the array's first channel: the queries at `q_off`, the keys `key_span` past them, the values at `v_off`
        k.line(format!("setp.eq.u32 {is_k}, {arr}, 1;"));
        k.line(format!("setp.ge.u32 {is_v}, {arr}, 2;"));
        k.line(format!("mov.u32 {col}, {};", st.q_off));
        k.line(format!("@{is_k} add.u32 {col}, {col}, {};", st.key_span));
        k.line(format!("@{is_v} mov.u32 {col}, {};", st.v_off));
        k.line(format!("shl.b32 {idx}, {chunk}, 2;"));
        k.line(format!("add.u32 {col}, {col}, {idx};"));
        // input `xi - 3` of the launch's seat
        k.line(format!("add.u32 {xi}, {base}, {row};"));
        k.line(format!("setp.lt.u32 {halo}, {xi}, {};", CONV_TAPS - 1));
        k.line(format!("sub.u32 {idx}, {xi}, {};", CONV_TAPS - 1));
        // past the seat's tokens: zero
        k.line(format!("setp.lt.u32 {windowed}, {idx}, {};", st.tokens));
        k.line(format!("or.pred {windowed}, {windowed}, {halo};"));
        k.line(format!("and.pred {live}, {live}, {windowed};"));
        // the row's element in `mixed` in 64 bits: the row signed (a halo row before a launch's first is a negative
        // row, a launch's rows below 2^31), widened before its product with the channels, so an element past 2^31 is
        // not wrapped into a negative offset
        k.line(format!("add.u32 {idx}, {idx}, {};", st.seat_row));
        k.line(format!("cvt.s64.s32 {wide}, {idx};"));
        k.line(format!("cvt.u64.u32 {waddr}, {};", st.channels));
        k.line(format!("mul.lo.s64 {wide}, {wide}, {waddr};"));
        k.line(format!("cvt.u64.u32 {waddr}, {col};"));
        k.line(format!("add.s64 {wide}, {wide}, {waddr};"));
        k.line(format!("shl.b64 {wide}, {wide}, 2;"));
        k.line(format!("add.s64 {addr}, {}, {wide};", st.conv_out));
        // a halo input from the window: slot `4 + xi - 3` of the seat's window, `((slot * 4 + tap) * channels + c)`
        k.line(format!("setp.ne.u32 {windowed}, {from_window}, 0;"));
        k.line(format!("and.pred {windowed}, {windowed}, {halo};"));
        k.line(format!("mad.lo.u32 {idx}, {wslot}, {CONV_TAPS}, {xi};"));
        k.line(format!("add.u32 {idx}, {idx}, 1;"));
        k.line(format!("mul.wide.u32 {waddr}, {idx}, {};", st.channels));
        k.line(format!("cvt.u64.u32 {wide}, {col};"));
        k.line(format!("add.u64 {waddr}, {waddr}, {wide};"));
        k.line(format!("shl.b64 {waddr}, {waddr}, 2;"));
        k.line(format!("add.u64 {waddr}, {waddr}, {window};"));
        k.line(format!("selp.b64 {addr}, {waddr}, {addr}, {windowed};"));
        k.line(format!("selp.b64 {addr}, {addr}, {}, {live};", st.conv_out));
        k.line(format!("selp.b32 {bytes}, 16, 0, {live};"));
        // shared: array `arr` at `raw.at + arr * RAW_BYTES`, row `row`, chunk `chunk`
        k.line(format!("mul.lo.u32 {dst}, {arr}, {RAW_BYTES};"));
        k.line(format!("mad.lo.u32 {dst}, {row}, {ROW_PITCH}, {dst};"));
        k.line(format!("mad.lo.u32 {dst}, {chunk}, 16, {dst};"));
        k.line(format!("add.u32 {dst}, {dst}, {};", st.sbase));
        // a copy past the last is not issued (a copy of size zero still fills its sixteen bytes)
        k.line(format!(
            "@{inside} cp.async.cg.shared.global [{dst}+{}], [{addr}], 16, {bytes};",
            raw.at
        ));
    }
}

/// The queries, keys and values of the group at `base` from `conv_out` (the road without the fused convolution).
fn emit_conv_rows(
    k: &mut KernelBuilder,
    lay: &Layout,
    st: &Stage,
    base: Reg,
    v_shift: Option<Reg>,
) {
    let (tok, row, idx, dst) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    let (bytes, live) = (k.reg(RegClass::B32), k.reg(RegClass::Pred));
    let (addr, zero_src, col) = (
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    k.line(format!("mov.b64 {zero_src}, {};", st.conv_out));
    // copy i of this thread: array i / 2 (queries, keys, values), token wid + 8 (i % 2), chunk lane (16 bytes)
    for i in 0..6u32 {
        let (array, at) = match i / 2 {
            0 => (st.q_off, lay.stage_q),
            1 => (st.q_off, lay.stage_k),
            _ => (st.v_off, lay.stage_v),
        };
        k.line(format!("add.u32 {tok}, {}, {};", st.wid, 8 * (i % 2)));
        k.line(format!("add.u32 {row}, {tok}, {base};"));
        k.line(format!("setp.lt.u32 {live}, {row}, {};", st.tokens));
        if i / 2 == 2 {
            k.line(format!("and.pred {live}, {live}, {};", st.value_in_part));
        }
        k.line(format!("add.u32 {row}, {row}, {};", st.seat_row));
        // the column in 32 bits, the row's element in 64 (an element past 2^32 is not wrapped)
        k.line(format!("shl.b32 {idx}, {}, 2;", st.lane));
        k.line(format!("add.u32 {idx}, {idx}, {array};"));
        if i / 2 == 1 {
            k.line(format!("add.u32 {idx}, {idx}, {};", st.key_span));
        }
        k.line(format!("mul.wide.u32 {addr}, {row}, {};", st.channels));
        k.line(format!("cvt.u64.u32 {col}, {idx};"));
        k.line(format!("add.u64 {addr}, {addr}, {col};"));
        k.line(format!("shl.b64 {addr}, {addr}, 2;"));
        k.line(format!("add.u64 {addr}, {addr}, {};", st.conv_out));
        k.line(format!("selp.b64 {addr}, {addr}, {zero_src}, {live};"));
        k.line(format!("selp.b32 {bytes}, 16, 0, {live};"));
        k.line(format!("shl.b32 {dst}, {tok}, 9;"));
        k.line(format!("mad.lo.u32 {dst}, {}, 16, {dst};", st.lane));
        k.line(format!("add.u32 {dst}, {dst}, {};", st.sbase));
        if let (2, Some(shift)) = (i / 2, v_shift) {
            k.line(format!("add.u32 {dst}, {dst}, {shift};"));
        }
        k.line(format!(
            "cp.async.cg.shared.global [{dst}+{at}], [{addr}], 16, {bytes};"
        ));
    }
}

/// Token `tid % 16`'s raw alpha (threads below 16) or beta (16 to 31) of the group at `base`, four bytes each, then
/// the commit of the stage's copies as one group.
fn emit_coefficients(k: &mut KernelBuilder, lay: &Layout, st: &Stage, base: Reg) {
    let (row, dst, bytes) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    let live = k.reg(RegClass::Pred);
    let (addr, zero_src) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    k.line(format!("mov.b64 {zero_src}, {};", st.conv_out));
    let (coef, is_coef) = (k.reg(RegClass::B32), k.reg(RegClass::Pred));
    k.line(format!("setp.lt.u32 {is_coef}, {}, {};", st.tid, 2 * G));
    k.line(format!("and.b32 {coef}, {}, 15;", st.tid));
    k.line(format!("add.u32 {row}, {coef}, {base};"));
    k.line(format!("setp.lt.u32 {live}, {row}, {};", st.tokens));
    k.line(format!("add.u32 {row}, {row}, {};", st.seat_row));
    let (src_a, src_b, el) = (
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    let is_beta = k.reg(RegClass::Pred);
    // the row's coefficient in 64 bits
    k.line(format!("mul.wide.u32 {el}, {row}, {};", st.coef_stride));
    k.line(format!("cvt.u64.u32 {src_a}, {};", st.head));
    k.line(format!("add.u64 {el}, {el}, {src_a};"));
    k.line(format!("shl.b64 {el}, {el}, 2;"));
    k.line(format!("add.u64 {src_a}, {el}, {};", st.alpha));
    k.line(format!("add.u64 {src_b}, {el}, {};", st.beta));
    k.line(format!("setp.ge.u32 {is_beta}, {}, {G};", st.tid));
    k.line(format!("selp.b64 {addr}, {src_b}, {src_a}, {is_beta};"));
    k.line(format!("selp.b64 {addr}, {addr}, {zero_src}, {live};"));
    k.line(format!("selp.b32 {bytes}, 4, 0, {live};"));
    // the alpha and beta stages are adjacent: thread tid < 32 writes word tid of them
    k.line(format!("shl.b32 {dst}, {}, 2;", st.tid));
    k.line(format!("add.u32 {dst}, {dst}, {};", st.sbase));
    k.line(format!(
        "@{is_coef} cp.async.ca.shared.global [{dst}+{}], [{addr}], 4, {bytes};",
        lay.stage_alpha
    ));
    k.line("cp.async.commit_group;");
}

/// `d = pack(lo, hi)`: two `f32` values rounded to f16 (to nearest even), `lo` the lower half.
fn emit_pack(k: &mut KernelBuilder, d: Reg, lo: Reg, hi: Reg) {
    k.line(format!("cvt.rn.f16x2.f32 {d}, {hi}, {lo};"));
}

/// `d = tf32(x)`: `x` rounded to TF32 (to nearest, ties away from zero), a `B32` operand register.
fn emit_tf32(k: &mut KernelBuilder, d: Reg, x: Reg) {
    k.line(format!("cvt.rna.tf32.f32 {d}, {x};"));
}

/// `a = sbase + at + Σ reg · mul`, a shared address.
fn emit_addr(k: &mut KernelBuilder, sbase: Reg, at: u32, pieces: &[(Reg, u32)]) -> Reg {
    let a = k.reg(RegClass::B32);
    k.line(format!("add.u32 {a}, {sbase}, {at};"));
    for (reg, mul) in pieces {
        k.line(format!("mad.lo.u32 {a}, {reg}, {mul}, {a};"));
    }
    a
}

/// `dst = (x & !15) + slot(x & 15)`: where key or token `x` sits in a permuted row.
fn emit_slot(k: &mut KernelBuilder, dst: Reg, x: Reg) {
    let (t, part) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    k.line(format!("and.b32 {dst}, {x}, 0xfffffff0;"));
    k.line(format!("bfe.u32 {t}, {x}, 1, 2;"));
    k.line(format!("shl.b32 {t}, {t}, 2;"));
    k.line(format!("add.u32 {dst}, {dst}, {t};"));
    k.line(format!("bfe.u32 {part}, {x}, 3, 1;"));
    k.line(format!("shl.b32 {part}, {part}, 1;"));
    k.line(format!("add.u32 {dst}, {dst}, {part};"));
    k.line(format!("and.b32 {part}, {x}, 1;"));
    k.line(format!("add.u32 {dst}, {dst}, {part};"));
}

/// The sum of `squares` (lane `l` holding values `l + 32i`) in `delta_finish_f32`'s order: each `i` a butterfly 16,
/// 8, 4, 2, 1 (every lane then holds the same sum), the four sums added ascending from +0.
fn emit_finish_sum(k: &mut KernelBuilder, squares: &[Reg; 4]) -> Reg {
    let f = |b: &mut KernelBuilder| b.reg(RegClass::F32);
    let (acc, other, total) = (f(k), f(k), f(k));
    let (bits, other_bits) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    k.line(format!("mov.b32 {total}, 0f00000000;"));
    for sq in squares {
        k.line(format!("mov.b32 {acc}, {sq};"));
        for offset in [16, 8, 4, 2, 1] {
            k.line(format!("mov.b32 {bits}, {acc};"));
            k.line(format!(
                "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("mov.b32 {other}, {other_bits};"));
            k.line(format!("add.rn.f32 {acc}, {acc}, {other};"));
        }
        k.line(format!("add.rn.f32 {total}, {total}, {acc};"));
    }
    total
}

/// Builds `delta_group_f32` for the state width `width` (128 only) over a state stored in `format` (f16: f16
/// operands; f32: TF32 operands), writing `output`, for `target` (sm_121a, sm_86 and sm_89; measured on sm_121a and,
/// for step 1's f16 road, sm_86).
///
/// Parameters (those of [`super::recurrence::delta_rule_chunk_f32_in`], so the arguments are the same): `conv_out`
/// (`[row][2 key_heads + value_heads][128]`, the query, key and value streams after the convolution), `z`
/// (`[row][value_heads][128]`, the output gate) and `norm` (the 128 gains; both read under
/// [`DeltaGroupOutput::Final`] only), `alpha` and `beta` (`[row][coef_stride]`), `dt_bias` and `a` (a value head),
/// `state` (`[slot][value_heads][key 128][value 128]` in `format`, read at the start and written at the end),
/// `slots` (a seat), `out` (`[row][value_heads][128]` f32: the final outputs, or the raw outputs `o` under
/// [`DeltaGroupOutput::Raw`]), then `value_heads`, `key_heads` (value head `h` reads key head `h % key_heads`), `m`
/// (seats, unread: the grid carries them), `tokens` (a seat's), `coef_stride`, `eps` and `scale`. Row
/// `seat * tokens + t` is the seat's token `t`. Launch: [`delta_group_launch_config`]; a launch whose column parts are
/// not 1, 2 or 4, or not 1 under [`DeltaGroupOutput::Final`], traps. `gate` is the output gate's activation
/// ([`OutputGate`]), read under [`DeltaGroupOutput::Final`] only (a raw kernel is the same whatever it names).
///
/// # Errors
/// [`EmitError::BadOperand`] for another width or a BF16 state, or a builder error.
pub fn delta_group_f32(
    target: Target,
    width: u32,
    format: StateFormat,
    output: DeltaGroupOutput,
    gate: OutputGate,
    pages: PageStride,
) -> Result<PtxKernel, EmitError> {
    build(
        target,
        width,
        format,
        output,
        gate,
        1,
        Road::Whole,
        false,
        pages,
    )
}

/// Builds `delta_group_conv_f32`: [`delta_group_f32`] over an f16 state writing the final outputs, **with the causal
/// convolution and its SiLU fused in**: a group's stage copies the [`RAW_ROWS`] raw inputs of `mixed` its queries, keys
/// and values need (the three before the launch's first row from the seat's window where `from_window` is nonzero, else
/// the rows before it), and each group first forms its sixteen rows of each with `conv_silu_chunk_f32`'s instructions:
/// the taps' products `x[t - 3 + tap] * weight[c][tap]` added in ascending `tap` from +0, `silu` of the sum (a row past
/// `tokens` zero, as the stage's zero fill was), so every operand after it is the byte `conv_out` held and the outputs
/// and the state are [`delta_group_f32`]'s bits over `conv_silu_chunk_f32`'s rows. The window is not written:
/// `conv_window_commit_f32` runs after it, as after the convolution.
///
/// Parameters: [`delta_group_f32`]'s with `mixed` (the rows before the convolution, `[row][channels]`) in place of
/// `conv_out`, then `window`, `weights` (`[channel][4]`) after `out`, and `from_window` after `coef_stride`. Launch:
/// [`delta_group_conv_launch_config`].
///
/// # Errors
/// As [`delta_group_f32`], and [`EmitError::BadOperand`] for an f32 state (its layout leaves no room for the raw rows).
pub fn delta_group_conv_f32(
    target: Target,
    width: u32,
    format: StateFormat,
    gate: OutputGate,
) -> Result<PtxKernel, EmitError> {
    build(
        target,
        width,
        format,
        DeltaGroupOutput::Final,
        gate,
        1,
        Road::Whole,
        true,
        PageStride::Packed,
    )
}

/// The dynamic shared memory of a [`delta_group_conv_f32`] block: [`delta_group_f32`]'s and the three arrays' raw
/// rows.
#[must_use]
pub const fn delta_group_conv_shared_bytes(format: StateFormat) -> u32 {
    delta_group_shared_bytes(format) + 3 * RAW_BYTES
}

/// The launch of [`delta_group_conv_f32`] for `seats` seats of `value_heads` heads: [`delta_group_launch_config`]'s
/// grid of one column part, with its shared memory.
#[must_use]
///
/// `None` past 2^31 rows (`seats * tokens`): the kernel's row is a signed 32-bit word (a halo row before a launch's
/// first is negative), widened to 64 bits before any product with the channels.
pub fn delta_group_conv_launch_config(
    format: StateFormat,
    seats: u32,
    tokens: u32,
    value_heads: u32,
) -> Option<LaunchConfig> {
    (format == StateFormat::F16 && u64::from(seats) * u64::from(tokens) <= i32::MAX as u64)
        .then(|| delta_group_launch_config(format, seats, value_heads, 1, DeltaGroupOutput::Final))
        .flatten()
        .map(|c| LaunchConfig {
            dynamic_shared_bytes: delta_group_conv_shared_bytes(format),
            ..c
        })
}

/// **The state-free part of [`delta_group_f32`], one group a block**: steps A0 to A3 of the same kernel, in the same
/// operations, for the group `ctaid.z` of seat `ctaid.y`, value head `ctaid.x`, every column of the head; then its
/// record ([`delta_group_record_bytes`]) written to `products`. Its parameters are [`delta_group_f32`]'s with
/// `products` after `out` (`z`, `norm`, `state`, `slots` and `out` unread). Launch:
/// [`delta_group_products_launch_config`].
///
/// # Errors
/// As [`delta_group_f32`].
pub fn delta_group_products_f32(
    target: Target,
    width: u32,
    format: StateFormat,
) -> Result<PtxKernel, EmitError> {
    build(
        target,
        width,
        format,
        DeltaGroupOutput::Raw,
        OutputGate::Silu,
        1,
        Road::Products,
        false,
        PageStride::Packed,
    )
}

/// **The chain of [`delta_group_f32`] over the records** [`delta_group_products_f32`] wrote: the state's chain (B),
/// the outputs and the state as [`delta_group_f32`] runs them, each group's record copied whole into shared memory
/// by `cp.async` while the group before it runs, so every operand of the chain is the byte the one kernel holds and
/// the rows and the state are its bits. Its parameters are [`delta_group_f32`]'s with `products` after `out`
/// (`conv_out`, `alpha`, `beta`, `dt_bias` and `a` unread). Launch: [`delta_group_chain_launch_config`].
///
/// # Errors
/// As [`delta_group_f32`].
pub fn delta_group_chain_f32(
    target: Target,
    width: u32,
    format: StateFormat,
    output: DeltaGroupOutput,
    gate: OutputGate,
) -> Result<PtxKernel, EmitError> {
    build(
        target,
        width,
        format,
        output,
        gate,
        1,
        Road::Chain,
        false,
        PageStride::Packed,
    )
}

/// **Diagnostic:** [`delta_group_f32`] with its forward substitution run `solve_passes` times a group (0: `X = R`, the
/// solve skipped, so the outputs are not the rule's; 2: run twice, the second pass starting from the first's values
/// times zero so it waits on them, which gives the same values but a negative zero), to measure the solve's share of
/// a group step. `1` is [`delta_group_f32`].
///
/// # Errors
/// As [`delta_group_f32`], and [`EmitError::BadOperand`] for more than two passes.
pub fn delta_group_f32_diagnostic(
    target: Target,
    width: u32,
    format: StateFormat,
    output: DeltaGroupOutput,
    gate: OutputGate,
    solve_passes: u32,
) -> Result<PtxKernel, EmitError> {
    if solve_passes > 2 {
        return Err(EmitError::BadOperand(
            "delta_group_f32_diagnostic: at most two solve passes",
        ));
    }
    build(
        target,
        width,
        format,
        output,
        gate,
        solve_passes,
        Road::Whole,
        false,
        PageStride::Packed,
    )
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn build(
    target: Target,
    width: u32,
    format: StateFormat,
    output: DeltaGroupOutput,
    gate: OutputGate,
    solve_passes: u32,
    road: Road,
    conv: bool,
    pages: PageStride,
) -> Result<PtxKernel, EmitError> {
    if conv
        && (format != StateFormat::F16 || road != Road::Whole || output != DeltaGroupOutput::Final)
    {
        return Err(EmitError::BadOperand(
            "delta_group_conv_f32: an f16 state, the one kernel and the final outputs",
        ));
    }
    if width != GROUP_STATE_WIDTH {
        return Err(EmitError::BadOperand(
            "delta_group_f32: the state width must be 128",
        ));
    }
    let tf32 = match format {
        StateFormat::F16 => false,
        StateFormat::F32 => true,
        StateFormat::Bf16 => {
            return Err(EmitError::BadOperand(
                "delta_group_f32: the state must be stored f16 or f32",
            ));
        }
    };
    let lay = if road == Road::Chain {
        chain_layout(tf32)
    } else {
        layout(tf32)
    };
    let record_bytes = delta_group_record_bytes(format);
    let finish = output == DeltaGroupOutput::Final;
    // `mma.m16n8k16` with f16 operands, `mma.m16n8k8` with TF32 operands, `cp.async` and the dynamic shared memory
    // they take are sm_80 and later: every target the backend builds for has them
    // a raw kernel reads no gate, so only a final one names it
    let gate_name = if finish { gate.suffix() } else { "" };
    let whole_name = format!(
        "delta_group_f32_w128{}{}{gate_name}{}",
        format.suffix(),
        if finish { "_final" } else { "_raw" },
        if solve_passes == 1 {
            String::new()
        } else {
            format!("_solve{solve_passes}")
        }
    );
    let name = match road {
        Road::Whole if conv => whole_name.replacen("delta_group_f32", "delta_group_conv_f32", 1),
        Road::Whole => whole_name,
        Road::Products => format!("delta_group_products_f32_w128{}", format.suffix()),
        Road::Chain => format!(
            "delta_group_chain_f32_w128{}{}{gate_name}",
            format.suffix(),
            if finish { "_final" } else { "_raw" }
        ),
    };
    let mut k = KernelBuilder::new(target, &name)?;
    k.exact_block([DELTA_GROUP_THREADS, 1, 1])?;
    // one block an SM (its shared memory allows no second): without it ptxas holds the TF32 road, and the fused
    // convolution's, to 128 registers for two blocks and spills
    if (tf32 || conv) && road != Road::Products {
        k.min_ctas(1);
    }
    k.shared(
        0,
        if road == Road::Products {
            delta_group_products_shared_bytes(format)
        } else if conv {
            delta_group_conv_shared_bytes(format)
        } else {
            lay.bytes
        },
    );
    let rows_name = if conv { "mixed" } else { "conv_out" };
    for name in [
        rows_name, "z", "alpha", "beta", "dt_bias", "a", "norm", "state", "slots", "out",
    ] {
        k.param(name, ArgKind::Ptr)?;
    }
    if road != Road::Whole {
        k.param("products", ArgKind::Ptr)?;
    }
    if conv {
        k.param("window", ArgKind::Ptr)?;
        k.param("weights", ArgKind::Ptr)?;
    }
    for name in ["value_heads", "key_heads", "m", "tokens", "coef_stride"] {
        k.param(name, ArgKind::U32)?;
    }
    if conv {
        k.param("from_window", ArgKind::U32)?;
    }
    for name in ["eps", "scale"] {
        k.param(name, ArgKind::F32)?;
    }
    let (conv_out, z, alpha, beta, dt_bias, a_in, norm, state, slots, out) = (
        k.ld_param(rows_name)?,
        k.ld_param("z")?,
        k.ld_param("alpha")?,
        k.ld_param("beta")?,
        k.ld_param("dt_bias")?,
        k.ld_param("a")?,
        k.ld_param("norm")?,
        k.ld_param("state")?,
        k.ld_param("slots")?,
        k.ld_param("out")?,
    );
    let (vh, kh, tokens, coef_stride) = (
        k.ld_param("value_heads")?,
        k.ld_param("key_heads")?,
        k.ld_param("tokens")?,
        k.ld_param("coef_stride")?,
    );
    let (eps, scale) = (k.ld_param("eps")?, k.ld_param("scale")?);
    let products = if road == Road::Whole {
        None
    } else {
        Some(k.ld_param("products")?)
    };
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let rd = |b: &mut KernelBuilder| b.reg(RegClass::B64);
    let f = |b: &mut KernelBuilder| b.reg(RegClass::F32);
    let p = |b: &mut KernelBuilder| b.reg(RegClass::Pred);
    let quad = |b: &mut KernelBuilder| [f(b), f(b), f(b), f(b)];
    let word4 = |b: &mut KernelBuilder| [r(b), r(b), r(b), r(b)];
    let (tid, lane, wid, gq, tq, head, seat, kq) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (key_span, channels, q_off, v_off, seat_row, sbase, tmp, slot_id) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (base, base_next, ad) = (r(&mut k), r(&mut k), rd(&mut k));
    let (parts, cols, vbase) = (r(&mut k), r(&mut k), r(&mut k));
    let (is_u, idle, value_in_part, bad) = (p(&mut k), p(&mut k), p(&mut k), p(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("shr.u32 {gq}, {lane}, 2;"));
    k.line(format!("and.b32 {tq}, {lane}, 3;"));
    k.line(format!("mov.u32 {head}, %ctaid.x;"));
    k.line(format!("mov.u32 {seat}, %ctaid.y;"));
    // the column parts: 1, 2 or 4 (1 alone where the norm is written), part `ctaid.z` holding columns
    // `vbase .. vbase + cols`
    // the state-free part is the whole head's: one part, `ctaid.z` its group
    if road == Road::Products {
        k.line(format!("mov.u32 {parts}, 1;"));
    } else {
        k.line(format!("mov.u32 {parts}, %nctaid.z;"));
    }
    k.line(format!("mov.u32 {tmp}, 4;"));
    k.line(format!("rem.u32 {tmp}, {tmp}, {parts};"));
    k.line(format!("setp.ne.u32 {bad}, {tmp}, 0;"));
    if finish {
        let several = p(&mut k);
        k.line(format!("setp.ne.u32 {several}, {parts}, 1;"));
        k.line(format!("or.pred {bad}, {bad}, {several};"));
    }
    k.line(format!("@{bad} trap;"));
    k.line(format!("mov.u32 {cols}, {GROUP_STATE_WIDTH};"));
    k.line(format!("div.u32 {cols}, {cols}, {parts};"));
    if road == Road::Products {
        k.line(format!("mov.u32 {vbase}, 0;"));
    } else {
        k.line(format!("mov.u32 {vbase}, %ctaid.z;"));
    }
    k.line(format!("mul.lo.u32 {vbase}, {vbase}, {cols};"));
    k.line(format!("shl.b32 {tmp}, {lane}, 2;"));
    k.line(format!("sub.u32 {tmp}, {tmp}, {vbase};"));
    k.line(format!("setp.lt.u32 {value_in_part}, {tmp}, {cols};"));
    // a chain warp holds 16 of the part's columns; the others run the column-free work only
    k.line(format!("shl.b32 {tmp}, {wid}, 4;"));
    k.line(format!("setp.ge.u32 {idle}, {tmp}, {cols};"));
    // the TF32 chain over a part of 32 columns runs on four warps: warps 0 and 1 the U products and the state's
    // update, warps 2 and 3 the outputs' products and the same update of their own copy of the state (warp w holds
    // the columns of warp w & 1); every value is computed by the one-warp chain's instructions
    let column_warp = r(&mut k);
    k.line(format!("mov.u32 {column_warp}, {wid};"));
    let roles = (road == Road::Chain && tf32).then(|| {
        let (paired, x_role, u_role) = (p(&mut k), p(&mut k), p(&mut k));
        k.line(format!("setp.eq.u32 {paired}, {cols}, 32;"));
        k.line(format!("@{paired} and.b32 {column_warp}, {wid}, 1;"));
        k.line(format!("@{paired} setp.ge.u32 {idle}, {wid}, 4;"));
        k.line(format!("setp.ge.u32 {x_role}, {wid}, 2;"));
        k.line(format!("and.pred {x_role}, {x_role}, {paired};"));
        k.line(format!("and.pred {x_role}, {x_role}, !{idle};"));
        k.line(format!("setp.lt.u32 {u_role}, {wid}, 2;"));
        k.line(format!("and.pred {u_role}, {u_role}, {paired};"));
        (x_role, u_role)
    });
    k.line(format!("rem.u32 {kq}, {head}, {kh};"));
    k.line(format!("mul.lo.u32 {key_span}, {kh}, {GROUP_STATE_WIDTH};"));
    k.line(format!("shl.b32 {channels}, {key_span}, 1;"));
    k.line(format!(
        "mad.lo.u32 {channels}, {vh}, {GROUP_STATE_WIDTH}, {channels};"
    ));
    k.line(format!("mov.u32 {sbase}, smem;"));
    k.line(format!("mul.lo.u32 {seat_row}, {seat}, {tokens};"));
    k.line(format!("setp.lt.u32 {is_u}, {tid}, 128;"));
    // the first element of key head `kq`'s query row and of value head `head`'s value row
    k.line(format!("mul.lo.u32 {q_off}, {kq}, {GROUP_STATE_WIDTH};"));
    k.line(format!("shl.b32 {tmp}, {key_span}, 1;"));
    k.line(format!(
        "mad.lo.u32 {v_off}, {head}, {GROUP_STATE_WIDTH}, {tmp};"
    ));
    let stage = Stage {
        tid,
        wid,
        lane,
        head,
        tokens,
        channels,
        key_span,
        q_off,
        v_off,
        seat_row,
        coef_stride,
        conv_out,
        alpha,
        beta,
        sbase,
        value_in_part,
    };
    // a seat's groups and the first record's place (the records' roads)
    let groups = r(&mut k);
    if road != Road::Whole {
        k.line(format!("add.u32 {groups}, {tokens}, {};", G - 1));
        k.line(format!("shr.u32 {groups}, {groups}, 4;"));
    }
    let group = r(&mut k);
    // the products' items: `[seat][group][head]`, item `ctaid.x` first, then every `nctaid.x`-th
    let (item, items, next_item) = (r(&mut k), r(&mut k), r(&mut k));
    let next = Stage {
        head: r(&mut k),
        q_off: r(&mut k),
        v_off: r(&mut k),
        seat_row: r(&mut k),
        ..stage
    };
    let (next_seat, next_group, next_kq, next_base) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    // the products' two value stages: the item's at `v_shift` past `stage_v`, the next item's at the other
    let (v_shift, next_v_shift) = (r(&mut k), r(&mut k));
    let more_items = p(&mut k);
    // item `it` to its head, seat, group, key head, row offsets and first token
    let decode =
        |k: &mut KernelBuilder,
         it: Reg,
         (h, st, grp, q, qo, vo, sr, b): (Reg, Reg, Reg, Reg, Reg, Reg, Reg, Reg)| {
            k.line(format!("rem.u32 {h}, {it}, {vh};"));
            k.line(format!("div.u32 {st}, {it}, {vh};"));
            k.line(format!("rem.u32 {grp}, {st}, {groups};"));
            k.line(format!("div.u32 {st}, {st}, {groups};"));
            k.line(format!("rem.u32 {q}, {h}, {kh};"));
            k.line(format!("mul.lo.u32 {qo}, {q}, {GROUP_STATE_WIDTH};"));
            k.line(format!("shl.b32 {vo}, {key_span}, 1;"));
            k.line(format!("mad.lo.u32 {vo}, {h}, {GROUP_STATE_WIDTH}, {vo};"));
            k.line(format!("mul.lo.u32 {sr}, {st}, {tokens};"));
            k.line(format!("shl.b32 {b}, {grp}, 4;"));
        };
    let record_of = |k: &mut KernelBuilder, group: Reg| {
        emit_record_at(
            k,
            products.expect("a records' road"),
            (seat, groups, vh, head),
            group,
            record_bytes,
        )
    };
    // the fused convolution's raw rows (its window, slot, weights and places are read where they are used: registers
    // kept across the kernel for them spill)
    let raw = conv.then_some(RawStage { at: lay.bytes });
    let raw_stage = raw;
    match road {
        Road::Whole => {
            k.line(format!("mov.u32 {base}, 0;"));
            emit_stage(&mut k, &lay, &stage, base, None, raw_stage);
        }
        Road::Products => {
            let seats = k.ld_param("m")?;
            k.line(format!("mul.lo.u32 {items}, {seats}, {groups};"));
            k.line(format!("mul.lo.u32 {items}, {items}, {vh};"));
            k.line(format!("mov.u32 {item}, %ctaid.x;"));
            k.line(format!("mov.u32 {v_shift}, 0;"));
            decode(
                &mut k,
                item,
                (head, seat, group, kq, q_off, v_off, seat_row, base),
            );
            emit_stage(&mut k, &lay, &stage, base, None, None);
        }
        Road::Chain => {
            k.line(format!("mov.u32 {base}, 0;"));
            k.line(format!("mov.u32 {group}, 0;"));
            let src = record_of(&mut k, group);
            emit_record_fetch(&mut k, tid, src, sbase, record_bytes);
        }
    }
    let (dtb, aa) = (f(&mut k), f(&mut k));
    k.line(format!("mad.wide.u32 {ad}, {head}, 4, {dt_bias};"));
    k.line(format!("ld.global.f32 {dtb}, [{ad}];"));
    k.line(format!("mad.wide.u32 {ad}, {head}, 4, {a_in};"));
    k.line(format!("ld.global.f32 {aa}, [{ad}];"));
    let zero = quad(&mut k);
    for z in zero {
        k.line(format!("mov.b32 {z}, 0f00000000;"));
    }
    // the gains of lane l's values l + 32i
    let gain = quad(&mut k);
    if finish {
        k.line(format!("mad.wide.u32 {ad}, {lane}, 4, {norm};"));
        for (i, g) in gain.iter().enumerate() {
            k.line(format!("ld.global.f32 {g}, [{ad}+{}];", 128 * i));
        }
    }

    // ---- the state, as the A fragments of Sᵀ: warp w's values v0 = vbase + 16w ----
    // f16: sreg[ks] = keys 16ks .. 16ks + 16, a0 = {S[k0 + 2tq][v0 + g], S[k0 + 2tq + 1][v0 + g]}, a1 the same at
    // value v0 + g + 8, a2 and a3 at key + 8. TF32: sreg[ks] = keys 8ks .. 8ks + 8, a0 = S[k0 + 2tq][v0 + g],
    // a1 = S[k0 + 2tq][v0 + g + 8], a2 = S[k0 + 2tq + 1][v0 + g], a3 = S[k0 + 2tq + 1][v0 + g + 8].
    let steps = if tf32 { 16 } else { 8 };
    let sreg: Vec<[Reg; 4]> = (0..steps)
        .map(|_| if tf32 { quad(&mut k) } else { word4(&mut k) })
        .collect();
    let bytes = format.bytes();
    let sp = rd(&mut k);
    k.line(format!("mad.wide.u32 {ad}, {seat}, 4, {slots};"));
    k.line(format!("ld.global.u32 {slot_id}, [{ad}];"));
    let state = emit_page(&mut k, pages, slot_id, state);
    k.line(format!("mad.lo.u32 {tmp}, {slot_id}, {vh}, {head};"));
    k.line(format!(
        "mul.wide.u32 {sp}, {tmp}, {};",
        GROUP_STATE_WIDTH * GROUP_STATE_WIDTH * bytes
    ));
    k.line(format!("add.u64 {sp}, {sp}, {state};"));
    let v0g = r(&mut k);
    k.line(format!("shl.b32 {v0g}, {column_warp}, 4;"));
    k.line(format!("add.u32 {v0g}, {v0g}, {gq};"));
    k.line(format!("add.u32 {v0g}, {v0g}, {vbase};"));
    k.line(format!(
        "mul.lo.u32 {tmp}, {tq}, {};",
        2 * GROUP_STATE_WIDTH
    ));
    k.line(format!("add.u32 {tmp}, {tmp}, {v0g};"));
    k.line(format!("mul.wide.u32 {ad}, {tmp}, {bytes};"));
    k.line(format!("add.u64 {sp}, {sp}, {ad};"));
    // the byte offset of fragment value (step, part, half) from the thread's own element
    let state_offset = |ks: u32, part: u32, half: u32| -> u32 {
        let (key, value) = if tf32 {
            (
                8 * ks + u32::from(part >= 2),
                if part % 2 == 1 { 8 } else { 0 },
            )
        } else {
            (
                16 * ks + if part >= 2 { 8 } else { 0 } + half,
                if part % 2 == 1 { 8 } else { 0 },
            )
        };
        (key * GROUP_STATE_WIDTH + value) * bytes
    };
    if road == Road::Products {
        k.line("bra.uni state_loaded;");
    } else {
        k.line(format!("@{idle} bra state_loaded;"));
    }
    {
        let (lo, hi) = (k.reg(RegClass::B16), k.reg(RegClass::B16));
        for (ks, regs) in sreg.iter().enumerate() {
            for (part, s) in regs.iter().enumerate() {
                let (ks, part) = (ks as u32, part as u32);
                if tf32 {
                    k.line(format!(
                        "ld.global.f32 {s}, [{sp}+{}];",
                        state_offset(ks, part, 0)
                    ));
                } else {
                    k.line(format!(
                        "ld.global.b16 {lo}, [{sp}+{}];",
                        state_offset(ks, part, 0)
                    ));
                    k.line(format!(
                        "ld.global.b16 {hi}, [{sp}+{}];",
                        state_offset(ks, part, 1)
                    ));
                    k.line(format!("mov.b32 {s}, {{{lo}, {hi}}};"));
                }
            }
        }
    }
    k.label("state_loaded")?;

    // ---- per-thread shared addresses ----
    // (t, s) of the 16 × 16 per-group matrices: thread tid is t = tid / 16, s = tid % 16
    let (ts_t, ts_s) = (r(&mut k), r(&mut k));
    k.line(format!("shr.u32 {ts_t}, {tid}, 4;"));
    k.line(format!("and.b32 {ts_s}, {tid}, 15;"));
    // warp w's two tokens 2w, 2w + 1; lane l's keys 4l .. 4l + 4 (f16: in a permuted row, the pairs at `pair0`,
    // `pair0 + 8`; TF32: natural, at 16l)
    let tok0 = r(&mut k);
    k.line(format!("shl.b32 {tok0}, {wid}, 1;"));
    let pair0 = r(&mut k);
    if tf32 {
        k.line(format!("shl.b32 {pair0}, {lane}, 4;"));
    } else {
        k.line(format!("shl.b32 {tmp}, {lane}, 2;"));
        emit_slot(&mut k, pair0, tmp);
        k.line(format!("shl.b32 {pair0}, {pair0}, 1;"));
    }
    let col = r(&mut k);
    k.line(format!("and.b32 {col}, {tid}, 127;"));
    let col_slot = r(&mut k);
    if tf32 {
        k.line(format!("shl.b32 {col_slot}, {col}, 1;"));
    } else {
        emit_slot(&mut k, col_slot, col);
    }
    let s_slot = r(&mut k);
    if tf32 {
        k.line(format!("shl.b32 {s_slot}, {ts_s}, 1;"));
    } else {
        emit_slot(&mut k, s_slot, ts_s);
    }
    let op = lay.op_pitch;
    let pp = lay.pair_pitch;
    let qh_row = emit_addr(&mut k, sbase, lay.qh, &[(tok0, op), (pair0, 1)]);
    let kh_row = emit_addr(&mut k, sbase, lay.kh, &[(tok0, op), (pair0, 1)]);
    let qb_row = emit_addr(&mut k, sbase, lay.qb, &[(tok0, op), (pair0, 1)]);
    let kf_row = emit_addr(&mut k, sbase, lay.kf, &[(tok0, lay.kf_pitch), (lane, 16)]);
    let stage_q = emit_addr(&mut k, sbase, lay.stage_q, &[(tok0, ROW_PITCH), (lane, 16)]);
    let ts_sq = emit_addr(&mut k, sbase, 0, &[(ts_t, SQ_PITCH), (ts_s, 4)]);
    // f16 elements are two bytes, TF32 four: the slot registers hold element positions doubled on the TF32 road
    let p_ts = emit_addr(&mut k, sbase, lay.p, &[(ts_t, pp), (s_slot, 2)]);
    // fragment rows: row g, the 8-byte pair of word 2 tq
    let frag_kh = emit_addr(&mut k, sbase, lay.kh, &[(gq, op), (tq, 8)]);
    let frag_qh = emit_addr(&mut k, sbase, lay.qh, &[(gq, op), (tq, 8)]);
    let frag_wh = emit_addr(&mut k, sbase, lay.wh, &[(gq, op), (tq, 8)]);
    let frag_qb = emit_addr(&mut k, sbase, lay.qb, &[(gq, op), (tq, 8)]);
    let frag_p = emit_addr(&mut k, sbase, lay.p, &[(gq, pp), (tq, 8)]);
    let frag_kct = emit_addr(&mut k, sbase, lay.kct, &[(gq, pp), (tq, 8)]);
    let tq2 = r(&mut k);
    k.line(format!("shl.b32 {tq2}, {tq}, 1;"));
    let frag_uh = emit_addr(&mut k, sbase, lay.uh, &[(tq2, U_PITCH), (v0g, 4)]);
    let frag_sq = emit_addr(&mut k, sbase, 0, &[(gq, SQ_PITCH), (tq2, 4)]);
    let solve_u = emit_addr(&mut k, sbase, lay.uh, &[(col, 4)]);
    let solve_w = emit_addr(&mut k, sbase, lay.wh, &[(col_slot, 2)]);
    let solve_kf = emit_addr(&mut k, sbase, lay.kf, &[(col, 4)]);
    let solve_v_first = emit_addr(&mut k, sbase, lay.stage_v, &[(col, 4)]);
    let solve_v = if road == Road::Products {
        r(&mut k)
    } else {
        solve_v_first
    };
    let kct_row = emit_addr(&mut k, sbase, lay.kct, &[(col, pp)]);
    // the store pass: warp w's tokens 2w, 2w + 1, lane l's values l + 32i
    let out_uh = emit_addr(&mut k, sbase, lay.uh, &[(tok0, U_PITCH), (lane, 4)]);
    let in_part: [Reg; 4] = [p(&mut k), p(&mut k), p(&mut k), p(&mut k)];
    for (i, pred) in in_part.iter().enumerate() {
        k.line(format!("mov.u32 {tmp}, {};", 32 * i));
        k.line(format!("sub.u32 {tmp}, {tmp}, {vbase};"));
        k.line(format!("setp.lt.u32 {pred}, {tmp}, {cols};"));
    }
    let skip = p(&mut k);
    let live = p(&mut k);
    let row_wide = rd(&mut k);
    // the byte offset (64 bits) of token tok0 + j of the group at `base`, value `lane` (z and out share it): the row
    // in 32 bits, its element `(row * vh + head) * 128 + lane` in 64, so an element past 2^32 is not wrapped
    let emit_row_index = |k: &mut KernelBuilder, j: u32, (row, at): (Reg, Reg), live_j: Reg| {
        k.line(format!("add.u32 {row}, {tok0}, {j};"));
        k.line(format!("add.u32 {row}, {row}, {base};"));
        k.line(format!("setp.lt.u32 {live_j}, {row}, {tokens};"));
        k.line(format!("add.u32 {row}, {row}, {seat_row};"));
        k.line(format!("mul.wide.u32 {at}, {row}, {vh};"));
        k.line(format!("cvt.u64.u32 {row_wide}, {head};"));
        k.line(format!("add.u64 {at}, {at}, {row_wide};"));
        k.line(format!(
            "shl.b64 {at}, {at}, {};",
            GROUP_STATE_WIDTH.trailing_zeros()
        ));
        k.line(format!("cvt.u64.u32 {row_wide}, {lane};"));
        k.line(format!("add.u64 {at}, {at}, {row_wide};"));
        k.line(format!("shl.b64 {at}, {at}, 2;"));
    };
    let zv: [[Reg; 4]; 2] = [quad(&mut k), quad(&mut k)];

    k.label("group_loop")?;
    // the chain's record buffer for this group: buffer (group % 2), `record_bytes` past the first
    let shift = r(&mut k);
    if road == Road::Chain {
        k.line(format!("and.b32 {shift}, {base}, {G};"));
        k.line(format!("setp.ne.u32 {skip}, {shift}, 0;"));
        k.line(format!("selp.b32 {shift}, {record_bytes}, 0, {skip};"));
    }
    let shifted = |k: &mut KernelBuilder, at: Reg| {
        let x = k.reg(RegClass::B32);
        k.line(format!("add.u32 {x}, {at}, {shift};"));
        x
    };
    let chain_at = if road == Road::Chain {
        ChainAddresses {
            frag_wh: shifted(&mut k, frag_wh),
            frag_qb: shifted(&mut k, frag_qb),
            frag_uh: shifted(&mut k, frag_uh),
            frag_p: shifted(&mut k, frag_p),
            frag_kct: shifted(&mut k, frag_kct),
            sbase: shifted(&mut k, sbase),
        }
    } else {
        ChainAddresses {
            frag_wh,
            frag_qb,
            frag_uh,
            frag_p,
            frag_kct,
            sbase,
        }
    };
    let out_at = if road == Road::Chain {
        shifted(&mut k, out_uh)
    } else {
        out_uh
    };
    // the gates of this thread's two output rows, loaded now and read after the chain
    if finish {
        let (idx, live_j) = ((r(&mut k), rd(&mut k)), p(&mut k));
        let zw = rd(&mut k);
        for (j, regs) in zv.iter().enumerate() {
            emit_row_index(&mut k, j as u32, idx, live_j);
            k.line(format!("add.u64 {zw}, {}, {z};", idx.1));
            for (i, zr) in regs.iter().enumerate() {
                k.line(format!("mov.b32 {zr}, 0f00000000;"));
                k.line(format!("@{live_j} ld.global.f32 {zr}, [{zw}+{}];", 128 * i));
            }
        }
    }
    // the group's raw rows are in the stage
    k.line("cp.async.wait_all;");
    k.line("bar.sync 0;");
    if let Some(stage_raw) = &raw {
        // the fused convolution: the group's sixteen rows of each array from its raw rows, `conv_silu_chunk_f32`'s
        // instructions, a row past `tokens` zero; then the stage holds what `conv_out`'s copies held
        let (acc, v, term, neg) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k));
        let (row, tok) = (r(&mut k), r(&mut k));
        let live = p(&mut k);
        let (c, rowoff, wad, weights) = (
            r(&mut k),
            r(&mut k),
            k.reg(RegClass::B64),
            k.reg(RegClass::B64),
        );
        let taps = quad(&mut k);
        k.line(format!("ld.param.u64 {weights}, [weights];"));
        k.line(format!("shr.u32 {row}, {tid}, 7;"));
        k.line(format!("and.b32 {c}, {tid}, 127;"));
        // this thread's first row and channel in a `[rows][128]` f32 array
        k.line(format!("mul.lo.u32 {rowoff}, {row}, {ROW_PITCH};"));
        k.line(format!("mad.lo.u32 {rowoff}, {c}, 4, {rowoff};"));
        k.line(format!("add.u32 {rowoff}, {rowoff}, {sbase};"));
        for arr in 0..3u32 {
            // the array's channel: queries at `q_off`, keys `key_span` past them, values at `v_off`
            match arr {
                0 => k.line(format!("add.u32 {tok}, {q_off}, {c};")),
                1 => {
                    k.line(format!("add.u32 {tok}, {q_off}, {c};"));
                    k.line(format!("add.u32 {tok}, {tok}, {key_span};"))
                }
                _ => k.line(format!("add.u32 {tok}, {v_off}, {c};")),
            };
            k.line(format!("mul.lo.u32 {tok}, {tok}, {CONV_TAPS};"));
            k.line(format!("mad.wide.u32 {wad}, {tok}, 4, {weights};"));
            for (tap, wt) in taps.iter().enumerate() {
                k.line(format!("ld.global.nc.f32 {wt}, [{wad}+{}];", 4 * tap));
            }
            for ii in 0..G / 2 {
                let raw_at = stage_raw.at + arr * RAW_BYTES + 2 * ii * ROW_PITCH;
                k.line(format!("mov.b32 {acc}, 0f00000000;"));
                for (tap, wt) in taps.iter().enumerate() {
                    k.line(format!(
                        "ld.shared.f32 {v}, [{rowoff}+{}];",
                        raw_at + tap as u32 * ROW_PITCH
                    ));
                    k.line(format!("mul.rn.f32 {term}, {v}, {wt};"));
                    k.line(format!("add.rn.f32 {acc}, {acc}, {term};"));
                }
                k.line(format!("neg.f32 {neg}, {acc};"));
                let e = emit_exp(&mut k, neg);
                k.line(format!("add.rn.f32 {e}, {e}, 0f3F800000;"));
                k.line(format!("div.rn.f32 {e}, 0f3F800000, {e};"));
                k.line(format!("mul.rn.f32 {acc}, {acc}, {e};"));
                k.line(format!("add.u32 {tok}, {base}, {row};"));
                k.line(format!("add.u32 {tok}, {tok}, {};", 2 * ii));
                k.line(format!("setp.lt.u32 {live}, {tok}, {tokens};"));
                k.line(format!("selp.f32 {acc}, {acc}, 0f00000000, {live};"));
                k.line(format!(
                    "st.shared.f32 [{rowoff}+{}], {acc};",
                    lay.stage_q + arr * G * ROW_PITCH + 2 * ii * ROW_PITCH
                ));
            }
        }
        k.line("bar.sync 0;");
    }
    if road == Road::Products {
        k.line(format!("add.u32 {solve_v}, {solve_v_first}, {v_shift};"));
        k.line(format!("mad.wide.u32 {ad}, {head}, 4, {dt_bias};"));
        k.line(format!("ld.global.f32 {dtb}, [{ad}];"));
        k.line(format!("mad.wide.u32 {ad}, {head}, 4, {a_in};"));
        k.line(format!("ld.global.f32 {aa}, [{ad}];"));
    }

    if road != Road::Chain {
        // ---- A0: the gates (threads below 16) and the norms (warp w: tokens 2w, 2w + 1) ----
        k.line(format!("setp.ge.u32 {skip}, {tid}, {G};"));
        k.line(format!("@{skip} bra gates_done;"));
        {
            let (al, be, x, sp_v, gl, nb, bs) = (
                f(&mut k),
                f(&mut k),
                f(&mut k),
                f(&mut k),
                f(&mut k),
                f(&mut k),
                f(&mut k),
            );
            k.line(format!("shl.b32 {tmp}, {tid}, 2;"));
            k.line(format!("add.u32 {tmp}, {tmp}, {sbase};"));
            k.line(format!("ld.shared.f32 {al}, [{tmp}+{}];", lay.stage_alpha));
            k.line(format!("ld.shared.f32 {be}, [{tmp}+{}];", lay.stage_beta));
            k.line(format!("add.rn.f32 {x}, {al}, {dtb};"));
            let ex = emit_exp(&mut k, x);
            k.line(format!("add.rn.f32 {ex}, {ex}, 0f3F800000;"));
            let lnv = emit_ln(&mut k, ex);
            let big = p(&mut k);
            k.line(format!(
                "setp.gt.f32 {big}, {x}, 0f{:08X};",
                SOFTPLUS_LINEAR.to_bits()
            ));
            k.line(format!("selp.f32 {sp_v}, {x}, {lnv}, {big};"));
            k.line(format!("mul.rn.f32 {gl}, {sp_v}, {aa};"));
            k.line(format!("neg.f32 {nb}, {be};"));
            let eb = emit_exp(&mut k, nb);
            k.line(format!("add.rn.f32 {eb}, {eb}, 0f3F800000;"));
            k.line(format!("div.rn.f32 {bs}, 0f3F800000, {eb};"));
            // a padded token: log-decay zero (a decay of one) and beta zero
            let tok = r(&mut k);
            k.line(format!("add.u32 {tok}, {base}, {tid};"));
            k.line(format!("setp.lt.u32 {live}, {tok}, {tokens};"));
            k.line(format!("selp.f32 {gl}, {gl}, 0f00000000, {live};"));
            k.line(format!("selp.f32 {bs}, {bs}, 0f00000000, {live};"));
            k.line(format!("st.shared.f32 [{tmp}+{}], {gl};", lay.log));
            k.line(format!("st.shared.f32 [{tmp}+{}], {bs};", lay.beta));
        }
        k.label("gates_done")?;
        // the L2 norms: a lane's four squares added in order, then the butterfly (every lane holds the same total)
        let qn: [[Reg; 4]; 2] = [quad(&mut k), quad(&mut k)];
        let kn: [[Reg; 4]; 2] = [quad(&mut k), quad(&mut k)];
        {
            let (acc, sq, other, inv) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k));
            let (bits, other_bits) = (r(&mut k), r(&mut k));
            let (hp0, hp1) = (r(&mut k), r(&mut k));
            let raw = quad(&mut k);
            for i in 0..2u32 {
                for (normed, is_q) in [(qn[i as usize], true), (kn[i as usize], false)] {
                    let at = i * ROW_PITCH + if is_q { 0 } else { lay.stage_k - lay.stage_q };
                    k.line(format!(
                        "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{stage_q}+{at}];",
                        raw[0], raw[1], raw[2], raw[3]
                    ));
                    k.line(format!("mul.rn.f32 {acc}, {}, {};", raw[0], raw[0]));
                    for e in raw.iter().skip(1) {
                        k.line(format!("mul.rn.f32 {sq}, {e}, {e};"));
                        k.line(format!("add.rn.f32 {acc}, {acc}, {sq};"));
                    }
                    for offset in [16, 8, 4, 2, 1] {
                        k.line(format!("mov.b32 {bits}, {acc};"));
                        k.line(format!(
                            "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
                        ));
                        k.line(format!("mov.b32 {other}, {other_bits};"));
                        k.line(format!("add.rn.f32 {acc}, {acc}, {other};"));
                    }
                    k.line(format!("sqrt.rn.f32 {inv}, {acc};"));
                    k.line(format!("max.f32 {inv}, {inv}, {eps};"));
                    k.line(format!("div.rn.f32 {inv}, 0f3F800000, {inv};"));
                    for (dst, src) in normed.iter().zip(raw) {
                        k.line(format!("mul.rn.f32 {dst}, {src}, {inv};"));
                        if is_q {
                            k.line(format!("mul.rn.f32 {dst}, {dst}, {scale};"));
                        }
                    }
                    let row = if is_q { qh_row } else { kh_row };
                    if tf32 {
                        // the TF32 road keeps the `f32` rows and rounds them at each product's load
                        k.line(format!(
                            "st.shared.v4.f32 [{row}+{}], {{{}, {}, {}, {}}};",
                            i * op,
                            normed[0],
                            normed[1],
                            normed[2],
                            normed[3]
                        ));
                    } else {
                        emit_pack(&mut k, hp0, normed[0], normed[1]);
                        emit_pack(&mut k, hp1, normed[2], normed[3]);
                        k.line(format!("st.shared.b32 [{row}+{}], {hp0};", i * op));
                        k.line(format!("st.shared.b32 [{row}+{}], {hp1};", i * op + 8));
                        if !is_q {
                            k.line(format!(
                                "st.shared.v4.f32 [{kf_row}+{}], {{{}, {}, {}, {}}};",
                                i * ROW_PITCH,
                                normed[0],
                                normed[1],
                                normed[2],
                                normed[3]
                            ));
                        }
                    }
                }
            }
        }
        k.line("bar.sync 0;");
        // the products: the next item's raw rows, copied under this item's A1 to A3 and its record (the queries, keys and
        // coefficients are read no more in this item; its values go to the other value stage)
        if road == Road::Products {
            k.line(format!("mov.u32 {next_item}, %nctaid.x;"));
            k.line(format!("add.u32 {next_item}, {next_item}, {item};"));
            k.line(format!("setp.lt.u32 {more_items}, {next_item}, {items};"));
            k.line(format!("@!{more_items} bra no_next_item;"));
            decode(
                &mut k,
                next_item,
                (
                    next.head,
                    next_seat,
                    next_group,
                    next_kq,
                    next.q_off,
                    next.v_off,
                    next.seat_row,
                    next_base,
                ),
            );
            k.line(format!(
                "sub.u32 {next_v_shift}, {}, {v_shift};",
                lay.bytes - lay.stage_v
            ));
            emit_stage(&mut k, &lay, &next, next_base, Some(next_v_shift), None);
            k.label("no_next_item")?;
        }

        // ---- A1: the cumulated log-decays and the decay ratios (thread (t, s)); K Kᵀ (warp 0) and Q Kᵀ (warp 1) ----
        let d_ts = f(&mut k);
        {
            let (cum_t, cum_s, cum_all, arg) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k));
            let (pt, ps) = (p(&mut k), p(&mut k));
            let logs = [quad(&mut k), quad(&mut k), quad(&mut k), quad(&mut k)];
            for (q4, regs) in logs.iter().enumerate() {
                k.line(format!(
                    "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{sbase}+{}];",
                    regs[0],
                    regs[1],
                    regs[2],
                    regs[3],
                    lay.log + 16 * q4 as u32
                ));
            }
            for c in [cum_t, cum_s, cum_all] {
                k.line(format!("mov.b32 {c}, 0f00000000;"));
            }
            for (u, gu) in logs.iter().flatten().enumerate() {
                k.line(format!("setp.ge.u32 {pt}, {ts_t}, {u};"));
                k.line(format!("setp.ge.u32 {ps}, {ts_s}, {u};"));
                k.line(format!("@{pt} add.rn.f32 {cum_t}, {cum_t}, {gu};"));
                k.line(format!("@{ps} add.rn.f32 {cum_s}, {cum_s}, {gu};"));
                k.line(format!("add.rn.f32 {cum_all}, {cum_all}, {gu};"));
            }
            k.line(format!("sub.rn.f32 {arg}, {cum_t}, {cum_s};"));
            let d = emit_exp(&mut k, arg);
            k.line(format!("mov.b32 {d_ts}, {d};"));
            // b_t = exp(g_t), c_t = exp(g_15 - g_t), by the threads with s = 0
            k.line(format!("setp.ne.u32 {skip}, {ts_s}, 0;"));
            k.line(format!("@{skip} bra decays_done;"));
            let bt = emit_exp(&mut k, cum_t);
            k.line(format!("sub.rn.f32 {arg}, {cum_all}, {cum_t};"));
            let ct = emit_exp(&mut k, arg);
            k.line(format!("shl.b32 {tmp}, {ts_t}, 2;"));
            k.line(format!("add.u32 {tmp}, {tmp}, {sbase};"));
            k.line(format!("st.shared.f32 [{tmp}+{}], {bt};", lay.b));
            k.line(format!("st.shared.f32 [{tmp}+{}], {ct};", lay.c));
            k.label("decays_done")?;
        }
        {
            // warp 0: K Kᵀ, warp 1: (q) Kᵀ; [16 tokens] x [16 tokens] over 128 keys, a k step a C = 0 instruction
            let (arow, dst) = (r(&mut k), r(&mut k));
            let first = p(&mut k);
            k.line(format!("setp.gt.u32 {skip}, {wid}, 1;"));
            k.line(format!("@{skip} bra products_done;"));
            k.line(format!("setp.eq.u32 {first}, {wid}, 0;"));
            k.line(format!("selp.b32 {arow}, {frag_kh}, {frag_qh}, {first};"));
            k.line(format!("selp.b32 {dst}, {}, {}, {first};", lay.kk, lay.qk));
            k.line(format!("add.u32 {dst}, {dst}, {frag_sq};"));
            let acc = [quad(&mut k), quad(&mut k)];
            let tmp4 = quad(&mut k);
            let (a4, b2) = (word4(&mut k), [r(&mut k), r(&mut k)]);
            let (fa, fb) = (quad(&mut k), [f(&mut k), f(&mut k)]);
            for ks in 0..steps {
                let at = 32 * ks;
                if tf32 {
                    // (a0, a2) from row g, (a1, a3) from row g + 8, rounded as they are read
                    k.line(format!(
                        "ld.shared.v2.f32 {{{}, {}}}, [{arow}+{at}];",
                        fa[0], fa[2]
                    ));
                    k.line(format!(
                        "ld.shared.v2.f32 {{{}, {}}}, [{arow}+{}];",
                        fa[1],
                        fa[3],
                        at + 8 * op
                    ));
                    for (d, x) in a4.iter().zip(fa) {
                        emit_tf32(&mut k, *d, x);
                    }
                } else {
                    k.line(format!(
                        "ld.shared.v2.b32 {{{}, {}}}, [{arow}+{at}];",
                        a4[0], a4[2]
                    ));
                    k.line(format!(
                        "ld.shared.v2.b32 {{{}, {}}}, [{arow}+{}];",
                        a4[1],
                        a4[3],
                        at + 8 * op
                    ));
                }
                for (nt, acc) in acc.iter().enumerate() {
                    let row = nt as u32 * 8 * op + at;
                    let d = if ks == 0 { *acc } else { tmp4 };
                    if tf32 {
                        k.line(format!(
                            "ld.shared.v2.f32 {{{}, {}}}, [{frag_kh}+{row}];",
                            fb[0], fb[1]
                        ));
                        emit_tf32(&mut k, b2[0], fb[0]);
                        emit_tf32(&mut k, b2[1], fb[1]);
                        k.mma_tf32_m16n8k8_to(d, a4, b2, zero)?;
                    } else {
                        k.line(format!(
                            "ld.shared.v2.b32 {{{}, {}}}, [{frag_kh}+{row}];",
                            b2[0], b2[1]
                        ));
                        k.mma_f16_m16n8k16_to(d, a4, b2, zero)?;
                    }
                    if ks > 0 {
                        for (x, y) in acc.iter().zip(tmp4) {
                            k.line(format!("add.rn.f32 {x}, {x}, {y};"));
                        }
                    }
                }
            }
            for (nt, acc) in acc.iter().enumerate() {
                let col_at = nt as u32 * 32;
                k.line(format!(
                    "st.shared.v2.f32 [{dst}+{col_at}], {{{}, {}}};",
                    acc[0], acc[1]
                ));
                k.line(format!(
                    "st.shared.v2.f32 [{dst}+{}], {{{}, {}}};",
                    col_at + 8 * SQ_PITCH,
                    acc[2],
                    acc[3]
                ));
            }
            k.label("products_done")?;
        }
        k.line("bar.sync 0;");

        // ---- A2: −A (strictly lower) and P (lower, the diagonal included) by thread (t, s); b q by the warps; (c k)ᵀ by
        // the threads below 128, a key a thread ----
        {
            let (kk, qk, bt, am, pv) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k), f(&mut k));
            let (lower, on_or_below) = (p(&mut k), p(&mut k));
            let h = k.reg(RegClass::B16);
            let hw = r(&mut k);
            k.line(format!("ld.shared.f32 {kk}, [{ts_sq}+{}];", lay.kk));
            k.line(format!("ld.shared.f32 {qk}, [{ts_sq}+{}];", lay.qk));
            k.line(format!("shl.b32 {tmp}, {ts_t}, 2;"));
            k.line(format!("add.u32 {tmp}, {tmp}, {sbase};"));
            k.line(format!("ld.shared.f32 {bt}, [{tmp}+{}];", lay.beta));
            k.line(format!("mul.rn.f32 {am}, {bt}, {d_ts};"));
            k.line(format!("mul.rn.f32 {am}, {am}, {kk};"));
            k.line(format!("neg.f32 {am}, {am};"));
            k.line(format!("setp.lt.u32 {lower}, {ts_s}, {ts_t};"));
            k.line(format!("selp.f32 {am}, {am}, 0f00000000, {lower};"));
            k.line(format!("st.shared.f32 [{ts_sq}+{}], {am};", lay.am));
            k.line(format!("mul.rn.f32 {pv}, {d_ts}, {qk};"));
            k.line(format!("setp.le.u32 {on_or_below}, {ts_s}, {ts_t};"));
            k.line(format!("selp.f32 {pv}, {pv}, 0f00000000, {on_or_below};"));
            if tf32 {
                emit_tf32(&mut k, hw, pv);
                k.line(format!("st.shared.b32 [{p_ts}], {hw};"));
            } else {
                k.line(format!("cvt.rn.f16.f32 {h}, {pv};"));
                k.line(format!("st.shared.b16 [{p_ts}], {h};"));
            }
            let bq = f(&mut k);
            let (hp0, hp1) = (r(&mut k), r(&mut k));
            let scaled = quad(&mut k);
            let rounded = word4(&mut k);
            for i in 0..2u32 {
                k.line(format!("add.u32 {tmp}, {tok0}, {i};"));
                k.line(format!("shl.b32 {tmp}, {tmp}, 2;"));
                k.line(format!("add.u32 {tmp}, {tmp}, {sbase};"));
                k.line(format!("ld.shared.f32 {bq}, [{tmp}+{}];", lay.b));
                for (dst, src) in scaled.iter().zip(qn[i as usize]) {
                    k.line(format!("mul.rn.f32 {dst}, {bq}, {src};"));
                }
                if tf32 {
                    for (d, x) in rounded.iter().zip(scaled) {
                        emit_tf32(&mut k, *d, x);
                    }
                    k.line(format!(
                        "st.shared.v4.b32 [{qb_row}+{}], {{{}, {}, {}, {}}};",
                        i * op,
                        rounded[0],
                        rounded[1],
                        rounded[2],
                        rounded[3]
                    ));
                } else {
                    emit_pack(&mut k, hp0, scaled[0], scaled[1]);
                    emit_pack(&mut k, hp1, scaled[2], scaled[3]);
                    k.line(format!("st.shared.b32 [{qb_row}+{}], {hp0};", i * op));
                    k.line(format!("st.shared.b32 [{qb_row}+{}], {hp1};", i * op + 8));
                }
            }
            // (c k)ᵀ row `col`. f16: word w holds the tokens at slots 2w and 2w + 1 (8 (w % 2) + 2 (w / 2) and the next);
            // TF32: word t is token t
            k.line(format!("@!{is_u} bra kc_done;"));
            let cs = [quad(&mut k), quad(&mut k), quad(&mut k), quad(&mut k)];
            for (q4, regs) in cs.iter().enumerate() {
                k.line(format!(
                    "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{sbase}+{}];",
                    regs[0],
                    regs[1],
                    regs[2],
                    regs[3],
                    lay.c + 16 * q4 as u32
                ));
            }
            let cs: Vec<Reg> = cs.iter().flatten().copied().collect();
            let (x0, x1) = (f(&mut k), f(&mut k));
            if tf32 {
                let words: Vec<Reg> = (0..G).map(|_| r(&mut k)).collect();
                for (t, word) in words.iter().enumerate() {
                    k.line(format!(
                        "ld.shared.f32 {x0}, [{solve_kf}+{}];",
                        t as u32 * lay.kf_pitch
                    ));
                    k.line(format!("mul.rn.f32 {x0}, {}, {x0};", cs[t]));
                    emit_tf32(&mut k, *word, x0);
                }
                for q4 in 0..4 {
                    k.line(format!(
                        "st.shared.v4.b32 [{kct_row}+{}], {{{}, {}, {}, {}}};",
                        16 * q4,
                        words[4 * q4],
                        words[4 * q4 + 1],
                        words[4 * q4 + 2],
                        words[4 * q4 + 3]
                    ));
                }
            } else {
                let words: Vec<Reg> = (0..8).map(|_| r(&mut k)).collect();
                for (w, word) in words.iter().enumerate() {
                    let t0 = (0..G as usize)
                        .find(|&t| slot(t as u32) == 2 * w as u32)
                        .expect("a permutation");
                    debug_assert_eq!(slot(t0 as u32 + 1), 2 * w as u32 + 1);
                    for (x, t) in [(x0, t0), (x1, t0 + 1)] {
                        k.line(format!(
                            "ld.shared.f32 {x}, [{solve_kf}+{}];",
                            t as u32 * lay.kf_pitch
                        ));
                        k.line(format!("mul.rn.f32 {x}, {}, {x};", cs[t]));
                    }
                    emit_pack(&mut k, *word, x0, x1);
                }
                k.line(format!(
                    "st.shared.v4.b32 [{kct_row}], {{{}, {}, {}, {}}};",
                    words[0], words[1], words[2], words[3]
                ));
                k.line(format!(
                    "st.shared.v4.b32 [{kct_row}+16], {{{}, {}, {}, {}}};",
                    words[4], words[5], words[6], words[7]
                ));
            }
            k.label("kc_done")?;
        }
        k.line("bar.sync 0;");

        // ---- A3: the forward substitution, a column a thread (Û: threads below 128, W: the others), X_t = R_t + Σ (−A) X
        {
            let xs: Vec<Reg> = (0..G).map(|_| f(&mut k)).collect();
            let (bt, bb, kf, vv, ru, rw) = (
                f(&mut k),
                f(&mut k),
                f(&mut k),
                f(&mut k),
                f(&mut k),
                f(&mut k),
            );
            let am = quad(&mut k);
            let h = k.reg(RegClass::B16);
            let hw = r(&mut k);
            for pass in 0..solve_passes.max(1) {
                for t in 0..G {
                    let x = xs[t as usize];
                    k.line(format!(
                        "ld.shared.f32 {bt}, [{sbase}+{}];",
                        lay.beta + 4 * t
                    ));
                    k.line(format!("ld.shared.f32 {bb}, [{sbase}+{}];", lay.b + 4 * t));
                    k.line(format!(
                        "ld.shared.f32 {kf}, [{solve_kf}+{}];",
                        t * lay.kf_pitch
                    ));
                    k.line(format!(
                        "ld.shared.f32 {vv}, [{solve_v}+{}];",
                        t * ROW_PITCH
                    ));
                    k.line(format!("mul.rn.f32 {ru}, {bt}, {vv};"));
                    k.line(format!("mul.rn.f32 {bb}, {bt}, {bb};"));
                    k.line(format!("mul.rn.f32 {rw}, {bb}, {kf};"));
                    if pass == 0 {
                        k.line(format!("selp.f32 {x}, {ru}, {rw}, {is_u};"));
                    } else {
                        // a second pass starts from the first's value (times zero), so it is not dead code
                        k.line(format!("selp.f32 {ru}, {ru}, {rw}, {is_u};"));
                        k.line(format!("fma.rn.f32 {x}, {x}, 0f00000000, {ru};"));
                    }
                    for q4 in 0..t.div_ceil(4) {
                        if solve_passes == 0 {
                            break;
                        }
                        k.line(format!(
                            "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{sbase}+{}];",
                            am[0],
                            am[1],
                            am[2],
                            am[3],
                            lay.am + t * SQ_PITCH + 16 * q4
                        ));
                        for e in 0..4 {
                            let u = 4 * q4 + e;
                            if u < t {
                                k.line(format!(
                                    "fma.rn.f32 {x}, {}, {}, {x};",
                                    am[e as usize], xs[u as usize]
                                ));
                            }
                        }
                    }
                    if pass + 1 < solve_passes {
                        continue;
                    }
                    k.line(format!(
                        "@{is_u} st.shared.f32 [{solve_u}+{}], {x};",
                        t * U_PITCH
                    ));
                    if tf32 {
                        emit_tf32(&mut k, hw, x);
                        k.line(format!(
                            "@!{is_u} st.shared.b32 [{solve_w}+{}], {hw};",
                            t * op
                        ));
                    } else {
                        k.line(format!("cvt.rn.f16.f32 {h}, {x};"));
                        k.line(format!(
                            "@!{is_u} st.shared.b16 [{solve_w}+{}], {h};",
                            t * op
                        ));
                    }
                }
            }
        }
        k.line("bar.sync 0;");
    }
    k.line(format!("add.u32 {base_next}, {base}, {G};"));
    match road {
        // the next group's raw rows, copied while this group's chain runs (the stage is read no more in this group)
        Road::Whole => emit_stage(&mut k, &lay, &stage, base_next, None, raw_stage),
        // the record, whole: the arrays from `qb` on, then the tail with `b_15`
        Road::Products => {
            let at = record_of(&mut k, group);
            let body = record_body(tf32);
            let (c, off) = (r(&mut k), r(&mut k));
            let (a, live) = (rd(&mut k), p(&mut k));
            let w = word4(&mut k);
            for i in 0..(body / 16).div_ceil(DELTA_GROUP_THREADS) {
                k.line(format!("add.u32 {c}, {tid}, {};", DELTA_GROUP_THREADS * i));
                k.line(format!("setp.lt.u32 {live}, {c}, {};", body / 16));
                k.line(format!("shl.b32 {off}, {c}, 4;"));
                k.line(format!("cvt.u64.u32 {a}, {off};"));
                k.line(format!("add.u64 {a}, {a}, {at};"));
                k.line(format!("add.u32 {off}, {off}, {sbase};"));
                k.line(format!(
                    "@{live} ld.shared.v4.b32 {{{}, {}, {}, {}}}, [{off}+{}];",
                    w[0], w[1], w[2], w[3], lay.qb
                ));
                k.line(format!(
                    "@{live} st.global.v4.b32 [{a}], {{{}, {}, {}, {}}};",
                    w[0], w[1], w[2], w[3]
                ));
            }
            k.line(format!("setp.eq.u32 {live}, {tid}, 0;"));
            k.line(format!("@!{live} bra record_written;"));
            k.line(format!(
                "ld.shared.b32 {}, [{sbase}+{}];",
                w[0],
                lay.b + 4 * (G - 1)
            ));
            for x in &w[1..] {
                k.line(format!("mov.b32 {x}, 0;"));
            }
            k.line(format!(
                "st.global.v4.b32 [{at}+{body}], {{{}, {}, {}, {}}};",
                w[0], w[1], w[2], w[3]
            ));
            k.label("record_written")?;
            for (to, from) in [
                (item, next_item),
                (head, next.head),
                (seat, next_seat),
                (group, next_group),
                (q_off, next.q_off),
                (v_off, next.v_off),
                (seat_row, next.seat_row),
                (base, next_base),
                (v_shift, next_v_shift),
            ] {
                k.line(format!("mov.u32 {to}, {from};"));
            }
            k.line(format!("@{more_items} bra group_loop;"));
            k.line("ret;");
            return k.finish();
        }
        // the next group's record into the other buffer, copied while this group's chain runs
        Road::Chain => {
            let more = p(&mut k);
            k.line(format!("setp.ge.u32 {more}, {base_next}, {tokens};"));
            k.line(format!("@{more} bra fetched;"));
            k.line(format!("shr.u32 {group}, {base_next}, 4;"));
            let src = record_of(&mut k, group);
            let dst = r(&mut k);
            k.line(format!("sub.u32 {dst}, {record_bytes}, {shift};"));
            k.line(format!("add.u32 {dst}, {dst}, {sbase};"));
            emit_record_fetch(&mut k, tid, src, dst, record_bytes);
            k.label("fetched")?;
        }
    }

    // ---- B: warp w's chain over its sixteen value columns (the part's chain warps) ----
    k.line(format!("@{idle} bra chain_done;"));
    if let Some((x_role, u_role)) = roles {
        // this warp's eight words of the exchange: column warp `column_warp`, lane `lane`
        let exchange = r(&mut k);
        k.line(format!("mad.lo.u32 {exchange}, {column_warp}, 32, {lane};"));
        k.line(format!(
            "mad.lo.u32 {exchange}, {exchange}, 32, {};",
            lay.bytes - CHAIN_EXCHANGE_BYTES
        ));
        k.line(format!("add.u32 {exchange}, {exchange}, {sbase};"));
        k.line(format!("@{x_role} bra chain_x;"));
        k.line(format!("@{u_role} bra chain_u;"));
        emit_chain_tf32(&mut k, &lay, &sreg, chain_at, zero, ChainRole::Both)?;
        k.line("bra.uni chain_done;");
        k.label("chain_u")?;
        emit_chain_tf32(&mut k, &lay, &sreg, chain_at, zero, ChainRole::U(exchange))?;
        k.line("bra.uni chain_done;");
        k.label("chain_x")?;
        emit_chain_tf32(&mut k, &lay, &sreg, chain_at, zero, ChainRole::X(exchange))?;
    } else if tf32 {
        emit_chain_tf32(&mut k, &lay, &sreg, chain_at, zero, ChainRole::Both)?;
    } else {
        emit_chain_f16(&mut k, &lay, &sreg, chain_at, zero)?;
    }
    k.label("chain_done")?;
    // the raw outputs are in shared memory (over Û)
    k.line("bar.sync 0;");

    // ---- the outputs: warp w writes tokens 2w, 2w + 1 whole (the norm and gate first) ----
    {
        let (idx, live_j) = ((r(&mut k), rd(&mut k)), p(&mut k));
        let wide = rd(&mut k);
        let o = quad(&mut k);
        for (j, z4) in zv.iter().enumerate() {
            emit_row_index(&mut k, j as u32, idx, live_j);
            k.line(format!("add.u64 {wide}, {}, {out};", idx.1));
            for (i, ov) in o.iter().enumerate() {
                k.line(format!(
                    "ld.shared.f32 {ov}, [{out_at}+{}];",
                    j as u32 * U_PITCH + 128 * i as u32
                ));
            }
            if finish {
                let squares = quad(&mut k);
                for (sq, ov) in squares.iter().zip(o) {
                    k.line(format!("mul.rn.f32 {sq}, {ov}, {ov};"));
                }
                let total = emit_finish_sum(&mut k, &squares);
                let (wf, inv, x, ez) = (f(&mut k), f(&mut k), f(&mut k), f(&mut k));
                k.line(format!(
                    "mov.b32 {wf}, 0f{:08X};",
                    (GROUP_STATE_WIDTH as f32).to_bits()
                ));
                k.line(format!("div.rn.f32 {inv}, {total}, {wf};"));
                k.line(format!("add.rn.f32 {inv}, {inv}, {eps};"));
                k.line(format!("sqrt.rn.f32 {inv}, {inv};"));
                k.line(format!("div.rn.f32 {inv}, 0f3F800000, {inv};"));
                for (i, (ov, zr)) in o.iter().zip(z4).enumerate() {
                    k.line(format!("mul.rn.f32 {ov}, {ov}, {inv};"));
                    k.line(format!("mul.rn.f32 {ov}, {ov}, {};", gain[i]));
                    k.line(format!("neg.f32 {x}, {zr};"));
                    let e = emit_exp(&mut k, x);
                    k.line(format!("add.rn.f32 {ez}, {e}, 0f3F800000;"));
                    k.line(format!("div.rn.f32 {ez}, 0f3F800000, {ez};"));
                    emit_gate_value(&mut k, gate, x, *zr, ez);
                    k.line(format!("mul.rn.f32 {ov}, {ov}, {x};"));
                    k.line(format!(
                        "@{live_j} st.global.f32 [{wide}+{}], {ov};",
                        128 * i
                    ));
                }
            } else {
                for (i, ov) in o.iter().enumerate() {
                    let keep = p(&mut k);
                    k.line(format!("and.pred {keep}, {live_j}, {};", in_part[i]));
                    k.line(format!("@{keep} st.global.f32 [{wide}+{}], {ov};", 128 * i));
                }
            }
        }
    }
    k.line(format!("mov.u32 {base}, {base_next};"));
    let more = p(&mut k);
    k.line(format!("setp.lt.u32 {more}, {base}, {tokens};"));
    k.line(format!("@{more} bra group_loop;"));

    // ---- the state back, in its stored format ----
    k.line(format!("@{idle} bra state_stored;"));
    if let Some((x_role, _)) = roles {
        k.line(format!("@{x_role} bra state_stored;"));
    }
    {
        let (lo, hi) = (k.reg(RegClass::B16), k.reg(RegClass::B16));
        for (ks, regs) in sreg.iter().enumerate() {
            for (part, s) in regs.iter().enumerate() {
                let (ks, part) = (ks as u32, part as u32);
                if tf32 {
                    k.line(format!(
                        "st.global.f32 [{sp}+{}], {s};",
                        state_offset(ks, part, 0)
                    ));
                } else {
                    k.line(format!("mov.b32 {{{lo}, {hi}}}, {s};"));
                    k.line(format!(
                        "st.global.b16 [{sp}+{}], {lo};",
                        state_offset(ks, part, 0)
                    ));
                    k.line(format!(
                        "st.global.b16 [{sp}+{}], {hi};",
                        state_offset(ks, part, 1)
                    ));
                }
            }
        }
    }
    k.label("state_stored")?;
    // the stage's last copies (of no token) are done before the block ends
    k.line("cp.async.wait_all;");
    k.line("ret;");
    k.finish()
}

/// The shared addresses a chain warp reads and writes.
#[derive(Clone, Copy)]
struct ChainAddresses {
    frag_wh: Reg,
    frag_qb: Reg,
    frag_uh: Reg,
    frag_p: Reg,
    frag_kct: Reg,
    sbase: Reg,
}

/// `U = Û − x` in place, in the C layout of `Uᵀ`: `c0 = U[8nt + 2tq][v0 + g]`, `c1` token + 1, `c2` value + 8, `c3`
/// both. The same offsets hold the raw outputs after the chain.
fn uh_offset(nt: u32, e: usize) -> u32 {
    nt * 8 * U_PITCH + if e % 2 == 1 { U_PITCH } else { 0 } + if e >= 2 { 32 } else { 0 }
}

/// The f16 road's chain: `Uᵀ = Ûᵀ − Sᵀ Wᵀ` and `xᵀ = Sᵀ (b q)ᵀ` (eight 16-key steps), `oᵀ = xᵀ + Uᵀ Pᵀ` into shared
/// memory over `Û`, `Sᵀ ← fma(Sᵀ, b_15, Uᵀ (c K))` rounded to f16.
fn emit_chain_f16(
    k: &mut KernelBuilder,
    lay: &Layout,
    sreg: &[[Reg; 4]],
    at: ChainAddresses,
    zero: [Reg; 4],
) -> Result<(), EmitError> {
    let f = |b: &mut KernelBuilder| b.reg(RegClass::F32);
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let quad = |b: &mut KernelBuilder| [f(b), f(b), f(b), f(b)];
    let op = lay.op_pitch;
    let uacc = [quad(k), quad(k)];
    let xacc = [quad(k), quad(k)];
    let (tw, tx) = (quad(k), quad(k));
    let b2 = [r(k), r(k)];
    let c2 = [r(k), r(k)];
    for (ks, sa) in sreg.iter().enumerate() {
        let step = 32 * ks as u32;
        for nt in 0..2usize {
            let row = nt as u32 * 8 * op + step;
            k.line(format!(
                "ld.shared.v2.b32 {{{}, {}}}, [{}+{row}];",
                b2[0], b2[1], at.frag_wh
            ));
            k.line(format!(
                "ld.shared.v2.b32 {{{}, {}}}, [{}+{row}];",
                c2[0], c2[1], at.frag_qb
            ));
            if ks == 0 {
                k.mma_f16_m16n8k16_to(uacc[nt], *sa, b2, zero)?;
                k.mma_f16_m16n8k16_to(xacc[nt], *sa, c2, zero)?;
            } else {
                k.mma_f16_m16n8k16_to(tw, *sa, b2, zero)?;
                k.mma_f16_m16n8k16_to(tx, *sa, c2, zero)?;
                for (acc, y) in uacc[nt].iter().zip(tw) {
                    k.line(format!("add.rn.f32 {acc}, {acc}, {y};"));
                }
                for (acc, y) in xacc[nt].iter().zip(tx) {
                    k.line(format!("add.rn.f32 {acc}, {acc}, {y};"));
                }
            }
        }
    }
    let uh = f(k);
    for (nt, acc) in uacc.iter().enumerate() {
        for (e, x) in acc.iter().enumerate() {
            k.line(format!(
                "ld.shared.f32 {uh}, [{}+{}];",
                at.frag_uh,
                uh_offset(nt as u32, e)
            ));
            k.line(format!("sub.rn.f32 {x}, {uh}, {x};"));
        }
    }
    // Uᵀ as an A fragment (values by tokens): a0 = (c0, c1) of tokens 0..8, a1 = (c2, c3), a2, a3 tokens 8..16
    let ua = [r(k), r(k), r(k), r(k)];
    emit_pack(k, ua[0], uacc[0][0], uacc[0][1]);
    emit_pack(k, ua[1], uacc[0][2], uacc[0][3]);
    emit_pack(k, ua[2], uacc[1][0], uacc[1][1]);
    emit_pack(k, ua[3], uacc[1][2], uacc[1][3]);
    // o = (b q)ᵀ S + P U: oᵀ = Sᵀ (b q)ᵀ + Uᵀ Pᵀ
    let y = quad(k);
    for (ntt, x) in xacc.iter().enumerate() {
        k.line(format!(
            "ld.shared.v2.b32 {{{}, {}}}, [{}+{}];",
            b2[0],
            b2[1],
            at.frag_p,
            ntt as u32 * 8 * lay.pair_pitch
        ));
        k.mma_f16_m16n8k16_to(y, ua, b2, zero)?;
        for (e, (xv, yv)) in x.iter().zip(y).enumerate() {
            k.line(format!("add.rn.f32 {xv}, {xv}, {yv};"));
            k.line(format!(
                "st.shared.f32 [{}+{}], {xv};",
                at.frag_uh,
                uh_offset(ntt as u32, e)
            ));
        }
    }
    // S <- b_15 S + Σ_s (c_s k_s) u_sᵀ (one fma a value): ΔSᵀ = Uᵀ (c K), n-tile nt the keys 8nt .. 8nt + 8,
    // in sreg's own layout
    let bg = f(k);
    k.line(format!(
        "ld.shared.f32 {bg}, [{}+{}];",
        at.sbase,
        lay.b + 4 * (G - 1)
    ));
    let ds = quad(k);
    let (h0, h1) = (k.reg(RegClass::B16), k.reg(RegClass::B16));
    let (f0, f1) = (f(k), f(k));
    for nt in 0..2 * GROUP_STATE_WIDTH / 16 {
        k.line(format!(
            "ld.shared.v2.b32 {{{}, {}}}, [{}+{}];",
            b2[0],
            b2[1],
            at.frag_kct,
            nt * 8 * lay.pair_pitch
        ));
        k.mma_f16_m16n8k16_to(ds, ua, b2, zero)?;
        let regs = &sreg[(nt / 2) as usize];
        let first = 2 * (nt % 2) as usize;
        for (s, (d0, d1)) in [
            (regs[first], (ds[0], ds[1])),
            (regs[first + 1], (ds[2], ds[3])),
        ] {
            k.line(format!("mov.b32 {{{h0}, {h1}}}, {s};"));
            k.line(format!("cvt.f32.f16 {f0}, {h0};"));
            k.line(format!("cvt.f32.f16 {f1}, {h1};"));
            k.line(format!("fma.rn.f32 {f0}, {f0}, {bg}, {d0};"));
            k.line(format!("fma.rn.f32 {f1}, {f1}, {bg}, {d1};"));
            emit_pack(k, s, f0, f1);
        }
    }
    Ok(())
}

/// What a warp of the TF32 chain computes: the whole chain, or one of a part's two roles, which pass `U` through the
/// warp's exchange words (named barrier 1, the part's four warps).
#[derive(Clone, Copy)]
enum ChainRole {
    Both,
    /// `U` (written to the exchange) and the state's update.
    U(Reg),
    /// `x` and the outputs (`U` read from the exchange) and the state's update.
    X(Reg),
}

/// The TF32 road's chain over an `f32` state: the same products on `m16n8k8` (sixteen 8-key steps, two 8-token steps),
/// every operand rounded by `cvt.rna.tf32.f32` as it is formed, the state kept `f32`. A role ([`ChainRole`]) computes
/// its values by the same instructions as the whole chain.
fn emit_chain_tf32(
    k: &mut KernelBuilder,
    lay: &Layout,
    sreg: &[[Reg; 4]],
    at: ChainAddresses,
    zero: [Reg; 4],
    role: ChainRole,
) -> Result<(), EmitError> {
    let (with_u, with_x) = (
        !matches!(role, ChainRole::X(_)),
        !matches!(role, ChainRole::U(_)),
    );
    let f = |b: &mut KernelBuilder| b.reg(RegClass::F32);
    let r = |b: &mut KernelBuilder| b.reg(RegClass::B32);
    let quad = |b: &mut KernelBuilder| [f(b), f(b), f(b), f(b)];
    let word4 = |b: &mut KernelBuilder| [r(b), r(b), r(b), r(b)];
    let op = lay.op_pitch;
    let pp = lay.pair_pitch;
    let uacc = [quad(k), quad(k)];
    let xacc = [quad(k), quad(k)];
    let (tw, tx) = (quad(k), quad(k));
    let sa = word4(k);
    let b2 = [r(k), r(k)];
    let c2 = [r(k), r(k)];
    for (ks, s) in sreg.iter().enumerate() {
        for (d, x) in sa.iter().zip(s) {
            emit_tf32(k, *d, *x);
        }
        let step = 32 * ks as u32;
        for nt in 0..2usize {
            let row = nt as u32 * 8 * op + step;
            if with_u {
                k.line(format!(
                    "ld.shared.v2.b32 {{{}, {}}}, [{}+{row}];",
                    b2[0], b2[1], at.frag_wh
                ));
            }
            if with_x {
                k.line(format!(
                    "ld.shared.v2.b32 {{{}, {}}}, [{}+{row}];",
                    c2[0], c2[1], at.frag_qb
                ));
            }
            if ks == 0 {
                if with_u {
                    k.mma_tf32_m16n8k8_to(uacc[nt], sa, b2, zero)?;
                }
                if with_x {
                    k.mma_tf32_m16n8k8_to(xacc[nt], sa, c2, zero)?;
                }
            } else {
                if with_u {
                    k.mma_tf32_m16n8k8_to(tw, sa, b2, zero)?;
                }
                if with_x {
                    k.mma_tf32_m16n8k8_to(tx, sa, c2, zero)?;
                }
                if with_u {
                    for (acc, y) in uacc[nt].iter().zip(tw) {
                        k.line(format!("add.rn.f32 {acc}, {acc}, {y};"));
                    }
                }
                if with_x {
                    for (acc, y) in xacc[nt].iter().zip(tx) {
                        k.line(format!("add.rn.f32 {acc}, {acc}, {y};"));
                    }
                }
            }
        }
    }
    if with_u {
        let uh = f(k);
        for (nt, acc) in uacc.iter().enumerate() {
            for (e, x) in acc.iter().enumerate() {
                k.line(format!(
                    "ld.shared.f32 {uh}, [{}+{}];",
                    at.frag_uh,
                    uh_offset(nt as u32, e)
                ));
                k.line(format!("sub.rn.f32 {x}, {uh}, {x};"));
            }
        }
    }
    // `U` to the outputs' warp, which waits for it (and so writes the outputs over `Û` after this warp read it)
    match role {
        ChainRole::Both => {}
        ChainRole::U(exchange) => {
            for (nt, acc) in uacc.iter().enumerate() {
                k.line(format!(
                    "st.shared.v4.f32 [{exchange}+{}], {{{}, {}, {}, {}}};",
                    16 * nt,
                    acc[0],
                    acc[1],
                    acc[2],
                    acc[3]
                ));
            }
            k.line("bar.arrive 1, 128;");
        }
        ChainRole::X(exchange) => {
            k.line("bar.sync 1, 128;");
            for (nt, acc) in uacc.iter().enumerate() {
                k.line(format!(
                    "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{exchange}+{}];",
                    acc[0],
                    acc[1],
                    acc[2],
                    acc[3],
                    16 * nt
                ));
            }
        }
    }
    // Uᵀ as the A fragments of the 8-token steps kt (slot tq token 8kt + 2tq, slot tq + 4 the next):
    // a0 = c0, a1 = c2, a2 = c1, a3 = c3 of the U tile kt
    let ua = [word4(k), word4(k)];
    for (kt, a) in ua.iter().enumerate() {
        for (d, e) in a.iter().zip([0usize, 2, 1, 3]) {
            emit_tf32(k, *d, uacc[kt][e]);
        }
    }
    // oᵀ = Sᵀ (b q)ᵀ + Uᵀ Pᵀ, the two token steps added ascending
    let y = quad(k);
    for (ntt, x) in xacc.iter().enumerate().filter(|_| with_x) {
        for (kt, a) in ua.iter().enumerate() {
            k.line(format!(
                "ld.shared.v2.b32 {{{}, {}}}, [{}+{}];",
                b2[0],
                b2[1],
                at.frag_p,
                ntt as u32 * 8 * pp + 32 * kt as u32
            ));
            k.mma_tf32_m16n8k8_to(y, *a, b2, zero)?;
            for (xv, yv) in x.iter().zip(y) {
                k.line(format!("add.rn.f32 {xv}, {xv}, {yv};"));
            }
        }
        for (e, xv) in x.iter().enumerate() {
            k.line(format!(
                "st.shared.f32 [{}+{}], {xv};",
                at.frag_uh,
                uh_offset(ntt as u32, e)
            ));
        }
    }
    // S <- fma(S, b_15, ΔS), ΔSᵀ = Uᵀ (c K) for keys 8nt .. 8nt + 8, the two token steps added: c0 lands in a0, c1 in
    // a2, c2 in a1, c3 in a3 of step nt
    let bg = f(k);
    k.line(format!(
        "ld.shared.f32 {bg}, [{}+{}];",
        at.sbase,
        lay.b + 4 * (G - 1)
    ));
    let (ds, ds2) = (quad(k), quad(k));
    for (nt, s) in sreg.iter().enumerate() {
        for (kt, a) in ua.iter().enumerate() {
            k.line(format!(
                "ld.shared.v2.b32 {{{}, {}}}, [{}+{}];",
                b2[0],
                b2[1],
                at.frag_kct,
                nt as u32 * 8 * pp + 32 * kt as u32
            ));
            k.mma_tf32_m16n8k8_to(if kt == 0 { ds } else { ds2 }, *a, b2, zero)?;
        }
        for (d, d2) in ds.iter().zip(ds2) {
            k.line(format!("add.rn.f32 {d}, {d}, {d2};"));
        }
        for (e, place) in [0usize, 2, 1, 3].into_iter().enumerate() {
            k.line(format!(
                "fma.rn.f32 {}, {}, {bg}, {};",
                s[place], s[place], ds[e]
            ));
        }
    }
    Ok(())
}

/// The launch of [`delta_group_f32`] over a state stored in `format` for `seats` seats of `value_heads` heads cut into
/// `column_parts` parts (1, 2 or 4): one block of 256 threads a (value head, seat, part). `None` for another part
/// count, or more than one part under [`DeltaGroupOutput::Final`].
#[must_use]
pub fn delta_group_launch_config(
    format: StateFormat,
    seats: u32,
    value_heads: u32,
    column_parts: u32,
    output: DeltaGroupOutput,
) -> Option<LaunchConfig> {
    (seats > 0
        && value_heads > 0
        && seats <= 65_535
        && value_heads <= 65_535
        && DELTA_GROUP_PART_COUNTS.contains(&column_parts)
        && (output == DeltaGroupOutput::Raw || column_parts == 1)
        && format != StateFormat::Bf16)
        .then_some(LaunchConfig {
            grid: [value_heads, seats, column_parts],
            block: [DELTA_GROUP_THREADS, 1, 1],
            dynamic_shared_bytes: delta_group_shared_bytes(format),
        })
}

/// The launch of [`delta_group_products_f32`] for `seats` seats of `groups` groups (a seat's `tokens.div_ceil(16)`) of
/// `value_heads` heads on a card of `multiprocessors` SMs: one block of 256 threads an SM (its shared memory holds no
/// second), at most one an item (a (seat, group, value head)), each block taking every grid-th item from its own; an
/// item's record does not depend on the grid. `None` for no item or more than `u32::MAX`.
#[must_use]
pub fn delta_group_products_launch_config(
    format: StateFormat,
    seats: u32,
    value_heads: u32,
    groups: u32,
    multiprocessors: u32,
) -> Option<LaunchConfig> {
    let items = seats.checked_mul(groups)?.checked_mul(value_heads)?;
    (items > 0 && multiprocessors > 0 && format != StateFormat::Bf16).then_some(LaunchConfig {
        grid: [items.min(multiprocessors), 1, 1],
        block: [DELTA_GROUP_THREADS, 1, 1],
        dynamic_shared_bytes: delta_group_products_shared_bytes(format),
    })
}

/// The launch of [`delta_group_chain_f32`]: [`delta_group_launch_config`]'s grid and block, with two record buffers
/// of shared memory.
#[must_use]
pub fn delta_group_chain_launch_config(
    format: StateFormat,
    seats: u32,
    value_heads: u32,
    column_parts: u32,
    output: DeltaGroupOutput,
) -> Option<LaunchConfig> {
    delta_group_launch_config(format, seats, value_heads, column_parts, output).map(|c| {
        LaunchConfig {
            dynamic_shared_bytes: chain_layout(matches!(format, StateFormat::F32)).bytes,
            ..c
        }
    })
}

/// **The grid's column parts** (the design note's table "The grid"), a constant table keyed by the target, the state's
/// stored format and the value heads a rank holds (48 on one card, 24 on a rank of two, 12 on a rank of four): the
/// parts each head's 128 value columns are cut into, so a seat's blocks stay at or under the SMs where that pays.
/// The parts move no bit, so an entry is a speed choice alone, fixed by its card's measurement:
///
/// - sm_121a (the GB10, 48 SMs; measured 2026-11-21, `delta_group_identity`'s `delta_group_column_parts_timing`, one
///   seat, 8,192 tokens): 1 for every shape and format. Several parts write the raw rows and need `delta_finish_f32`
///   after them, and that loses everywhere: f16 at 12 heads 2,110 us fused against 2,243 us for 4 parts and the
///   finish; f32 at 24 heads 2,628 against 3,604 (2 parts), at 12 heads 2,619 against 2,882 (4 parts); at 48 heads two
///   parts are two waves of blocks (f32 raw 2,697 against 4,670 us).
/// - sm_86 (the 3090, 82 SMs; measured 2026-11-22 on card 1, `delta_group_column_parts_timing`, 8,192 tokens, the
///   multi-part times with their finish): 1 part at 48 heads, 2 at 24, 4 at 12, on both formats. f16: 48 heads 3,576 us
///   (1 part) against 4,977 (2); 24 heads 2,462 (2) against 2,893 (1); 12 heads 2,270 (4) against 2,276 (2) and 2,706
///   (1). f32: 24 heads 3,077 (2) against 3,937 (1); 12 heads 2,875 (4) against 2,883 (2) and 3,740 (1). On 82 SMs a
///   rank's 24 or 12 heads leave SMs idle at one part, which the GB10's 48 do not.
///   A tensor group's ranks store their state `f32` (the plan's recurrent-state role), so the f16 rows at 24 and 12
///   heads are reached by the kernel's tests only until an f16 rank road exists.
/// - sm_89 takes sm_86's entries until the 4090 measures its own.
///
/// A shape the table does not name takes one part. More than one part writes the raw outputs
/// ([`DeltaGroupOutput::Raw`]).
#[must_use]
pub const fn delta_group_column_parts(
    target: Target,
    format: StateFormat,
    value_heads: u32,
) -> u32 {
    match (target, format, value_heads) {
        (Target::Sm86 | Target::Sm89, _, 24) => 2,
        (Target::Sm86 | Target::Sm89, _, 12) => 4,
        _ => 1,
    }
}

/// **Where a prompt launch is split** into [`delta_group_products_f32`] and [`delta_group_chain_f32`] instead of
/// [`delta_group_f32`]: a constant table keyed by the target, the state's stored format and the value heads a rank
/// holds. The two roads give the same bits (`delta_group_identity`'s `the_split_launch_answers_the_one_kernels_bits`),
/// so an entry is a speed choice alone. The split spreads every group's state-free part over all the SMs, where the
/// one kernel runs it in each block's serial chain; it costs each group's record written once and read by each part.
///
/// - sm_86 (the 3090, 82 SMs; measured 2026-11-27 on card 1, `delta_group_split_timing`, one seat, the table's parts,
///   a 256-row launch and an 8,192-row one): split at 12 and 24 heads, the one kernel at 48. f32: 12 heads 90.1 us
///   against 62.5 (products 23.6, chain 43.0; 8,192 rows 2,678.8 against 1,574.9); 24 heads 91.1 against 79.9;
///   48 heads 136.4 against 156.7. f16: 12 heads 73.7 against 48.1; 24 heads 72.7 against 58.4; 48 heads 123.9
///   against 124.9. At 48 heads the one kernel's 48 blocks fill most SMs and the records' bytes outweigh what the
///   split frees. The chain at 12 heads is its record's fetch and its products in about equal parts (at 8,192 rows
///   957 us with no products, 878 with no fetch, 105 with neither).
/// - sm_89 takes sm_86's entries until the 4090 measures its own; sm_121a is unmeasured and takes the one kernel.
/// - An `f16` state takes the one kernel: the roads that hold 12 or 24 heads (a tensor group's ranks) store the state
///   `f32`, and the plan prices a state by its bytes a value, which do not tell `f16` from `bf16`.
#[must_use]
pub const fn delta_group_split(target: Target, format: StateFormat, value_heads: u32) -> bool {
    matches!(
        (target, format, value_heads),
        (Target::Sm86 | Target::Sm89, StateFormat::F32, 12 | 24)
    )
}

/// **Where the convolution is fused into the prompt rule** ([`delta_group_conv_f32`] in place of `conv_silu_chunk_f32`
/// and [`delta_group_f32`]): a constant table keyed by the target, the stored format and the value heads a rank holds,
/// on the one kernel's road (one column part, no split). The fused kernel answers the two kernels bit for bit
/// (`delta_group_identity`'s `the_fused_convolution_answers_the_two_kernels_bits`), so an entry is a speed choice alone.
///
/// - sm_121a (the GB10, measured 2026-12-15, `the_fused_convolution_timing`, one seat, 48 heads, f16 state): the fused
///   kernel 502.9 us against 738.8 for the two at 1,024 rows, 992.5 against 1,501.1 at 2,048, 3,965.6 against 6,359.6
///   at 8,192: the convolution's output is never written and read back.
/// - sm_86 and sm_89 are unmeasured and keep the two kernels.
#[must_use]
pub const fn delta_group_conv_fused(target: Target, format: StateFormat, value_heads: u32) -> bool {
    matches!((target, format), (Target::Sm121a, StateFormat::F16))
        && delta_group_column_parts(target, format, value_heads) == 1
        && !delta_group_split(target, format, value_heads)
}

/// `x` rounded to f16 and back (to nearest even, overflow to infinity), as `cvt.rn.f16.f32` rounds.
#[must_use]
pub fn round_f16(x: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(x))
}

/// `x` rounded to TF32 (ten fraction bits, to nearest with ties away from zero), as `cvt.rna.tf32.f32` rounds a finite
/// value well inside the range. An infinity or a NaN is returned as it is, which is this host form's choice: PTX leaves
/// parts of that unspecified. It cannot matter here, since every converted value is only ever an `mma` operand.
#[must_use]
pub fn round_tf32(x: f32) -> f32 {
    if !x.is_finite() {
        return x;
    }
    f32::from_bits(x.to_bits().wrapping_add(0x1000) & 0xffff_e000)
}

/// One value head of one seat, prepared as the kernel prepares it: `qn`, `kn` the L2-normalised query (scaled) and
/// key rows, `v` the value rows (`[token][128]`), `log_decay` and `beta` a token.
#[derive(Clone, Debug)]
pub struct GroupHead {
    pub qn: Vec<f32>,
    pub kn: Vec<f32>,
    pub v: Vec<f32>,
    pub log_decay: Vec<f32>,
    pub beta: Vec<f32>,
}

/// The kernel's lane sum of the squares of a 128-wide row: lane `l`'s four squares in order, then the butterfly.
fn lane_square_sum(x: &[f32]) -> f32 {
    let mut lanes: [f32; 32] = std::array::from_fn(|l| {
        let e = &x[4 * l..4 * l + 4];
        let mut acc = e[0] * e[0];
        for v in &e[1..] {
            acc += v * v;
        }
        acc
    });
    for offset in [16usize, 8, 4, 2, 1] {
        let before = lanes;
        for (l, lane) in lanes.iter_mut().enumerate() {
            *lane = before[l] + before[l ^ offset];
        }
    }
    lanes[0]
}

/// Prepares one head from its raw streams (`q`, `k`, `v` rows of 128 a token, `alpha` and `beta_raw` a token) in the
/// kernel's exact operations: the L2 norms (`1 / max(sqrt(sum), eps)`), the query scaled by `scale`, the log-decay
/// `softplus(alpha + dt_bias) * a`, beta `1 / (1 + exp(-beta_raw))`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn delta_group_prepare(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    alpha: &[f32],
    beta_raw: &[f32],
    dt_bias: f32,
    a: f32,
    eps: f32,
    scale: f32,
) -> GroupHead {
    let w = GROUP_STATE_WIDTH as usize;
    let n = alpha.len();
    let inv = |x: &[f32]| 1.0 / lane_square_sum(x).sqrt().max(eps);
    let mut head = GroupHead {
        qn: Vec::with_capacity(n * w),
        kn: Vec::with_capacity(n * w),
        v: v[..n * w].to_vec(),
        log_decay: Vec::with_capacity(n),
        beta: Vec::with_capacity(n),
    };
    for t in 0..n {
        let (qr, kr) = (&q[t * w..][..w], &k[t * w..][..w]);
        let (iq, ik) = (inv(qr), inv(kr));
        head.qn.extend(qr.iter().map(|x| (x * iq) * scale));
        head.kn.extend(kr.iter().map(|x| x * ik));
        let x = alpha[t] + dt_bias;
        let softplus = if x > SOFTPLUS_LINEAR {
            x
        } else {
            ln_reference(exp_reference(x) + 1.0)
        };
        head.log_decay.push(softplus * a);
        head.beta.push(1.0 / (exp_reference(-beta_raw[t]) + 1.0));
    }
    head
}

/// **The host form of [`delta_group_f32`]**, operand roundings included: `state` is the head's `[key][value]` matrix
/// (f16 values for an f16 state, updated), `format` the stored state's (f16: f16 operands and the state rounded to f16
/// at each group's end; f32: TF32 operands and the state kept `f32`), the result the raw outputs `o` (`[token][128]`;
/// [`delta_group_finish`] makes them the final ones). Every value but the matrix products' sums is the kernel's
/// operation on the kernel's operands; a product's sum runs here in ascending order, on the card as the matrix unit
/// sums each k step and the steps are added ascending, so the two agree to accumulation order.
///
/// # Panics
/// For a BF16 state, which the kernel does not compute.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn delta_group_reference(head: &GroupHead, state: &mut [f32], format: StateFormat) -> Vec<f32> {
    let w = GROUP_STATE_WIDTH as usize;
    let gs = G as usize;
    let n = head.beta.len();
    let mut out = vec![0f32; n * w];
    let (h, stored) = match format {
        StateFormat::F16 => (round_f16 as fn(f32) -> f32, round_f16 as fn(f32) -> f32),
        StateFormat::F32 => (
            round_tf32 as fn(f32) -> f32,
            std::convert::identity as fn(f32) -> f32,
        ),
        StateFormat::Bf16 => panic!("delta_group_reference: no BF16 state road"),
    };
    for g0 in (0..n).step_by(gs) {
        let len = gs.min(n - g0);
        // the group padded to 16 tokens with zero rows, zero beta and zero log-decay
        let row = |src: &[f32], t: usize| -> Vec<f32> {
            if t < len {
                src[(g0 + t) * w..][..w].to_vec()
            } else {
                vec![0.0; w]
            }
        };
        let qn: Vec<Vec<f32>> = (0..gs).map(|t| row(&head.qn, t)).collect();
        let kn: Vec<Vec<f32>> = (0..gs).map(|t| row(&head.kn, t)).collect();
        let v: Vec<Vec<f32>> = (0..gs).map(|t| row(&head.v, t)).collect();
        let log: Vec<f32> = (0..gs)
            .map(|t| if t < len { head.log_decay[g0 + t] } else { 0.0 })
            .collect();
        let beta: Vec<f32> = (0..gs)
            .map(|t| if t < len { head.beta[g0 + t] } else { 0.0 })
            .collect();
        let cum = |t: usize| log[..=t].iter().fold(0f32, |acc, x| acc + x);
        let cum_all = log.iter().fold(0f32, |acc, x| acc + x);
        let d = |t: usize, s: usize| exp_reference(cum(t) - cum(s));
        let b: Vec<f32> = (0..gs).map(|t| exp_reference(cum(t))).collect();
        let c: Vec<f32> = (0..gs).map(|t| exp_reference(cum_all - cum(t))).collect();
        let dot = |x: &[f32], y: &[f32]| {
            x.iter()
                .zip(y)
                .fold(0f32, |acc, (p, q)| acc + h(*p) * h(*q))
        };
        let mut a = vec![0f32; gs * gs];
        let mut pm = vec![0f32; gs * gs];
        for t in 0..gs {
            for s in 0..gs {
                if s < t {
                    a[t * gs + s] = (beta[t] * d(t, s)) * dot(&kn[t], &kn[s]);
                }
                if s <= t {
                    pm[t * gs + s] = h(d(t, s) * dot(&qn[t], &kn[s]));
                }
            }
        }
        // the forward substitution, f32, ascending, a step one fused multiply-add of −A
        let mut uhat = vec![vec![0f32; w]; gs];
        let mut wm = vec![vec![0f32; w]; gs];
        for t in 0..gs {
            let bb = beta[t] * b[t];
            for j in 0..w {
                let mut x = beta[t] * v[t][j];
                let mut y = bb * kn[t][j];
                for u in 0..t {
                    x = (-a[t * gs + u]).mul_add(uhat[u][j], x);
                    y = (-a[t * gs + u]).mul_add(wm[u][j], y);
                }
                uhat[t][j] = x;
                wm[t][j] = y;
            }
        }
        // the state as an operand (f16: already an f16 value; TF32: rounded)
        let sh: Vec<f32> = state.iter().map(|x| h(*x)).collect();
        // U = Û - W S
        let mut uh = vec![vec![0f32; w]; gs];
        for t in 0..gs {
            for j in 0..w {
                let mut x = 0f32;
                for i in 0..w {
                    x += h(wm[t][i]) * sh[i * w + j];
                }
                uh[t][j] = h(uhat[t][j] - x);
            }
        }
        // o_t = (b_t q_t)ᵀ S + Σ_s P_ts u_s
        for t in 0..len {
            let bq: Vec<f32> = qn[t].iter().map(|x| h(b[t] * x)).collect();
            for j in 0..w {
                let mut x = 0f32;
                for i in 0..w {
                    x += bq[i] * sh[i * w + j];
                }
                let mut y = 0f32;
                for s in 0..gs {
                    y += pm[t * gs + s] * uh[s][j];
                }
                out[(g0 + t) * w + j] = x + y;
            }
        }
        // S <- b_15 S + Σ_s (c_s k_s) u_sᵀ (one fused multiply-add), rounded to the stored format
        let ck: Vec<Vec<f32>> = (0..gs)
            .map(|s| kn[s].iter().map(|x| h(c[s] * x)).collect())
            .collect();
        let bg = b[gs - 1];
        for i in 0..w {
            for j in 0..w {
                let mut x = 0f32;
                for s in 0..gs {
                    x += ck[s][i] * uh[s][j];
                }
                state[i * w + j] = stored(state[i * w + j].mul_add(bg, x));
            }
        }
    }
    out
}

/// The kernel's last step on the host: raw rows `o` (`[token][128]`) to the final outputs with the gates `z`
/// (`[token][128]`) and the gains `norm`, row by row in `delta_finish_f32`'s operations
/// (`super::recurrence::delta_finish_reference`), so it answers the card's bits over the same raw rows; `gate` the
/// output gate's activation.
#[must_use]
pub fn delta_group_finish(
    o: &[f32],
    z: &[f32],
    norm: &[f32],
    eps: f32,
    gate: OutputGate,
) -> Vec<f32> {
    let w = GROUP_STATE_WIDTH as usize;
    o.chunks(w)
        .zip(z.chunks(w))
        .flat_map(|(row, z)| delta_finish_reference(row, z, norm, eps, gate))
        .collect()
}

#[cfg(test)]
mod tests {
    /// **The fused convolution's raw rows are addressed in 64 bits** (the review of 6ee6a6f71): the row, signed (a
    /// halo row before a launch's first is negative), is widened before its product with the channels, so a valid
    /// element past 2^31 (two seats of 131,072 rows of 10,240 channels: seat 1, row 78,643, channel 2,048 is element
    /// 2^31) is not wrapped into an offset 8 GiB before `mixed`: every sign extension of the kernel feeds a 64-bit
    /// product with the channels. The launch refuses rows past 2^31.
    #[test]
    fn the_fused_convolutions_rows_are_addressed_in_64_bits() {
        let kernel =
            delta_group_conv_f32(Target::Sm121a, 128, StateFormat::F16, OutputGate::Silu).unwrap();
        let ptx = kernel.image.text();
        let lines: Vec<&str> = ptx.lines().map(str::trim).collect();
        let signed: Vec<usize> = (0..lines.len())
            .filter(|&i| lines[i].starts_with("cvt.s64.s32"))
            .collect();
        assert!(!signed.is_empty(), "the raw rows' signed row");
        for i in signed {
            let wide = lines[i]["cvt.s64.s32 ".len()..]
                .split(',')
                .next()
                .unwrap()
                .trim();
            assert!(
                lines[i + 1].starts_with("cvt.u64.u32")
                    && lines[i + 2].starts_with(&format!("mul.lo.s64 {wide}, {wide},")),
                "the signed row {wide} is multiplied in 64 bits: {:?}",
                &lines[i..i + 3]
            );
        }
        assert!(delta_group_conv_launch_config(StateFormat::F16, 2, 131_072, 48).is_some());
        assert!(delta_group_conv_launch_config(StateFormat::F16, 1, 1 << 31, 48).is_none());
    }

    use super::*;

    #[test]
    fn delta_group_builds_for_every_target_and_refuses_other_widths_and_formats() {
        for (format, output) in [
            (StateFormat::F16, DeltaGroupOutput::Final),
            (StateFormat::F16, DeltaGroupOutput::Raw),
            (StateFormat::F32, DeltaGroupOutput::Final),
            (StateFormat::F32, DeltaGroupOutput::Raw),
        ] {
            let kernel = delta_group_f32(
                Target::Sm121a,
                128,
                format,
                output,
                OutputGate::Silu,
                PageStride::Packed,
            )
            .unwrap();
            let text = kernel.image.text();
            if format == StateFormat::F16 {
                assert!(text.contains("mma.sync.aligned.m16n8k16"));
            } else {
                assert!(text.contains("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32"));
                assert!(text.contains("cvt.rna.tf32.f32"));
                assert!(!text.contains(".f16.f16"));
            }
            for target in [Target::Sm86, Target::Sm89] {
                delta_group_f32(
                    target,
                    128,
                    format,
                    output,
                    OutputGate::Silu,
                    PageStride::Packed,
                )
                .unwrap();
            }
        }
        // one block an SM: the SM's 99 KB of shared memory a block (sm_86 and sm_121a alike)
        const {
            assert!(layout(false).bytes <= 99 * 1024 && layout(true).bytes <= 99 * 1024);
        };
        assert_eq!(delta_group_shared_bytes(StateFormat::F16), 67_712);
        assert_eq!(delta_group_shared_bytes(StateFormat::F32), 85_120);
        for width in [0, 64, 96, 100, 256] {
            assert!(
                delta_group_f32(
                    Target::Sm121a,
                    width,
                    StateFormat::F16,
                    DeltaGroupOutput::Raw,
                    OutputGate::Silu,
                    PageStride::Packed,
                )
                .is_err(),
                "width {width}"
            );
        }
        assert!(
            delta_group_f32(
                Target::Sm121a,
                128,
                StateFormat::Bf16,
                DeltaGroupOutput::Raw,
                OutputGate::Silu,
                PageStride::Packed,
            )
            .is_err()
        );
        let config = |parts, output| {
            delta_group_launch_config(StateFormat::F32, 1, 48, parts, output).map(|c| c.grid)
        };
        assert_eq!(config(1, DeltaGroupOutput::Final), Some([48, 1, 1]));
        assert_eq!(config(4, DeltaGroupOutput::Raw), Some([48, 1, 4]));
        assert_eq!(config(2, DeltaGroupOutput::Final), None);
        assert_eq!(config(3, DeltaGroupOutput::Raw), None);
        assert_eq!(config(8, DeltaGroupOutput::Raw), None);
        assert!(
            delta_group_launch_config(StateFormat::F16, 0, 48, 1, DeltaGroupOutput::Raw).is_none()
        );
    }

    /// The table's entries as the design note and the GB10's measurement fixed them.
    #[test]
    fn the_column_parts_table_holds_its_entries() {
        use StateFormat::{F16, F32};
        for heads in [48, 24, 12] {
            for format in [F16, F32] {
                assert_eq!(delta_group_column_parts(Target::Sm121a, format, heads), 1);
            }
        }
        for target in [Target::Sm86, Target::Sm89] {
            assert_eq!(delta_group_column_parts(target, F16, 48), 1);
            assert_eq!(delta_group_column_parts(target, F16, 24), 2);
            assert_eq!(delta_group_column_parts(target, F16, 12), 4);
            assert_eq!(delta_group_column_parts(target, F32, 48), 1);
            assert_eq!(delta_group_column_parts(target, F32, 24), 2);
            assert_eq!(delta_group_column_parts(target, F32, 12), 4);
            assert_eq!(delta_group_column_parts(target, F32, 7), 1);
        }
        // every entry is a part count the launch takes
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            for format in [F16, F32] {
                for heads in [48, 24, 12] {
                    let parts = delta_group_column_parts(target, format, heads);
                    assert!(
                        delta_group_launch_config(format, 1, heads, parts, DeltaGroupOutput::Raw)
                            .is_some()
                    );
                }
            }
        }
    }

    /// The split launch's table, its records and its shared memory: split at a rank's 12 and 24 heads of an `f32`
    /// state on sm_86 and sm_89, never at one card's 48, over an `f16` or `bf16` state or on sm_121a; every block fits
    /// the SM's 99 KB; both kernels build everywhere.
    #[test]
    fn the_split_launch_holds_its_table_and_its_bytes() {
        use StateFormat::{Bf16, F16, F32};
        for target in [Target::Sm86, Target::Sm89] {
            assert!(delta_group_split(target, F32, 12));
            assert!(delta_group_split(target, F32, 24));
            assert!(!delta_group_split(target, F32, 48));
            assert!(!delta_group_split(target, F32, 7));
            for heads in [12, 24, 48] {
                assert!(!delta_group_split(target, F16, heads));
                assert!(!delta_group_split(target, Bf16, heads));
            }
        }
        for heads in [12, 24, 48] {
            assert!(!delta_group_split(Target::Sm121a, F32, heads));
        }
        assert_eq!(delta_group_record_bytes(F16), 22_288);
        assert_eq!(delta_group_record_bytes(F32), 39_696);
        // the tail's first word is b_15, and the record's chunks are whole 16-byte copies
        for tf32 in [false, true] {
            let chain = chain_layout(tf32);
            assert_eq!(chain.b + 4 * (G - 1), record_body(tf32));
            assert_eq!(record_body(tf32) % 16, 0);
        }
        const {
            assert!(
                chain_layout(false).bytes <= 99 * 1024 && chain_layout(true).bytes <= 99 * 1024
            );
            assert!(
                delta_group_products_shared_bytes(StateFormat::F16) <= 99 * 1024
                    && delta_group_products_shared_bytes(StateFormat::F32) <= 99 * 1024
            );
        };
        assert_eq!(chain_layout(false).bytes, 44_576);
        assert_eq!(chain_layout(true).bytes, 81_440);
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            for format in [F16, F32] {
                let products = delta_group_products_f32(target, 128, format).unwrap();
                assert!(products.image.text().contains("st.global.v4"));
                for output in [DeltaGroupOutput::Final, DeltaGroupOutput::Raw] {
                    let chain =
                        delta_group_chain_f32(target, 128, format, output, OutputGate::Silu)
                            .unwrap();
                    assert!(chain.image.text().contains("cp.async.cg.shared.global"));
                    assert_eq!(
                        chain.image.text().contains("bar.arrive 1, 128;"),
                        format == F32
                    );
                }
            }
        }
        let products = |seats, groups| {
            delta_group_products_launch_config(F32, seats, 12, groups, 82).map(|c| c.grid)
        };
        assert_eq!(products(1, 1), Some([12, 1, 1]));
        assert_eq!(products(1, 16), Some([82, 1, 1]));
        assert_eq!(products(0, 16), None);
        assert_eq!(
            delta_group_chain_launch_config(F32, 2, 12, 4, DeltaGroupOutput::Raw)
                .map(|c| (c.grid, c.dynamic_shared_bytes)),
            Some(([12, 2, 4], 81_440))
        );
    }

    #[test]
    fn round_tf32_is_the_cards_rounding() {
        // ten fraction bits: 1 + 2^-11 is a tie, away from zero
        assert_eq!(round_tf32(1.0 + 1.0 / 2048.0), 1.0 + 1.0 / 1024.0);
        assert_eq!(round_tf32(-(1.0 + 1.0 / 2048.0)), -(1.0 + 1.0 / 1024.0));
        assert_eq!(round_tf32(1.0 + 1.0 / 4096.0), 1.0);
        assert_eq!(round_tf32(f32::INFINITY), f32::INFINITY);
        assert!(round_tf32(f32::NAN).is_nan());
    }

    /// A short last group answers the first rows of a full one: the host form's rows for `n` tokens are the first `n`
    /// rows of 32 tokens, on both roads.
    #[test]
    fn the_host_form_is_prefix_causal() {
        let mut seed = 0x9e37_79b9u64;
        let mut unit = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
        };
        let n = 32usize;
        let w = GROUP_STATE_WIDTH as usize;
        let q: Vec<f32> = (0..n * w).map(|_| unit()).collect();
        let kk: Vec<f32> = (0..n * w).map(|_| unit()).collect();
        let v: Vec<f32> = (0..n * w).map(|_| unit()).collect();
        let alpha: Vec<f32> = (0..n).map(|_| 2.0 * unit()).collect();
        let beta: Vec<f32> = (0..n).map(|_| 2.0 * unit()).collect();
        let whole = delta_group_prepare(&q, &kk, &v, &alpha, &beta, 0.3, -2.0, 1e-6, 0.088);
        let state0: Vec<f32> = (0..w * w).map(|_| round_f16(0.1 * unit())).collect();
        for format in [StateFormat::F16, StateFormat::F32] {
            let all = delta_group_reference(&whole, &mut state0.clone(), format);
            for cut in [1usize, 15, 17, 31] {
                let part = delta_group_prepare(
                    &q[..cut * w],
                    &kk[..cut * w],
                    &v[..cut * w],
                    &alpha[..cut],
                    &beta[..cut],
                    0.3,
                    -2.0,
                    1e-6,
                    0.088,
                );
                let got = delta_group_reference(&part, &mut state0.clone(), format);
                assert_eq!(got.as_slice(), &all[..cut * w], "{format:?}, {cut} tokens");
            }
        }
    }
}
