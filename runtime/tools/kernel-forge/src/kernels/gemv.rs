// =============================================================================
// File: gemv.rs
// Description: The matrix-vector products a continuation runs on. A matrix instruction covers sixteen columns and a continuation has one, so the tiled form spends its whole weight stream on a shape that answers one token in sixteen lanes; these read a row the way it is stored — sixteen lanes over one contiguous run — and reduce across the lanes at the end. Two steps are in flight at once, because a wave that waits for its own load has nothing to do until it lands.
// Example: kernel-forge gemv-q8 backends/amd/asm/q8_gemv_f16_gfx1201_v1.s
// =============================================================================

use crate::asm::Source;

/// Lanes that share a row, and rows a wave answers at once. Sixteen lanes cover a step of a row
/// with one sixteen-byte load each, which is the whole contiguous run in four cache lines.
///
/// Two other shapes were measured and are worse in the model, whatever they do standing alone. A
/// whole wave to one row halves the number of memory streams open at once and took the standalone
/// twenty-step rate from `401` to `451 GB/s` — and the continuation from `24.87` to `22.78 t/s`,
/// because it also halves the bytes a load instruction carries. The same two rows one after
/// another rather than at once, which keeps the wave count and still opens one stream, was worse
/// still at `22.42`.
const LANES_PER_ROW: usize = 16;
/// Rows of the plane a workgroup answers, which is the group the resident layout holds together.
const ROWS_PER_GROUP: usize = 32;
/// Pairs of rows the `Q8_0` product answers at once. Two of them — four rows a wave, half the
/// waves over the same plane, one read of the token for twice the weight — was measured and
/// answers the same in the same time, which is what says this product is bound by the stream it
/// reads and by nothing about how it is cut up.
const PAIRS: usize = 1;
/// One step of the resident Q8_0 layout: eight scales, then the bytes they scale.
const Q8_STEP_BYTES: usize = 16 + 256;
/// One step of the stored `Q4_K` layout: a scale, a minimum, twelve packed sub-block scales and
/// a hundred and twenty-eight nibble pairs.
const Q4_STEP_BYTES: usize = 144;
/// Elements one step covers.
const STEP_ELEMENTS: usize = 256;

/// Threads that take part in the normalization the producer carries. The standalone pass runs two
/// hundred and fifty-six of them, and this has to reduce in exactly that order to produce exactly
/// that half-precision row, so the rest of the workgroup stands aside for it.
const NORM_THREADS: usize = 256;
const NORM_WAVES: usize = NORM_THREADS / 32;
/// Whole passes over the row the normalization keeps in flight at once, and the register banks they
/// land in. Both banks are above every register the contraction uses in the narrower of the two
/// products, so this costs no allocation: by the time the epilogue runs, the loop's registers are
/// dead.
const NORM_UNROLL: usize = 4;
const NORM_BANK: u32 = 32;
const NORM_WEIGHT: u32 = 48;

/// Registers shared by both products.
const TOTAL: u32 = 8;
const WEIGHT: u32 = 14;

/// Temporal hints were measured on the weight loads and are not carried: the non-temporal one
/// costs `26.7 -> 25.5 t/s` and the high-temporal one measures the same as no hint at all, so the
/// default policy is already what this stream wants. Where one step's loads land. Two of these are live at once: the second step's loads are issued
/// before the first step's are waited on, so the memory latency of one is spent computing the
/// other rather than stalling on it.
struct Slot {
    quant: u32,
    activation: u32,
    /// The `Q8_0` scale, or the four header words of a `Q4_K` step.
    header: u32,
}

/// **Three, since 2026-08-28, and the third one costs registers.**
///
/// The loop used to run two steps a turn and drain at the end of every turn: eight loads issued,
/// then the wait counter down to zero before the back edge. The memory latency of the turn's *first*
/// load is therefore exposed once per two steps. A third slot amortises that same exposure over
/// three, at the price of fourteen more registers — which is an occupancy cost on a kernel whose
/// whole problem is memory latency, so it is a measurement and not a deduction. `object.rs` carries
/// the matching `compute_pgm_rsrc1`; the two have to move together.
///
/// Swept on `bielik-7b-Q4_K_M`, 128 tokens of continuation, at sixteen waves in the decode attention:
///
/// | slots | registers | prompt 512 | prompt 4 096 |
/// |---:|---:|---:|---:|
/// | 2 | 80 | 1 161.7 ms | 1 290.2 ms |
/// | **3** | **88** | **1 156.4 ms** | **1 278.5 ms** |
/// | 4 | 104 | 1 157.3 ms | 1 280.2 ms |
///
/// **Four is worse than three at both**, by about a tenth of a per cent — the fourth slot's registers
/// cost more occupancy than its load buys latency. Three is where this stands, and the shape of the
/// curve is the reason rather than the winning number: the return turns over between three and four,
/// so a fifth was not measured.
const Q4_SLOTS: [Slot; 3] = [
    Slot {
        quant: 11,
        activation: 22,
        header: 30,
    },
    Slot {
        quant: 59,
        activation: 61,
        header: 69,
    },
    Slot {
        quant: 74,
        activation: 76,
        header: 84,
    },
];

/// **The row normalization, run by the last workgroup of the product that produced the row.**
///
/// A normalization of the hidden state moves thirty kilobytes and its kernel takes well under a
/// microsecond, and it cost `0.92 ms` a token — measured by dropping the family from the plan,
/// `27.98 -> 28.72 t/s`. Almost none of that is the work: withholding only its barrier bit recovers
/// `0.36 t/s` of it, and an empty packet on this queue is `1.95 us` unordered and `3.15 us` ordered.
/// What it costs is being a dispatch at all, in a chain where the processor drains between two
/// packets that touch the same row.
///
/// So the product that writes the row normalizes it, at the end of itself. Every workgroup announces
/// itself through one device-scope atomic; the one that finds it was the last reads the finished row
/// back through the level-two cache and writes the half-precision form the next product reads. No
/// workgroup ever waits on another, so there is nothing here that can deadlock when the row has more
/// workgroups than the device holds at once.
///
/// **The reduction is the standalone pass, thread for thread** — two hundred and fifty-six threads,
/// four elements each, the same four `v_fmac_f32`, the same `row_shr` fold, the same two read lanes,
/// the same eight sums through local memory, in the same order — and the store is the same swizzled
/// pair, because the weight decode reads elements in the order `0, 2, 1, 3`. A different order would
/// answer in a different last bit, and the product's answer is a token.
///
/// **What was measured and reverted: the same normalization in the product that *reads* the row.** It
/// staged the normalized row in local memory and the loop read it from there, which is exact and was
/// verified against the frozen token — and it is a loss, `27.88 -> 27.49 t/s`. The reason is
/// arithmetic: a folded consumer pays the row once per workgroup, and the row it has to read is the
/// unnormalized one in single precision plus the weight vector beside it, which is forty kilobytes
/// against the ten it reads today. The gated feed-forward pair of this model is `1088` workgroups, so
/// that is `+0.7 GB` a token. Break-even is near a hundred workgroups and the narrowest product that
/// needs a normalization has a hundred and ninety-two. A producer pays it once.
fn normalize_row(out: &mut Source) {
    out.comment("every wave of this workgroup has stored its rows before anything else happens");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("Nothing more to do unless the caller asks for the normalization: it passes the");
    out.comment("weight vector, and a product whose row nobody normalizes passes zero.");
    out.line("s_mov_b32 exec_lo, -1");
    out.line("s_cmp_eq_u64 s[28:29], 0");
    out.line("s_cbranch_scc1 .Lnonorm");
    out.comment("every wave of the workgroup is past its stores before the workgroup announces it");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.comment(
        "One lane announces the workgroup and learns whether it closed the row. The answer",
    );
    out.comment("lives in that one lane, so it goes through local memory to the rest of them.");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v0");
    out.line("s_mov_b32 s39, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("v_mov_b32 v1, 0");
    out.line("v_mov_b32 v2, 1");
    out.line("global_atomic_add_u32 v3, v1, v2, s[36:37] th:TH_ATOMIC_RETURN scope:SCOPE_DEV");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_add_u32 v3, 1, v3");
    out.line("v_mov_b32 v5, 0");
    out.line("v_mov_b32 v6, 1");
    out.line("v_cmp_eq_u32 vcc_lo, s38, v3");
    out.line("v_cndmask_b32 v5, v5, v6, vcc_lo");
    out.line("v_mov_b32 v7, 32");
    out.line("ds_store_b32 v7, v5");
    out.line("s_mov_b32 exec_lo, s39");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line("v_mov_b32 v7, 32");
    out.line("ds_load_b32 v5, v7");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_readfirstlane_b32 s41, v5");
    out.line("s_cmp_eq_u32 s41, 0");
    out.line("s_cbranch_scc1 .Lnonorm");
    out.comment("The row is complete and this workgroup is the only one still running on it. What");
    out.comment("the others wrote reached the level-two cache before their atomic did, so these");
    out.comment("loads take it from there rather than from a line this workgroup already holds.");
    out.line("s_mov_b32 s24, s11");
    out.line("v_lshlrev_b32 v1, 2, v0");
    out.line("v_mov_b32 v2, 0");
    out.line("s_mov_b32 s16, 0");
    out.line(&format!("v_cmp_gt_u32 vcc_lo, {NORM_THREADS}, v0"));
    out.line("s_mov_b32 s22, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.comment(
        "Pass one: the sum of squares, four elements to a thread, four whole passes over the",
    );
    out.comment("row in flight at once. This runs at the tail of the product with nothing left to");
    out.comment("cover its memory latency, so five loads one after another are five round trips —");
    out.comment(
        "and the registers the contraction used are all dead by now, so the banks are free.",
    );
    out.comment(
        "The order each thread accumulates in does not change, so neither does the answer.",
    );
    out.label(".Lnormsumwide");
    out.line(&format!(
        "s_add_u32 s19, s16, {}",
        NORM_UNROLL * NORM_THREADS * 4
    ));
    out.line("s_cmp_gt_u32 s19, s24");
    out.line("s_cbranch_scc1 .Lnormsum");
    for step in 0..NORM_UNROLL {
        out.line("v_add_u32 v4, s16, v1");
        out.line(&format!("v_add_u32 v4, {}, v4", step * NORM_THREADS * 4));
        out.line("v_lshlrev_b32 v4, 2, v4");
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v4, s[4:5] scope:SCOPE_DEV",
            NORM_BANK + step as u32 * 4,
            NORM_BANK + step as u32 * 4 + 3
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    for index in 0..NORM_UNROLL as u32 * 4 {
        out.line(&format!("v_fmac_f32 v2, v{0}, v{0}", NORM_BANK + index));
    }
    out.line(&format!(
        "s_add_u32 s16, s16, {}",
        NORM_UNROLL * NORM_THREADS * 4
    ));
    out.line("s_branch .Lnormsumwide");
    out.comment("what the row has left over after those");
    out.label(".Lnormsum");
    out.line("s_cmp_ge_u32 s16, s24");
    out.line("s_cbranch_scc1 .Lnormsumdone");
    out.line("v_add_u32 v3, s16, v1");
    out.line("v_cmp_lt_u32 vcc_lo, v3, s24");
    out.line("s_and_saveexec_b32 s17, vcc_lo");
    out.line("v_lshlrev_b32 v4, 2, v3");
    out.line("global_load_dwordx4 v[16:19], v4, s[4:5] scope:SCOPE_DEV");
    out.line("s_waitcnt vmcnt(0)");
    for index in 0..4 {
        out.line(&format!("v_fmac_f32 v2, v{0}, v{0}", 16 + index));
    }
    out.line("s_mov_b32 exec_lo, s17");
    out.line(&format!("s_add_u32 s16, s16, {}", NORM_THREADS * 4));
    out.line("s_cmp_lt_u32 s16, s24");
    out.line("s_cbranch_scc1 .Lnormsum");
    out.label(".Lnormsumdone");
    out.comment("across the wave, then across the workgroup");
    for shift in [1, 2, 4, 8] {
        out.line(&format!(
            "v_add_f32 v2, v2, v2 row_shr:{shift} bound_ctrl:0"
        ));
    }
    out.line("v_readlane_b32 s18, v2, 15");
    out.line("v_mov_b32 v6, s18");
    out.line("v_add_f32 v2, v2, v6");
    out.line("v_readlane_b32 s18, v2, 31");
    out.line("v_lshrrev_b32 v7, 5, v0");
    out.line("v_and_b32 v8, 31, v0");
    out.line("v_lshlrev_b32 v9, 2, v7");
    out.line("v_mov_b32 v10, s18");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v8");
    out.line("s_and_saveexec_b32 s17, vcc_lo");
    out.line("ds_store_b32 v9, v10");
    out.line("s_mov_b32 exec_lo, s17");
    out.line("s_mov_b32 exec_lo, s22");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line("v_mov_b32 v11, 0");
    out.line("v_mov_b32 v12, 0");
    for wave in 0..NORM_WAVES {
        out.line(&format!("ds_load_b32 v13, v11 offset:{}", wave * 4));
        out.line("s_waitcnt lgkmcnt(0)");
        out.line("v_add_f32 v12, v12, v13");
    }
    out.line("v_mul_f32 v12, s31, v12");
    out.line("v_add_f32 v12, s30, v12");
    out.line("v_sqrt_f32 v12, v12");
    out.line("v_rcp_f32 v14, v12");
    out.comment(
        "pass two: scale, weight, and the swizzled half-precision pair the next product reads",
    );
    out.line(&format!("v_cmp_gt_u32 vcc_lo, {NORM_THREADS}, v0"));
    out.line("s_and_b32 exec_lo, s22, vcc_lo");
    out.line("s_mov_b32 s16, 0");
    out.comment("the same four passes in flight on the way back out, the row beside its weight");
    out.label(".Lnormscalewide");
    out.line(&format!(
        "s_add_u32 s19, s16, {}",
        NORM_UNROLL * NORM_THREADS * 4
    ));
    out.line("s_cmp_gt_u32 s19, s24");
    out.line("s_cbranch_scc1 .Lnormscale");
    for step in 0..NORM_UNROLL as u32 {
        out.line("v_add_u32 v3, s16, v1");
        out.line(&format!(
            "v_add_u32 v3, {}, v3",
            step as usize * NORM_THREADS * 4
        ));
        out.line("v_lshlrev_b32 v4, 2, v3");
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v4, s[4:5] scope:SCOPE_DEV",
            NORM_BANK + step * 4,
            NORM_BANK + step * 4 + 3
        ));
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v4, s[28:29]",
            NORM_WEIGHT + step * 4,
            NORM_WEIGHT + step * 4 + 3
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    for step in 0..NORM_UNROLL as u32 {
        let value = NORM_BANK + step * 4;
        for index in 0..4 {
            out.line(&format!("v_mul_f32 v{0}, v14, v{0}", value + index));
            out.line(&format!(
                "v_mul_f32 v{0}, v{1}, v{0}",
                value + index,
                NORM_WEIGHT + step * 4 + index
            ));
        }
        out.line(&format!("v_cvt_f16_f32 v25, v{}", value));
        out.line(&format!("v_cvt_f16_f32 v26, v{}", value + 2));
        out.line(&format!("v_cvt_f16_f32 v27, v{}", value + 1));
        out.line(&format!("v_cvt_f16_f32 v28, v{}", value + 3));
        out.line("v_pack_b32_f16 v29, v25, v26");
        out.line("v_pack_b32_f16 v30, v27, v28");
        out.line("v_add_u32 v31, s16, v1");
        out.line(&format!(
            "v_add_u32 v31, {}, v31",
            step as usize * NORM_THREADS * 4
        ));
        out.line("v_lshlrev_b32 v31, 1, v31");
        out.line("global_store_dwordx2 v31, v[29:30], s[34:35]");
    }
    out.line(&format!(
        "s_add_u32 s16, s16, {}",
        NORM_UNROLL * NORM_THREADS * 4
    ));
    out.line("s_branch .Lnormscalewide");
    out.label(".Lnormscale");
    out.line("s_cmp_ge_u32 s16, s24");
    out.line("s_cbranch_scc1 .Lnormscaledone");
    out.line("v_add_u32 v3, s16, v1");
    out.line("v_cmp_lt_u32 vcc_lo, v3, s24");
    out.line("s_and_saveexec_b32 s17, vcc_lo");
    out.line("v_lshlrev_b32 v4, 2, v3");
    out.line("global_load_dwordx4 v[16:19], v4, s[4:5] scope:SCOPE_DEV");
    out.line("global_load_dwordx4 v[20:23], v4, s[28:29]");
    out.line("s_waitcnt vmcnt(0)");
    for index in 0..4 {
        out.line(&format!("v_mul_f32 v{0}, v14, v{0}", 16 + index));
        out.line(&format!(
            "v_mul_f32 v{0}, v{1}, v{0}",
            16 + index,
            20 + index
        ));
    }
    out.line("v_cvt_f16_f32 v25, v16");
    out.line("v_cvt_f16_f32 v26, v18");
    out.line("v_cvt_f16_f32 v27, v17");
    out.line("v_cvt_f16_f32 v28, v19");
    out.line("v_pack_b32_f16 v29, v25, v26");
    out.line("v_pack_b32_f16 v30, v27, v28");
    out.line("v_lshlrev_b32 v31, 1, v3");
    out.line("global_store_dwordx2 v31, v[29:30], s[34:35]");
    out.line("s_mov_b32 exec_lo, s17");
    out.line(&format!("s_add_u32 s16, s16, {}", NORM_THREADS * 4));
    out.line("s_cmp_lt_u32 s16, s24");
    out.line("s_cbranch_scc1 .Lnormscale");
    out.label(".Lnormscaledone");
    out.line("s_mov_b32 exec_lo, s22");
    out.comment("The counter goes back to zero for the next token: every other workgroup of this");
    out.comment("row has already passed it, so there is nobody left to race with.");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v0");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("v_mov_b32 v1, 0");
    out.line("v_mov_b32 v2, 0");
    out.line("s_waitcnt vmcnt(0)");
    out.line("global_store_dword v1, v2, s[36:37] scope:SCOPE_DEV");
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Lnonorm");
}

/// The opening both products share: which two rows this wave answers, and where in the weight
/// stream they start.
fn rows(out: &mut Source, step_bytes: usize, pairs: usize) {
    let rows_per_wave = pairs * (32 / LANES_PER_ROW);
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s12, s[0:1], 0x30");
    out.comment(
        "the normalization this product runs at the end of itself: the weight vector, then",
    );
    out.comment("epsilon and one over the width, where the half form goes, the counter the");
    out.comment("workgroups announce themselves through and how many of them there are");
    out.line("s_load_dwordx2 s[28:29], s[0:1], 0x38");
    out.line("s_load_dwordx2 s[30:31], s[0:1], 0x40");
    out.line("s_load_dwordx2 s[34:35], s[0:1], 0x48");
    out.line("s_load_dwordx2 s[36:37], s[0:1], 0x50");
    out.line("s_load_dword s38, s[0:1], 0x58");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    out.comment(
        "Which of the group's rows this half of the wave answers. The resident layout holds",
    );
    out.comment(
        "the group's step in one run, so a workgroup reads one stream and this is an offset",
    );
    out.comment("inside it rather than a row stride away.");
    out.line(&format!("v_mul_u32_u24 v9, {rows_per_wave}, v2"));
    out.line("v_add_u32 v9, v4, v9");
    out.line(&format!("s_mul_i32 s14, ttmp9, {ROWS_PER_GROUP}"));
    out.line("v_add_u32 v5, s14, v9");
    out.line(&format!(
        "s_mul_i32 s15, s10, {}",
        step_bytes * ROWS_PER_GROUP
    ));
    out.line("v_mov_b32 v6, s15");
    out.line("v_mul_lo_u32 v6, ttmp9, v6");
    out.line(&format!("v_mul_u32_u24 v9, {step_bytes}, v9"));
    out.line("v_add_u32 v6, v9, v6");
}

/// The loop that runs a body **three** times a turn, with up to two steps left over.
///
/// The remainder is `count - (count / 3) * 3`, computed rather than masked because three is not a
/// power of two, and it is spent one step at a time: a tail of two runs the single-step body twice
/// rather than needing a fourth shape. `body` is emitted for the triple and again for one step, so a
/// step's shape is still written once.
fn pipeline3(out: &mut Source, tag: &str, mut body: impl FnMut(&mut Source, usize)) {
    out.comment("Three steps a turn, all three in flight before the first is waited on. What is");
    out.comment("left over when the count is not a multiple of three runs one step at a time.");
    out.line("s_mul_hi_u32 s18, s10, 0xaaaaaaab");
    out.line("s_lshr_b32 s18, s18, 1");
    out.line("s_mov_b32 s16, 0");
    out.line("s_cmp_eq_u32 s18, 0");
    out.line(&format!("s_cbranch_scc1 .Ltail{tag}"));
    out.label(&format!(".Ltriple{tag}"));
    body(out, 3);
    out.line("s_add_u32 s16, s16, 1");
    out.line("s_cmp_lt_u32 s16, s18");
    out.line(&format!("s_cbranch_scc1 .Ltriple{tag}"));
    out.label(&format!(".Ltail{tag}"));
    // The remainder, as a count of single steps still to run.
    out.line("s_mul_i32 s19, s18, 3");
    out.line("s_sub_u32 s19, s10, s19");
    out.line("s_mov_b32 s16, 0");
    out.label(&format!(".Lone{tag}"));
    out.line("s_cmp_lt_u32 s16, s19");
    out.line(&format!("s_cbranch_scc0 .Ldone{tag}"));
    body(out, 1);
    out.line("s_add_u32 s16, s16, 1");
    out.line(&format!("s_branch .Lone{tag}"));
    out.label(&format!(".Ldone{tag}"));
}

/// The loop that runs a body twice a turn and once more when the step count is odd. `body` is
/// emitted for the paired steps and again for the tail, so the shape of a step is written once.
fn pipeline(out: &mut Source, tag: &str, mut body: impl FnMut(&mut Source, bool)) {
    out.comment("Two steps a turn, both in flight before either is waited on. What is left over");
    out.comment("when the count is odd runs once at the end.");
    out.line("s_lshr_b32 s18, s10, 1");
    out.line("s_mov_b32 s16, 0");
    out.line("s_cmp_eq_u32 s18, 0");
    out.line(&format!("s_cbranch_scc1 .Ltail{tag}"));
    out.label(&format!(".Lpair{tag}"));
    body(out, true);
    out.line("s_add_u32 s16, s16, 1");
    out.line("s_cmp_lt_u32 s16, s18");
    out.line(&format!("s_cbranch_scc1 .Lpair{tag}"));
    out.label(&format!(".Ltail{tag}"));
    out.line("s_and_b32 s19, s10, 1");
    out.line("s_cmp_eq_u32 s19, 0");
    out.line(&format!("s_cbranch_scc1 .Ldone{tag}"));
    body(out, false);
    out.label(&format!(".Ldone{tag}"));
}

/// **The row normalization cannot be carried by the products around it, and the reason is the
/// container.** Written and reverted: the product that answers a row wrote the half-precision form
/// the next product reads — the row times the normalization's weight — plus one partial sum of
/// squares a workgroup, and the next product summed those partials and folded the reciprocal into
/// its own answer, which is exact because the reciprocal is a scalar. Both halves work on their own;
/// together they do not, because what they move into half precision is the row **before** it is
/// normalized. Normalized, a row's elements span about four decades and sit around one, which is
/// what half precision is for. Unnormalized they carry the residual's own magnitude as well, and
/// that spans several more decades over sixty-four blocks: with a fixed `2^-6` the frozen prompt's
/// first continuation token is right and the second is not, and with no scale at all the answer is
/// nonsense from the first — the top of the range overflows. A single fixed exponent cannot hold
/// both ends, which is why the normalization stays a pass of its own and why the reference fuses it
/// with the residual add instead of with a product.
///
/// What would work and was not built: a per-workgroup exponent beside each partial, which is a
/// microscaled block format for the activation, or a wider exponent than half precision has.
///
/// The sixteen lanes of a row are one row of the permutation network, so their sum folds in four
/// steps, each lane taking the one above it. Only lane zero is read, and every value that reaches
/// it came from inside its own row.
fn reduce(out: &mut Source, pairs: usize) {
    for pair in 0..pairs {
        let total = TOTAL + pair as u32;
        for shift in [8, 4, 2, 1] {
            out.line(&format!(
                "v_add_f32_dpp v{total}, v{total}, v{total} row_shl:{shift} row_mask:0xf bank_mask:0xf"
            ));
        }
    }
    out.line("v_cmp_eq_u32 vcc_lo, 0, v3");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("v_lshlrev_b32 v5, 2, v5");
    out.comment("A residual add is a pass over the same row this store is already touching, so");
    out.comment(
        "when the caller asks for one it happens here rather than in a dispatch of its own.",
    );
    for pair in 0..pairs {
        let total = TOTAL + pair as u32;
        let offset = pair * 2 * 4;
        out.line("s_cmp_eq_u32 s12, 0");
        out.line(&format!("s_cbranch_scc1 .Lstore{pair}"));
        out.line(&format!(
            "global_load_dword v14, v5, s[4:5] offset:{offset}"
        ));
        out.line("s_waitcnt vmcnt(0)");
        out.line(&format!("v_add_f32 v{total}, v14, v{total}"));
        out.label(&format!(".Lstore{pair}"));
        out.line(&format!(
            "global_store_dword v5, v{total}, s[4:5] offset:{offset}"
        ));
    }
    normalize_row(out);
    out.line("s_endpgm");
}

pub fn q8() -> String {
    let mut out = Source::new(
        "q8_gemv_f16_gfx1201_v1.s",
        "gfx1201 Q8_0 matrix-vector product for a single token. Sixteen lanes cover one row's step with one sixteen-byte load each, two rows of the group at a time and two of those pairs a wave, a biased byte in the mantissa of a half reads back as 1152 + q exactly, and the partial sums are reduced across the lanes once at the end.",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s12, s[0:1], 0x30");
    out.comment(
        "the normalization this product runs at the end of itself: the weight vector, then",
    );
    out.comment("epsilon and one over the width, where the half form goes, the counter the");
    out.comment("workgroups announce themselves through and how many of them there are");
    out.line("s_load_dwordx2 s[28:29], s[0:1], 0x38");
    out.line("s_load_dwordx2 s[30:31], s[0:1], 0x40");
    out.line("s_load_dwordx2 s[34:35], s[0:1], 0x48");
    out.line("s_load_dwordx2 s[36:37], s[0:1], 0x50");
    out.line("s_load_dword s38, s[0:1], 0x58");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    out.comment(
        "Four rows a wave: two pairs, and a pair is the two halves of the wave. Fewer waves",
    );
    out.comment("over the same plane is fewer launches and one read of the token for twice the");
    out.comment("weight, and the second pair sits a fixed offset inside the group's own run.");
    out.line(&format!("s_mul_i32 s14, ttmp9, {ROWS_PER_GROUP}"));
    out.line(&format!("v_mul_u32_u24 v5, {}, v2", PAIRS * 2));
    out.line("v_add_u32 v5, v4, v5");
    out.line(&format!(
        "s_mul_i32 s15, s10, {}",
        Q8_STEP_BYTES * ROWS_PER_GROUP
    ));
    out.line("v_mov_b32 v6, s15");
    out.line("v_mul_lo_u32 v6, ttmp9, v6");
    out.line(&format!("v_mul_u32_u24 v39, {Q8_STEP_BYTES}, v5"));
    out.line("v_add_u32 v6, v39, v6");
    out.line("v_add_u32 v5, s14, v5");
    out.comment("the scale of this lane's sub-block, then its sixteen bytes of the run");
    out.line("v_and_b32 v7, 14, v3");
    out.line("v_add_u32 v7, v6, v7");
    out.line("v_lshlrev_b32 v39, 4, v3");
    out.line("v_add_u32 v6, 16, v6");
    out.line("v_add_u32 v6, v39, v6");
    out.comment("the token, in the order a single mask over a packed word produces");
    out.line("v_lshlrev_b32 v38, 5, v3");
    out.line("v_mov_b32 v12, 0x64006400");
    out.line("v_mov_b32 v13, 0xe480e480");
    out.line("v_mov_b32 v8, 0");
    out.line("v_mov_b32 v9, 0");

    // slot: activation base, then two pairs of quantized words and their two scales
    let slots: [(u32, [u32; 2], [u32; 2]); 2] =
        [(22, [40, 44], [56, 57]), (30, [48, 52], [58, 59])];
    let pair_offset = 2 * Q8_STEP_BYTES;
    let issue = |out: &mut Source, slot: &(u32, [u32; 2], [u32; 2])| {
        let (activation, quant, header) = slot;
        for pair in 0..2 {
            out.line(&format!(
                "global_load_ushort v{}, v7, s[6:7] offset:{}",
                header[pair],
                pair * pair_offset
            ));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v6, s[6:7] offset:{}",
                quant[pair],
                quant[pair] + 3,
                pair * pair_offset
            ));
        }
        out.line(&format!(
            "global_load_dwordx4 v[{activation}:{}], v38, s[8:9]",
            activation + 3
        ));
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v38, s[8:9] offset:16",
            activation + 4,
            activation + 7
        ));
        out.line(&format!(
            "v_add_u32 v6, {}, v6",
            Q8_STEP_BYTES * ROWS_PER_GROUP
        ));
        out.line(&format!(
            "v_add_u32 v7, {}, v7",
            Q8_STEP_BYTES * ROWS_PER_GROUP
        ));
        out.line(&format!("v_add_u32 v38, {}, v38", STEP_ELEMENTS * 2));
    };
    let compute = |out: &mut Source, slot: &(u32, [u32; 2], [u32; 2])| {
        let (activation, quant, header) = slot;
        out.comment("A biased byte placed in the mantissa field of a half with exponent seed");
        out.comment("0x6400 reads back as 1024 + b exactly, and the bias itself is 128, so one");
        out.comment("subtraction of 1152 leaves the stored value. One mask reaches bytes zero and");
        out.comment("two of a word, so what this produces is the order the token is stored in.");
        for pair in 0..2 {
            for word in 0..4 {
                let source = quant[pair] + word;
                let target = WEIGHT + 2 * word;
                out.line(&format!(
                    "v_and_or_b32 v{target}, v{source}, 0x00ff00ff, v12"
                ));
                out.line(&format!("v_lshrrev_b32 v{}, 8, v{source}", target + 1));
                out.line(&format!(
                    "v_and_or_b32 v{0}, v{0}, 0x00ff00ff, v12",
                    target + 1
                ));
            }
            for index in 0..8 {
                out.line(&format!("v_pk_add_f16 v{0}, v{0}, v13", WEIGHT + index));
            }
            let accumulator = 10 + pair as u32;
            out.line(&format!("v_mov_b32 v{accumulator}, 0"));
            for index in 0..8 {
                out.line(&format!(
                    "v_dot2_f32_f16 v{accumulator}, v{}, v{}, v{accumulator}",
                    WEIGHT + index,
                    activation + index
                ));
            }
            out.comment(
                "this lane's sixteen elements sit in one sub-block, so one scale covers them",
            );
            out.line(&format!("v_cvt_f32_f16 v{0}, v{0}", header[pair]));
            out.line(&format!(
                "v_fmac_f32 v{}, v{accumulator}, v{}",
                8 + pair as u32,
                header[pair]
            ));
        }
    };

    pipeline(&mut out, "", |out, paired| {
        issue(out, &slots[0]);
        if paired {
            issue(out, &slots[1]);
            out.line(&format!("s_waitcnt vmcnt({})", 2 * PAIRS + 2));
            compute(out, &slots[0]);
            out.line("s_waitcnt vmcnt(0)");
            compute(out, &slots[1]);
        } else {
            out.line("s_waitcnt vmcnt(0)");
            compute(out, &slots[0]);
        }
    });
    reduce(&mut out, PAIRS);
    out.finish()
}

/// The `Q4_K` product a continuation runs on. Sixteen lanes cover one super-block's hundred and
/// twenty-eight quantized bytes with one eight-byte load each; a lane's low nibbles are eight
/// elements of one sub-block and its high nibbles are the same eight of the next, so it carries two
/// scales and two minima and reads two aligned groups of the token.
/// **The first vector register the extra columns' activations and totals live in.**
///
/// Column zero keeps every register the single-column product already used, so `q4()` still writes
/// exactly the source this backend carries. Everything a second column needs sits above that,
/// which is why this is a floor rather than a packing: the point is that adding columns cannot move
/// a register the one-column form depends on.
const COLUMN_BASE: u32 = 96;

/// **The Q4_K product over several activation columns, sharing one pass over the weights.**
///
/// A decode step is bound by reading the model: every projection of every layer, `4.43 GB`, in
/// `9.05 ms`, which is `489 GB/s` against a board measured at `567–605 GB/s`. The weight a lane
/// dequantizes into eight registers is then spent on **one** token, so two concurrent requests read
/// the whole model twice and two clients get no more throughput than one. Spending it on `columns`
/// tokens is the whole of this: the stream is read once and the arithmetic is the cheap half.
///
/// What each extra column costs is eight activation registers a pipeline slot, one address register,
/// and one accumulator — the dequantized weight and the sub-block scales are extracted once and used
/// by all of them.
///
/// **It carries no normalization epilogue.** The single-column form fuses the next stage's row
/// normalization into itself and the batched path does not want that: it normalizes `columns` rows
/// with a dispatch of its own before this one runs, the way the tiled product's callers already do.
///
/// `columns == 1` produces the same program `q4()` does, which is what keeps that source reproducing.
pub fn q4_columns(columns: usize) -> String {
    q4_shaped(columns.max(1))
}

pub fn q4() -> String {
    q4_shaped(1)
}

fn q4_shaped(columns: usize) -> String {
    let (file, description) = if columns == 1 {
        (
            "q4_gemv_f16_gfx1201_v1.s".to_owned(),
            "gfx1201 Q4_K matrix-vector product for a single token. Sixteen lanes cover one super-block of a row, each holding eight elements of one sub-block in its low nibbles and eight of the next in its high ones, and the sub-block scale and minimum are applied to the finished sums rather than folded into the operand.".to_owned(),
        )
    } else {
        (
            format!("q4_gemv_f16_c{columns}_gfx1201_v1.s"),
            format!(
                "gfx1201 Q4_K matrix-vector product over {columns} activation columns. The weight a lane dequantizes and the sub-block scales it extracts are spent on all {columns} tokens, so one pass over the model answers {columns} requests: a decode step is bound by that stream and not by the arithmetic. It carries no normalization epilogue, because a batched caller normalizes its rows in a dispatch of its own."
            ),
        )
    };
    let mut out = Source::new(&file, &description);
    rows(&mut out, Q4_STEP_BYTES, 1);
    if columns > 1 {
        out.comment(
            "This shape's own two strides: one activation row, and one output row, both in",
        );
        out.comment("bytes. A hidden row is thousands of bytes and an instruction's offset field");
        out.comment("reaches a few thousand, so the walk between columns is a register and not an");
        out.comment("immediate.");
        out.line("s_load_dwordx2 s[20:21], s[0:1], 0x20");
        out.line("s_waitcnt lgkmcnt(0)");
    }
    // Where each extra column reads and where it accumulates. Column zero keeps the registers the
    // single-column form already had, so that source still reproduces byte for byte.
    let activation_of = |slot: usize, column: usize| -> u32 {
        if column == 0 {
            Q4_SLOTS[slot].activation
        } else {
            COLUMN_BASE + ((column as u32 - 1) * 3 + slot as u32) * 8
        }
    };
    let total_of = |column: usize| -> u32 {
        if column == 0 {
            TOTAL
        } else {
            COLUMN_BASE + (columns as u32 - 1) * 3 * 8 + column as u32 - 1
        }
    };
    // The address each column reads its step from. Column zero walks `v7`; the others walk their own
    // register, one activation row further on each time, because the row stride is far past what an
    // instruction's own offset field reaches.
    let address_of = |column: usize| -> u32 {
        if column == 0 {
            7
        } else {
            COLUMN_BASE + (columns as u32 - 1) * 3 * 8 + columns as u32 - 1 + column as u32 - 1
        }
    };
    out.comment("the header, then this lane's eight bytes of the quantized run");
    out.line("v_lshlrev_b32 v4, 3, v3");
    out.line("v_add_u32 v4, v6, v4");
    out.line("v_add_u32 v4, 16, v4");
    out.comment("Which sub-block pair this lane holds, and where the two aligned groups of the");
    out.comment("token that go with them sit.");
    out.line("v_lshrrev_b32 v38, 2, v3");
    out.line("v_and_b32 v39, 3, v3");
    out.line("v_lshlrev_b32 v7, 7, v38");
    out.line("v_lshl_add_u32 v7, v39, 4, v7");
    out.comment(
        "The first four sub-block pairs take their six bits whole; the last four take four",
    );
    out.comment(
        "bits from one byte and two from the top of another, so the offsets and the widths",
    );
    out.comment("of both forms are settled once, here, and the loop only reads the header.");
    out.line("v_cmp_gt_u32 vcc_lo, 2, v38");
    out.line("s_mov_b32 s17, vcc_lo");
    out.line("v_lshlrev_b32 v40, 4, v38");
    out.line("v_add_u32 v41, -32, v40");
    out.line("v_cndmask_b32 v42, v41, v40, s17");
    out.line("v_add_u32 v43, 8, v42");
    out.line("v_add_u32 v44, 4, v41");
    out.line("v_cndmask_b32 v44, v44, v40, s17");
    out.line("v_add_u32 v45, 8, v44");
    out.line("v_add_u32 v46, 6, v41");
    out.line("v_add_u32 v47, 8, v46");
    out.line("v_mov_b32 v48, 4");
    out.line("v_mov_b32 v49, 6");
    out.line("v_cndmask_b32 v48, v48, v49, s17");
    out.line("v_mov_b32 v49, 2");
    out.line("v_mov_b32 v50, 0");
    out.line("v_cndmask_b32 v49, v49, v50, s17");
    out.comment("the header takes four registers of each slot, so the constants sit apart from it");
    out.line("v_mov_b32 v36, 0x64006400");
    out.line("v_mov_b32 v37, 0xe400e400");
    out.comment("the ones a group sum is a product with, above every slot the loop loads into");
    out.line("v_mov_b32 v73, 0x3c003c00");
    out.line(&format!("v_mov_b32 v{TOTAL}, 0"));
    for column in 1..columns {
        // One activation row further on, and its own running total. The stride arrives as a scalar
        // because a hidden row is thousands of bytes and an instruction's offset field is not.
        out.line(&format!(
            "v_add_u32 v{}, s20, v{}",
            address_of(column),
            address_of(column - 1)
        ));
        out.line(&format!("v_mov_b32 v{}, 0", total_of(column)));
    }

    let issue = |out: &mut Source, slot: &Slot| {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v6, s[6:7]",
            slot.header,
            slot.header + 3
        ));
        out.line(&format!(
            "global_load_dwordx2 v[{}:{}], v4, s[6:7]",
            slot.quant,
            slot.quant + 1
        ));
        let index = Q4_SLOTS
            .iter()
            .position(|candidate| candidate.activation == slot.activation)
            .expect("every slot is one of this product's own");
        for column in 0..columns {
            let activation = activation_of(index, column);
            let address = address_of(column);
            out.line(&format!(
                "global_load_dwordx4 v[{activation}:{}], v{address}, s[8:9]",
                activation + 3
            ));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{address}, s[8:9] offset:64",
                activation + 4,
                activation + 7
            ));
        }
        out.line(&format!(
            "v_add_u32 v4, {}, v4",
            Q4_STEP_BYTES * ROWS_PER_GROUP
        ));
        out.line(&format!(
            "v_add_u32 v6, {}, v6",
            Q4_STEP_BYTES * ROWS_PER_GROUP
        ));
        for column in 0..columns {
            out.line(&format!(
                "v_add_u32 v{0}, {1}, v{0}",
                address_of(column),
                STEP_ELEMENTS * 2
            ));
        }
    };
    let compute = |out: &mut Source, slot: &Slot| {
        let (low, high, header) = (slot.quant, slot.quant + 1, slot.header);
        out.comment(
            "A nibble in the mantissa field of a half with exponent seed 0x6400 reads back",
        );
        out.comment(
            "as 1024 + q exactly, and one mask reaches bytes zero and two of a word, so what",
        );
        out.comment(
            "this produces is the order the token is stored in. The seed is removed before",
        );
        out.comment("the scale is applied, not folded into a term afterwards.");
        for (index, (source, shift)) in [(low, 0), (low, 8), (high, 0), (high, 8)]
            .into_iter()
            .enumerate()
        {
            let target = WEIGHT + index as u32;
            if shift == 0 {
                out.line(&format!(
                    "v_and_or_b32 v{target}, v{source}, 0x000f000f, v36"
                ));
            } else {
                out.line(&format!("v_lshrrev_b32 v13, {shift}, v{source}"));
                out.line(&format!("v_and_or_b32 v{target}, v13, 0x000f000f, v36"));
            }
        }
        for (index, (source, shift)) in [(low, 4), (low, 12), (high, 4), (high, 12)]
            .into_iter()
            .enumerate()
        {
            let target = WEIGHT + 4 + index as u32;
            out.line(&format!("v_lshrrev_b32 v13, {shift}, v{source}"));
            out.line(&format!("v_and_or_b32 v{target}, v13, 0x000f000f, v36"));
        }
        for index in 0..8 {
            out.line(&format!("v_pk_add_f16 v{0}, v{0}, v37", WEIGHT + index));
        }
        out.comment("the two scales and the two minima this lane's pair of sub-blocks carries");
        out.line(&format!(
            "v_cndmask_b32 v51, v{}, v{}, s17",
            header + 3,
            header + 1
        ));
        out.line(&format!(
            "v_cndmask_b32 v52, v{}, v{}, s17",
            header + 3,
            header + 2
        ));
        out.line("v_bfe_u32 v53, v51, v42, v48");
        out.line(&format!("v_bfe_u32 v13, v{}, v46, v49", header + 1));
        out.line("v_lshl_or_b32 v53, v13, 4, v53");
        out.line("v_bfe_u32 v54, v51, v43, v48");
        out.line(&format!("v_bfe_u32 v13, v{}, v47, v49", header + 1));
        out.line("v_lshl_or_b32 v54, v13, 4, v54");
        out.line("v_bfe_u32 v55, v52, v44, v48");
        out.line(&format!("v_bfe_u32 v13, v{}, v46, v49", header + 2));
        out.line("v_lshl_or_b32 v55, v13, 4, v55");
        out.line("v_bfe_u32 v56, v52, v45, v48");
        out.line(&format!("v_bfe_u32 v13, v{}, v47, v49", header + 2));
        out.line("v_lshl_or_b32 v56, v13, 4, v56");
        out.line(&format!("v_cvt_f32_f16 v57, v{header}"));
        out.line(&format!("v_lshrrev_b32 v13, 16, v{header}"));
        out.line("v_cvt_f32_f16 v58, v13");
        for index in 0..4 {
            out.line(&format!("v_cvt_f32_u32 v{0}, v{0}", 53 + index));
        }
        out.line("v_mul_f32 v53, v57, v53");
        out.line("v_mul_f32 v54, v57, v54");
        out.line("v_mul_f32 v55, v58, v55");
        out.line("v_mul_f32 v56, v58, v56");
        // **The weight and its scales are extracted once and spent on every column.** That is the
        // whole of this shape: the stream a decode step is bound by is read one time.
        let index = Q4_SLOTS
            .iter()
            .position(|candidate| candidate.activation == slot.activation)
            .expect("every slot is one of this product's own");
        for column in 0..columns {
            let activation = activation_of(index, column);
            let total = total_of(column);
            out.line("v_mov_b32 v9, 0");
            out.line("v_mov_b32 v10, 0");
            out.line("v_mov_b32 v34, 0");
            out.line("v_mov_b32 v35, 0");
            for element in 0..4 {
                out.line(&format!(
                    "v_dot2_f32_f16 v9, v{}, v{}, v9",
                    WEIGHT + element,
                    activation + element
                ));
            }
            for element in 0..4 {
                out.line(&format!(
                    "v_dot2_f32_f16 v10, v{}, v{}, v10",
                    WEIGHT + 4 + element,
                    activation + 4 + element
                ));
            }
            out.comment(
                "The minimum is a term of its own, so the sum of the token over each group is",
            );
            out.comment("needed beside the sum of the products.");
            for element in 0..4 {
                out.line(&format!(
                    "v_dot2_f32_f16 v34, v73, v{}, v34",
                    activation + element
                ));
            }
            for element in 0..4 {
                out.line(&format!(
                    "v_dot2_f32_f16 v35, v73, v{}, v35",
                    activation + 4 + element
                ));
            }
            out.line(&format!("v_fmac_f32 v{total}, v53, v9"));
            out.line(&format!("v_fma_f32 v{total}, v55, -v34, v{total}"));
            out.line(&format!("v_fmac_f32 v{total}, v54, v10"));
            out.line(&format!("v_fma_f32 v{total}, v56, -v35, v{total}"));
        }
    };

    pipeline3(&mut out, "", |out, steps| {
        for slot in Q4_SLOTS.iter().take(steps) {
            issue(out, slot);
        }
        for (index, slot) in Q4_SLOTS.iter().take(steps).enumerate() {
            // What may still be travelling when this step's arithmetic starts: four loads for every
            // step issued after it. The last one waits on nothing outstanding.
            // Two loads for the weight and two for every column's activation, for every step issued
            // after this one. The last waits on nothing outstanding.
            let outstanding = (steps - 1 - index) * (2 + 2 * columns);
            out.line(&format!("s_waitcnt vmcnt({outstanding})"));
            compute(out, slot);
        }
    });
    if columns == 1 {
        reduce(&mut out, 1);
    } else {
        reduce_columns(&mut out, columns, &total_of);
    }
    out.finish()
}

/// **The reduction and the stores of a several-column product.**
///
/// Each column's partial sums are spread over the sixteen lanes that share a row, exactly as the
/// single-column form leaves them, so each is folded the same way. What differs is the end: a row of
/// this product is `columns` numbers, one an output row apart, and there is **no normalization
/// epilogue** — a batched caller normalizes its rows in a dispatch of its own, the way the tiled
/// product's callers already do.
fn reduce_columns(out: &mut Source, columns: usize, total_of: &dyn Fn(usize) -> u32) {
    for column in 0..columns {
        let total = total_of(column);
        for shift in [8, 4, 2, 1] {
            out.line(&format!(
                "v_add_f32_dpp v{total}, v{total}, v{total} row_shl:{shift} row_mask:0xf bank_mask:0xf"
            ));
        }
    }
    out.comment("One lane of the sixteen carries the finished sum, and it is the one that stores.");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v3");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("v_lshlrev_b32 v5, 2, v5");
    for column in 0..columns {
        let total = total_of(column);
        if column == 0 {
            out.line(&format!("global_store_dword v5, v{total}, s[4:5]"));
        } else {
            out.line(&format!("v_mad_u32_u24 v4, {column}, s21, v5"));
            out.line(&format!("global_store_dword v4, v{total}, s[4:5]"));
        }
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
}
