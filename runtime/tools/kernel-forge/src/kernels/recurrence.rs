// =============================================================================
// File: recurrence.rs
// Description: The gated delta rule and the wide attention: the two programs that carry state across a chunk, one through a matrix per head and one through a cache.
// Example: kernel-forge delta-rule backends/amd/asm/delta_rule_gfx1201_v1.s
// =============================================================================

use crate::asm::{LN2, LOG2E, Source};
use crate::kernels::norm_row::NormGate;

/// Steps of four elements this pass keeps in flight at once, and where their operands land.
const UNROLL: usize = 8;
const STATE_BANK: usize = 56;
const KEY_BANK: usize = 88;
const QUERY_BANK: usize = 120;

// Holding the whole state row in registers from the first pass to the second — so it is read once
// and written once rather than read twice — was written and measures nothing: `27.64 -> 27.65 t/s`,
// with the whole row asked for at once as well. The arithmetic that predicted `0.3 ms` counted the
// second read as a stream, and it is not one: a layer's state is `3.1 MB` against an eight-mebibyte
// last level, so the second read was already a cache hit. Reverted, at 160 registers.

/// The gated delta rule over a whole chunk, one workgroup per recurrence head.
pub fn delta_rule() -> String {
    delta_rule_for(false, NormGate::Silu)
}

/// **The delta rule whose output gate is the logistic alone** (Qwen4-35B-A3B, `output_gate_type`
/// sigmoid): [`delta_rule`]'s walk, the carried normalization's gate multiplier `sigmoid(g)` where
/// the hybrid's is `g * sigmoid(g)`. Every other instruction is [`delta_rule`]'s.
pub fn delta_rule_sigmoid() -> String {
    delta_rule_for(false, NormGate::Sigmoid)
}

/// **The gated delta rule over a state kept in half precision** (the recurrent state of the AMD
/// precision plan): the same walk with the same f32 arithmetic, the state row read as sixteen
/// `dwordx4` of eight halves, widened in registers, and rounded to nearest even once, when the
/// chunk's last token has been walked. A head of any width but 128 is the streamed f32 walk's and
/// is refused by the host.
pub fn delta_rule_f16() -> String {
    delta_rule_for(true, NormGate::Silu)
}

fn delta_rule_for(half: bool, gate: NormGate) -> String {
    let mut out = Source::new(
        match (half, gate) {
            (true, NormGate::Silu) => "delta_rule_f16_gfx1201_v1.s",
            (true, NormGate::Sigmoid) => "delta_rule_f16_sigmoid_gfx1201_v1.s",
            (false, NormGate::Silu) => "delta_rule_gfx1201_v1.s",
            (false, NormGate::Sigmoid) => "delta_rule_sigmoid_gfx1201_v1.s",
        },
        "Project-owned gfx1201 gated delta rule over a whole chunk, one workgroup per recurrence head. The state is held value-major so the thread that owns an output element owns a contiguous row of it, and the chunk is walked inside the program because the state is what makes the recurrence sequential; nothing else about it is.",
    );
    // s[4:5] out, s[6:7] state, s[8:9] query, s10 width, s[12:13] key, s[14:15] value,
    // s[16:17] gate, s[18:19] strength, s28 key heads, s29 tokens, s30 source stride,
    // s31 output stride, s32 coefficient stride
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_load_dwordx4 s[16:19], s[0:1], 0x30");
    out.line("s_load_dwordx4 s[28:31], s[0:1], 0x40");
    out.line("s_load_dword s32, s[0:1], 0x50");
    out.comment("the two coefficient vectors, if the caller wants this pass to form its own decay");
    out.line("s_load_dwordx4 s[56:59], s[0:1], 0x78");
    out.comment("what the output normalization this pass carries needs, if the caller wants one");
    out.line("s_load_dwordx2 s[40:41], s[0:1], 0x58");
    out.line("s_load_dwordx4 s[48:51], s[0:1], 0x60");
    out.line("s_load_dwordx2 s[52:53], s[0:1], 0x70");
    out.comment("where the first token reads the state, if not where every token writes it");
    out.line("s_load_dwordx2 s[38:39], s[0:1], 0x88");
    out.comment("the convolution and the tile this pass may carry (TF-P02-095 S22)");
    for pair in 0..4 {
        out.line(&format!(
            "s_load_dwordx2 s[{}:{}], s[0:1], {:#x}",
            98 + 2 * pair,
            99 + 2 * pair,
            CONV_ARGUMENT + 8 * pair as usize
        ));
    }
    // the fold at 0x90: slots 0 to 7 move the output, the state, the query, the key, the value,
    // the gate, the strength and the gate stream the normalization reads; slot 8 the state
    // source; slots 9 to 12 the convolution's seat window, shadow window and weights and the tile
    out.row_fold_load(0x90);
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_cmp_eq_u64 s[38:39], 0");
    out.line("s_cselect_b32 s37, 1, 0");
    out.row_fold(
        20,
        &[
            (0, 4),
            (1, 6),
            (2, 8),
            (3, 12),
            (4, 14),
            (5, 16),
            (6, 18),
            (7, 50),
            (8, 38),
            (9, 98),
            (10, 100),
            (11, 102),
            (12, 104),
        ],
        &[],
    );
    out.comment(
        "A verify run walks a shadow of the seat's state (TF-P02-021): its first token reads",
    );
    out.comment("the seat's own state and writes the shadow, so nothing copies the state first. A");
    out.comment("caller that names no source reads and writes the one state, as before.");
    out.line("s_cmp_eq_u32 s37, 0");
    out.line("s_cbranch_scc1 .Lsourced");
    out.line("s_mov_b64 s[38:39], s[6:7]");
    out.label(".Lsourced");
    out.comment("the convolution's words into the fold's registers, free once its entry is added");
    for pair in 0..4 {
        out.line(&format!(
            "s_mov_b64 s[{}:{}], s[{}:{}]",
            64 + 2 * pair,
            65 + 2 * pair,
            98 + 2 * pair,
            99 + 2 * pair
        ));
    }
    out.comment("the recurrence tiles its key heads across its value heads, so this head finds");
    out.comment("its own key row rather than being handed a repeated copy");
    out.divide("s20", "s28", 32, 34, 30);
    out.line("v_readfirstlane_b32 s26, v34");
    out.line("s_mul_i32 s21, s26, s10");
    out.line("s_mul_i32 s27, s20, s10");
    out.line("s_mul_i32 s22, s27, s10");
    out.comment("the element this thread owns, on each side of the step");
    out.line("v_add_u32 v1, s27, v0");
    out.line("v_lshlrev_b32 v1, 2, v1");
    out.line("v_mov_b32 v43, v1");
    out.line("v_mov_b32 v2, s22");
    out.line("v_mul_lo_u32 v3, s10, v0");
    out.line("v_add_u32 v3, v2, v3");
    // the element size of the state: four bytes, or two where it is kept in half precision
    out.line(&format!(
        "v_lshlrev_b32 v3, {}, v3",
        if half { 1 } else { 2 }
    ));
    out.line("v_mov_b32 v4, s20");
    out.line("v_lshlrev_b32 v4, 2, v4");
    out.comment("this head's own slot in the two per-head coefficient vectors, which do not move");
    out.comment("with the token the way the projections do");
    out.line("v_mov_b32 v42, s20");
    out.line("v_lshlrev_b32 v42, 2, v42");
    out.line("s_lshl_b32 s24, s10, 2");
    out.comment("three of the four cursors are byte addresses, so their strides are too");
    out.line("s_lshl_b32 s34, s30, 2");
    out.line("s_lshl_b32 s35, s31, 2");
    out.line("s_lshl_b32 s36, s32, 2");
    out.line("s_mov_b32 s43, s27");
    out.line("s_mov_b32 s33, 0");
    out.comment("A state of a hundred and twenty-eight is held in registers for the whole chunk");
    out.comment("(TF-P02-021, eight clients): read once and written once, where the streamed walk");
    out.comment("read it twice and wrote it once a token, which a verify run of four paid four");
    out.comment("times over. The arithmetic is the streamed walk's, instruction for instruction.");
    if half {
        out.line("s_branch .Lresident");
    } else {
        out.line(&format!("s_cmp_eq_u32 s10, {RESIDENT_WIDTH}"));
        out.line("s_cbranch_scc1 .Lresident");
    }
    out.label(".Ltoken");
    delta_coefficients(&mut out, ".Lgiven");
    out.comment("pass one: the decayed read of this row against the key");
    out.line("v_mov_b32 v8, 0");
    out.line("s_mov_b32 s23, 0");
    out.line("v_mov_b32 v9, v3");
    out.line("v_mov_b32 v10, 0");
    out.comment("Four elements to a step, and four steps in flight before any of them is waited");
    out.comment(
        "on. There are as many workgroups here as the model has recurrence heads, which is",
    );
    out.comment("under two waves to a shader unit, so no other wave exists to cover a memory");
    out.comment(
        "latency; a wait for every four elements meant thirty-two of them a row, in a row.",
    );
    out.label(".Lreadwide");
    out.line(&format!("s_add_u32 s44, s23, {}", UNROLL * 4));
    out.line("s_cmp_gt_u32 s44, s10");
    out.line("s_cbranch_scc1 .Lreadtail");
    out.line("v_add_u32 v12, s21, v10");
    out.line("v_lshlrev_b32 v12, 2, v12");
    for step in 0..UNROLL {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v9, s[38:39] offset:{}",
            STATE_BANK + step * 4,
            STATE_BANK + step * 4 + 3,
            step * 16
        ));
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v12, s[12:13] offset:{}",
            KEY_BANK + step * 4,
            KEY_BANK + step * 4 + 3,
            step * 16
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    for index in 0..UNROLL * 4 {
        out.line(&format!(
            "v_fmac_f32 v8, v{}, v{}",
            STATE_BANK + index,
            KEY_BANK + index
        ));
    }
    out.line(&format!("v_add_u32 v9, {}, v9", UNROLL * 16));
    out.line(&format!("v_add_u32 v10, {}, v10", UNROLL * 4));
    out.line(&format!("s_add_u32 s23, s23, {}", UNROLL * 4));
    out.line("s_branch .Lreadwide");
    out.comment("what is left when the width is not a multiple of the unrolled step");
    out.label(".Lreadtail");
    out.line("s_cmp_lt_u32 s23, s10");
    out.line("s_cbranch_scc0 .Lreaddone");
    out.line("global_load_dwordx4 v[20:23], v9, s[38:39]");
    out.line("v_add_u32 v12, s21, v10");
    out.line("v_lshlrev_b32 v12, 2, v12");
    out.line("global_load_dwordx4 v[24:27], v12, s[12:13]");
    out.line("s_waitcnt vmcnt(0)");
    for index in 0..4 {
        out.line(&format!("v_fmac_f32 v8, v{}, v{}", 20 + index, 24 + index));
    }
    out.line("v_add_u32 v9, 16, v9");
    out.line("v_add_u32 v10, 4, v10");
    out.line("s_add_u32 s23, s23, 4");
    out.line("s_branch .Lreadtail");
    out.label(".Lreaddone");
    out.line("v_mul_f32 v8, v5, v8");
    out.line("v_sub_f32 v14, v7, v8");
    out.line("v_mul_f32 v14, v6, v14");
    out.comment("pass two: decay the row, add the rank-one term, read it back with the query");
    out.line("v_mov_b32 v15, 0");
    out.line("s_mov_b32 s23, 0");
    out.line("v_mov_b32 v9, v3");
    out.line("v_mov_b32 v10, 0");
    out.label(".Lwritewide");
    out.line(&format!("s_add_u32 s44, s23, {}", UNROLL * 4));
    out.line("s_cmp_gt_u32 s44, s10");
    out.line("s_cbranch_scc1 .Lwritetail");
    out.line("v_add_u32 v12, s21, v10");
    out.line("v_lshlrev_b32 v12, 2, v12");
    for step in 0..UNROLL {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v9, s[38:39] offset:{}",
            STATE_BANK + step * 4,
            STATE_BANK + step * 4 + 3,
            step * 16
        ));
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v12, s[12:13] offset:{}",
            KEY_BANK + step * 4,
            KEY_BANK + step * 4 + 3,
            step * 16
        ));
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v12, s[8:9] offset:{}",
            QUERY_BANK + step * 4,
            QUERY_BANK + step * 4 + 3,
            step * 16
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    for index in 0..UNROLL * 4 {
        out.line(&format!("v_mul_f32 v{0}, v5, v{0}", STATE_BANK + index));
        out.line(&format!(
            "v_fmac_f32 v{}, v14, v{}",
            STATE_BANK + index,
            KEY_BANK + index
        ));
    }
    for step in 0..UNROLL {
        out.line(&format!(
            "global_store_dwordx4 v9, v[{}:{}], s[6:7] offset:{}",
            STATE_BANK + step * 4,
            STATE_BANK + step * 4 + 3,
            step * 16
        ));
    }
    for index in 0..UNROLL * 4 {
        out.line(&format!(
            "v_fmac_f32 v15, v{}, v{}",
            STATE_BANK + index,
            QUERY_BANK + index
        ));
    }
    out.line(&format!("v_add_u32 v9, {}, v9", UNROLL * 16));
    out.line(&format!("v_add_u32 v10, {}, v10", UNROLL * 4));
    out.line(&format!("s_add_u32 s23, s23, {}", UNROLL * 4));
    out.line("s_branch .Lwritewide");
    out.label(".Lwritetail");
    out.line("s_cmp_lt_u32 s23, s10");
    out.line("s_cbranch_scc0 .Lwritedone");
    out.line("global_load_dwordx4 v[20:23], v9, s[38:39]");
    out.line("v_add_u32 v12, s21, v10");
    out.line("v_lshlrev_b32 v12, 2, v12");
    out.line("global_load_dwordx4 v[24:27], v12, s[12:13]");
    out.line("global_load_dwordx4 v[28:31], v12, s[8:9]");
    out.line("s_waitcnt vmcnt(0)");
    for index in 0..4 {
        out.line(&format!("v_mul_f32 v{0}, v5, v{0}", 20 + index));
        out.line(&format!("v_fmac_f32 v{}, v14, v{}", 20 + index, 24 + index));
    }
    out.line("global_store_dwordx4 v9, v[20:23], s[6:7]");
    for index in 0..4 {
        out.line(&format!("v_fmac_f32 v15, v{}, v{}", 20 + index, 28 + index));
    }
    out.line("v_add_u32 v9, 16, v9");
    out.line("v_add_u32 v10, 4, v10");
    out.line("s_add_u32 s23, s23, 4");
    out.line("s_branch .Lwritetail");
    out.label(".Lwritedone");
    delta_finish(&mut out, ".Lplain", ".Ltoken", false, gate);
    out.line("s_endpgm");
    delta_resident(&mut out, half, gate);
    out.finish()
}

/// The decay and the write strength of one token, from the coefficient vectors when the caller
/// hands them, ending in `given`.
fn delta_coefficients(out: &mut Source, given: &str) {
    out.line("global_load_dword v5, v4, s[16:17]");
    out.line("global_load_dword v6, v4, s[18:19]");
    if given == ".Lrgiven" {
        out.comment("a walk that convolves its own inputs already holds this token's value (S22)");
        out.line(&format!("s_cmp_eq_u32 s{FUSED}, 0"));
        out.line("s_cbranch_scc0 .Lrvalued");
        out.line("global_load_dword v7, v43, s[14:15]");
        out.label(".Lrvalued");
    } else {
        out.line("global_load_dword v7, v43, s[14:15]");
    }
    out.comment("The decay and the write strength are two elementwise passes over forty-eight");
    out.comment(
        "numbers each, and a dispatch costs `1.95 us` whatever it does, so this pass forms",
    );
    out.comment("them itself when the caller hands it the two coefficient vectors: the decay is a");
    out.comment(
        "softplus of the projection plus its bias, scaled, and the strength is the logistic",
    );
    out.comment("of the other projection. A caller that passes neither keeps the old two inputs.");
    out.line("s_cmp_eq_u64 s[56:57], 0");
    out.line(&format!("s_cbranch_scc1 {given}"));
    out.line("global_load_dword v56, v42, s[56:57]");
    out.line("global_load_dword v57, v42, s[58:59]");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("past twenty the exponent overflows and the softplus is its own argument");
    out.line("v_add_f32 v58, v5, v56");
    out.line(&format!("v_mul_f32 v59, {LOG2E}, v58"));
    out.line("v_exp_f32 v59, v59");
    out.line("s_nop 1");
    out.line("v_add_f32 v59, 1.0, v59");
    out.line("v_log_f32 v59, v59");
    out.line("s_nop 1");
    out.line(&format!("v_mul_f32 v59, {LN2}, v59"));
    out.line("v_cmp_gt_f32 vcc_lo, v58, 0x41a00000");
    out.line("v_cndmask_b32 v59, v59, v58, vcc_lo");
    out.line("v_mul_f32 v5, v59, v57");
    out.comment("and the logistic of the write projection");
    out.line(&format!("v_mul_f32 v60, {LOG2E}, v6"));
    out.line("v_xor_b32 v60, 0x80000000, v60");
    out.line("v_exp_f32 v60, v60");
    out.line("s_nop 1");
    out.line("v_add_f32 v60, 1.0, v60");
    out.line("v_rcp_f32 v6, v60");
    out.line("s_nop 1");
    out.label(given);
    out.line("s_waitcnt vmcnt(0)");
    out.line(&format!("v_mul_f32 v5, {LOG2E}, v5"));
    out.line("v_exp_f32 v5, v5");
    out.line("s_nop 1");
}

/// **The register-resident walk's decay and write strength** (TF-P02-127): the token's two
/// projections and its value were fetched a token ahead into [`AHEAD_DECAY`], [`AHEAD_STRENGTH`]
/// and [`AHEAD_VALUE`] (token zero's before the walk), and the two coefficient vectors before the
/// walk, so nothing here waits on memory. The arithmetic is [`delta_coefficients`]'s, instruction
/// for instruction, over other scratch registers.
fn delta_coefficients_resident(out: &mut Source) {
    out.line(&format!("v_mov_b32 v5, v{AHEAD_DECAY}"));
    out.line(&format!("v_mov_b32 v6, v{AHEAD_STRENGTH}"));
    out.comment("a walk that convolves its own inputs already holds this token's value (S22)");
    out.line(&format!("s_cmp_eq_u32 s{FUSED}, 0"));
    out.line("s_cbranch_scc0 .Lrvalued");
    out.line(&format!("v_mov_b32 v7, v{AHEAD_VALUE}"));
    out.label(".Lrvalued");
    out.line("s_cmp_eq_u64 s[56:57], 0");
    out.line("s_cbranch_scc1 .Lrgiven");
    out.comment("past twenty the exponent overflows and the softplus is its own argument");
    out.line("v_add_f32 v61, v5, v56");
    out.line(&format!("v_mul_f32 v62, {LOG2E}, v61"));
    out.line("v_exp_f32 v62, v62");
    out.line("s_nop 1");
    out.line("v_add_f32 v62, 1.0, v62");
    out.line("v_log_f32 v62, v62");
    out.line("s_nop 1");
    out.line(&format!("v_mul_f32 v62, {LN2}, v62"));
    out.line("v_cmp_gt_f32 vcc_lo, v61, 0x41a00000");
    out.line("v_cndmask_b32 v62, v62, v61, vcc_lo");
    out.line("v_mul_f32 v5, v62, v57");
    out.comment("and the logistic of the write projection");
    out.line(&format!("v_mul_f32 v63, {LOG2E}, v6"));
    out.line("v_xor_b32 v63, 0x80000000, v63");
    out.line("v_exp_f32 v63, v63");
    out.line("s_nop 1");
    out.line("v_add_f32 v63, 1.0, v63");
    out.line("v_rcp_f32 v6, v63");
    out.line("s_nop 1");
    out.label(".Lrgiven");
    out.line(&format!("v_mul_f32 v5, {LOG2E}, v5"));
    out.line("v_exp_f32 v5, v5");
    out.line("s_nop 1");
}

/// **What the register-resident walk fetches a token ahead** (TF-P02-127): the next token's two
/// coefficient projections, its value (a walk that does not convolve) and its output gate (a walk
/// that normalizes), each landing where the next token's [`delta_coefficients_resident`] and
/// normalization read it, so a token waits on memory once (for what was fetched a token ahead,
/// the key and query's existing wait) instead of three times. `decay` is the address of the two projections; `value` and `gate` are
/// each an address register and the label its skipped fetch lands on, as `register@label`.
fn delta_ahead(out: &mut Source, decay: &str, value: &str, gate: &str) {
    out.line(&format!(
        "global_load_dword v{AHEAD_DECAY}, {decay}, s[16:17]"
    ));
    out.line(&format!(
        "global_load_dword v{AHEAD_STRENGTH}, {decay}, s[18:19]"
    ));
    out.line(&format!("s_cmp_eq_u32 s{FUSED}, 0"));
    out.line(&format!("s_cbranch_scc0 {}", label_of(value)));
    out.line(&format!(
        "global_load_dword v{AHEAD_VALUE}, {}, s[14:15]",
        register_of(value)
    ));
    out.label(label_of(value));
    out.line("s_cmp_eq_u64 s[52:53], 0");
    out.line(&format!("s_cbranch_scc1 {}", label_of(gate)));
    out.line(&format!(
        "global_load_dword v{AHEAD_GATE}, {}, s[50:51]",
        register_of(gate)
    ));
    out.label(label_of(gate));
}

/// The register of a `register@label` word [`delta_ahead`] takes.
fn register_of(word: &str) -> &str {
    word.split('@').next().unwrap_or(word)
}

/// The label of a `register@label` word [`delta_ahead`] takes.
fn label_of(word: &str) -> &str {
    word.split('@').nth(1).unwrap_or(word)
}

/// The output normalization, the output and the cursors of the next token, back to `token`.
fn delta_finish(out: &mut Source, plain: &str, token: &str, resident: bool, gate: NormGate) {
    out.comment(
        "The root-mean-square normalization of this head's output, the gate over it and the",
    );
    out.comment(
        "half-precision form the next product reads all belong to this pass: a workgroup is",
    );
    out.comment("one head, so the sum they need is its own. A caller that wants none passes no");
    out.comment("half-precision output and the three are skipped.");
    out.line("s_cmp_eq_u64 s[52:53], 0");
    out.line(&format!("s_cbranch_scc1 {plain}"));
    out.line("v_mul_f32 v44, v15, v15");
    for shift in [1, 2, 4, 8] {
        out.line(&format!(
            "v_add_f32 v44, v44, v44 row_shr:{shift} bound_ctrl:0"
        ));
    }
    out.line("v_readlane_b32 s46, v44, 15");
    out.line("v_mov_b32 v45, s46");
    out.line("v_add_f32 v44, v44, v45");
    out.line("v_readlane_b32 s46, v44, 31");
    out.line("v_lshrrev_b32 v46, 5, v0");
    out.line("v_and_b32 v47, 31, v0");
    out.line("v_lshlrev_b32 v48, 2, v46");
    out.line("v_mov_b32 v49, s46");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v47");
    out.line("s_and_saveexec_b32 s47, vcc_lo");
    out.line("ds_store_b32 v48, v49");
    out.line("s_mov_b32 exec_lo, s47");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line("v_mov_b32 v50, 0");
    out.line("v_mov_b32 v51, 0");
    for wave in 0..4 {
        out.line(&format!("ds_load_b32 v52, v50 offset:{}", wave * 4));
        out.line("s_waitcnt lgkmcnt(0)");
        out.line("v_add_f32 v51, v51, v52");
    }
    out.line("v_mul_f32 v51, s41, v51");
    out.line("v_add_f32 v51, s40, v51");
    out.line("v_sqrt_f32 v51, v51");
    out.line("v_rcp_f32 v51, v51");
    out.line("s_nop 1");
    if resident {
        // the weight was read before the walk and the gate a token ahead (TF-P02-127)
        out.line(&format!("v_mov_b32 v53, v{NORM_WEIGHT}"));
        out.line(&format!("v_mov_b32 v54, v{CURRENT_GATE}"));
    } else {
        out.line("v_lshlrev_b32 v52, 2, v0");
        out.line("global_load_dword v53, v52, s[48:49]");
        out.line("global_load_dword v54, v1, s[50:51]");
        out.line("s_waitcnt vmcnt(0)");
    }
    out.line("v_mul_f32 v15, v51, v15");
    out.line("v_mul_f32 v15, v53, v15");
    out.comment("the gate through its own logistic, times what the normalization produced");
    out.line(&format!("v_mul_f32 v55, {LOG2E}, v54"));
    out.line("v_xor_b32 v55, 0x80000000, v55");
    out.line("v_exp_f32 v55, v55");
    out.line("s_nop 1");
    out.line("v_add_f32 v55, 1.0, v55");
    out.line("v_rcp_f32 v55, v55");
    out.line("s_nop 1");
    if gate == NormGate::Silu {
        out.line("v_mul_f32 v55, v54, v55");
    }
    out.line("v_mul_f32 v15, v55, v15");
    out.comment("the half-precision form, in the order a single mask over a packed word produces");
    out.line("v_cvt_f16_f32 v53, v15");
    out.line("v_and_b32 v54, -4, v0");
    out.line("v_and_b32 v55, 1, v0");
    out.line("v_lshlrev_b32 v55, 1, v55");
    out.line("v_bfe_u32 v50, v0, 1, 1");
    out.line("v_or3_b32 v54, v54, v55, v50");
    out.line("v_add_u32 v54, s43, v54");
    out.line("v_lshlrev_b32 v54, 1, v54");
    out.line("global_store_short v54, v53, s[52:53]");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    if resident {
        tile_store(out);
    }
    out.label(plain);
    out.line("global_store_dword v1, v15, s[4:5]");
    // **The resident walk does not wait for its stores** (TF-P02-127): nothing in it reads
    // what it writes, and its fetches are waited where they are read
    if !resident {
        out.line("s_waitcnt vmcnt(0)");
    }
    out.comment("the next token of the chunk, on the same state, read where it was written");
    if !resident {
        out.line("s_mov_b64 s[38:39], s[6:7]");
    }
    if resident {
        out.comment("the next token's rows go into the other half of the segment");
        out.line("s_xor_b32 s42, s42, 1");
    }
    out.line("s_add_u32 s21, s21, s30");
    out.line("v_add_u32 v43, s34, v43");
    out.line("v_add_u32 v1, s35, v1");
    out.line("v_add_u32 v4, s36, v4");
    out.line("s_add_u32 s33, s33, 1");
    out.line("s_cmp_lt_u32 s33, s29");
    out.line(&format!("s_cbranch_scc1 {token}"));
}

/// **Where the host asks the walk to convolve its own inputs and to write the products' tile**
/// (TF-P02-095 S22): four words from here, each zero for the plain walk — the seat's window less
/// the run's first input row (`DwR`), the shadow window the run writes, less the same, with its
/// lowest bit set (`DwW | 1`, the flag: both are differences of four-byte-aligned addresses), the
/// convolution's weights less four times the first input row (`W'`), and the MXFP4 tile the
/// output projection reads at this run's first head, with the run's first token in its top sixteen
/// bits. `DELTA_CONV_ARGUMENT` on the host side; a fold moves each by its slot (9 to 12). Only the
/// register-resident walk (a state of 128) reads them.
pub const CONV_ARGUMENT: usize = 0xa0;
/// The scalar that holds whether this walk convolves its own inputs.
const FUSED: u32 = 72;
/// **The recurrence's query scale** for a state of [`RESIDENT_WIDTH`]: one over the square root of
/// 128 in single precision, the host's `1.0 / (state as f32).sqrt()` that the convolution reads.
fn query_scale() -> u32 {
    (1.0f32 / (RESIDENT_WIDTH as f32).sqrt()).to_bits()
}

/// Where the fused convolution keeps its state for the whole run (TF-P02-095 S22), in registers
/// the register-resident walk leaves free: each channel's three inputs before the token (the
/// window, oldest first), its four weights, and the value's next input. The query's and key's
/// next inputs are the plain walk's own prefetch, `v17` and `v16`, which read the projections' rows
/// when the walk convolves.
const WINDOW_QUERY: u32 = 20;
const WINDOW_KEY: u32 = 23;
const WINDOW_VALUE: u32 = 26;
const WEIGHT_QUERY: u32 = 29;
const WEIGHT_KEY: u32 = 37;
const WEIGHT_VALUE: u32 = 9;
const NEXT_VALUE: u32 = 41;

/// **The fused convolution's per-run setup** (TF-P02-095 S22): the flag, every thread's query and
/// key element and value element as byte offsets at token zero (`v253`, `v254`), the three
/// channels' weights (a channel's four taps are sixteen bytes at four times its element offset:
/// `W' + 4 · base`), the seat's window of each, token zero's value, and the thread's slot in the
/// tile (`v255`).
fn conv_setup(out: &mut Source) {
    out.line(&format!("s_and_b32 s{FUSED}, s66, 1"));
    out.line("s_and_b32 s66, s66, -2");
    out.line(&format!("s_cmp_eq_u32 s{FUSED}, 0"));
    out.line("s_cbranch_scc1 .Lrconvset");
    out.line("v_mov_b32 v253, v19");
    out.line("v_mov_b32 v254, v43");
    out.line("v_lshlrev_b32 v89, 2, v253");
    out.line("v_lshlrev_b32 v90, 2, v254");
    for (base, pointer, weights, element) in [
        (74u32, 8u32, WEIGHT_QUERY, 89u32),
        (76, 12, WEIGHT_KEY, 89),
        (78, 14, WEIGHT_VALUE, 90),
    ] {
        out.line(&format!(
            "s_lshl_b64 s[{base}:{}], s[{pointer}:{}], 2",
            base + 1,
            pointer + 1
        ));
        out.line(&format!("s_add_u32 s{base}, s{base}, s68"));
        out.line(&format!("s_addc_u32 s{}, s{}, s69", base + 1, base + 1));
        out.line(&format!(
            "global_load_dwordx4 v[{weights}:{}], v{element}, s[{base}:{}]",
            weights + 3,
            base + 1
        ));
    }
    out.comment("the seat's window, row r of a channel at its token-zero input plus DwR + r rows");
    for row in 0..3u32 {
        out.line(&format!("s_mul_i32 s80, s34, {row}"));
        out.line("s_add_u32 s80, s64, s80");
        out.line("s_addc_u32 s81, s65, 0");
        for (index, (pointer, window, offset)) in [
            (8u32, WINDOW_QUERY, 253u32),
            (12, WINDOW_KEY, 253),
            (14, WINDOW_VALUE, 254),
        ]
        .into_iter()
        .enumerate()
        {
            let pair = 86 + 6 * row + 2 * index as u32;
            out.line(&format!("s_add_u32 s{pair}, s{pointer}, s80"));
            out.line(&format!("s_addc_u32 s{}, s{}, s81", pair + 1, pointer + 1));
            out.line(&format!(
                "global_load_dword v{}, v{offset}, s[{pair}:{}]",
                window + row,
                pair + 1
            ));
        }
    }
    out.line(&format!("global_load_dword v{NEXT_VALUE}, v43, s[14:15]"));
    out.label(".Lrconvset");
    out.comment(
        "column c of a token in the tile: (c / 8) * 256 bytes, then the lane slot of c mod 8",
    );
    out.comment("in the order the products read, 0 2 1 3 4 6 5 7, two bytes each");
    out.line(&format!("s_cmp_eq_u32 s{FUSED}, 0"));
    out.line("s_cbranch_scc1 .Lrtileset");
    out.line("s_cmp_eq_u64 s[70:71], 0");
    out.line("s_cbranch_scc1 .Lrtileset");
    out.line("v_lshrrev_b32 v255, 3, v0");
    out.line("v_lshlrev_b32 v255, 8, v255");
    out.line("v_and_b32 v61, 4, v0");
    out.line("v_and_b32 v62, 1, v0");
    out.line("v_lshlrev_b32 v62, 1, v62");
    out.line("v_bfe_u32 v63, v0, 1, 1");
    out.line("v_or3_b32 v61, v61, v62, v63");
    out.line("v_lshlrev_b32 v61, 1, v61");
    out.line("v_add_u32 v255, v255, v61");
    out.comment(
        "and this workgroup's head, 128 columns on from the run's first: 32 bytes a column",
    );
    out.line("s_lshl_b32 s73, s27, 5");
    out.line("v_add_u32 v255, s73, v255");
    out.label(".Lrtileset");
}

/// The next token's value input for a walk that convolves (TF-P02-095 S22), beside the plain
/// walk's prefetch of its query and key.
fn conv_prefetch(out: &mut Source) {
    out.line(&format!("s_cmp_eq_u32 s{FUSED}, 0"));
    out.line("s_cbranch_scc1 .Lrnoprefetch");
    out.line("v_add_u32 v89, s34, v43");
    out.line(&format!("global_load_dword v{NEXT_VALUE}, v89, s[14:15]"));
    out.label(".Lrnoprefetch");
}

/// The single-precision bits a scalar instruction gives `v_mul_f32` as its constant.
fn hex(bits: u32) -> String {
    format!("{bits:#010x}")
}

/// **This token's convolved query, key and value** (TF-P02-095 S22), computed by every thread for
/// its own element of each, as `conv_causal` computes them: the window's three inputs and the
/// token's own times the channel's four weights in the same order, the same logistic, and for the
/// query and key the same length normalization over the head's 128 channels, summed across the
/// wave and the four waves in the same order; the window then moves on by the token's input, as
/// the convolution's registers do. Leaves the key in `v16`, the query in `v17` and the value in
/// `v7`, where the plain walk's loads leave them.
fn conv_token(out: &mut Source) {
    out.line(&format!("s_cmp_eq_u32 s{FUSED}, 0"));
    out.line("s_cbranch_scc1 .Lrconvdone");
    out.line("s_wait_loadcnt 0x0");
    for (result, window, input, weights) in [
        (85u32, WINDOW_QUERY, 17u32, WEIGHT_QUERY),
        (86, WINDOW_KEY, 16, WEIGHT_KEY),
        (87, WINDOW_VALUE, NEXT_VALUE, WEIGHT_VALUE),
    ] {
        out.line(&format!("v_mul_f32 v{result}, v{window}, v{weights}"));
        out.line(&format!(
            "v_fmac_f32 v{result}, v{}, v{}",
            window + 1,
            weights + 1
        ));
        out.line(&format!(
            "v_fmac_f32 v{result}, v{}, v{}",
            window + 2,
            weights + 2
        ));
        out.line(&format!("v_fmac_f32 v{result}, v{input}, v{}", weights + 3));
        out.line(&format!("v_mul_f32 v88, {LOG2E}, v{result}"));
        out.line("v_xor_b32 v88, 0x80000000, v88");
        out.line("v_exp_f32 v88, v88");
        out.line("s_nop 1");
        out.line("v_add_f32 v88, 1.0, v88");
        out.line("v_rcp_f32 v88, v88");
        out.line("s_nop 1");
        out.line(&format!("v_mul_f32 v{result}, v{result}, v88"));
        out.line(&format!("v_mov_b32 v{window}, v{}", window + 1));
        out.line(&format!("v_mov_b32 v{}, v{}", window + 1, window + 2));
        out.line(&format!("v_mov_b32 v{}, v{input}", window + 2));
    }
    out.comment("the query's and the key's length over the head: each wave's sum to the segment");
    out.line("v_lshrrev_b32 v94, 5, v0");
    out.line("v_lshlrev_b32 v94, 2, v94");
    out.line("v_and_b32 v96, 31, v0");
    for (value, slot) in [(85u32, 16u32), (86, 32)] {
        out.line(&format!("v_mul_f32 v92, v{value}, v{value}"));
        for shift in [1, 2, 4, 8] {
            out.line(&format!(
                "v_add_f32 v92, v92, v92 row_shr:{shift} bound_ctrl:0"
            ));
        }
        out.line("v_readlane_b32 s73, v92, 15");
        out.line("v_mov_b32 v93, s73");
        out.line("v_add_f32 v92, v92, v93");
        out.line("v_readlane_b32 s73, v92, 31");
        out.line("v_mov_b32 v95, s73");
        out.line("v_cmp_eq_u32 vcc_lo, 0, v96");
        out.line("s_and_saveexec_b32 s80, vcc_lo");
        out.line(&format!("ds_store_b32 v94, v95 offset:{slot}"));
        out.line("s_mov_b32 exec_lo, s80");
    }
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    for (value, slot, scale) in [
        (85u32, 16u32, hex(query_scale())),
        (86, 32, "1.0".to_owned()),
    ] {
        out.line("v_mov_b32 v97, 0");
        out.line("v_mov_b32 v98, 0");
        for wave in 0..4 {
            out.line(&format!("ds_load_b32 v99, v97 offset:{}", slot + wave * 4));
            out.line("s_waitcnt lgkmcnt(0)");
            out.line("v_add_f32 v98, v98, v99");
        }
        out.comment("the divisor clamped from below by epsilon, as the convolution clamps it");
        out.line("v_sqrt_f32 v98, v98");
        out.line("v_max_f32 v98, s40, v98");
        out.line("v_rcp_f32 v98, v98");
        out.line("s_nop 1");
        out.line(&format!("v_mov_b32 v100, {scale}"));
        out.line("v_mul_f32 v98, v100, v98");
        out.line(&format!("v_mul_f32 v{value}, v98, v{value}"));
    }
    out.line("v_mov_b32 v16, v86");
    out.line("v_mov_b32 v17, v85");
    out.line("v_mov_b32 v7, v87");
    out.label(".Lrconvdone");
}

/// **The window the next run continues from**, written into the shadow (TF-P02-095 S22): the
/// window registers after the run's last token, its last three inputs (or, after a run shorter
/// than three, the seat's window moved on by it), as `conv_causal` leaves them. The seat's window
/// is never written here, so a walk that reads it never races one that writes.
fn conv_window(out: &mut Source) {
    out.line(&format!("s_cmp_eq_u32 s{FUSED}, 0"));
    out.line("s_cbranch_scc1 .Lrwindowdone");
    for row in 0..3u32 {
        out.line(&format!("s_mul_i32 s80, s34, {row}"));
        out.line("s_add_u32 s80, s66, s80");
        out.line("s_addc_u32 s81, s67, 0");
        for (index, (pointer, window, offset)) in [
            (8u32, WINDOW_QUERY, 253u32),
            (12, WINDOW_KEY, 253),
            (14, WINDOW_VALUE, 254),
        ]
        .into_iter()
        .enumerate()
        {
            let pair = 86 + 6 * row + 2 * index as u32;
            out.line(&format!("s_add_u32 s{pair}, s{pointer}, s80"));
            out.line(&format!("s_addc_u32 s{}, s{}, s81", pair + 1, pointer + 1));
            out.line(&format!(
                "global_store_dword v{offset}, v{}, s[{pair}:{}]",
                window + row,
                pair + 1
            ));
        }
    }
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Lrwindowdone");
}

/// **This token's element of the output projection's MXFP4 tile** (TF-P02-095 S22), what
/// `PrefillHalfMx` leaves from the gated row: the value narrowed to half precision and widened
/// back, the largest magnitude of its 32-element block — the wave's 32 lanes, across each row of
/// sixteen and then between the two — the block's scale, the value rounded by `mx_quantize`'s
/// instructions in its order, narrowed by `v_cvt_pk_rtz_f16_f32` and stored at the token's row of
/// the tile; the next token's row is sixteen bytes on.
fn tile_store(out: &mut Source) {
    out.comment("only a walk that convolves writes the tile: a fold moves the words of every walk");
    out.line(&format!("s_cmp_eq_u32 s{FUSED}, 0"));
    out.line("s_cbranch_scc1 .Lrnotile");
    out.line("s_cmp_eq_u64 s[70:71], 0");
    out.line("s_cbranch_scc1 .Lrnotile");
    out.line("v_cvt_f16_f32 v61, v15");
    out.line("v_cvt_f32_f16 v62, v61");
    out.line("v_mov_b32 v63, 0");
    out.line("v_maximum_f32 v63, |v62|, v63");
    for mask in [1, 2, 4, 8] {
        out.line(&format!("v_maximum_f32 v63, v63, v63 row_xmask:{mask}"));
    }
    out.line("s_mov_b32 s96, 0x76543210");
    out.line("s_mov_b32 s97, 0xfedcba98");
    out.line("v_permlanex16_b32 v64, v63, s96, s97");
    out.line("v_maximum_f32 v63, v63, v64");
    out.line("v_add_u32 v63, 0x200000, v63");
    out.line("v_bfe_u32 v63, v63, 23, 8");
    out.line("v_subrev_nc_u32 v63, 129, v63");
    out.line("v_max_i32 v63, 0xffffff81, v63");
    out.line("v_add_u32 v65, 127, v63");
    out.line("v_lshlrev_b32 v65, 23, v65");
    out.line("v_sub_nc_u32 v66, 127, v63");
    out.line("v_lshlrev_b32 v66, 23, v66");
    out.line("s_mov_b32 s73, 0x80000000");
    out.line("v_mul_f32 v67, v66, |v62|");
    out.line("v_add_f32 v68, v67, v67");
    out.line("v_rndne_f32 v68, v68");
    out.line("v_mul_f32 v68, 0.5, v68");
    out.line("v_rndne_f32 v69, v67");
    out.line("v_mul_f32 v70, 0.5, v67");
    out.line("v_rndne_f32 v70, v70");
    out.line("v_add_f32 v70, v70, v70");
    out.line("v_minimum_f32 v70, 0x40c00000, v70");
    out.line("v_cmp_gt_f32 vcc_lo, 4.0, v67");
    out.line("v_cndmask_b32 v70, v70, v69, vcc_lo");
    out.line("v_cmp_gt_f32 vcc_lo, 2.0, v67");
    out.line("v_cndmask_b32 v70, v70, v68, vcc_lo");
    out.line("v_mul_f32 v70, v65, v70");
    out.line("v_and_b32 v71, s73, v62");
    out.line("v_cmp_neq_f32 vcc_lo, 0, v70");
    out.line("v_cndmask_b32 v71, 0, v71, vcc_lo");
    out.line("v_or_b32 v62, v70, v71");
    out.line("v_cvt_pk_rtz_f16_f32 v61, v62, v62");
    out.comment(
        "token t of the tile, the run's first token (the word's top sixteen bits) plus this",
    );
    out.comment(
        "one: (t / 16) * columns * 32 + (t mod 16) * 16 bytes, the columns the output's stride",
    );
    out.line("s_lshr_b32 s73, s71, 16");
    out.line("s_add_u32 s73, s73, s33");
    out.line("s_lshr_b32 s80, s73, 4");
    out.line("s_mul_i32 s80, s80, s31");
    out.line("s_lshl_b32 s80, s80, 5");
    out.line("s_and_b32 s81, s73, 15");
    out.line("s_lshl_b32 s81, s81, 4");
    out.line("s_add_u32 s80, s80, s81");
    out.line("s_and_b32 s83, s71, 0xffff");
    out.line("s_add_u32 s82, s70, s80");
    out.line("s_addc_u32 s83, s83, 0");
    out.line("global_store_short v255, v61, s[82:83]");
    out.label(".Lrnotile");
}

/// The state width the register-resident walk is written for, and where its banks stand: the
/// key and query banks of one unrolled step, then the whole state row.
const RESIDENT_WIDTH: usize = 128;
const RESIDENT_KEY: usize = 61;
const RESIDENT_QUERY: usize = RESIDENT_KEY + UNROLL * 4;
const RESIDENT_STATE: usize = RESIDENT_QUERY + UNROLL * 4;
/// **Registers the register-resident walk keeps across its tokens** (TF-P02-127), all free in it
/// before: the normalization's weight (read once), the current token's output gate, and the next
/// token's two coefficient projections, value and gate, fetched a token ahead.
const NORM_WEIGHT: u32 = 2;
const CURRENT_GATE: u32 = 13;
const AHEAD_DECAY: u32 = 33;
const AHEAD_STRENGTH: u32 = 34;
const AHEAD_VALUE: u32 = 58;
const AHEAD_GATE: u32 = 59;
/// Where the register-resident walk stages a token's key and query rows in the group segment, past
/// the four waves' sums the output normalization exchanges: two halves of 1,024 bytes, a token's in
/// one while the next token's elements are fetched (TF-P02-095 S12).
const RESIDENT_ROWS_OFFSET: usize = 64;
/// **Where the register-resident walk stages its state rows** (2026-12-15), past the token rows: each wave's own region,
/// its 32 rows at [`STAGE_STRIDE`] (f32: two passes of 16 rows; half: one pass of 32 rows at half the row's bytes plus
/// the pad), so no wave reads another's and no barrier is needed.
const RESIDENT_STAGE_OFFSET: usize = RESIDENT_ROWS_OFFSET + 2 * 1024;
/// A staged row's stride: the row's bytes and 16 more, so a lane's row starts four banks past the lane before it and
/// the lanes that read their rows at once read without conflict.
const fn stage_stride(half: bool) -> usize {
    if half { 256 + 16 } else { 512 + 16 }
}
/// One wave's staging region: f32 stages 16 rows a pass, half all 32 at once.
const STAGE_WAVE_BYTES: usize = 32 * (256 + 16);
/// The group segment the delta rule declares: the normalization's sums, the two token-row halves, then the four waves'
/// staging regions.
pub const DELTA_RULE_SEGMENT: usize = RESIDENT_STAGE_OFFSET + 4 * STAGE_WAVE_BYTES;
/// The bank registers the staging walks through, free at the walk's start and end (a token's key and query banks).
const STAGE_TEMP: usize = RESIDENT_KEY;

/// **The lane's coalesced address and its staging addresses** (2026-12-15): `v18` the lane's address for a whole-row
/// read (`v3` less `lane * (row - 16)` bytes: lane `l` reads bytes `16 l` of the rows the instruction's offset names),
/// `v19` the wave's staging region plus the lane's 16 bytes as a whole-row read stages them, `v20` the wave's region plus
/// the lane's own row.
fn stage_addresses(out: &mut Source, half: bool) {
    let row = if half { 256 } else { 512 };
    let stride = stage_stride(half);
    out.line("v_and_b32 v20, 31, v0");
    out.line(&format!("v_mul_u32_u24 v18, {}, v20", row - 16));
    out.line("v_sub_u32 v18, v3, v18");
    out.line("v_lshrrev_b32 v21, 5, v0");
    out.line(&format!("v_mul_u32_u24 v21, {STAGE_WAVE_BYTES}, v21"));
    out.line(&format!("v_add_u32 v21, {RESIDENT_STAGE_OFFSET}, v21"));
    if half {
        // an instruction's 512 bytes are two rows: lanes 0-15 the first, 16-31 the second
        out.line("v_lshrrev_b32 v19, 4, v20");
        out.line(&format!("v_mul_u32_u24 v19, {stride}, v19"));
        out.line("v_and_b32 v22, 15, v20");
        out.line("v_lshlrev_b32 v22, 4, v22");
        out.line("v_add3_u32 v19, v21, v19, v22");
    } else {
        out.line("v_lshlrev_b32 v19, 4, v20");
        out.line("v_add_u32 v19, v21, v19");
    }
    out.line(&format!("v_mul_u32_u24 v20, {stride}, v20"));
    out.line("v_add_u32 v20, v21, v20");
}

/// **The state rows read whole and staged** (2026-12-15): a lane's own 512-byte row, read by the lane, touched 32 cache
/// lines an instruction (9.9 against 5.5 us a decode dispatch at 48 heads); each wave now reads its rows whole, 512
/// bytes an instruction, through the bank registers into its staging region, and each lane takes its row from there into
/// `state`. The words and their registers are the ones the lane's own read gave, so every product is the one it was.
fn stage_in(out: &mut Source, half: bool, state: impl Fn(usize) -> usize) {
    out.comment("the state rows read whole, staged, and taken back each by its lane");
    stage_addresses(out, half);
    let stride = stage_stride(half);
    if half {
        for row in 0..16 {
            let temp = STAGE_TEMP + row * 4;
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v18, s[38:39] offset:{}",
                temp,
                temp + 3,
                row * 512
            ));
        }
        out.line("s_wait_loadcnt 0x0");
        for row in 0..16 {
            let temp = STAGE_TEMP + row * 4;
            out.line(&format!(
                "ds_store_b128 v19, v[{}:{}] offset:{}",
                temp,
                temp + 3,
                row * 2 * stride
            ));
        }
        out.line("s_wait_dscnt 0x0");
        let held = RESIDENT_WIDTH / 2;
        for step in 0..16 {
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v20 offset:{}",
                state(held + step * 4),
                state(held + step * 4 + 3),
                step * 16
            ));
        }
        out.line("s_wait_dscnt 0x0");
    } else {
        for pass in 0..2 {
            for row in 0..16 {
                let temp = STAGE_TEMP + row * 4;
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v18, s[38:39] offset:{}",
                    temp,
                    temp + 3,
                    (pass * 16 + row) * 512
                ));
            }
            out.line("s_wait_loadcnt 0x0");
            for row in 0..16 {
                let temp = STAGE_TEMP + row * 4;
                out.line(&format!(
                    "ds_store_b128 v19, v[{}:{}] offset:{}",
                    temp,
                    temp + 3,
                    row * stride
                ));
            }
            out.line("s_wait_dscnt 0x0");
            // the pass's sixteen lanes take their rows; their row is 16 rows back from the lane's own on pass one
            out.line(&format!(
                "s_mov_b32 exec_lo, 0x{:x}",
                0xffffu32 << (pass * 16)
            ));
            for step in 0..32 {
                out.line(&format!(
                    "ds_load_b128 v[{}:{}], v20 offset:{}",
                    state(step * 4),
                    state(step * 4 + 3),
                    step * 16
                ));
            }
            out.line("s_wait_dscnt 0x0");
            out.line("s_mov_b32 exec_lo, -1");
            if pass == 0 {
                out.line(&format!("v_subrev_u32 v20, {}, v20", 16 * stride));
            }
        }
    }
}

/// **The state rows given back whole** (2026-12-15): [`stage_in`] in reverse, each lane's row into the staging region,
/// each wave's rows out 512 bytes an instruction from the bank registers.
fn stage_out(out: &mut Source, half: bool, state: impl Fn(usize) -> usize) {
    out.comment("the state rows staged by their lanes and written whole");
    stage_addresses(out, half);
    let stride = stage_stride(half);
    if half {
        for step in 0..16 {
            out.line(&format!(
                "ds_store_b128 v20, v[{}:{}] offset:{}",
                state(step * 4),
                state(step * 4 + 3),
                step * 16
            ));
        }
        out.line("s_wait_dscnt 0x0");
        for row in 0..16 {
            let temp = STAGE_TEMP + row * 4;
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v19 offset:{}",
                temp,
                temp + 3,
                row * 2 * stride
            ));
        }
        out.line("s_wait_dscnt 0x0");
        for row in 0..16 {
            let temp = STAGE_TEMP + row * 4;
            out.line(&format!(
                "global_store_dwordx4 v18, v[{}:{}], s[6:7] offset:{}",
                temp,
                temp + 3,
                row * 512
            ));
        }
    } else {
        for pass in 0..2 {
            out.line(&format!(
                "s_mov_b32 exec_lo, 0x{:x}",
                0xffffu32 << (pass * 16)
            ));
            for step in 0..32 {
                out.line(&format!(
                    "ds_store_b128 v20, v[{}:{}] offset:{}",
                    state(step * 4),
                    state(step * 4 + 3),
                    step * 16
                ));
            }
            out.line("s_wait_dscnt 0x0");
            out.line("s_mov_b32 exec_lo, -1");
            for row in 0..16 {
                let temp = STAGE_TEMP + row * 4;
                out.line(&format!(
                    "ds_load_b128 v[{}:{}], v19 offset:{}",
                    temp,
                    temp + 3,
                    row * stride
                ));
            }
            out.line("s_wait_dscnt 0x0");
            for row in 0..16 {
                let temp = STAGE_TEMP + row * 4;
                out.line(&format!(
                    "global_store_dwordx4 v18, v[{}:{}], s[6:7] offset:{}",
                    temp,
                    temp + 3,
                    (pass * 16 + row) * 512
                ));
            }
            if pass == 0 {
                // the bank registers are read again on pass one: the stores must have taken them
                out.line("s_wait_storecnt 0x0");
                out.line(&format!("v_subrev_u32 v20, {}, v20", 16 * stride));
            }
        }
    }
}

/// **The walk with the state row in registers** (TF-P02-021, eight clients): loaded from the
/// source once, every token's two passes over it in the streamed walk's order, stored once.
fn delta_resident(out: &mut Source, half: bool, gate: NormGate) {
    let chunks = RESIDENT_WIDTH / (UNROLL * 4);
    let state = |index: usize| RESIDENT_STATE + index;
    out.label(".Lresident");
    stage_in(out, half, state);
    if half {
        // sixteen loads of eight halves into the upper half of the row's registers, widened
        // from the front: a pair's destinations are always below the registers still to be read
        let held = RESIDENT_WIDTH / 2;
        for pair in 0..held {
            let from = state(held + pair);
            out.line(&format!("v_lshrrev_b32 v18, 16, v{from}"));
            out.line(&format!("v_cvt_f32_f16 v{}, v{from}", state(2 * pair)));
            out.line(&format!("v_cvt_f32_f16 v{}, v18", state(2 * pair + 1)));
        }
    }
    // **The token's key and query through the group segment** (TF-P02-095 S12): each thread
    // fetches one element of each, the four waves meet, and every thread reads the whole rows
    // back from the segment — one fetch from memory a token where the walk below waited on eight,
    // and the next token's elements are fetched while this one is walked. The rows are the same
    // words in the same order, so every product is the one it was.
    out.comment("token zero's key and query elements, one of each a thread");
    out.line("v_lshlrev_b32 v18, 2, v0");
    out.line("s_lshl_b32 s44, s21, 2");
    out.line("v_add_u32 v19, s44, v18");
    out.line("global_load_dword v16, v19, s[12:13]");
    out.line("global_load_dword v17, v19, s[8:9]");
    out.line("s_mov_b32 s42, 0");
    conv_setup(out);
    // **What every token reads that does not move, read once** (TF-P02-127): the two
    // coefficient vectors and the normalization's weight; then token zero's fetch ahead
    out.line("s_cmp_eq_u64 s[56:57], 0");
    out.line("s_cbranch_scc1 .Lrcoefficients");
    out.line("global_load_dword v56, v42, s[56:57]");
    out.line("global_load_dword v57, v42, s[58:59]");
    out.label(".Lrcoefficients");
    out.line("s_cmp_eq_u64 s[52:53], 0");
    out.line("s_cbranch_scc1 .Lrweight");
    out.line("v_lshlrev_b32 v52, 2, v0");
    out.line(&format!("global_load_dword v{NORM_WEIGHT}, v52, s[48:49]"));
    out.label(".Lrweight");
    delta_ahead(out, "v4", "v43@.Lrvalue0", "v1@.Lrgate0");
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Lrtoken");
    conv_token(out);
    out.comment("this token's rows into its half of the segment, then every thread reads them");
    out.line("s_lshl_b32 s45, s42, 10");
    out.line(&format!("s_add_u32 s45, s45, {RESIDENT_ROWS_OFFSET}"));
    out.line("v_add_u32 v35, s45, v18");
    out.line("s_wait_loadcnt 0x0");
    out.line("ds_store_b32 v35, v16");
    out.line("ds_store_b32 v35, v17 offset:512");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line("v_mov_b32 v36, s45");
    delta_coefficients_resident(out);
    out.line(&format!("v_mov_b32 v{CURRENT_GATE}, v{AHEAD_GATE}"));
    out.comment("the next token's elements, while this one is walked");
    out.line("s_add_u32 s54, s33, 1");
    out.line("s_cmp_lt_u32 s54, s29");
    out.line("s_cbranch_scc0 .Lrnext");
    conv_prefetch(out);
    out.line("s_add_u32 s55, s21, s30");
    out.line("s_lshl_b32 s55, s55, 2");
    out.line("v_add_u32 v19, s55, v18");
    out.line("global_load_dword v16, v19, s[12:13]");
    out.line("global_load_dword v17, v19, s[8:9]");
    // the cursors the token's end moves on, here a token early, in registers pass two reloads
    out.line("v_add_u32 v93, s36, v4");
    out.line("v_add_u32 v94, s34, v43");
    out.line("v_add_u32 v95, s35, v1");
    delta_ahead(out, "v93", "v94@.Lrvalue", "v95@.Lrgate");
    out.label(".Lrnext");
    out.comment("pass one: the decayed read of this row against the key");
    out.line("v_mov_b32 v8, 0");
    for chunk in 0..chunks {
        for step in 0..UNROLL {
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v36 offset:{}",
                RESIDENT_KEY + step * 4,
                RESIDENT_KEY + step * 4 + 3,
                (chunk * UNROLL + step) * 16
            ));
        }
        out.line("s_waitcnt lgkmcnt(0)");
        for index in 0..UNROLL * 4 {
            out.line(&format!(
                "v_fmac_f32 v8, v{}, v{}",
                state(chunk * UNROLL * 4 + index),
                RESIDENT_KEY + index
            ));
        }
    }
    out.line("v_mul_f32 v8, v5, v8");
    out.line("v_sub_f32 v14, v7, v8");
    out.line("v_mul_f32 v14, v6, v14");
    out.comment("pass two: decay the row, add the rank-one term, read it back with the query");
    out.line("v_mov_b32 v15, 0");
    for chunk in 0..chunks {
        for step in 0..UNROLL {
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v36 offset:{}",
                RESIDENT_KEY + step * 4,
                RESIDENT_KEY + step * 4 + 3,
                (chunk * UNROLL + step) * 16
            ));
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v36 offset:{}",
                RESIDENT_QUERY + step * 4,
                RESIDENT_QUERY + step * 4 + 3,
                512 + (chunk * UNROLL + step) * 16
            ));
        }
        out.line("s_waitcnt lgkmcnt(0)");
        for index in 0..UNROLL * 4 {
            let held = state(chunk * UNROLL * 4 + index);
            out.line(&format!("v_mul_f32 v{held}, v5, v{held}"));
            out.line(&format!(
                "v_fmac_f32 v{held}, v14, v{}",
                RESIDENT_KEY + index
            ));
        }
        for index in 0..UNROLL * 4 {
            out.line(&format!(
                "v_fmac_f32 v15, v{}, v{}",
                state(chunk * UNROLL * 4 + index),
                RESIDENT_QUERY + index
            ));
        }
    }
    delta_finish(out, ".Lrplain", ".Lrtoken", true, gate);
    conv_window(out);
    if half {
        // rounded to nearest even, two to a register, in place from the front
        for pair in 0..RESIDENT_WIDTH / 2 {
            out.line(&format!("v_cvt_f16_f32 v18, v{}", state(2 * pair)));
            out.line(&format!("v_cvt_f16_f32 v19, v{}", state(2 * pair + 1)));
            out.line(&format!("v_pack_b32_f16 v{}, v18, v19", state(pair)));
        }
    }
    stage_out(out, half, state);
    out.line("s_endpgm");
}

/// Attention over a head of two hundred and fifty-six elements, with grouped keys.
/// Whole positions of the cache in flight at once in the wide attention, and where their key and
/// value words land. Half precision puts a position in eight registers rather than sixteen, so six
/// fit the allocation this program already declares, because the banks belong to the merge that
/// runs after the loop.
const WIDE: usize = 6;
const POSITION_BANK: u32 = 40;

pub fn attention_wide() -> String {
    emit_wide(false, false, 0)
}

/// **The wide attention over the qwen4exp sparse attention's cache** (ADR-0068 §9): a pool block's key rows are its
/// sixteen positions' then one row of its four block keys (so a key's row is `p + p / 16` of the block-table position
/// `p`), and a row reads only the blocks of four its mask selects (`0x80` the step's first mask row, `0x88` a row's
/// words, the fold's slot 11 a row's own); a null mask reads every position, the wide attention's bits.
pub fn attention_wide_indexed() -> String {
    emit_wide(false, false, 1)
}

/// **The same reader over a tensor group's card of Qwen4-35B-A3B** (ADR-0049 amendment of 2026-12-11): a cache row of
/// one key head of 256 (its heads and group from the arguments, as ever), a pool block's key rows its sixteen positions'
/// then the two rows its four block keys take (a key's row `p + 2 · (p / 16)`). Every row answers the whole reader's bits
/// for its heads (the AMD backend's card test holds them).
pub fn attention_wide_indexed_kv1() -> String {
    emit_wide(false, false, 2)
}

/// **One sequence slice of a tensor-parallel grid's decode and verify attention** (ADR-0049 slice
/// S24-8): the same scan over the slice's compacted cache, every row told the reach its slice holds
/// of its own (`tenta_tensor_parallel::partition::slice_positions`), its slices folded as the whole
/// scan folds them — and nothing normalized: each row and head's record is its accumulator, then its
/// maximum and total, head-major (`[head][row][260]`, the head stride the argument at 0x78).
pub fn attention_wide_grid() -> String {
    emit_wide(false, true, 0)
}

/// The same scan over a four-bit key cache and an eight-bit float value cache.
pub fn attention_wide_narrow() -> String {
    emit_wide(true, false, 0)
}

/// `block_key_rows`: the rows of block keys past a pool block's sixteen key rows of the indexed cache, zero for any
/// other cache.
fn emit_wide(narrow: bool, grid: bool, block_key_rows: u32) -> String {
    let indexed = block_key_rows > 0;
    assert!(
        !(narrow && grid),
        "a grid slice reads the half-precision cache"
    );
    assert!(
        !(indexed && (narrow || grid)),
        "the indexed cache is the half-precision one of a whole card"
    );
    let mut out = if block_key_rows == 2 {
        Source::new(
            "attention_wide_indexed_kv1_gfx1201_v1.s",
            "Project-owned gfx1201 attention over a head of two hundred and fifty-six elements with grouped keys over the qwen4exp sparse attention's cache on a tensor group's card (ADR-0049 amendment of 2026-12-11): the indexed reader's scan over a cache row of one key head, a pool block's key rows its sixteen positions' and then its two block keys' rows, and a position read only where the row's mask selects its block of four; a null mask reads every position.",
        )
    } else if indexed {
        Source::new(
            "attention_wide_indexed_gfx1201_v1.s",
            "Project-owned gfx1201 attention over a head of two hundred and fifty-six elements with grouped keys over the qwen4exp sparse attention's cache (ADR-0068): the wide attention's scan, a pool block's key rows its sixteen positions' and then its block keys' row, and a position read only where the row's mask selects its block of four; a null mask reads every position.",
        )
    } else if grid {
        Source::new(
            "attention_wide_grid_gfx1201_v1.s",
            "Project-owned gfx1201 attention over a head of two hundred and fifty-six elements with grouped keys over one sequence slice of a tensor-parallel grid (ADR-0049 S24-8): the wide attention's scan and fold over the slice's compacted cache, each row its own reach of the slice, and a record of the unnormalized accumulator, the running maximum and the total of every row and head, head-major, in place of the attended row.",
        )
    } else if narrow {
        Source::new(
            "attention_wide_int4k_fp8v_gfx1201_v1.s",
            "Project-owned gfx1201 attention over a head of two hundred and fifty-six elements with grouped keys, reading a four-bit key cache under a block scale of thirty-two and an eight-bit float value cache. The query is quantized to eight bits once for the head so the score is an integer dot product, and the value is widened two elements at a time; a position of one layer is then fourteen bytes a lane instead of thirty-two.",
        )
    } else {
        Source::new(
            "attention_wide_gfx1201_v1.s",
            "Project-owned gfx1201 attention over a head of two hundred and fifty-six elements with grouped keys, scanning a cache of arbitrary length with a running softmax. One workgroup serves one query head of one token, and a causal chunk gives each row its own reach, so the same program runs a prompt in one dispatch and a continuation in another.",
        )
    };
    if narrow {
        out.line(".macro div_f32 output, numerator, denominator, temporary0, temporary1, temporary2, temporary3, temporary4");
        out.line("v_div_scale_f32 \\temporary0, null, \\denominator, \\denominator, \\numerator");
        out.line("v_rcp_f32 \\temporary1, \\temporary0");
        out.line("v_xor_b32 \\temporary0, 0x80000000, \\temporary0");
        out.line("v_fma_f32 \\temporary2, \\temporary0, \\temporary1, 1.0");
        out.line("v_fmac_f32 \\temporary1, \\temporary2, \\temporary1");
        out.line("v_div_scale_f32 \\temporary2, vcc_lo, \\numerator, \\denominator, \\numerator");
        out.line("v_mul_f32 \\temporary3, \\temporary2, \\temporary1");
        out.line("v_fma_f32 \\temporary4, \\temporary0, \\temporary3, \\temporary2");
        out.line("v_fmac_f32 \\temporary3, \\temporary4, \\temporary1");
        out.line("v_fmac_f32 \\temporary2, \\temporary0, \\temporary3");
        out.line("v_div_fmas_f32 \\temporary0, \\temporary2, \\temporary1, \\temporary3");
        out.line("v_div_fixup_f32 \\output, \\temporary0, \\denominator, \\numerator");
        out.line(".endm");
    }
    // s[4:5] out, s[6:7] query, s[8:9] key cache, s[10:11] value cache, s12 positions,
    // s13 heads, s14 query heads per key head, s15 cache row, s16 scale, s17 row base, s18 causal,
    // s[36:37] the rows the slices publish, s[38:39] their maxima and totals, s[42:43] the counter
    // each head announces itself through, s44 slices, s45 positions to a slice
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_load_dwordx4 s[16:19], s[0:1], 0x30");
    out.line("s_load_dwordx4 s[36:39], s[0:1], 0x40");
    out.line("s_load_dwordx4 s[40:43], s[0:1], 0x50");
    // the fold at 0x60: slots 0 to 6 move the output, the query, the two caches and the three
    // slice buffers; slot 7 the positions, slot 8 the positions to a slice
    out.comment("this seat's row of the block table, which every read below is placed by");
    out.line("s_load_dwordx2 s[54:55], s[0:1], 0x70");
    if grid {
        out.comment("a grid slice's records: the elements between two heads' first records");
        out.line("s_load_dword s98, s[0:1], 0x78");
    }
    if indexed {
        out.comment(
            "the step's first mask row and a row's words (a null mask reads every position)",
        );
        out.line("s_load_dwordx2 s[28:29], s[0:1], 0x80");
        out.line("s_load_dword s27, s[0:1], 0x88");
    }
    out.row_fold_load(0x60);
    out.line("s_waitcnt lgkmcnt(0)");
    out.row_fold(
        26,
        // **Slots two and three are gone with the second road.** They moved the key and value
        // pointers by this row's cache region, which is what a seat used to reach the kernel as.
        // The pointers are the layer's now and are the same for every row; the region arrives as
        // slot ten, the row of the block table, and moving the pointers as well would count it
        // twice. Slots two and three are dead: every attention dispatch has crossed, the host stopped
        // writing them, and the tiled branch never read them — it carries no fold at all.
        // **Slot eleven moves a row's mask**, the indexed scan's s28 and s29 (ADR-0068 §9): the other scans never
        // read the pair, so one declaration serves every scan.
        &[
            (0, 4),
            (1, 6),
            (4, 36),
            (5, 38),
            (6, 40),
            (10, 54),
            (11, 28),
        ],
        &[(7, 12), (8, 43), (9, 42)],
    );
    out.line("s_add_u32 s26, s17, s26");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_readfirstlane_b32 s19, v2");
    out.comment("this lane's eight elements of the head");
    out.line("v_lshlrev_b32 v3, 3, v1");
    out.comment(
        "The token this row belongs to and the head within it — or, when a head is cut into",
    );
    out.comment(
        "slices, the slice and the head. The identifier is the same division either way; what",
    );
    out.comment(
        "changes is that the row a slice answers is its head rather than the whole identifier.",
    );
    out.divide("s26", "s13", 7, 17, 16);
    out.line("v_readfirstlane_b32 s23, v7");
    out.line("v_readfirstlane_b32 s24, v17");
    out.comment(
        "**A folded step's rows each keep the slice count their own reach chose.** The grid is",
    );
    out.comment(
        "as wide as the widest row's, and a slice past this row's own count would arrive at the",
    );
    out.comment(
        "counter its head folds through and be counted; so it leaves before it is anything.",
    );
    out.comment("An unfolded dispatch is a chunk, whose quotient is a token and is not cut.");
    out.line("s_cmp_eq_u32 s63, 0");
    out.line("s_cbranch_scc1 .Lsliceknown");
    out.line("s_cmp_lt_u32 s23, s42");
    out.line("s_cbranch_scc1 .Lsliceknown");
    out.line("s_endpgm");
    out.label(".Lsliceknown");
    out.line("s_cmp_gt_u32 s42, 1");
    out.line("s_cselect_b32 s46, s24, s26");
    out.line("s_mul_i32 s20, s46, 256");
    out.line("v_add_u32 v4, s20, v3");
    out.line("v_lshlrev_b32 v4, 2, v4");
    out.line("global_load_dwordx4 v[8:11], v4, s[6:7]");
    out.line("global_load_dwordx4 v[12:15], v4, s[6:7] offset:16");
    out.comment(
        "**The scale is folded into the query, and it carries `log2 e` with it.** The score",
    );
    out.comment("is then already in the units the hardware's exponential takes, so the loop pays");
    out.comment("neither the scaling multiply nor the conversion.");
    out.line("s_waitcnt vmcnt(0)");
    if narrow {
        quantize_wide_query(&mut out);
    } else {
        for index in 0..8 {
            out.line(&format!("v_mul_f32 v{0}, s16, v{0}", 8 + index));
        }
    }
    out.comment(
        "A causal chunk gives each token its own reach, and the token is the quotient this",
    );
    out.comment(
        "row already produced, so one dispatch covers the whole chunk. What the host passes",
    );
    out.comment("is then the position the chunk starts at rather than a count.");
    out.line("s_cmp_lg_u32 s18, 0");
    out.line("s_cselect_b32 s25, s23, 0");
    out.line("s_add_u32 s12, s12, s25");
    out.line("s_cmp_lg_u32 s18, 0");
    out.line("s_cselect_b32 s25, 1, 0");
    out.line("s_add_u32 s12, s12, s25");
    if indexed {
        out.comment("a causal chunk's token reads its own mask row: words · token past the first");
        out.line("s_cmp_eq_u64 s[28:29], 0");
        out.line("s_cbranch_scc1 .Lmaskrow");
        out.line("s_cmp_lg_u32 s18, 0");
        out.line("s_cselect_b32 s34, s23, 0");
        out.line("s_mul_i32 s34, s34, s27");
        out.line("s_lshl_b32 s34, s34, 2");
        out.line("s_add_u32 s28, s28, s34");
        out.line("s_addc_u32 s29, s29, 0");
        out.label(".Lmaskrow");
    }
    out.comment("where this slice of the cache begins and ends; one slice is the whole of it");
    out.line("s_mul_i32 s47, s23, s43");
    out.line("s_add_u32 s48, s47, s43");
    out.line("s_min_u32 s48, s48, s12");
    out.line("s_cmp_gt_u32 s42, 1");
    out.line("s_cselect_b32 s49, s47, 0");
    out.line("s_cmp_gt_u32 s42, 1");
    out.line("s_cselect_b32 s12, s48, s12");
    out.comment("**The walk starts where the slice starts, and so does its address.** Taking the");
    out.comment("first position from the wave alone and the bound from the slice would have every");
    out.comment("slice read the same head of the cache while its counter said otherwise.");
    out.line("s_add_u32 s46, s49, s19");
    out.comment("the key head this query head shares");
    out.divide("s24", "s14", 19, 17, 16);
    out.line("v_readfirstlane_b32 s25, v19");
    out.line("s_mul_i32 s26, s25, 256");
    out.line("v_add_u32 v20, s26, v3");
    if narrow {
        out.comment(
            "**The two units this cache is counted in, once.** The key row is bytes, because four",
        );
        out.comment(
            "bits an element is not a shift of an element index, and the scale plane begins where",
        );
        out.comment(
            "the nibbles end; the value row is a byte an element. The row width is the caller's,",
        );
        out.comment("not a constant. The addresses themselves are built per read below.");
        out.line("s_lshr_b32 s21, s15, 1");
        out.line("s_lshr_b32 s22, s15, 5");
        out.line("s_lshl_b32 s22, s22, 1");
        out.line("s_add_u32 s22, s21, s22");
    }
    out.comment("running maximum, running total and the accumulator");
    out.line("v_mov_b32 v24, 0xff800000");
    out.line("v_mov_b32 v25, 0");
    for index in 0..8 {
        out.line(&format!("v_mov_b32 v{}, 0", 32 + index));
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_mov_b32 s30, s46");
    out.line("s_cmp_ge_u32 s30, s12");
    out.line("s_cbranch_scc1 .Lmerge");
    // **Positions in flight, and the reason this is where the depth of a context is paid.** A wave
    // folds one position at a time — the running maximum and the running sum carry across them — but
    // the loads do not depend on each other, and one dependent load per position makes this a chain
    // as deep as the cache. At a depth of sixteen thousand it read `537 MB` of cache a token at an
    // effective `55 GB/s` where the reference manages `298`. Three whole positions are in flight
    // here, in the register banks the merge below uses after the loop, so this needs no allocation it
    // did not already have.
    let body = |out: &mut Source, bank: u32, tag: &str, step: usize| {
        if indexed {
            out.line(&format!("s_bitcmp1_b32 s56, {step}"));
            out.line(&format!("s_cbranch_scc1 .Lskipped{tag}"));
        }
        if narrow {
            // **The score is an integer dot product and the widening feeds it.** A lane holds eight
            // elements of the head, which is one dword of nibbles; flipping each nibble's top bit
            // makes every code unsigned so the whole bias leaves the loop as `-8 * sum(q)`, and the
            // evens and odds of the dword meet the two halves the query was packed into.
            out.line(&format!("v_xor_b32 v5, 0x88888888, v{bank}"));
            out.line("v_and_b32 v31, 0x0f0f0f0f, v5");
            out.line("v_lshrrev_b32 v5, 4, v5");
            out.line("v_and_b32 v5, 0x0f0f0f0f, v5");
            out.line("v_dot4_i32_iu8 v26, v8, v31, v10 neg_lo:[1,0,0]");
            out.line("v_dot4_i32_iu8 v26, v9, v5, v26 neg_lo:[1,0,0]");
            out.line("v_cvt_f32_i32 v26, v26");
            out.line(&format!("v_cvt_f32_f16 v31, v{}", bank + 1));
            out.line("v_mul_f32 v26, v26, v31");
            out.line("v_mul_f32 v26, v11, v26");
        } else {
            // **The query stays single precision here.** A mixed multiply-add takes the half straight
            // out of the cache register at either end of it, so the dot is the same eight instructions
            // a packed one would be two of — and this path is bound by the weight stream, not by these.
            for index in 0..8 {
                let carry = if index == 0 {
                    "0".to_string()
                } else {
                    "v26".to_string()
                };
                out.line(&format!(
                    "v_fma_mix_f32 v26, v{}, v{}, {carry} op_sel:[0,{},0] op_sel_hi:[0,1,0]",
                    8 + index,
                    bank + index / 2,
                    index % 2
                ));
            }
        }
        out.line("s_nop 1");
        for shift in [1, 2, 4, 8] {
            out.line(&format!(
                "v_add_f32 v26, v26, v26 row_shr:{shift} bound_ctrl:0"
            ));
        }
        out.comment("the other half's last lane, then the sum of the two");
        out.line("v_permlanex16_b32 v27, v26, -1, -1");
        out.line("v_add_f32 v26, v26, v27");
        out.line("v_readlane_b32 s31, v26, 31");
        out.line("v_mov_b32 v26, s31");
        // The reference maximum is allowed to lag, so the whole rescale — the exponential that
        // produces its factor, the total and the eight accumulator words — runs only when a score
        // arrives more than `TILE_TAU` above it. The score is the same in every lane of the wave,
        // so the branch is uniform and costs a compare and a test.
        out.line(&format!("v_add_f32 v28, {TILE_TAU}, v24"));
        out.line("v_cmp_gt_f32 vcc_lo, v26, v28");
        out.line(&format!("s_cbranch_vccz .Lheld{tag}"));
        out.line("v_sub_f32 v29, v24, v26");
        out.line("v_exp_f32 v29, v29");
        out.line("v_mov_b32 v24, v26");
        out.line("s_nop 1");
        out.line("v_mul_f32 v25, v25, v29");
        for index in 0..8 {
            out.line(&format!("v_mul_f32 v{0}, v{0}, v29", 32 + index));
        }
        out.label(&format!(".Lheld{tag}"));
        out.line("v_sub_f32 v30, v26, v24");
        out.line("v_exp_f32 v30, v30");
        out.line("s_nop 1");
        out.line("v_add_f32 v25, v25, v30");
        if narrow {
            // A value row is a byte an element, so a pair of them is widened at a time and the
            // accumulator takes a plain multiply-add instead of a mixed one.
            for pair in 0..4 {
                out.line(&format!(
                    "v_cvt_pk_f32_fp8 v[6:7], v{} op_sel:[{},0]",
                    bank + 2 + pair / 2,
                    pair % 2
                ));
                out.line(&format!("v_fmac_f32 v{}, v30, v6", 32 + pair * 2));
                out.line(&format!("v_fmac_f32 v{}, v30, v7", 32 + pair * 2 + 1));
            }
        } else {
            for index in 0..8 {
                out.line(&format!(
                    "v_fma_mix_f32 v{0}, v30, v{1}, v{0} op_sel:[0,{2},0] op_sel_hi:[0,1,0]",
                    32 + index,
                    bank + 4 + index / 2,
                    index % 2
                ));
            }
        }
        if indexed {
            out.label(&format!(".Lskipped{tag}"));
        }
    };
    // **The address is rebuilt for every read, because a block table is not a stride.** A wave
    // answers every eighth position and a block holds sixteen, so two reads of one wave are in
    // different blocks as often as not and nothing about the second follows from the first. One
    // entry of this seat's row names the physical block; the low four bits of the position say how
    // far into it the read sits. `attention_decode_fused::address_at` pays the same lookup a bank,
    // for the same reason and in the same shape.
    //
    // **The physical position, not the physical byte.** Each plane multiplies it by its own row
    // width below — bytes for a row of nibbles, elements for a row of halves — so the indirection
    // leaves every plane's arithmetic alone.
    //
    // **What it costs, stated rather than waved away.** Six scalar operations, one scalar load and
    // a wait on it, then a `v_mov` and a quarter-rate `v_mul_lo_u32` — per read, where the stride
    // was hoisted above the loop. Each of the six unrolled reads blocks on its own scalar round
    // trip before issuing its global loads, which is exactly the serialisation the "three positions
    // in flight" argument below was written against. **No decode timing has been taken since this
    // changed**, on a branch named for decode throughput; the correctness is measured and the cost
    // is not.
    let issue = |out: &mut Source, bank: u32, step: usize, tag: &str| {
        out.line(&format!("s_add_u32 s50, s30, {}", 8 * step));
        if indexed {
            out.comment("whether the row's mask selects this position's block of four (s56's bit: it does not)");
            out.line(&format!("s_bitset0_b32 s56, {step}"));
            out.line("s_cmp_eq_u64 s[28:29], 0");
            out.line(&format!("s_cbranch_scc1 .Lselected{tag}"));
            out.line("s_lshr_b32 s44, s50, 7");
            out.line("s_lshl_b32 s44, s44, 2");
            out.line("s_load_dword s44, s[28:29], s44");
            out.line("s_lshr_b32 s45, s50, 2");
            out.line("s_waitcnt lgkmcnt(0)");
            out.line("s_bitcmp1_b32 s44, s45");
            out.line(&format!("s_cbranch_scc1 .Lselected{tag}"));
            out.line(&format!("s_bitset1_b32 s56, {step}"));
            out.line(&format!("s_branch .Lissued{tag}"));
            out.label(&format!(".Lselected{tag}"));
        }
        out.line(&format!(
            "s_lshr_b32 s51, s50, {}",
            super::BLOCK_POSITIONS.trailing_zeros()
        ));
        out.line(&format!(
            "s_lshl_b32 s51, s51, {}",
            (std::mem::size_of::<u32>() as u32).trailing_zeros()
        ));
        // the block and the row are worked out where no vector instruction reads, so only `s52` and `s22` are guarded
        out.line("s_load_dword s%0, s[54:55], s51");
        out.line(&format!(
            "s_and_b32 s%1, s50, {}",
            super::BLOCK_POSITIONS - 1
        ));
        out.line("s_waitcnt lgkmcnt(0)");
        out.line(&format!(
            "s_lshl_b32 s%0, s%0, {}",
            super::BLOCK_POSITIONS.trailing_zeros()
        ));
        out.line("s_add_u32 s%0, s%0, s%1");
        out.line("s_mov_b32 s52, s%0");
        if !narrow && indexed {
            out.comment(
                "the key's row past the block keys' rows of the blocks before it: p + rows · (p / 16)",
            );
            out.line("s_lshr_b32 s%2, s%0, 4");
            if block_key_rows > 1 {
                out.line(&format!("s_mul_i32 s%2, s%2, {block_key_rows}"));
            }
            out.line("s_add_u32 s22, s%0, s%2");
        }
        out.line("v_mov_b32 v21, s52");
        if narrow {
            out.line("v_mul_lo_u32 v18, s22, v21");
            out.line("v_lshrrev_b32 v22, 1, v20");
            out.line("v_add_u32 v22, v18, v22");
            out.line("v_lshrrev_b32 v23, 5, v20");
            out.line("v_lshlrev_b32 v23, 1, v23");
            out.line("v_add_u32 v23, s21, v23");
            out.line("v_add_u32 v23, v18, v23");
            out.line("v_mul_lo_u32 v18, s15, v21");
            out.line("v_add_u32 v18, v20, v18");
            out.line(&format!("global_load_dword v{bank}, v22, s[8:9]"));
            out.line(&format!("global_load_ushort v{}, v23, s[8:9]", bank + 1));
            out.line(&format!(
                "global_load_dwordx2 v[{}:{}], v18, s[10:11]",
                bank + 2,
                bank + 3
            ));
        } else if indexed {
            out.line("v_mov_b32 v23, s22");
            out.line("v_mul_lo_u32 v22, s15, v23");
            out.line("v_add_u32 v22, v20, v22");
            out.line("v_lshlrev_b32 v22, 1, v22");
            out.line("v_mul_lo_u32 v18, s15, v21");
            out.line("v_add_u32 v18, v20, v18");
            out.line("v_lshlrev_b32 v18, 1, v18");
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v22, s[8:9]",
                bank,
                bank + 3
            ));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v18, s[10:11]",
                bank + 4,
                bank + 7
            ));
            out.label(&format!(".Lissued{tag}"));
        } else {
            out.line("v_mul_lo_u32 v22, s15, v21");
            out.line("v_add_u32 v22, v20, v22");
            out.line("v_lshlrev_b32 v22, 1, v22");
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v22, s[8:9]",
                bank,
                bank + 3
            ));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v22, s[10:11]",
                bank + 4,
                bank + 7
            ));
        }
    };
    out.label(".Lwide");
    out.line(&format!("s_add_u32 s33, s30, {}", 8 * WIDE - 7));
    out.line("s_cmp_gt_u32 s33, s12");
    out.line("s_cbranch_scc1 .Lposition");
    let turn = if narrow { 4 } else { 8 };
    for step in 0..WIDE {
        issue(
            &mut out,
            POSITION_BANK + step as u32 * turn,
            step,
            &format!("turn{step}"),
        );
    }
    out.line("s_waitcnt vmcnt(0)");
    for step in 0..WIDE {
        body(
            &mut out,
            POSITION_BANK + step as u32 * turn,
            &format!("turn{step}"),
            step,
        );
    }
    out.line(&format!("s_add_u32 s30, s30, {}", 8 * WIDE));
    out.line("s_branch .Lwide");
    out.comment("what the cache has left over when it is not a whole turn");
    out.label(".Lposition");
    out.line("s_cmp_ge_u32 s30, s12");
    out.line("s_cbranch_scc1 .Lmerge");
    issue(&mut out, POSITION_BANK, 0, "tail");
    out.line("s_waitcnt vmcnt(0)");
    body(&mut out, POSITION_BANK, "tail", 0);
    out.line("s_add_u32 s30, s30, 8");
    out.line("s_cmp_lt_u32 s30, s12");
    out.line("s_cbranch_scc1 .Lposition");
    out.label(".Lmerge");
    out.comment("each wave publishes its accumulator, its maximum and its total");
    out.line("v_lshlrev_b32 v57, 5, v1");
    out.line("v_lshlrev_b32 v58, 10, v2");
    out.line("v_add_u32 v58, v57, v58");
    out.line("ds_store_b128 v58, v[32:35]");
    out.line("ds_store_b128 v58, v[36:39] offset:16");
    out.line("v_lshlrev_b32 v59, 2, v2");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v1");
    out.line("s_and_saveexec_b32 s32, vcc_lo");
    out.line("ds_store_b32 v59, v24 offset:8192");
    out.line("ds_store_b32 v59, v25 offset:8224");
    out.line("s_mov_b32 exec_lo, s32");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    attention_wide_fold(&mut out, grid);
    out.finish()
}

/// **A grid slice's record of one row and head** (ADR-0049 slice S24-8), in place of the attended
/// row: the folded accumulator unnormalized, eight elements a lane of the first wave, at
/// `head * stride` elements of the row's records (`s98`, head-major; the head is the identifier the
/// attended row's address was built from), and the maximum (base-two
/// units, as this scan carries it) and the total after them at element 256. A slice that holds no
/// position leaves the fold's clamped maximum and a zero total, which the merge weighs at zero.
fn grid_record(out: &mut Source) {
    out.line("v_cmp_eq_u32 vcc_lo, 0, v2");
    out.line("s_and_saveexec_b32 s32, vcc_lo");
    out.comment(
        "the row this record is for, as the attended row's address found it (s20 = id * 256)",
    );
    out.line("s_lshr_b32 s99, s20, 8");
    out.line("s_mul_i32 s99, s99, s98");
    out.line("v_lshlrev_b32 v82, 3, v1");
    out.line("v_add_u32 v82, s99, v82");
    out.line("v_lshlrev_b32 v82, 2, v82");
    out.line("global_store_dwordx4 v82, v[64:67], s[4:5]");
    out.line("global_store_dwordx4 v82, v[68:71], s[4:5] offset:16");
    out.comment("the maximum and the total, from the first lane");
    out.line("v_mov_b32 v84, v61");
    out.line("v_mov_b32 v85, v63");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v1");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("global_store_dwordx2 v82, v[84:85], s[4:5] offset:1024");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_mov_b32 exec_lo, s32");
    out.line("s_endpgm");
}

/// **The whole of what a narrower key cache costs at the top of this kernel**: the query, quantized
/// to eight bits under one scale for the head, packed evens-then-odds to meet the way a dword of
/// nibbles widens, and its own sum taken once so the loop pays nothing for the bias.
///
/// The head here is the whole wave — thirty-two lanes of eight elements — so the peak is reduced
/// across the wave by the same shift-and-read pattern the score below is, and the scale it produces
/// is uniform. The scale, its reciprocal and the rounding are the three steps
/// `attention_decode_int4k` already takes, so a reference reproduces every code exactly rather than
/// within a tolerance.
///
/// Leaves `v8` the even codes, `v9` the odd ones, `v10` the bias and `v11` what the summed score is
/// multiplied by — the query's scale times the constant the caller folded `log2 e` and the head's
/// own scale into.
fn quantize_wide_query(out: &mut Source) {
    out.comment("the head's own extreme: eight elements in the lane, then all thirty-two lanes");
    out.line("v_max_f32 v40, |v8|, |v9|");
    for index in 2..8 {
        out.line(&format!("v_max_f32 v40, v40, |v{}|", 8 + index));
    }
    out.line("s_nop 1");
    // The same shift-and-read the score's sum uses below. `bound_ctrl:0` shifts in zero, which a
    // maximum of magnitudes cannot be moved by.
    for shift in [1, 2, 4, 8] {
        out.line(&format!(
            "v_max_f32 v40, v40, v40 row_shr:{shift} bound_ctrl:0"
        ));
    }
    out.line("v_readlane_b32 s28, v40, 15");
    out.line("v_mov_b32 v41, s28");
    out.line("v_max_f32 v40, v40, v41");
    out.line("v_readlane_b32 s28, v40, 31");
    out.line("v_mov_b32 v40, s28");
    out.comment(
        "the scale and its reciprocal, correctly rounded, so a reference can reproduce them",
    );
    out.line("v_mov_b32 v41, 0x42fe0000");
    out.line("div_f32 v42, v40, v41, v44, v45, v46, v47, v48");
    out.line("v_mov_b32 v41, 0x3f800000");
    out.line("div_f32 v43, v41, v42, v44, v45, v46, v47, v48");
    out.line("v_cmp_neq_f32_e32 vcc_lo, 0, v42");
    out.line("v_cndmask_b32_e32 v43, 0, v43, vcc_lo");
    out.comment(
        "**Evens then odds, because that is the order a dword of nibbles widens into.** Byte `k` of",
    );
    out.comment(
        "the first register is element `2k` of this lane and byte `k` of the second is `2k+1`.",
    );
    for dword in 0..2u32 {
        out.line(&format!("v_mov_b32 v{}, 0", 44 + dword));
        for step in 0..4u32 {
            let element = step * 2 + dword;
            out.line(&format!("v_mul_f32 v46, v{}, v43", 8 + element));
            out.line("v_rndne_f32 v46, v46");
            out.line("v_cvt_i32_f32 v46, v46");
            out.line("v_and_b32 v46, 0xff, v46");
            out.line(&format!(
                "v_lshl_or_b32 v{0}, v46, {1}, v{0}",
                44 + dword,
                step * 8
            ));
        }
    }
    out.comment("the bias of the unsigned widening: eight times the query's sum over this lane");
    out.line("v_mov_b32 v46, 0x01010101");
    out.line("v_mov_b32 v47, 0");
    for dword in 0..2u32 {
        out.line(&format!(
            "v_dot4_i32_iu8 v47, v{}, v46, v47 neg_lo:[1,0,0]",
            44 + dword
        ));
    }
    out.line("v_lshlrev_b32 v47, 3, v47");
    out.line("v_sub_u32 v47, 0, v47");
    out.comment("what the summed score is multiplied by: the query's scale and the caller's own");
    out.line("v_mul_f32 v48, s16, v42");
    out.line("v_mov_b32 v8, v44");
    out.line("v_mov_b32 v9, v45");
    out.line("v_mov_b32 v10, v47");
    out.line("v_mov_b32 v11, v48");
}

/// Tokens of a prompt one workgroup answers at once, and where their state lives.
///
/// **This is where a prompt's cost was.** The wide attention above gives one workgroup one token of
/// one head, so a prompt of `n` tokens reads the whole cache `n` times. A workgroup answering `TILE`
/// tokens reads each key and value block once for all of them.
///
/// The tile alone was worth a tenth; what the stage is actually bound by is the instructions it
/// issues, so the loop below is written to have as few as it can — the rescale is deferred, the
/// scale carries `log2 e`, and the cache is read in half precision two elements to an instruction.
pub(crate) const TILE: usize = 4;
/// Whole positions of the cache in flight at once. Half precision puts a position in eight
/// registers rather than sixteen, so twice as many fit the same allocation and the same occupancy.
const TILE_WIDE: usize = 6;
const TILE_QUERY: u32 = 8;
const TILE_ACCUMULATOR: u32 = 40;
const TILE_MAX: u32 = 72;
const TILE_SUM: u32 = 76;
const TILE_SCORE: u32 = 80;
const TILE_BROADCAST: u32 = 81;
const TILE_NEWMAX: u32 = 82;
const TILE_ALPHA: u32 = 83;
const TILE_WEIGHT: u32 = 84;
const TILE_BANK: u32 = 96;

/// How far the running maximum may lag behind the largest score seen, in the units the score is
/// carried in.
///
/// **This is the one place a rescale can be skipped without changing what is computed.** The
/// classic online softmax rescales the accumulator and the total on every position, `head_dim/32`
/// multiplies a lane, because it holds them relative to the maximum *so far*. Holding them relative
/// to a maximum that is allowed to lag by `tau` instead leaves the arithmetic identical — the terms
/// are all larger by the same factor and the final division by the total cancels it — and the
/// rescale then happens only when a score arrives more than `tau` above the reference.
///
/// Eight doublings, so a weight never exceeds `2^8` and the accumulator loses at most eight of its
/// twenty-four mantissa bits of headroom. The score is carried in base-two units, so the constant is
/// the plain eight.
pub(super) const TILE_TAU: &str = "0x41000000";

pub fn attention_wide_tiled() -> String {
    let mut out = Source::new(
        "attention_wide_tiled_gfx1201_v1.s",
        "Project-owned gfx1201 attention over a head of two hundred and fifty-six elements with grouped keys, where one workgroup answers a tile of consecutive prompt tokens of one head and the key and value cache is half precision. The cache is read once for the whole tile, each token of the tile is held to its own causal reach, and the rescale of the running softmax is deferred until a score arrives more than a fixed factor above the reference maximum.",
    );
    // s[4:5] out, s[6:7] query, s[8:9] key cache, s[10:11] value cache, s12 the position the chunk
    // starts at, s13 heads, s14 query heads per key head, s15 cache row, s16 scale times log2 e,
    // s17 row base, s18 causal, s19 tokens in the chunk
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_load_dwordx4 s[16:19], s[0:1], 0x30");
    out.comment("this seat's row of the block table, which every read below is placed by");
    out.line("s_load_dwordx2 s[52:53], s[0:1], 0x40");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_mov_b32 s26, ttmp9");
    out.line("s_add_u32 s26, s17, s26");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_readfirstlane_b32 s28, v2");
    out.comment("this lane's eight elements of the head");
    out.line("v_lshlrev_b32 v3, 3, v1");
    out.comment("the tile of tokens this workgroup answers, and the head within it");
    out.divide("s26", "s13", 5, 6, 4);
    out.line("v_readfirstlane_b32 s21, v5");
    out.line("v_readfirstlane_b32 s22, v6");
    out.line(&format!("s_mul_i32 s23, s21, {TILE}"));
    out.comment("the key head this query head shares");
    out.divide("s22", "s14", 5, 6, 4);
    out.line("v_readfirstlane_b32 s25, v5");
    out.line("s_sub_u32 s24, s19, 1");
    out.comment(
        "Each token of the tile has its own reach and its own row. A tile that runs past the",
    );
    out.comment(
        "end of the chunk is held to the last token there is, so nothing it reads or writes",
    );
    out.comment("leaves the buffers; the answer it computes there is simply not stored.");
    for token in 0..TILE {
        out.line(&format!("s_add_u32 s49, s23, {token}"));
        out.line("s_min_u32 s49, s49, s24");
        out.line(&format!("s_add_u32 s{}, s12, s49", 40 + token));
        out.line("s_mul_i32 s50, s49, s13");
        out.line("s_add_u32 s50, s50, s22");
        out.line(&format!("s_lshl_b32 s{}, s50, 8", 44 + token));
    }
    out.comment("the whole tile's reach, which is the last token's");
    out.line(&format!("s_add_u32 s48, s{}, 1", 40 + TILE - 1));
    out.comment(
        "The query is staged where the accumulator will live, because the accumulator is not",
    );
    out.comment("yet anything and the query is single precision until it has been scaled.");
    for token in 0..TILE as u32 {
        let staged = TILE_ACCUMULATOR + token * 8;
        out.line(&format!("v_add_u32 v4, s{}, v3", 44 + token));
        out.line("v_lshlrev_b32 v4, 2, v4");
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v4, s[6:7]",
            staged,
            staged + 3
        ));
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v4, s[6:7] offset:16",
            staged + 4,
            staged + 7
        ));
    }
    out.comment(
        "**The scale is folded into the query, and it carries `log2 e` with it.** The score",
    );
    out.comment("is then already in the units the hardware's exponential takes, so the loop pays");
    out.comment(
        "neither the scaling multiply nor the conversion — two instructions a token-position",
    );
    out.comment("pair, against thirty-two here, once. The query then narrows to the precision the");
    out.comment(
        "cache is held in, which is what lets the dot product take two elements at a time.",
    );
    out.line("s_waitcnt vmcnt(0)");
    for token in 0..TILE as u32 {
        let staged = TILE_ACCUMULATOR + token * 8;
        for index in 0..8 {
            out.line(&format!("v_mul_f32 v{0}, s16, v{0}", staged + index));
        }
        for index in 0..8 {
            out.line(&format!("v_cvt_f16_f32 v{0}, v{0}", staged + index));
        }
        for index in 0..4 {
            out.line(&format!(
                "v_pack_b32_f16 v{}, v{}, v{}",
                TILE_QUERY + token * 4 + index,
                staged + index * 2,
                staged + index * 2 + 1
            ));
        }
    }
    out.comment(
        "what this wave's address does not depend on: its key head and its lane's elements",
    );
    out.line("s_mul_i32 s26, s25, 256");
    out.line("v_add_u32 v5, s26, v3");
    out.comment("a running maximum, a running total and an accumulator for each token of the tile");
    for token in 0..TILE as u32 {
        // **Not negative infinity.** A token whose whole wave is out of reach would subtract that
        // from itself and get a NaN; the largest finite magnitude behaves identically everywhere a
        // real position is folded and stays a number where none is.
        out.line(&format!("v_mov_b32 v{}, 0xff7fffff", TILE_MAX + token));
        out.line(&format!("v_mov_b32 v{}, 0", TILE_SUM + token));
        for index in 0..8 {
            out.line(&format!(
                "v_mov_b32 v{}, 0",
                TILE_ACCUMULATOR + token * 8 + index
            ));
        }
    }
    out.line("s_mov_b32 s30, s28");
    out.line("s_cmp_ge_u32 s30, s48");
    out.line("s_cbranch_scc1 .Lmerge");
    let body = |out: &mut Source, bank: u32, step: usize, tag: &str| {
        if step == 0 {
            out.line("s_mov_b32 s34, s30");
        } else {
            out.line(&format!("s_add_u32 s34, s30, {}", step * 8));
        }
        for token in 0..TILE as u32 {
            let query = TILE_QUERY + token * 4;
            for index in 0..4 {
                let carry = if index == 0 {
                    "0".to_string()
                } else {
                    format!("v{TILE_SCORE}")
                };
                out.line(&format!(
                    "v_dot2_f32_f16 v{TILE_SCORE}, v{}, v{}, {carry}",
                    query + index,
                    bank + index
                ));
            }
            out.line("s_nop 1");
            for shift in [1, 2, 4, 8] {
                out.line(&format!(
                    "v_add_f32 v{TILE_SCORE}, v{TILE_SCORE}, v{TILE_SCORE} row_shr:{shift} bound_ctrl:0"
                ));
            }
            out.line(&format!("v_readlane_b32 s31, v{TILE_SCORE}, 15"));
            out.line(&format!("v_mov_b32 v{TILE_BROADCAST}, s31"));
            out.line(&format!(
                "v_add_f32 v{TILE_SCORE}, v{TILE_SCORE}, v{TILE_BROADCAST}"
            ));
            out.line(&format!("v_readlane_b32 s31, v{TILE_SCORE}, 31"));
            out.line(&format!("v_mov_b32 v{TILE_SCORE}, s31"));
            // **The tile's tokens have different reaches.** A position past this token's own is
            // scored at the largest finite magnitude, so it can never win the running maximum, and
            // its weight is then forced to zero rather than left to underflow — which makes the
            // fold the exact identity rather than an almost-identity.
            out.line(&format!("s_cmp_le_u32 s34, s{}", 40 + token));
            out.line("s_cselect_b32 s35, -1, 0");
            out.line(&format!(
                "v_cndmask_b32_e64 v{TILE_SCORE}, 0xff7fffff, v{TILE_SCORE}, s35"
            ));
            // The reference maximum is allowed to lag, so the whole rescale — the exponential that
            // produces its factor, the total and the eight accumulator words — runs only when a
            // score arrives more than `TILE_TAU` above it. The score is the same in every lane of
            // the wave, so the branch is uniform and costs a compare and a test.
            out.line(&format!(
                "v_add_f32 v{TILE_NEWMAX}, {TILE_TAU}, v{}",
                TILE_MAX + token
            ));
            out.line(&format!(
                "v_cmp_gt_f32 vcc_lo, v{TILE_SCORE}, v{TILE_NEWMAX}"
            ));
            out.line(&format!("s_cbranch_vccz .Lheld{tag}_{step}_{token}"));
            out.line(&format!(
                "v_sub_f32 v{TILE_ALPHA}, v{}, v{TILE_SCORE}",
                TILE_MAX + token
            ));
            out.line(&format!("v_exp_f32 v{TILE_ALPHA}, v{TILE_ALPHA}"));
            out.line(&format!("v_mov_b32 v{}, v{TILE_SCORE}", TILE_MAX + token));
            out.line("s_nop 1");
            out.line(&format!(
                "v_mul_f32 v{0}, v{0}, v{TILE_ALPHA}",
                TILE_SUM + token
            ));
            for index in 0..8 {
                let accumulator = TILE_ACCUMULATOR + token * 8 + index;
                out.line(&format!(
                    "v_mul_f32 v{accumulator}, v{accumulator}, v{TILE_ALPHA}"
                ));
            }
            out.label(&format!(".Lheld{tag}_{step}_{token}"));
            out.line(&format!(
                "v_sub_f32 v{TILE_WEIGHT}, v{TILE_SCORE}, v{}",
                TILE_MAX + token
            ));
            out.line(&format!("v_exp_f32 v{TILE_WEIGHT}, v{TILE_WEIGHT}"));
            out.line("s_nop 1");
            out.line(&format!(
                "v_cndmask_b32_e64 v{TILE_WEIGHT}, 0, v{TILE_WEIGHT}, s35"
            ));
            out.line(&format!(
                "v_add_f32 v{0}, v{0}, v{TILE_WEIGHT}",
                TILE_SUM + token
            ));
            // The value is half precision where it lies, and a mixed multiply-add takes a half
            // straight out of the register at either end of it, so nothing widens it first.
            for index in 0..8 {
                let accumulator = TILE_ACCUMULATOR + token * 8 + index;
                out.line(&format!(
                    "v_fma_mix_f32 v{accumulator}, v{TILE_WEIGHT}, v{}, v{accumulator} op_sel:[0,{},0] op_sel_hi:[0,1,0]",
                    bank + 4 + index / 2,
                    index % 2
                ));
            }
        }
    };
    // **The address is rebuilt for every read, because a block table is not a stride.** The same
    // reason as the continuation scan: this wave answers every eighth position and a block holds
    // sixteen, so two of its reads are in different blocks as often as not. One entry of the row
    // names the physical block, the low four bits say how far into it the read sits, and the row
    // width then multiplies the physical position — so the indirection costs one scalar lookup and
    // changes nothing else about the address.
    // **s52 to s57, chosen from the generated assembly and not from this source.** The setup above
    // holds each token's position in `s40`..`s43` and each token's query row in `s44`..`s47`, live
    // for the whole loop — `s48` takes the reach from `s43` and the body's causal mask compares
    // against it. Two earlier attempts read this file instead of the program: bare-token greps
    // cannot see `s[38:39]`-style ranges, and a range that belongs to another function is not
    // emitted into this one. Clobbering `s40`/`s41` gave `max_error=0.673` on the card and
    // clobbering `s43`..`s46` gave `1.000345` — the mask destroyed. The emitted `.s` says the high
    // water mark here is `s50`, so these six are above everything this program touches.
    let issue = |out: &mut Source, bank: u32, step: usize| {
        if step == 0 {
            out.line("s_mov_b32 s54, s30");
        } else {
            out.line(&format!("s_add_u32 s54, s30, {}", step * 8));
        }
        out.line(&format!(
            "s_lshr_b32 s55, s54, {}",
            super::BLOCK_POSITIONS.trailing_zeros()
        ));
        out.line(&format!(
            "s_lshl_b32 s55, s55, {}",
            (std::mem::size_of::<u32>() as u32).trailing_zeros()
        ));
        out.line("s_load_dword s56, s[52:53], s55");
        out.line(&format!(
            "s_and_b32 s57, s54, {}",
            super::BLOCK_POSITIONS - 1
        ));
        out.line("s_waitcnt lgkmcnt(0)");
        out.line(&format!(
            "s_lshl_b32 s56, s56, {}",
            super::BLOCK_POSITIONS.trailing_zeros()
        ));
        out.line("s_add_u32 s56, s56, s57");
        out.line("v_mov_b32 v6, s56");
        out.line("v_mul_lo_u32 v6, s15, v6");
        out.line("v_add_u32 v7, v5, v6");
        out.line("v_lshlrev_b32 v7, 1, v7");
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v7, s[8:9]",
            bank,
            bank + 3
        ));
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v7, s[10:11]",
            bank + 4,
            bank + 7
        ));
    };
    out.label(".Lwide");
    out.line(&format!("s_add_u32 s33, s30, {}", 8 * TILE_WIDE - 7));
    out.line("s_cmp_gt_u32 s33, s48");
    out.line("s_cbranch_scc1 .Lposition");
    for step in 0..TILE_WIDE {
        issue(&mut out, TILE_BANK + step as u32 * 8, step);
    }
    out.line("s_waitcnt vmcnt(0)");
    for step in 0..TILE_WIDE {
        body(&mut out, TILE_BANK + step as u32 * 8, step, "turn");
    }
    out.line(&format!("s_add_u32 s30, s30, {}", 8 * TILE_WIDE));
    out.line("s_branch .Lwide");
    out.comment("what the cache has left over when it is not a whole turn");
    out.label(".Lposition");
    out.line("s_cmp_ge_u32 s30, s48");
    out.line("s_cbranch_scc1 .Lmerge");
    issue(&mut out, TILE_BANK, 0);
    out.line("s_waitcnt vmcnt(0)");
    body(&mut out, TILE_BANK, 0, "tail");
    out.line("s_add_u32 s30, s30, 8");
    out.line("s_cmp_lt_u32 s30, s48");
    out.line("s_cbranch_scc1 .Lposition");
    out.label(".Lmerge");
    out.comment(
        "The merge across waves runs once per token of the tile, over the same local memory",
    );
    out.comment(
        "with a barrier between, because giving each token its own would cost four times the",
    );
    out.comment("allocation and the occupancy that buys.");
    out.line("v_lshlrev_b32 v15, 5, v1");
    out.line("v_lshlrev_b32 v9, 10, v2");
    out.line("v_add_u32 v8, v15, v9");
    out.line("v_lshlrev_b32 v9, 2, v2");
    out.line("v_mov_b32 v10, 0");
    for token in 0..TILE as u32 {
        if token > 0 {
            out.comment("the token before this one has finished reading");
            out.line("s_barrier_signal -1");
            out.line("s_barrier_wait -1");
        }
        out.line(&format!(
            "ds_store_b128 v8, v[{}:{}]",
            TILE_ACCUMULATOR + token * 8,
            TILE_ACCUMULATOR + token * 8 + 3
        ));
        out.line(&format!(
            "ds_store_b128 v8, v[{}:{}] offset:16",
            TILE_ACCUMULATOR + token * 8 + 4,
            TILE_ACCUMULATOR + token * 8 + 7
        ));
        out.line("v_cmp_eq_u32 vcc_lo, 0, v1");
        out.line("s_and_saveexec_b32 s32, vcc_lo");
        out.line(&format!(
            "ds_store_b32 v9, v{} offset:8192",
            TILE_MAX + token
        ));
        out.line(&format!(
            "ds_store_b32 v9, v{} offset:8224",
            TILE_SUM + token
        ));
        out.line("s_mov_b32 exec_lo, s32");
        out.line("s_waitcnt lgkmcnt(0)");
        out.line("s_barrier_signal -1");
        out.line("s_barrier_wait -1");
        out.comment("the eight partial softmaxes combined against one maximum");
        out.line("v_mov_b32 v11, 0xff800000");
        for wave in 0..8 {
            out.line(&format!("ds_load_b32 v12, v10 offset:{}", 8192 + wave * 4));
            out.line("s_waitcnt lgkmcnt(0)");
            out.line("v_max_f32 v11, v11, v12");
        }
        out.line("v_mov_b32 v13, 0");
        for index in 0..8 {
            out.line(&format!("v_mov_b32 v{}, 0", 16 + index));
        }
        for wave in 0..8 {
            out.line(&format!("ds_load_b32 v12, v10 offset:{}", 8192 + wave * 4));
            out.line(&format!("ds_load_b32 v14, v10 offset:{}", 8224 + wave * 4));
            out.line("s_waitcnt lgkmcnt(0)");
            out.line("v_sub_f32 v12, v12, v11");
            out.line("v_exp_f32 v12, v12");
            out.line("s_nop 1");
            out.line("v_fmac_f32 v13, v12, v14");
            out.line(&format!(
                "ds_load_b128 v[24:27], v15 offset:{}",
                wave * 1024
            ));
            out.line(&format!(
                "ds_load_b128 v[28:31], v15 offset:{}",
                wave * 1024 + 16
            ));
            out.line("s_waitcnt lgkmcnt(0)");
            for index in 0..4 {
                out.line(&format!("v_fmac_f32 v{}, v12, v{}", 16 + index, 24 + index));
            }
            for index in 0..4 {
                out.line(&format!("v_fmac_f32 v{}, v12, v{}", 20 + index, 28 + index));
            }
        }
        out.line("v_rcp_f32 v13, v13");
        out.line("s_nop 1");
        for index in 0..8 {
            out.line(&format!("v_mul_f32 v{0}, v13, v{0}", 16 + index));
        }
        out.comment(
            "a tile can reach past the last token of the chunk, and that answer is not stored",
        );
        out.line(&format!("s_add_u32 s49, s23, {token}"));
        out.line("s_cmp_lt_u32 s49, s19");
        out.line(&format!("s_cbranch_scc0 .Lskip{token}"));
        out.line("v_cmp_eq_u32 vcc_lo, 0, v2");
        out.line("s_and_saveexec_b32 s32, vcc_lo");
        out.line(&format!("v_add_u32 v32, s{}, v3", 44 + token));
        out.line("v_lshlrev_b32 v32, 2, v32");
        out.line("global_store_dwordx4 v32, v[16:19], s[4:5]");
        out.line("global_store_dwordx4 v32, v[20:23], s[4:5] offset:16");
        out.line("s_waitcnt vmcnt(0)");
        out.line("s_mov_b32 exec_lo, s32");
        out.label(&format!(".Lskip{token}"));
    }
    out.line("s_endpgm");
    out.finish()
}

/// The fold below one wave: the eight waves of a workgroup combined against one maximum, then the
/// slices of the head combined across workgroups, then the answer normalised and stored.
///
/// **It derives every address from the lane**, so it does not depend on how the loop above it
/// spread the head across the lanes — it only requires that local memory holds each wave's row in
/// the head's own order. A second arrangement of that loop was written against this contract and
/// then removed, because it measured no faster; the contract is worth keeping anyway.
pub(super) fn attention_wide_fold(out: &mut Source, grid: bool) {
    out.line("v_lshlrev_b32 v57, 5, v1");
    out.comment("the eight partial softmaxes combined against one maximum");
    out.line("v_mov_b32 v60, 0");
    out.line("v_mov_b32 v61, 0xff800000");
    for wave in 0..8 {
        out.line(&format!("ds_load_b32 v62, v60 offset:{}", 8192 + wave * 4));
        out.line("s_waitcnt lgkmcnt(0)");
        out.line("v_max_f32 v61, v61, v62");
    }
    out.comment(
        "**A slice of the cache can be empty**, and then every wave of it holds the maximum",
    );
    out.comment(
        "this fold starts from; subtracting that from itself is a NaN rather than a very small",
    );
    out.comment(
        "number, and one NaN poisons the head. Clamping leaves every real maximum untouched.",
    );
    out.line("v_max_f32 v61, v61, 0xff7fffff");
    out.line("v_mov_b32 v63, 0");
    for index in 0..8 {
        out.line(&format!("v_mov_b32 v{}, 0", 64 + index));
    }
    for wave in 0..8 {
        out.line(&format!("ds_load_b32 v62, v60 offset:{}", 8192 + wave * 4));
        out.line(&format!("ds_load_b32 v72, v60 offset:{}", 8224 + wave * 4));
        out.line("s_waitcnt lgkmcnt(0)");
        out.line("v_sub_f32 v62, v62, v61");
        out.line("v_exp_f32 v62, v62");
        out.line("s_nop 1");
        out.line("v_fmac_f32 v63, v62, v72");
        out.line("v_lshlrev_b32 v73, 10, v60");
        out.line("v_add_u32 v73, v57, v73");
        out.line(&format!(
            "ds_load_b128 v[74:77], v73 offset:{}",
            wave * 1024
        ));
        out.line(&format!(
            "ds_load_b128 v[78:81], v73 offset:{}",
            wave * 1024 + 16
        ));
        out.line("s_waitcnt lgkmcnt(0)");
        for index in 0..4 {
            out.line(&format!("v_fmac_f32 v{}, v62, v{}", 64 + index, 74 + index));
        }
        for index in 0..4 {
            out.line(&format!("v_fmac_f32 v{}, v62, v{}", 68 + index, 78 + index));
        }
    }
    // **The slices of one head are folded across workgroups, not only across waves.** A
    // continuation dispatches one workgroup to a query head, and this model has twenty-four of them
    // on a board of sixty-four compute units, so forty of them would never see this work at all.
    // Each slice publishes the row it accumulated together with its maximum and its total; the
    // slice that finds itself last folds them and writes the answer. Nobody waits on anybody, so a
    // head cut into more slices than the board holds at once cannot deadlock.
    //
    // The fold is the same rule as the one across waves above — a maximum, then a weighted sum —
    // and it is associative, so cutting a head differently changes only the order of the roundings.
    out.line("s_cmp_le_u32 s42, 1");
    out.line("s_cbranch_scc1 .Lwhole");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v2");
    out.line("s_mov_b32 s35, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("s_cbranch_execz .Lslicedone");
    out.comment("this slice's place among the slices of its head");
    out.line("s_mul_i32 s50, s23, s13");
    out.line("s_add_u32 s50, s50, s24");
    out.line("s_lshl_b32 s51, s50, 3");
    out.line("v_mov_b32 v56, s51");
    out.line("v_mov_b32 v54, v61");
    out.line("v_mov_b32 v55, v63");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v1");
    out.line("s_mov_b32 s52, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("global_store_dwordx2 v56, v[54:55], s[38:39] scope:SCOPE_DEV");
    out.line("s_mov_b32 exec_lo, s52");
    out.comment("and the row it accumulated, eight elements a lane");
    out.line("s_lshl_b32 s51, s50, 10");
    out.line("v_mov_b32 v57, s51");
    out.line("v_lshlrev_b32 v58, 5, v1");
    out.line("v_add_u32 v57, v58, v57");
    out.line("global_store_dwordx4 v57, v[64:67], s[36:37] scope:SCOPE_DEV");
    out.line("global_store_dwordx4 v57, v[68:71], s[36:37] offset:16 scope:SCOPE_DEV");
    // **The row has to be visible before the announcement, and on this target that is a different
    // counter.** Waiting on the store counter is what orders the row this slice published ahead of
    // the atomic that tells another workgroup to read it.
    out.line("s_wait_storecnt 0x0");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("announce the slice");
    out.line("v_mov_b32 v52, s24");
    out.line("v_lshlrev_b32 v52, 2, v52");
    out.line("v_mov_b32 v53, 1");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v1");
    out.line("s_mov_b32 s52, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("global_atomic_add_u32 v51, v52, v53, s[40:41] th:TH_ATOMIC_RETURN scope:SCOPE_DEV");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_mov_b32 exec_lo, s52");
    out.line("v_readfirstlane_b32 s53, v51");
    out.line("s_add_u32 s53, s53, 1");
    out.line("s_cmp_lg_u32 s53, s42");
    out.line("s_cbranch_scc1 .Lslicedone");
    out.comment("the last slice folds every slice of this head");
    out.line("s_lshl_b32 s54, s24, 3");
    out.line("s_lshl_b32 s55, s13, 3");
    out.line("v_mov_b32 v56, s54");
    out.line("v_mov_b32 v61, 0xff800000");
    out.line("s_mov_b32 s57, 0");
    out.label(".Lslicemax");
    out.line("global_load_dwordx2 v[54:55], v56, s[38:39] scope:SCOPE_DEV");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_max_f32 v61, v61, v54");
    out.line("v_add_u32 v56, s55, v56");
    out.line("s_add_u32 s57, s57, 1");
    out.line("s_cmp_lt_u32 s57, s42");
    out.line("s_cbranch_scc1 .Lslicemax");
    out.comment(
        "**A slice of the cache can be empty**, and then it holds the maximum this fold starts",
    );
    out.comment("from; subtracting that from itself is a NaN rather than a very small number.");
    out.line("v_max_f32 v61, v61, 0xff7fffff");
    out.line("v_mov_b32 v63, 0");
    for index in 0..8 {
        out.line(&format!("v_mov_b32 v{}, 0", 64 + index));
    }
    out.line("v_mov_b32 v56, s54");
    out.line("s_lshl_b32 s58, s24, 10");
    out.line("s_lshl_b32 s59, s13, 10");
    out.line("v_mov_b32 v57, s58");
    out.line("v_lshlrev_b32 v58, 5, v1");
    out.line("v_add_u32 v57, v58, v57");
    out.line("s_mov_b32 s57, 0");
    out.label(".Lslicefold");
    out.line("global_load_dwordx2 v[54:55], v56, s[38:39] scope:SCOPE_DEV");
    out.line("global_load_dwordx4 v[74:77], v57, s[36:37] scope:SCOPE_DEV");
    out.line("global_load_dwordx4 v[78:81], v57, s[36:37] offset:16 scope:SCOPE_DEV");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_sub_f32 v62, v54, v61");
    out.line("v_exp_f32 v62, v62");
    out.line("s_nop 1");
    out.line("v_fmac_f32 v63, v62, v55");
    for index in 0..4 {
        out.line(&format!("v_fmac_f32 v{}, v62, v{}", 64 + index, 74 + index));
    }
    for index in 0..4 {
        out.line(&format!("v_fmac_f32 v{}, v62, v{}", 68 + index, 78 + index));
    }
    out.line("v_add_u32 v56, s55, v56");
    out.line("v_add_u32 v57, s59, v57");
    out.line("s_add_u32 s57, s57, 1");
    out.line("s_cmp_lt_u32 s57, s42");
    out.line("s_cbranch_scc1 .Lslicefold");
    out.comment(
        "the counter goes back to zero for the next step: every other slice of this head has",
    );
    out.comment("already passed it, so there is nobody left to race with");
    out.line("v_mov_b32 v53, 0");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v1");
    out.line("s_mov_b32 s52, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("global_store_dword v52, v53, s[40:41] scope:SCOPE_DEV");
    out.line("s_mov_b32 exec_lo, s52");
    out.line("s_wait_storecnt 0x0");
    out.line("s_mov_b32 exec_lo, s35");
    out.line("s_branch .Lwhole");
    out.label(".Lslicedone");
    out.line("s_mov_b32 exec_lo, s35");
    out.line("s_endpgm");
    out.label(".Lwhole");
    if grid {
        grid_record(out);
        return;
    }
    out.line("v_rcp_f32 v63, v63");
    out.line("s_nop 1");
    for index in 0..8 {
        out.line(&format!("v_mul_f32 v{0}, v63, v{0}", 64 + index));
    }
    out.line("v_cmp_eq_u32 vcc_lo, 0, v2");
    out.line("s_and_saveexec_b32 s32, vcc_lo");
    out.line("v_lshlrev_b32 v82, 3, v1");
    out.line("v_add_u32 v82, s20, v82");
    out.line("v_lshlrev_b32 v82, 2, v82");
    out.comment("Carrying the gate and the conversion here was written and measured wrong and is");
    out.comment("not kept: the answer moved between runs, which is a race this pass does not");
    out.comment("explain, and the two dispatches it would have saved are worth about a tenth of a");
    out.comment("token a second.");
    out.line("global_store_dwordx4 v82, v[64:67], s[4:5]");
    out.line("global_store_dwordx4 v82, v[68:71], s[4:5] offset:16");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_mov_b32 exec_lo, s32");
    out.line("s_endpgm");
}
