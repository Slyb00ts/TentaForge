// =============================================================================
// File: sampling.rs
// Description: The nucleus sampler a decode step ends with, as one gfx1201 program dispatched once per pass: the temperature and the peak, the total, one pass per distinct value the nucleus walk visits, and the draw. Every pass is a reduction over the row and nothing is sorted anywhere.
// Example: kernel-forge nucleus-sampling backends/amd/asm/nucleus_sampling_gfx1201_v1.s
// =============================================================================

use crate::asm::{LOG2E, Source};

/// Threads of a workgroup. Eight waves, which is what the slot table is indexed by.
pub const THREADS: usize = 256;
/// Waves of a workgroup.
pub const WAVES: usize = THREADS / 32;
/// Workgroups this kernel is dispatched with, one per compute unit of the board.
///
/// **This is the whole reason the sampler is worth moving.**
/// `evidence/TF-P02-034/sampling-on-the-card.md` §1.3 measured one pass over the
/// `qwen38-27b-Q4_K_M` row at `42.44 us` from one workgroup and at the byte floor from a hundred
/// and twenty-two, because a workgroup lives on one compute unit and there are sixty-four.
pub const WORKGROUPS: usize = 64;
/// Reduction slots the row is cut into: one per wave of every workgroup.
///
/// **The slot is the ordering unit and not only the reduction unit.** Slot `s` owns a *contiguous*
/// run of the row and comes before slot `s + 1` in token order, which is what lets the draw find
/// the `m`-th token holding a value without a prefix sum over the vocabulary.
pub const SLOTS: usize = WORKGROUPS * WAVES;
/// Elements a workgroup's run is rounded up to.
///
/// Every row loop takes four elements a thread a pass, so a wave covers `4 * 32` and a workgroup
/// covers that eight times. A run that is not a whole number of these would leave the last pass
/// half-masked, and the padding the first pass writes is what removes the mask instead.
pub const GRANULE: usize = 4 * 32 * WAVES;

/// Chunks of thirty-two slots, which is how the draw walks the slot table.
const SLOT_CHUNKS: usize = SLOTS / 32;

/// Distinct logit values the walk may visit, which is how many rows the group tables hold.
///
/// A row a trained model produces needs one or two — `groups_the_nucleus_needs` measured `1` at
/// `bielik-11b-Q4_K_M` and `2` at `qwen38-27b-Q4_K_M` for `t = 0.7, p = 0.9`. The bound is a
/// refusal and not a rounding: a row needing more is answered `TooWide` and the host's own path
/// takes it.
pub const MAX_WALK: usize = 8;

/// Byte offsets inside the scratch block every pass reads and writes.
pub const PEAK_PARTIALS: usize = 0;
pub const REJECT_PARTIALS: usize = PEAK_PARTIALS + SLOTS * 4;
pub const TOTAL_PARTIALS: usize = REJECT_PARTIALS + SLOTS * 4;
pub const WALK_VALUE_PARTIALS: usize = TOTAL_PARTIALS + SLOTS * 8;
pub const WALK_COUNT_PARTIALS: usize = WALK_VALUE_PARTIALS + MAX_WALK * SLOTS * 4;
pub const STATE_BYTES: usize = WALK_COUNT_PARTIALS + MAX_WALK * SLOTS * 4;

/// What the passes are called in the argument block.
pub const PHASE_SCALE: u32 = 0;
pub const PHASE_TOTAL: u32 = 1;
pub const PHASE_WALK: u32 = 2;
pub const PHASE_RESOLVE: u32 = 3;

/// The answer's kinds, written into the third word of the sixteen bytes the host reads back.
pub const STATUS_DRAWN: u32 = 0;
pub const STATUS_TOO_WIDE: u32 = 1;
pub const STATUS_NO_CANDIDATE: u32 = 2;
pub const STATUS_NOT_A_NUMBER: u32 = 3;

/// `+inf` as bits, which is what a padded element of the scaled row holds.
const POSITIVE_INFINITY: &str = "0x7f800000";
/// `-inf` as bits, which every value reduction starts from.
const NEGATIVE_INFINITY: &str = "0xff800000";

/// `SplitMix64`'s increment, `2^64 / phi` rounded odd — `tenta_rng::GOLDEN_GAMMA`.
const GOLDEN_GAMMA_LOW: u32 = 0x7f4a_7c15;
const GOLDEN_GAMMA_HIGH: u32 = 0x9e37_79b9;
/// The two multipliers of the finalizer — `tenta_rng`'s two finalizer multipliers.
const FIRST_MULTIPLIER_LOW: u32 = 0x1ce4_e5b9;
const FIRST_MULTIPLIER_HIGH: u32 = 0xbf58_476d;
const SECOND_MULTIPLIER_LOW: u32 = 0x1331_11eb;
const SECOND_MULTIPLIER_HIGH: u32 = 0x94d0_49bb;

/// The lane permutations of a full butterfly over the thirty-two lanes of a wave.
///
/// **Every lane is valid at every step**, which is why this ladder is used and a `row_shr` scan is
/// not: `row_shr` leaves the first lanes of a row without a partner, and the identity a maximum
/// needs there is `-inf` while the identity `bound_ctrl` supplies is zero — which would put the
/// peak of a wholly negative row at zero. The ladder is `f32_argmax`'s, and after it every lane
/// holds the whole wave's answer, so nothing is read back out of a named lane.
const BUTTERFLY: [&str; 4] = [
    "quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf",
    "quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf",
    "row_half_mirror row_mask:0xf bank_mask:0xf",
    "row_mirror row_mask:0xf bank_mask:0xf",
];

/// An exact IEEE single-precision quotient.
///
/// The twelve-instruction idiom `rms_q8_fused_gfx1201_v7.s` carries, written here as a function
/// because the temperature divides every logit of the row: `v_rcp_f32` alone is a one-ulp
/// approximation and `Logits::divide_in` divides.
pub(super) fn divide_f32(
    out: &mut Source,
    result: u32,
    numerator: u32,
    denominator: u32,
    scratch: [u32; 5],
) {
    let [t0, t1, t2, t3, t4] = scratch;
    out.line(&format!(
        "v_div_scale_f32 v{t0}, null, v{denominator}, v{denominator}, v{numerator}"
    ));
    out.line(&format!("v_rcp_f32 v{t1}, v{t0}"));
    out.line(&format!("v_xor_b32 v{t0}, 0x80000000, v{t0}"));
    out.line(&format!("v_fma_f32 v{t2}, v{t0}, v{t1}, 1.0"));
    out.line(&format!("v_fmac_f32 v{t1}, v{t2}, v{t1}"));
    out.line(&format!(
        "v_div_scale_f32 v{t2}, vcc_lo, v{numerator}, v{denominator}, v{numerator}"
    ));
    out.line(&format!("v_mul_f32 v{t3}, v{t2}, v{t1}"));
    out.line(&format!("v_fma_f32 v{t4}, v{t0}, v{t3}, v{t2}"));
    out.line(&format!("v_fmac_f32 v{t3}, v{t4}, v{t1}"));
    out.line(&format!("v_fmac_f32 v{t2}, v{t0}, v{t3}"));
    out.line(&format!("v_div_fmas_f32 v{t0}, v{t2}, v{t1}, v{t3}"));
    out.line(&format!(
        "v_div_fixup_f32 v{result}, v{t0}, v{denominator}, v{numerator}"
    ));
}

/// An exact IEEE double-precision quotient, into `v[result:result+1]`.
///
/// The same shape as [`divide_f32`] with one more Newton step, because `v_rcp_f64` answers about
/// twenty-nine bits and a double has fifty-three. **The reference divides in `f64`, and a
/// reciprocal multiplied is a different number**: the nucleus boundary is decided by the last bits
/// of a running total, so the quotient is computed and not approximated. Scratch is `v[16:27]`,
/// which no caller holds anything in across a division.
fn divide_f64(out: &mut Source, result: u32, numerator: u32, denominator: u32) {
    let pair = |base: u32| format!("v[{base}:{}]", base + 1);
    let (num, den) = (pair(numerator), pair(denominator));
    out.line(&format!(
        "v_div_scale_f64 v[16:17], null, {den}, {den}, {num}"
    ));
    out.line("v_rcp_f64 v[18:19], v[16:17]");
    out.line("s_nop 3");
    out.line("v_fma_f64 v[20:21], -v[16:17], v[18:19], 1.0");
    out.line("v_fma_f64 v[18:19], v[18:19], v[20:21], v[18:19]");
    out.line("v_fma_f64 v[20:21], -v[16:17], v[18:19], 1.0");
    out.line("v_fma_f64 v[18:19], v[18:19], v[20:21], v[18:19]");
    out.line(&format!(
        "v_div_scale_f64 v[22:23], vcc_lo, {num}, {den}, {num}"
    ));
    out.line("v_mul_f64 v[24:25], v[22:23], v[18:19]");
    out.line("v_fma_f64 v[26:27], -v[16:17], v[24:25], v[22:23]");
    out.line("v_fma_f64 v[24:25], v[26:27], v[18:19], v[24:25]");
    out.line("v_fma_f64 v[26:27], -v[16:17], v[24:25], v[22:23]");
    out.line("v_div_fmas_f64 v[26:27], v[26:27], v[18:19], v[24:25]");
    out.line(&format!(
        "v_div_fixup_f64 {}, v[26:27], {den}, {num}",
        pair(result)
    ));
}

/// `exp(value - peak)` under the arithmetic the card has, in one place.
///
/// The card has `v_exp_f32` — a single-precision `exp2` — and no double-precision transcendental,
/// so the prescale by `log2(e)` and the rounding to `f32` happen here exactly where
/// `Arithmetic::DeviceSingle` in `backends/amd/src/kernels/sampling.rs` models them. **The two are
/// still not the same number** — a hardware `exp2` and the host's `exp2f` differ in their last
/// bits — and that difference is measured rather than assumed away.
fn exponential(out: &mut Source, result: u32, value: u32, peak: u32, scratch: u32) {
    out.line(&format!("v_sub_f32 v{scratch}, v{value}, v{peak}"));
    out.line(&format!("v_mul_f32 v{scratch}, {LOG2E}, v{scratch}"));
    out.line(&format!("v_exp_f32 v{result}, v{scratch}"));
    out.line("s_nop 1");
}

/// One step of a butterfly, for the reductions whose combination is a single instruction.
fn fold_simple(out: &mut Source, opcode: &str, value: u32, partner: u32) {
    for step in BUTTERFLY {
        out.line(&format!("v_mov_b32 v{partner}, v{value} {step}"));
        out.line(&format!("{opcode} v{value}, v{value}, v{partner}"));
    }
    out.line(&format!("v_permlanex16_b32 v{partner}, v{value}, 0, 0"));
    out.line(&format!("{opcode} v{value}, v{value}, v{partner}"));
}

/// A butterfly double-precision sum over the lanes of a wave.
///
/// The permutation moves the halves separately because `v_add_f64` takes no lane modifier.
fn fold_add_f64(out: &mut Source, value: u32, partner: u32) {
    let (vh, ph) = (value + 1, partner + 1);
    for step in BUTTERFLY {
        out.line(&format!("v_mov_b32 v{partner}, v{value} {step}"));
        out.line(&format!("v_mov_b32 v{ph}, v{vh} {step}"));
        out.line(&format!(
            "v_add_f64 v[{value}:{vh}], v[{value}:{vh}], v[{partner}:{ph}]"
        ));
    }
    out.line(&format!("v_permlanex16_b32 v{partner}, v{value}, 0, 0"));
    out.line(&format!("v_permlanex16_b32 v{ph}, v{vh}, 0, 0"));
    out.line(&format!(
        "v_add_f64 v[{value}:{vh}], v[{value}:{vh}], v[{partner}:{ph}]"
    ));
}

/// Combines two `(value, count)` pairs under the rule the reference walks by: the larger value
/// wins, and equal values add their counts.
///
/// **Associative and commutative, which is what makes the reduction legal.** The reference finds
/// the largest logit strictly below a threshold and counts how many tokens hold it; that is this
/// rule applied in token order, and this rule applied in any order gives the same pair.
fn combine_group(out: &mut Source, value: u32, count: u32, other_value: u32, other_count: u32) {
    out.line(&format!("v_cmp_lt_f32 vcc_lo, v{value}, v{other_value}"));
    out.line("s_mov_b32 s30, vcc_lo");
    out.line(&format!("v_cmp_eq_f32 vcc_lo, v{value}, v{other_value}"));
    out.line("s_mov_b32 s31, vcc_lo");
    out.line(&format!("v_add_u32 v2, v{count}, v{other_count}"));
    out.line(&format!("v_cndmask_b32_e64 v{count}, v{count}, v2, s31"));
    out.line(&format!(
        "v_cndmask_b32_e64 v{count}, v{count}, v{other_count}, s30"
    ));
    out.line(&format!(
        "v_cndmask_b32_e64 v{value}, v{value}, v{other_value}, s30"
    ));
}

/// A butterfly of [`combine_group`] over the lanes of a wave.
fn fold_group(out: &mut Source, value: u32, count: u32, partner_value: u32, partner_count: u32) {
    for step in BUTTERFLY {
        out.line(&format!("v_mov_b32 v{partner_value}, v{value} {step}"));
        out.line(&format!("v_mov_b32 v{partner_count}, v{count} {step}"));
        combine_group(out, value, count, partner_value, partner_count);
    }
    out.line(&format!(
        "v_permlanex16_b32 v{partner_value}, v{value}, 0, 0"
    ));
    out.line(&format!(
        "v_permlanex16_b32 v{partner_count}, v{count}, 0, 0"
    ));
    combine_group(out, value, count, partner_value, partner_count);
}

/// Reads the five hundred and twelve single-precision partials at `base`, folds them sixteen a
/// lane, then folds the lanes, so every lane of every wave of every workgroup holds the same
/// number.
///
/// **Redundant on purpose, and it is what removes the barrier.** Nothing is published between
/// passes but the partials; the fold that turns them into a scalar is repeated by whoever needs it
/// rather than done once and waited on, so no workgroup ever waits for another one.
fn gather_f32(out: &mut Source, result: u32, base: usize, opcode: &str) {
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line(&format!("v_add_u32 v2, {base}, v2"));
    for batch in 0..SLOT_CHUNKS / 4 {
        for lane in 0..4u32 {
            out.line(&format!(
                "global_load_dword v{}, v2, s[8:9] offset:{}",
                56 + lane,
                (batch * 4 + lane as usize) * 128
            ));
        }
        out.line("s_waitcnt vmcnt(0)");
        for lane in 0..4u32 {
            if batch == 0 && lane == 0 {
                out.line(&format!("v_mov_b32 v{result}, v56"));
            } else {
                out.line(&format!("{opcode} v{result}, v{result}, v{}", 56 + lane));
            }
        }
    }
    fold_simple(out, opcode, result, 34);
}

/// The same for the double-precision totals, into `v[38:39]`.
fn gather_total(out: &mut Source) {
    out.line("v_lshlrev_b32 v2, 3, v1");
    out.line(&format!("v_add_u32 v2, {TOTAL_PARTIALS}, v2"));
    out.line("v_mov_b32 v38, 0");
    out.line("v_mov_b32 v39, 0");
    for batch in 0..SLOT_CHUNKS / 4 {
        for lane in 0..4u32 {
            out.line(&format!(
                "global_load_dwordx2 v[{}:{}], v2, s[8:9] offset:{}",
                56 + lane * 2,
                57 + lane * 2,
                (batch * 4 + lane as usize) * 256
            ));
        }
        out.line("s_waitcnt vmcnt(0)");
        for lane in 0..4u32 {
            out.line(&format!(
                "v_add_f64 v[38:39], v[38:39], v[{}:{}]",
                56 + lane * 2,
                57 + lane * 2
            ));
        }
    }
    fold_add_f64(out, 38, 34);
}

/// Folds walk pass `s29`'s partials into `(v46, v47)`, the group's value and how many tokens hold
/// it. `s36` and `s37` are left holding the two tables' bases for that pass.
fn fold_walk_pass(out: &mut Source) {
    out.line("s_lshl_b32 s35, s29, 11");
    out.line(&format!("s_add_u32 s36, s35, {WALK_VALUE_PARTIALS}"));
    out.line(&format!("s_add_u32 s37, s35, {WALK_COUNT_PARTIALS}"));
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("v_add_u32 v3, s36, v2");
    out.line("v_add_u32 v4, s37, v2");
    out.line(&format!("v_mov_b32 v46, {NEGATIVE_INFINITY}"));
    out.line("v_mov_b32 v47, 0");
    // **Four chunks are in flight before any of them is waited on.** One wait per chunk made this
    // fold a chain of sixteen memory round trips, and the fold runs once per group per pass: it
    // measured `273 us` for a walk of eight where the same code batched measures a fraction of it.
    for batch in 0..SLOT_CHUNKS / 4 {
        for lane in 0..4u32 {
            let chunk = batch * 4 + lane as usize;
            out.line(&format!(
                "global_load_dword v{}, v3, s[8:9] offset:{}",
                56 + lane,
                chunk * 128
            ));
            out.line(&format!(
                "global_load_dword v{}, v4, s[8:9] offset:{}",
                60 + lane,
                chunk * 128
            ));
        }
        out.line("s_waitcnt vmcnt(0)");
        for lane in 0..4u32 {
            combine_group(out, 46, 47, 56 + lane, 60 + lane);
        }
    }
    fold_group(out, 46, 47, 56, 57);
}

/// The one program, and the passes it answers as.
pub fn write() -> String {
    let mut out = Source::new(
        "nucleus_sampling_gfx1201_v1.s",
        "gfx1201 nucleus sampler over a row of logits: one program dispatched once for the temperature and the peak, once for the total, once per distinct value the nucleus walk visits, and once for the draw. Sixty-four workgroups, five hundred and twelve reduction slots in token order, and no sort anywhere.",
    );

    out.comment("The argument block, one word per number the host hands the card.");
    out.comment("s[4:5] logits  s[6:7] the scaled row  s[8:9] scratch  s[10:11] the answer");
    out.comment("s12 vocabulary  s13 elements a workgroup owns  s14 pass  s15 walk | limit<<16");
    out.comment("s16 temperature  s17 whether the mass narrows  s[18:19] the mass");
    out.comment("s[20:21] the seed  s[22:23] the position");
    out.line("s_load_dwordx16 s[4:19], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[20:23], s[0:1], 0x40");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_and_b32 v1, 31, v0");
    out.comment("this wave's slot, and the contiguous run of the row it owns");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_readfirstlane_b32 s33, v2");
    out.line(&format!(
        "s_lshl_b32 s40, ttmp9, {}",
        WAVES.trailing_zeros()
    ));
    out.line("s_add_u32 s40, s40, s33");
    out.line(&format!("s_lshr_b32 s41, s13, {}", WAVES.trailing_zeros()));
    out.line("s_mul_i32 s26, ttmp9, s13");
    out.line("s_mul_i32 s34, s33, s41");
    out.line("s_add_u32 s26, s26, s34");
    out.line("s_lshr_b32 s25, s41, 5");
    out.line("s_add_u32 s24, s12, -1");
    out.line("s_bfe_u32 s42, s15, 0x100000");
    out.line("s_bfe_u32 s43, s15, 0x100010");

    out.line("s_cmp_eq_u32 s14, 0");
    out.line("s_cbranch_scc1 .Lscale");
    out.line("s_cmp_eq_u32 s14, 1");
    out.line("s_cbranch_scc1 .Ltotal");
    out.line("s_cmp_eq_u32 s14, 2");
    out.line("s_cbranch_scc1 .Lwalk");
    out.line("s_branch .Lresolve");

    scale_pass(&mut out);
    total_pass(&mut out);
    walk_pass(&mut out);
    resolve_pass(&mut out);

    out.label(".Ldone");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// The temperature, the peak, and the padding that makes every later pass unmasked.
///
/// **Why the tail is written rather than masked.** The row is cut into `SLOTS` equal runs, so the
/// last of them reaches past the vocabulary. Every element past it is written as `+inf`, which is a
/// value no later pass can mistake for a candidate: the walk asks for values *strictly below* a
/// threshold that starts at `+inf`, and the total asks the class of what it read. A logit the
/// temperature really turns into `+inf` is a refusal — `NotANumber`, the one `Logits::divide_in`
/// gives — so the sentinel is unambiguous.
fn scale_pass(out: &mut Source) {
    out.label(".Lscale");
    out.line(&format!("v_mov_b32 v36, {NEGATIVE_INFINITY}"));
    out.line("v_mov_b32 v37, 0");
    out.line("v_add_u32 v3, s26, v1");
    out.line("s_mov_b32 s27, 0");
    out.line("v_mov_b32 v55, s16");

    out.label(".Lscale_row");
    for unrolled in 0..4u32 {
        out.line(&format!(
            "v_add_u32 v{}, {}, v3",
            8 + unrolled,
            unrolled * 32
        ));
        out.line(&format!(
            "v_min_u32 v{}, s24, v{}",
            12 + unrolled,
            8 + unrolled
        ));
        out.line(&format!(
            "v_lshlrev_b32 v{}, 2, v{}",
            12 + unrolled,
            12 + unrolled
        ));
        out.line(&format!(
            "global_load_dword v{}, v{}, s[4:5]",
            60 + unrolled,
            12 + unrolled
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    for unrolled in 0..4u32 {
        let index = 8 + unrolled;
        let raw = 60 + unrolled;
        divide_f32(out, 4, raw, 55, [16, 17, 18, 19, 20]);
        out.comment("in range, and what the division turned the logit into");
        out.line(&format!("v_cmp_lt_u32 vcc_lo, v{index}, s12"));
        out.line("s_mov_b32 s30, vcc_lo");
        out.line("v_cmp_class_f32 vcc_lo, v4, 0x203");
        out.line("s_and_b32 s31, vcc_lo, s30");
        out.line("v_mov_b32 v5, 1");
        out.line("v_cndmask_b32_e64 v5, 0, v5, s31");
        out.line("v_or_b32 v37, v37, v5");
        out.line(&format!("v_mov_b32 v6, {POSITIVE_INFINITY}"));
        out.line("v_cndmask_b32_e64 v7, v6, v4, s30");
        out.line(&format!("v_mov_b32 v6, {NEGATIVE_INFINITY}"));
        out.line("v_cndmask_b32_e64 v6, v6, v4, s30");
        out.line("v_max_f32 v36, v36, v6");
        out.line(&format!("v_lshlrev_b32 v5, 2, v{index}"));
        out.line("global_store_dword v5, v7, s[6:7]");
    }
    out.line("v_add_u32 v3, 128, v3");
    out.line("s_add_u32 s27, s27, 4");
    out.line("s_cmp_lt_u32 s27, s25");
    out.line("s_cbranch_scc1 .Lscale_row");

    fold_simple(out, "v_max_f32", 36, 34);
    fold_simple(out, "v_or_b32", 37, 34);
    out.comment("one lane of the wave publishes the slot the wave owns");
    out.line("s_lshl_b32 s30, s40, 2");
    out.line("v_mov_b32 v2, s30");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v1");
    out.line("s_and_saveexec_b32 s32, vcc_lo");
    out.line(&format!(
        "global_store_dword v2, v36, s[8:9] offset:{PEAK_PARTIALS}"
    ));
    out.line(&format!(
        "global_store_dword v2, v37, s[8:9] offset:{REJECT_PARTIALS}"
    ));
    out.line("s_mov_b32 exec_lo, s32");
    out.line("s_branch .Ldone");
}

/// One exponential per logit, accumulated in double precision.
///
/// **This is the pass the whole exercise exists to move.** `step19-sampling-cost.md` puts
/// `1 719 us` of the host's `2 574 us` in this one loop, taken one logit at a time on a processor
/// while the row is already on the card.
fn total_pass(out: &mut Source) {
    out.label(".Ltotal");
    gather_f32(out, 36, PEAK_PARTIALS, "v_max_f32");

    out.line("v_mov_b32 v28, 0");
    out.line("v_mov_b32 v29, 0");
    out.line("v_add_u32 v3, s26, v1");
    out.line("s_mov_b32 s27, 0");

    out.label(".Ltotal_row");
    for unrolled in 0..4u32 {
        out.line(&format!(
            "v_add_u32 v{}, {}, v3",
            8 + unrolled,
            unrolled * 32
        ));
        out.line(&format!(
            "v_lshlrev_b32 v{}, 2, v{}",
            12 + unrolled,
            8 + unrolled
        ));
        out.line(&format!(
            "global_load_dword v{}, v{}, s[6:7]",
            60 + unrolled,
            12 + unrolled
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    for unrolled in 0..4u32 {
        let held = 60 + unrolled;
        exponential(out, 4, held, 36, 5);
        out.comment("a padded element is the one value an admitted row's logits cannot be");
        out.line(&format!("v_cmp_class_f32 vcc_lo, v{held}, 0x200"));
        out.line("v_cndmask_b32_e64 v4, v4, 0, vcc_lo");
        out.line("v_cvt_f64_f32 v[30:31], v4");
        out.line("v_add_f64 v[28:29], v[28:29], v[30:31]");
    }
    out.line("v_add_u32 v3, 128, v3");
    out.line("s_add_u32 s27, s27, 4");
    out.line("s_cmp_lt_u32 s27, s25");
    out.line("s_cbranch_scc1 .Ltotal_row");

    fold_add_f64(out, 28, 34);
    out.line("s_lshl_b32 s30, s40, 3");
    out.line("v_mov_b32 v2, s30");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v1");
    out.line("s_and_saveexec_b32 s32, vcc_lo");
    out.line(&format!(
        "global_store_dwordx2 v2, v[28:29], s[8:9] offset:{TOTAL_PARTIALS}"
    ));
    out.line("s_mov_b32 exec_lo, s32");
    out.line("s_branch .Ldone");
}

/// The chain of groups the walk has already settled, derived from the partial tables rather than
/// carried between dispatches.
///
/// **Every workgroup derives it and they all derive the same thing**, because a fold of the same
/// five hundred and twelve numbers in the same order is the same number. That is what removes the
/// only reason a pass would have to wait on another workgroup: the packet in front of the dispatch
/// is the barrier, and this tree's one cross-workgroup idiom — the slice that finds itself last
/// folds them — is not needed because nothing is folded across workgroups at all.
///
/// On exit `v42` is the threshold the next pass looks below, `v[40:41]` the running total, `v43`
/// the candidates admitted, `v44` the groups pushed, `v45` whether the mass closed the nucleus and
/// `v49` whether the row ran out first. With `nucleus` it also leaves `v[50:51]`, the sum the draw
/// renormalizes over.
fn derive_chain(out: &mut Source, label: &str, nucleus: bool) {
    out.line(&format!("v_mov_b32 v42, {POSITIVE_INFINITY}"));
    out.line("v_mov_b32 v40, 0");
    out.line("v_mov_b32 v41, 0");
    out.line("v_mov_b32 v43, 0");
    out.line("v_mov_b32 v44, 0");
    out.line("v_mov_b32 v45, 0");
    out.line("v_mov_b32 v49, 0");
    if nucleus {
        out.line("v_mov_b32 v50, 0");
        out.line("v_mov_b32 v51, 0");
    }
    out.line("s_mov_b32 s29, 0");
    out.line("s_cmp_ge_u32 s29, s28");
    out.line(&format!("s_cbranch_scc1 {label}_end"));

    out.label(&format!("{label}_step"));
    fold_walk_pass(out);

    out.comment("a pass that found nothing is the row running out, which the host answers by");
    out.comment("keeping every token that carries any probability");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v47");
    out.line(&format!("s_cbranch_vccz {label}_alive"));
    out.line("v_mov_b32 v49, 1");
    out.line(&format!("s_branch {label}_end"));
    out.label(&format!("{label}_alive"));

    out.comment("one exponential, shared by every member of the group");
    exponential(out, 64, 46, 36, 5);
    out.line("v_cvt_f64_f32 v[30:31], v64");
    divide_f64(out, 32, 30, 38);

    out.comment(
        "the mass admits members one at a time, because a running total that adds the same",
    );
    out.comment("number twice is not the running total that adds twice that number once");
    out.line("v_mov_b32 v48, v47");
    out.line("s_cmp_eq_u32 s17, 0");
    out.line(&format!("s_cbranch_scc1 {label}_whole"));
    out.line("v_mov_b32 v48, 0");
    out.label(&format!("{label}_admit"));
    out.line("v_add_f64 v[40:41], v[40:41], v[32:33]");
    out.line("v_add_u32 v48, 1, v48");
    out.line("v_cmp_ge_f64 vcc_lo, v[40:41], s[18:19]");
    out.line(&format!("s_cbranch_vccnz {label}_whole"));
    out.line("v_cmp_lt_u32 vcc_lo, v48, v47");
    out.line(&format!("s_cbranch_vccnz {label}_admit"));
    out.label(&format!("{label}_whole"));

    if nucleus {
        out.comment("the nucleus renormalizes over exactly the members it admitted, one addition");
        out.comment("each, which is what the host's own renormalization does");
        out.line("v_cvt_f64_f32 v[60:61], v64");
        out.line("v_mov_b32 v58, 0");
        out.label(&format!("{label}_nucleus"));
        out.line("v_cmp_lt_u32 vcc_lo, v58, v48");
        out.line(&format!("s_cbranch_vccz {label}_nucleus_end"));
        out.line("v_add_f64 v[50:51], v[50:51], v[60:61]");
        out.line("v_add_u32 v58, 1, v58");
        out.line(&format!("s_branch {label}_nucleus"));
        out.label(&format!("{label}_nucleus_end"));
    }

    out.line("v_add_u32 v43, v43, v48");
    out.line("v_mov_b32 v42, v46");
    out.line("s_add_u32 s29, s29, 1");
    out.line("v_mov_b32 v44, s29");
    out.comment("the mass reached: the nucleus is closed and no further pass may widen it");
    out.line("s_cmp_eq_u32 s17, 0");
    out.line(&format!("s_cbranch_scc1 {label}_next"));
    out.line("v_cmp_ge_f64 vcc_lo, v[40:41], s[18:19]");
    out.line(&format!("s_cbranch_vccz {label}_next"));
    out.line("v_mov_b32 v45, 1");
    out.line(&format!("s_branch {label}_end"));
    out.label(&format!("{label}_next"));
    out.line("s_cmp_lt_u32 s29, s28");
    out.line(&format!("s_cbranch_scc1 {label}_step"));
    out.label(&format!("{label}_end"));
}

/// One pass of the descending walk: the largest value strictly below the last one, and how many
/// tokens hold it.
fn walk_pass(out: &mut Source) {
    out.label(".Lwalk");
    gather_f32(out, 36, PEAK_PARTIALS, "v_max_f32");
    gather_total(out);
    out.line("s_mov_b32 s28, s42");
    derive_chain(out, ".Lwalkchain", false);

    out.comment("a walk already answered publishes an empty group rather than another one");
    out.line(&format!("v_mov_b32 v46, {NEGATIVE_INFINITY}"));
    out.line("v_mov_b32 v47, 0");
    out.line("v_or_b32 v2, v45, v49");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v2");
    out.line("s_cbranch_vccz .Lwalk_publish");

    out.line("v_add_u32 v3, s26, v1");
    out.line("s_mov_b32 s27, 0");
    out.label(".Lwalk_row");
    for unrolled in 0..4u32 {
        out.line(&format!(
            "v_add_u32 v{}, {}, v3",
            8 + unrolled,
            unrolled * 32
        ));
        out.line(&format!(
            "v_lshlrev_b32 v{}, 2, v{}",
            12 + unrolled,
            8 + unrolled
        ));
        out.line(&format!(
            "global_load_dword v{}, v{}, s[6:7]",
            60 + unrolled,
            12 + unrolled
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    for unrolled in 0..4u32 {
        let held = 60 + unrolled;
        out.line(&format!("v_cmp_lt_f32 vcc_lo, v{held}, v42"));
        out.line("s_mov_b32 s30, vcc_lo");
        out.line(&format!("v_cmp_lt_f32 vcc_lo, v46, v{held}"));
        out.line("s_and_b32 s31, s30, vcc_lo");
        out.line(&format!("v_cmp_eq_f32 vcc_lo, v46, v{held}"));
        out.line("s_and_b32 s32, s30, vcc_lo");
        out.line("v_add_u32 v2, 1, v47");
        out.line("v_cndmask_b32_e64 v47, v47, v2, s32");
        out.line("v_mov_b32 v2, 1");
        out.line("v_cndmask_b32_e64 v47, v47, v2, s31");
        out.line(&format!("v_cndmask_b32_e64 v46, v46, v{held}, s31"));
    }
    out.line("v_add_u32 v3, 128, v3");
    out.line("s_add_u32 s27, s27, 4");
    out.line("s_cmp_lt_u32 s27, s25");
    out.line("s_cbranch_scc1 .Lwalk_row");
    fold_group(out, 46, 47, 56, 57);

    out.label(".Lwalk_publish");
    out.line("s_lshl_b32 s35, s42, 11");
    out.line(&format!("s_add_u32 s36, s35, {WALK_VALUE_PARTIALS}"));
    out.line(&format!("s_add_u32 s37, s35, {WALK_COUNT_PARTIALS}"));
    out.line("s_lshl_b32 s30, s40, 2");
    out.line("s_add_u32 s36, s36, s30");
    out.line("s_add_u32 s37, s37, s30");
    out.line("v_mov_b32 v2, s36");
    out.line("v_mov_b32 v3, s37");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v1");
    out.line("s_and_saveexec_b32 s32, vcc_lo");
    out.line("global_store_dword v2, v46, s[8:9]");
    out.line("global_store_dword v3, v47, s[8:9]");
    out.line("s_mov_b32 exec_lo, s32");
    out.line("s_branch .Ldone");
}

/// The last pass: the status, the candidate count, the draw, and the token it landed on.
fn resolve_pass(out: &mut Source) {
    out.label(".Lresolve");
    out.line("v_mov_b32 v43, 0");
    out.line("v_mov_b32 v44, 0");
    gather_f32(out, 36, PEAK_PARTIALS, "v_max_f32");
    gather_f32(out, 37, REJECT_PARTIALS, "v_or_b32");
    gather_total(out);

    out.comment("the refusals, in the order the reference takes them");
    out.line(&format!("v_mov_b32 v6, {STATUS_NOT_A_NUMBER}"));
    out.line("v_cmp_eq_u32 vcc_lo, 0, v37");
    out.line("s_cbranch_vccz .Lresolve_status");
    out.line(&format!("v_mov_b32 v6, {STATUS_NO_CANDIDATE}"));
    out.line("s_cmp_eq_u32 s12, 0");
    out.line("s_cbranch_scc1 .Lresolve_status");
    out.line(&format!("v_mov_b32 v2, {NEGATIVE_INFINITY}"));
    out.line("v_cmp_eq_f32 vcc_lo, v36, v2");
    out.line("s_cbranch_vccnz .Lresolve_status");
    out.line("v_mov_b32 v30, 0");
    out.line("v_mov_b32 v31, 0");
    out.line("v_cmp_le_f64 vcc_lo, v[38:39], v[30:31]");
    out.line("s_cbranch_vccnz .Lresolve_status");
    out.line("v_cmp_neq_f64 vcc_lo, v[38:39], v[38:39]");
    out.line("s_cbranch_vccnz .Lresolve_status");

    out.line("s_mov_b32 s28, s43");
    derive_chain(out, ".Lresolvechain", true);

    out.comment("wider than the walk it was given: a refusal, and not a token");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v45");
    out.line("s_cbranch_vccz .Lresolve_admitted");
    out.line("v_mov_b32 v2, s43");
    out.line("v_cmp_lt_u32 vcc_lo, v44, v2");
    out.line("s_cbranch_vccnz .Lresolve_admitted");
    out.line(&format!("v_mov_b32 v6, {STATUS_TOO_WIDE}"));
    out.line("s_branch .Lresolve_status");

    out.label(".Lresolve_admitted");
    out.line(&format!("v_mov_b32 v6, {STATUS_NO_CANDIDATE}"));
    out.line("v_cmp_eq_u32 vcc_lo, 0, v43");
    out.line("s_cbranch_vccnz .Lresolve_status");
    out.line("v_mov_b32 v30, 0");
    out.line("v_mov_b32 v31, 0");
    out.line("v_cmp_le_f64 vcc_lo, v[50:51], v[30:31]");
    out.line("s_cbranch_vccnz .Lresolve_status");
    out.line("v_cmp_neq_f64 vcc_lo, v[50:51], v[50:51]");
    out.line("s_cbranch_vccnz .Lresolve_status");
    out.line(&format!("v_mov_b32 v6, {STATUS_DRAWN}"));

    out.label(".Lresolve_status");
    out.comment("the candidate count the host compares against is the whole vocabulary when the");
    out.comment("mass narrows nothing, which is the rule `OrderedSampling::for_request` installs");
    out.line("v_mov_b32 v7, v43");
    out.line("s_cmp_lg_u32 s17, 0");
    out.line("s_cbranch_scc1 .Lresolve_write");
    out.line("v_mov_b32 v7, s12");
    out.label(".Lresolve_write");
    out.line("s_cmp_lg_u32 ttmp9, 0");
    out.line("s_cbranch_scc1 .Lresolve_drawn");
    out.line("v_mov_b32 v2, 0");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v0");
    out.line("s_and_saveexec_b32 s32, vcc_lo");
    out.line("global_store_dword v2, v7, s[10:11] offset:4");
    out.line("global_store_dword v2, v6, s[10:11] offset:8");
    out.line("global_store_dword v2, v44, s[10:11] offset:12");
    out.line("s_mov_b32 exec_lo, s32");

    out.label(".Lresolve_drawn");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v6");
    out.line("s_cbranch_vccz .Ldone");

    draw_point(out);
    find_member(out);
    resolve_token(out);
    out.line("s_branch .Ldone");
}

/// The draw, from the seed and the position and nothing else.
///
/// `tenta_rng::counter_draw(seed, 0, position)` in the thirty-two bit decomposition
/// `tenta_rng::device` proves equal to it, then `unit_from_bits`: fifty-three bits over `2^53`,
/// every step of which is exact. **The card is handed the seed and the position and derives
/// nothing locally**, which is what keeps `a_resumed_position_draws_what_the_first_pass_drew` true
/// on the card as well as on the host.
fn draw_point(out: &mut Source) {
    out.comment("stepped = seed + GOLDEN_GAMMA * position, in integers, which have no last digit");
    out.comment("for the host and the card to disagree about");
    out.line(&format!("v_mov_b32 v68, 0x{GOLDEN_GAMMA_LOW:08x}"));
    out.line(&format!("v_mov_b32 v69, 0x{GOLDEN_GAMMA_HIGH:08x}"));
    out.line("v_mul_lo_u32 v10, v68, s22");
    out.line("v_mul_hi_u32 v11, v68, s22");
    out.line("v_mul_lo_u32 v2, v68, s23");
    out.line("v_add_u32 v11, v11, v2");
    out.line("v_mul_lo_u32 v2, v69, s22");
    out.line("v_add_u32 v11, v11, v2");
    out.line("v_add_u32 v12, s20, v10");
    out.line("v_cmp_lt_u32 vcc_lo, v12, v10");
    out.line("v_mov_b32 v2, 1");
    out.line("v_cndmask_b32_e64 v2, 0, v2, vcc_lo");
    out.line("v_add_u32 v13, s21, v11");
    out.line("v_add_u32 v13, v13, v2");
    out.line("v_mov_b32 v10, v12");
    out.line("v_mov_b32 v11, v13");
    split_mix64(out, 10, 11);
    split_mix64(out, 10, 11);

    out.comment("fifty-three bits over two to the fifty-three, which is never one");
    out.line("v_lshrrev_b32 v2, 11, v10");
    out.line("v_lshl_or_b32 v2, v11, 21, v2");
    out.line("v_lshrrev_b32 v3, 11, v11");
    out.line("v_cvt_f64_u32 v[60:61], v3");
    out.line("v_ldexp_f64 v[60:61], v[60:61], 32");
    out.line("v_cvt_f64_u32 v[62:63], v2");
    out.line("v_add_f64 v[52:53], v[60:61], v[62:63]");
    out.line("v_ldexp_f64 v[52:53], v[52:53], -53");
}

/// `SplitMix64`'s finalizer in place: four multiplications and four shifts, exactly the arithmetic
/// `tenta_rng::device::split_mix64` decomposes and proves equal to the sixty-four bit form.
fn split_mix64(out: &mut Source, value: u32, high: u32) {
    for (shift, multiplier) in [
        (30_u32, Some((FIRST_MULTIPLIER_LOW, FIRST_MULTIPLIER_HIGH))),
        (27, Some((SECOND_MULTIPLIER_LOW, SECOND_MULTIPLIER_HIGH))),
        (31, None),
    ] {
        out.line(&format!("v_lshrrev_b32 v2, {shift}, v{value}"));
        out.line(&format!("v_lshl_or_b32 v2, v{high}, {}, v2", 32 - shift));
        out.line(&format!("v_lshrrev_b32 v7, {shift}, v{high}"));
        out.line(&format!("v_xor_b32 v{value}, v{value}, v2"));
        out.line(&format!("v_xor_b32 v{high}, v{high}, v7"));
        if let Some((low, top)) = multiplier {
            out.line(&format!("v_mov_b32 v3, 0x{low:08x}"));
            out.line(&format!("v_mov_b32 v4, 0x{top:08x}"));
            out.line(&format!("v_mul_hi_u32 v5, v{value}, v3"));
            out.line(&format!("v_mul_lo_u32 v6, v{value}, v4"));
            out.line("v_add_u32 v5, v5, v6");
            out.line(&format!("v_mul_lo_u32 v6, v{high}, v3"));
            out.line("v_add_u32 v5, v5, v6");
            out.line(&format!("v_mul_lo_u32 v{value}, v{value}, v3"));
            out.line(&format!("v_mov_b32 v{high}, v5"));
        }
    }
}

/// Walks the settled groups against the renormalized nucleus and stops at the member the point
/// fell in: `v66` is the group and `v67` the member's one-based rank inside it.
///
/// **The chain is derived a second time rather than remembered.** The share a member takes is
/// `exp(value - peak)` over the *nucleus* total, which is only known once the first derivation has
/// finished, so the second walk is not a duplicate of the first — it divides by a different number.
fn find_member(out: &mut Source) {
    out.line("v_mov_b32 v54, 0");
    out.line("v_mov_b32 v55, 0");
    out.line("v_mov_b32 v40, 0");
    out.line("v_mov_b32 v41, 0");
    out.line("v_mov_b32 v70, 0");
    out.label(".Ldraw_step");
    out.line("v_cmp_lt_u32 vcc_lo, v70, v44");
    out.line("s_cbranch_vccz .Ldraw_end");
    out.line("v_readfirstlane_b32 s29, v70");
    fold_walk_pass(out);

    out.comment("how many of it the mass admitted, decided the same way it was decided before");
    exponential(out, 64, 46, 36, 5);
    out.line("v_cvt_f64_f32 v[30:31], v64");
    divide_f64(out, 32, 30, 38);
    out.line("v_mov_b32 v48, v47");
    out.line("s_cmp_eq_u32 s17, 0");
    out.line("s_cbranch_scc1 .Ldraw_whole");
    out.line("v_mov_b32 v48, 0");
    out.label(".Ldraw_admit");
    out.line("v_add_f64 v[40:41], v[40:41], v[32:33]");
    out.line("v_add_u32 v48, 1, v48");
    out.line("v_cmp_ge_f64 vcc_lo, v[40:41], s[18:19]");
    out.line("s_cbranch_vccnz .Ldraw_whole");
    out.line("v_cmp_lt_u32 vcc_lo, v48, v47");
    out.line("s_cbranch_vccnz .Ldraw_admit");
    out.label(".Ldraw_whole");

    out.comment("one share a member, added one at a time, which is the host's own walk");
    out.line("v_cvt_f64_f32 v[30:31], v64");
    divide_f64(out, 32, 30, 50);
    out.line("v_mov_b32 v58, 0");
    out.label(".Ldraw_member");
    out.line("v_cmp_lt_u32 vcc_lo, v58, v48");
    out.line("s_cbranch_vccz .Ldraw_group_end");
    out.line("v_add_f64 v[54:55], v[54:55], v[32:33]");
    out.line("v_add_u32 v58, 1, v58");
    out.line("v_cmp_lt_f64 vcc_lo, v[52:53], v[54:55]");
    out.line("s_cbranch_vccz .Ldraw_member");
    out.line("v_mov_b32 v66, v70");
    out.line("v_mov_b32 v67, v58");
    out.line("s_branch .Ldraw_end");

    out.label(".Ldraw_group_end");
    out.comment("if the point is never reached the host answers with the last admitted member of");
    out.comment("the last group, which is what these two lines leave standing");
    out.line("v_mov_b32 v66, v70");
    out.line("v_mov_b32 v67, v48");
    out.line("v_add_u32 v70, 1, v70");
    out.line("s_branch .Ldraw_step");
    out.label(".Ldraw_end");
}

/// Turns `(group, member)` into a token: the slot the member sits in, then the element inside it.
///
/// **This is where the contiguous slot pays for itself.** Slots hold the row in token order, so
/// the member's slot is a running total over five hundred and twelve counts and the element is a
/// running total over one wave's own run — no prefix sum over a quarter of a million tokens, and
/// no sort.
fn resolve_token(out: &mut Source) {
    out.line("v_readfirstlane_b32 s29, v66");
    fold_walk_pass(out);
    out.line("v_readfirstlane_b32 s45, v67");

    out.line("s_mov_b32 s46, 0");
    out.label(".Lslot_chunk");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("s_lshl_b32 s47, s46, 7");
    out.line("v_add_u32 v2, s47, v2");
    out.line("v_add_u32 v3, s36, v2");
    out.line("v_add_u32 v4, s37, v2");
    out.line("global_load_dword v56, v3, s[8:9]");
    out.line("global_load_dword v57, v4, s[8:9]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_cmp_eq_f32 vcc_lo, v56, v46");
    out.line("v_cndmask_b32_e64 v58, 0, v57, vcc_lo");
    out.line("v_mov_b32 v59, v58");
    fold_simple(out, "v_add_u32", 59, 34);
    out.line("v_readfirstlane_b32 s48, v59");
    out.line("s_cmp_le_u32 s45, s48");
    out.line("s_cbranch_scc1 .Lslot_found");
    out.line("s_sub_u32 s45, s45, s48");
    out.line("s_add_u32 s46, s46, 1");
    out.line(&format!("s_cmp_lt_u32 s46, {SLOT_CHUNKS}"));
    out.line("s_cbranch_scc1 .Lslot_chunk");

    out.label(".Lslot_found");
    out.comment("and inside the chunk, one lane at a time");
    out.line("s_mov_b32 s49, 0");
    out.label(".Lslot_lane");
    out.line("v_readlane_b32 s48, v58, s49");
    out.line("s_cmp_le_u32 s45, s48");
    out.line("s_cbranch_scc1 .Lslot_lane_found");
    out.line("s_sub_u32 s45, s45, s48");
    out.line("s_add_u32 s49, s49, 1");
    out.line("s_cmp_lt_u32 s49, 32");
    out.line("s_cbranch_scc1 .Lslot_lane");
    out.label(".Lslot_lane_found");
    out.line("s_lshl_b32 s47, s46, 5");
    out.line("s_add_u32 s47, s47, s49");

    out.comment("only the workgroup that owns the slot reads the row, and only one wave of it");
    out.line(&format!("s_lshr_b32 s50, s47, {}", WAVES.trailing_zeros()));
    out.line("s_cmp_lg_u32 s50, ttmp9");
    out.line("s_cbranch_scc1 .Ltoken_end");
    out.line(&format!("s_and_b32 s51, s47, {}", WAVES - 1));
    out.line("s_mul_i32 s52, s51, s41");
    out.line("s_mul_i32 s53, ttmp9, s13");
    out.line("s_add_u32 s52, s52, s53");

    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v2");
    out.line("s_and_saveexec_b32 s54, vcc_lo");
    out.line("s_cbranch_execz .Ltoken_restore");
    out.line("s_mov_b32 s55, 0");
    out.label(".Ltoken_chunk");
    out.line("s_lshl_b32 s56, s55, 5");
    out.line("s_add_u32 s56, s56, s52");
    out.line("v_add_u32 v3, s56, v1");
    out.line("v_lshlrev_b32 v4, 2, v3");
    out.line("global_load_dword v5, v4, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_cmp_eq_f32 vcc_lo, v5, v46");
    out.line("s_bcnt1_i32_b32 s57, vcc_lo");
    out.line("s_cmp_le_u32 s45, s57");
    out.line("s_cbranch_scc1 .Ltoken_here");
    out.line("s_sub_u32 s45, s45, s57");
    out.line("s_add_u32 s55, s55, 1");
    out.line("s_cmp_lt_u32 s55, s25");
    out.line("s_cbranch_scc1 .Ltoken_chunk");
    out.line("s_branch .Ltoken_restore");

    out.label(".Ltoken_here");
    out.line("s_mov_b32 s58, vcc_lo");
    out.line("v_mbcnt_lo_u32_b32 v6, s58, 0");
    out.line("v_add_u32 v6, 1, v6");
    out.line("v_mov_b32 v7, s45");
    out.line("v_cmp_eq_u32 vcc_lo, v6, v7");
    out.line("s_and_b32 vcc_lo, vcc_lo, s58");
    out.line("s_and_saveexec_b32 s59, vcc_lo");
    out.line("v_mov_b32 v2, 0");
    out.line("global_store_dword v2, v3, s[10:11]");
    out.line("s_mov_b32 exec_lo, s59");
    out.label(".Ltoken_restore");
    out.line("s_mov_b32 exec_lo, s54");
    out.label(".Ltoken_end");
}
