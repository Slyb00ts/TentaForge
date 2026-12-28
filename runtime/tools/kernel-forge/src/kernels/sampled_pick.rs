// =============================================================================
// File: sampled_pick.rs
// Description: The sampled pick of one row of logits (ABI 45 group 42): `SampledPickRepr::of_row` on the card, one workgroup of eight waves a row, integer weights and integer sums, so every answer is the host definition's bit for bit and a row's answer is a function of its own row and parameters alone.
// Example: kernel-forge sampled-pick backends/amd/asm/f32_sampled_pick_gfx1201_v1.s
// =============================================================================

//! **What this program answers is `tenta_device::plugin::repr::SampledPickRepr::of_row`, step for
//! step.** The host definition is written so that a card can compute it exactly: every weight is a
//! handful of correctly rounded `f32` operations (a subtraction, a product, a floor, five fused
//! multiply-adds, a power-of-two scale and a truncation), and every sum over weights is a sum of
//! integers, which has no order to disagree about. So the workgroup may add in any order it likes
//! and still answer the host's bits; the only orders that matter are the two the definition names:
//! the ranking (`x` descending, the lower index first among equals) and the draw order
//! (`(i mod 256, i div 256)`: thread `t` walking its own strided elements, threads in turn).
//!
//! **The passes**, each a sweep over the row by every thread's strided elements:
//!
//! 1. the peak, the lowest index holding it, and whether the row holds a `NaN` or `+inf`;
//! 2. each round of the draw: every thread sums the weight of its eligible elements (those ranked
//!    before the last refused draw), the workgroup scans the 256 sums in thread order, the thread
//!    whose span holds the point names itself, and the workgroup then scans that thread's elements
//!    in four-element chunks to find the drawn one;
//! 3. the drawn element's test: the weight and the count of everything ranked before it, against
//!    the nucleus target and the top-k bound. A kept draw is answered; a refused one makes the next
//!    round draw among the elements ranked before it.
//!
//! A typical row keeps its first draw: three sweeps.

use crate::asm::Source;

/// Threads of the workgroup: the draw order's width (`SAMPLED_DRAW_LANES`).
pub const THREADS: usize = 256;
const WAVES: usize = THREADS / 32;
/// Strided blocks of the row loaded before any is waited on.
const UNROLL: usize = 8;
/// The rounds the draw makes before it answers the peak (`SAMPLED_DRAW_ROUNDS`).
pub const ROUNDS: u32 = 32;
/// Elements of the drawn thread's own list one thread scans in the second level of a draw: the row
/// may hold at most `THREADS * THREADS * CHUNK` elements.
const CHUNK: usize = 4;
// The longest row the program draws from is `THREADS * THREADS * CHUNK` (262,144): the backend's
// `SAMPLED_PICK_MOST_ELEMENTS`.

/// The weight polynomial (`SAMPLED_WEIGHT_POLYNOMIAL`), lowest degree first.
pub(crate) const POLYNOMIAL: [u32; 5] = [
    0x3f31_725d,
    0x3e75_edb4,
    0x3d64_8e33,
    0x3c13_bcbc,
    0x3af4_ba64,
];
/// `-31.0`: below it a weight is zero.
const FLOOR: u32 = 0xc1f8_0000;

/// `SplitMix64`'s increment and finalizer multipliers (`tenta_rng`).
pub(crate) const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;
const FIRST: u64 = 0xbf58_476d_1ce4_e5b9;
const SECOND: u64 = 0x94d0_49bb_1331_11eb;

// ---- local memory ---------------------------------------------------------------------------------
/// The scan's 256 sixty-four bit partials.
const SCAN: u32 = 0;
const TSTAR: u32 = 2048;
const DRAWN: u32 = 2052;
const RESIDUAL: u32 = 2056;
const BEFORE: u32 = 2064;
const COUNT: u32 = 2072;
const CANDIDATES: u32 = 2076;
const BAD: u32 = 2080;
/// Each wave's peak and its index.
const PEAKS: u32 = 2088;
// Bytes of local memory the program uses: `PEAKS + WAVES * 8`, 2,152 (`Program::F32SampledPick`'s group segment).

// ---- vector registers -----------------------------------------------------------------------------
// v0 the thread, v1 the thread times four, v[2:3] the running sum, v4 a count, v5 and v6 the peak
// and its index, v7 the bad flag, v9 an element's index, v10..v15 the weight's steps (v15 the
// weight), v16..v19 addresses and partners, v[20:21] a saved sum, v[22:23] an exclusive sum, v24
// the drawn element, v[32:39] the loaded bank, v[40:43] the chunk's values, v[44:47] its weights,
// v[52:55] the record.
const BANK: u32 = 32;

// ---- scalar registers -----------------------------------------------------------------------------
// s[4:5] the row, s6 its length, s7 top-k, s8 the scale, s9 the mass, s[10:11] the seed,
// s[12:13] the position, s[14:15] the word, s[16:17] the record, s20 the peak, s21 its index,
// s22 bad, s23..s27 the polynomial, s28 and s29 the last refused value and index, s31 the round,
// s[32:33] the total, s[34:35] the target, s[36:37] the eligible weight, s[38:39] the point,
// s[40:41] the generator's bits, s42 the drawn element, s43 its value, s44 the candidates,
// s[46:47] the weight before it, s48 the count before it, s49 the drawn thread, s[50:51] the
// residual point, s52 the answer's token, s53 its draws, s54 the sweep's base, s56..s67 scratch.

pub(crate) fn barrier(out: &mut Source) {
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
}

/// `v15` = the weight of the value in `v{x}`; scratch `v10..v14`, `s58`.
pub(crate) fn weight(out: &mut Source, x: u32) {
    out.line(&format!("v_sub_f32_e64 v10, v{x}, s20"));
    out.line("v_mul_f32_e64 v10, v10, s8");
    out.line(&format!("v_cmp_le_f32_e64 s58, 0x{FLOOR:08x}, v10"));
    out.line("v_floor_f32_e32 v11, v10");
    out.line("v_sub_f32_e32 v12, v10, v11");
    out.line("v_fma_f32 v13, s27, v12, s26");
    out.line("v_fma_f32 v13, v13, v12, s25");
    out.line("v_fma_f32 v13, v13, v12, s24");
    out.line("v_fma_f32 v13, v13, v12, s23");
    out.line("v_fma_f32 v13, v13, v12, 1.0");
    out.line("v_cvt_i32_f32_e32 v14, v11");
    out.line("v_add_nc_u32_e32 v14, 31, v14");
    out.line("v_ldexp_f32 v13, v13, v14");
    out.line("v_cvt_u32_f32_e32 v15, v13");
    out.line("v_cndmask_b32_e64 v15, 0, v15, s58");
}

/// `s57` = the lanes whose element (`v{x}`, `v9`) is ranked before the element (`s{value}`,
/// `s{index}`): a larger value, or the same value at a lower index. Scratch `s56`, `s59`.
fn ranked_before(out: &mut Source, x: u32, value: u32, index: u32) {
    out.line(&format!("v_cmp_gt_f32_e64 s56, v{x}, s{value}"));
    out.line(&format!("v_cmp_eq_f32_e64 s57, v{x}, s{value}"));
    out.line(&format!("v_cmp_gt_u32_e64 s59, s{index}, v9"));
    out.line("s_and_b32 s57, s57, s59");
    out.line("s_or_b32 s57, s56, s57");
}

/// `v[2:3] += v{w}`.
pub(crate) fn accumulate(out: &mut Source, w: u32) {
    out.line(&format!("v_add_co_u32 v2, vcc_lo, v2, v{w}"));
    out.line("v_add_co_ci_u32_e32 v3, vcc_lo, 0, v3, vcc_lo");
}

/// The peak's selection: `(v5, v6)` takes `(v{value}, v{index})` when it is larger, or equal at a
/// lower index. A `NaN` compares false and is never taken. Scratch `s56`, `s57`.
pub(crate) fn select_peak(out: &mut Source, value: u32, index: u32) {
    out.line(&format!("v_cmp_lt_f32_e64 s56, v5, v{value}"));
    out.line(&format!("v_cmp_eq_f32_e64 s57, v5, v{value}"));
    out.line(&format!("v_cmp_gt_u32_e64 s59, v6, v{index}"));
    out.line("s_and_b32 s57, s57, s59");
    out.line("s_or_b32 s56, s56, s57");
    out.line(&format!("v_cndmask_b32_e64 v5, v5, v{value}, s56"));
    out.line(&format!("v_cndmask_b32_e64 v6, v6, v{index}, s56"));
}

#[derive(Clone, Copy)]
enum Sweep {
    /// The peak, its index and the bad flag.
    Peak,
    /// A round's eligible weights into `v[2:3]` and the candidates into `v4`.
    Eligible,
    /// The weight and the count ranked before the drawn element into `v[2:3]` and `v4`.
    Before,
}

/// What one element (its value in `v{x}`, its index in `v9`) adds in a sweep.
fn element(out: &mut Source, sweep: Sweep, x: u32) {
    match sweep {
        Sweep::Peak => {
            select_peak(out, x, 9);
            out.line(&format!("v_cmp_u_f32_e64 s56, v{x}, v{x}"));
            out.line(&format!("v_cmp_eq_f32_e64 s57, 0x7f800000, v{x}"));
            out.line("s_or_b32 s56, s56, s57");
            out.line("v_cndmask_b32_e64 v17, 0, 1, s56");
            out.line("v_or_b32_e32 v7, v7, v17");
        }
        Sweep::Eligible => {
            weight(out, x);
            ranked_before(out, x, 28, 29);
            out.line("v_cndmask_b32_e64 v15, 0, v15, s57");
            accumulate(out, 15);
            out.line("v_cmp_ne_u32_e64 s56, 0, v15");
            out.line("v_cndmask_b32_e64 v17, 0, 1, s56");
            out.line("v_add_nc_u32_e32 v4, v4, v17");
        }
        Sweep::Before => {
            weight(out, x);
            ranked_before(out, x, 43, 42);
            out.line("v_cndmask_b32_e64 v15, 0, v15, s57");
            accumulate(out, 15);
            out.line("v_cndmask_b32_e64 v17, 0, 1, s57");
            out.line("v_add_nc_u32_e32 v4, v4, v17");
        }
    }
}

/// One sweep over the row: element `i = b * 256 + thread` for every block `b`, eight blocks in
/// flight, then the last blocks one at a time under a mask.
fn sweep(out: &mut Source, name: &str, kind: Sweep) {
    out.line("s_mov_b32 s54, 0");
    out.label(&format!(".L{name}_turn"));
    out.line(&format!("s_add_u32 s55, s54, {}", UNROLL * THREADS));
    out.line("s_cmp_gt_u32 s55, s6");
    out.line(&format!("s_cbranch_scc1 .L{name}_tail"));
    for block in 0..UNROLL {
        out.line("v_add_nc_u32_e32 v16, s54, v0");
        out.line(&format!("v_add_nc_u32_e32 v16, {}, v16", block * THREADS));
        out.line("v_lshlrev_b32_e32 v16, 2, v16");
        out.line(&format!(
            "global_load_dword v{}, v16, s[4:5]",
            BANK + block as u32
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    for block in 0..UNROLL {
        out.line("v_add_nc_u32_e32 v9, s54, v0");
        out.line(&format!("v_add_nc_u32_e32 v9, {}, v9", block * THREADS));
        element(out, kind, BANK + block as u32);
    }
    out.line("s_mov_b32 s54, s55");
    out.line(&format!("s_branch .L{name}_turn"));
    out.label(&format!(".L{name}_tail"));
    out.line("s_cmp_ge_u32 s54, s6");
    out.line(&format!("s_cbranch_scc1 .L{name}_done"));
    out.line("v_add_nc_u32_e32 v9, s54, v0");
    out.line("v_cmp_gt_u32_e64 s60, s6, v9");
    out.line("s_and_saveexec_b32 s61, s60");
    out.line("v_lshlrev_b32_e32 v16, 2, v9");
    out.line(&format!("global_load_dword v{BANK}, v16, s[4:5]"));
    out.line("s_waitcnt vmcnt(0)");
    element(out, kind, BANK);
    out.line("s_mov_b32 exec_lo, s61");
    out.line(&format!("s_add_u32 s54, s54, {THREADS}"));
    out.line(&format!("s_branch .L{name}_tail"));
    out.label(&format!(".L{name}_done"));
}

/// **The inclusive scan of `v[2:3]` over the workgroup, in thread order**, in place (Hillis and
/// Steele over local memory, two barriers a step). Integers: the order of the additions is free.
pub(super) fn scan(out: &mut Source) {
    out.line("v_lshlrev_b32_e32 v16, 3, v0");
    out.line(&format!("ds_store_b64 v16, v[2:3] offset:{SCAN}"));
    out.line("s_waitcnt lgkmcnt(0)");
    barrier(out);
    let mut distance = 1;
    while distance < THREADS {
        out.line(&format!("v_cmp_le_u32_e64 s62, {distance}, v0"));
        out.line("s_and_saveexec_b32 s63, s62");
        out.line(&format!("v_subrev_nc_u32_e32 v17, {}, v16", distance * 8));
        out.line(&format!("ds_load_b64 v[18:19], v17 offset:{SCAN}"));
        out.line("s_waitcnt lgkmcnt(0)");
        out.line("s_mov_b32 exec_lo, s63");
        barrier(out);
        out.line("s_and_saveexec_b32 s63, s62");
        out.line("v_add_co_u32 v2, vcc_lo, v2, v18");
        out.line("v_add_co_ci_u32_e32 v3, vcc_lo, v3, v19, vcc_lo");
        out.line(&format!("ds_store_b64 v16, v[2:3] offset:{SCAN}"));
        out.line("s_waitcnt lgkmcnt(0)");
        out.line("s_mov_b32 exec_lo, s63");
        barrier(out);
        distance *= 2;
    }
}

/// `s[{low}:{low}+1] *= constant`, wrapping. Scratch `s64..s67`.
pub(crate) fn multiply_constant(out: &mut Source, low: u32, constant: u64) {
    let high = low + 1;
    out.line(&format!("s_mov_b32 s64, 0x{:08x}", constant as u32));
    out.line(&format!("s_mov_b32 s65, 0x{:08x}", (constant >> 32) as u32));
    out.line(&format!("s_mul_hi_u32 s66, s{low}, s64"));
    out.line(&format!("s_mul_i32 s67, s{low}, s65"));
    out.line("s_add_u32 s66, s66, s67");
    out.line(&format!("s_mul_i32 s67, s{high}, s64"));
    out.line("s_add_u32 s66, s66, s67");
    out.line(&format!("s_mul_i32 s{low}, s{low}, s64"));
    out.line(&format!("s_mov_b32 s{high}, s66"));
}

/// `SplitMix64`'s finalizer on `s[{low}:{low}+1]`. Scratch `s62..s67`.
pub(crate) fn split_mix64(out: &mut Source, low: u32) {
    let high = low + 1;
    for (shift, multiplier) in [(30, Some(FIRST)), (27, Some(SECOND)), (31, None)] {
        out.line(&format!("s_lshr_b64 s[62:63], s[{low}:{high}], {shift}"));
        out.line(&format!(
            "s_xor_b64 s[{low}:{high}], s[{low}:{high}], s[62:63]"
        ));
        if let Some(multiplier) = multiplier {
            multiply_constant(out, low, multiplier);
        }
    }
}

/// `s[40:41] = tenta_rng::counter_draw(seed, round, position)`.
fn counter_draw(out: &mut Source) {
    out.line("s_mov_b64 s[40:41], s[12:13]");
    multiply_constant(out, 40, GOLDEN);
    out.line("s_add_u32 s40, s40, s10");
    out.line("s_addc_u32 s41, s41, s11");
    out.line("s_add_u32 s40, s40, s31");
    out.line("s_addc_u32 s41, s41, 0");
    split_mix64(out, 40);
    out.line("s_xor_b32 s40, s40, s31");
    split_mix64(out, 40);
}

/// `s[38:39] = (s[40:41] * s[36:37]) >> 64`. Scratch `s56..s67`.
pub(super) fn high_product(out: &mut Source) {
    out.line("s_mul_hi_u32 s56, s40, s36");
    out.line("s_mul_i32 s57, s40, s37");
    out.line("s_mul_hi_u32 s58, s40, s37");
    out.line("s_mul_i32 s59, s41, s36");
    out.line("s_mul_hi_u32 s60, s41, s36");
    out.line("s_mul_i32 s61, s41, s37");
    out.line("s_mul_hi_u32 s62, s41, s37");
    out.comment("the middle word and its carries");
    out.line("s_add_u32 s56, s56, s57");
    out.line("s_addc_u32 s63, 0, 0");
    out.line("s_add_u32 s56, s56, s59");
    out.line("s_addc_u32 s63, s63, 0");
    out.comment("the high word");
    out.line("s_add_u32 s38, s61, s58");
    out.line("s_addc_u32 s39, s62, 0");
    out.line("s_add_u32 s38, s38, s60");
    out.line("s_addc_u32 s39, s39, 0");
    out.line("s_add_u32 s38, s38, s63");
    out.line("s_addc_u32 s39, s39, 0");
}

/// `s[34:35] = ceil(s[32:33] * s9 / 2^24)`, exactly: the high part times the mass, plus the
/// rounded-up low part times the mass. Scratch `s56..s63`.
pub(crate) fn target(out: &mut Source) {
    out.line("s_lshr_b64 s[56:57], s[32:33], 24");
    out.line("s_mul_i32 s34, s56, s9");
    out.line("s_mul_hi_u32 s35, s56, s9");
    out.line("s_mul_i32 s58, s57, s9");
    out.line("s_add_u32 s35, s35, s58");
    out.line("s_and_b32 s60, s32, 0xffffff");
    out.line("s_mul_i32 s62, s60, s9");
    out.line("s_mul_hi_u32 s63, s60, s9");
    out.line("s_add_u32 s62, s62, 0xffffff");
    out.line("s_addc_u32 s63, s63, 0");
    out.line("s_lshr_b64 s[62:63], s[62:63], 24");
    out.line("s_add_u32 s34, s34, s62");
    out.line("s_addc_u32 s35, s35, s63");
}

pub fn write() -> String {
    let mut out = Source::new(
        "f32_sampled_pick_gfx1201_v1.s",
        "Project-owned gfx1201 sampled pick over a row of logits (ABI 45 group 42): SampledPickRepr::of_row on the card, one workgroup of eight waves, integer weights and sums, the selection word and a sixteen-byte record.",
    );
    out.comment(
        "s[4:5] the row, s6 its length, s7 top-k, s8 the scale, s9 the mass, s[10:11] the seed,",
    );
    out.comment("s[12:13] the position, s[14:15] the selection word, s[16:17] the record");
    out.line("s_load_dwordx16 s[4:19], s[0:1], 0x0");
    out.line("s_waitcnt lgkmcnt(0)");
    for (register, coefficient) in (23..).zip(POLYNOMIAL) {
        out.line(&format!("s_mov_b32 s{register}, 0x{coefficient:08x}"));
    }
    out.line("v_lshlrev_b32_e32 v1, 2, v0");
    out.line("v_mov_b32_e32 v8, 0");
    out.comment("the accumulators start at zero, before any wave adds to them");
    out.line("v_cmp_eq_u32_e64 s56, 0, v0");
    out.line("s_and_saveexec_b32 s57, s56");
    out.line("v_mov_b32_e32 v18, 0");
    out.line("v_mov_b32_e32 v19, 0");
    out.line(&format!("ds_store_b32 v8, v18 offset:{BAD}"));
    out.line(&format!("ds_store_b32 v8, v18 offset:{CANDIDATES}"));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_mov_b32 exec_lo, s57");
    barrier(&mut out);

    out.comment("---- the peak, the lowest index holding it, and a NaN or +inf anywhere ----");
    out.line("v_mov_b32_e32 v5, 0xff800000");
    out.line("v_mov_b32_e32 v6, -1");
    out.line("v_mov_b32_e32 v7, 0");
    sweep(&mut out, "peak", Sweep::Peak);
    for step in [
        "quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf",
        "quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf",
        "row_half_mirror row_mask:0xf bank_mask:0xf",
        "row_mirror row_mask:0xf bank_mask:0xf",
    ] {
        out.line(&format!("v_mov_b32 v18, v5 {step}"));
        out.line(&format!("v_mov_b32 v19, v6 {step}"));
        select_peak(&mut out, 18, 19);
    }
    out.line("v_permlanex16_b32 v18, v5, 0, 0");
    out.line("v_permlanex16_b32 v19, v6, 0, 0");
    select_peak(&mut out, 18, 19);
    out.line(&format!("ds_or_b32 v8, v7 offset:{BAD}"));
    out.line("v_lshrrev_b32_e32 v16, 5, v0");
    out.line("v_lshlrev_b32_e32 v16, 3, v16");
    out.line("v_and_b32_e32 v17, 31, v0");
    out.line("v_cmp_eq_u32_e64 s56, 0, v17");
    out.line("s_and_saveexec_b32 s57, s56");
    out.line(&format!("ds_store_b64 v16, v[5:6] offset:{PEAKS}"));
    out.line("s_mov_b32 exec_lo, s57");
    out.line("s_waitcnt lgkmcnt(0)");
    barrier(&mut out);
    out.line("v_mov_b32_e32 v5, 0xff800000");
    out.line("v_mov_b32_e32 v6, -1");
    for wave in 0..WAVES as u32 {
        out.line(&format!(
            "ds_load_b64 v[18:19], v8 offset:{}",
            PEAKS + wave * 8
        ));
        out.line("s_waitcnt lgkmcnt(0)");
        select_peak(&mut out, 18, 19);
    }
    out.line(&format!("ds_load_b32 v7, v8 offset:{BAD}"));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_readfirstlane_b32 s20, v5");
    out.line("v_readfirstlane_b32 s21, v6");
    out.line("v_readfirstlane_b32 s22, v7");
    out.comment("a NaN or +inf anywhere, or no number above -inf: no token");
    out.line("s_mov_b32 s52, -1");
    out.line("s_mov_b32 s44, 0");
    out.line("s_mov_b32 s53, 0");
    out.line("s_cmp_lg_u32 s22, 0");
    out.line("s_cbranch_scc1 .Lanswer");
    out.line("s_cmp_eq_u32 s20, 0xff800000");
    out.line("s_cbranch_scc1 .Lanswer");

    out.comment("---- the rounds of the draw ----");
    out.comment("round zero's eligible elements are every element: ranked before (-inf, u32::MAX)");
    out.line("s_mov_b32 s28, 0xff800000");
    out.line("s_mov_b32 s29, -1");
    out.line("s_mov_b32 s31, 0");
    out.label(".Lround");
    barrier(&mut out);
    out.line("v_cmp_eq_u32_e64 s56, 0, v0");
    out.line("s_and_saveexec_b32 s57, s56");
    out.line("v_mov_b32_e32 v18, 0");
    out.line("v_mov_b32_e32 v19, 0");
    out.line(&format!("ds_store_b64 v8, v[18:19] offset:{BEFORE}"));
    out.line(&format!("ds_store_b32 v8, v18 offset:{COUNT}"));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_mov_b32 exec_lo, s57");
    out.line("v_mov_b32_e32 v2, 0");
    out.line("v_mov_b32_e32 v3, 0");
    out.line("v_mov_b32_e32 v4, 0");
    sweep(&mut out, "eligible", Sweep::Eligible);
    out.comment("round zero counts the candidates");
    out.line("s_cmp_lg_u32 s31, 0");
    out.line("s_cbranch_scc1 .Lcounted");
    out.line(&format!("ds_add_u32 v8, v4 offset:{CANDIDATES}"));
    out.label(".Lcounted");
    out.line("v_mov_b32_e32 v20, v2");
    out.line("v_mov_b32_e32 v21, v3");
    scan(&mut out);
    out.line(&format!(
        "ds_load_b64 v[18:19], v8 offset:{}",
        SCAN + (THREADS as u32 - 1) * 8
    ));
    out.line(&format!("ds_load_b32 v17, v8 offset:{CANDIDATES}"));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_readfirstlane_b32 s36, v18");
    out.line("v_readfirstlane_b32 s37, v19");
    out.line("s_cmp_lg_u32 s31, 0");
    out.line("s_cbranch_scc1 .Ltargeted");
    out.line("v_readfirstlane_b32 s44, v17");
    out.line("s_mov_b64 s[32:33], s[36:37]");
    target(&mut out);
    out.label(".Ltargeted");
    out.comment("no eligible weight: the peak");
    out.line("s_cmp_eq_u64 s[36:37], 0");
    out.line("s_cbranch_scc1 .Lpeak");
    counter_draw(&mut out);
    high_product(&mut out);
    out.comment("the thread whose span of the scan holds the point");
    out.line("v_sub_co_u32 v22, vcc_lo, v2, v20");
    out.line("v_sub_co_ci_u32_e32 v23, vcc_lo, v3, v21, vcc_lo");
    out.line("v_cmp_le_u64_e64 s56, v[22:23], s[38:39]");
    out.line("v_cmp_lt_u64_e64 s57, s[38:39], v[2:3]");
    out.line("s_and_b32 s56, s56, s57");
    out.line("s_and_saveexec_b32 s57, s56");
    out.line("v_sub_co_u32 v22, vcc_lo, s38, v22");
    out.line("v_sub_co_ci_u32_e32 v23, vcc_lo, s39, v23, vcc_lo");
    out.line(&format!("ds_store_b32 v8, v0 offset:{TSTAR}"));
    out.line(&format!("ds_store_b64 v8, v[22:23] offset:{RESIDUAL}"));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_mov_b32 exec_lo, s57");
    barrier(&mut out);
    out.line(&format!("ds_load_b32 v17, v8 offset:{TSTAR}"));
    out.line(&format!("ds_load_b64 v[18:19], v8 offset:{RESIDUAL}"));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_readfirstlane_b32 s49, v17");
    out.line("v_readfirstlane_b32 s50, v18");
    out.line("v_readfirstlane_b32 s51, v19");

    out.comment("---- that thread's elements, four a thread in order ----");
    out.line("v_mov_b32_e32 v2, 0");
    out.line("v_mov_b32_e32 v3, 0");
    for chunk in 0..CHUNK as u32 {
        out.line(&format!("v_mov_b32_e32 v{}, 0", 44 + chunk));
        out.line(&format!(
            "v_lshlrev_b32_e32 v9, {}, v0",
            (THREADS * CHUNK).trailing_zeros()
        ));
        out.line("v_add_nc_u32_e32 v9, s49, v9");
        if chunk > 0 {
            out.line(&format!(
                "v_add_nc_u32_e32 v9, {}, v9",
                chunk as usize * THREADS
            ));
        }
        out.line("v_cmp_gt_u32_e64 s60, s6, v9");
        out.line("s_and_saveexec_b32 s61, s60");
        out.line("v_lshlrev_b32_e32 v16, 2, v9");
        out.line(&format!("global_load_dword v{}, v16, s[4:5]", 40 + chunk));
        out.line("s_waitcnt vmcnt(0)");
        weight(&mut out, 40 + chunk);
        ranked_before(&mut out, 40 + chunk, 28, 29);
        out.line(&format!("v_cndmask_b32_e64 v{}, 0, v15, s57", 44 + chunk));
        out.line("s_mov_b32 exec_lo, s61");
        accumulate(&mut out, 44 + chunk);
    }
    out.line("v_mov_b32_e32 v20, v2");
    out.line("v_mov_b32_e32 v21, v3");
    scan(&mut out);
    out.line("v_sub_co_u32 v22, vcc_lo, v2, v20");
    out.line("v_sub_co_ci_u32_e32 v23, vcc_lo, v3, v21, vcc_lo");
    out.line("v_cmp_le_u64_e64 s56, v[22:23], s[50:51]");
    out.line("v_cmp_lt_u64_e64 s57, s[50:51], v[2:3]");
    out.line("s_and_b32 s56, s56, s57");
    out.line("s_and_saveexec_b32 s57, s56");
    out.line("v_mov_b32_e32 v24, -1");
    for chunk in 0..CHUNK as u32 {
        accumulate_into_exclusive(&mut out, 44 + chunk);
        out.line("v_cmp_lt_u64_e64 s58, s[50:51], v[22:23]");
        out.line("v_cmp_eq_u32_e64 s59, -1, v24");
        out.line("s_and_b32 s58, s58, s59");
        out.line(&format!(
            "v_lshlrev_b32_e32 v9, {}, v0",
            (THREADS * CHUNK).trailing_zeros()
        ));
        out.line("v_add_nc_u32_e32 v9, s49, v9");
        if chunk > 0 {
            out.line(&format!(
                "v_add_nc_u32_e32 v9, {}, v9",
                chunk as usize * THREADS
            ));
        }
        out.line("v_cndmask_b32_e64 v24, v24, v9, s58");
    }
    out.line(&format!("ds_store_b32 v8, v24 offset:{DRAWN}"));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_mov_b32 exec_lo, s57");
    barrier(&mut out);
    out.line(&format!("ds_load_b32 v17, v8 offset:{DRAWN}"));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_readfirstlane_b32 s42, v17");
    out.comment("its value, through the vector path every sweep reads the row by");
    out.line("s_lshl_b32 s60, s42, 2");
    out.line("v_mov_b32_e32 v16, s60");
    out.line("global_load_dword v17, v16, s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_readfirstlane_b32 s43, v17");

    out.comment("---- the weight and the count ranked before the drawn element ----");
    out.line("v_mov_b32_e32 v2, 0");
    out.line("v_mov_b32_e32 v3, 0");
    out.line("v_mov_b32_e32 v4, 0");
    sweep(&mut out, "before", Sweep::Before);
    out.line(&format!("ds_add_u64 v8, v[2:3] offset:{BEFORE}"));
    out.line(&format!("ds_add_u32 v8, v4 offset:{COUNT}"));
    out.line("s_waitcnt lgkmcnt(0)");
    barrier(&mut out);
    out.line(&format!("ds_load_b64 v[18:19], v8 offset:{BEFORE}"));
    out.line(&format!("ds_load_b32 v17, v8 offset:{COUNT}"));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_readfirstlane_b32 s46, v18");
    out.line("v_readfirstlane_b32 s47, v19");
    out.line("v_readfirstlane_b32 s48, v17");
    out.comment("kept when the weight before it is below the target and, under a bound, the count is below it");
    out.line("s_mov_b32 s52, s42");
    out.line("s_add_u32 s53, s31, 1");
    out.line("v_cmp_lt_u64_e64 s56, s[46:47], s[34:35]");
    out.line("s_cmp_eq_u32 s56, 0");
    out.line("s_cbranch_scc1 .Lrefused");
    out.line("s_cmp_eq_u32 s7, 0");
    out.line("s_cbranch_scc1 .Lanswer");
    out.line("s_cmp_lt_u32 s48, s7");
    out.line("s_cbranch_scc1 .Lanswer");
    out.label(".Lrefused");
    out.line("s_mov_b32 s28, s43");
    out.line("s_mov_b32 s29, s42");
    out.line("s_add_u32 s31, s31, 1");
    out.line(&format!("s_cmp_lt_u32 s31, {ROUNDS}"));
    out.line("s_cbranch_scc1 .Lround");
    out.label(".Lpeak");
    out.line("s_mov_b32 s52, s21");
    out.line(&format!("s_mov_b32 s53, {}", ROUNDS + 1));

    out.comment("---- one thread writes the word and the record ----");
    out.label(".Lanswer");
    out.line("v_cmp_eq_u32_e64 s56, 0, v0");
    out.line("s_and_saveexec_b32 s57, s56");
    out.line("v_mov_b32_e32 v52, s52");
    out.line("v_mov_b32_e32 v53, s44");
    out.line("v_mov_b32_e32 v54, s53");
    out.line("v_mov_b32_e32 v55, 0");
    out.line("global_store_dword v8, v52, s[14:15]");
    out.line("global_store_dwordx4 v8, v[52:55], s[16:17]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_mov_b32 exec_lo, s57");
    out.line("s_endpgm");
    out.finish()
}

/// `v[22:23] += v{w}`.
fn accumulate_into_exclusive(out: &mut Source, w: u32) {
    out.line(&format!("v_add_co_u32 v22, vcc_lo, v22, v{w}"));
    out.line("v_add_co_ci_u32_e32 v23, vcc_lo, 0, v23, vcc_lo");
}
