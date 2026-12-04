// =============================================================================
// File: speculative_pick.rs
// Description: The speculative pick of one row of logits judging one drafted token (ABI 46 group 42): `SpeculativePickRepr::of_row` on the card, one workgroup of eight waves a row, the target's nucleus found exactly by a weighted radix select, the acceptance test and the residual draw in integers, so every answer is the host definition's bit for bit and a row's answer is a function of its own row, parameters and proposal alone.
// Example: kernel-forge speculative-pick backends/amd/asm/f32_speculative_pick_gfx1201_v1.s
// =============================================================================

//! **What this program answers is `tenta_device::plugin::repr::SpeculativePickRepr::of_row` for a
//! row with a draft token after it**, step for step. A run's last row (no draft token) and a
//! proposal the definition judges as none (its token not one of its weighted candidates) are the
//! plain draw, which `F32SampledPick` answers; the host builds this program's arguments only for a
//! proposal it judges.
//!
//! The definition needs three things the sampled pick never computes, and each is an integer:
//!
//! * **the nucleus itself**, `M_t` and membership: the shortest prefix of the ranking (`x`
//!   descending, the lower index first) whose weight reaches the target, cut at `k` under top-k.
//!   It is found by a weighted radix select: a first level buckets every weighted element by its
//!   `z = (x - peak) * scale` (`floor(-8 z)`, 249 buckets, monotone in `x`), every further level
//!   buckets the chosen bucket's elements by their ordered key (`255 - (key - lo) >> shift`), each
//!   bucket holding its weight, its count and its least and largest key; the chosen bucket is the
//!   last one in rank order whose first element is still inside the nucleus (the weight and count
//!   ranked before it below the target and the bound), found by one scan over the buckets. A bucket
//!   of one key is the boundary value `V*`; how many of its ties are inside is a binary search, and
//!   where only some are, a further select over their indices finds the last one inside, `I*`. An
//!   element is in the nucleus when its key is above `V*`, or equal and its index at most `I*`.
//! * **the acceptance test** `u V(x) M_t < W_t(x) M_d 2^64`, as a 160-bit product against a 96-bit
//!   one, on the scalar unit;
//! * **the residual draw** `max(0, W_t M_d - V M_t)` in the draw order `(i mod 256, i div 256)`:
//!   each thread sums `W_t` of its strided elements, multiplies by `M_d` and subtracts the
//!   candidates' corrections `min(W_t M_d, V M_t)` that fall in its list (at most sixteen, a
//!   function of the proposal); a 96-bit scan names the thread whose span holds the point, and a
//!   second scan over that thread's elements, four a thread, names the element.
//!
//! Every sum is a sum of integers and every weight the sampled pick's correctly rounded `f32`
//! arithmetic, so the order of the additions is free and the card answers the host's bits.
//!
//! **Arguments** (192 bytes): the row, its length, top-k, the scale, the mass, the seed, the
//! position, the selection word, the record, the draft token's lane (and the candidate count, which
//! the program does not need: a lane past it has no weight), then the sixteen candidate ids and the
//! sixteen drafter weights `V` (the proposal's nucleus weights, zero outside it). `M_d` is their sum.

use super::sampled_pick::{
    GOLDEN, THREADS, accumulate, barrier, multiply_constant, select_peak, split_mix64, target,
    weight,
};
use crate::asm::Source;

const WAVES: usize = THREADS / 32;
/// Strided blocks of the row loaded before any is waited on.
const UNROLL: usize = 8;
/// Elements of the drawn thread's own list one thread scans in the residual's second level: the
/// row may hold at most `THREADS * THREADS * CHUNK` elements (`SAMPLED_PICK_MOST_ELEMENTS`).
const CHUNK: usize = 4;
/// The proposal's candidates.
const CANDIDATE_LANES: u32 = 16;

/// The acceptance test's purpose word, high half (`SPECULATIVE_PURPOSE_ACCEPT = 2 << 32`).
const PURPOSE_ACCEPT: u32 = 2;
/// The residual draw's purpose word, high half (`SPECULATIVE_PURPOSE_RESIDUAL = 3 << 32`).
const PURPOSE_RESIDUAL: u32 = 3;

// ---- local memory ---------------------------------------------------------------------------------
/// The scans' 256 partials, three words each at a stride of sixteen bytes.
const SCAN: u32 = 0;
/// Each bucket's weight (sixty-four bits), count, least and largest key.
const HW: u32 = 4096;
const HC: u32 = 6144;
const HMIN: u32 = 7168;
const HMAX: u32 = 8192;
const TOTAL: u32 = 9216;
const CANDIDATES: u32 = 9224;
const BAD: u32 = 9228;
const CHOSEN: u32 = 9232;
const TSTAR: u32 = 9236;
const DRAWN: u32 = 9240;
const RESIDUAL: u32 = 9248;
/// Each wave's peak and its index.
const PEAKS: u32 = 9264;
/// The proposal's ids and weights, sixteen words each.
const IDS: u32 = 9328;
const VALS: u32 = 9392;
/// Each candidate's correction `min(W_t M_d, V M_t)`, three words at a stride of sixteen.
const DELTAS: u32 = 9456;
// Bytes of local memory the program uses: `DELTAS + 16 * 16`, 9,712 (`Program::F32SpeculativePick`'s
// group segment).

// ---- vector registers -----------------------------------------------------------------------------
// v0 the thread, v1 the thread times four, v[2:4] the running sums, v5 and v6 the peak and its
// index, v7 the bad flag, v8 zero, v9 an element's index, v10..v15 the weight's steps (v10 z, v15
// the weight), v16..v19 addresses, v[20:22] a thread's own sums, v[24:26] exclusive sums, v27 an
// element's key, v24 and v25 the key's scratch, v26 a bucket, v28..v31 scratch, v[32:39] the
// loaded bank, v40..v43 a chunk's values, v[44:46] a candidate's correction, v[48:59] a chunk's
// residuals.
const BANK: u32 = 32;

// ---- scalar registers -----------------------------------------------------------------------------
// s[4:5] the row, s6 its length, s7 top-k, s8 the scale, s9 the mass, s[10:11] the seed,
// s[12:13] the position, s[14:15] the word, s[16:17] the record, s18 the draft token's lane, s20
// the peak, s21 its index, s22 bad, s23..s27 the polynomial, s[32:33] the total, s[34:35] the
// target, s[36:37] the weight ranked before the subset, s38 the count ranked before it, s39 the
// count bound, s42 and s43 the subset's least and largest key (or index), s44 the candidates, s45
// the level's shift, s47 the chosen bucket, s[48:49] and s50 its weight and count, s51 the boundary
// key V*, s52 the last index inside I*, s53 the ties inside, s54 and s55 the sweep, s56..s67
// scratch, s[68:69] M_t, s70 the draft token, s71 V(x), s[72:73] M_d, s75 W_t(x), s[76:77] a draw,
// s[78:82] a product, s[84:86] the residual point, s87 a tie's weight, s88 the token, s89 the
// verdict, s90..s95 the tie search and the right side, s96..s100 a product, s102 and s103 scratch.

/// The program under construction, with the counter its unique labels are taken from.
struct Kernel {
    out: Source,
    labels: usize,
}

impl Kernel {
    fn line(&mut self, text: &str) {
        self.out.line(text);
    }

    fn label(&mut self, name: &str) {
        self.out.label(name);
    }

    fn comment(&mut self, text: &str) {
        self.out.comment(text);
    }

    fn fresh(&mut self, stem: &str) -> String {
        self.labels += 1;
        format!(".L{stem}_{}", self.labels)
    }
}

/// `v27` = the ordered key of the value in `v{x}`: a larger value a larger key, `-0` the key of
/// `+0` (the ranking holds them equal). Scratch `v24`, `v25`, `s56`.
fn key(k: &mut Kernel, x: u32) {
    k.line(&format!("v_cmp_eq_f32_e64 s56, 0, v{x}"));
    k.line(&format!("v_cndmask_b32_e64 v24, v{x}, 0, s56"));
    k.line("v_ashrrev_i32_e32 v25, 31, v24");
    k.line("v_or_b32_e32 v25, 0x80000000, v25");
    k.line("v_xor_b32_e32 v27, v24, v25");
}

/// `s56` = the lanes whose element (`v{x}`, `v9`) is in the nucleus: a key above `V*` (`s51`), or
/// equal at an index at most `I*` (`s52`). Leaves the key in `v27`. Scratch `s58`, `s59`.
fn member(k: &mut Kernel, x: u32) {
    key(k, x);
    k.line("v_cmp_lt_u32_e64 s56, s51, v27");
    k.line("v_cmp_eq_u32_e64 s59, s51, v27");
    k.line("v_cmp_ge_u32_e64 s58, s52, v9");
    k.line("s_and_b32 s59, s59, s58");
    k.line("s_or_b32 s56, s56, s59");
}

/// Adds the element whose bucket is `v26` and whose key (or index) is `v{ordered}` to the
/// histogram; its weight `v15` too where `weighted`.
fn record_bucket(k: &mut Kernel, ordered: u32, weighted: bool) {
    if weighted {
        k.line("v_lshlrev_b32_e32 v28, 3, v26");
        k.line("v_mov_b32_e32 v30, v15");
        k.line("v_mov_b32_e32 v31, 0");
        k.line(&format!("ds_add_u64 v28, v[30:31] offset:{HW}"));
    }
    k.line("v_lshlrev_b32_e32 v28, 2, v26");
    k.line("v_mov_b32_e32 v29, 1");
    k.line(&format!("ds_add_u32 v28, v29 offset:{HC}"));
    k.line(&format!("ds_min_u32 v28, v{ordered} offset:{HMIN}"));
    k.line(&format!("ds_max_u32 v28, v{ordered} offset:{HMAX}"));
}

#[derive(Clone, Copy)]
enum Sweep {
    /// The peak, its index and the bad flag.
    Peak,
    /// Every weighted element: the total into `v[2:3]`, the candidates into `v4`, and the first
    /// level's buckets by `z`.
    Level,
    /// The subset `s42 <= key <= s43` into buckets of its key.
    Keys,
    /// The ties of `V*` with an index in `s42..=s43` into buckets of their index.
    Ties,
    /// The weight inside the nucleus into `v[2:3]`.
    Members,
}

/// What one element (its value in `v{x}`, its index in `v9`) adds in a sweep.
fn element(k: &mut Kernel, sweep: Sweep, x: u32) {
    match sweep {
        Sweep::Peak => {
            select_peak(&mut k.out, x, 9);
            k.line(&format!("v_cmp_u_f32_e64 s56, v{x}, v{x}"));
            k.line(&format!("v_cmp_eq_f32_e64 s57, 0x7f800000, v{x}"));
            k.line("s_or_b32 s56, s56, s57");
            k.line("v_cndmask_b32_e64 v17, 0, 1, s56");
            k.line("v_or_b32_e32 v7, v7, v17");
        }
        Sweep::Level => {
            weight(&mut k.out, x);
            k.line("v_cmp_ne_u32_e64 s56, 0, v15");
            k.line("s_and_saveexec_b32 s57, s56");
            accumulate(&mut k.out, 15);
            k.line("v_add_nc_u32_e32 v4, 1, v4");
            k.line("v_mul_f32_e32 v26, -8.0, v10");
            k.line("v_floor_f32_e32 v26, v26");
            k.line("v_cvt_u32_f32_e32 v26, v26");
            key(k, x);
            record_bucket(k, 27, true);
            k.line("s_mov_b32 exec_lo, s57");
        }
        Sweep::Keys => {
            let skip = k.fresh("keys_skip");
            key(k, x);
            k.line("v_cmp_le_u32_e64 s56, s42, v27");
            k.line("v_cmp_ge_u32_e64 s59, s43, v27");
            k.line("s_and_b32 s56, s56, s59");
            k.line("s_and_saveexec_b32 s57, s56");
            k.line(&format!("s_cbranch_execz {skip}"));
            weight(&mut k.out, x);
            k.line("v_subrev_nc_u32_e32 v26, s42, v27");
            k.line("v_lshrrev_b32_e32 v26, s45, v26");
            k.line("v_sub_nc_u32_e32 v26, 255, v26");
            record_bucket(k, 27, true);
            k.label(&skip);
            k.line("s_mov_b32 exec_lo, s57");
        }
        Sweep::Ties => {
            let skip = k.fresh("ties_skip");
            key(k, x);
            k.line("v_cmp_eq_u32_e64 s56, s51, v27");
            k.line("v_cmp_le_u32_e64 s59, s42, v9");
            k.line("s_and_b32 s56, s56, s59");
            k.line("v_cmp_ge_u32_e64 s59, s43, v9");
            k.line("s_and_b32 s56, s56, s59");
            k.line("s_and_saveexec_b32 s57, s56");
            k.line(&format!("s_cbranch_execz {skip}"));
            k.line("v_subrev_nc_u32_e32 v26, s42, v9");
            k.line("v_lshrrev_b32_e32 v26, s45, v26");
            record_bucket(k, 9, false);
            k.label(&skip);
            k.line("s_mov_b32 exec_lo, s57");
        }
        Sweep::Members => {
            let skip = k.fresh("members_skip");
            member(k, x);
            k.line("s_and_saveexec_b32 s57, s56");
            k.line(&format!("s_cbranch_execz {skip}"));
            weight(&mut k.out, x);
            accumulate(&mut k.out, 15);
            k.label(&skip);
            k.line("s_mov_b32 exec_lo, s57");
        }
    }
}

/// One sweep over the row: element `i = b * 256 + thread` for every block `b`, eight blocks in
/// flight, then the last blocks one at a time under a mask.
fn sweep(k: &mut Kernel, name: &str, kind: Sweep) {
    let turn = k.fresh(&format!("{name}_turn"));
    let tail = k.fresh(&format!("{name}_tail"));
    let done = k.fresh(&format!("{name}_done"));
    k.line("s_mov_b32 s54, 0");
    k.label(&turn);
    k.line(&format!("s_add_u32 s55, s54, {}", UNROLL * THREADS));
    k.line("s_cmp_gt_u32 s55, s6");
    k.line(&format!("s_cbranch_scc1 {tail}"));
    for block in 0..UNROLL {
        k.line("v_add_nc_u32_e32 v16, s54, v0");
        k.line(&format!("v_add_nc_u32_e32 v16, {}, v16", block * THREADS));
        k.line("v_lshlrev_b32_e32 v16, 2, v16");
        k.line(&format!(
            "global_load_dword v{}, v16, s[4:5]",
            BANK + block as u32
        ));
    }
    k.line("s_waitcnt vmcnt(0)");
    for block in 0..UNROLL {
        k.line("v_add_nc_u32_e32 v9, s54, v0");
        k.line(&format!("v_add_nc_u32_e32 v9, {}, v9", block * THREADS));
        element(k, kind, BANK + block as u32);
    }
    k.line("s_mov_b32 s54, s55");
    k.line(&format!("s_branch {turn}"));
    k.label(&tail);
    k.line("s_cmp_ge_u32 s54, s6");
    k.line(&format!("s_cbranch_scc1 {done}"));
    k.line("v_add_nc_u32_e32 v9, s54, v0");
    k.line("v_cmp_gt_u32_e64 s60, s6, v9");
    k.line("s_and_saveexec_b32 s61, s60");
    k.line("v_lshlrev_b32_e32 v16, 2, v9");
    k.line(&format!("global_load_dword v{BANK}, v16, s[4:5]"));
    k.line("s_waitcnt vmcnt(0)");
    element(k, kind, BANK);
    k.line("s_mov_b32 exec_lo, s61");
    k.line(&format!("s_add_u32 s54, s54, {THREADS}"));
    k.line(&format!("s_branch {tail}"));
    k.label(&done);
}

/// **The inclusive scan of `v[2:4]` (a 96-bit integer) over the workgroup, in thread order**, in
/// place (Hillis and Steele over local memory, two barriers a step). Integers: the order of the
/// additions is free. Leaves `v16` the thread's scan slot. Scratch `v17`, `v[44:46]`, `s62`, `s63`.
fn scan(k: &mut Kernel) {
    k.line("v_lshlrev_b32_e32 v16, 4, v0");
    k.line(&format!("ds_store_b96 v16, v[2:4] offset:{SCAN}"));
    k.line("s_waitcnt lgkmcnt(0)");
    barrier(&mut k.out);
    let mut distance = 1;
    while distance < THREADS {
        k.line(&format!("v_cmp_le_u32_e64 s62, {distance}, v0"));
        k.line("s_and_saveexec_b32 s63, s62");
        k.line(&format!("v_subrev_nc_u32_e32 v17, {}, v16", distance * 16));
        k.line(&format!("ds_load_b96 v[44:46], v17 offset:{SCAN}"));
        k.line("s_waitcnt lgkmcnt(0)");
        k.line("s_mov_b32 exec_lo, s63");
        barrier(&mut k.out);
        k.line("s_and_saveexec_b32 s63, s62");
        k.line("v_add_co_u32 v2, vcc_lo, v2, v44");
        k.line("v_add_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo");
        k.line("v_add_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo");
        k.line(&format!("ds_store_b96 v16, v[2:4] offset:{SCAN}"));
        k.line("s_waitcnt lgkmcnt(0)");
        k.line("s_mov_b32 exec_lo, s63");
        barrier(&mut k.out);
        distance *= 2;
    }
}

/// `v[24:26] = v[2:4] - v[20:22]`: a thread's exclusive sum, from its inclusive one and its own.
fn exclusive(k: &mut Kernel) {
    k.line("v_sub_co_u32 v24, vcc_lo, v2, v20");
    k.line("v_sub_co_ci_u32_e32 v25, vcc_lo, v3, v21, vcc_lo");
    k.line("v_sub_co_ci_u32_e32 v26, vcc_lo, v4, v22, vcc_lo");
}

/// `s{dst}` = the lanes where the 96-bit `a < b`, each a list of three operands (low word first),
/// one side scalar or both vector. Scratch `s{scratch}`.
fn less96(k: &mut Kernel, dst: u32, scratch: u32, a: [&str; 3], b: [&str; 3]) {
    k.line(&format!("v_cmp_lt_u32_e64 s{dst}, {}, {}", a[0], b[0]));
    k.line(&format!("v_cmp_eq_u32_e64 s{scratch}, {}, {}", a[1], b[1]));
    k.line(&format!("s_and_b32 s{dst}, s{dst}, s{scratch}"));
    k.line(&format!("v_cmp_lt_u32_e64 s{scratch}, {}, {}", a[1], b[1]));
    k.line(&format!("s_or_b32 s{dst}, s{dst}, s{scratch}"));
    k.line(&format!("v_cmp_eq_u32_e64 s{scratch}, {}, {}", a[2], b[2]));
    k.line(&format!("s_and_b32 s{dst}, s{dst}, s{scratch}"));
    k.line(&format!("v_cmp_lt_u32_e64 s{scratch}, {}, {}", a[2], b[2]));
    k.line(&format!("s_or_b32 s{dst}, s{dst}, s{scratch}"));
}

/// `s{dst...}` = `s{a...} * s{b...}`, the product's low `dst.len()` words, exactly (every word
/// past them must be zero for the product to be the value). Scratch `s102`, `s103`.
fn multiply(k: &mut Kernel, a: &[u32], b: &[u32], dst: &[u32]) {
    for word in dst {
        k.line(&format!("s_mov_b32 s{word}, 0"));
    }
    for (i, ai) in a.iter().enumerate() {
        for (j, bj) in b.iter().enumerate() {
            let at = i + j;
            if at >= dst.len() {
                continue;
            }
            k.line(&format!("s_mul_i32 s102, s{ai}, s{bj}"));
            k.line(&format!("s_mul_hi_u32 s103, s{ai}, s{bj}"));
            k.line(&format!("s_add_u32 s{0}, s{0}, s102", dst[at]));
            for (step, word) in dst.iter().enumerate().skip(at + 1) {
                if step == at + 1 {
                    k.line(&format!("s_addc_u32 s{word}, s{word}, s103"));
                } else {
                    k.line(&format!("s_addc_u32 s{word}, s{word}, 0"));
                }
            }
        }
    }
}

/// `v{o0}, v{o1}, v{o2}` = `v{a} * s[{b}:{b}+1]`, a 32-bit by 64-bit product in three words.
/// Scratch `v{temp}`.
fn multiply_vector(k: &mut Kernel, a: u32, b: u32, out: [u32; 3], temp: u32) {
    let [o0, o1, o2] = out;
    k.line(&format!("v_mul_lo_u32 v{o0}, v{a}, s{b}"));
    k.line(&format!("v_mul_hi_u32 v{o1}, v{a}, s{b}"));
    k.line(&format!("v_mul_lo_u32 v{temp}, v{a}, s{}", b + 1));
    k.line(&format!("v_mul_hi_u32 v{o2}, v{a}, s{}", b + 1));
    k.line(&format!("v_add_co_u32 v{o1}, vcc_lo, v{o1}, v{temp}"));
    k.line(&format!(
        "v_add_co_ci_u32_e32 v{o2}, vcc_lo, 0, v{o2}, vcc_lo"
    ));
}

/// `s[76:77] = tenta_rng::counter_draw(seed, purpose << 32, position)`. Scratch `s62..s67`.
fn counter_draw(k: &mut Kernel, purpose: u32) {
    k.line("s_mov_b32 s76, s12");
    k.line("s_mov_b32 s77, s13");
    multiply_constant(&mut k.out, 76, GOLDEN);
    k.line("s_add_u32 s76, s76, s10");
    k.line("s_addc_u32 s77, s77, s11");
    k.line(&format!("s_add_u32 s77, s77, {purpose}"));
    split_mix64(&mut k.out, 76);
    k.line(&format!("s_xor_b32 s77, s77, {purpose}"));
    split_mix64(&mut k.out, 76);
}

/// Branches to `yes` when the unsigned `s{a} < s{b}` over as many words (low word first), to `no`
/// otherwise.
fn branch_less(k: &mut Kernel, a: &[u32], b: &[u32], yes: &str, no: &str) {
    for (word_a, word_b) in a.iter().zip(b).skip(1).rev() {
        k.line(&format!("s_cmp_lt_u32 s{word_a}, s{word_b}"));
        k.line(&format!("s_cbranch_scc1 {yes}"));
        k.line(&format!("s_cmp_gt_u32 s{word_a}, s{word_b}"));
        k.line(&format!("s_cbranch_scc1 {no}"));
    }
    k.line(&format!("s_cmp_lt_u32 s{}, s{}", a[0], b[0]));
    k.line(&format!("s_cbranch_scc1 {yes}"));
    k.line(&format!("s_branch {no}"));
}

/// **One level of the select**: after a sweep has filled the buckets (slot `t` the `t`-th in rank
/// order), every thread takes its slot's weight and count, the workgroup scans them, and the chosen
/// slot is the last non-empty one whose first element is inside the nucleus: the weight ranked
/// before it below the target (`s[34:35]`) and the count below the bound (`s39`). The weight and
/// count before the subset (`s[36:37]`, `s38`) move past the slots before it; `s[48:49]` and `s50`
/// are its weight and count, `s42` and `s43` its least and largest key (or index). The buckets are
/// cleared again for the next level.
fn choose(k: &mut Kernel) {
    k.line("s_waitcnt lgkmcnt(0)");
    barrier(&mut k.out);
    k.line("v_lshlrev_b32_e32 v16, 3, v0");
    k.line(&format!("ds_load_b64 v[2:3], v16 offset:{HW}"));
    k.line(&format!("ds_load_b32 v4, v1 offset:{HC}"));
    k.line("s_waitcnt lgkmcnt(0)");
    k.line("v_mov_b32_e32 v20, v2");
    k.line("v_mov_b32_e32 v21, v3");
    k.line("v_mov_b32_e32 v22, v4");
    scan(k);
    exclusive(k);
    k.comment("the slot's first element: the weight before it below the target, its count below the bound");
    k.line("v_add_co_u32 v28, vcc_lo, s36, v24");
    k.line("v_add_co_ci_u32_e32 v29, vcc_lo, s37, v25, vcc_lo");
    k.line("v_cmp_lt_u64_e64 s56, v[28:29], s[34:35]");
    k.line("v_add_nc_u32_e32 v30, s38, v26");
    k.line("v_cmp_gt_u32_e64 s59, s39, v30");
    k.line("s_and_b32 s56, s56, s59");
    k.line("v_cmp_ne_u32_e64 s59, 0, v22");
    k.line("s_and_b32 s56, s56, s59");
    k.line("s_and_saveexec_b32 s57, s56");
    k.line(&format!("ds_max_u32 v8, v0 offset:{CHOSEN}"));
    k.line("s_mov_b32 exec_lo, s57");
    k.line("s_waitcnt lgkmcnt(0)");
    barrier(&mut k.out);
    k.line(&format!("ds_load_b32 v17, v8 offset:{CHOSEN}"));
    k.line("s_waitcnt lgkmcnt(0)");
    k.line("v_readfirstlane_b32 s47, v17");
    k.line("s_lshl_b32 s56, s47, 4");
    k.line("v_mov_b32_e32 v17, s56");
    k.line(&format!("ds_load_b96 v[44:46], v17 offset:{SCAN}"));
    k.line("s_lshl_b32 s56, s47, 3");
    k.line("v_mov_b32_e32 v18, s56");
    k.line(&format!("ds_load_b64 v[28:29], v18 offset:{HW}"));
    k.line("s_lshl_b32 s56, s47, 2");
    k.line("v_mov_b32_e32 v19, s56");
    k.line(&format!("ds_load_b32 v30, v19 offset:{HC}"));
    k.line(&format!("ds_load_b32 v31, v19 offset:{HMIN}"));
    k.line(&format!("ds_load_b32 v23, v19 offset:{HMAX}"));
    k.line("s_waitcnt lgkmcnt(0)");
    k.line("v_readfirstlane_b32 s56, v44");
    k.line("v_readfirstlane_b32 s57, v45");
    k.line("v_readfirstlane_b32 s58, v46");
    k.line("v_readfirstlane_b32 s48, v28");
    k.line("v_readfirstlane_b32 s49, v29");
    k.line("v_readfirstlane_b32 s50, v30");
    k.line("v_readfirstlane_b32 s42, v31");
    k.line("v_readfirstlane_b32 s43, v23");
    k.comment("move past the slots before the chosen one");
    k.line("s_sub_u32 s56, s56, s48");
    k.line("s_subb_u32 s57, s57, s49");
    k.line("s_add_u32 s36, s36, s56");
    k.line("s_addc_u32 s37, s37, s57");
    k.line("s_sub_u32 s58, s58, s50");
    k.line("s_add_u32 s38, s38, s58");
    barrier(&mut k.out);
    clear_buckets(k);
    k.line("s_waitcnt lgkmcnt(0)");
    barrier(&mut k.out);
}

/// Every thread clears its own slot of the buckets, and the chosen word.
fn clear_buckets(k: &mut Kernel) {
    k.line("v_lshlrev_b32_e32 v16, 3, v0");
    k.line("v_mov_b32_e32 v18, 0");
    k.line("v_mov_b32_e32 v19, 0");
    k.line(&format!("ds_store_b64 v16, v[18:19] offset:{HW}"));
    k.line(&format!("ds_store_b32 v1, v18 offset:{HC}"));
    k.line(&format!("ds_store_b32 v1, v18 offset:{HMAX}"));
    k.line(&format!("ds_store_b32 v8, v18 offset:{CHOSEN}"));
    k.line("v_mov_b32_e32 v19, -1");
    k.line(&format!("ds_store_b32 v1, v19 offset:{HMIN}"));
}

/// `s45` = the least shift that puts `s43 - s42` below 256.
fn shift(k: &mut Kernel) {
    let again = k.fresh("shift");
    let done = k.fresh("shifted");
    k.line("s_sub_u32 s56, s43, s42");
    k.line("s_mov_b32 s45, 0");
    k.label(&again);
    k.line("s_lshr_b32 s57, s56, s45");
    k.line("s_cmp_gt_u32 s57, 255");
    k.line(&format!("s_cbranch_scc0 {done}"));
    k.line("s_add_u32 s45, s45, 1");
    k.line(&format!("s_branch {again}"));
    k.label(&done);
}

pub fn write() -> String {
    let mut k = Kernel {
        out: Source::new(
            "f32_speculative_pick_gfx1201_v1.s",
            "Project-owned gfx1201 speculative pick over a row of logits judging one drafted token (ABI 46 group 42): SpeculativePickRepr::of_row on the card, one workgroup of eight waves, the nucleus by an exact weighted radix select, the acceptance test and the residual draw in integers, the selection word and a sixteen-byte record.",
        ),
        labels: 0,
    };
    k.comment(
        "s[4:5] the row, s6 its length, s7 top-k, s8 the scale, s9 the mass, s[10:11] the seed,",
    );
    k.comment("s[12:13] the position, s[14:15] the selection word, s[16:17] the record, s18 the draft lane;");
    k.comment("the sixteen candidate ids at byte 64, their drafter weights at byte 128");
    k.line("s_load_dwordx16 s[4:19], s[0:1], 0x0");
    k.line("s_load_dwordx16 s[68:83], s[0:1], 0x40");
    k.line("s_load_dwordx16 s[84:99], s[0:1], 0x80");
    k.line("s_waitcnt lgkmcnt(0)");
    for (register, coefficient) in (23..).zip(super::sampled_pick::POLYNOMIAL) {
        k.line(&format!("s_mov_b32 s{register}, 0x{coefficient:08x}"));
    }
    k.line("v_lshlrev_b32_e32 v1, 2, v0");
    k.line("v_mov_b32_e32 v8, 0");
    k.comment("the candidates into lanes, M_d their weights' sum, x and V(x) the draft lane's");
    for lane in 0..CANDIDATE_LANES {
        k.line(&format!("v_writelane_b32 v41, s{}, {lane}", 68 + lane));
        k.line(&format!("v_writelane_b32 v42, s{}, {lane}", 84 + lane));
    }
    k.line("s_mov_b32 s72, 0");
    k.line("s_mov_b32 s73, 0");
    for lane in 0..CANDIDATE_LANES {
        k.line(&format!("s_add_u32 s72, s72, s{}", 84 + lane));
        k.line("s_addc_u32 s73, s73, 0");
    }
    k.line("v_readlane_b32 s70, v41, s18");
    k.line("v_readlane_b32 s71, v42, s18");
    k.comment("the accumulators and the buckets start empty, before any wave adds to them");
    k.line(&format!("v_cmp_gt_u32_e64 s56, {CANDIDATE_LANES}, v0"));
    k.line("s_and_saveexec_b32 s57, s56");
    k.line(&format!("ds_store_b32 v1, v41 offset:{IDS}"));
    k.line(&format!("ds_store_b32 v1, v42 offset:{VALS}"));
    k.line("s_mov_b32 exec_lo, s57");
    k.line("v_cmp_eq_u32_e64 s56, 0, v0");
    k.line("s_and_saveexec_b32 s57, s56");
    k.line("v_mov_b32_e32 v18, 0");
    k.line("v_mov_b32_e32 v19, 0");
    k.line(&format!("ds_store_b64 v8, v[18:19] offset:{TOTAL}"));
    k.line(&format!("ds_store_b32 v8, v18 offset:{BAD}"));
    k.line(&format!("ds_store_b32 v8, v18 offset:{CANDIDATES}"));
    k.line("s_mov_b32 exec_lo, s57");
    clear_buckets(&mut k);
    k.line("s_waitcnt lgkmcnt(0)");
    barrier(&mut k.out);

    k.comment("---- the peak, the lowest index holding it, and a NaN or +inf anywhere ----");
    k.line("v_mov_b32_e32 v5, 0xff800000");
    k.line("v_mov_b32_e32 v6, -1");
    k.line("v_mov_b32_e32 v7, 0");
    sweep(&mut k, "peak", Sweep::Peak);
    for step in [
        "quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf",
        "quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf",
        "row_half_mirror row_mask:0xf bank_mask:0xf",
        "row_mirror row_mask:0xf bank_mask:0xf",
    ] {
        k.line(&format!("v_mov_b32 v18, v5 {step}"));
        k.line(&format!("v_mov_b32 v19, v6 {step}"));
        select_peak(&mut k.out, 18, 19);
    }
    k.line("v_permlanex16_b32 v18, v5, 0, 0");
    k.line("v_permlanex16_b32 v19, v6, 0, 0");
    select_peak(&mut k.out, 18, 19);
    k.line(&format!("ds_or_b32 v8, v7 offset:{BAD}"));
    k.line("v_lshrrev_b32_e32 v16, 5, v0");
    k.line("v_lshlrev_b32_e32 v16, 3, v16");
    k.line("v_and_b32_e32 v17, 31, v0");
    k.line("v_cmp_eq_u32_e64 s56, 0, v17");
    k.line("s_and_saveexec_b32 s57, s56");
    k.line(&format!("ds_store_b64 v16, v[5:6] offset:{PEAKS}"));
    k.line("s_mov_b32 exec_lo, s57");
    k.line("s_waitcnt lgkmcnt(0)");
    barrier(&mut k.out);
    k.line("v_mov_b32_e32 v5, 0xff800000");
    k.line("v_mov_b32_e32 v6, -1");
    for wave in 0..WAVES as u32 {
        k.line(&format!(
            "ds_load_b64 v[18:19], v8 offset:{}",
            PEAKS + wave * 8
        ));
        k.line("s_waitcnt lgkmcnt(0)");
        select_peak(&mut k.out, 18, 19);
    }
    k.line(&format!("ds_load_b32 v7, v8 offset:{BAD}"));
    k.line("s_waitcnt lgkmcnt(0)");
    k.line("v_readfirstlane_b32 s20, v5");
    k.line("v_readfirstlane_b32 s21, v6");
    k.line("v_readfirstlane_b32 s22, v7");
    k.comment("a NaN or +inf anywhere, or no number above -inf: no token");
    k.line("s_mov_b32 s88, -1");
    k.line("s_mov_b32 s89, -1");
    k.line("s_mov_b32 s44, 0");
    k.line("s_cmp_lg_u32 s22, 0");
    k.line("s_cbranch_scc1 .Lanswer");
    k.line("s_cmp_eq_u32 s20, 0xff800000");
    k.line("s_cbranch_scc1 .Lanswer");

    k.comment("---- the first level: every weight, the total, the candidates, buckets by z ----");
    k.line("v_mov_b32_e32 v2, 0");
    k.line("v_mov_b32_e32 v3, 0");
    k.line("v_mov_b32_e32 v4, 0");
    sweep(&mut k, "level", Sweep::Level);
    k.line(&format!("ds_add_u64 v8, v[2:3] offset:{TOTAL}"));
    k.line(&format!("ds_add_u32 v8, v4 offset:{CANDIDATES}"));
    k.line("s_waitcnt lgkmcnt(0)");
    barrier(&mut k.out);
    k.line(&format!("ds_load_b64 v[18:19], v8 offset:{TOTAL}"));
    k.line(&format!("ds_load_b32 v17, v8 offset:{CANDIDATES}"));
    k.line("s_waitcnt lgkmcnt(0)");
    k.line("v_readfirstlane_b32 s32, v18");
    k.line("v_readfirstlane_b32 s33, v19");
    k.line("v_readfirstlane_b32 s44, v17");
    target(&mut k.out);
    k.comment("nothing ranked before the row's first element; the bound, or none");
    k.line("s_mov_b32 s36, 0");
    k.line("s_mov_b32 s37, 0");
    k.line("s_mov_b32 s38, 0");
    k.line("s_mov_b32 s39, s7");
    k.line("s_cmp_eq_u32 s7, 0");
    k.line("s_cselect_b32 s39, -1, s7");
    choose(&mut k);

    k.comment("---- further levels over the chosen bucket's keys, to one key ----");
    k.label(".Lrefine");
    k.line("s_cmp_eq_u32 s42, s43");
    k.line("s_cbranch_scc1 .Ltied");
    shift(&mut k);
    sweep(&mut k, "keys", Sweep::Keys);
    choose(&mut k);
    k.line("s_branch .Lrefine");

    k.comment("---- the boundary value V*: how many of its ties are inside ----");
    k.label(".Ltied");
    k.line("s_mov_b32 s51, s42");
    k.comment("the value back from its key, and its weight");
    k.line("s_and_b32 s56, s51, 0x80000000");
    k.line("s_cbranch_scc0 .Lnegative");
    k.line("s_xor_b32 s57, s51, 0x80000000");
    k.line("s_branch .Lvalued");
    k.label(".Lnegative");
    k.line("s_not_b32 s57, s51");
    k.label(".Lvalued");
    k.line("v_mov_b32_e32 v40, s57");
    weight(&mut k.out, 40);
    k.line("v_readfirstlane_b32 s87, v15");
    k.comment("the ties i in 0..c with W_above + i w* below the target: a binary search");
    k.line("s_mov_b32 s90, 1");
    k.line("s_mov_b32 s91, s50");
    k.label(".Lsearch");
    k.line("s_cmp_ge_u32 s90, s91");
    k.line("s_cbranch_scc1 .Lsearched");
    k.line("s_add_u32 s92, s90, s91");
    k.line("s_add_u32 s92, s92, 1");
    k.line("s_lshr_b32 s92, s92, 1");
    k.line("s_sub_u32 s93, s92, 1");
    k.line("s_mul_i32 s94, s93, s87");
    k.line("s_mul_hi_u32 s95, s93, s87");
    k.line("s_add_u32 s94, s94, s36");
    k.line("s_addc_u32 s95, s95, s37");
    branch_less(&mut k, &[94, 95], &[34, 35], ".Lbelow", ".Labove");
    k.label(".Lbelow");
    k.line("s_mov_b32 s90, s92");
    k.line("s_branch .Lsearch");
    k.label(".Labove");
    k.line("s_sub_u32 s91, s92, 1");
    k.line("s_branch .Lsearch");
    k.label(".Lsearched");
    k.comment("and under the bound; M_t is the weight before V* and the ties inside");
    k.line("s_sub_u32 s93, s39, s38");
    k.line("s_min_u32 s53, s90, s93");
    k.line("s_mul_i32 s68, s53, s87");
    k.line("s_mul_hi_u32 s69, s53, s87");
    k.line("s_add_u32 s68, s68, s36");
    k.line("s_addc_u32 s69, s69, s37");
    k.line("s_mov_b32 s52, -1");
    k.line("s_cmp_eq_u32 s53, s50");
    k.line("s_cbranch_scc1 .Lnucleus");
    k.comment("---- only some ties are inside: the last of them by index ----");
    k.line("s_mov_b32 s34, -1");
    k.line("s_mov_b32 s35, -1");
    k.line("s_add_u32 s39, s38, s53");
    k.line("s_mov_b32 s42, 0");
    k.line("s_sub_u32 s43, s6, 1");
    k.label(".Lindex");
    k.line("s_cmp_eq_u32 s42, s43");
    k.line("s_cbranch_scc1 .Lindexed");
    shift(&mut k);
    sweep(&mut k, "ties", Sweep::Ties);
    choose(&mut k);
    k.line("s_branch .Lindex");
    k.label(".Lindexed");
    k.line("s_mov_b32 s52, s42");

    k.comment("---- the draft token: W_t(x), and the acceptance test ----");
    k.label(".Lnucleus");
    k.line("v_mov_b32_e32 v9, s70");
    k.line("s_lshl_b32 s56, s70, 2");
    k.line("v_mov_b32_e32 v16, s56");
    k.line("global_load_dword v40, v16, s[4:5]");
    k.line("s_waitcnt vmcnt(0)");
    member(&mut k, 40);
    k.line("s_mov_b32 s60, s56");
    weight(&mut k.out, 40);
    k.line("v_cndmask_b32_e64 v15, 0, v15, s60");
    k.line("v_readfirstlane_b32 s75, v15");
    counter_draw(&mut k, PURPOSE_ACCEPT);
    k.comment(
        "u V(x) M_t, 160 bits, against W_t(x) M_d 2^64: words two to four against W_t(x) M_d",
    );
    multiply(&mut k, &[76, 77], &[71], &[96, 97, 98]);
    multiply(&mut k, &[96, 97, 98], &[68, 69], &[78, 79, 80, 81, 82]);
    multiply(&mut k, &[75], &[72, 73], &[92, 93, 94]);
    k.line("s_mov_b32 s88, s70");
    k.line("s_mov_b32 s89, 0");
    branch_less(
        &mut k,
        &[80, 81, 82],
        &[92, 93, 94],
        ".Lanswer",
        ".Lresidual",
    );

    k.comment("---- refused: each candidate's correction min(W_t M_d, V M_t) ----");
    k.label(".Lresidual");
    k.line(&format!("v_cmp_gt_u32_e64 s56, {CANDIDATE_LANES}, v0"));
    k.line("s_and_saveexec_b32 s57, s56");
    k.line(&format!("ds_load_b32 v9, v1 offset:{IDS}"));
    k.line(&format!("ds_load_b32 v41, v1 offset:{VALS}"));
    k.line("s_waitcnt lgkmcnt(0)");
    k.line("v_lshlrev_b32_e32 v16, 2, v9");
    k.line("global_load_dword v43, v16, s[4:5]");
    k.line("s_waitcnt vmcnt(0)");
    member(&mut k, 43);
    k.line("s_mov_b32 s60, s56");
    weight(&mut k.out, 43);
    k.line("v_cndmask_b32_e64 v15, 0, v15, s60");
    multiply_vector(&mut k, 15, 72, [48, 49, 50], 28);
    multiply_vector(&mut k, 41, 68, [51, 52, 53], 28);
    less96(&mut k, 60, 59, ["v48", "v49", "v50"], ["v51", "v52", "v53"]);
    k.line("v_cndmask_b32_e64 v44, v51, v48, s60");
    k.line("v_cndmask_b32_e64 v45, v52, v49, s60");
    k.line("v_cndmask_b32_e64 v46, v53, v50, s60");
    k.line("v_lshlrev_b32_e32 v16, 4, v0");
    k.line(&format!("ds_store_b96 v16, v[44:46] offset:{DELTAS}"));
    k.line("s_waitcnt lgkmcnt(0)");
    k.line("s_mov_b32 exec_lo, s57");
    barrier(&mut k.out);

    k.comment("---- each thread's residual: M_d times its weight inside, less its candidates' corrections ----");
    k.line("v_mov_b32_e32 v2, 0");
    k.line("v_mov_b32_e32 v3, 0");
    sweep(&mut k, "members", Sweep::Members);
    k.comment("v[2:4] = v[2:3] * s[72:73], three words");
    k.line("v_mul_lo_u32 v20, v2, s72");
    k.line("v_mul_hi_u32 v21, v2, s72");
    k.line("v_mul_hi_u32 v22, v2, s73");
    k.line("v_mul_lo_u32 v28, v2, s73");
    k.line("v_add_co_u32 v21, vcc_lo, v21, v28");
    k.line("v_add_co_ci_u32_e32 v22, vcc_lo, 0, v22, vcc_lo");
    k.line("v_mul_lo_u32 v28, v3, s72");
    k.line("v_add_co_u32 v21, vcc_lo, v21, v28");
    k.line("v_add_co_ci_u32_e32 v22, vcc_lo, 0, v22, vcc_lo");
    k.line("v_mul_hi_u32 v28, v3, s72");
    k.line("v_add_nc_u32_e32 v22, v22, v28");
    k.line("v_mul_lo_u32 v28, v3, s73");
    k.line("v_add_nc_u32_e32 v22, v22, v28");
    k.line("v_mov_b32_e32 v2, v20");
    k.line("v_mov_b32_e32 v3, v21");
    k.line("v_mov_b32_e32 v4, v22");
    for lane in 0..CANDIDATE_LANES {
        k.line(&format!("ds_load_b32 v17, v8 offset:{}", IDS + lane * 4));
        k.line(&format!(
            "ds_load_b96 v[44:46], v8 offset:{}",
            DELTAS + lane * 16
        ));
        k.line("s_waitcnt lgkmcnt(0)");
        k.line("v_and_b32_e32 v17, 255, v17");
        k.line("v_cmp_eq_u32_e64 s56, v17, v0");
        k.line("s_and_saveexec_b32 s57, s56");
        k.line("v_sub_co_u32 v2, vcc_lo, v2, v44");
        k.line("v_sub_co_ci_u32_e32 v3, vcc_lo, v3, v45, vcc_lo");
        k.line("v_sub_co_ci_u32_e32 v4, vcc_lo, v4, v46, vcc_lo");
        k.line("s_mov_b32 exec_lo, s57");
    }
    k.line("v_mov_b32_e32 v20, v2");
    k.line("v_mov_b32_e32 v21, v3");
    k.line("v_mov_b32_e32 v22, v4");
    scan(&mut k);
    exclusive(&mut k);
    k.comment("S, the last thread's inclusive sum; the point (u S) >> 64");
    k.line(&format!(
        "ds_load_b96 v[44:46], v8 offset:{}",
        SCAN + (THREADS as u32 - 1) * 16
    ));
    k.line("s_waitcnt lgkmcnt(0)");
    k.line("v_readfirstlane_b32 s78, v44");
    k.line("v_readfirstlane_b32 s79, v45");
    k.line("v_readfirstlane_b32 s80, v46");
    counter_draw(&mut k, PURPOSE_RESIDUAL);
    multiply(&mut k, &[76, 77], &[78, 79, 80], &[96, 97, 98, 99, 100]);
    k.line("s_mov_b32 s84, s98");
    k.line("s_mov_b32 s85, s99");
    k.line("s_mov_b32 s86, s100");
    k.comment("the thread whose span holds the point: excl <= point < incl");
    less96(&mut k, 60, 59, ["s84", "s85", "s86"], ["v2", "v3", "v4"]);
    less96(&mut k, 61, 59, ["s84", "s85", "s86"], ["v24", "v25", "v26"]);
    k.line("s_and_not1_b32 s60, s60, s61");
    k.line("s_and_saveexec_b32 s57, s60");
    k.line("v_sub_co_u32 v24, vcc_lo, s84, v24");
    k.line("v_sub_co_ci_u32_e32 v25, vcc_lo, s85, v25, vcc_lo");
    k.line("v_sub_co_ci_u32_e32 v26, vcc_lo, s86, v26, vcc_lo");
    k.line(&format!("ds_store_b32 v8, v0 offset:{TSTAR}"));
    k.line(&format!("ds_store_b96 v8, v[24:26] offset:{RESIDUAL}"));
    k.line("s_waitcnt lgkmcnt(0)");
    k.line("s_mov_b32 exec_lo, s57");
    barrier(&mut k.out);
    k.line(&format!("ds_load_b32 v17, v8 offset:{TSTAR}"));
    k.line(&format!("ds_load_b96 v[44:46], v8 offset:{RESIDUAL}"));
    k.line("s_waitcnt lgkmcnt(0)");
    k.line("v_readfirstlane_b32 s47, v17");
    k.line("v_readfirstlane_b32 s84, v44");
    k.line("v_readfirstlane_b32 s85, v45");
    k.line("v_readfirstlane_b32 s86, v46");

    k.comment("---- that thread's elements, four a thread in order: each one's residual ----");
    k.line("v_mov_b32_e32 v2, 0");
    k.line("v_mov_b32_e32 v3, 0");
    k.line("v_mov_b32_e32 v4, 0");
    for chunk in 0..CHUNK as u32 {
        let r = 48 + 3 * chunk;
        let value = 40 + chunk;
        k.line(&format!("v_mov_b32_e32 v{r}, 0"));
        k.line(&format!("v_mov_b32_e32 v{}, 0", r + 1));
        k.line(&format!("v_mov_b32_e32 v{}, 0", r + 2));
        element_index(&mut k, chunk);
        k.line("v_cmp_gt_u32_e64 s60, s6, v9");
        k.line("s_and_saveexec_b32 s61, s60");
        k.line("v_lshlrev_b32_e32 v16, 2, v9");
        k.line(&format!("global_load_dword v{value}, v16, s[4:5]"));
        k.line("s_waitcnt vmcnt(0)");
        member(&mut k, value);
        k.line("s_mov_b32 s62, s56");
        weight(&mut k.out, value);
        k.line("v_cndmask_b32_e64 v15, 0, v15, s62");
        multiply_vector(&mut k, 15, 72, [r, r + 1, r + 2], 28);
        for lane in 0..CANDIDATE_LANES {
            k.line(&format!("ds_load_b32 v17, v8 offset:{}", IDS + lane * 4));
            k.line(&format!(
                "ds_load_b96 v[44:46], v8 offset:{}",
                DELTAS + lane * 16
            ));
            k.line("s_waitcnt lgkmcnt(0)");
            k.line("v_cmp_eq_u32_e64 s56, v17, v9");
            k.line("s_and_saveexec_b32 s59, s56");
            k.line(&format!("v_sub_co_u32 v{r}, vcc_lo, v{r}, v44"));
            k.line(&format!(
                "v_sub_co_ci_u32_e32 v{}, vcc_lo, v{}, v45, vcc_lo",
                r + 1,
                r + 1
            ));
            k.line(&format!(
                "v_sub_co_ci_u32_e32 v{}, vcc_lo, v{}, v46, vcc_lo",
                r + 2,
                r + 2
            ));
            k.line("s_mov_b32 exec_lo, s59");
        }
        k.line("s_mov_b32 exec_lo, s61");
        k.line(&format!("v_add_co_u32 v2, vcc_lo, v2, v{r}"));
        k.line(&format!(
            "v_add_co_ci_u32_e32 v3, vcc_lo, v3, v{}, vcc_lo",
            r + 1
        ));
        k.line(&format!(
            "v_add_co_ci_u32_e32 v4, vcc_lo, v4, v{}, vcc_lo",
            r + 2
        ));
    }
    k.line("v_mov_b32_e32 v20, v2");
    k.line("v_mov_b32_e32 v21, v3");
    k.line("v_mov_b32_e32 v22, v4");
    scan(&mut k);
    exclusive(&mut k);
    less96(&mut k, 60, 59, ["s84", "s85", "s86"], ["v2", "v3", "v4"]);
    less96(&mut k, 61, 59, ["s84", "s85", "s86"], ["v24", "v25", "v26"]);
    k.line("s_and_not1_b32 s60, s60, s61");
    k.line("s_and_saveexec_b32 s57, s60");
    k.comment("the first of its four at which the running residual passes the point");
    k.line("v_mov_b32_e32 v30, -1");
    for chunk in 0..CHUNK as u32 {
        let r = 48 + 3 * chunk;
        k.line(&format!("v_add_co_u32 v24, vcc_lo, v24, v{r}"));
        k.line(&format!(
            "v_add_co_ci_u32_e32 v25, vcc_lo, v25, v{}, vcc_lo",
            r + 1
        ));
        k.line(&format!(
            "v_add_co_ci_u32_e32 v26, vcc_lo, v26, v{}, vcc_lo",
            r + 2
        ));
        less96(&mut k, 58, 59, ["s84", "s85", "s86"], ["v24", "v25", "v26"]);
        k.line("v_cmp_eq_u32_e64 s59, -1, v30");
        k.line("s_and_b32 s58, s58, s59");
        element_index(&mut k, chunk);
        k.line("v_cndmask_b32_e64 v30, v30, v9, s58");
    }
    k.line(&format!("ds_store_b32 v8, v30 offset:{DRAWN}"));
    k.line("s_waitcnt lgkmcnt(0)");
    k.line("s_mov_b32 exec_lo, s57");
    barrier(&mut k.out);
    k.line(&format!("ds_load_b32 v17, v8 offset:{DRAWN}"));
    k.line("s_waitcnt lgkmcnt(0)");
    k.line("v_readfirstlane_b32 s88, v17");
    k.line("s_mov_b32 s89, 1");

    k.comment("---- one thread writes the word and the record ----");
    k.label(".Lanswer");
    k.line("v_cmp_eq_u32_e64 s56, 0, v0");
    k.line("s_and_saveexec_b32 s57, s56");
    k.line("v_mov_b32_e32 v52, s88");
    k.line("v_mov_b32_e32 v53, s89");
    k.line("v_mov_b32_e32 v54, s44");
    k.line("v_mov_b32_e32 v55, 0");
    k.line("global_store_dword v8, v52, s[14:15]");
    k.line("global_store_dwordx4 v8, v[52:55], s[16:17]");
    k.line("s_waitcnt vmcnt(0)");
    k.line("s_mov_b32 exec_lo, s57");
    k.line("s_endpgm");
    k.out.finish()
}

/// `v9` = the element of the drawn thread (`s47`) at place `4 * thread + chunk` of its list.
fn element_index(k: &mut Kernel, chunk: u32) {
    k.line(&format!(
        "v_lshlrev_b32_e32 v9, {}, v0",
        (THREADS * CHUNK).trailing_zeros()
    ));
    k.line("v_add_nc_u32_e32 v9, s47, v9");
    if chunk > 0 {
        k.line(&format!(
            "v_add_nc_u32_e32 v9, {}, v9",
            chunk as usize * THREADS
        ));
    }
}

#[cfg(test)]
mod tests {
    //! **The program on the wave interpreter against the one definition**, bit for bit: every
    //! record (token, verdict, candidates) and selection word is `SpeculativePickRepr::of_row`'s,
    //! over rows built to break a program that is wrong about the nucleus (ties straddling its
    //! boundary by value and by index, a top-k cut inside a run of equal values, signed zeros, a
    //! flat row, one peaked row), under parameter sets from a single token to the whole row, with
    //! proposals that are kept, refused into the residual, and a drafter equal to the target. The
    //! sampled pick program runs on the same interpreter against `SampledPickRepr::of_row` first, so
    //! the interpreter's new instructions are held to a program already proven on the card.
    use super::super::wave::Grid;
    use tenta_device::plugin::repr::{
        DRAFT_PROPOSAL_LANES, DraftProposalRepr, SPECULATIVE_KEPT, SPECULATIVE_RESIDUAL,
        SampledPickRepr, SamplingParamsRepr, SpeculativePickRepr,
    };

    const ROW: usize = 4_096;
    const WORD: usize = 256;
    const RECORD: usize = 272;

    struct Stir(u64);

    impl Stir {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 17
        }

        fn unit(&mut self) -> f32 {
            (self.next() % 1_000_000) as f32 / 1_000_000.0
        }
    }

    fn put(memory: &mut [u8], at: usize, value: u64) {
        memory[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }

    fn word(memory: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(memory[at..at + 4].try_into().expect("four bytes"))
    }

    fn memory_with(row: &[f32]) -> Vec<u8> {
        let mut memory = vec![0_u8; ROW + row.len() * 4 + 64];
        for (index, value) in row.iter().enumerate() {
            memory[ROW + 4 * index..ROW + 4 * index + 4].copy_from_slice(&value.to_le_bytes());
        }
        memory
    }

    fn common(memory: &mut [u8], row: &[f32], params: &SamplingParamsRepr) {
        let pair = |low: u32, high: u32| u64::from(low) | (u64::from(high) << 32);
        put(memory, 0, ROW as u64);
        put(memory, 8, pair(row.len() as u32, params.top_k));
        put(memory, 16, pair(params.scale().to_bits(), params.mass()));
        put(memory, 24, params.seed);
        put(memory, 32, params.position);
        put(memory, 40, WORD as u64);
        put(memory, 48, RECORD as u64);
    }

    /// The program's arguments for `proposal`, or `None` where the definition judges it as no
    /// proposal (the plain draw): the drafter's weights by lane, and the draft token's lane.
    fn judged(
        memory: &mut [u8],
        proposal: &DraftProposalRepr,
        params: &SamplingParamsRepr,
    ) -> bool {
        let Some((weights, _)) = proposal.weights(params) else {
            return false;
        };
        let count = (proposal.count as usize).min(DRAFT_PROPOSAL_LANES);
        let Some(lane) = proposal.ids[..count]
            .iter()
            .position(|id| *id == proposal.token)
        else {
            return false;
        };
        if weights[lane] == 0 {
            return false;
        }
        put(memory, 56, lane as u64 | ((count as u64) << 32));
        for at in 0..DRAFT_PROPOSAL_LANES {
            let (id, weight) = if at < count {
                (proposal.ids[at], weights[at])
            } else {
                (0, 0)
            };
            memory[64 + 4 * at..68 + 4 * at].copy_from_slice(&id.to_le_bytes());
            memory[128 + 4 * at..132 + 4 * at].copy_from_slice(&weight.to_le_bytes());
        }
        true
    }

    fn rows() -> Vec<(&'static str, Vec<f32>)> {
        let mut stir = Stir(0x5eed_5a3d);
        let model = |length: usize, spread: f32, stir: &mut Stir| {
            let mut row: Vec<f32> = (0..length).map(|_| (stir.unit() - 0.5) * spread).collect();
            for lead in 0..6 {
                let at = (stir.next() as usize) % length;
                row[at] = 6.0 - lead as f32 * 0.5 + stir.unit() * 0.1;
            }
            row
        };
        let mut rows = vec![
            ("model", model(3_000, 12.0, &mut stir)),
            ("model-wide", model(4_097, 3.0, &mut stir)),
            ("flat", vec![0.5_f32; 2_049]),
        ];
        // a boundary inside a run of ties: one peak, 900 equal values, the rest far below
        let mut tied = vec![-40.0_f32; 2_600];
        tied[1_234] = 1.5;
        for at in (7..2_600).step_by(3).take(900) {
            tied[at] = 1.0;
        }
        rows.push(("tied-run", tied));
        let mut levels: Vec<f32> = (0..3_333)
            .map(|_| match stir.next() % 97 {
                0 | 1 => f32::NEG_INFINITY,
                word => (word % 9) as f32 * 0.25,
            })
            .collect();
        levels[123] = 2.0;
        rows.push(("levels", levels));
        let mut zeros = vec![-0.0_f32; 1_500];
        for at in [5, 999, 1_100] {
            zeros[at] = 0.0;
        }
        zeros[17] = -1.0;
        rows.push(("signed-zeros", zeros));
        let mut peaked = model(2_500, 2.0, &mut stir);
        peaked[77] = 40.0;
        rows.push(("peaked", peaked));
        let mut nan = model(1_000, 4.0, &mut stir);
        nan[501] = f32::NAN;
        rows.push(("nan", nan));
        rows.push(("negative-infinity", vec![f32::NEG_INFINITY; 777]));
        rows.push(("long", model(20_000, 10.0, &mut stir)));
        rows
    }

    fn parameters() -> Vec<SamplingParamsRepr> {
        [
            (1.0_f32, 0.95_f32, 20_u32),
            (0.7, 0.8, 20),
            (1.0, 1.0, 0),
            (1.0, 0.95, 1),
            (1.5, 0.5, 40),
            (2.0, 0.99, 0),
            (0.1, 0.95, 0),
            (1.0, 1.0e-6, 0),
            (1.0, 0.9, 400),
        ]
        .iter()
        .enumerate()
        .map(|(at, (temperature, top_p, top_k))| SamplingParamsRepr {
            temperature: *temperature,
            top_p: *top_p,
            top_k: *top_k,
            soft_cap: 0.0,
            seed: 0x1234_5678_9abc_def0 ^ (at as u64 * 0x9e37),
            position: 8_191 + at as u64,
        })
        .collect()
    }

    /// Proposals for `row`: a drafter close to the target (its top sixteen, perturbed), one equal
    /// to it on its top sixteen, and a point mass on a token far down the ranking.
    fn proposals(
        row: &[f32],
        params: &SamplingParamsRepr,
        stir: &mut Stir,
    ) -> Vec<DraftProposalRepr> {
        let mut order: Vec<usize> = (0..row.len()).filter(|i| row[*i].is_finite()).collect();
        order.sort_by(|a, b| {
            row[*b]
                .partial_cmp(&row[*a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(b))
        });
        let top: Vec<u32> = order.iter().take(16).map(|i| *i as u32).collect();
        if top.is_empty() {
            return vec![DraftProposalRepr::point(0)];
        }
        let exact: Vec<f32> = top.iter().map(|i| row[*i as usize]).collect();
        let perturbed: Vec<f32> = exact
            .iter()
            .map(|value| value + (stir.unit() - 0.5) * 2.0)
            .collect();
        let mut list = Vec::new();
        for scores in [&perturbed, &exact] {
            for counter in 0..3 {
                let at = params.at_row(counter * 7);
                if let Some(record) = DraftProposalRepr::drawn(&top, scores, &at) {
                    list.push(record);
                }
            }
        }
        let far = order[order.len() * 2 / 3] as u32;
        list.push(DraftProposalRepr::point(far));
        list.push(DraftProposalRepr::point(top[0]));
        if let Some(second) = top.get(1) {
            list.push(DraftProposalRepr::point(*second));
        }
        list
    }

    #[test]
    fn the_sampled_pick_program_on_the_interpreter_is_of_row() {
        let source = super::super::sampled_pick::write();
        for (name, row) in rows().iter().take(6) {
            for params in parameters().iter().take(5) {
                let mut memory = memory_with(row);
                common(&mut memory, row, params);
                let mut grid = Grid::new(memory);
                grid.dispatch(&source, 256, 1, 0);
                let record = SampledPickRepr {
                    token: word(&grid.memory, RECORD),
                    candidates: word(&grid.memory, RECORD + 4),
                    draws: word(&grid.memory, RECORD + 8),
                    reserved: word(&grid.memory, RECORD + 12),
                };
                assert_eq!(
                    record,
                    SampledPickRepr::of_row(row, params),
                    "{name} {params:?}"
                );
            }
        }
    }

    #[test]
    fn the_speculative_pick_program_on_the_interpreter_is_of_row() {
        let source = super::write();
        let mut stir = Stir(91);
        let (mut kept, mut residual, mut checked) = (0, 0, 0);
        for (name, row) in rows() {
            for params in parameters() {
                for proposal in proposals(&row, &params, &mut stir) {
                    let mut memory = memory_with(&row);
                    common(&mut memory, &row, &params);
                    if !judged(&mut memory, &proposal, &params) {
                        continue;
                    }
                    let mut grid = Grid::new(memory);
                    grid.dispatch(&source, 256, 1, 0);
                    let record = SpeculativePickRepr {
                        token: word(&grid.memory, RECORD),
                        verdict: word(&grid.memory, RECORD + 4),
                        candidates: word(&grid.memory, RECORD + 8),
                        reserved: word(&grid.memory, RECORD + 12),
                    };
                    let expected = SpeculativePickRepr::of_row(&row, &params, Some(&proposal));
                    assert_eq!(
                        record,
                        expected,
                        "{name} params {params:?} proposal {} of {:?}",
                        proposal.token,
                        &proposal.ids[..proposal.count as usize]
                    );
                    assert_eq!(word(&grid.memory, WORD), expected.token, "{name} word");
                    kept += usize::from(expected.verdict == SPECULATIVE_KEPT);
                    residual += usize::from(expected.verdict == SPECULATIVE_RESIDUAL);
                    checked += 1;
                }
            }
        }
        println!(
            "speculative-pick interpreter: {checked} records, {kept} kept, {residual} residual"
        );
        assert!(
            kept > 20 && residual > 20,
            "kept {kept} residual {residual}"
        );
    }
}
