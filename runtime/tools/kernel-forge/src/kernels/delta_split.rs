// =============================================================================
// File: delta_split.rs
// Description: The gated delta rule of a prompt on the matrix unit with every product near single precision (owner decision of 2026-12-10, ADR-0050 amendment of 2026-12-10, plan role `delta-rule-product`): chunks of sixteen tokens, each single-precision operand split into two bfloat16 halves and every product the three matrix instructions hi·hi, hi·lo and lo·hi accumulated in single precision, as llama.cpp's gated_delta_net_cm; the chunk's triangular solve and its output in single precision on the vector unit.
// Example: kernel-forge delta-split backends/amd/asm/delta_split_gfx1201_v1.s
// =============================================================================

//! **The recurrence** is `DeltaChunked`'s over a chunk of `C = 16` tokens with keys `K`, queries
//! `Q`, values `V`, log-decays `a`, write strengths `β`, their running sum `c_t = Σ_{s≤t} a_s` and
//! the state `S` (`[value][key]`) entering the chunk:
//!
//! - `L[t][s] = (K_t · K_s) e^{c_t - c_s}` for `s < t`, `M[t][s] = (Q_t · K_s) e^{c_t - c_s}` for
//!   `s ≤ t` (the grams);
//! - `R_t = V_t - e^{c_t} S K_t` and `d_t = β_t (R_t - Σ_{s<t} L[t][s] d_s)` (the solve);
//! - `O_t = e^{c_t} S Q_t + Σ_{s≤t} M[t][s] d_s` (the output);
//! - `S ← e^{c_last} S + Σ_t (d_t e^{c_last - c_t}) K_tᵀ` (the state the next chunk reads).
//!
//! **The products.** Every matrix product — the grams, the projections `K Sᵀ` and `Q Sᵀ`, the
//! update — is `v_wmma_f32_16x16x16_bf16` three times: an `f32` operand `x` is `hi = bf16(x)` and
//! `lo = bf16(x - hi)`, both rounded to nearest even, and `A B ≈ A_lo B_hi + A_hi B_lo + A_hi B_hi`
//! in single-precision accumulators (llama.cpp's `gated_delta_net_cm`, about sixteen significant
//! bits a product). The solve and the output's `M d` are single-precision fused multiply-adds.
//! Lossy against `DeltaChunked`, whose every product is `f32`.
//!
//! **The workgroup.** Eight waves answer 64 of a head's 128 values for the whole prompt, so a head
//! is two workgroups as `DeltaChunked`'s is and the dispatch is the same. The state's 128 × 64
//! (`Sᵀ`, thirty-two 16×16 tiles, four a wave) lives in accumulators from the first chunk to the
//! last and reaches memory once. A chunk is three barriers:
//!
//! 1. waves 0-3 project the chunk's keys and queries through their value tile of the state, waves
//!    6 and 7 the two grams, which they decay, mask and leave in single precision;
//! 2. waves 0-3 solve their tile's sixteen tokens in registers (each lane one value, the two
//!    halves of a wave the chunk's two halves, crossing by `v_permlanex16_b32`), write its outputs
//!    and the decayed corrections;
//! 3. every wave updates its four state tiles and writes them back as halves for the next chunk,
//!    whose keys, queries and coefficients were loaded while this one ran.
//!
//! Arguments: `DeltaChunked`'s (`delta_arguments`). Grid: two workgroups a value head.

use crate::asm::{LOG2E, Source};

/// Tokens a chunk holds.
pub const CHUNK: usize = 16;
/// Workgroups a value head is cut into, each answering `128 / SLICES` values: `DeltaChunked`'s
/// grid, so the two programs are dispatched alike.
pub const SLICES: usize = 2;
const WIDTH: usize = 128;
const VALUES: usize = WIDTH / SLICES;

// ---- the group segment -------------------------------------------------------------------
/// A row of 128 halves, padded so sixteen lanes reading sixteen rows at one column land on
/// different banks.
const ROW: usize = WIDTH * 2 + 16;
const KH: usize = 0;
const KL: usize = KH + CHUNK * ROW;
const QH: usize = KL + CHUNK * ROW;
const QL: usize = QH + CHUNK * ROW;
/// The state as halves, `[value][key]`, 256 bytes a row unpadded: the sixteen-byte piece `c` of
/// row `v` stands at piece `c ^ (v % 16)`, which keeps the reads apart as a pad would.
const SH: usize = QL + CHUNK * ROW;
const SL: usize = SH + VALUES * WIDTH * 2;
/// The keys transposed, `[key][token]`, 32 bytes a row.
const KTH: usize = SL + VALUES * WIDTH * 2;
const KTL: usize = KTH + WIDTH * CHUNK * 2;
/// The decayed corrections, `[value][token]`, 32 bytes a row.
const DH: usize = KTL + WIDTH * CHUNK * 2;
const DL: usize = DH + VALUES * CHUNK * 2;
/// The two decayed and masked grams in single precision, `[token][token]`.
const LF: usize = DL + VALUES * CHUNK * 2;
const PF: usize = LF + CHUNK * CHUNK * 4;
/// The raw decays wave zero sums.
const RAW: usize = PF + CHUNK * CHUNK * 4;
/// Two sets of coefficients, a chunk's and the next one's: the running decay, its exponential,
/// the exponential to the chunk's end, the strength, and the chunk's whole decay.
const COEF: usize = RAW + CHUNK * 4;
const C_OFF: usize = 0;
const EC_OFF: usize = 64;
const ED_OFF: usize = 128;
const BETA_OFF: usize = 192;
const LAST_OFF: usize = 256;
const COEF_SET: usize = 272;
/// The group segment the program declares.
pub const GROUP_SEGMENT: usize = (COEF + 2 * COEF_SET).next_multiple_of(256);
const _: () = assert!(GROUP_SEGMENT <= 65_536);
const _: () = assert!(SL - SH == 16_384 && KTL - KTH == 4096 && DL - DH == 2048);

// ---- registers ---------------------------------------------------------------------------
const ST: usize = 8;
const KHP: usize = 40;
const KLP: usize = 44;
const QHP: usize = 48;
const QLP: usize = 52;
const KR: usize = 56;
const QR: usize = 64;
const DR: usize = 72;
const BR: usize = 73;
const VR: usize = 74;
const ACC1: usize = 82;
const ACC2: usize = 90;
const BANK: [usize; 2] = [98, 122];
/// The solve's: the corrections, the other half's corrections, the gram rows, the coefficients.
const DV: usize = 98;
const XV: usize = 106;
const ROWS: usize = 114;
const RECT: usize = 178;
const EC: usize = 194;
const ED: usize = 202;
const BETA: usize = 210;
/// The update's operands.
const UB: usize = 98;
const UA: usize = 106;
/// The split's scratch.
const SPLIT: usize = 218;
/// Per-thread addresses, fixed for the whole program.
const A_ROW: usize = 223; // r * ROW + 16h
const A_STAGE: usize = 224; // A_ROW + 32w
const A_SS: usize = 225; // SH + (16 vt + r) * 256
const A_KT: usize = 226; // kc * 256 + 2r
const A_COL: usize = 227; // s21 + kc * 8
const A_VAL: usize = 228; // s27 + 16 vt + r
const A_D: usize = 229; // DH + (16 vt + r) * 32 + 16h
const A_STATE: usize = 230; // the state's place in memory
const EIGHT_H: usize = 231; // 8h
const M16: usize = 232; // 16 (h ^ r)
const A_HALF: usize = 233; // 32h
const T0: usize = 234;
const T1: usize = 235;
const T2: usize = 236;
const T3: usize = 237;
/// The highest register the program names.
pub const REGISTERS: usize = 238;

fn st(tile: usize) -> usize {
    ST + 8 * tile
}

fn wmma(out: &mut Source, target: usize, a: usize, b: usize) {
    out.line(&format!(
        "v_wmma_f32_16x16x16_bf16 v[{target}:{}], v[{a}:{}], v[{b}:{}], v[{target}:{}]",
        target + 7,
        a + 3,
        b + 3,
        target + 7
    ));
}

fn barrier(out: &mut Source) {
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
}

/// Eight singles at `from` as eight bfloat16 halves in four registers at `hi` and the eight
/// remainders `x - hi` in four at `lo`, each rounded to nearest even by its integer bits.
fn split8(out: &mut Source, from: usize, hi: usize, lo: usize) {
    let (h0, l0, h1, l1, t) = (SPLIT, SPLIT + 1, SPLIT + 2, SPLIT + 3, SPLIT + 4);
    for pair in 0..4 {
        for (x, h, l) in [(from + 2 * pair, h0, l0), (from + 2 * pair + 1, h1, l1)] {
            out.line(&format!("v_bfe_u32 v{t}, v{x}, 16, 1"));
            out.line(&format!("v_add3_u32 v{h}, v{x}, 0x7fff, v{t}"));
            out.line(&format!("v_and_b32 v{t}, 0xffff0000, v{h}"));
            out.line(&format!("v_sub_f32 v{t}, v{x}, v{t}"));
            out.line(&format!("v_bfe_u32 v{l}, v{t}, 16, 1"));
            out.line(&format!("v_add3_u32 v{l}, v{t}, 0x7fff, v{l}"));
        }
        out.line(&format!(
            "v_perm_b32 v{}, v{h1}, v{h0}, 0x7060302",
            hi + pair
        ));
        out.line(&format!(
            "v_perm_b32 v{}, v{l1}, v{l0}, 0x7060302",
            lo + pair
        ));
    }
}

/// The four state tiles as halves into `SH`/`SL[value][key]`, each piece at its swizzled place:
/// key tile `kt = s42 + tile`, value row `16 vt + r`, piece `(2 kt + h) ^ r`.
fn write_state_halves(out: &mut Source) {
    for tile in 0..4 {
        split8(out, st(tile), KHP, KLP);
        out.line(&format!("s_add_u32 s45, s42, {tile}"));
        out.line("s_lshl_b32 s45, s45, 5");
        out.line(&format!("v_xor_b32 v{T0}, s45, v{M16}"));
        out.line(&format!("v_add_u32 v{T0}, v{A_SS}, v{T0}"));
        out.line(&format!("ds_store_b128 v{T0}, v[{KHP}:{}]", KHP + 3));
        out.line(&format!(
            "ds_store_b128 v{T0}, v[{KLP}:{}] offset:{}",
            KLP + 3,
            SL - SH
        ));
    }
}

/// The keys, queries and coefficients of the chunk at `s44`, every wave alike (six loads).
fn fetch_keys(out: &mut Source) {
    out.line(&format!("v_add_u32 v{T0}, s44, v2"));
    out.line(&format!("v_min_u32 v{T0}, s23, v{T0}"));
    out.line(&format!("v_mul_lo_u32 v{T0}, s30, v{T0}"));
    out.line(&format!("v_add_u32 v{T0}, v{A_COL}, v{T0}"));
    out.line(&format!("v_lshlrev_b32 v{T0}, 2, v{T0}"));
    for (base, register) in [("s[12:13]", KR), ("s[8:9]", QR)] {
        for half in 0..2 {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{T0}, {base} offset:{}",
                register + 4 * half,
                register + 4 * half + 3,
                16 * half
            ));
        }
    }
    out.line(&format!("v_add_u32 v{T1}, s44, v1"));
    out.line(&format!("v_min_u32 v{T1}, s23, v{T1}"));
    out.line(&format!("v_mul_lo_u32 v{T1}, s32, v{T1}"));
    out.line(&format!("v_add_u32 v{T1}, s20, v{T1}"));
    out.line(&format!("v_lshlrev_b32 v{T1}, 2, v{T1}"));
    out.line(&format!("global_load_dword v{DR}, v{T1}, s[16:17]"));
    out.line(&format!("global_load_dword v{BR}, v{T1}, s[18:19]"));
}

/// The values of this lane's tile for the chunk at `s44`: rows `8h + e`, column `A_VAL` (eight
/// loads; waves 4-7 load the tile of wave `w - 4` and never read it, so every wave counts alike).
fn fetch_values(out: &mut Source) {
    out.line(&format!("v_add_u32 v{T1}, s44, v{EIGHT_H}"));
    for e in 0..8 {
        out.line(&format!("v_add_u32 v{T0}, {e}, v{T1}"));
        out.line(&format!("v_min_u32 v{T0}, s23, v{T0}"));
        out.line(&format!("v_mul_lo_u32 v{T0}, s30, v{T0}"));
        out.line(&format!("v_add_u32 v{T0}, v{A_VAL}, v{T0}"));
        out.line(&format!("v_lshlrev_b32 v{T0}, 2, v{T0}"));
        out.line(&format!("global_load_dword v{}, v{T0}, s[14:15]", VR + e));
    }
}

/// The chunk at `s33` from the loaded keys, queries and coefficients into the group segment (its
/// coefficients into the set at `s34`, by wave zero).
fn stage(out: &mut Source, label: &str) {
    split8(out, KR, KHP, KLP);
    split8(out, QR, QHP, QLP);
    for (register, region) in [(KHP, KH), (KLP, KL), (QHP, QH), (QLP, QL)] {
        out.line(&format!(
            "ds_store_b128 v{A_STAGE}, v[{register}:{}] offset:{region}",
            register + 3
        ));
    }
    out.comment("wave zero: the chunk's running decay and its exponentials, a token past the");
    out.comment("prompt decaying and writing nothing");
    out.line("s_cmp_lg_u32 s40, 0");
    out.line(&format!("s_cbranch_scc1 {label}"));
    out.line(&format!("v_add_u32 v{T0}, s33, v1"));
    out.line(&format!("v_cmp_gt_u32_e32 vcc_lo, s29, v{T0}"));
    out.line(&format!("v_cndmask_b32_e32 v{DR}, 0, v{DR}, vcc_lo"));
    out.line(&format!("v_cndmask_b32_e32 v{BR}, 0, v{BR}, vcc_lo"));
    out.line("s_mov_b32 exec_lo, 0xffff");
    out.line(&format!("v_lshlrev_b32 v{T1}, 2, v1"));
    out.line(&format!("ds_store_b32 v{T1}, v{DR} offset:{RAW}"));
    out.line("s_wait_dscnt 0x0");
    out.line(&format!("v_mov_b32 v{T2}, 0"));
    let raw = BANK[0];
    for quarter in 0..4 {
        out.line(&format!(
            "ds_load_b128 v[{}:{}], v{T2} offset:{}",
            raw + 4 * quarter,
            raw + 4 * quarter + 3,
            RAW + 16 * quarter
        ));
    }
    out.line("s_wait_dscnt 0x0");
    let (cum, total, temp) = (raw + 16, raw + 17, raw + 18);
    out.line(&format!("v_mov_b32 v{cum}, v{raw}"));
    out.line(&format!("v_mov_b32 v{total}, v{raw}"));
    for token in 1..CHUNK {
        out.line(&format!("v_cmp_le_u32_e32 vcc_lo, {token}, v1"));
        out.line(&format!(
            "v_cndmask_b32_e32 v{temp}, 0, v{}, vcc_lo",
            raw + token
        ));
        out.line(&format!("v_add_f32 v{cum}, v{cum}, v{temp}"));
        out.line(&format!("v_add_f32 v{total}, v{total}, v{}", raw + token));
    }
    out.line(&format!("v_add_u32 v{T1}, s34, v{T1}"));
    out.line(&format!("v_add_u32 v{T2}, s34, v{T2}"));
    out.line(&format!(
        "ds_store_b32 v{T1}, v{cum} offset:{}",
        COEF + C_OFF
    ));
    out.line(&format!(
        "ds_store_b32 v{T1}, v{BR} offset:{}",
        COEF + BETA_OFF
    ));
    out.line(&format!("v_mul_f32 v{temp}, {LOG2E}, v{cum}"));
    out.line(&format!("v_exp_f32 v{temp}, v{temp}"));
    out.line(&format!(
        "ds_store_b32 v{T1}, v{temp} offset:{}",
        COEF + EC_OFF
    ));
    out.line(&format!("v_sub_f32 v{temp}, v{total}, v{cum}"));
    out.line(&format!("v_mul_f32 v{temp}, {LOG2E}, v{temp}"));
    out.line(&format!("v_exp_f32 v{temp}, v{temp}"));
    out.line(&format!(
        "ds_store_b32 v{T1}, v{temp} offset:{}",
        COEF + ED_OFF
    ));
    out.line(&format!("v_mul_f32 v{temp}, {LOG2E}, v{total}"));
    out.line(&format!("v_exp_f32 v{temp}, v{temp}"));
    out.line(&format!(
        "ds_store_b32 v{T2}, v{temp} offset:{}",
        COEF + LAST_OFF
    ));
    out.line("s_mov_b32 exec_lo, -1");
    out.label(label);
}

/// `d_e = β_e (R_e - Σ_{j<e} row_e[j] d_j)` for the eight tokens of this lane's half, the rows at
/// `ROWS`, the residuals at `ACC1`.
fn triangle(out: &mut Source) {
    for e in 0..8 {
        out.line(&format!("v_mov_b32 v{}, v{}", DV + e, ACC1 + e));
        for j in 0..e {
            out.line(&format!(
                "v_fma_f32 v{0}, -v{1}, v{2}, v{0}",
                DV + e,
                ROWS + 8 * e + j,
                DV + j
            ));
        }
        out.line(&format!("v_mul_f32 v{0}, v{1}, v{0}", DV + e, BETA + e));
    }
}

/// Eight gram rows of sixteen-row stride from `address` + `base` into `ROWS`.
fn load_rows(out: &mut Source, address: usize, base: usize, into: usize) {
    for e in 0..8 {
        for half in 0..2 {
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v{address} offset:{}",
                into + 8 * e + 4 * half,
                into + 8 * e + 4 * half + 3,
                base + e * CHUNK * 4 + 16 * half
            ));
        }
    }
}

/// `target_e -= Σ_j rect_e[j] X_j` (or `+=`), the rows of the other half's columns loaded two at
/// a time from `base` (rows `8 + e`), on the upper half's lanes alone.
fn rectangle(out: &mut Source, base: usize, target: usize, subtract: bool) {
    out.line(&format!("v_mov_b32 v{T2}, 0"));
    out.line("s_mov_b32 exec_lo, 0xffff0000");
    for e in 0..8 {
        let buffer = RECT + 8 * (e % 2);
        for half in 0..2 {
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v{T2} offset:{}",
                buffer + 4 * half,
                buffer + 4 * half + 3,
                base + (8 + e) * CHUNK * 4 + 16 * half
            ));
        }
        out.line("s_wait_dscnt 0x0");
        for j in 0..8 {
            out.line(&format!(
                "v_fma_f32 v{0}, {1}v{2}, v{3}, v{0}",
                target + e,
                if subtract { "-" } else { "" },
                buffer + j,
                XV + j
            ));
        }
    }
    out.line("s_mov_b32 exec_lo, -1");
}

#[allow(clippy::too_many_lines)]
pub fn write() -> String {
    let mut out = Source::new(
        "delta_split_gfx1201_v1.s",
        "Project-owned gfx1201 gated delta rule of a prompt on the matrix unit, near single precision (ADR-0050 amendment of 2026-12-10, plan role delta-rule-product, lossy): eight waves answer 64 values of a head over chunks of 16 tokens, every product three v_wmma_f32_16x16x16_bf16 over the bfloat16 halves of its single-precision operands, the state in single-precision accumulators across the prompt, the chunk's solve and output in single precision on the vector unit.",
    );
    out.comment(&format!(
        "workgroup memory {GROUP_SEGMENT} bytes, {REGISTERS} registers a thread"
    ));
    // s[4:5] out, s[6:7] state, s[8:9] query, s[12:13] key, s[14:15] value, s[16:17] decay,
    // s[18:19] strength, s28 key heads, s29 tokens, s30 source stride, s31 output stride,
    // s32 coefficient stride
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_load_dwordx4 s[16:19], s[0:1], 0x30");
    out.line("s_load_dwordx4 s[28:31], s[0:1], 0x40");
    out.line("s_load_dword s32, s[0:1], 0x50");
    out.line("s_wait_kmcnt 0x0");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_and_b32 v2, 15, v1");
    out.line("v_lshrrev_b32 v3, 4, v1");
    out.line("v_lshrrev_b32 v4, 5, v0");
    out.line("v_readfirstlane_b32 s40, v4");
    out.line(&format!("s_lshr_b32 s20, ttmp9, {}", SLICES.ilog2()));
    out.line(&format!("s_and_b32 s38, ttmp9, {}", SLICES - 1));
    out.comment("the recurrence tiles its key heads across its value heads");
    out.divide("s20", "s28", T0 as u32, T1 as u32, T2 as u32);
    out.line(&format!("v_readfirstlane_b32 s26, v{T1}"));
    out.line(&format!("s_lshl_b32 s21, s26, {}", WIDTH.ilog2()));
    out.line(&format!("s_lshl_b32 s27, s20, {}", WIDTH.ilog2()));
    out.line(&format!("s_lshl_b32 s41, s38, {}", VALUES.ilog2()));
    out.line("s_add_u32 s27, s27, s41");
    out.line(&format!("s_lshl_b32 s22, s27, {}", WIDTH.ilog2()));
    out.line("s_add_i32 s23, s29, -1");
    out.comment("wave w: value tile vt = w % 4 (s41), key tiles 4 (w / 4) + j (s42)");
    out.line("s_and_b32 s41, s40, 3");
    out.line("s_lshr_b32 s42, s40, 2");
    out.line("s_lshl_b32 s42, s42, 2");
    out.comment("this lane's fixed places");
    out.line(&format!("v_lshlrev_b32 v{EIGHT_H}, 3, v3"));
    out.line(&format!("v_lshlrev_b32 v{A_HALF}, 5, v3"));
    out.line(&format!("v_xor_b32 v{M16}, v3, v2"));
    out.line(&format!("v_lshlrev_b32 v{M16}, 4, v{M16}"));
    out.line(&format!("v_mul_u32_u24 v{A_ROW}, {ROW}, v2"));
    out.line(&format!("v_lshlrev_b32 v{T0}, 4, v3"));
    out.line(&format!("v_add_u32 v{A_ROW}, v{A_ROW}, v{T0}"));
    out.line("s_lshl_b32 s45, s40, 5");
    out.line(&format!("v_add_u32 v{A_STAGE}, s45, v{A_ROW}"));
    out.line("s_lshl_b32 s45, s41, 4");
    out.line(&format!("v_add_u32 v{T0}, s45, v2"));
    out.line(&format!("v_lshlrev_b32 v{A_SS}, 8, v{T0}"));
    out.line(&format!("v_add_u32 v{A_SS}, {SH}, v{A_SS}"));
    out.line(&format!("v_lshlrev_b32 v{A_D}, 5, v{T0}"));
    out.line(&format!("v_lshlrev_b32 v{T1}, 4, v3"));
    out.line(&format!("v_add3_u32 v{A_D}, v{A_D}, v{T1}, {DH}"));
    out.line(&format!("v_add_u32 v{A_VAL}, s27, v{T0}"));
    out.comment("the staging thread's key piece kc = 2w + h: eight keys of token r");
    out.line("s_lshl_b32 s45, s40, 1");
    out.line(&format!("v_add_u32 v{T1}, s45, v3"));
    out.line(&format!("v_lshlrev_b32 v{A_COL}, 3, v{T1}"));
    out.line(&format!("v_add_u32 v{A_COL}, s21, v{A_COL}"));
    out.line(&format!("v_lshlrev_b32 v{A_KT}, 8, v{T1}"));
    out.line(&format!("v_lshlrev_b32 v{T2}, 1, v2"));
    out.line(&format!("v_add_u32 v{A_KT}, v{A_KT}, v{T2}"));
    out.comment(
        "the state's place: value s27 + 16 vt + r, keys 16 (4 (w / 4)) + 8h, f32 [value][key]",
    );
    out.line(&format!("v_lshlrev_b32 v{A_STATE}, 7, v{T0}"));
    out.line("s_lshl_b32 s45, s42, 4");
    out.line(&format!(
        "v_add3_u32 v{A_STATE}, v{A_STATE}, s45, v{EIGHT_H}"
    ));
    out.line(&format!("v_add_u32 v{A_STATE}, s22, v{A_STATE}"));
    out.line(&format!("v_lshlrev_b32 v{A_STATE}, 2, v{A_STATE}"));
    for tile in 0..4 {
        for half in 0..2 {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{A_STATE}, s[6:7] offset:{}",
                st(tile) + 4 * half,
                st(tile) + 4 * half + 3,
                tile * 64 + 16 * half
            ));
        }
    }
    out.line("s_mov_b32 s33, 0");
    out.line("s_mov_b32 s34, 0");
    out.line("s_mov_b32 s44, 0");
    fetch_keys(&mut out);
    fetch_values(&mut out);
    out.line("s_mov_b32 s46, 0x76543210");
    out.line("s_mov_b32 s47, 0xfedcba98");
    out.comment("the state, the first chunk's keys, queries and coefficients");
    out.line("s_wait_loadcnt 0x8");
    write_state_halves(&mut out);
    stage(&mut out, ".Lstaged_first");

    out.label(".Lchunk");
    barrier(&mut out);
    out.comment("the keys transposed, KT[key][token], from the halves staged before the barrier");
    for (packed, region) in [(KHP, KTH), (KLP, KTL)] {
        for pair in 0..4 {
            out.line(&format!(
                "ds_store_b16 v{A_KT}, v{} offset:{}",
                packed + pair,
                region + 2 * pair * 32
            ));
            out.line(&format!(
                "ds_store_b16_d16_hi v{A_KT}, v{} offset:{}",
                packed + pair,
                region + (2 * pair + 1) * 32
            ));
        }
    }
    out.comment("the next chunk's keys, queries and coefficients, in flight across this one");
    out.line(&format!("s_add_u32 s44, s33, {CHUNK}"));
    fetch_keys(&mut out);
    out.line(&format!("v_add_u32 v{T3}, s34, v{A_HALF}"));

    // ---- phase 1 ------------------------------------------------------------------------------
    out.line("s_cmp_lt_u32 s40, 4");
    out.line("s_cbranch_scc0 .Lgrams");
    out.comment("waves 0-3: K Sᵀ and Q Sᵀ over value tile w");
    for register in ACC1..ACC2 + 8 {
        out.line(&format!("v_mov_b32 v{register}, 0"));
    }
    let load = |out: &mut Source, ks: usize| {
        let b = BANK[ks % 2];
        for (index, region) in [KH, KL, QH, QL].into_iter().enumerate() {
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v{A_ROW} offset:{}",
                b + 4 * index,
                b + 4 * index + 3,
                region + 32 * ks
            ));
        }
        out.line(&format!("v_xor_b32 v{T0}, {}, v{M16}", 32 * ks));
        out.line(&format!("v_add_u32 v{T0}, v{A_SS}, v{T0}"));
        out.line(&format!("ds_load_b128 v[{}:{}], v{T0}", b + 16, b + 19));
        out.line(&format!(
            "ds_load_b128 v[{}:{}], v{T0} offset:{}",
            b + 20,
            b + 23,
            SL - SH
        ));
    };
    load(&mut out, 0);
    for ks in 0..WIDTH / 16 {
        if ks + 1 < WIDTH / 16 {
            load(&mut out, ks + 1);
            out.line("s_wait_dscnt 0x6");
        } else {
            out.line("s_wait_dscnt 0x0");
        }
        let b = BANK[ks % 2];
        let (kh, kl, qh, ql, sh, sl) = (b, b + 4, b + 8, b + 12, b + 16, b + 20);
        wmma(&mut out, ACC1, kl, sh);
        wmma(&mut out, ACC2, ql, sh);
        wmma(&mut out, ACC1, kh, sl);
        wmma(&mut out, ACC2, qh, sl);
        wmma(&mut out, ACC1, kh, sh);
        wmma(&mut out, ACC2, qh, sh);
    }
    out.comment("R = V - e^{c} (K Sᵀ) and the output's e^{c} (Q Sᵀ), this lane's tokens 8h + e");
    for (offset, register) in [(EC_OFF, EC), (ED_OFF, ED), (BETA_OFF, BETA)] {
        for half in 0..2 {
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v{T3} offset:{}",
                register + 4 * half,
                register + 4 * half + 3,
                COEF + offset + 16 * half
            ));
        }
    }
    out.line("s_wait_dscnt 0x0");
    out.line("s_wait_loadcnt 0x6");
    out.line("s_nop 7");
    for e in 0..8 {
        out.line(&format!(
            "v_fma_f32 v{0}, -v{1}, v{0}, v{2}",
            ACC1 + e,
            EC + e,
            VR + e
        ));
        out.line(&format!("v_mul_f32 v{0}, v{1}, v{0}", ACC2 + e, EC + e));
    }
    fetch_values(&mut out);
    out.line("s_branch .Lprojected");

    out.label(".Lgrams");
    fetch_values(&mut out);
    out.line("s_cmp_lt_u32 s40, 6");
    out.line("s_cbranch_scc1 .Lprojected");
    out.comment("wave 6: K Kᵀ into LF; wave 7: Q Kᵀ into PF");
    for register in ACC1..ACC1 + 8 {
        out.line(&format!("v_mov_b32 v{register}, 0"));
    }
    out.line("s_cmp_eq_u32 s40, 6");
    out.line("s_cbranch_scc0 .Lquery_gram");
    for (label, (ah, al), target, inclusive) in [
        (".Lkey_gram", (KH, KL), LF, false),
        (".Lquery_gram", (QH, QL), PF, true),
    ] {
        out.label(label);
        let b = BANK[0];
        for ks in 0..WIDTH / 16 {
            for (index, region) in [ah, al, KH, KL].into_iter().enumerate() {
                out.line(&format!(
                    "ds_load_b128 v[{}:{}], v{A_ROW} offset:{}",
                    b + 4 * index,
                    b + 4 * index + 3,
                    region + 32 * ks
                ));
            }
            out.line("s_wait_dscnt 0x0");
            wmma(&mut out, ACC1, b + 4, b + 8);
            wmma(&mut out, ACC1, b, b + 12);
            wmma(&mut out, ACC1, b, b + 8);
        }
        out.comment("decayed by e^{c_t - c_s} and masked to s < t (keys) or s ≤ t (queries)");
        let c = BANK[1];
        for half in 0..2 {
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v{T3} offset:{}",
                c + 4 * half,
                c + 4 * half + 3,
                COEF + C_OFF + 16 * half
            ));
        }
        out.line(&format!("v_lshlrev_b32 v{T0}, 2, v2"));
        out.line(&format!("v_add_u32 v{T0}, s34, v{T0}"));
        out.line(&format!(
            "ds_load_b32 v{}, v{T0} offset:{}",
            c + 8,
            COEF + C_OFF
        ));
        out.line("s_wait_dscnt 0x0");
        out.line("s_nop 7");
        for e in 0..8 {
            out.line(&format!("v_sub_f32 v{T1}, v{}, v{}", c + e, c + 8));
            out.line(&format!("v_mul_f32 v{T1}, {LOG2E}, v{T1}"));
            out.line(&format!("v_exp_f32 v{T1}, v{T1}"));
            out.line(&format!("v_mul_f32 v{0}, v{T1}, v{0}", ACC1 + e));
            out.line(&format!("v_add_u32 v{T2}, {e}, v{EIGHT_H}"));
            out.line(&format!(
                "v_cmp_{}_u32_e32 vcc_lo, v2, v{T2}",
                if inclusive { "le" } else { "lt" }
            ));
            out.line(&format!(
                "v_cndmask_b32_e32 v{0}, 0, v{0}, vcc_lo",
                ACC1 + e
            ));
        }
        out.line(&format!("v_lshlrev_b32 v{T0}, 9, v3"));
        out.line(&format!("v_lshlrev_b32 v{T1}, 2, v2"));
        out.line(&format!("v_add_u32 v{T0}, v{T0}, v{T1}"));
        for e in 0..8 {
            out.line(&format!(
                "ds_store_b32 v{T0}, v{} offset:{}",
                ACC1 + e,
                target + e * CHUNK * 4
            ));
        }
        if !inclusive {
            out.line("s_branch .Lprojected");
        }
    }
    out.label(".Lprojected");
    barrier(&mut out);

    // ---- phase 2 ------------------------------------------------------------------------------
    out.line("s_cmp_lt_u32 s40, 4");
    out.line("s_cbranch_scc0 .Lsolved");
    out.comment("waves 0-3: lane (h, r) solves value r of tile w for tokens 8h..8h+7; the lower");
    out.comment("half first, then the upper half with the lower half's corrections");
    out.line(&format!("v_mul_u32_u24 v{T0}, {}, v3", 8 * CHUNK * 4 + 32));
    load_rows(&mut out, T0, LF, ROWS);
    out.line("s_wait_dscnt 0x0");
    triangle(&mut out);
    for j in 0..8 {
        out.line(&format!(
            "v_permlanex16_b32 v{}, v{}, s46, s47",
            XV + j,
            DV + j
        ));
    }
    rectangle(&mut out, LF, ACC1, true);
    out.line("s_mov_b32 exec_lo, 0xffff0000");
    triangle(&mut out);
    out.line("s_mov_b32 exec_lo, -1");
    out.comment("O = e^{c} (Q Sᵀ) + M d");
    out.line(&format!("v_mul_u32_u24 v{T0}, {}, v3", 8 * CHUNK * 4 + 32));
    load_rows(&mut out, T0, PF, ROWS);
    out.line("s_wait_dscnt 0x0");
    for e in 0..8 {
        for j in 0..=e {
            out.line(&format!(
                "v_fma_f32 v{0}, v{1}, v{2}, v{0}",
                ACC2 + e,
                ROWS + 8 * e + j,
                DV + j
            ));
        }
    }
    rectangle(&mut out, PF, ACC2, false);
    // **Every row of the chunk goes out, a padding token's too** (ADR-0063 amendment of
    // 2026-11-08), as `DeltaChunked`'s: its inputs are the last real token's.
    out.line(&format!("v_add_u32 v{T1}, s33, v{EIGHT_H}"));
    for e in 0..8 {
        out.line(&format!("v_add_u32 v{T0}, {e}, v{T1}"));
        out.line(&format!("v_mul_lo_u32 v{T0}, s31, v{T0}"));
        out.line(&format!("v_add_u32 v{T0}, v{A_VAL}, v{T0}"));
        out.line(&format!("v_lshlrev_b32 v{T0}, 2, v{T0}"));
        out.line(&format!("global_store_dword v{T0}, v{}, s[4:5]", ACC2 + e));
    }
    out.comment("the corrections decayed to the chunk's end, as halves, D[value][token]");
    for e in 0..8 {
        out.line(&format!("v_mul_f32 v{0}, v{1}, v{0}", DV + e, ED + e));
    }
    split8(&mut out, DV, QHP, QLP);
    out.line(&format!("ds_store_b128 v{A_D}, v[{QHP}:{}]", QHP + 3));
    out.line(&format!(
        "ds_store_b128 v{A_D}, v[{QLP}:{}] offset:{}",
        QLP + 3,
        DL - DH
    ));
    out.label(".Lsolved");
    barrier(&mut out);

    // ---- phase 3 ------------------------------------------------------------------------------
    out.comment("Sᵀ = e^{c_last} Sᵀ + KT D over this wave's four tiles");
    out.line(&format!("v_mov_b32 v{T0}, s34"));
    out.line(&format!(
        "ds_load_b32 v{T2}, v{T0} offset:{}",
        COEF + LAST_OFF
    ));
    out.line(&format!("ds_load_b128 v[{UB}:{}], v{A_D}", UB + 3));
    out.line(&format!(
        "ds_load_b128 v[{}:{}], v{A_D} offset:{}",
        UB + 4,
        UB + 7,
        DL - DH
    ));
    out.comment("A: KT rows 16 (s42 + tile) + r, piece h");
    out.line("s_lshl_b32 s45, s42, 9");
    out.line(&format!("v_lshlrev_b32 v{T1}, 5, v2"));
    out.line(&format!("v_lshlrev_b32 v{T0}, 4, v3"));
    out.line(&format!("v_add3_u32 v{T1}, v{T1}, v{T0}, s45"));
    for tile in 0..4 {
        for (index, region) in [KTH, KTL].into_iter().enumerate() {
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v{T1} offset:{}",
                UA + 8 * tile + 4 * index,
                UA + 8 * tile + 4 * index + 3,
                region + tile * 16 * CHUNK * 2
            ));
        }
    }
    out.line("s_wait_dscnt 0x0");
    for tile in 0..4 {
        for e in 0..8 {
            out.line(&format!("v_mul_f32 v{0}, v{T2}, v{0}", st(tile) + e));
        }
    }
    for (a, b) in [(4, 0), (0, 4), (0, 0)] {
        for tile in 0..4 {
            wmma(&mut out, st(tile), UA + 8 * tile + a, UB + b);
        }
    }
    out.line("s_nop 7");
    write_state_halves(&mut out);
    out.line(&format!("s_add_u32 s33, s33, {CHUNK}"));
    out.line("s_cmp_lt_u32 s33, s29");
    out.line("s_cbranch_scc0 .Lend");
    out.comment("the next chunk's keys, queries and coefficients; its values may still fly");
    out.line("s_wait_loadcnt 0x8");
    out.line(&format!("s_xor_b32 s34, s34, {COEF_SET}"));
    stage(&mut out, ".Lstaged_next");
    out.line("s_branch .Lchunk");

    out.label(".Lend");
    out.comment("the state back to memory, once");
    for tile in 0..4 {
        for half in 0..2 {
            out.line(&format!(
                "global_store_dwordx4 v{A_STATE}, v[{}:{}], s[6:7] offset:{}",
                st(tile) + 4 * half,
                st(tile) + 4 * half + 3,
                tile * 64 + 16 * half
            ));
        }
    }
    out.line("s_wait_storecnt 0x0");
    out.line("s_endpgm");
    out.finish()
}
