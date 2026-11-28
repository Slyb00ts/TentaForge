// =============================================================================
// File: delta_wmma.rs
// Description: The gated delta rule of a prompt on the matrix unit (TF-P02-095 S17, the reference design's chunked WMMA form, lossy, default off): chunks of thirty-two tokens, the key and query grams, the state's projections and the state's update on v_wmma_f32_16x16x16_f16 with the state kept in single-precision accumulators across the whole prompt, and only a thirty-two-token triangular solve between them.
// Example: kernel-forge delta-wmma backends/amd/asm/delta_wmma_gfx1201_v1.s
// =============================================================================

//! **The recurrence** is `DeltaChunked`'s, the gated delta rule over a chunk of `C` tokens with
//! keys `K`, queries `Q`, values `V`, log-decays `a`, write strengths `β`, their running sum
//! `c_t = Σ_{s≤t} a_s` and the state `S` (`[value][key]`) entering the chunk:
//!
//! - `L[t][s] = (K_t · K_s) e^{c_t - c_s}` for `s < t`, `M[t][s] = (Q_t · K_s) e^{c_t - c_s}` for
//!   `s ≤ t` (the two grams);
//! - `R_t = V_t - e^{c_t} S K_t` and `d_t = β_t (R_t - Σ_{s<t} L[t][s] d_s)` (the solve);
//! - `O_t = e^{c_t} S Q_t + Σ_{s≤t} M[t][s] d_s` (the output);
//! - `S ← e^{c_last} S + Σ_t d_t (e^{c_last - c_t} K_t)ᵀ` (the state the next chunk reads).
//!
//! **On the matrix unit.** A workgroup of four waves answers 32 of a head's 128 values for the
//! whole prompt: the state's 32 rows live in single-precision accumulators (`Sᵀ`, sixteen tiles,
//! four a wave) from the first chunk to the last and reach memory once at the end. Every product
//! above is a 16×16×16 half-precision matrix instruction — the grams (`K Kᵀ`, `Q Kᵀ`), the
//! projections (`K Sᵀ`, `Q Sᵀ`), `M d` and the update `(K e^{c_last - c})ᵀ d` — over operands
//! staged in the group segment as halves, rounded to nearest even; only the solve, a sequential
//! walk over the chunk's 32 tokens with single-precision `L`, runs on the vector unit, on one
//! wave whose lane `v` answers value `v`. Lossy: the operands are halves where `DeltaChunked`
//! multiplies in single precision.
//!
//! Arguments: `DeltaChunked`'s (`delta_arguments`). Grid: four workgroups a value head.

use crate::asm::{LOG2E, Source};

/// Tokens a chunk holds.
pub const CHUNK: usize = 32;
/// Workgroups a value head is cut into, each answering `128 / SLICES` values.
pub const SLICES: usize = 4;
const WIDTH: usize = 128;
const VALUES: usize = WIDTH / SLICES;
/// Bytes a row of 128 halves takes in the group segment, padded so sixteen lanes reading sixteen
/// rows at one column land on different banks.
const ROW: usize = WIDTH * 2 + 16;
/// Bytes a row of 32 halves takes, padded the same way.
const NARROW: usize = CHUNK * 2 + 16;

const KH: usize = 0;
const QH: usize = KH + CHUNK * ROW;
const KDT: usize = QH + CHUNK * ROW;
const SS: usize = KDT + WIDTH * NARROW;
const LF: usize = SS + VALUES * ROW;
const MH: usize = LF + CHUNK * CHUNK * 4;
const RF: usize = MH + CHUNK * NARROW;
const DT: usize = RF + CHUNK * VALUES * 4;
const COEF: usize = DT + VALUES * NARROW;
const RAW: usize = COEF;
const CUMULATIVE: usize = COEF + 128;
const EC: usize = COEF + 256;
const ED: usize = COEF + 384;
const BETA: usize = COEF + 512;
const LAST: usize = COEF + 640;
/// The group segment the program declares.
pub const GROUP_SEGMENT: usize = (LAST + 16).next_multiple_of(256);
const _: () = assert!(GROUP_SEGMENT <= 65_536);

/// Registers: the state's four tiles, the grams, the projections, operands, staging, temps.
const ST: usize = 8;
const LG: usize = 40;
const MG: usize = 48;
const WT: usize = 56;
const PT: usize = 64;
const OPERANDS: usize = 72;
const KS: usize = 96;
const QS: usize = 128;
const VS: usize = 160;
/// Phase temporaries.
const T: usize = 168;
/// What `pack` uses: two scratch registers and the four it packs into.
const PACK: usize = 202;
const PACKED: usize = 204;
/// The solve's: the chunk's corrections, two banks of `L` rows, its values, and the strength of
/// the token being solved (two, alternating).
const D: usize = 96;
const LROW: [usize; 2] = [128, 224];
const RV: usize = 189;
const BV: [usize; 2] = [221, 222];

fn st(tile: usize) -> usize {
    ST + 8 * tile
}

/// Eight singles at `from` as eight halves in four registers at `into`, rounded to nearest even.
fn pack(out: &mut Source, from: usize, into: usize, scratch: usize) {
    for pair in 0..4 {
        out.line(&format!("v_cvt_f16_f32 v{scratch}, v{}", from + 2 * pair));
        out.line(&format!(
            "v_cvt_f16_f32 v{}, v{}",
            scratch + 1,
            from + 2 * pair + 1
        ));
        out.line(&format!(
            "v_pack_b32_f16 v{}, v{scratch}, v{}",
            into + pair,
            scratch + 1
        ));
    }
}

fn wmma(out: &mut Source, target: usize, a: usize, b: usize) {
    out.line(&format!(
        "v_wmma_f32_16x16x16_f16 v[{target}:{}], v[{a}:{}], v[{b}:{}], v[{target}:{}]",
        target + 7,
        a + 3,
        b + 3,
        target + 7
    ));
}

/// The four state tiles as halves into `SS[value][key]`, which the projections read as `Sᵀ`.
/// `v186` is this lane's place in it for tile zero.
fn write_state_halves(out: &mut Source) {
    for tile in 0..4 {
        pack(out, st(tile), PACKED, PACK);
        out.line(&format!(
            "ds_store_b128 v186, v[{PACKED}:{}] offset:{}",
            PACKED + 3,
            SS + (tile % 2) * 16 * ROW + (tile / 2) * 32
        ));
    }
}

#[allow(clippy::too_many_lines)]
pub fn write() -> String {
    let mut out = Source::new(
        "delta_wmma_gfx1201_v1.s",
        "Prototype gfx1201 gated delta rule of a prompt on the matrix unit (TF-P02-095 S17, lossy, default off): four waves answer 32 values of a head over chunks of 32 tokens, the state in single-precision accumulators across the prompt, the grams, projections and update on v_wmma_f32_16x16x16_f16 over half-precision operands in the group segment, and a 32-token triangular solve on one wave between them.",
    );
    out.comment(&format!("workgroup memory {GROUP_SEGMENT} bytes"));
    // s[4:5] out, s[6:7] state, s[8:9] query, s[12:13] key, s[14:15] value, s[16:17] decay,
    // s[18:19] strength, s28 key heads, s29 tokens, s30 source stride, s31 output stride,
    // s32 coefficient stride
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_load_dwordx4 s[16:19], s[0:1], 0x30");
    out.line("s_load_dwordx4 s[28:31], s[0:1], 0x40");
    out.line("s_load_dword s32, s[0:1], 0x50");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    out.line("v_readfirstlane_b32 s40, v2");
    out.line(&format!("s_lshr_b32 s20, ttmp9, {}", SLICES.ilog2()));
    out.line(&format!("s_and_b32 s38, ttmp9, {}", SLICES - 1));
    out.comment("the recurrence tiles its key heads across its value heads");
    out.divide("s20", "s28", T as u32, (T + 1) as u32, (T + 2) as u32);
    out.line(&format!("v_readfirstlane_b32 s26, v{}", T + 1));
    out.line(&format!("s_lshl_b32 s21, s26, {}", WIDTH.ilog2()));
    out.line(&format!("s_lshl_b32 s27, s20, {}", WIDTH.ilog2()));
    out.line(&format!("s_lshl_b32 s41, s38, {}", VALUES.ilog2()));
    out.line("s_add_u32 s27, s27, s41");
    out.line(&format!("s_lshl_b32 s22, s27, {}", WIDTH.ilog2()));
    out.line("s_add_i32 s23, s29, -1");
    out.comment("wave w: its gram tile (row, column) = (0,0) (1,0) (1,1) (0,1), its projection");
    out.comment("tile (w / 2, w % 2), and the state's key tiles 2w and 2w + 1 of both value tiles");
    out.line("s_cmp_eq_u32 s40, 1");
    out.line("s_cselect_b32 s44, 1, 0");
    out.line("s_cmp_eq_u32 s40, 2");
    out.line("s_cselect_b32 s44, 1, s44");
    out.line("s_cmp_ge_u32 s40, 2");
    out.line("s_cselect_b32 s45, 1, 0");
    out.line("s_lshr_b32 s46, s40, 1");
    out.line("s_and_b32 s47, s40, 1");
    out.comment("this lane's part of every operand read: row (base + lane % 16), half lane / 16");
    out.line(&format!("v_mul_u32_u24 v180, {ROW}, v3"));
    out.line("v_lshlrev_b32 v181, 4, v4");
    out.line("v_add_u32 v180, v180, v181");
    out.line(&format!("v_mul_u32_u24 v182, {NARROW}, v3"));
    out.line("v_add_u32 v182, v182, v181");
    // gram operands: A rows tr_g, B rows sc_g (keys); projection operands: A rows tr_w, B the state
    out.line(&format!("s_mul_i32 s48, s44, {}", 16 * ROW));
    out.line("v_add_u32 v183, s48, v180");
    out.line(&format!("s_mul_i32 s48, s45, {}", 16 * ROW));
    out.line("v_add_u32 v184, s48, v180");
    out.line(&format!("s_mul_i32 s48, s46, {}", 16 * ROW));
    out.line("v_add_u32 v185, s48, v180");
    out.line(&format!("s_mul_i32 s48, s47, {}", 16 * ROW));
    out.line("v_add_u32 v187, s48, v180");
    out.comment("the state halves' place: value row (value tile * 16 + lane % 16), key 32w + 8 * (lane / 16)");
    out.line(&format!("s_lshl_b32 s48, s40, {}", (32 * 2usize).ilog2()));
    out.line("v_add_u32 v186, s48, v180");
    out.comment(
        "the state from memory, f32 [value][key], into the four tiles of Sᵀ this wave holds",
    );
    out.line("s_lshl_b32 s42, s22, 2");
    out.line("v_lshlrev_b32 v188, 9, v3");
    out.line("v_lshlrev_b32 v189, 5, v4");
    out.line("v_add_u32 v188, v188, v189");
    out.line("v_add_u32 v188, s42, v188");
    out.line("s_lshl_b32 s43, s40, 7");
    out.line("v_add_u32 v188, s43, v188");
    for tile in 0..4 {
        let offset = (tile % 2) * 16 * 512 + (tile / 2) * 64;
        for half in 0..2 {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v188, s[6:7] offset:{}",
                st(tile) + 4 * half,
                st(tile) + 4 * half + 3,
                offset + 16 * half
            ));
        }
    }
    out.line("s_waitcnt vmcnt(0)");
    write_state_halves(&mut out);
    out.line("s_mov_b32 s33, 0");
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");

    out.label(".Lchunk");
    // ---- phase A: the chunk's decays and strengths, and its keys, queries and values -----------
    out.comment("wave zero: each lane one token's decay and strength, a token past the prompt");
    out.comment("decaying and writing nothing");
    out.line("s_cmp_lg_u32 s40, 0");
    out.line("s_cbranch_scc1 .Lstaging");
    out.line("v_add_u32 v176, s33, v1");
    out.line("v_min_u32 v177, s23, v176");
    out.line("v_mul_lo_u32 v177, s32, v177");
    out.line("v_add_u32 v177, s20, v177");
    out.line("v_lshlrev_b32 v177, 2, v177");
    out.line("global_load_dword v178, v177, s[16:17]");
    out.line("global_load_dword v179, v177, s[18:19]");
    out.label(".Lstaging");
    out.comment("every thread one token's quarter of the key and the query row: token t / 4");
    out.line("v_lshrrev_b32 v168, 2, v0");
    out.line("v_and_b32 v169, 3, v0");
    out.line("v_add_u32 v170, s33, v168");
    out.line("v_min_u32 v170, s23, v170");
    out.line("v_mul_lo_u32 v171, s30, v170");
    out.line("v_lshlrev_b32 v172, 5, v169");
    out.line("v_add3_u32 v173, v171, v172, s21");
    out.line("v_lshlrev_b32 v173, 2, v173");
    for j in 0..8 {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v173, s[12:13] offset:{}",
            KS + 4 * j,
            KS + 4 * j + 3,
            16 * j
        ));
    }
    for j in 0..8 {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v173, s[8:9] offset:{}",
            QS + 4 * j,
            QS + 4 * j + 3,
            16 * j
        ));
    }
    out.comment(
        "and the values of this wave's projection tile: rows (w / 2) * 16 + 8 * (lane / 16) + e",
    );
    out.line("s_lshl_b32 s48, s46, 4");
    out.line("s_add_u32 s48, s48, s33");
    out.line("v_lshlrev_b32 v174, 3, v4");
    out.line("v_add_u32 v174, s48, v174");
    out.line("s_lshl_b32 s49, s47, 4");
    out.line("s_add_u32 s49, s49, s27");
    out.line("v_add_u32 v175, s49, v3");
    for e in 0..8 {
        out.line(&format!("v_add_u32 v176, {e}, v174"));
        out.line("v_min_u32 v176, s23, v176");
        out.line("v_mul_lo_u32 v176, s30, v176");
        out.line("v_add_u32 v176, v175, v176");
        out.line("v_lshlrev_b32 v176, 2, v176");
        out.line(&format!("global_load_dword v{}, v176, s[14:15]", VS + e));
    }
    out.line("s_cmp_lg_u32 s40, 0");
    out.line("s_cbranch_scc1 .Lcoefficients");
    out.comment("wave zero's two coefficient loads were first: the 24 behind them may still fly");
    out.line("s_waitcnt vmcnt(24)");
    out.line("v_add_u32 v176, s33, v1");
    out.line("v_cmp_gt_u32_e32 vcc_lo, s29, v176");
    out.line("v_cndmask_b32_e32 v178, 0, v178, vcc_lo");
    out.line("v_cndmask_b32_e32 v179, 0, v179, vcc_lo");
    out.line("v_lshlrev_b32 v177, 2, v1");
    out.line(&format!("ds_store_b32 v177, v178 offset:{RAW}"));
    out.line(&format!("ds_store_b32 v177, v179 offset:{BETA}"));
    out.line("s_wait_dscnt 0x0");
    out.line("v_mov_b32 v176, 0");
    for quarter in 0..8 {
        out.line(&format!(
            "ds_load_b128 v[{}:{}], v176 offset:{}",
            LG + 4 * quarter,
            LG + 4 * quarter + 3,
            RAW + 16 * quarter
        ));
    }
    out.line("s_wait_dscnt 0x0");
    out.comment("the running sum up to each lane's token, and the chunk's whole sum");
    out.line(&format!("v_mov_b32 v189, v{LG}"));
    out.line(&format!("v_mov_b32 v190, v{LG}"));
    for token in 1..CHUNK {
        out.line(&format!("v_cmp_le_u32_e32 vcc_lo, {token}, v1"));
        out.line(&format!(
            "v_cndmask_b32_e32 v191, 0, v{}, vcc_lo",
            LG + token
        ));
        out.line("v_add_f32 v189, v189, v191");
        out.line(&format!("v_add_f32 v190, v190, v{}", LG + token));
    }
    out.line(&format!("v_mul_f32 v192, {LOG2E}, v189"));
    out.line("v_exp_f32 v192, v192");
    out.line("v_sub_f32 v193, v190, v189");
    out.line(&format!("v_mul_f32 v193, {LOG2E}, v193"));
    out.line("v_exp_f32 v193, v193");
    out.line(&format!("v_mul_f32 v194, {LOG2E}, v190"));
    out.line("v_exp_f32 v194, v194");
    out.line(&format!("ds_store_b32 v177, v189 offset:{CUMULATIVE}"));
    out.line(&format!("ds_store_b32 v177, v192 offset:{EC}"));
    out.line(&format!("ds_store_b32 v177, v193 offset:{ED}"));
    out.line(&format!("ds_store_b32 v176, v194 offset:{LAST}"));
    out.label(".Lcoefficients");
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");

    // ---- phase B: keys and queries as halves, and the decayed keys transposed -----------------
    out.line("s_waitcnt vmcnt(8)");
    out.line(&format!("v_mul_u32_u24 v176, {ROW}, v168"));
    out.line("v_lshlrev_b32 v177, 6, v169");
    out.line("v_add_u32 v176, v176, v177");
    for (from, region) in [(KS, KH), (QS, QH)] {
        for j in 0..4 {
            pack(&mut out, from + 8 * j, PACKED, PACK);
            out.line(&format!(
                "ds_store_b128 v176, v[{PACKED}:{}] offset:{}",
                PACKED + 3,
                region + 16 * j
            ));
        }
    }
    out.comment("K e^{c_last - c_t}, transposed: KdT[key][token]");
    out.line("v_lshlrev_b32 v177, 2, v168");
    out.line(&format!("ds_load_b32 v178, v177 offset:{ED}"));
    out.line("s_wait_dscnt 0x0");
    out.line(&format!("v_mul_u32_u24 v179, {}, v169", 32 * NARROW));
    out.line("v_lshlrev_b32 v177, 1, v168");
    out.line("v_add_u32 v179, v179, v177");
    for k in 0..32 {
        out.line(&format!("v_mul_f32 v177, v178, v{}", KS + k));
        out.line("v_cvt_f16_f32 v177, v177");
        out.line(&format!(
            "ds_store_b16 v179, v177 offset:{}",
            KDT + k * NARROW
        ));
    }
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");

    // ---- phase C: the grams and the projections --------------------------------------------------
    for register in LG..PT + 8 {
        out.line(&format!("v_mov_b32 v{register}, 0"));
    }
    let (a_kg, a_qg, b_kg, a_kw, a_qw, b_s) = (
        OPERANDS,
        OPERANDS + 4,
        OPERANDS + 8,
        OPERANDS + 12,
        OPERANDS + 16,
        OPERANDS + 20,
    );
    for ks in 0..WIDTH / 16 {
        out.line(&format!(
            "ds_load_b128 v[{a_kg}:{}], v183 offset:{}",
            a_kg + 3,
            KH + 32 * ks
        ));
        out.line(&format!(
            "ds_load_b128 v[{a_qg}:{}], v183 offset:{}",
            a_qg + 3,
            QH + 32 * ks
        ));
        out.line(&format!(
            "ds_load_b128 v[{b_kg}:{}], v184 offset:{}",
            b_kg + 3,
            KH + 32 * ks
        ));
        out.line(&format!(
            "ds_load_b128 v[{a_kw}:{}], v185 offset:{}",
            a_kw + 3,
            KH + 32 * ks
        ));
        out.line(&format!(
            "ds_load_b128 v[{a_qw}:{}], v185 offset:{}",
            a_qw + 3,
            QH + 32 * ks
        ));
        out.line(&format!(
            "ds_load_b128 v[{b_s}:{}], v187 offset:{}",
            b_s + 3,
            SS + 32 * ks
        ));
        out.line("s_wait_dscnt 0x0");
        wmma(&mut out, LG, a_kg, b_kg);
        wmma(&mut out, MG, a_qg, b_kg);
        wmma(&mut out, WT, a_kw, b_s);
        wmma(&mut out, PT, a_qw, b_s);
    }
    out.line("s_nop 7");
    out.comment("the decay between the gram's two tokens, and its triangle");
    out.line("s_lshl_b32 s48, s44, 4");
    out.line("v_lshlrev_b32 v176, 3, v4");
    out.line("v_add_u32 v176, s48, v176");
    out.line("s_lshl_b32 s49, s45, 4");
    out.line("v_add_u32 v177, s49, v3");
    out.line("v_lshlrev_b32 v178, 2, v176");
    out.line(&format!(
        "ds_load_b128 v[208:211], v178 offset:{CUMULATIVE}"
    ));
    out.line(&format!(
        "ds_load_b128 v[212:215], v178 offset:{}",
        CUMULATIVE + 16
    ));
    out.line("v_lshlrev_b32 v179, 2, v177");
    out.line(&format!("ds_load_b32 v216, v179 offset:{CUMULATIVE}"));
    out.line("s_wait_dscnt 0x0");
    for e in 0..8 {
        out.line(&format!("v_sub_f32 v217, v{}, v216", 208 + e));
        out.line(&format!("v_mul_f32 v217, {LOG2E}, v217"));
        out.line("v_exp_f32 v217, v217");
        out.line(&format!("v_mul_f32 v{0}, v217, v{0}", LG + e));
        out.line(&format!("v_mul_f32 v{0}, v217, v{0}", MG + e));
        out.line(&format!("v_add_u32 v218, {e}, v176"));
        out.line("v_cmp_lt_u32_e32 vcc_lo, v177, v218");
        out.line(&format!("v_cndmask_b32_e32 v{0}, 0, v{0}, vcc_lo", LG + e));
        out.line("v_cmp_le_u32_e32 vcc_lo, v177, v218");
        out.line(&format!("v_cndmask_b32_e32 v{0}, 0, v{0}, vcc_lo", MG + e));
    }
    out.comment("L in single precision at LF[t][s], M in halves at MH[t][s]");
    out.line("v_lshlrev_b32 v178, 7, v176");
    out.line("v_add_u32 v178, v178, v179");
    out.line(&format!("v_mul_u32_u24 v219, {NARROW}, v176"));
    out.line("v_lshlrev_b32 v220, 1, v177");
    out.line("v_add_u32 v219, v219, v220");
    for e in 0..8 {
        out.line(&format!(
            "ds_store_b32 v178, v{} offset:{}",
            LG + e,
            LF + e * CHUNK * 4
        ));
        out.line(&format!("v_cvt_f16_f32 v223, v{}", MG + e));
        out.line(&format!(
            "ds_store_b16 v219, v223 offset:{}",
            MH + e * NARROW
        ));
    }
    out.comment("R = V - e^{c_t} (S K)_t into RF[t][v], and the output's e^{c_t} (S Q)_t kept");
    out.line("s_lshl_b32 s48, s46, 4");
    out.line("v_lshlrev_b32 v176, 3, v4");
    out.line("v_add_u32 v176, s48, v176");
    out.line("s_lshl_b32 s49, s47, 4");
    out.line("v_add_u32 v177, s49, v3");
    out.line("v_lshlrev_b32 v178, 2, v176");
    out.line(&format!("ds_load_b128 v[208:211], v178 offset:{EC}"));
    out.line(&format!("ds_load_b128 v[212:215], v178 offset:{}", EC + 16));
    out.line("s_wait_dscnt 0x0");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_lshlrev_b32 v178, 7, v176");
    out.line("v_lshlrev_b32 v179, 2, v177");
    out.line("v_add_u32 v178, v178, v179");
    for e in 0..8 {
        out.line(&format!(
            "v_fma_f32 v{0}, -v{1}, v{2}, v{0}",
            VS + e,
            208 + e,
            WT + e
        ));
        out.line(&format!(
            "ds_store_b32 v178, v{} offset:{}",
            VS + e,
            RF + e * VALUES * 4
        ));
        out.line(&format!("v_mul_f32 v{0}, v{1}, v{0}", PT + e, 208 + e));
    }
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");

    // ---- phase D: the solve, on wave zero ---------------------------------------------------------
    out.comment(
        "lane v: d_t = β_t (R_t - Σ_{s<t} L[t][s] d_s) for t = 0..31, the next row of L and",
    );
    out.comment("its strength in flight while this one is summed");
    out.line("s_cmp_lg_u32 s40, 0");
    out.line("s_cbranch_scc1 .Lsolved");
    out.line("v_lshlrev_b32 v176, 2, v1");
    out.line("v_mov_b32 v177, 0");
    for t in 0..CHUNK {
        out.line(&format!(
            "ds_load_b32 v{}, v176 offset:{}",
            RV + t,
            RF + t * VALUES * 4
        ));
    }
    let row = |out: &mut Source, t: usize| {
        let bank = LROW[t % 2];
        for quarter in 0..t.div_ceil(4) {
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v177 offset:{}",
                bank + 4 * quarter,
                bank + 4 * quarter + 3,
                LF + t * CHUNK * 4 + 16 * quarter
            ));
        }
        out.line(&format!(
            "ds_load_b32 v{}, v177 offset:{}",
            BV[t % 2],
            BETA + 4 * t
        ));
    };
    let issued = |t: usize| t.div_ceil(4) + 1;
    row(&mut out, 0);
    row(&mut out, 1);
    out.line(&format!("s_wait_dscnt {:#x}", issued(1)));
    out.line(&format!("v_mul_f32 v{D}, v{}, v{RV}", BV[0]));
    for t in 1..CHUNK {
        let pending = if t + 1 < CHUNK {
            row(&mut out, t + 1);
            issued(t + 1)
        } else {
            0
        };
        out.line(&format!("s_wait_dscnt {pending:#x}"));
        let bank = LROW[t % 2];
        for s in 0..t {
            out.line(&format!(
                "v_fma_f32 v{0}, -v{1}, v{2}, v{0}",
                RV + t,
                bank + s,
                D + s
            ));
        }
        out.line(&format!(
            "v_mul_f32 v{}, v{}, v{}",
            D + t,
            BV[t % 2],
            RV + t
        ));
    }
    out.comment("the corrections as halves, DT[v][t]");
    out.line(&format!("v_mul_u32_u24 v176, {NARROW}, v1"));
    for quarter in 0..4 {
        pack(&mut out, D + 8 * quarter, PACKED, PACK);
        out.line(&format!(
            "ds_store_b128 v176, v[{PACKED}:{}] offset:{}",
            PACKED + 3,
            DT + 16 * quarter
        ));
    }
    out.label(".Lsolved");
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");

    // ---- phase E: the output, and the state the next chunk reads ---------------------------------
    out.comment("O = e^{c_t} (S Q) + M d, this wave's tile (w / 2, w % 2)");
    out.line(&format!("s_mul_i32 s48, s46, {}", 16 * NARROW));
    out.line("v_add_u32 v176, s48, v182");
    out.line(&format!("s_mul_i32 s48, s47, {}", 16 * NARROW));
    out.line("v_add_u32 v177, s48, v182");
    let (a, b) = (OPERANDS, OPERANDS + 4);
    for ks in 0..CHUNK / 16 {
        out.line(&format!(
            "ds_load_b128 v[{a}:{}], v176 offset:{}",
            a + 3,
            MH + 32 * ks
        ));
        out.line(&format!(
            "ds_load_b128 v[{b}:{}], v177 offset:{}",
            b + 3,
            DT + 32 * ks
        ));
        out.line("s_wait_dscnt 0x0");
        wmma(&mut out, PT, a, b);
    }
    out.line("s_nop 7");
    out.line("s_lshl_b32 s48, s46, 4");
    out.line("s_add_u32 s48, s48, s33");
    out.line("v_lshlrev_b32 v178, 3, v4");
    out.line("v_add_u32 v178, s48, v178");
    out.line("s_lshl_b32 s49, s47, 4");
    out.line("s_add_u32 s49, s49, s27");
    out.line("v_add_u32 v179, s49, v3");
    // **Every row of the group goes out, a padding token's too** (ADR-0063 amendment of
    // 2026-11-08): its inputs are the last real token's, so its row holds a number, and the rows
    // of the group the pass reads after the rule are never a pass's leftovers
    for e in 0..8 {
        out.line(&format!("v_add_u32 v189, {e}, v178"));
        out.line("v_mul_lo_u32 v189, s31, v189");
        out.line("v_add_u32 v189, v179, v189");
        out.line("v_lshlrev_b32 v189, 2, v189");
        out.line(&format!("global_store_dword v189, v{}, s[4:5]", PT + e));
    }
    out.comment("Sᵀ = e^{c_last} Sᵀ + (K e^{c_last - c})ᵀ d over this wave's four tiles");
    out.line("v_mov_b32 v178, 0");
    out.line(&format!("ds_load_b32 v190, v178 offset:{LAST}"));
    out.line("s_wait_dscnt 0x0");
    for tile in 0..4 {
        for e in 0..8 {
            out.line(&format!("v_mul_f32 v{0}, v190, v{0}", st(tile) + e));
        }
    }
    out.comment(
        "A: KdT rows (32w + 16 * (tile / 2) + lane % 16); B: DT rows (16 * (tile % 2) + lane % 16)",
    );
    out.line(&format!("s_mul_i32 s48, s40, {}", 32 * NARROW));
    out.line("v_add_u32 v176, s48, v182");
    for tile in 0..4 {
        for ks in 0..CHUNK / 16 {
            out.line(&format!(
                "ds_load_b128 v[{a}:{}], v176 offset:{}",
                a + 3,
                KDT + (tile / 2) * 16 * NARROW + 32 * ks
            ));
            out.line(&format!(
                "ds_load_b128 v[{b}:{}], v182 offset:{}",
                b + 3,
                DT + (tile % 2) * 16 * NARROW + 32 * ks
            ));
            out.line("s_wait_dscnt 0x0");
            wmma(&mut out, st(tile), a, b);
        }
    }
    out.line("s_nop 7");
    write_state_halves(&mut out);
    out.line("s_wait_dscnt 0x0");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line(&format!("s_add_u32 s33, s33, {CHUNK}"));
    out.line("s_cmp_lt_u32 s33, s29");
    out.line("s_cbranch_scc1 .Lchunk");

    out.comment("the state back to memory, once");
    for tile in 0..4 {
        let offset = (tile % 2) * 16 * 512 + (tile / 2) * 64;
        for half in 0..2 {
            out.line(&format!(
                "global_store_dwordx4 v188, v[{}:{}], s[6:7] offset:{}",
                st(tile) + 4 * half,
                st(tile) + 4 * half + 3,
                offset + 16 * half
            ));
        }
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}
