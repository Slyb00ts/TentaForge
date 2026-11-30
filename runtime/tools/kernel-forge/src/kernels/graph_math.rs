// =============================================================================
// File: graph_math.rs
// Description: The two tensor-graph programs of profile version 4 (TF-P02-080) that are not elementwise: Softmax-11 over the last axis, one wave a row, with the contract-fixed `tenta-exp` v1 in binary64 (the CPU oracle's operation order, no fused multiply-add), and MatMul-9 on ranks 2 to 4 with the batch axes broadcast, one output a thread, the products and sums rounded apart with `k` ascending.
// Example: kernel-forge graph-softmax backends/amd/asm/graph_softmax_gfx1201_v1.s
// =============================================================================

use super::graph_common::{SQRT_SCRATCH, THREADS, divide_vector, flat_prologue, sqrt};
use super::sampling::divide_f32;
use crate::asm::Source;

/// Lanes of a wave: a Softmax row is one wave's.
pub const WAVE: u32 = 32;

/// Rows of one Softmax workgroup: its waves.
pub const SOFTMAX_ROWS_PER_GROUP: u32 = THREADS / WAVE;

const _: () = assert!(THREADS.is_multiple_of(WAVE));

/// `tenta-exp` v1's constants as binary64 bits, in the order the program loads them into SGPR
/// pairs from `s40`: `1 / ln 2`, `ln 2` high and low, the overflow and the underflow bound
/// (`tenta_numerics`' private constants, transcribed from its source; the on-card check holds the
/// program to `tenta_numerics::tenta_exp` through the CPU oracle).
const EXP_CONSTANTS: [u64; 5] = [
    0x3FF7_1547_652B_82FE,
    0x3FE6_2E42_FEE0_0000,
    0x3DEA_39EF_3579_3C76,
    0x4086_2E42_FEFA_39EF,
    0xC087_4910_D52D_3052,
];

/// `cₙ = 1/n!` for `n = 0 … 13` as binary64 bits (`tenta_numerics::TENTA_EXP_COEFFICIENTS`).
const EXP_COEFFICIENTS: [u64; 14] = [
    0x3FF0_0000_0000_0000,
    0x3FF0_0000_0000_0000,
    0x3FE0_0000_0000_0000,
    0x3FC5_5555_5555_5555,
    0x3FA5_5555_5555_5555,
    0x3F81_1111_1111_1111,
    0x3F56_C16C_16C1_6C17,
    0x3F2A_01A0_1A01_A01A,
    0x3EFA_01A0_1A01_A01A,
    0x3EC7_1DE3_A556_C734,
    0x3E92_7E4F_B778_9F5C,
    0x3E5A_E645_67F5_44E4,
    0x3E21_EED8_EFF8_D898,
    0x3DE6_1246_13A8_6D09,
];

/// The first SGPR of the constant pairs: `1 / ln 2` at `s[40:41]`, then `ln 2` high, low, the two
/// bounds, then `c₀ … c₁₃` from `s[50:51]`.
const CONSTANTS_AT: u32 = 40;
const COEFFICIENTS_AT: u32 = CONSTANTS_AT + 2 * EXP_CONSTANTS.len() as u32;

fn pair(base: u32) -> String {
    format!("s[{base}:{}]", base + 1)
}

/// Loads every constant pair once, at the program's start.
pub(super) fn load_constants(out: &mut Source) {
    out.comment("tenta-exp v1's constants and coefficients, as binary64 SGPR pairs");
    for (k, bits) in EXP_CONSTANTS
        .iter()
        .chain(EXP_COEFFICIENTS.iter())
        .enumerate()
    {
        let at = CONSTANTS_AT + 2 * k as u32;
        out.line(&format!("s_mov_b32 s{at}, 0x{:08x}", *bits as u32));
        out.line(&format!(
            "s_mov_b32 s{}, 0x{:08x}",
            at + 1,
            (*bits >> 32) as u32
        ));
    }
}

/// **`tenta-exp` v1** of the binary64 `x` in `v[6:7]`, answered in `v[14:15]`; `v[8:13]`,
/// `v[16:22]` and `s34`–`s36` are clobbered. Each step is one IEEE binary64 operation, rounded to
/// nearest even with denormals kept, in the order `tenta_numerics::tenta_exp` states and never
/// fused:
///
/// 1. `k = floor(x · INV_LN2 + 0.5)` (`v_floor_f64` is exact; the oracle's truncation and one
///    correction answer the same integer for every `|y| < 2⁶²`);
/// 2. `r = (x − k · LN2_HI) − k · LN2_LO` (a subtraction is the addition of the negated operand,
///    the same IEEE result, signed zeros included);
/// 3. Horner from `c₁₃` down to `c₀`, `p = p · r + c` as a product then a sum (the oracle's first
///    step `0 · r + c₁₃` is `c₁₃` for the finite `r` the reduction gives);
/// 4. the scaling `(p · 2ᵃ) · 2ᵇ` with `(a, b)` = `(1023, k − 1023)` for `k > 1023`,
///    `(k + 1000, −1000)` for `k < −1021`, otherwise `(k, 0)`: the oracle's three branches, the
///    middle one multiplied by `2⁰ = 1` exactly;
/// 5. NaN answers `x`, `x > ln(DBL_MAX)` answers `+∞`, `x < ln(2⁻¹⁰⁷⁵)` answers `+0`, as selects
///    over the computed value (whatever the lanes those cases compute).
pub(super) fn tenta_exp(out: &mut Source) {
    let constant = |k: u32| pair(CONSTANTS_AT + 2 * k);
    let coefficient = |n: u32| pair(COEFFICIENTS_AT + 2 * n);
    out.comment(
        "tenta-exp: the special cases' masks (NaN, above the overflow, below the underflow bound)",
    );
    out.line("v_cmp_u_f64_e64 s34, v[6:7], v[6:7]");
    out.line(&format!("v_cmp_lt_f64_e64 s35, {}, v[6:7]", constant(3)));
    out.line(&format!("v_cmp_gt_f64_e64 s36, {}, v[6:7]", constant(4)));
    out.comment("k = floor(x * INV_LN2 + 0.5)");
    out.line(&format!("v_mul_f64 v[8:9], {}, v[6:7]", constant(0)));
    out.line("v_add_f64 v[8:9], 0.5, v[8:9]");
    out.line("v_floor_f64 v[8:9], v[8:9]");
    out.line("v_cvt_i32_f64 v11, v[8:9]");
    out.comment("r = (x - k * LN2_HI) - k * LN2_LO");
    out.line(&format!("v_mul_f64 v[12:13], {}, v[8:9]", constant(1)));
    out.line("v_add_f64 v[12:13], v[6:7], -v[12:13]");
    out.line(&format!("v_mul_f64 v[14:15], {}, v[8:9]", constant(2)));
    out.line("v_add_f64 v[12:13], v[12:13], -v[14:15]");
    out.comment("Horner from c13 down: p = c13, then p = p * r + c for c12 ... c0");
    out.line(&format!("v_mov_b32 v14, s{}", COEFFICIENTS_AT + 26));
    out.line(&format!("v_mov_b32 v15, s{}", COEFFICIENTS_AT + 27));
    for n in (0..13).rev() {
        out.line("v_mul_f64 v[14:15], v[14:15], v[12:13]");
        out.line(&format!("v_add_f64 v[14:15], {}, v[14:15]", coefficient(n)));
    }
    out.comment("the scaling: v16 = a, v17 = b, then p = (p * 2^a) * 2^b");
    out.line("v_mov_b32 v16, v11");
    out.line("v_mov_b32 v17, 0");
    out.line("v_mov_b32 v18, 0x3ff");
    out.line("v_add_nc_u32 v22, 0xfffffc01, v11");
    out.line("v_cmp_lt_i32 vcc_lo, 0x3ff, v11");
    out.line("v_cndmask_b32 v16, v16, v18, vcc_lo");
    out.line("v_cndmask_b32 v17, v17, v22, vcc_lo");
    out.line("v_mov_b32 v18, 0xfffffc18");
    out.line("v_add_nc_u32 v22, 0x3e8, v11");
    out.line("v_cmp_gt_i32 vcc_lo, 0xfffffc03, v11");
    out.line("v_cndmask_b32 v16, v16, v22, vcc_lo");
    out.line("v_cndmask_b32 v17, v17, v18, vcc_lo");
    out.comment("2^a and 2^b from their exponent bits");
    out.line("v_add_nc_u32 v16, 0x3ff, v16");
    out.line("v_lshlrev_b32 v19, 20, v16");
    out.line("v_mov_b32 v18, 0");
    out.line("v_add_nc_u32 v17, 0x3ff, v17");
    out.line("v_lshlrev_b32 v21, 20, v17");
    out.line("v_mov_b32 v20, 0");
    out.line("v_mul_f64 v[14:15], v[14:15], v[18:19]");
    out.line("v_mul_f64 v[14:15], v[14:15], v[20:21]");
    out.comment("below the underflow bound +0, above the overflow bound +inf, NaN itself");
    out.line("v_cndmask_b32_e64 v14, v14, 0, s36");
    out.line("v_cndmask_b32_e64 v15, v15, 0, s36");
    out.line("v_cndmask_b32_e64 v14, v14, 0, s35");
    out.line("v_mov_b32 v22, 0x7ff00000");
    out.line("v_cndmask_b32_e64 v15, v15, v22, s35");
    out.line("v_cndmask_b32_e64 v14, v14, v6, s34");
    out.line("v_cndmask_b32_e64 v15, v15, v7, s34");
}

/// One pass over a row in chunks of [`WAVE`] elements: element `s20 + lane` of the row is lane
/// `lane`'s, `v4` its byte offset, the lanes past the row's end masked off (`s21` the saved mask).
/// `body` runs with the chunk's lanes active; `after` with every lane active again.
fn row_pass(
    out: &mut Source,
    label: &str,
    body: impl FnOnce(&mut Source),
    after: impl FnOnce(&mut Source),
) {
    out.line("s_mov_b32 s20, 0");
    out.label(label);
    out.line("v_add_nc_u32 v4, s20, v1");
    out.line("v_cmp_gt_u32 vcc_lo, s9, v4");
    out.line("s_and_saveexec_b32 s21, vcc_lo");
    out.line("v_lshlrev_b32 v4, 2, v4");
    body(out);
    out.line("s_mov_b32 exec_lo, s21");
    after(out);
    out.line(&format!("s_add_u32 s20, s20, {WAVE}"));
    out.line("s_cmp_lt_u32 s20, s9");
    out.line(&format!("s_cbranch_scc1 {label}"));
}

/// `e = f32(tenta_exp(f64(x − m)))` of the lane's element (byte offset `v4` in the row at
/// `s[16:17]`, `m` in `s22`), into `v5`.
fn lane_exp(out: &mut Source) {
    out.line("global_load_dword v5, v4, s[16:17]");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("d = x - m, rounded to f32; e = f32(tenta_exp(f64(d)))");
    out.line("v_subrev_f32 v5, s22, v5");
    out.line("v_cvt_f64_f32 v[6:7], v5");
    tenta_exp(out);
    out.line("v_cvt_f32_f64 v5, v[14:15]");
}

/// **Softmax-11 over the last axis** (`softmax-11-s11-v1`), f32, one wave a row.
///
/// Kernarg block (32 bytes; the backend's `graph_program::SoftmaxArguments`): `dst` (8), `src`
/// (8), `rows`, `n` (the last axis), the road (zero: a wave a row, described here;
/// [`SOFTMAX_ROW_A_LANE`]: [`row_a_lane`]), a word of padding. The grid is
/// [`SOFTMAX_ROWS_PER_GROUP`] rows a workgroup on this road.
///
/// The oracle's values exactly, in three passes over the row:
///
/// 1. `m`: each lane keeps `v > m ? v : m` from `−∞` over its elements, the lanes are folded in
///    order the same way, then `m = x₀` where `x₀` is NaN. This is the oracle's `m` (the first
///    element, then each greater one) wherever it matters: a NaN is never greater, so `m` is NaN
///    only through `x₀`; otherwise it is the largest number of the row, and the two zeros it may
///    differ by give the same `x − m` but where `x` is a zero, whose `exp` is `1` either way.
/// 2. `s`: each lane computes `e = f32(tenta_exp(f64(x − m)))` for its element of a chunk, and the
///    chunk's `e` are added into `s` from `+0` one lane after another (`v_readlane_b32`), so `s`
///    is the oracle's ascending sum, each addition rounded.
/// 3. `y = e / s`: `e` read back from the destination, where pass 2 left it (the same bits), and divided, correctly
///    rounded.
pub fn softmax() -> String {
    let mut out = Source::new(
        "graph_softmax_gfx1201_v1.s",
        "Project-owned gfx1201 tensor-graph Softmax-11 over the last axis, f32: one wave a row, the row maximum by compare-and-select, e = f32(tenta-exp v1 (f64(x - m))) in IEEE binary64 operations with no fused multiply-add, the e summed from +0 in ascending order one lane after another, then y = e / s correctly rounded, denormals kept.",
    );
    out.comment("s[4:5] dst, s[6:7] src, s8 rows, s9 n, s10 the road");
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[8:11], s[0:1], 0x10");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_cmp_lg_u32 s10, 0");
    out.line("s_cbranch_scc1 .Lrow_a_lane");
    out.comment("s12 = this wave's row: the workgroup's first row, then the wave");
    out.line(&format!("v_lshrrev_b32 v1, {}, v0", WAVE.trailing_zeros()));
    out.line("v_readfirstlane_b32 s12, v1");
    out.line(&format!(
        "s_lshl_b32 s13, ttmp9, {}",
        SOFTMAX_ROWS_PER_GROUP.trailing_zeros()
    ));
    out.line("s_add_u32 s12, s12, s13");
    out.line("s_cmp_ge_u32 s12, s8");
    out.line("s_cbranch_scc1 .Ldone");
    out.comment("v1 = the lane; s[16:17] the row's source, s[18:19] its destination");
    out.line(&format!("v_and_b32 v1, {}, v0", WAVE - 1));
    out.line("s_mul_i32 s14, s12, s9");
    out.line("s_lshl_b32 s14, s14, 2");
    out.line("s_add_u32 s16, s6, s14");
    out.line("s_addc_u32 s17, s7, 0");
    out.line("s_add_u32 s18, s4, s14");
    out.line("s_addc_u32 s19, s5, 0");
    load_constants(&mut out);
    out.comment("pass 1: each lane's maximum from -inf");
    out.line("v_mov_b32 v3, 0xff800000");
    row_pass(
        &mut out,
        ".Lmaximum",
        |out| {
            out.line("global_load_dword v5, v4, s[16:17]");
            out.line("s_waitcnt vmcnt(0)");
            out.line("v_cmp_gt_f32 vcc_lo, v5, v3");
            out.line("v_cndmask_b32 v3, v3, v5, vcc_lo");
        },
        |_| {},
    );
    out.comment("the lanes folded in order: s22 = m");
    out.line("v_readlane_b32 s22, v3, 0");
    out.line("s_mov_b32 s24, 1");
    out.label(".Lfold");
    out.line("v_readlane_b32 s25, v3, s24");
    out.line("v_cmp_gt_f32_e64 s26, s25, s22");
    out.line("s_cmp_lg_u32 s26, 0");
    out.line("s_cselect_b32 s22, s25, s22");
    out.line("s_add_u32 s24, s24, 1");
    out.line(&format!("s_cmp_lt_u32 s24, {WAVE}"));
    out.line("s_cbranch_scc1 .Lfold");
    out.comment("m = x0 where x0 is NaN (a NaN is never greater, so only the first is kept)");
    out.line("v_mov_b32 v4, 0");
    out.line("global_load_dword v5, v4, s[16:17]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_readfirstlane_b32 s23, v5");
    out.line("v_cmp_u_f32_e64 s26, s23, s23");
    out.line("s_cmp_lg_u32 s26, 0");
    out.line("s_cselect_b32 s22, s23, s22");
    out.comment("pass 2: s = the sum of the e from +0, one lane after another");
    out.line("v_mov_b32 v10, 0");
    row_pass(
        &mut out,
        ".Lsum",
        |out| {
            lane_exp(out);
            out.comment("e kept in the destination, so the quotient pass reads it instead of computing it again");
            out.line("global_store_dword v4, v5, s[18:19]");
        },
        |out| {
            out.comment("the chunk's e added in ascending order: s26 = its length");
            out.line("s_sub_u32 s26, s9, s20");
            out.line(&format!("s_min_u32 s26, s26, {WAVE}"));
            out.line("s_mov_b32 s24, 0");
            out.label(".Lsum_lane");
            out.line("v_readlane_b32 s25, v5, s24");
            out.line("v_add_f32 v10, s25, v10");
            out.line("s_add_u32 s24, s24, 1");
            out.line("s_cmp_lt_u32 s24, s26");
            out.line("s_cbranch_scc1 .Lsum_lane");
        },
    );
    out.comment("pass 3: y = e / s, e read back from the destination (each lane its own elements)");
    out.line("s_wait_storecnt 0x0");
    row_pass(
        &mut out,
        ".Lquotient",
        |out| {
            out.line("global_load_dword v5, v4, s[18:19]");
            out.line("s_waitcnt vmcnt(0)");
            divide_f32(out, 5, 5, 10, [12, 13, 14, 15, 16]);
            out.line("global_store_dword v4, v5, s[18:19]");
        },
        |_| {},
    );
    out.label(".Ldone");
    out.line("s_endpgm");
    row_a_lane(&mut out);
    out.finish()
}

/// **The road of short rows: a row a lane** ([`SOFTMAX_ROW_A_LANE`] in the block's road word), for a
/// row of at most [`SOFTMAX_LANE_ROW`] elements; the grid is [`THREADS`] rows a workgroup. A lane
/// reads its whole row into registers (16 bytes a read, an element a read for the row's last one to
/// three), takes the same operations as a wave does on the other road, element by element in
/// ascending order, and writes the row back the same way:
///
/// 1. `m = v > m ? v : m` from `−∞`, then `m = x₀` where `x₀` is NaN: the largest number of the
///    row. A wave folds its lanes' maxima and may keep the other of two zeros; `x − m` is the same
///    for either but where `x` is a zero, whose `exp` is `1` either way.
/// 2. `e = f32(tenta_exp(f64(x − m)))` and `s = e + s` from `+0`: the oracle's ascending sum, each
///    addition rounded.
/// 3. `y = e / s`, correctly rounded.
///
/// So a short row costs a lane two memory requests an element of four in place of a wave's five an
/// element: the one-wave road of the YOLO heads' `[1, 8400, 4, 16]` was bound by its requests.
fn row_a_lane(out: &mut Source) {
    const X: u32 = 24;
    let n = SOFTMAX_LANE_ROW;
    // the row between memory and `v[X .. X + n)`: whole groups of four, then the tail's elements
    let moved = |out: &mut Source, word: &str, base: &str, site: &str| {
        let group = |g: u32| format!("v[{}:{}]", X + 4 * g, X + 4 * g + 3);
        let one = |out: &mut Source, register: String, wide: bool, offset: u32| {
            let op = if wide { "b128" } else { "dword" };
            out.line(&if word == "load" {
                format!("global_load_{op} {register}, v23, {base} offset:{offset}")
            } else {
                format!("global_store_{op} v23, {register}, {base} offset:{offset}")
            });
        };
        for g in 0..n / 4 {
            out.line(&format!("s_cmp_lt_u32 s9, {}", 4 * g + 4));
            out.line(&format!("s_cbranch_scc1 .Llane_{site}_tail_{g}"));
            one(out, group(g), true, 16 * g);
        }
        out.line(&format!("s_branch .Llane_{site}_done"));
        for g in 0..n / 4 {
            out.label(&format!(".Llane_{site}_tail_{g}"));
            for r in 0..3 {
                out.line(&format!("s_cmp_le_u32 s9, {}", 4 * g + r));
                out.line(&format!("s_cbranch_scc1 .Llane_{site}_done"));
                one(out, format!("v{}", X + 4 * g + r), false, 16 * g + 4 * r);
            }
            out.line(&format!("s_branch .Llane_{site}_done"));
        }
        out.label(&format!(".Llane_{site}_done"));
    };
    // `body` for each element the row has, in ascending order
    let elements = |out: &mut Source, site: &str, body: &dyn Fn(&mut Source, u32)| {
        for q in 0..n {
            if q > 0 {
                out.line(&format!("s_cmp_le_u32 s9, {q}"));
                out.line(&format!("s_cbranch_scc1 .Llane_{site}_done"));
            }
            body(out, X + q);
        }
        out.label(&format!(".Llane_{site}_done"));
    };
    out.label(".Lrow_a_lane");
    out.comment("v1 = the lane's row; the lanes past the last row leave");
    out.line(&format!(
        "s_lshl_b32 s12, ttmp9, {}",
        THREADS.trailing_zeros()
    ));
    out.line("v_add_nc_u32 v1, s12, v0");
    out.line("v_cmp_gt_u32 vcc_lo, s8, v1");
    out.line("s_and_saveexec_b32 s21, vcc_lo");
    out.line("s_cbranch_execz .Ldone");
    out.comment("v23 = the row's byte offset; the row into v24 ...");
    out.line("v_mul_lo_u32 v23, v1, s9");
    out.line("v_lshlrev_b32 v23, 2, v23");
    moved(out, "load", "s[6:7]", "load");
    out.line("s_waitcnt vmcnt(0)");
    load_constants(out);
    out.comment("pass 1: the row's maximum from -inf, then x0 where x0 is NaN");
    out.line("v_mov_b32 v3, 0xff800000");
    elements(out, "maximum", &|out, x| {
        out.line(&format!("v_cmp_gt_f32 vcc_lo, v{x}, v3"));
        out.line(&format!("v_cndmask_b32 v3, v3, v{x}, vcc_lo"));
    });
    out.line(&format!("v_cmp_u_f32 vcc_lo, v{X}, v{X}"));
    out.line(&format!("v_cndmask_b32 v3, v3, v{X}, vcc_lo"));
    out.comment("pass 2: e in place of x, s = e + s from +0 in ascending order");
    out.line("v_mov_b32 v10, 0");
    elements(out, "sum", &|out, x| {
        out.line(&format!("v_subrev_f32 v5, v3, v{x}"));
        out.line("v_cvt_f64_f32 v[6:7], v5");
        tenta_exp(out);
        out.line(&format!("v_cvt_f32_f64 v{x}, v[14:15]"));
        out.line(&format!("v_add_f32 v10, v{x}, v10"));
    });
    out.comment("pass 3: y = e / s in place of e, then the row back");
    elements(out, "quotient", &|out, x| {
        divide_f32(out, x, x, 10, [12, 13, 14, 15, 16]);
    });
    moved(out, "store", "s[4:5]", "store");
    out.line("s_endpgm");
}

/// The longest row [`row_a_lane`] holds in a lane's registers.
pub const SOFTMAX_LANE_ROW: u32 = 16;

/// The road word of the Softmax block that names [`row_a_lane`].
pub const SOFTMAX_ROW_A_LANE: u32 = 1;

/// Rows of one [`row_pick`] workgroup: its waves, one row a wave.
pub const ROW_PICK_ROWS_PER_GROUP: u32 = THREADS / WAVE;

/// **ArgMax-11 and ReduceMax-11 over the last axis** (`argmax-11-s11-v1`, `reducemax-11-s11-v1`,
/// `f32`), one program, one wave a row.
///
/// Kernarg block (32 bytes; the backend's `graph_program::RowPickArguments`): `dst` (8), `src` (8),
/// `rows`, `n` (the last axis), `mode` (`0`: the token as `int64`, the ArgMax result; `1`: the
/// value as `f32`, the ReduceMax result), a word of padding.
///
/// The definition is `GreedyPickRepr::of_row`: the largest element, **ties to the lowest index**
/// (`-0.0` equals `0.0`), **a NaN never wins**, a row of nothing but NaN gives the token `u32::MAX`
/// and the value negative infinity. Each lane scans its elements (`lane`, `lane + 32`, ...) in
/// ascending order keeping the first of the largest: a candidate replaces the held pair when it is
/// greater, or when nothing is held yet (token `u32::MAX`) and it is not below the held value (a
/// row of negative infinity still names its first element); every comparison is ordered, so a NaN
/// never replaces anything. The 32 lanes are then folded in order by `v_readlane_b32`: a lane's
/// pair replaces the folded one when its value is greater, or equal with the lower index. Maximum
/// and lowest-index-among-equal are exact in any order, so no rounding is involved.
pub fn row_pick() -> String {
    let mut out = Source::new(
        "graph_row_pick_gfx1201_v1.s",
        "Project-owned gfx1201 tensor-graph ArgMax-11 and ReduceMax-11 over the last axis, f32: one wave a row, each lane keeps the first largest of its elements (a NaN never wins), the lanes folded in order with ties to the lowest index; the token as int64 or the value as f32 by a mode word.",
    );
    out.comment("s[4:5] dst, s[6:7] src, s8 rows, s9 n, s10 mode");
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[8:11], s[0:1], 0x10");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("s12 = this wave's row: the workgroup's first row, then the wave");
    out.line(&format!("v_lshrrev_b32 v1, {}, v0", WAVE.trailing_zeros()));
    out.line("v_readfirstlane_b32 s12, v1");
    out.line(&format!(
        "s_lshl_b32 s13, ttmp9, {}",
        ROW_PICK_ROWS_PER_GROUP.trailing_zeros()
    ));
    out.line("s_add_u32 s12, s12, s13");
    out.line("s_cmp_ge_u32 s12, s8");
    out.line("s_cbranch_scc1 .Ldone");
    out.comment("v1 = the lane; s[16:17] the row's source");
    out.line(&format!("v_and_b32 v1, {}, v0", WAVE - 1));
    out.line("s_mul_i32 s14, s12, s9");
    out.line("s_lshl_b32 s14, s14, 2");
    out.line("s_add_u32 s16, s6, s14");
    out.line("s_addc_u32 s17, s7, 0");
    out.comment(
        "v3 = the lane's largest, from -inf; v2 = its index, 0xffffffff while none is held",
    );
    out.line("v_mov_b32 v3, 0xff800000");
    out.line("v_mov_b32 v2, -1");
    row_pass(
        &mut out,
        ".Lscan",
        |out| {
            out.line("global_load_dword v5, v4, s[16:17]");
            out.line("s_waitcnt vmcnt(0)");
            out.line("v_lshrrev_b32 v6, 2, v4");
            out.comment("replace when greater, or when nothing is held and it is not below (ordered: a NaN is neither)");
            out.line("v_cmp_gt_f32 vcc_lo, v5, v3");
            out.line("v_cmp_eq_u32_e64 s26, -1, v2");
            out.line("v_cmp_ge_f32_e64 s27, v5, v3");
            out.line("s_and_b32 s26, s26, s27");
            out.line("s_or_b32 s26, s26, vcc_lo");
            out.line("v_cndmask_b32 v3, v3, v5, s26");
            out.line("v_cndmask_b32 v2, v2, v6, s26");
        },
        |_| {},
    );
    out.comment("the lanes folded in order: s22 = the value, s23 = the index");
    out.line("v_readlane_b32 s22, v3, 0");
    out.line("v_readlane_b32 s23, v2, 0");
    out.line("s_mov_b32 s24, 1");
    out.label(".Lfold");
    out.line("v_readlane_b32 s25, v3, s24");
    out.line("v_readlane_b32 s28, v2, s24");
    out.line("v_cmp_gt_f32_e64 s26, s25, s22");
    out.line("v_cmp_eq_f32_e64 s27, s25, s22");
    out.line("s_cmp_lg_u32 s26, 0");
    out.line("s_cselect_b32 s29, 1, 0");
    out.line("s_cmp_lg_u32 s27, 0");
    out.line("s_cselect_b32 s30, 1, 0");
    out.line("s_cmp_lt_u32 s28, s23");
    out.line("s_cselect_b32 s31, 1, 0");
    out.line("s_and_b32 s30, s30, s31");
    out.line("s_or_b32 s29, s29, s30");
    out.line("s_cmp_lg_u32 s29, 0");
    out.line("s_cselect_b32 s22, s25, s22");
    out.line("s_cselect_b32 s23, s28, s23");
    out.line("s_add_u32 s24, s24, 1");
    out.line(&format!("s_cmp_lt_u32 s24, {WAVE}"));
    out.line("s_cbranch_scc1 .Lfold");
    out.comment("the result of row s12: the value (4 bytes) or the token as int64 (8 bytes)");
    out.line("s_cmp_eq_u32 s10, 0");
    out.line("s_cbranch_scc1 .Ltoken");
    out.line("s_lshl_b32 s14, s12, 2");
    out.line("v_mov_b32 v7, s14");
    out.line("v_mov_b32 v8, s22");
    out.line("global_store_dword v7, v8, s[4:5]");
    out.line("s_branch .Ldone");
    out.label(".Ltoken");
    out.line("s_lshl_b32 s14, s12, 3");
    out.line("v_mov_b32 v7, s14");
    out.line("v_mov_b32 v8, s23");
    out.line("v_mov_b32 v9, 0");
    out.comment("two dword stores: a port may start at any multiple of four bytes");
    out.line("global_store_dword v7, v8, s[4:5]");
    out.line("global_store_dword v7, v9, s[4:5] offset:4");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// Rows of one LayerNormalization workgroup: its waves, one row a wave.
pub const LAYERNORM_ROWS_PER_GROUP: u32 = THREADS / WAVE;

/// Chunks of [`WAVE`] elements a batch of [`batch_pass`] loads before it waits once.
const LN_BATCH: u32 = 8;
/// First vector register of the batch's elements, scales and biases.
const LN_X: u32 = 32;
const LN_SCALE: u32 = LN_X + LN_BATCH;
const LN_BIAS: u32 = LN_SCALE + LN_BATCH;

/// One pass over a row in batches of [`LN_BATCH`] chunks: every chunk's loads (`load`, with `v4` the
/// lane's byte offset and the lanes past the row's end masked off) are issued before the one wait,
/// then `chunk` runs on each chunk that holds elements, in ascending order, every lane active and
/// `s26` the chunk's element count (at most [`WAVE`]). The order of the operations is the
/// row-at-a-time loop's; only the loads are early, so a row costs a load latency a batch, not a chunk.
fn batch_pass(
    out: &mut Source,
    label: &str,
    load: impl Fn(&mut Source, u32),
    chunk: impl Fn(&mut Source, u32),
) {
    out.line("s_mov_b32 s20, 0");
    out.label(label);
    out.line("s_mov_b32 s21, exec_lo");
    for c in 0..LN_BATCH {
        out.line("v_add_nc_u32 v4, s20, v1");
        out.line(&format!("v_add_nc_u32 v4, {}, v4", WAVE * c));
        out.line("v_cmp_gt_u32 vcc_lo, s9, v4");
        out.line("s_mov_b32 exec_lo, vcc_lo");
        out.line("v_lshlrev_b32 v4, 2, v4");
        load(out, c);
        out.line("s_mov_b32 exec_lo, s21");
    }
    out.line("s_waitcnt vmcnt(0)");
    let end = format!("{label}_end");
    for c in 0..LN_BATCH {
        out.line("s_sub_u32 s26, s9, s20");
        out.line(&format!("s_sub_i32 s26, s26, {}", WAVE * c));
        out.line("s_cmp_le_i32 s26, 0");
        out.line(&format!("s_cbranch_scc1 {end}"));
        out.line(&format!("s_min_u32 s26, s26, {WAVE}"));
        chunk(out, c);
    }
    out.label(&end);
    out.line(&format!("s_add_u32 s20, s20, {}", WAVE * LN_BATCH));
    out.line("s_cmp_lt_u32 s20, s9");
    out.line(&format!("s_cbranch_scc1 {label}"));
}

/// The ascending serial sum over the `s26` lanes of `v5` already counted.
fn serial_sum_count(out: &mut Source, label: &str, sum: u32) {
    out.line("s_mov_b32 s24, 0");
    out.label(label);
    out.line("v_readlane_b32 s25, v5, s24");
    out.line(&format!("v_add_f32_e64 v{sum}, v{sum}, s25"));
    out.line("s_add_u32 s24, s24, 1");
    out.line("s_cmp_lt_u32 s24, s26");
    out.line(&format!("s_cbranch_scc1 {label}"));
}

/// `v5 = d = x − mean` with `x` in `v5` and `mean` in `v11`, as the oracle's binary32 subtraction answers it: `v_sub_f32` adds
/// the negated `mean`, which flips the sign of a NaN `mean`, so where `x` is a number and `mean` is NaN the difference is
/// `mean` itself (an IEEE subtraction answers its NaN operand, not its negation).
fn deviation(out: &mut Source) {
    out.line("v_sub_f32 v6, v5, v11");
    out.line("v_cmp_u_f32_e64 s34, v11, v11");
    out.line("v_cmp_o_f32_e64 s35, v5, v5");
    out.line("s_and_b32 s34, s34, s35");
    out.line("v_cndmask_b32_e64 v5, v6, v11, s34");
}

/// **LayerNormalization-17 over the last axis** (`layernormalization-17-s17-v1`), f32, one wave a row.
///
/// Kernarg block (64 bytes; the backend's `graph_program::LayerNormArguments`): `dst`, `x`, `scale`, `bias` (8 each), then
/// `rows`, `n` (the last axis), `f32(n)` and `epsilon` (f32 bits), a flags word (bit 0: a bias is read) and three words of
/// padding. The grid is [`LAYERNORM_ROWS_PER_GROUP`] rows a workgroup.
///
/// The oracle's values exactly (`tenta_backend_cpu::graph_kernels::layer_norm_f32`), every operation one IEEE rounding and
/// none fused: `sum` of the row from `+0` in ascending order (the lanes load a chunk at once, the additions run one lane
/// after another), `mean = sum / f32(n)`, `squares` the ascending sum of `d · d` with `d = x − mean`, `root =
/// sqrt(squares / f32(n) + epsilon)`, then `y = f32(d / root) · scale[i]`, `+ bias[i]` where there is one; the quotients
/// and the root correctly rounded with denormals kept.
pub fn layernorm() -> String {
    let mut out = Source::new(
        "graph_layernorm_gfx1201_v1.s",
        "Project-owned gfx1201 tensor-graph LayerNormalization-17 over the last axis, f32: one wave a row, the row loaded a chunk of 32 at once and its sum and its sum of squared deviations added from +0 in ascending order one lane after another, the mean, variance and quotient correctly rounded divisions, the correctly rounded square root, then the scale and the optional bias, every operation separately rounded, denormals kept.",
    );
    out.comment("s[4:5] dst, s[6:7] x, s8 rows, s9 n, s10 f32(n), s11 epsilon");
    out.comment("s[28:29] scale, s[30:31] bias, s27 flags (bit 0: a bias)");
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[28:31], s[0:1], 0x10");
    out.line("s_load_dwordx4 s[8:11], s[0:1], 0x20");
    out.line("s_load_dword s27, s[0:1], 0x30");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("s12 = this wave's row: the workgroup's first row, then the wave");
    out.line(&format!("v_lshrrev_b32 v1, {}, v0", WAVE.trailing_zeros()));
    out.line("v_readfirstlane_b32 s12, v1");
    out.line(&format!(
        "s_lshl_b32 s13, ttmp9, {}",
        LAYERNORM_ROWS_PER_GROUP.trailing_zeros()
    ));
    out.line("s_add_u32 s12, s12, s13");
    out.line("s_cmp_ge_u32 s12, s8");
    out.line("s_cbranch_scc1 .Ldone");
    out.comment("v1 = the lane; s[16:17] the row's source, s[18:19] its destination");
    out.line(&format!("v_and_b32 v1, {}, v0", WAVE - 1));
    out.line("s_mul_i32 s14, s12, s9");
    out.line("s_lshl_b32 s14, s14, 2");
    out.line("s_add_u32 s16, s6, s14");
    out.line("s_addc_u32 s17, s7, 0");
    out.line("s_add_u32 s18, s4, s14");
    out.line("s_addc_u32 s19, s5, 0");
    out.comment("pass 1: v10 = the row's sum from +0, in ascending order");
    out.line("v_mov_b32 v10, 0");
    batch_pass(
        &mut out,
        ".Lsum",
        |out, c| out.line(&format!("global_load_dword v{}, v4, s[16:17]", LN_X + c)),
        |out, c| {
            out.line(&format!("v_mov_b32 v5, v{}", LN_X + c));
            serial_sum_count(out, &format!(".Lsum_lane{c}"), 10);
        },
    );
    out.comment("v11 = mean = sum / f32(n), correctly rounded");
    out.line("v_mov_b32 v12, s10");
    divide_f32(&mut out, 11, 10, 12, [13, 14, 15, 16, 17]);
    out.comment("pass 2: v18 = the sum of d * d from +0, d = x - mean, each operation rounded");
    out.line("v_mov_b32 v18, 0");
    batch_pass(
        &mut out,
        ".Lsquares",
        |out, c| out.line(&format!("global_load_dword v{}, v4, s[16:17]", LN_X + c)),
        |out, c| {
            out.line(&format!("v_mov_b32 v5, v{}", LN_X + c));
            deviation(out);
            out.line("v_mul_f32 v5, v5, v5");
            serial_sum_count(out, &format!(".Lsquares_lane{c}"), 18);
        },
    );
    out.comment("v19 = root = sqrt(squares / f32(n) + epsilon), each step correctly rounded");
    divide_f32(&mut out, 19, 18, 12, [13, 14, 15, 16, 17]);
    out.line("v_add_f32_e64 v19, v19, s11");
    sqrt(&mut out, 19, 20, 23);
    out.comment("pass 3: y = f32(d / root) * scale[i], + bias[i] where the flags say there is one");
    batch_pass(
        &mut out,
        ".Lnormal",
        |out, c| {
            out.line(&format!("global_load_dword v{}, v4, s[16:17]", LN_X + c));
            out.line(&format!(
                "global_load_dword v{}, v4, s[28:29]",
                LN_SCALE + c
            ));
            out.line("s_bitcmp1_b32 s27, 0");
            out.line(&format!("s_cbranch_scc0 .Lnobias{c}"));
            out.line(&format!("global_load_dword v{}, v4, s[30:31]", LN_BIAS + c));
            out.label(&format!(".Lnobias{c}"));
        },
        |out, c| {
            out.comment("the chunk's lanes only: v4 = the byte offset of the lane's element");
            out.line("v_add_nc_u32 v4, s20, v1");
            out.line(&format!("v_add_nc_u32 v4, {}, v4", WAVE * c));
            out.line("v_cmp_gt_u32 vcc_lo, s9, v4");
            out.line("s_mov_b32 exec_lo, vcc_lo");
            out.line("v_lshlrev_b32 v4, 2, v4");
            out.line(&format!("v_mov_b32 v5, v{}", LN_X + c));
            deviation(out);
            divide_f32(out, 5, 5, 19, [13, 14, 15, 16, 17]);
            out.line(&format!("v_mul_f32 v5, v5, v{}", LN_SCALE + c));
            out.line("s_bitcmp1_b32 s27, 0");
            out.line(&format!("s_cbranch_scc0 .Lunbiased{c}"));
            out.line(&format!("v_add_f32 v5, v5, v{}", LN_BIAS + c));
            out.label(&format!(".Lunbiased{c}"));
            out.line("global_store_dword v4, v5, s[18:19]");
            out.line("s_mov_b32 exec_lo, s21");
        },
    );
    out.label(".Ldone");
    out.line("s_endpgm");
    const { assert!(20 + SQRT_SCRATCH <= 25) };
    out.finish()
}

/// **MatMul-9** (`matmul-9-s11-v1`) on ranks 2 to 4, the batch axes broadcast, one output a thread.
///
/// Kernarg block (96 bytes; the backend's `graph_program::MatMulArguments`): `dst`, `a`, `b` (8
/// each), then the words `count`, `N` with its multiplier and shift, `M` with its, `B₁` (the inner
/// batch extent, 1 without one) with its, `K`, `A`'s outer and inner batch strides, `B`'s outer and
/// inner batch strides (zero on a broadcast or missing axis), and three words of padding.
///
/// Output `t = ((b₀ · B₁ + b₁) · M + m) · N + n` (row-major) is `acc + f32(a · b)` from `+0` over
/// `k` ascending, the product and the sum rounded apart (the oracle's order; the loads are issued
/// four `k` at a time, the operations stay one after another).
pub fn matmul() -> String {
    let mut out = Source::new(
        "graph_matmul_gfx1201_v1.s",
        "Project-owned gfx1201 tensor-graph MatMul-9 on ranks 2 to 4, f32, the batch axes broadcast: one output a thread, acc + f32(a * b) from +0 with k ascending, the product and the sum rounded apart, single-precision denormals kept.",
    );
    out.comment("s[4:5] dst, s[6:7] a, s[8:9] b, s10 count, s11/s12/s13 N, s14/s15/s16 M");
    out.comment("s17/s18/s19 B1, s20 K, s21/s22 a's batch strides, s23/s24 b's");
    out.line("s_load_dwordx16 s[4:19], s[0:1], 0x0");
    out.line("s_load_dwordx8 s[20:27], s[0:1], 0x40");
    out.line("s_waitcnt lgkmcnt(0)");
    flat_prologue(&mut out, 1, 10, 28, 29);
    out.comment("v3 = n, v5 = m, v6 = b0, v7 = b1");
    divide_vector(&mut out, 1, 12, 13, 2);
    out.line("v_mul_lo_u32 v3, v2, s11");
    out.line("v_sub_nc_u32 v3, v1, v3");
    divide_vector(&mut out, 2, 15, 16, 4);
    out.line("v_mul_lo_u32 v5, v4, s14");
    out.line("v_sub_nc_u32 v5, v2, v5");
    divide_vector(&mut out, 4, 18, 19, 6);
    out.line("v_mul_lo_u32 v7, v6, s17");
    out.line("v_sub_nc_u32 v7, v4, v7");
    out.comment("v8 = a's byte offset: b0 * as0 + b1 * as1 + m * K");
    out.line("v_mul_lo_u32 v8, v6, s21");
    out.line("v_mul_lo_u32 v11, v7, s22");
    out.line("v_add_nc_u32 v8, v8, v11");
    out.line("v_mul_lo_u32 v11, v5, s20");
    out.line("v_add_nc_u32 v8, v8, v11");
    out.line("v_lshlrev_b32 v8, 2, v8");
    out.comment("v9 = b's byte offset: b0 * bs0 + b1 * bs1 + n; s25 = a row of b in bytes");
    out.line("v_mul_lo_u32 v9, v6, s23");
    out.line("v_mul_lo_u32 v11, v7, s24");
    out.line("v_add_nc_u32 v9, v9, v11");
    out.line("v_add_nc_u32 v9, v9, v3");
    out.line("v_lshlrev_b32 v9, 2, v9");
    out.line("s_lshl_b32 s25, s11, 2");
    out.comment("v10 = the sum from +0; s26 = the k left");
    out.line("v_mov_b32 v10, 0");
    out.line("s_mov_b32 s26, s20");
    out.label(".Lbatch");
    out.line("s_cmp_lt_u32 s26, 4");
    out.line("s_cbranch_scc1 .Ltail");
    for j in 0..4 {
        out.line(&format!(
            "global_load_dword v{}, v8, s[6:7] offset:{}",
            11 + j,
            4 * j
        ));
    }
    out.line("v_mov_b32 v20, v9");
    out.line("v_add_nc_u32 v21, s25, v20");
    out.line("v_add_nc_u32 v22, s25, v21");
    out.line("v_add_nc_u32 v23, s25, v22");
    for j in 0..4 {
        out.line(&format!(
            "global_load_dword v{}, v{}, s[8:9]",
            15 + j,
            20 + j
        ));
    }
    out.line("v_add_nc_u32 v9, s25, v23");
    out.line("s_waitcnt vmcnt(0)");
    for j in 0..4 {
        out.line(&format!("v_mul_f32 v19, v{}, v{}", 11 + j, 15 + j));
        out.line("v_add_f32 v10, v10, v19");
    }
    out.line("v_add_nc_u32 v8, 16, v8");
    out.line("s_sub_u32 s26, s26, 4");
    out.line("s_branch .Lbatch");
    out.label(".Ltail");
    out.line("s_cmp_eq_u32 s26, 0");
    out.line("s_cbranch_scc1 .Lstore");
    out.line("global_load_dword v11, v8, s[6:7]");
    out.line("global_load_dword v15, v9, s[8:9]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_mul_f32 v19, v11, v15");
    out.line("v_add_f32 v10, v10, v19");
    out.line("v_add_nc_u32 v8, 4, v8");
    out.line("v_add_nc_u32 v9, s25, v9");
    out.line("s_sub_u32 s26, s26, 1");
    out.line("s_branch .Ltail");
    out.label(".Lstore");
    out.line("v_lshlrev_b32 v1, 2, v1");
    out.line("global_store_dword v1, v10, s[4:5]");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}
