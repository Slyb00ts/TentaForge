// =============================================================================
// File: graph_unary.rs
// Description: The elementwise programs of a tensor graph (TF-P02-080 S6, profile versions 3, 4 and 6): Relu-6, Sigmoid-6, HardSigmoid-6, Sqrt-6 (correctly rounded), Pow-7 with the exponent 2 (`x * x`), Reciprocal-13, Clip-13 and Cast-19 (f32 and the bool byte) over a contiguous range, chosen by a kernarg word, and BatchNormalization-9 (inference) with a correctly rounded square root and quotient, one element a thread.
// Example: kernel-forge graph-unary backends/amd/asm/graph_unary_gfx1201_v1.s
// =============================================================================

use super::graph_common::{
    SIGMOID_SCRATCH, SQRT_SCRATCH, divide_vector, flat_prologue, hardsigmoid, relu, sigmoid, sqrt,
};
use super::sampling::divide_f32;
use crate::asm::Source;

/// The selector word: Relu.
pub const RELU: u32 = 0;
/// The selector word: Sigmoid.
pub const SIGMOID: u32 = 1;
/// The selector word: HardSigmoid (profile version 3), with `alpha` and `beta` in the block.
pub const HARDSIGMOID: u32 = 2;
/// The selector word: Sqrt-6 (profile version 4), the correctly rounded square root.
pub const SQRT: u32 = 3;
/// The selector word: Pow-7 with the exponent 2 (profile version 4), `x * x` rounded once.
pub const SQUARE: u32 = 4;
/// The selector word: Reciprocal-13 (profile version 6), `1 / x` correctly rounded.
pub const RECIPROCAL: u32 = 5;
/// The selector word: Clip-13 (profile version 6), `alpha` the lower and `beta` the upper bound as
/// f32 bits (an absent bound is `-inf` or `+inf`, which no value is beyond).
pub const CLIP: u32 = 6;
/// The selector word: Cast-19 f32 to f32 (profile version 6), a copy of the bits.
pub const CAST_COPY: u32 = 7;
/// The selector word: Cast-19 f32 to the bool byte (profile version 6): `x != 0`, a NaN is true.
pub const CAST_TO_BOOL: u32 = 8;
/// The selector word: Cast-19 a byte to f32 (profile version 6): the byte's value, so `0.0` or `1.0` for a bool
/// (ADR-0045 amendment of 2026-11-30, the byte input, decision 5).
pub const CAST_FROM_BOOL: u32 = 9;
/// The selector word: Cast-19 the bool byte to the bool byte (profile version 6): `x != 0` as 0 or 1.
pub const CAST_BOOL: u32 = 10;
/// The selector word: the float ConstantOfShape-9 (profile version 7), every element `alpha` (f32 bits), the source unread.
pub const FILL: u32 = 11;
/// The selector word: a byte to its table's value (ADR-0045 amendment of 2026-11-30, the byte input): `table[byte]`, a table
/// of 256 f32 the host computed, its address in the `alpha` (low) and `beta` (high) words.
pub const BYTE_TABLE: u32 = 12;

/// Kernarg block (32 bytes): `dst` (8), `src` (8), `count` (4), `operation` (4: [`RELU`],
/// [`SIGMOID`], [`HARDSIGMOID`], [`SQRT`], [`SQUARE`], [`RECIPROCAL`], [`CLIP`], one of the four
/// casts, [`FILL`] or [`BYTE_TABLE`]), `alpha` and `beta` (f32 bits, read by HardSigmoid and Clip; the table's address for
/// [`BYTE_TABLE`]). The casts that read or write the bool byte and the table's source address one byte an element.
pub fn write() -> String {
    let mut out = Source::new(
        "graph_unary_gfx1201_v1.s",
        "Project-owned gfx1201 tensor-graph unary pass: Relu-6 as a NaN-keeping select, Sigmoid-6 as the S6 packet's exact hi/lo exp2 sequence with one Newton step, HardSigmoid-6 as a rounded product, a rounded sum and two selects, Sqrt-6 correctly rounded, Pow-7 (exponent 2) as one rounded product, Reciprocal-13 correctly rounded, Clip-13 as two selects, Cast-19 between f32 and the bool byte, the float ConstantOfShape-9 fill and a byte's value in a table of 256 f32, one element a thread, single-precision denormals kept.",
    );
    out.comment(
        "s[4:5] dst, s[6:7] src, s8 count, s9 operation (0 Relu, 1 Sigmoid, 2 HardSigmoid, 3 Sqrt, 4 x*x, 5 1/x, 6 Clip, 7-10 Cast, 11 fill, 12 byte table)",
    );
    out.comment(
        "s10 alpha, s11 beta (HardSigmoid; Clip's lower and upper bound; s[10:11] the byte table)",
    );
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[8:11], s[0:1], 0x10");
    out.line("s_waitcnt lgkmcnt(0)");
    flat_prologue(&mut out, 1, 8, 12, 13);
    out.comment("the casts that touch the bool byte address one byte an element");
    out.line(&format!("s_cmp_eq_u32 s9, {CAST_TO_BOOL}"));
    out.line("s_cbranch_scc1 .Lto_bool");
    out.line(&format!("s_cmp_eq_u32 s9, {CAST_FROM_BOOL}"));
    out.line("s_cbranch_scc1 .Lfrom_bool");
    out.line(&format!("s_cmp_eq_u32 s9, {CAST_BOOL}"));
    out.line("s_cbranch_scc1 .Lbool");
    out.line(&format!("s_cmp_eq_u32 s9, {BYTE_TABLE}"));
    out.line("s_cbranch_scc1 .Lbyte_table");
    out.line(&format!("s_cmp_eq_u32 s9, {FILL}"));
    out.line("s_cbranch_scc1 .Lfill");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line(&format!("s_cmp_eq_u32 s9, {SIGMOID}"));
    out.line("s_cbranch_scc1 .Lsigmoid");
    out.line(&format!("s_cmp_eq_u32 s9, {HARDSIGMOID}"));
    out.line("s_cbranch_scc1 .Lhardsigmoid");
    out.line(&format!("s_cmp_eq_u32 s9, {SQRT}"));
    out.line("s_cbranch_scc1 .Lsqrt");
    out.line(&format!("s_cmp_eq_u32 s9, {SQUARE}"));
    out.line("s_cbranch_scc1 .Lsquare");
    out.line(&format!("s_cmp_eq_u32 s9, {RECIPROCAL}"));
    out.line("s_cbranch_scc1 .Lreciprocal");
    out.line(&format!("s_cmp_eq_u32 s9, {CLIP}"));
    out.line("s_cbranch_scc1 .Lclip");
    out.line(&format!("s_cmp_eq_u32 s9, {CAST_COPY}"));
    out.line("s_cbranch_scc1 .Lstore");
    relu(&mut out, 3);
    out.line("s_branch .Lstore");
    out.label(".Lsqrt");
    sqrt(&mut out, 3, 4, 14);
    out.line("s_branch .Lstore");
    out.label(".Lsquare");
    out.comment("Pow-7 with the exponent 2: x * x, rounded once");
    out.line("v_mul_f32 v3, v3, v3");
    out.line("s_branch .Lstore");
    out.label(".Lhardsigmoid");
    hardsigmoid(&mut out, 3, 10, 11);
    out.line("s_branch .Lstore");
    out.label(".Lreciprocal");
    out.comment("Reciprocal-13: 1 / x, the correctly rounded quotient with denormals kept");
    out.line("v_mov_b32 v4, 1.0");
    divide_f32(&mut out, 3, 4, 3, [5, 6, 7, 8, 9]);
    out.line("s_branch .Lstore");
    out.label(".Lclip");
    out.comment("Clip-13: x < lo ? lo : x, then x > hi ? hi : x (a NaN fails both compares)");
    out.line("v_mov_b32 v4, s10");
    out.line("v_cmp_gt_f32 vcc_lo, s10, v3");
    out.line("v_cndmask_b32 v3, v3, v4, vcc_lo");
    out.line("v_mov_b32 v4, s11");
    out.line("v_cmp_lt_f32 vcc_lo, s11, v3");
    out.line("v_cndmask_b32 v3, v3, v4, vcc_lo");
    out.line("s_branch .Lstore");
    out.label(".Lfill");
    out.comment(
        "ConstantOfShape-9 (float): every element alpha, bit for bit; the source is not read",
    );
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("v_mov_b32 v3, s10");
    out.line("s_branch .Lstore");
    out.label(".Lsigmoid");
    sigmoid(&mut out, 3, 4);
    out.label(".Lstore");
    out.line("global_store_dword v2, v3, s[4:5]");
    out.line("s_branch .Ldone");
    out.label(".Lto_bool");
    out.comment("Cast f32 to bool: x != 0 (unordered counts as not equal, so a NaN is true)");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_cmp_neq_f32 vcc_lo, 0, v3");
    out.line("v_cndmask_b32_e64 v3, 0, 1, vcc_lo");
    out.line("global_store_byte v1, v3, s[4:5]");
    out.line("s_branch .Ldone");
    out.label(".Lfrom_bool");
    out.comment("Cast a byte to f32: the byte's value, exact (a bool's 0 or 1 is +0.0 or 1.0)");
    out.line("global_load_ubyte v3, v1, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_cvt_f32_u32 v3, v3");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("global_store_dword v2, v3, s[4:5]");
    out.line("s_branch .Ldone");
    out.label(".Lbyte_table");
    out.comment("a byte to its table's value: table[byte], the bits the host computed");
    out.line("global_load_ubyte v3, v1, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_lshlrev_b32 v3, 2, v3");
    out.line("global_load_dword v3, v3, s[10:11]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("global_store_dword v2, v3, s[4:5]");
    out.line("s_branch .Ldone");
    out.label(".Lbool");
    out.comment("Cast bool to bool: the byte normalised to 0 or 1");
    out.line("global_load_ubyte v3, v1, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_cmp_ne_u32 vcc_lo, 0, v3");
    out.line("v_cndmask_b32_e64 v3, 0, 1, vcc_lo");
    out.line("global_store_byte v1, v3, s[4:5]");
    out.label(".Ldone");
    out.line("s_endpgm");
    const { assert!(4 + SIGMOID_SCRATCH <= 16) };
    const { assert!(4 + SQRT_SCRATCH <= 16) };
    out.finish()
}

/// **BatchNormalization-9, inference form** (`batchnormalization-9-s10-v1`), one element a thread.
///
/// Kernarg block (80 bytes; the backend's `graph_program::BatchNormArguments`): `dst`, `x`,
/// `scale`, `bias`, `mean`, `var` (8 each), then `count`, the plane's multiplier and shift, `C`,
/// `C`'s multiplier and shift, `epsilon` (f32 bits) and a word of padding.
///
/// Element `i` is of channel `c = ⌊i / plane⌋ mod C`. In the oracle's order, each operation
/// rounded and none fused: `d = x − mean[c]`, `t = sqrt(var[c] + epsilon)` (correctly rounded,
/// [`sqrt`]), `q = d / t` (correctly rounded, the division idiom with denormals kept),
/// `y = f32(q · scale[c]) + bias[c]`.
pub fn batchnorm() -> String {
    let mut out = Source::new(
        "graph_batchnorm_gfx1201_v1.s",
        "Project-owned gfx1201 tensor-graph BatchNormalization-9 (inference), f32: one element a thread, d = x - mean, t = sqrt(var + eps) correctly rounded, q = d / t correctly rounded, y = q * scale + b, every operation rounded and none fused, single-precision denormals kept.",
    );
    out.comment("s[4:5] dst, s[6:7] x, s[8:9] scale, s[10:11] bias, s[12:13] mean, s[14:15] var");
    out.comment("s16 count, s17/s18 the plane's divisor, s19 C, s20/s21 C's divisor, s22 epsilon");
    out.line("s_load_dwordx16 s[4:19], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[20:23], s[0:1], 0x40");
    out.line("s_waitcnt lgkmcnt(0)");
    flat_prologue(&mut out, 1, 16, 24, 25);
    out.comment("v2 = i / plane, v3 = v2 / C; v2 = c = v2 - v3 * C");
    divide_vector(&mut out, 1, 17, 18, 2);
    divide_vector(&mut out, 2, 20, 21, 3);
    out.line("v_mul_lo_u32 v3, v3, s19");
    out.line("v_sub_nc_u32 v2, v2, v3");
    out.line("v_lshlrev_b32 v4, 2, v1");
    out.line("v_lshlrev_b32 v5, 2, v2");
    out.line("global_load_dword v6, v4, s[6:7]");
    out.line("global_load_dword v7, v5, s[12:13]");
    out.line("global_load_dword v8, v5, s[14:15]");
    out.line("global_load_dword v9, v5, s[8:9]");
    out.line("global_load_dword v10, v5, s[10:11]");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("d = x - mean");
    out.line("v_sub_f32 v6, v6, v7");
    out.comment("t = sqrt(var + epsilon)");
    out.line("v_add_f32 v8, s22, v8");
    sqrt(&mut out, 8, 11, 26);
    out.comment("q = d / t");
    divide_f32(&mut out, 6, 6, 8, [11, 12, 13, 14, 15]);
    out.comment("y = (q * scale) + b");
    out.line("v_mul_f32 v6, v6, v9");
    out.line("v_add_f32 v6, v6, v10");
    out.line("global_store_dword v4, v6, s[4:5]");
    out.label(".Ldone");
    out.line("s_endpgm");
    const { assert!(11 + SQRT_SCRATCH <= 16) };
    out.finish()
}
