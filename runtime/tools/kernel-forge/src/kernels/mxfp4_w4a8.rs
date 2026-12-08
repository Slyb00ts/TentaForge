// =============================================================================
// File: mxfp4_w4a8.rs
// Description: A lossy prototype (TF-P02-095 S14, default off; the product ported in S17): the MXFP4 prompt product with eight-bit float activations on v_wmma_f32_16x16x16_fp8_fp8 — the activation quantization to E4M3 under one single-precision scale a token, and the 128-row by 256-token product whose E2M1 weights enter the matrix unit as E4M3 with their block scales folded in against one reference exponent a row.
// Example: kernel-forge mxfp4-w4a8-t256 backends/amd/asm/mxfp4_w4a8_t256_gfx1201_v1.s
// =============================================================================

//! **The activations.** [`write_quantize`] reads the half-precision activation tile the MXFP4
//! products read (`kernels::gemm::reference_half_activation_tile`: 512 bytes a tile of sixteen
//! tokens by sixteen contraction values, a lane's eight values in `HALF_LANE_ORDER`), takes each
//! token's largest magnitude over all its columns, and writes the same tiles at 256 bytes, a lane's
//! eight values as E4M3 codes **in contraction order** under the token's scale `max |x| / 448`,
//! with the scale in single precision beside them. The checkpoint's own MXFP4 activation
//! quantization does not run: the activation is eight bits under a token's scale instead of four
//! under a 32-block's, which is a different answer.
//!
//! **The weights** ([`write`], the reference design's fragment-tiled product): the step is the
//! MXFP4 product's (eight E8M0 scales, 128 bytes of codes, element `b` of a lane's dword low and
//! `b + 4` high). For a row whose largest block scale is `e_max`, the reference is
//! `r = max(e_max - 6, 1)`, written once a plane by the product's mode 1; a block of scale `e` is
//! `d = e - r <= 6` and its codes become the E4M3 codes of `E2M1 · 2^d` by one `v_perm_b32`
//! lookup in a 32-entry table of `m · 2^d` rounded to nearest even — exact for `-8 <= d <= 6`
//! (fifteen binades), rounded into E4M3's subnormals below. The product is then
//! `acc · 2^(r - 127) · s_token`, applied once at the end: one accumulator a value and no scale in
//! the inner loop.
//!
//! **Not carried over from the half-precision product**: the cut sum (`SPLIT_ARGUMENT` is read as
//! zero), which exists to make one card answer a tensor-parallel pair's bits, and the in-product
//! normalization. The mirror store is kept.

use super::sampling::divide_f32;
use crate::asm::{LoadQueue, Source};

/// Bytes of one tile of the eight-bit activations: thirty-two lanes of eight codes.
pub const TILE_BYTES: usize = 256;
/// Rows one workgroup of the product answers.
pub const GROUP_ROWS: usize = 128;
/// Tokens one workgroup of the product answers.
pub const GROUP_TOKENS: usize = 256;
/// Where the 32-entry fold table sits in the group segment, after the two slab buffers.
const TABLE_OFFSET: usize = 2 * 8 * 4 * 256;
/// The group segment the product declares: two slab buffers and the table.
pub const SEGMENT_BYTES: usize = TABLE_OFFSET + 32 * 8;
const _: () = assert!(SEGMENT_BYTES == 16_640);
/// Bytes one 256-element step of a row occupies: eight E8M0 scales and 128 bytes of codes.
const STEP_BYTES: usize = 136;
const CODES_OFFSET: usize = 8;
/// Where the host writes the token scales among the product's arguments.
pub const TOKEN_SCALES_ARGUMENT: usize = 0x38;
/// Where it writes the rows' reference exponents, one byte a row.
pub const REFERENCES_ARGUMENT: usize = 0x40;
/// Where it writes the mode: zero multiplies, anything else writes the references.
pub const MODE_ARGUMENT: usize = 0x48;
/// Where it writes whether the result is added to what the output holds (the residual stream).
pub const ACCUMULATE_ARGUMENT: usize = 0x50;
/// Where it writes the byte offset of the compressed exchange's scales, or zero for `f32` rows.
pub const COMPRESS_ARGUMENT: usize = 0x58;
/// Mode 2's up projection's weights and references (`0x88`), and the tokens' maxima (`0x90`).
pub const GLU_UP_ARGUMENT: usize = 0x80;
pub const GLU_MAXIMA_ARGUMENT: usize = 0x90;
/// Features of the gate (and of the up projection) one workgroup of mode 2 answers.
pub const GLU_FEATURES: usize = 64;
/// **The tokens of a narrow product's tile the output holds** (TF-P02-104 S2-4), zero for all of them:
/// a single step's product reads its token as token zero of a sixteen-token tile and stores, adds and
/// mirrors that one row, so its output is the one row the step's other products write.
pub const STORED_TOKENS_ARGUMENT: usize = 0x98;
/// **Mode 2's GELU-tanh form** (Gemma 4's feed-forward, nonzero): `gelu(g) · u` as Gemma's `GeluGate` forms it, each
/// value then rounded to half precision before its token's maximum, so the maxima and the wide tile are those
/// `MxActivationFp8Maximum` and `MxActivationFp8` read from the gate's half-precision tile.
pub const GLU_GELU_ARGUMENT: usize = 0x9c;
/// The half-precision product's mirror arguments, kept.
const MIRROR_ARGUMENT: usize = 0x70;
const MIRROR_ROWS_ARGUMENT: usize = 0x6c;

/// The prologue both halves of the activation quantization share: `s11` tiles a part, `s12` the
/// part's first tile, `s13` this wave, `v1` the lane, `v3`/`v4` its bytes of a wide and a narrow
/// tile, `s24` the group and `s25` the part.
fn quantize_prologue(out: &mut Source) {
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_readfirstlane_b32 s13, v2");
    out.comment("the workgroup is group * parts + part; a part is (steps * 16) / parts tiles");
    out.line("s_mov_b32 s14, ttmp9");
    out.divide("s14", "s23", 5, 6, 7);
    out.line("v_readfirstlane_b32 s24, v5");
    out.line("v_readfirstlane_b32 s25, v6");
    out.line("s_lshl_b32 s11, s10, 4");
    out.line("s_mul_i32 s12, s24, s11");
    out.divide("s11", "s23", 5, 6, 7);
    out.line("v_readfirstlane_b32 s11, v5");
    out.line("s_mul_i32 s15, s25, s11");
    out.line("s_add_u32 s12, s12, s15");
    out.line("v_lshlrev_b32 v3, 4, v1");
    out.line("v_lshlrev_b32 v4, 3, v1");
}

/// **The first half of the activation quantization**: each token's largest magnitude over one part
/// of its group's tiles. Arguments: `0x00` the half-precision tile, `0x08` the partial maxima
/// (`f32 [group][part][16]`), `0x18` the 256-column steps a token holds, `0x1c` the parts. Grid:
/// groups times parts workgroups of 256 threads.
pub fn write_quantize_maximum() -> String {
    let mut out = Source::new(
        "mx_activation_fp8_maximum_gfx1201_v1.s",
        "Prototype gfx1201 first half of the E4M3 activation quantization (TF-P02-095 S14, lossy, default off): each of a group of sixteen tokens' largest magnitude over one part of its half-precision activation tiles, the eight waves of a workgroup reduced through the group segment.",
    );
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dword s10, s[0:1], 0x18");
    out.line("s_load_dword s23, s[0:1], 0x1c");
    out.line("s_waitcnt lgkmcnt(0)");
    quantize_prologue(&mut out);
    out.line("v_mov_b32 v5, 0");
    out.line("s_mov_b32 s14, s13");
    out.label(".Lmaximum");
    out.line("s_cmp_ge_u32 s14, s11");
    out.line("s_cbranch_scc1 .Lmaximum_done");
    out.line("s_add_u32 s15, s12, s14");
    out.line("s_lshl_b32 s15, s15, 9");
    out.line("v_add_u32 v6, s15, v3");
    out.line("global_load_dwordx4 v[8:11], v6, s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    for register in 0..4 {
        out.line(&format!("v_cvt_f32_f16 v12, v{}", 8 + register));
        out.line(&format!("v_lshrrev_b32 v13, 16, v{}", 8 + register));
        out.line("v_cvt_f32_f16 v13, v13");
        out.line("v_maximum_f32 v5, |v12|, v5");
        out.line("v_maximum_f32 v5, |v13|, v5");
    }
    out.line("s_add_u32 s14, s14, 8");
    out.line("s_branch .Lmaximum");
    out.label(".Lmaximum_done");
    out.comment("the eight waves' maxima through the group segment, then the token's two halves");
    out.line("v_lshlrev_b32 v6, 2, v0");
    out.line("ds_store_b32 v6, v5");
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line("s_cmp_eq_u32 s13, 0");
    out.line("s_cbranch_scc0 .Ldone");
    out.line("v_lshlrev_b32 v6, 2, v1");
    out.line("v_mov_b32 v5, 0");
    for wave in 0..8 {
        out.line(&format!("ds_load_b32 v7, v6 offset:{}", 128 * wave));
        out.line("s_wait_dscnt 0x0");
        out.line("v_maximum_f32 v5, v7, v5");
    }
    out.line("s_mov_b32 s28, 0x76543210");
    out.line("s_mov_b32 s29, 0xfedcba98");
    out.line("v_permlanex16_b32 v7, v5, s28, s29");
    out.line("v_maximum_f32 v5, v7, v5");
    out.comment("this part's sixteen maxima, from the first sixteen lanes");
    out.line("v_cmp_gt_u32_e32 vcc_lo, 16, v1");
    out.line("s_and_saveexec_b32 s16, vcc_lo");
    out.line("s_lshl_b32 s17, ttmp9, 6");
    out.line("v_lshlrev_b32 v6, 2, v1");
    out.line("v_add_u32 v6, s17, v6");
    out.line("global_store_dword v6, v5, s[6:7]");
    out.line("s_mov_b32 exec_lo, s16");
    out.label(".Ldone");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// **The second half of the activation quantization**: each token's scale `max |x| / 448` from its
/// parts' maxima, and the E4M3 codes of one part of its group's tiles, a lane's eight values in
/// contraction order. Arguments: `0x00` the half-precision tile, `0x08` the eight-bit tile, `0x10`
/// the token scales (`f32`), `0x18` the 256-column steps a token holds, `0x1c` the parts, `0x20`
/// the partial maxima. Grid: as [`write_quantize_maximum`].
#[allow(clippy::too_many_lines)]
pub fn write_quantize() -> String {
    let mut out = Source::new(
        "mx_activation_fp8_gfx1201_v1.s",
        "Prototype gfx1201 quantization of the MXFP4 products' half-precision activation tile to E4M3 under one single-precision scale a token, max|x|/448 (TF-P02-095 S14, lossy, default off): each workgroup one part of a group of sixteen tokens' tiles, each token's maximum folded from its parts'; the eight values of a lane are written in contraction order.",
    );
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[8:9], s[0:1], 0x10");
    out.line("s_load_dword s10, s[0:1], 0x18");
    out.line("s_load_dword s23, s[0:1], 0x1c");
    out.line("s_load_dwordx2 s[26:27], s[0:1], 0x20");
    out.line("s_waitcnt lgkmcnt(0)");
    quantize_prologue(&mut out);
    out.comment("the lane's token's maximum over the group's parts");
    out.line("v_and_b32 v7, 15, v1");
    out.line("v_lshlrev_b32 v7, 2, v7");
    out.line("s_mul_i32 s17, s24, s23");
    out.line("s_lshl_b32 s17, s17, 6");
    out.line("v_add_u32 v7, s17, v7");
    out.line("v_mov_b32 v5, 0");
    out.line("s_mov_b32 s14, 0");
    out.label(".Lparts");
    out.line("global_load_dword v8, v7, s[26:27]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_maximum_f32 v5, v8, v5");
    out.line("v_add_u32 v7, 64, v7");
    out.line("s_add_u32 s14, s14, 1");
    out.line("s_cmp_lt_u32 s14, s23");
    out.line("s_cbranch_scc1 .Lparts");
    out.comment("the scale, kept from zero, and its reciprocal");
    out.line("v_maximum_f32 v5, 0x0da24260, v5");
    out.line(&format!(
        "v_mul_f32 v14, {:#010x}, v5",
        (1.0f32 / 448.0).to_bits()
    ));
    out.line("v_rcp_f32 v15, v14");
    out.comment("part zero's wave zero writes the group's sixteen scales");
    out.line("s_or_b32 s16, s13, s25");
    out.line("s_cmp_eq_u32 s16, 0");
    out.line("s_cbranch_scc0 .Lscaled");
    out.line("v_cmp_gt_u32_e32 vcc_lo, 16, v1");
    out.line("s_and_saveexec_b32 s16, vcc_lo");
    out.line("s_lshl_b32 s17, s24, 6");
    out.line("v_lshlrev_b32 v6, 2, v1");
    out.line("v_add_u32 v6, s17, v6");
    out.line("global_store_dword v6, v14, s[8:9]");
    out.line("s_mov_b32 exec_lo, s16");
    out.label(".Lscaled");
    out.line(&format!("s_mov_b32 s18, {:#010x}", 448.0f32.to_bits()));
    out.line(&format!("s_mov_b32 s19, {:#010x}", (-448.0f32).to_bits()));
    out.line("s_mov_b32 s14, s13");
    out.label(".Lcodes");
    out.line("s_cmp_ge_u32 s14, s11");
    out.line("s_cbranch_scc1 .Ldone");
    out.line("s_add_u32 s15, s12, s14");
    out.line("s_lshl_b32 s20, s15, 9");
    out.line("v_add_u32 v6, s20, v3");
    out.line("global_load_dwordx4 v[8:11], v6, s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("a lane's halves stand 0 2 1 3 4 6 5 7; the codes are written 0 1 2 3 4 5 6 7");
    for register in 0..4 {
        let (low, high) = (16 + 2 * register, 17 + 2 * register);
        out.line(&format!("v_cvt_f32_f16 v{low}, v{}", 8 + register));
        out.line(&format!("v_lshrrev_b32 v{high}, 16, v{}", 8 + register));
        out.line(&format!("v_cvt_f32_f16 v{high}, v{high}"));
    }
    for value in 16..24 {
        out.line(&format!("v_mul_f32 v{value}, v15, v{value}"));
        out.line(&format!("v_maximum_f32 v{value}, s19, v{value}"));
        out.line(&format!("v_minimum_f32 v{value}, s18, v{value}"));
    }
    // half positions p hold elements [0, 2, 1, 3, 4, 6, 5, 7]: element k is at v(16 + p)
    out.line("v_cvt_pk_fp8_f32 v24, v16, v18");
    out.line("v_cvt_pk_fp8_f32 v24, v17, v19 op_sel:[0,0,1]");
    out.line("v_cvt_pk_fp8_f32 v25, v20, v22");
    out.line("v_cvt_pk_fp8_f32 v25, v21, v23 op_sel:[0,0,1]");
    out.line("s_lshl_b32 s20, s15, 8");
    out.line("v_add_u32 v6, s20, v4");
    out.line("global_store_dwordx2 v6, v[24:25], s[6:7]");
    out.line("s_add_u32 s14, s14, 8");
    out.line("s_branch .Lcodes");
    out.label(".Ldone");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// **The product** (TF-P02-095 S17, the port of the reference design's fragment-tiled W4A8
/// product): a workgroup of eight waves multiplies 128 rows by 256 tokens, wave `w` the 64 rows
/// `(w % 2) * 64` by the 64 tokens `(w / 2) * 64` — four row tiles by four token tiles, sixteen
/// accumulators, sixteen matrix instructions a sixteen-value step and nothing else in the inner
/// loop.
///
/// Arguments: the half-precision 256-token product's block (`0x00` output `f32 [token][row]`,
/// `0x08` weights, `0x10` the eight-bit activation tile, `0x18` steps, `0x1c` the output row
/// stride, `0x20`/`0x24` the 256-token tiles as a shift and a mask, `0x6c`/`0x70` the mirror,
/// `0x78` the plane's row-group shift), with `0x38` the token scales, `0x40` the rows' reference
/// exponents (one byte a row), `0x48` the mode: zero multiplies, anything else writes the
/// reference exponents of the workgroup's rows and stops (one dispatch a plane, once), and `0x50`
/// whether the result is added to what the output already holds; `0x58`, when nonzero, writes the
/// result (and its mirror) compressed for a tensor-parallel exchange instead: E4M3 one byte a value
/// at `token * stride + row` under one `f32` scale a token and 64 rows, `max |x| / 448`, the scales
/// at that byte offset, `(token * stride / 64 + row / 64) * 4` into it.
///
/// **Mode 2 is the gated activation of the feed-forward network** (the S16 fold, on the eight-bit
/// instruction): the workgroup stages 64 features of the gate (`0x08`, references `0x40`) and the
/// same 64 of the up projection (`0x80`, references `0x88`), each wave two row tiles of each, and
/// writes `g * u * sigma(g)` in half precision into the wide tile at `0x00` (`0x1c` the features;
/// a sixteen-token by sixteen-feature tile is 512 bytes, a lane's eight values where the E4M3
/// operand will hold them), with each token's largest magnitude folded into the maxima at `0x90`
/// by an atomic maximum. Grid: features / 64 times the 256-token tiles.
///
/// **The weights.** Each 64-value slab (a quarter of a 256-value step) of the 128 rows is staged
/// once through the group segment in fragment order — 256 contiguous bytes a row tile and
/// sixteen-value step, a lane's eight bytes where the matrix instruction reads them — by the 256
/// threads, thread `t` the row `t / 2`, half `t % 2`: one sixteen-byte load of four groups' codes,
/// and for each 32-block one lookup of the E4M3 codes of the eight E2M1 magnitudes times
/// `2^(e - r)` in a 32-entry table the workgroup writes at its start (`v_cvt_pk_fp8_f32` of
/// `m · 2^d`, round to nearest even, so `d` down to `-8` is exact and below that rounds into
/// E4M3's subnormals rather than flushing). `r = max(e_max - 6, 1)` is the row's reference: no
/// code exceeds `6 · 2^6 = 384`. Two slab buffers, one barrier a slab.
///
/// **The activations** are the fragment-tiled E4M3 tile (`TILE_BYTES` a sixteen-token by
/// sixteen-value tile), each fragment one 8-byte load straight into the register the matrix
/// instruction reads, from wave-uniform scalar bases. The result is `acc · 2^(r - 127) · s_token`,
/// applied once at the end. Loads are never predicated: the plane's rows are a multiple of 128 and
/// a pass a multiple of 256 tokens, which the caller checks.
#[allow(clippy::too_many_lines)]
pub fn write() -> String {
    const TM: usize = 4;
    const TN: usize = 4;
    const KS: usize = 4;
    const SLAB_BYTES: usize = 8 * KS * 256;
    let acc = |i: usize, jj: usize| 8 + 8 * (i * TN + jj);
    let afrag = |i: usize, ks: usize| 136 + 2 * (i * KS + ks);
    let wfrag = |b: usize, jj: usize| 168 + 8 * b + 2 * jj;
    let codes = |q: usize| 184 + 4 * q;
    let scales = 200;
    let table = |u: usize| 202 + 2 * u;
    let unpacked = |i: usize| 206 + 2 * i;
    let (t0, t1, t2, t3) = (214, 215, 216, 217);
    let (refp, store_at, read_at, a_off, wcode, wrec) = (218, 219, 220, 221, 222, 7);
    let read_hi = 223;

    let mut out = Source::new(
        "mxfp4_w4a8_t256_gfx1201_v1.s",
        "Prototype gfx1201 MXFP4 prompt product with eight-bit float activations on v_wmma_f32_16x16x16_fp8_fp8 (TF-P02-095 S17, lossy, default off): eight waves multiply 128 rows by 256 tokens, four row tiles by four token tiles a wave; the weights are staged once a 64-value slab through the group segment in fragment order, their block scales folded into the E4M3 codes by a table lookup against the row's reference exponent, the activations read straight into the matrix operands from the fragment-tiled E4M3 tile; the row's reference and the token's scale are applied once at the end. Mode 1 writes the rows' reference exponents.",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line(&format!(
        "s_load_dwordx2 s[30:31], s[0:1], {TOKEN_SCALES_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dwordx2 s[36:37], s[0:1], {REFERENCES_ARGUMENT:#x}"
    ));
    out.line(&format!("s_load_dword s38, s[0:1], {MODE_ARGUMENT:#x}"));
    out.line(&format!(
        "s_load_dword s32, s[0:1], {ACCUMULATE_ARGUMENT:#x}"
    ));
    out.line(&format!("s_load_dword s52, s[0:1], {COMPRESS_ARGUMENT:#x}"));
    out.line("s_load_dword s25, s[0:1], 0x78");
    out.line(&format!(
        "s_load_dwordx4 s[48:51], s[0:1], {GLU_UP_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dwordx2 s[54:55], s[0:1], {GLU_MAXIMA_ARGUMENT:#x}"
    ));
    out.line(&format!("s_load_dword s64, s[0:1], {GLU_GELU_ARGUMENT:#x}"));
    out.line(&format!(
        "s_load_dwordx2 s[34:35], s[0:1], {MIRROR_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dword s33, s[0:1], {MIRROR_ROWS_ARGUMENT:#x}"
    ));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    out.line("v_readfirstlane_b32 s28, v2");
    out.line("s_mov_b32 s14, ttmp9");
    out.line("s_and_b32 s15, s14, s13");
    out.line("s_lshr_b32 s16, s14, s12");
    out.line(&format!("s_mul_i32 s17, s16, {GROUP_ROWS}"));
    out.line(&format!("s_lshl_b32 s19, s15, {}", GROUP_TOKENS.ilog2()));
    out.comment("A shift of zero is row-major and anything else is a group stride with an offset");
    out.comment("inside it, exactly as for the other resident products.");
    out.line(&format!("s_mul_i32 s18, s10, {STEP_BYTES}"));
    out.line("s_lshl_b32 s18, s18, s25");
    out.line(&format!("s_lshl_b32 s26, {STEP_BYTES}, s25"));
    out.line("s_lshl_b32 s27, 1, s25");
    out.line("s_add_i32 s27, s27, -1");
    out.comment("the staging row t / 2 and half t % 2, and the row's step-zero record");
    out.line("v_lshrrev_b32 v5, 1, v0");
    out.line("v_and_b32 v6, 1, v0");
    out.comment(
        "mode 2 stages 64 features of the gate (waves 0..3) and the same of the up projection",
    );
    out.line("s_mov_b64 s[56:57], s[6:7]");
    out.line("s_mov_b64 s[58:59], s[36:37]");
    out.line("s_cmp_eq_u32 s38, 2");
    out.line("s_cbranch_scc0 .Lplainrows");
    out.line(&format!("s_lshl_b32 s60, s16, {}", GLU_FEATURES.ilog2()));
    out.line("s_cmp_ge_u32 s28, 4");
    out.line("s_cselect_b64 s[56:57], s[48:49], s[6:7]");
    out.line("s_cselect_b64 s[58:59], s[50:51], s[36:37]");
    out.line(&format!("v_and_b32 v9, {}, v5", GLU_FEATURES - 1));
    out.line("v_add_u32 v9, s60, v9");
    out.line("s_branch .Lrows");
    out.label(".Lplainrows");
    out.line("v_add_u32 v9, s17, v5");
    out.label(".Lrows");
    out.line("v_lshrrev_b32 v10, s25, v9");
    out.line(&format!("v_mul_lo_u32 v{wrec}, s18, v10"));
    out.line("v_and_b32 v10, s27, v9");
    out.line(&format!("v_mul_u32_u24 v10, {STEP_BYTES}, v10"));
    out.line(&format!("v_add_u32 v{wrec}, v10, v{wrec}"));
    out.line("s_cmp_eq_u32 s38, 1");
    out.line("s_cbranch_scc1 .Lreference");

    out.comment("the row's reference exponent less 25: the table's index is e - r + 25");
    let mut queue = LoadQueue::default();
    out.line("global_load_ubyte v10, v9, s[58:59]");
    queue.issue("ref", 1);
    out.line(&format!("v_lshlrev_b32 v11, {}, v6", 6));
    out.line(&format!(
        "v_add3_u32 v{wcode}, v{wrec}, v11, {CODES_OFFSET}"
    ));
    out.comment("step zero's scales and the codes of this thread's half for its four slabs");
    out.line(&format!(
        "global_load_dwordx2 v[{scales}:{}], v{wrec}, s[56:57]",
        scales + 1
    ));
    for q in 0..4 {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{wcode}, s[56:57] offset:{}",
            codes(q),
            codes(q) + 3,
            16 * q
        ));
    }
    queue.issue("codes", 5);

    out.comment("**The table**: thread t < 32 writes the E4M3 codes of 0, 0.5, 1, 1.5, 2, 3, 4, 6");
    out.comment("times 2^(t - 25), rounded to nearest even, at 8t of the segment's table");
    out.line("v_cmp_gt_u32_e32 vcc_lo, 32, v0");
    out.line("s_and_saveexec_b32 s39, vcc_lo");
    out.line("v_subrev_nc_u32 v11, 25, v0");
    for (index, magnitude) in [0.5f32, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0].iter().enumerate() {
        out.line(&format!(
            "v_ldexp_f32 v{}, {:#010x}, v11",
            12 + index,
            magnitude.to_bits()
        ));
    }
    out.line("v_cvt_pk_fp8_f32 v19, 0, v12");
    out.line("v_cvt_pk_fp8_f32 v19, v13, v14 op_sel:[0,0,1]");
    out.line("v_cvt_pk_fp8_f32 v20, v15, v16");
    out.line("v_cvt_pk_fp8_f32 v20, v17, v18 op_sel:[0,0,1]");
    out.line("v_lshlrev_b32 v11, 3, v0");
    out.line(&format!("ds_store_b64 v11, v[19:20] offset:{TABLE_OFFSET}"));
    out.line("s_mov_b32 exec_lo, s39");

    out.comment("wave w: s29 = w / 2 its tokens' sixty-fours, s28 = w % 2 its rows' sixty-fours");
    out.line("s_lshr_b32 s29, s28, 1");
    out.line("s_and_b32 s28, s28, 1");
    out.comment(
        "the activation tile's bases, one a token tile of the wave: steps * 16 tiles of 256 B",
    );
    out.line(&format!(
        "s_lshl_b32 s20, s10, {}",
        (16 * TILE_BYTES).ilog2()
    ));
    out.line("s_lshl_b32 s39, s15, 4");
    out.line("s_lshl_b32 s40, s29, 2");
    out.line("s_add_u32 s39, s39, s40");
    out.line("s_mul_i32 s39, s39, s20");
    out.line("s_add_u32 s40, s8, s39");
    out.line("s_addc_u32 s41, s9, 0");
    for i in 1..TM {
        out.line(&format!("s_add_u32 s{}, s{}, s20", 40 + 2 * i, 38 + 2 * i));
        out.line(&format!("s_addc_u32 s{}, s{}, 0", 41 + 2 * i, 39 + 2 * i));
    }
    out.line(&format!("v_lshlrev_b32 v{a_off}, 3, v1"));
    out.comment("the wave's row tiles: 4w..4w+3, or in mode 2 its two of the gate's and the same");
    out.comment("two of the up projection's, so a lane holds the gate and up of the same features");
    out.line("s_mov_b32 s61, 2048");
    out.line("s_cmp_eq_u32 s38, 2");
    out.line("s_cselect_b32 s61, 4096, s61");
    out.line("s_cselect_b32 s39, 11, 12");
    out.line("s_lshl_b32 s39, s28, s39");
    out.line(&format!("v_add_u32 v{read_at}, s39, v{a_off}"));
    out.line(&format!("v_add_u32 v{read_hi}, s61, v{read_at}"));
    out.comment("the staging store: row tile r / 16, lane (t % 2) * 16 + r % 16");
    out.line("v_lshrrev_b32 v11, 4, v5");
    out.line("v_lshlrev_b32 v11, 10, v11");
    out.line("v_and_b32 v12, 15, v5");
    out.line("v_lshl_or_b32 v12, v6, 4, v12");
    out.line(&format!("v_lshl_add_u32 v{store_at}, v12, 3, v11"));
    out.line("s_mov_b32 s22, 0x07070707");
    out.line("s_mov_b32 s23, 0x80808080");
    out.line("s_add_i32 s24, s10, -1");
    queue.wait(&mut out, "ref");
    out.line(&format!("v_subrev_nc_u32 v{refp}, 25, v10"));
    for index in 0..8 * TM * TN {
        out.line(&format!("v_mov_b32 v{}, 0", 8 + index));
    }
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line("s_mov_b32 s21, 0");
    out.label(".Lstep");
    for q in 0..4 {
        out.comment(&format!("slab {q}: the wave's activation fragments"));
        for i in 0..TM {
            for ks in 0..KS {
                out.line(&format!(
                    "global_load_dwordx2 v[{}:{}], v{a_off}, s[{}:{}] offset:{}",
                    afrag(i, ks),
                    afrag(i, ks) + 1,
                    40 + 2 * i,
                    41 + 2 * i,
                    256 * ks
                ));
            }
        }
        queue.issue("a", TM * KS);
        out.line(&format!("v_add_u32 v{a_off}, {}, v{a_off}", 256 * KS));
        if q == 0 {
            queue.wait(&mut out, "codes");
        }
        out.comment("the two 32-blocks' tables at e - r");
        for u in 0..2 {
            let block = 2 * q + u;
            let temp = [t0, t1][u];
            out.line(&format!(
                "v_bfe_u32 v{temp}, v{}, {}, 8",
                scales + block / 4,
                8 * (block % 4)
            ));
            out.line(&format!("v_sub_nc_u32 v{temp}, v{temp}, v{refp}"));
            out.line(&format!("v_med3_i32 v{temp}, v{temp}, 0, 31"));
            out.line(&format!("v_lshlrev_b32 v{temp}, 3, v{temp}"));
            out.line(&format!(
                "ds_load_b64 v[{}:{}], v{temp} offset:{TABLE_OFFSET}",
                table(u),
                table(u) + 1
            ));
        }
        out.line("s_wait_dscnt 0x0");
        out.comment("four groups: elements 0..3 the low nibbles, 4..7 the high ones");
        for i in 0..4 {
            let word = codes(q) + i;
            let (low, high) = (table(i / 2), table(i / 2) + 1);
            let (lo, hi) = (unpacked(i), unpacked(i) + 1);
            out.line(&format!("v_and_b32 v{t0}, s22, v{word}"));
            out.line(&format!("v_lshrrev_b32 v{t1}, 4, v{word}"));
            out.line(&format!("v_and_b32 v{t1}, s22, v{t1}"));
            out.line(&format!("v_perm_b32 v{lo}, v{high}, v{low}, v{t0}"));
            out.line(&format!("v_perm_b32 v{hi}, v{high}, v{low}, v{t1}"));
            out.line(&format!("v_lshlrev_b32 v{t2}, 4, v{word}"));
            out.line(&format!("v_and_or_b32 v{lo}, v{t2}, s23, v{lo}"));
            out.line(&format!("v_and_or_b32 v{hi}, v{word}, s23, v{hi}"));
            out.line(&format!(
                "ds_store_b64 v{store_at}, v[{lo}:{hi}] offset:{}",
                (q % 2) * SLAB_BYTES + i * 256
            ));
        }
        if q == 3 {
            out.comment("the next step's scales and codes, the last step's again on the last");
            out.line("s_cmp_lt_u32 s21, s24");
            out.line("s_cselect_b32 s39, s26, 0");
            out.line(&format!("v_add_u32 v{wrec}, s39, v{wrec}"));
            out.line(&format!("v_add_u32 v{wcode}, s39, v{wcode}"));
            out.line(&format!(
                "global_load_dwordx2 v[{scales}:{}], v{wrec}, s[56:57]",
                scales + 1
            ));
            for slab in 0..4 {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{wcode}, s[56:57] offset:{}",
                    codes(slab),
                    codes(slab) + 3,
                    16 * slab
                ));
            }
            queue.issue("next codes", 5);
        }
        out.line("s_wait_dscnt 0x0");
        out.line("s_barrier_signal -1");
        out.line("s_barrier_wait -1");
        queue.wait(&mut out, "a");
        let load = |out: &mut Source, buffer: usize, ks: usize| {
            for jj in 0..TN {
                out.line(&format!(
                    "ds_load_b64 v[{}:{}], v{} offset:{}",
                    wfrag(buffer, jj),
                    wfrag(buffer, jj) + 1,
                    if jj < 2 { read_at } else { read_hi },
                    (q % 2) * SLAB_BYTES + (jj % 2) * KS * 256 + ks * 256
                ));
            }
        };
        load(&mut out, 0, 0);
        for ks in 0..KS {
            if ks + 1 < KS {
                load(&mut out, (ks + 1) % 2, ks + 1);
                out.line(&format!("s_wait_dscnt {TN:#x}"));
            } else {
                out.line("s_wait_dscnt 0x0");
            }
            for i in 0..TM {
                for jj in 0..TN {
                    let target = acc(i, jj);
                    out.line(&format!(
                        "v_wmma_f32_16x16x16_fp8_fp8 v[{target}:{}], v[{}:{}], v[{}:{}], v[{target}:{}]",
                        target + 7,
                        wfrag(ks % 2, jj),
                        wfrag(ks % 2, jj) + 1,
                        afrag(i, ks),
                        afrag(i, ks) + 1,
                        target + 7
                    ));
                }
            }
        }
    }
    queue.next_step();
    out.line("s_add_u32 s21, s21, 1");
    out.line("s_cmp_lt_u32 s21, s10");
    out.line("s_cbranch_scc1 .Lstep");
    out.line("s_cmp_eq_u32 s38, 2");
    out.line("s_cbranch_scc1 .Lglu");

    out.comment("each value times 2^(r - 127) of its row and the scale of its token");
    out.line("s_lshl_b32 s39, s29, 6");
    out.line("s_add_u32 s39, s39, s19");
    out.line(&format!("v_add_u32 v{t0}, s39, v3"));
    out.line(&format!("v_lshlrev_b32 v{t1}, 2, v{t0}"));
    for i in 0..TM {
        out.line(&format!(
            "global_load_dword v{}, v{t1}, s[30:31] offset:{}",
            136 + i,
            64 * i
        ));
    }
    out.line("s_lshl_b32 s40, s28, 6");
    out.line("s_add_u32 s40, s40, s17");
    out.line(&format!("v_lshlrev_b32 v{t2}, 3, v4"));
    out.line(&format!("v_add_u32 v{t2}, s40, v{t2}"));
    for jj in 0..TN {
        out.line(&format!(
            "global_load_dwordx2 v[{}:{}], v{t2}, s[36:37] offset:{}",
            168 + 2 * jj,
            169 + 2 * jj,
            16 * jj
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    let factor = |jj: usize, e: usize| 176 + 8 * jj + e;
    for jj in 0..TN {
        for e in 0..8 {
            out.line(&format!(
                "v_bfe_u32 v{}, v{}, {}, 8",
                factor(jj, e),
                168 + 2 * jj + e / 4,
                8 * (e % 4)
            ));
            out.line(&format!("v_lshlrev_b32 v{0}, 23, v{0}", factor(jj, e)));
        }
    }
    for i in 0..TM {
        for jj in 0..TN {
            for e in 0..8 {
                let target = acc(i, jj) + e;
                out.line(&format!(
                    "v_mul_f32 v{target}, v{}, v{target}",
                    factor(jj, e)
                ));
                out.line(&format!("v_mul_f32 v{target}, v{}, v{target}", 136 + i));
            }
        }
    }
    let store = |out: &mut Source, base: &str| {
        for i in 0..TM {
            out.line(&format!("v_add_u32 v{t3}, {}, v{t0}", 16 * i));
            out.line(&format!("v_mul_lo_u32 v{t3}, s11, v{t3}"));
            out.line(&format!("v_add_u32 v{t3}, v{t2}, v{t3}"));
            out.line(&format!("v_lshlrev_b32 v{t3}, 2, v{t3}"));
            for jj in 0..TN {
                let source = acc(i, jj);
                out.line(&format!(
                    "global_store_dwordx4 v{t3}, v[{source}:{}], {base} offset:{}",
                    source + 3,
                    64 * jj
                ));
                out.line(&format!(
                    "global_store_dwordx4 v{t3}, v[{}:{}], {base} offset:{}",
                    source + 4,
                    source + 7,
                    64 * jj + 16
                ));
            }
        }
    };
    out.line("s_cmp_lg_u32 s52, 0");
    out.line("s_cbranch_scc1 .Lcompressed");
    out.comment("the result, token major: added to what the output holds when s32 says so");
    out.line("s_cmp_eq_u32 s32, 0");
    out.line("s_cbranch_scc1 .Lstore");
    for i in 0..TM {
        out.line(&format!("v_add_u32 v{t3}, {}, v{t0}", 16 * i));
        out.line(&format!("v_mul_lo_u32 v{t3}, s11, v{t3}"));
        out.line(&format!("v_add_u32 v{t3}, v{t2}, v{t3}"));
        out.line(&format!("v_lshlrev_b32 v{t3}, 2, v{t3}"));
        for jj in 0..TN {
            for half in 0..2 {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{t3}, s[4:5] offset:{}",
                    140 + 8 * jj + 4 * half,
                    143 + 8 * jj + 4 * half,
                    64 * jj + 16 * half
                ));
            }
        }
        out.line("s_waitcnt vmcnt(0)");
        for jj in 0..TN {
            for e in 0..8 {
                let target = acc(i, jj) + e;
                out.line(&format!(
                    "v_add_f32 v{target}, v{}, v{target}",
                    140 + 8 * jj + e
                ));
            }
        }
        for jj in 0..TN {
            let source = acc(i, jj);
            out.line(&format!(
                "global_store_dwordx4 v{t3}, v[{source}:{}], s[4:5] offset:{}",
                source + 3,
                64 * jj
            ));
            out.line(&format!(
                "global_store_dwordx4 v{t3}, v[{}:{}], s[4:5] offset:{}",
                source + 4,
                source + 7,
                64 * jj + 16
            ));
        }
    }
    out.line("s_branch .Lstored");
    out.label(".Lstore");
    store(&mut out, "s[4:5]");
    out.label(".Lstored");
    out.line("s_cmp_eq_u64 s[34:35], 0");
    out.line("s_cbranch_scc1 .Lnomirror");
    out.comment("the mirror holds the tokens below its row count");
    for i in 0..TM {
        out.line(&format!("v_add_u32 v{t3}, {}, v{t0}", 16 * i));
        out.line(&format!("v_cmp_gt_u32_e32 vcc_lo, s33, v{t3}"));
        out.line("s_and_saveexec_b32 s39, vcc_lo");
        out.line(&format!("v_mul_lo_u32 v{t3}, s11, v{t3}"));
        out.line(&format!("v_add_u32 v{t3}, v{t2}, v{t3}"));
        out.line(&format!("v_lshlrev_b32 v{t3}, 2, v{t3}"));
        for jj in 0..TN {
            let source = acc(i, jj);
            out.line(&format!(
                "global_store_dwordx4 v{t3}, v[{source}:{}], s[34:35] offset:{}",
                source + 3,
                64 * jj
            ));
            out.line(&format!(
                "global_store_dwordx4 v{t3}, v[{}:{}], s[34:35] offset:{}",
                source + 4,
                source + 7,
                64 * jj + 16
            ));
        }
        out.line("s_mov_b32 exec_lo, s39");
    }
    out.label(".Lnomirror");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");

    out.comment(
        "**The compressed exchange** (s52 nonzero): each token's values over the wave's 64",
    );
    out.comment("rows as E4M3 under max|x|/448, one byte a value at token * stride + row, and the");
    out.comment("scale at s52 + (token * stride / 64 + row / 64) * 4, here and in the mirror");
    out.label(".Lcompressed");
    out.line("s_mov_b32 s62, 0x76543210");
    out.line("s_mov_b32 s63, 0xfedcba98");
    out.line(&format!("s_mov_b32 s44, {:#010x}", 448.0f32.to_bits()));
    out.line(&format!("s_mov_b32 s45, {:#010x}", (-448.0f32).to_bits()));
    out.line("s_lshr_b32 s53, s11, 6");
    out.comment("the scale's row block: (first row of the wave) / 64");
    out.line("s_lshr_b32 s46, s40, 6");
    for i in 0..TM {
        out.line("v_mov_b32 v140, 0");
        for jj in 0..TN {
            for e in 0..8 {
                out.line(&format!("v_maximum_f32 v140, |v{}|, v140", acc(i, jj) + e));
            }
        }
        out.line("v_permlanex16_b32 v141, v140, s62, s63");
        out.line("v_maximum_f32 v140, v141, v140");
        out.line("v_maximum_f32 v140, 0x0da24260, v140");
        out.line(&format!(
            "v_mul_f32 v{}, {:#010x}, v140",
            144 + i,
            (1.0f32 / 448.0).to_bits()
        ));
        out.line(&format!("v_rcp_f32 v{}, v{}", 148 + i, 144 + i));
    }
    for i in 0..TM {
        for jj in 0..TN {
            for e in 0..8 {
                let value = acc(i, jj) + e;
                out.line(&format!("v_mul_f32 v{value}, v{}, v{value}", 148 + i));
                out.line(&format!("v_maximum_f32 v{value}, s45, v{value}"));
                out.line(&format!("v_minimum_f32 v{value}, s44, v{value}"));
            }
            let (low, high) = (152 + 2 * jj, 153 + 2 * jj);
            let at = acc(i, jj);
            out.line(&format!("v_cvt_pk_fp8_f32 v{low}, v{at}, v{}", at + 1));
            out.line(&format!(
                "v_cvt_pk_fp8_f32 v{low}, v{}, v{} op_sel:[0,0,1]",
                at + 2,
                at + 3
            ));
            out.line(&format!(
                "v_cvt_pk_fp8_f32 v{high}, v{}, v{}",
                at + 4,
                at + 5
            ));
            out.line(&format!(
                "v_cvt_pk_fp8_f32 v{high}, v{}, v{} op_sel:[0,0,1]",
                at + 6,
                at + 7
            ));
        }
        out.comment("the codes: token t_i's byte row");
        out.line(&format!("v_add_u32 v{t3}, {}, v{t0}", 16 * i));
        out.line(&format!("v_mul_lo_u32 v{}, s53, v{t3}", 160));
        out.line(&format!("v_mul_lo_u32 v{t3}, s11, v{t3}"));
        out.line(&format!("v_add_u32 v{t3}, v{t2}, v{t3}"));
        out.line("v_add_u32 v160, s46, v160");
        out.line("v_lshlrev_b32 v160, 2, v160");
        out.line("v_add_u32 v160, s52, v160");
        for (base, guard) in [("s[4:5]", false), ("s[34:35]", true)] {
            if guard {
                out.line("s_cmp_eq_u64 s[34:35], 0");
                out.line(&format!("s_cbranch_scc1 .Lcompressednomirror{i}"));
                out.line(&format!("v_add_u32 v161, {}, v{t0}", 16 * i));
                out.line("v_cmp_gt_u32_e32 vcc_lo, s33, v161");
                out.line("s_and_saveexec_b32 s39, vcc_lo");
            }
            for jj in 0..TN {
                out.line(&format!(
                    "global_store_dwordx2 v{t3}, v[{}:{}], {base} offset:{}",
                    152 + 2 * jj,
                    153 + 2 * jj,
                    16 * jj
                ));
            }
            out.comment("the scale, from the lanes that hold the token's first rows");
            out.line("v_cmp_gt_u32_e32 vcc_lo, 16, v1");
            out.line("s_and_saveexec_b32 s47, vcc_lo");
            out.line(&format!("global_store_dword v160, v{}, {base}", 144 + i));
            out.line("s_mov_b32 exec_lo, s47");
            if guard {
                out.line("s_mov_b32 exec_lo, s39");
                out.label(&format!(".Lcompressednomirror{i}"));
            }
        }
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");

    out.comment("**Mode 2: the gated activation.** g and u of the same features, each times its");
    out.comment("row's 2^(r - 127) and the token's scale; p = g * u * sigma(g) as SiluHalf forms");
    out.comment("it; each token's largest |p| into the maxima; p in half precision into the wide");
    out.comment("tile, a lane's eight values where its E4M3 operand will be");
    out.label(".Lglu");
    out.line("s_lshl_b32 s39, s29, 6");
    out.line("s_add_u32 s39, s39, s19");
    out.line(&format!("v_add_u32 v{t0}, s39, v3"));
    out.line(&format!("v_lshlrev_b32 v{t1}, 2, v{t0}"));
    for i in 0..TM {
        out.line(&format!(
            "global_load_dword v{}, v{t1}, s[30:31] offset:{}",
            136 + i,
            64 * i
        ));
    }
    out.line("s_lshl_b32 s40, s28, 5");
    out.line("s_add_u32 s40, s40, s60");
    out.line(&format!("v_lshlrev_b32 v{t2}, 3, v4"));
    out.line(&format!("v_add_u32 v{t2}, s40, v{t2}"));
    for (base, at) in [("s[36:37]", 168), ("s[50:51]", 172)] {
        for jj in 0..2 {
            out.line(&format!(
                "global_load_dwordx2 v[{}:{}], v{t2}, {base} offset:{}",
                at + 2 * jj,
                at + 2 * jj + 1,
                16 * jj
            ));
        }
    }
    out.line("s_waitcnt vmcnt(0)");
    let gate_factor = |jj: usize, e: usize| 176 + 8 * jj + e;
    let up_factor = |jj: usize, e: usize| 192 + 8 * jj + e;
    for jj in 0..2 {
        for e in 0..8 {
            for (factor, at) in [(gate_factor(jj, e), 168), (up_factor(jj, e), 172)] {
                out.line(&format!(
                    "v_bfe_u32 v{factor}, v{}, {}, 8",
                    at + 2 * jj + e / 4,
                    8 * (e % 4)
                ));
                out.line(&format!("v_lshlrev_b32 v{factor}, 23, v{factor}"));
            }
        }
    }
    out.line("s_cmp_lg_u32 s64, 0");
    out.line("s_cbranch_scc1 .Lgelu");
    for i in 0..TM {
        for jj in 0..2 {
            for e in 0..8 {
                let (g, u) = (acc(i, jj) + e, acc(i, jj + 2) + e);
                out.line(&format!("v_mul_f32 v{g}, v{}, v{g}", gate_factor(jj, e)));
                out.line(&format!("v_mul_f32 v{g}, v{}, v{g}", 136 + i));
                out.line(&format!("v_mul_f32 v{u}, v{}, v{u}", up_factor(jj, e)));
                out.line(&format!("v_mul_f32 v{u}, v{}, v{u}", 136 + i));
                out.line(&format!(
                    "v_mul_f32 v{}, {:#010x}, v{g}",
                    140 + e,
                    (-std::f32::consts::LOG2_E).to_bits()
                ));
            }
            for e in 0..8 {
                out.line(&format!("v_exp_f32 v{0}, v{0}", 140 + e));
            }
            for e in 0..8 {
                out.line(&format!("v_add_f32 v{0}, 1.0, v{0}", 140 + e));
            }
            for e in 0..8 {
                out.line(&format!("v_rcp_f32 v{0}, v{0}", 140 + e));
            }
            for e in 0..8 {
                let (g, u) = (acc(i, jj) + e, acc(i, jj + 2) + e);
                out.line(&format!("v_mul_f32 v{g}, v{g}, v{u}"));
                out.line(&format!("v_mul_f32 v{g}, v{g}, v{}", 140 + e));
            }
        }
    }
    out.line("s_branch .Lgated");
    out.comment("the GELU-tanh form: gelu(g) = g / (1 + 2^(-2 log2(e) y)), y = sqrt(2/pi) (g + 0.044715 g^3), times u,");
    out.comment(
        "each instruction Gemma's GeluGate's; the value rounded to half precision and widened back",
    );
    out.label(".Lgelu");
    for i in 0..TM {
        for jj in 0..2 {
            for e in 0..8 {
                let (g, u) = (acc(i, jj) + e, acc(i, jj + 2) + e);
                out.line(&format!("v_mul_f32 v{g}, v{}, v{g}", gate_factor(jj, e)));
                out.line(&format!("v_mul_f32 v{g}, v{}, v{g}", 136 + i));
                out.line(&format!("v_mul_f32 v{u}, v{}, v{u}", up_factor(jj, e)));
                out.line(&format!("v_mul_f32 v{u}, v{}, v{u}", 136 + i));
                out.line(&format!("v_mul_f32 v140, v{g}, v{g}"));
                out.line(&format!("v_mul_f32 v140, v140, v{g}"));
                out.line("v_mul_f32 v140, 0x3d372713, v140");
                out.line(&format!("v_add_f32 v140, v{g}, v140"));
                out.line("v_mul_f32 v140, 0x3f4c422a, v140");
                out.line("v_mul_f32 v141, 0xc038aa3b, v140");
                out.line("v_exp_f32 v141, v141");
                out.line("v_add_f32 v142, 1.0, v141");
                divide_f32(&mut out, 141, g as u32, 142, [143, 144, 145, 146, 147]);
                out.line(&format!("v_mul_f32 v{g}, v141, v{u}"));
                out.line(&format!("v_cvt_f16_f32 v140, v{g}"));
                out.line(&format!("v_cvt_f32_f16 v{g}, v140"));
            }
        }
    }
    out.label(".Lgated");
    out.comment("each token's largest magnitude over the wave's 32 features, then the maxima");
    out.line("s_mov_b32 s62, 0x76543210");
    out.line("s_mov_b32 s63, 0xfedcba98");
    for i in 0..TM {
        let maximum = 216;
        out.line(&format!("v_mov_b32 v{maximum}, 0"));
        for jj in 0..2 {
            for e in 0..8 {
                out.line(&format!(
                    "v_maximum_f32 v{maximum}, |v{}|, v{maximum}",
                    acc(i, jj) + e
                ));
            }
        }
        out.line(&format!(
            "v_permlanex16_b32 v{}, v{maximum}, s62, s63",
            136 + i
        ));
        out.line(&format!(
            "v_maximum_f32 v{}, v{}, v{maximum}",
            136 + i,
            136 + i
        ));
    }
    out.line("v_cmp_gt_u32_e32 vcc_lo, 16, v1");
    out.line("s_and_saveexec_b32 s39, vcc_lo");
    for i in 0..TM {
        out.line(&format!(
            "global_atomic_max_u32 v{t1}, v{}, s[54:55] offset:{}",
            136 + i,
            64 * i
        ));
    }
    out.line("s_mov_b32 exec_lo, s39");
    out.comment("the wide tile: token tile T, feature tile f at (T * features / 16 + f) * 512");
    out.line("s_lshl_b32 s41, s15, 4");
    out.line("s_lshl_b32 s42, s29, 2");
    out.line("s_add_u32 s41, s41, s42");
    out.line("s_mul_i32 s41, s41, s11");
    out.line("s_lshl_b32 s41, s41, 5");
    out.line("s_lshl_b32 s42, s60, 5");
    out.line("s_add_u32 s41, s41, s42");
    out.line("s_lshl_b32 s42, s28, 10");
    out.line("s_add_u32 s41, s41, s42");
    out.line("s_lshl_b32 s44, s11, 5");
    out.line(&format!("v_lshlrev_b32 v{t3}, 4, v1"));
    out.line(&format!("v_add_u32 v{t3}, s41, v{t3}"));
    for i in 0..TM {
        if i > 0 {
            out.line(&format!("v_add_u32 v{t3}, s44, v{t3}"));
        }
        for jj in 0..2 {
            for pair in 0..4 {
                out.line(&format!("v_cvt_f16_f32 v148, v{}", acc(i, jj) + 2 * pair));
                out.line(&format!(
                    "v_cvt_f16_f32 v149, v{}",
                    acc(i, jj) + 2 * pair + 1
                ));
                out.line(&format!("v_pack_b32_f16 v{}, v148, v149", 150 + pair));
            }
            out.line(&format!(
                "global_store_dwordx4 v{t3}, v[150:153], s[4:5] offset:{}",
                512 * jj
            ));
        }
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");

    out.comment(
        "**Mode 1: the rows' reference exponents.** Thread t scans the steps t % 2, t % 2 + 2,",
    );
    out.comment(
        "... of row t / 2 (the last step again for an odd count), the pair meets through the",
    );
    out.comment("segment, and the even thread writes max(e_max - 6, 1).");
    out.label(".Lreference");
    out.line("v_mov_b32 v11, 0");
    out.line("v_mov_b32 v12, v6");
    out.line("s_add_u32 s39, s10, 1");
    out.line("s_lshr_b32 s39, s39, 1");
    out.line("s_add_i32 s24, s10, -1");
    out.line("s_mov_b32 s21, 0");
    out.label(".Lscan");
    out.line("v_min_u32 v13, s24, v12");
    out.line(&format!("v_mad_u32_u24 v13, v13, s26, v{wrec}"));
    out.line("global_load_dwordx2 v[14:15], v13, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    for word in 14..16 {
        out.line(&format!("v_bfe_u32 v16, v{word}, 0, 8"));
        out.line(&format!("v_bfe_u32 v17, v{word}, 8, 8"));
        out.line(&format!("v_bfe_u32 v18, v{word}, 16, 8"));
        out.line(&format!("v_lshrrev_b32 v19, 24, v{word}"));
        out.line("v_max3_u32 v11, v16, v17, v11");
        out.line("v_max3_u32 v11, v18, v19, v11");
    }
    out.line("v_add_u32 v12, 2, v12");
    out.line("s_add_u32 s21, s21, 1");
    out.line("s_cmp_lt_u32 s21, s39");
    out.line("s_cbranch_scc1 .Lscan");
    out.line("v_lshlrev_b32 v13, 2, v0");
    out.line("ds_store_b32 v13, v11");
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line("v_lshlrev_b32 v13, 3, v5");
    out.line("ds_load_b64 v[14:15], v13");
    out.line("s_wait_dscnt 0x0");
    out.line("v_max_u32 v14, v15, v14");
    out.line("v_subrev_nc_u32 v14, 6, v14");
    out.line("v_max_i32 v14, 1, v14");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v6");
    out.line("s_and_saveexec_b32 s39, vcc_lo");
    out.line("global_store_byte v9, v14, s[36:37]");
    out.line("s_mov_b32 exec_lo, s39");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// **Row tiles of the narrow-plane prompt product's workgroup** ([`write_rows`]): seven sixteen-row tiles, 112 rows.
pub const ROWS_ROW_TILES: usize = 7;
/// Rows one workgroup of the narrow-plane prompt product answers.
pub const ROWS_GROUP_ROWS: usize = 16 * ROWS_ROW_TILES;
/// The group segment the narrow-plane prompt product declares: two slab buffers of its row tiles and the table.
pub const ROWS_SEGMENT_BYTES: usize = 2 * ROWS_ROW_TILES * 4 * 256 + 32 * 8;
const _: () = assert!(ROWS_SEGMENT_BYTES == 14_592);

/// **The prompt product over a plane too narrow to fill the card with 128-row workgroups** (Gemma 4 31B's 5,376-row
/// planes, 2026-12-08): [`write`]'s arithmetic, mode 0, over a workgroup of [`ROWS_GROUP_ROWS`] rows by 256 tokens.
/// 5,376 rows are 42 groups of 128 and 48 of 112: a 512-token wave's 96 workgroups fall three to each of the card's 32
/// workgroup processors, where 84 left twelve of them a third short. Every value is the same accumulator over the
/// contraction in ascending steps, slabs and sixteen-value groups, one `v_wmma_f32_16x16x16_fp8_fp8` a group with the
/// weights as its first operand, from the same weight fragments (the same fold table and lookup, staged in the same
/// fragment order) and the same activation fragments, scaled at the end by `2^(r - 127)` and then the token's scale:
/// a row answers [`write`]'s bits.
///
/// **What differs is the wave's share.** Wave `w` of eight owns the 32 tokens `32 w` over all of the workgroup's row
/// tiles, fourteen accumulators: it reads its activation fragments once (the 128-row product's two row waves read each
/// twice) and every row tile's weight fragments, double-buffered by sixteen-value group. Thread `t` stages row `t / 2`
/// of the workgroup, half `t % 2`, as [`write`] does; past the workgroup's rows (wave seven) it stages the row sixteen
/// before its own again, the same bytes to the same place.
///
/// Arguments: [`write`]'s (`0x00` the output `f32 [token][row]`, `0x08` the weights, `0x10` the eight-bit activation
/// tile, `0x18` steps, `0x1c` the output row stride, `0x20`/`0x24` the token tiles as a shift and a mask, `0x38` the
/// token scales, `0x40` the references [`write`]'s mode 1 wrote, `0x78` the plane's row-group shift). No other mode, no
/// accumulation, mirror or compressed exchange: the caller dispatches it only where those are off. Grid: `rows / 112`
/// times the token tiles.
#[allow(clippy::too_many_lines)]
#[must_use]
pub fn write_rows() -> String {
    const TN: usize = ROWS_ROW_TILES;
    const TM: usize = 2;
    const KS: usize = 4;
    const WAVES: usize = 8;
    const SLAB_BYTES: usize = TN * KS * 256;
    const TABLE: usize = 2 * SLAB_BYTES;
    let acc = |i: usize, jj: usize| 8 + 8 * (i * TN + jj);
    let afrag = |i: usize, ks: usize| 120 + 2 * (i * KS + ks);
    let wfrag = |b: usize, jj: usize| 136 + 2 * (b * TN + jj);
    let codes = |q: usize| 164 + 4 * q;
    let scales = 180;
    let table = |u: usize| 182 + 2 * u;
    let unpacked = |i: usize| 186 + 2 * i;
    let (t0, t1, t2, t3) = (194, 195, 196, 197);
    let (refp, store_at, read_at, a_off, wcode, wrec) = (198, 199, 200, 201, 202, 7);
    const _: () = assert!(8 + 8 * TM * TN <= 120);

    let mut out = Source::new(
        "mxfp4_w4a8_r112_t256_gfx1201_v1.s",
        "gfx1201 MXFP4 prompt product with eight-bit float activations on v_wmma_f32_16x16x16_fp8_fp8 over a plane too narrow to fill the card with 128-row workgroups (Gemma 4 31B's 5,376-row planes): eight waves multiply 112 rows by 256 tokens, each wave 32 tokens by the seven row tiles; the 128-row product's staging, fold table, fragments and contraction order, so a row answers its bits.",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line(&format!(
        "s_load_dwordx2 s[30:31], s[0:1], {TOKEN_SCALES_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dwordx2 s[36:37], s[0:1], {REFERENCES_ARGUMENT:#x}"
    ));
    out.line("s_load_dword s25, s[0:1], 0x78");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    out.line("v_readfirstlane_b32 s28, v2");
    out.comment(
        "the workgroup: its row group s16 (first row s17) and its token tile s15 (first token s19)",
    );
    out.line("s_mov_b32 s14, ttmp9");
    out.line("s_and_b32 s15, s14, s13");
    out.line("s_lshr_b32 s16, s14, s12");
    out.line(&format!("s_mul_i32 s17, s16, {ROWS_GROUP_ROWS}"));
    out.line(&format!("s_lshl_b32 s19, s15, {}", GROUP_TOKENS.ilog2()));
    out.comment("A shift of zero is row-major and anything else is a group stride with an offset");
    out.comment("inside it, exactly as for the other resident products.");
    out.line(&format!("s_mul_i32 s18, s10, {STEP_BYTES}"));
    out.line("s_lshl_b32 s18, s18, s25");
    out.line(&format!("s_lshl_b32 s26, {STEP_BYTES}, s25"));
    out.line("s_lshl_b32 s27, 1, s25");
    out.line("s_add_i32 s27, s27, -1");
    out.comment("the staging row t / 2 (past the workgroup's rows, the row sixteen before it) and half t % 2");
    out.line("v_lshrrev_b32 v5, 1, v0");
    out.line("v_subrev_nc_u32 v11, 16, v5");
    out.line(&format!("v_cmp_gt_u32_e32 vcc_lo, {ROWS_GROUP_ROWS}, v5"));
    out.line("v_cndmask_b32_e32 v5, v11, v5, vcc_lo");
    out.line("v_and_b32 v6, 1, v0");
    out.line("v_add_u32 v9, s17, v5");
    out.line("v_lshrrev_b32 v10, s25, v9");
    out.line(&format!("v_mul_lo_u32 v{wrec}, s18, v10"));
    out.line("v_and_b32 v10, s27, v9");
    out.line(&format!("v_mul_u32_u24 v10, {STEP_BYTES}, v10"));
    out.line(&format!("v_add_u32 v{wrec}, v10, v{wrec}"));

    out.comment("the row's reference exponent less 25: the table's index is e - r + 25");
    let mut queue = LoadQueue::default();
    out.line("global_load_ubyte v10, v9, s[36:37]");
    queue.issue("ref", 1);
    out.line("v_lshlrev_b32 v11, 6, v6");
    out.line(&format!(
        "v_add3_u32 v{wcode}, v{wrec}, v11, {CODES_OFFSET}"
    ));
    out.comment("step zero's scales and the codes of this thread's half for its four slabs");
    out.line(&format!(
        "global_load_dwordx2 v[{scales}:{}], v{wrec}, s[6:7]",
        scales + 1
    ));
    for q in 0..4 {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{wcode}, s[6:7] offset:{}",
            codes(q),
            codes(q) + 3,
            16 * q
        ));
    }
    queue.issue("codes", 5);

    out.comment("**The table**: thread t < 32 writes the E4M3 codes of 0, 0.5, 1, 1.5, 2, 3, 4, 6");
    out.comment("times 2^(t - 25), rounded to nearest even, at 8t of the segment's table");
    out.line("v_cmp_gt_u32_e32 vcc_lo, 32, v0");
    out.line("s_and_saveexec_b32 s39, vcc_lo");
    out.line("v_subrev_nc_u32 v11, 25, v0");
    for (index, magnitude) in [0.5f32, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0].iter().enumerate() {
        out.line(&format!(
            "v_ldexp_f32 v{}, {:#010x}, v11",
            12 + index,
            magnitude.to_bits()
        ));
    }
    out.line("v_cvt_pk_fp8_f32 v19, 0, v12");
    out.line("v_cvt_pk_fp8_f32 v19, v13, v14 op_sel:[0,0,1]");
    out.line("v_cvt_pk_fp8_f32 v20, v15, v16");
    out.line("v_cvt_pk_fp8_f32 v20, v17, v18 op_sel:[0,0,1]");
    out.line("v_lshlrev_b32 v11, 3, v0");
    out.line(&format!("ds_store_b64 v11, v[19:20] offset:{TABLE}"));
    out.line("s_mov_b32 exec_lo, s39");

    out.comment("the wave's activation tiles: sixteen-token tiles 16 * s15 + 2 w and the next, steps * 16 tiles of 256 B");
    out.line(&format!(
        "s_lshl_b32 s20, s10, {}",
        (16 * TILE_BYTES).ilog2()
    ));
    out.line("s_lshl_b32 s39, s15, 4");
    out.line("s_lshl_b32 s40, s28, 1");
    out.line("s_add_u32 s39, s39, s40");
    out.line("s_mul_i32 s39, s39, s20");
    out.line("s_add_u32 s40, s8, s39");
    out.line("s_addc_u32 s41, s9, 0");
    for i in 1..TM {
        out.line(&format!("s_add_u32 s{}, s{}, s20", 40 + 2 * i, 38 + 2 * i));
        out.line(&format!("s_addc_u32 s{}, s{}, 0", 41 + 2 * i, 39 + 2 * i));
    }
    out.line(&format!("v_lshlrev_b32 v{a_off}, 3, v1"));
    out.line(&format!("v_mov_b32 v{read_at}, v{a_off}"));
    out.comment("the staging store: row tile r / 16, lane (t % 2) * 16 + r % 16");
    out.line("v_lshrrev_b32 v11, 4, v5");
    out.line("v_lshlrev_b32 v11, 10, v11");
    out.line("v_and_b32 v12, 15, v5");
    out.line("v_lshl_or_b32 v12, v6, 4, v12");
    out.line(&format!("v_lshl_add_u32 v{store_at}, v12, 3, v11"));
    out.line("s_mov_b32 s22, 0x07070707");
    out.line("s_mov_b32 s23, 0x80808080");
    out.line("s_add_i32 s24, s10, -1");
    queue.wait(&mut out, "ref");
    out.line(&format!("v_subrev_nc_u32 v{refp}, 25, v10"));
    for index in 0..8 * TM * TN {
        out.line(&format!("v_mov_b32 v{}, 0", 8 + index));
    }
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line("s_mov_b32 s21, 0");
    out.label(".Lstep");
    for q in 0..4 {
        out.comment(&format!("slab {q}: the wave's activation fragments"));
        for i in 0..TM {
            for ks in 0..KS {
                out.line(&format!(
                    "global_load_dwordx2 v[{}:{}], v{a_off}, s[{}:{}] offset:{}",
                    afrag(i, ks),
                    afrag(i, ks) + 1,
                    40 + 2 * i,
                    41 + 2 * i,
                    256 * ks
                ));
            }
        }
        queue.issue("a", TM * KS);
        out.line(&format!("v_add_u32 v{a_off}, {}, v{a_off}", 256 * KS));
        if q == 0 {
            queue.wait(&mut out, "codes");
        }
        out.comment("the two 32-blocks' tables at e - r");
        for u in 0..2 {
            let block = 2 * q + u;
            let temp = [t0, t1][u];
            out.line(&format!(
                "v_bfe_u32 v{temp}, v{}, {}, 8",
                scales + block / 4,
                8 * (block % 4)
            ));
            out.line(&format!("v_sub_nc_u32 v{temp}, v{temp}, v{refp}"));
            out.line(&format!("v_med3_i32 v{temp}, v{temp}, 0, 31"));
            out.line(&format!("v_lshlrev_b32 v{temp}, 3, v{temp}"));
            out.line(&format!(
                "ds_load_b64 v[{}:{}], v{temp} offset:{TABLE}",
                table(u),
                table(u) + 1
            ));
        }
        out.line("s_wait_dscnt 0x0");
        out.comment("four groups: elements 0..3 the low nibbles, 4..7 the high ones");
        for i in 0..4 {
            let word = codes(q) + i;
            let (low, high) = (table(i / 2), table(i / 2) + 1);
            let (lo, hi) = (unpacked(i), unpacked(i) + 1);
            out.line(&format!("v_and_b32 v{t0}, s22, v{word}"));
            out.line(&format!("v_lshrrev_b32 v{t1}, 4, v{word}"));
            out.line(&format!("v_and_b32 v{t1}, s22, v{t1}"));
            out.line(&format!("v_perm_b32 v{lo}, v{high}, v{low}, v{t0}"));
            out.line(&format!("v_perm_b32 v{hi}, v{high}, v{low}, v{t1}"));
            out.line(&format!("v_lshlrev_b32 v{t2}, 4, v{word}"));
            out.line(&format!("v_and_or_b32 v{lo}, v{t2}, s23, v{lo}"));
            out.line(&format!("v_and_or_b32 v{hi}, v{word}, s23, v{hi}"));
            out.line(&format!(
                "ds_store_b64 v{store_at}, v[{lo}:{hi}] offset:{}",
                (q % 2) * SLAB_BYTES + i * 256
            ));
        }
        if q == 3 {
            out.comment("the next step's scales and codes, the last step's again on the last");
            out.line("s_cmp_lt_u32 s21, s24");
            out.line("s_cselect_b32 s39, s26, 0");
            out.line(&format!("v_add_u32 v{wrec}, s39, v{wrec}"));
            out.line(&format!("v_add_u32 v{wcode}, s39, v{wcode}"));
            out.line(&format!(
                "global_load_dwordx2 v[{scales}:{}], v{wrec}, s[6:7]",
                scales + 1
            ));
            for slab in 0..4 {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{wcode}, s[6:7] offset:{}",
                    codes(slab),
                    codes(slab) + 3,
                    16 * slab
                ));
            }
            queue.issue("next codes", 5);
        }
        out.line("s_wait_dscnt 0x0");
        out.line("s_barrier_signal -1");
        out.line("s_barrier_wait -1");
        queue.wait(&mut out, "a");
        let load = |out: &mut Source, buffer: usize, ks: usize| {
            for jj in 0..TN {
                out.line(&format!(
                    "ds_load_b64 v[{}:{}], v{read_at} offset:{}",
                    wfrag(buffer, jj),
                    wfrag(buffer, jj) + 1,
                    (q % 2) * SLAB_BYTES + jj * KS * 256 + ks * 256
                ));
            }
        };
        load(&mut out, 0, 0);
        for ks in 0..KS {
            if ks + 1 < KS {
                load(&mut out, (ks + 1) % 2, ks + 1);
                out.line(&format!("s_wait_dscnt {TN:#x}"));
            } else {
                out.line("s_wait_dscnt 0x0");
            }
            for i in 0..TM {
                for jj in 0..TN {
                    let target = acc(i, jj);
                    out.line(&format!(
                        "v_wmma_f32_16x16x16_fp8_fp8 v[{target}:{}], v[{}:{}], v[{}:{}], v[{target}:{}]",
                        target + 7,
                        wfrag(ks % 2, jj),
                        wfrag(ks % 2, jj) + 1,
                        afrag(i, ks),
                        afrag(i, ks) + 1,
                        target + 7
                    ));
                }
            }
        }
    }
    queue.next_step();
    out.line("s_add_u32 s21, s21, 1");
    out.line("s_cmp_lt_u32 s21, s10");
    out.line("s_cbranch_scc1 .Lstep");

    out.comment("each value times 2^(r - 127) of its row and the scale of its token");
    let token_scale = |i: usize| 120 + i;
    let reference = |jj: usize| 122 + 2 * jj;
    let factor = |jj: usize, e: usize| 136 + 8 * jj + e;
    const _: () = assert!(122 + 2 * TN <= 136 && 136 + 8 * TN <= 194);
    out.line(&format!("s_lshl_b32 s39, s28, {}", (TM * 16).ilog2()));
    out.line("s_add_u32 s39, s39, s19");
    out.line(&format!("v_add_u32 v{t0}, s39, v3"));
    out.line(&format!("v_lshlrev_b32 v{t1}, 2, v{t0}"));
    for i in 0..TM {
        out.line(&format!(
            "global_load_dword v{}, v{t1}, s[30:31] offset:{}",
            token_scale(i),
            64 * i
        ));
    }
    out.line(&format!("v_lshlrev_b32 v{t2}, 3, v4"));
    out.line(&format!("v_add_u32 v{t2}, s17, v{t2}"));
    for jj in 0..TN {
        out.line(&format!(
            "global_load_dwordx2 v[{}:{}], v{t2}, s[36:37] offset:{}",
            reference(jj),
            reference(jj) + 1,
            16 * jj
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    for jj in 0..TN {
        for e in 0..8 {
            out.line(&format!(
                "v_bfe_u32 v{}, v{}, {}, 8",
                factor(jj, e),
                reference(jj) + e / 4,
                8 * (e % 4)
            ));
            out.line(&format!("v_lshlrev_b32 v{0}, 23, v{0}", factor(jj, e)));
        }
    }
    for i in 0..TM {
        for jj in 0..TN {
            for e in 0..8 {
                let target = acc(i, jj) + e;
                out.line(&format!(
                    "v_mul_f32 v{target}, v{}, v{target}",
                    factor(jj, e)
                ));
                out.line(&format!(
                    "v_mul_f32 v{target}, v{}, v{target}",
                    token_scale(i)
                ));
            }
        }
    }
    out.comment("the result, token major: a lane's rows 8 * (lane / 16) + 16 jj, its token 16 i + lane % 16");
    for i in 0..TM {
        out.line(&format!("v_add_u32 v{t3}, {}, v{t0}", 16 * i));
        out.line(&format!("v_mul_lo_u32 v{t3}, s11, v{t3}"));
        out.line(&format!("v_add_u32 v{t3}, v{t2}, v{t3}"));
        out.line(&format!("v_lshlrev_b32 v{t3}, 2, v{t3}"));
        for jj in 0..TN {
            let source = acc(i, jj);
            out.line(&format!(
                "global_store_dwordx4 v{t3}, v[{source}:{}], s[4:5] offset:{}",
                source + 3,
                64 * jj
            ));
            out.line(&format!(
                "global_store_dwordx4 v{t3}, v[{}:{}], s[4:5] offset:{}",
                source + 4,
                source + 7,
                64 * jj + 16
            ));
        }
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    let _ = WAVES;
    out.finish()
}

/// **The shape of a decode or verify W4A8 product** (TF-P02-104 S2-3): `row_waves` waves of
/// sixteen rows each, every wave over all of the workgroup's `token_tiles` sixteen-token tiles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NarrowShape {
    pub row_waves: usize,
    pub token_tiles: usize,
}

impl NarrowShape {
    /// Rows one workgroup answers.
    #[must_use]
    pub const fn rows(self) -> usize {
        16 * self.row_waves
    }

    /// Tokens one workgroup answers.
    #[must_use]
    pub const fn tokens(self) -> usize {
        16 * self.token_tiles
    }

    /// Threads a workgroup: two a staged row.
    #[must_use]
    pub const fn threads(self) -> usize {
        32 * self.row_waves
    }

    /// One slab buffer: the rows' sixteen-value groups of a slab, then the tokens'.
    const fn buffer_bytes(self) -> usize {
        (self.row_waves + self.token_tiles) * 1024
    }

    /// The group segment: two slab buffers and the fold table.
    #[must_use]
    pub const fn segment_bytes(self) -> usize {
        2 * self.buffer_bytes() + 32 * 8
    }

    /// Bytes of a slab's activation tiles one thread stages.
    const fn staged_activation_bytes(self) -> usize {
        1024 * self.token_tiles / self.threads()
    }
}

/// Thirty-two rows by sixteen tokens: the single step's and the narrow verify's shape.
pub const R32_T16: NarrowShape = NarrowShape {
    row_waves: 2,
    token_tiles: 1,
};
/// Sixty-four rows by sixteen tokens.
pub const R64_T16: NarrowShape = NarrowShape {
    row_waves: 4,
    token_tiles: 1,
};
/// Sixty-four rows by sixty-four tokens: the verify pass's shape.
pub const R64_T64: NarrowShape = NarrowShape {
    row_waves: 4,
    token_tiles: 4,
};

/// Slabs of weights and activations a thread has in flight: two 256-value steps.
const NARROW_RING: usize = 8;

/// **The W4A8 product of a decode step or a verify pass** (TF-P02-104 S2-3): the prompt product's
/// arithmetic ([`write`]) at a narrow shape. Each wave owns sixteen rows over every token of the
/// workgroup; every value is one accumulator over the contraction in ascending steps, slabs and
/// sixteen-value groups, one `v_wmma_f32_16x16x16_fp8_fp8` a group, from the same weight
/// fragments (the same fold table and lookup, staged in the same fragment order) and the same
/// activation fragments, scaled once at the end by `2^(r - 127)` and then the token's scale, so a
/// row answers the prompt product's bits and every narrow shape's.
///
/// **What differs is how the bytes arrive.** Every global load runs two steps ahead in a ring of
/// eight slabs a thread (its half-row's sixteen code bytes, its share of the slab's activation
/// tiles and, at a step's first slab, its row's eight scales); the activations are staged through
/// the group segment beside the weights, one barrier a slab. A plane's steps must be even.
///
/// Arguments: the prompt product's (`0x00` output `f32 [token][row]`, `0x08` weights, `0x10` the
/// eight-bit activation tile, `0x18` steps, `0x1c` the output row stride, `0x20`/`0x24` the token
/// groups as a shift and a mask, `0x38` token scales, `0x40` references, `0x48` the mode (1 writes
/// the references of the workgroup's rows), `0x50` accumulate, `0x6c`/`0x70` the mirror (`f32` rows, or
/// BF16 values two bytes a value under `gemm_mxfp4::MIRROR_BF16`, as the half-precision products'), `0x78`
/// the plane's row-group shift, [`STORED_TOKENS_ARGUMENT`] the tokens of a tile the output holds). No gated
/// mode and no compressed exchange.
#[allow(clippy::too_many_lines)]
#[must_use]
pub fn write_narrow(shape: NarrowShape) -> String {
    let (waves, tm) = (shape.row_waves, shape.token_tiles);
    assert!(matches!(waves, 2 | 4) && matches!(tm, 1 | 2 | 4));
    let staged = shape.staged_activation_bytes();
    assert!(matches!(staged, 8 | 16 | 32));
    let act_regs = staged / 4;
    let buffer = shape.buffer_bytes();
    let table_offset = shape.segment_bytes() - 32 * 8;
    let acc = |i: usize| 16 + 8 * i;
    let wfrag = |b: usize| 48 + 2 * b;
    let afrag = |b: usize, i: usize| 52 + 8 * b + 2 * i;
    let table = |u: usize| 68 + 2 * u;
    let unpacked = |i: usize| 72 + 2 * i;
    let (t0, t1, t2, t3) = (80, 81, 82, 83);
    let (refp, store_w, store_a, read_w, read_a, wcur, acur, wcode) =
        (84, 85, 86, 87, 88, 89, 90, 91);
    let wrec = 7;
    let codes = |j: usize| 96 + 4 * j;
    let act = |j: usize| 128 + act_regs * j;
    let scales = |p: usize| 192 + 2 * p;
    // the step's scales the fold reads: the ring's are reloaded two steps on at the step's
    // first slab, while its other three slabs still fold
    let working = 196;

    let name = format!(
        "mxfp4_w4a8_r{}_t{}_gfx1201_v1.s",
        shape.rows(),
        shape.tokens()
    );
    let mut out = Source::new(
        &name,
        &format!(
            "Prototype gfx1201 MXFP4 decode and verify product with eight-bit float activations on v_wmma_f32_16x16x16_fp8_fp8 (TF-P02-104 S2-3, lossy, default off): {waves} waves of sixteen rows each over {} tokens; the prompt W4A8 product's fold, fragment order and accumulation, every global load two steps ahead in a ring of eight slabs, weights and activations staged through the group segment one barrier a slab. Mode 1 writes the rows' reference exponents.",
            shape.tokens()
        ),
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line(&format!(
        "s_load_dwordx2 s[30:31], s[0:1], {TOKEN_SCALES_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dwordx2 s[36:37], s[0:1], {REFERENCES_ARGUMENT:#x}"
    ));
    out.line(&format!("s_load_dword s38, s[0:1], {MODE_ARGUMENT:#x}"));
    out.line(&format!(
        "s_load_dword s32, s[0:1], {ACCUMULATE_ARGUMENT:#x}"
    ));
    out.line("s_load_dword s25, s[0:1], 0x78");
    out.line(&format!(
        "s_load_dwordx2 s[34:35], s[0:1], {MIRROR_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dword s33, s[0:1], {MIRROR_ROWS_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dword s41, s[0:1], {STORED_TOKENS_ARGUMENT:#x}"
    ));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    out.line("v_readfirstlane_b32 s28, v2");
    out.line("s_mov_b32 s14, ttmp9");
    out.line("s_and_b32 s15, s14, s13");
    out.line("s_lshr_b32 s16, s14, s12");
    out.line(&format!("s_mul_i32 s17, s16, {}", shape.rows()));
    out.line(&format!("s_lshl_b32 s19, s15, {}", shape.tokens().ilog2()));
    out.comment("A shift of zero is row-major and anything else is a group stride with an offset");
    out.comment("inside it, exactly as for the other resident products.");
    out.line(&format!("s_mul_i32 s18, s10, {STEP_BYTES}"));
    out.line("s_lshl_b32 s18, s18, s25");
    out.line(&format!("s_lshl_b32 s26, {STEP_BYTES}, s25"));
    out.line("s_lshl_b32 s27, 1, s25");
    out.line("s_add_i32 s27, s27, -1");
    out.comment("the staging row t / 2 and half t % 2, and the row's step-zero record");
    out.line("v_lshrrev_b32 v5, 1, v0");
    out.line("v_and_b32 v6, 1, v0");
    out.line("v_add_u32 v9, s17, v5");
    out.line("v_lshrrev_b32 v10, s25, v9");
    out.line(&format!("v_mul_lo_u32 v{wrec}, s18, v10"));
    out.line("v_and_b32 v10, s27, v9");
    out.line(&format!("v_mul_u32_u24 v10, {STEP_BYTES}, v10"));
    out.line(&format!("v_add_u32 v{wrec}, v10, v{wrec}"));
    out.line("s_cmp_eq_u32 s38, 1");
    out.line("s_cbranch_scc1 .Lreference");

    out.comment("the row's reference exponent less 25: the table's index is e - r + 25");
    let mut queue = LoadQueue::default();
    out.line("global_load_ubyte v10, v9, s[36:37]");
    queue.issue("ref", 1);
    out.comment("the weights' cursor (this row's record of the step being loaded) and its codes'");
    out.line(&format!("v_mov_b32 v{wcur}, v{wrec}"));
    out.line("v_lshlrev_b32 v11, 6, v6");
    out.line(&format!(
        "v_add3_u32 v{wcode}, v{wrec}, v11, {CODES_OFFSET}"
    ));
    out.comment("the activations' cursor: token tile (t * b) / 1024 of the workgroup's, byte");
    out.comment("(t * b) % 1024 of a slab's kilobyte of it, from the workgroup's first token tile");
    out.line(&format!(
        "s_lshl_b32 s20, s10, {}",
        (16 * TILE_BYTES).ilog2()
    ));
    out.line(&format!("s_mul_i32 s39, s15, {tm}"));
    out.line("s_mul_i32 s39, s39, s20");
    out.line("s_add_u32 s42, s8, s39");
    out.line("s_addc_u32 s43, s9, 0");
    out.line(&format!("v_lshlrev_b32 v11, {}, v0", staged.ilog2()));
    out.line("v_lshrrev_b32 v12, 10, v11");
    out.line("v_and_b32 v11, 0x3ff, v11");
    out.line(&format!("v_mul_lo_u32 v{acur}, s20, v12"));
    out.line(&format!("v_add_u32 v{acur}, v11, v{acur}"));

    // the loads of slab `j` of the ring: at a step's first slab the row's scales (after moving the
    // cursors to that step, except for step zero), the half-row's codes, the activation share
    let issue = |out: &mut Source, queue: &mut LoadQueue, j: usize, first: bool, tag: &str| {
        let q = j % 4;
        let mut count = 0;
        if q == 0 {
            if !first {
                out.line(&format!("v_add_u32 v{wcur}, s26, v{wcur}"));
                out.line(&format!("v_add_u32 v{wcode}, s26, v{wcode}"));
            }
            out.line(&format!(
                "global_load_dwordx2 v[{}:{}], v{wcur}, s[6:7]",
                scales(j / 4),
                scales(j / 4) + 1
            ));
            count += 1;
        }
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{wcode}, s[6:7] offset:{}",
            codes(j),
            codes(j) + 3,
            16 * q
        ));
        count += 1;
        match staged {
            8 => {
                out.line(&format!(
                    "global_load_dwordx2 v[{}:{}], v{acur}, s[42:43]",
                    act(j),
                    act(j) + 1
                ));
                count += 1;
            }
            _ => {
                for part in 0..staged / 16 {
                    out.line(&format!(
                        "global_load_dwordx4 v[{}:{}], v{acur}, s[42:43] offset:{}",
                        act(j) + 4 * part,
                        act(j) + 4 * part + 3,
                        16 * part
                    ));
                    count += 1;
                }
            }
        }
        out.line(&format!("v_add_u32 v{acur}, 0x400, v{acur}"));
        queue.issue(tag, count);
    };
    out.comment("steps zero and one: the ring's eight slabs");
    for j in 0..NARROW_RING {
        issue(&mut out, &mut queue, j, j == 0, &format!("slab{j}"));
    }

    out.comment("**The table**: thread t < 32 writes the E4M3 codes of 0, 0.5, 1, 1.5, 2, 3, 4, 6");
    out.comment("times 2^(t - 25), rounded to nearest even, at 8t of the segment's table");
    out.line("v_cmp_gt_u32_e32 vcc_lo, 32, v0");
    out.line("s_and_saveexec_b32 s39, vcc_lo");
    out.line("v_subrev_nc_u32 v11, 25, v0");
    for (index, magnitude) in [0.5f32, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0].iter().enumerate() {
        out.line(&format!(
            "v_ldexp_f32 v{}, {:#010x}, v11",
            12 + index,
            magnitude.to_bits()
        ));
    }
    out.line("v_cvt_pk_fp8_f32 v19, 0, v12");
    out.line("v_cvt_pk_fp8_f32 v19, v13, v14 op_sel:[0,0,1]");
    out.line("v_cvt_pk_fp8_f32 v20, v15, v16");
    out.line("v_cvt_pk_fp8_f32 v20, v17, v18 op_sel:[0,0,1]");
    out.line("v_lshlrev_b32 v11, 3, v0");
    out.line(&format!("ds_store_b64 v11, v[19:20] offset:{table_offset}"));
    out.line("s_mov_b32 exec_lo, s39");

    out.comment(
        "the staging stores: row tile r / 16, lane (t % 2) * 16 + r % 16; the activation share",
    );
    out.line("v_lshrrev_b32 v11, 4, v5");
    out.line("v_lshlrev_b32 v11, 10, v11");
    out.line("v_and_b32 v12, 15, v5");
    out.line("v_lshl_or_b32 v12, v6, 4, v12");
    out.line(&format!("v_lshl_add_u32 v{store_w}, v12, 3, v11"));
    out.line(&format!("v_lshlrev_b32 v{store_a}, {}, v0", staged.ilog2()));
    out.line(&format!(
        "v_add_u32 v{store_a}, {}, v{store_a}",
        1024 * waves
    ));
    out.comment("the fragment reads: the wave's row tile, and the tokens' tiles after the rows'");
    out.line("s_lshl_b32 s39, s28, 10");
    out.line(&format!("v_lshlrev_b32 v{read_a}, 3, v1"));
    out.line(&format!("v_add_u32 v{read_w}, s39, v{read_a}"));
    out.line(&format!("v_add_u32 v{read_a}, {}, v{read_a}", 1024 * waves));
    out.line("s_mov_b32 s22, 0x07070707");
    out.line("s_mov_b32 s23, 0x80808080");
    queue.wait(&mut out, "ref");
    out.line(&format!("v_subrev_nc_u32 v{refp}, 25, v10"));
    for index in 0..8 * tm {
        out.line(&format!("v_mov_b32 v{}, 0", acc(0) + index));
    }
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");

    // slab `j` of the ring: fold and stage it, then (in the loop) load slab `j` two steps on,
    // then multiply it out of the group segment
    let slab = |out: &mut Source, queue: &mut LoadQueue, j: usize, load_ahead: bool| {
        let q = j % 4;
        let base = (j % 2) * buffer;
        queue.wait(out, &format!("slab{j}"));
        if q == 0 {
            out.line(&format!("v_mov_b32 v{working}, v{}", scales(j / 4)));
            out.line(&format!(
                "v_mov_b32 v{}, v{}",
                working + 1,
                scales(j / 4) + 1
            ));
        }
        out.comment(&format!("slab {j}: the two 32-blocks' tables at e - r"));
        for u in 0..2 {
            let block = 2 * q + u;
            let temp = [t0, t1][u];
            out.line(&format!(
                "v_bfe_u32 v{temp}, v{}, {}, 8",
                working + block / 4,
                8 * (block % 4)
            ));
            out.line(&format!("v_sub_nc_u32 v{temp}, v{temp}, v{refp}"));
            out.line(&format!("v_med3_i32 v{temp}, v{temp}, 0, 31"));
            out.line(&format!("v_lshlrev_b32 v{temp}, 3, v{temp}"));
            out.line(&format!(
                "ds_load_b64 v[{}:{}], v{temp} offset:{table_offset}",
                table(u),
                table(u) + 1
            ));
        }
        out.line("s_wait_dscnt 0x0");
        out.comment("four groups: elements 0..3 the low nibbles, 4..7 the high ones");
        for i in 0..4 {
            let word = codes(j) + i;
            let (low, high) = (table(i / 2), table(i / 2) + 1);
            let (lo, hi) = (unpacked(i), unpacked(i) + 1);
            out.line(&format!("v_and_b32 v{t0}, s22, v{word}"));
            out.line(&format!("v_lshrrev_b32 v{t1}, 4, v{word}"));
            out.line(&format!("v_and_b32 v{t1}, s22, v{t1}"));
            out.line(&format!("v_perm_b32 v{lo}, v{high}, v{low}, v{t0}"));
            out.line(&format!("v_perm_b32 v{hi}, v{high}, v{low}, v{t1}"));
            out.line(&format!("v_lshlrev_b32 v{t2}, 4, v{word}"));
            out.line(&format!("v_and_or_b32 v{lo}, v{t2}, s23, v{lo}"));
            out.line(&format!("v_and_or_b32 v{hi}, v{word}, s23, v{hi}"));
            out.line(&format!(
                "ds_store_b64 v{store_w}, v[{lo}:{hi}] offset:{}",
                base + i * 256
            ));
        }
        match staged {
            8 => out.line(&format!(
                "ds_store_b64 v{store_a}, v[{}:{}] offset:{base}",
                act(j),
                act(j) + 1
            )),
            _ => {
                for part in 0..staged / 16 {
                    out.line(&format!(
                        "ds_store_b128 v{store_a}, v[{}:{}] offset:{}",
                        act(j) + 4 * part,
                        act(j) + 4 * part + 3,
                        base + 16 * part
                    ));
                }
            }
        }
        out.line("s_wait_dscnt 0x0");
        out.line("s_barrier_signal -1");
        out.line("s_barrier_wait -1");
        if load_ahead {
            out.comment(&format!("slab {j} two steps on"));
            issue(out, queue, j, false, &format!("next slab{j}"));
        }
        let load = |out: &mut Source, b: usize, ks: usize| {
            out.line(&format!(
                "ds_load_b64 v[{}:{}], v{read_w} offset:{}",
                wfrag(b),
                wfrag(b) + 1,
                base + 256 * ks
            ));
            for i in 0..tm {
                out.line(&format!(
                    "ds_load_b64 v[{}:{}], v{read_a} offset:{}",
                    afrag(b, i),
                    afrag(b, i) + 1,
                    base + 1024 * i + 256 * ks
                ));
            }
        };
        load(out, 0, 0);
        for ks in 0..4 {
            if ks + 1 < 4 {
                load(out, (ks + 1) % 2, ks + 1);
                out.line(&format!("s_wait_dscnt {:#x}", 1 + tm));
            } else {
                out.line("s_wait_dscnt 0x0");
            }
            for i in 0..tm {
                let target = acc(i);
                out.line(&format!(
                    "v_wmma_f32_16x16x16_fp8_fp8 v[{target}:{}], v[{}:{}], v[{}:{}], v[{target}:{}]",
                    target + 7,
                    wfrag(ks % 2),
                    wfrag(ks % 2) + 1,
                    afrag(ks % 2, i),
                    afrag(ks % 2, i) + 1,
                    target + 7
                ));
            }
        }
    };
    out.comment("pairs of steps that load the pair after them: steps / 2 - 1 of them");
    out.line("s_lshr_b32 s21, s10, 1");
    out.line("s_add_i32 s21, s21, -1");
    out.label(".Lpair");
    out.line("s_cmp_eq_u32 s21, 0");
    out.line("s_cbranch_scc1 .Ltail");
    for j in 0..NARROW_RING {
        slab(&mut out, &mut queue, j, true);
    }
    queue.next_step();
    out.line("s_add_i32 s21, s21, -1");
    out.line("s_branch .Lpair");
    out.label(".Ltail");
    for j in 0..NARROW_RING {
        slab(&mut out, &mut queue, j, false);
    }

    out.comment("each value times 2^(r - 127) of its row and the scale of its token");
    let (tscale, refs, factor, held) = (|i: usize| 96 + i, 100, |e: usize| 104 + e, 112);
    out.line(&format!("v_add_u32 v{t0}, s19, v3"));
    out.line(&format!("v_lshlrev_b32 v{t1}, 2, v{t0}"));
    for i in 0..tm {
        out.line(&format!(
            "global_load_dword v{}, v{t1}, s[30:31] offset:{}",
            tscale(i),
            64 * i
        ));
    }
    out.line("s_lshl_b32 s40, s28, 4");
    out.line("s_add_u32 s40, s40, s17");
    out.line(&format!("v_lshlrev_b32 v{t2}, 3, v4"));
    out.line(&format!("v_add_u32 v{t2}, s40, v{t2}"));
    out.line(&format!(
        "global_load_dwordx2 v[{refs}:{}], v{t2}, s[36:37]",
        refs + 1
    ));
    out.line("s_waitcnt vmcnt(0)");
    for e in 0..8 {
        out.line(&format!(
            "v_bfe_u32 v{}, v{}, {}, 8",
            factor(e),
            refs + e / 4,
            8 * (e % 4)
        ));
        out.line(&format!("v_lshlrev_b32 v{0}, 23, v{0}", factor(e)));
    }
    for i in 0..tm {
        for e in 0..8 {
            let target = acc(i) + e;
            out.line(&format!("v_mul_f32 v{target}, v{}, v{target}", factor(e)));
            out.line(&format!("v_mul_f32 v{target}, v{}, v{target}", tscale(i)));
        }
    }
    let address = |out: &mut Source, i: usize| {
        out.line(&format!("v_add_u32 v{t3}, {}, v{t0}", 16 * i));
        out.line(&format!("v_mul_lo_u32 v{t3}, s11, v{t3}"));
        out.line(&format!("v_add_u32 v{t3}, v{t2}, v{t3}"));
        out.line(&format!("v_lshlrev_b32 v{t3}, 2, v{t3}"));
    };
    let store = |out: &mut Source, i: usize, base: &str| {
        let source = acc(i);
        out.line(&format!(
            "global_store_dwordx4 v{t3}, v[{source}:{}], {base}",
            source + 3
        ));
        out.line(&format!(
            "global_store_dwordx4 v{t3}, v[{}:{}], {base} offset:16",
            source + 4,
            source + 7
        ));
    };
    out.comment(
        "the result, token major: added to what the output holds when s32 says so, for the",
    );
    out.comment(
        "tokens below s41 (zero: every token of the tile; a single step's row is token zero)",
    );
    out.line("s_cmp_eq_u32 s41, 0");
    out.line("s_cselect_b32 s41, -1, s41");
    let held_tokens = |out: &mut Source, i: usize| {
        out.line(&format!("v_add_u32 v{t3}, {}, v{t0}", 16 * i));
        out.line(&format!("v_cmp_gt_u32_e32 vcc_lo, s41, v{t3}"));
        out.line("s_and_saveexec_b32 s44, vcc_lo");
    };
    out.line("s_cmp_eq_u32 s32, 0");
    out.line("s_cbranch_scc1 .Lstore");
    for i in 0..tm {
        held_tokens(&mut out, i);
        address(&mut out, i);
        for half in 0..2 {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{t3}, s[4:5] offset:{}",
                held + 4 * half,
                held + 4 * half + 3,
                16 * half
            ));
        }
        out.line("s_waitcnt vmcnt(0)");
        for e in 0..8 {
            let target = acc(i) + e;
            out.line(&format!("v_add_f32 v{target}, v{}, v{target}", held + e));
        }
        store(&mut out, i, "s[4:5]");
        out.line("s_mov_b32 exec_lo, s44");
    }
    out.line("s_branch .Lstored");
    out.label(".Lstore");
    for i in 0..tm {
        held_tokens(&mut out, i);
        address(&mut out, i);
        store(&mut out, i, "s[4:5]");
        out.line("s_mov_b32 exec_lo, s44");
    }
    out.label(".Lstored");
    out.comment(
        "the mirror holds the tokens below its row count: f32 rows, or each value rounded to",
    );
    out.comment(
        "BF16 two bytes a value when the row count carries MIRROR_BF16 (the AMD tensor group's",
    );
    out.comment("default exchange), as every mirrored half-precision product stores it");
    super::gemm_mxfp4::mirror_block(&mut out, (120, 121), |out, bf16| {
        for i in 0..tm {
            out.line(&format!("v_add_u32 v{t3}, {}, v{t0}", 16 * i));
            out.line(&format!("v_cmp_gt_u32_e32 vcc_lo, s33, v{t3}"));
            out.line("s_and_saveexec_b32 s39, vcc_lo");
            out.line(&format!("v_mul_lo_u32 v{t3}, s11, v{t3}"));
            out.line(&format!("v_add_u32 v{t3}, v{t2}, v{t3}"));
            out.line(&format!("v_lshlrev_b32 v{t3}, 2, v{t3}"));
            super::gemm_mxfp4::mirror_store(out, acc(i), t3, bf16);
            out.line("s_mov_b32 exec_lo, s39");
        }
    });
    out.label(".Lnomirror");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");

    out.comment(
        "**Mode 1: the rows' reference exponents.** Thread t scans the steps t % 2, t % 2 + 2,",
    );
    out.comment(
        "... of row t / 2 (the last step again for an odd count), the pair meets through the",
    );
    out.comment("segment, and the even thread writes max(e_max - 6, 1).");
    out.label(".Lreference");
    out.line("v_mov_b32 v11, 0");
    out.line("v_mov_b32 v12, v6");
    out.line("s_add_u32 s39, s10, 1");
    out.line("s_lshr_b32 s39, s39, 1");
    out.line("s_add_i32 s24, s10, -1");
    out.line("s_mov_b32 s21, 0");
    out.label(".Lscan");
    out.line("v_min_u32 v13, s24, v12");
    out.line(&format!("v_mad_u32_u24 v13, v13, s26, v{wrec}"));
    out.line("global_load_dwordx2 v[14:15], v13, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    for word in 14..16 {
        out.line(&format!("v_bfe_u32 v16, v{word}, 0, 8"));
        out.line(&format!("v_bfe_u32 v17, v{word}, 8, 8"));
        out.line(&format!("v_bfe_u32 v18, v{word}, 16, 8"));
        out.line(&format!("v_lshrrev_b32 v19, 24, v{word}"));
        out.line("v_max3_u32 v11, v16, v17, v11");
        out.line("v_max3_u32 v11, v18, v19, v11");
    }
    out.line("v_add_u32 v12, 2, v12");
    out.line("s_add_u32 s21, s21, 1");
    out.line("s_cmp_lt_u32 s21, s39");
    out.line("s_cbranch_scc1 .Lscan");
    out.line("v_lshlrev_b32 v13, 2, v0");
    out.line("ds_store_b32 v13, v11");
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line("v_lshlrev_b32 v13, 3, v5");
    out.line("ds_load_b64 v[14:15], v13");
    out.line("s_wait_dscnt 0x0");
    out.line("v_max_u32 v14, v15, v14");
    out.line("v_subrev_nc_u32 v14, 6, v14");
    out.line("v_max_i32 v14, 1, v14");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v6");
    out.line("s_and_saveexec_b32 s39, vcc_lo");
    out.line("global_store_byte v9, v14, s[36:37]");
    out.line("s_mov_b32 exec_lo, s39");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// Groups of eight values a thread of [`write_rms`] holds: a row of up to `256 * 8 * 3` values.
pub const RMS_GROUPS: usize = 3;

/// The cross-lane sum (or maximum) of `register` over a wave, left in every lane: the quad and row
/// permutations, then the two rows of sixteen.
fn wave_reduce(out: &mut Source, operation: &str, register: u32, scratch: u32) {
    for step in [
        "quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf",
        "quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf",
        "row_half_mirror row_mask:0xf bank_mask:0xf",
        "row_mirror row_mask:0xf bank_mask:0xf",
    ] {
        out.line(&format!(
            "{operation} v{register}, v{register}, v{register} {step}"
        ));
    }
    out.line(&format!("v_permlanex16_b32 v{scratch}, v{register}, 0, 0"));
    out.line(&format!("{operation} v{register}, v{register}, v{scratch}"));
}

/// **The hidden-state normalization straight into the W4A8 product's operand** (TF-P02-095 S17,
/// the reference design's fused norm-and-quantize producer): one workgroup of 256 threads a token
/// holds the token's row in registers (eight values a group, groups `t`, `t + 256`, `t + 512`),
/// takes its root mean square against the weight, the largest magnitude of the normalized row,
/// and writes the E4M3 codes of every value under `max |x| / 448` straight into the fragment-tiled
/// tile the product reads — eight contiguous bytes a group, `128 * g` apart — with the scale
/// beside it. It replaces the normalization, the conversion into the half-precision tile and the
/// two halves of the activation quantization, and reads the row once.
///
/// Arguments: `0x00` the row (`f32 [token][width]`), `0x08` the weight (`f32 [width]`), `0x10`
/// the E4M3 tile, `0x18` the token scales, `0x20` the width (a multiple of eight, at most
/// `256 * 8 * RMS_GROUPS`), `0x24` epsilon, `0x28` one over the width, `0x30` the half-precision tile the
/// other products read, or zero when none does, `0x38` maxima to clear (one `f32` a token) for
/// the gated product that follows, or zero, and `0x40`/`0x48`/`0x50` a tensor-parallel exchange's
/// two partials (`f32 [token][width]`, zero for none) and the tokens that carry them, which are
/// added to the row and written back before it is normalized; `0x58`, when nonzero, says both
/// partials are the compressed exchange the W4A8 product writes (E4M3 at `token * width + k`, the
/// scales at that offset), and `0x60`/`0x68`, when nonzero, decompress them into those `f32` rows
/// and stop. Grid: one workgroup a token.
#[allow(clippy::too_many_lines)]
pub fn write_rms() -> String {
    let value = |j: usize| 8 + 8 * j as u32;
    let weight = |j: usize| 32 + 8 * j as u32;
    let mut out = Source::new(
        "rms_fp8_gfx1201_v1.s",
        "Prototype gfx1201 hidden-state normalization into the W4A8 product's E4M3 operand (TF-P02-095 S17, lossy, default off): one workgroup a token holds its row in registers, takes the root mean square against the weight and the largest normalized magnitude, and writes the E4M3 codes under max|x|/448 straight into the fragment-tiled tile with the token's scale, and the half-precision tile when another product reads it.",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_load_dwordx2 s[16:17], s[0:1], 0x30");
    out.line("s_load_dwordx2 s[30:31], s[0:1], 0x38");
    out.line("s_load_dwordx4 s[32:35], s[0:1], 0x40");
    out.line("s_load_dword s36, s[0:1], 0x50");
    out.line("s_load_dword s37, s[0:1], 0x58");
    out.line("s_load_dwordx4 s[52:55], s[0:1], 0x60");
    out.line(&format!(
        "s_load_dwordx2 s[58:59], s[0:1], {GATED_ARGUMENT:#x}"
    ));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_cmp_lg_u64 s[58:59], 0");
    out.line("s_cbranch_scc1 .Lgated");
    out.line("s_mov_b32 s18, ttmp9");
    out.line("s_lshr_b32 s19, s12, 3");
    out.comment("the token's row");
    out.line("s_mul_i32 s20, s18, s12");
    out.line("s_lshl_b32 s20, s20, 2");
    out.line("s_add_u32 s4, s4, s20");
    out.line("s_addc_u32 s5, s5, 0");
    out.comment(
        "its place in the E4M3 tile: (t / 16) * width * 16 + (t % 16) * 8, then 128 a group",
    );
    out.line("s_lshr_b32 s21, s18, 4");
    out.line("s_mul_i32 s21, s21, s12");
    out.line("s_lshl_b32 s21, s21, 4");
    out.line("s_and_b32 s22, s18, 15");
    out.line("s_lshl_b32 s23, s22, 3");
    out.line("s_add_u32 s21, s21, s23");
    out.comment(
        "and in the half-precision tile: (t / 16) * width * 32 + (t % 16) * 16, 256 a group",
    );
    out.line("s_lshr_b32 s24, s18, 4");
    out.line("s_mul_i32 s24, s24, s12");
    out.line("s_lshl_b32 s24, s24, 5");
    out.line("s_lshl_b32 s23, s22, 4");
    out.line("s_add_u32 s24, s24, s23");
    out.line("v_lshlrev_b32 v1, 5, v0");
    out.comment("zeros where a lane holds no group: its values and its weights, which the");
    out.comment("normalized row multiplies, so a register a lane never loads is never read");
    for j in 0..RMS_GROUPS {
        for index in 0..8 {
            out.line(&format!("v_mov_b32 v{}, 0", value(j) + index));
            out.line(&format!("v_mov_b32 v{}, 0", weight(j) + index));
        }
    }
    for j in 0..RMS_GROUPS {
        out.line(&format!("v_add_u32 v2, {}, v0", 256 * j));
        out.line("v_cmp_gt_u32_e32 vcc_lo, s19, v2");
        out.line("s_and_saveexec_b32 s25, vcc_lo");
        for half in 0..2 {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v1, s[4:5] offset:{}",
                value(j) + 4 * half,
                value(j) + 4 * half + 3,
                8192 * j as u32 + 16 * half
            ));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v1, s[6:7] offset:{}",
                weight(j) + 4 * half,
                weight(j) + 4 * half + 3,
                8192 * j as u32 + 16 * half
            ));
        }
        out.line("s_mov_b32 exec_lo, s25");
    }
    out.line("s_waitcnt vmcnt(0)");
    out.comment(
        "a token that carries a tensor-parallel exchange takes the residual plus the sum of",
    );
    out.comment(
        "the two partials, in the order the elementwise pass adds them, and writes it back",
    );
    out.line("s_cmp_eq_u64 s[32:33], 0");
    out.line("s_cbranch_scc1 .Lnofold");
    out.line("s_cmp_ge_u32 s18, s36");
    out.line("s_cbranch_scc1 .Lnofold");
    let partial = |j: usize| 64 + 16 * j as u32;
    let received = |j: usize| 72 + 16 * j as u32;
    out.line("s_cmp_lg_u32 s37, 0");
    out.line("s_cbranch_scc1 .Lfoldfp8");
    out.line("s_add_u32 s32, s32, s20");
    out.line("s_addc_u32 s33, s33, 0");
    out.line("s_add_u32 s34, s34, s20");
    out.line("s_addc_u32 s35, s35, 0");
    out.comment("zeros where a lane holds no group, as its values are");
    for j in 0..RMS_GROUPS {
        for index in 0..8 {
            out.line(&format!("v_mov_b32 v{}, 0", partial(j) + index));
            out.line(&format!("v_mov_b32 v{}, 0", received(j) + index));
        }
    }
    for j in 0..RMS_GROUPS {
        out.line(&format!("v_add_u32 v2, {}, v0", 256 * j));
        out.line("v_cmp_gt_u32_e32 vcc_lo, s19, v2");
        out.line("s_and_saveexec_b32 s25, vcc_lo");
        for half in 0..2 {
            for (at, base) in [(partial(j), "s[32:33]"), (received(j), "s[34:35]")] {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v1, {base} offset:{}",
                    at + 4 * half,
                    at + 4 * half + 3,
                    8192 * j as u32 + 16 * half
                ));
            }
        }
        out.line("s_mov_b32 exec_lo, s25");
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_branch .Lfoldsum");
    out.comment("a compressed exchange: E4M3 codes at token * width + k and one scale a token and");
    out.comment("64 values at s37 + (token * width / 64 + k / 64) * 4, in both buffers");
    out.label(".Lfoldfp8");
    out.line("s_lshr_b32 s50, s20, 2");
    out.line("s_add_u32 s42, s32, s50");
    out.line("s_addc_u32 s43, s33, 0");
    out.line("s_add_u32 s44, s34, s50");
    out.line("s_addc_u32 s45, s35, 0");
    out.line("s_lshr_b32 s50, s20, 6");
    out.line("s_add_u32 s50, s50, s37");
    out.line("s_add_u32 s46, s32, s50");
    out.line("s_addc_u32 s47, s33, 0");
    out.line("s_add_u32 s48, s34, s50");
    out.line("s_addc_u32 s49, s35, 0");
    out.line("v_lshlrev_b32 v130, 3, v0");
    out.line("v_lshrrev_b32 v131, 3, v0");
    out.line("v_lshlrev_b32 v131, 2, v131");
    for register in 112..130 {
        out.line(&format!("v_mov_b32 v{register}, 0"));
    }
    for j in 0..RMS_GROUPS {
        out.line(&format!("v_add_u32 v2, {}, v0", 256 * j));
        out.line("v_cmp_gt_u32_e32 vcc_lo, s19, v2");
        out.line("s_and_saveexec_b32 s25, vcc_lo");
        let (codes, scale) = (112 + 4 * j as u32, 124 + 2 * j as u32);
        out.line(&format!(
            "global_load_dwordx2 v[{codes}:{}], v130, s[42:43] offset:{}",
            codes + 1,
            2048 * j
        ));
        out.line(&format!(
            "global_load_dwordx2 v[{}:{}], v130, s[44:45] offset:{}",
            codes + 2,
            codes + 3,
            2048 * j
        ));
        out.line(&format!(
            "global_load_dword v{scale}, v131, s[46:47] offset:{}",
            128 * j
        ));
        out.line(&format!(
            "global_load_dword v{}, v131, s[48:49] offset:{}",
            scale + 1,
            128 * j
        ));
        out.line("s_mov_b32 exec_lo, s25");
    }
    out.line("s_waitcnt vmcnt(0)");
    for j in 0..RMS_GROUPS {
        let (codes, scale) = (112 + 4 * j as u32, 124 + 2 * j as u32);
        for (word, into, factor) in [
            (codes, partial(j), scale),
            (codes + 2, received(j), scale + 1),
        ] {
            for (half, source) in [(0u32, word), (1, word), (2, word + 1), (3, word + 1)] {
                let select = if half % 2 == 1 { " op_sel:[1,0]" } else { "" };
                out.line(&format!(
                    "v_cvt_pk_f32_fp8_e64 v[{}:{}], v{source}{select}",
                    into + 2 * half,
                    into + 2 * half + 1
                ));
            }
            for index in 0..8 {
                out.line(&format!("v_mul_f32 v{0}, v{factor}, v{0}", into + index));
            }
        }
    }
    out.comment(
        "decompress only (s[52:53], s[54:55] the f32 rows): the two partials as rows, and stop",
    );
    out.line("s_cmp_eq_u64 s[52:53], 0");
    out.line("s_cbranch_scc1 .Lfoldsum");
    out.line("s_add_u32 s52, s52, s20");
    out.line("s_addc_u32 s53, s53, 0");
    out.line("s_add_u32 s54, s54, s20");
    out.line("s_addc_u32 s55, s55, 0");
    for j in 0..RMS_GROUPS {
        out.line(&format!("v_add_u32 v2, {}, v0", 256 * j));
        out.line("v_cmp_gt_u32_e32 vcc_lo, s19, v2");
        out.line("s_and_saveexec_b32 s25, vcc_lo");
        for half in 0..2 {
            for (at, base) in [(partial(j), "s[52:53]"), (received(j), "s[54:55]")] {
                out.line(&format!(
                    "global_store_dwordx4 v1, v[{}:{}], {base} offset:{}",
                    at + 4 * half,
                    at + 4 * half + 3,
                    8192 * j as u32 + 16 * half
                ));
            }
        }
        out.line("s_mov_b32 exec_lo, s25");
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.label(".Lfoldsum");
    for j in 0..RMS_GROUPS {
        for index in 0..8 {
            out.line(&format!(
                "v_add_f32 v{0}, v{0}, v{1}",
                partial(j) + index,
                received(j) + index
            ));
            out.line(&format!(
                "v_add_f32 v{0}, v{0}, v{1}",
                value(j) + index,
                partial(j) + index
            ));
        }
    }
    for j in 0..RMS_GROUPS {
        out.line(&format!("v_add_u32 v2, {}, v0", 256 * j));
        out.line("v_cmp_gt_u32_e32 vcc_lo, s19, v2");
        out.line("s_and_saveexec_b32 s25, vcc_lo");
        for half in 0..2 {
            out.line(&format!(
                "global_store_dwordx4 v1, v[{}:{}], s[4:5] offset:{}",
                value(j) + 4 * half,
                value(j) + 4 * half + 3,
                8192 * j as u32 + 16 * half
            ));
        }
        out.line("s_mov_b32 exec_lo, s25");
    }
    out.label(".Lnofold");
    out.line("v_mov_b32 v3, 0");
    for j in 0..RMS_GROUPS {
        for index in 0..8 {
            out.line(&format!("v_fmac_f32 v3, v{0}, v{0}", value(j) + index));
        }
    }
    wave_reduce(&mut out, "v_add_f32", 3, 4);
    out.comment("the eight waves' sums through the group segment, added in wave order");
    out.line("v_lshrrev_b32 v5, 5, v0");
    out.line("v_and_b32 v6, 31, v0");
    out.line("v_lshlrev_b32 v5, 2, v5");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v6");
    out.line("s_and_saveexec_b32 s25, vcc_lo");
    out.line("ds_store_b32 v5, v3");
    out.line("s_mov_b32 exec_lo, s25");
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line("v_mov_b32 v7, 0");
    out.line("v_mov_b32 v3, 0");
    for wave in 0..8 {
        out.line(&format!("ds_load_b32 v4, v7 offset:{}", 4 * wave));
        out.line("s_wait_dscnt 0x0");
        out.line("v_add_f32 v3, v3, v4");
    }
    out.line("v_mul_f32 v3, s14, v3");
    out.line("v_add_f32 v3, s13, v3");
    out.line("v_sqrt_f32 v3, v3");
    out.line("v_rcp_f32 v3, v3");
    out.comment("normalized and weighted, and the row's largest magnitude");
    out.line("v_mov_b32 v4, 0");
    for j in 0..RMS_GROUPS {
        for index in 0..8 {
            let at = value(j) + index;
            out.line(&format!("v_mul_f32 v{at}, v3, v{at}"));
            out.line(&format!("v_mul_f32 v{at}, v{}, v{at}", weight(j) + index));
            out.line(&format!("v_maximum_f32 v4, |v{at}|, v4"));
        }
    }
    wave_reduce(&mut out, "v_maximum_f32", 4, 6);
    out.line("v_and_b32 v6, 31, v0");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v6");
    out.line("s_and_saveexec_b32 s25, vcc_lo");
    out.line("ds_store_b32 v5, v4 offset:32");
    out.line("s_mov_b32 exec_lo, s25");
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line("v_mov_b32 v4, 0");
    for wave in 0..8 {
        out.line(&format!("ds_load_b32 v6, v7 offset:{}", 32 + 4 * wave));
        out.line("s_wait_dscnt 0x0");
        out.line("v_maximum_f32 v4, v6, v4");
    }
    out.comment("the scale, kept from zero, and its reciprocal; thread zero writes the scale");
    out.line("v_maximum_f32 v4, 0x0da24260, v4");
    out.line(&format!(
        "v_mul_f32 v4, {:#010x}, v4",
        (1.0f32 / 448.0).to_bits()
    ));
    out.line("v_rcp_f32 v6, v4");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v0");
    out.line("s_and_saveexec_b32 s25, vcc_lo");
    out.line("s_lshl_b32 s26, s18, 2");
    out.line("v_mov_b32 v7, s26");
    out.line("global_store_dword v7, v4, s[10:11]");
    out.comment("and clears the token's maximum for the gated product that follows, when asked");
    out.line("s_cmp_eq_u64 s[30:31], 0");
    out.line("s_cbranch_scc1 .Lnoclear");
    out.line("v_mov_b32 v62, 0");
    out.line("global_store_dword v7, v62, s[30:31]");
    out.label(".Lnoclear");
    out.line("s_mov_b32 exec_lo, s25");
    out.line(&format!("s_mov_b32 s26, {:#010x}", 448.0f32.to_bits()));
    out.line(&format!("s_mov_b32 s27, {:#010x}", (-448.0f32).to_bits()));
    out.line("s_cmp_eq_u64 s[16:17], 0");
    out.line("s_cselect_b32 s28, 0, 1");
    for j in 0..RMS_GROUPS {
        out.line(&format!("v_add_u32 v2, {}, v0", 256 * j));
        out.line("v_cmp_gt_u32_e32 vcc_lo, s19, v2");
        out.line("s_and_saveexec_b32 s25, vcc_lo");
        out.comment("the half-precision tile first, a lane's halves in the order 0 2 1 3 4 6 5 7");
        out.line("s_cmp_eq_u32 s28, 0");
        out.line(&format!("s_cbranch_scc1 .Lnohalf{j}"));
        let at = value(j);
        for (pair, (a, b)) in [(0, 2), (1, 3), (4, 6), (5, 7)].iter().enumerate() {
            out.line(&format!("v_cvt_f16_f32 v62, v{}", at + a));
            out.line(&format!("v_cvt_f16_f32 v63, v{}", at + b));
            out.line(&format!("v_pack_b32_f16 v{}, v62, v63", 56 + pair));
        }
        out.line("v_lshlrev_b32 v7, 8, v2");
        out.line("v_add_u32 v7, s24, v7");
        out.line("global_store_dwordx4 v7, v[56:59], s[16:17]");
        out.label(&format!(".Lnohalf{j}"));
        for index in 0..8 {
            out.line(&format!("v_mul_f32 v{0}, v6, v{0}", at + index));
            out.line(&format!("v_maximum_f32 v{0}, s27, v{0}", at + index));
            out.line(&format!("v_minimum_f32 v{0}, s26, v{0}", at + index));
        }
        out.line(&format!("v_cvt_pk_fp8_f32 v60, v{}, v{}", at, at + 1));
        out.line(&format!(
            "v_cvt_pk_fp8_f32 v60, v{}, v{} op_sel:[0,0,1]",
            at + 2,
            at + 3
        ));
        out.line(&format!("v_cvt_pk_fp8_f32 v61, v{}, v{}", at + 4, at + 5));
        out.line(&format!(
            "v_cvt_pk_fp8_f32 v61, v{}, v{} op_sel:[0,0,1]",
            at + 6,
            at + 7
        ));
        out.line("v_lshlrev_b32 v7, 7, v2");
        out.line("v_add_u32 v7, s21, v7");
        out.line("global_store_dwordx2 v7, v[60:61], s[8:9]");
        out.line("s_mov_b32 exec_lo, s25");
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    write_gated_rms(&mut out);
    out.finish()
}

/// Where [`write_rms`] reads the gate of the per-head form; nonzero selects it.
pub const GATED_ARGUMENT: usize = 0x70;
/// The head width of the per-head form.
pub const GATED_HEAD: usize = 128;

/// **The recurrence's gated per-head normalization straight into the E4M3 operand** (TF-P02-095
/// S22, the W4A8 prototype only; the reference design's `gdn_norm_quant`): `RmsFp8` with a
/// nonzero gate at [`GATED_ARGUMENT`] normalizes each head of 128 values of the token's row on
/// its own, against the head's weight (`0x08`, 128 values) and `1 / 128` (`0x28`), multiplies by
/// `z * sigma(z)` of the gate's row, rounds to half precision, and writes the E4M3 tile under the
/// token's `max |x| / 448` — every value bit for bit what `RmsRow`, `PrefillHalf` and the two
/// halves of the activation quantization leave. A thread holds eight columns a group (sixteen
/// threads a head), so a head's sum of squares is the one-row program's: each lane's two runs of
/// four, then the same pairwise tree over its sixteen lanes and the two halves added last.
fn write_gated_rms(out: &mut Source) {
    let value = |j: usize| 8 + 8 * j as u32;
    let gate = |j: usize| 32 + 8 * j as u32;
    let weight = 56u32;
    out.label(".Lgated");
    out.line("s_mov_b32 s18, ttmp9");
    out.line("s_lshr_b32 s19, s12, 3");
    out.comment("the token's rows, and its place in the E4M3 tile, as the plain form's");
    out.line("s_mul_i32 s20, s18, s12");
    out.line("s_lshl_b32 s20, s20, 2");
    out.line("s_add_u32 s4, s4, s20");
    out.line("s_addc_u32 s5, s5, 0");
    out.line("s_add_u32 s58, s58, s20");
    out.line("s_addc_u32 s59, s59, 0");
    out.line("s_lshr_b32 s21, s18, 4");
    out.line("s_mul_i32 s21, s21, s12");
    out.line("s_lshl_b32 s21, s21, 4");
    out.line("s_and_b32 s22, s18, 15");
    out.line("s_lshl_b32 s23, s22, 3");
    out.line("s_add_u32 s21, s21, s23");
    out.line("v_lshlrev_b32 v1, 5, v0");
    out.comment("the head's weight: thread t holds its columns 8 * (t % 16) ..");
    out.line("v_and_b32 v2, 15, v0");
    out.line("v_lshlrev_b32 v2, 5, v2");
    for half in 0..2 {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v2, s[6:7] offset:{}",
            weight + 4 * half,
            weight + 4 * half + 3,
            16 * half
        ));
    }
    for j in 0..RMS_GROUPS {
        for index in 0..8 {
            out.line(&format!("v_mov_b32 v{}, 0", value(j) + index));
        }
    }
    for j in 0..RMS_GROUPS {
        out.line(&format!("v_add_u32 v2, {}, v0", 256 * j));
        out.line("v_cmp_gt_u32_e32 vcc_lo, s19, v2");
        out.line("s_and_saveexec_b32 s25, vcc_lo");
        for half in 0..2 {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v1, s[4:5] offset:{}",
                value(j) + 4 * half,
                value(j) + 4 * half + 3,
                8192 * j as u32 + 16 * half
            ));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v1, s[58:59] offset:{}",
                gate(j) + 4 * half,
                gate(j) + 4 * half + 3,
                8192 * j as u32 + 16 * half
            ));
        }
        out.line("s_mov_b32 exec_lo, s25");
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_mov_b32 v4, 0");
    for j in 0..RMS_GROUPS {
        out.line(&format!("v_add_u32 v2, {}, v0", 256 * j));
        out.line("v_cmp_gt_u32_e32 vcc_lo, s19, v2");
        out.line("s_and_saveexec_b32 s25, vcc_lo");
        out.comment(&format!(
            "group {j}: the one-row program's two lanes, their pair, the tree"
        ));
        for (run, sum) in [(0, 80), (4, 81)] {
            out.line(&format!("v_mov_b32 v{sum}, 0"));
            for index in 0..4 {
                out.line(&format!(
                    "v_fmac_f32 v{sum}, v{0}, v{0}",
                    value(j) + run + index
                ));
            }
        }
        out.line("v_add_f32 v80, v81, v80");
        for shift in [1, 2, 4] {
            out.line(&format!(
                "v_add_f32 v80, v80, v80 row_shr:{shift} bound_ctrl:0"
            ));
        }
        out.line("v_mov_b32_dpp v82, v80 row_share:7 row_mask:0xf bank_mask:0xf");
        out.line("v_mov_b32_dpp v83, v80 row_share:15 row_mask:0xf bank_mask:0xf");
        out.line("v_add_f32 v84, v83, v82");
        out.line("v_mul_f32 v84, s14, v84");
        out.line("v_add_f32 v84, s13, v84");
        out.line("v_sqrt_f32 v84, v84");
        out.line("v_rcp_f32 v84, v84");
        for index in 0..8 {
            let (x, z) = (value(j) + index, gate(j) + index);
            out.line(&format!("v_mul_f32 v{x}, v84, v{x}"));
            out.line(&format!("v_mul_f32 v{x}, v{}, v{x}", weight + index));
            out.line(&format!("v_mul_f32 v85, 0xbfb8aa3b, v{z}"));
            out.line("v_exp_f32 v85, v85");
            out.line("v_add_f32 v85, 1.0, v85");
            out.line("v_rcp_f32 v85, v85");
            out.line(&format!("v_mul_f32 v85, v{z}, v85"));
            out.line(&format!("v_mul_f32 v{x}, v85, v{x}"));
            out.comment("rounded to half precision, as the half-precision tile holds it");
            out.line(&format!("v_cvt_f16_f32 v{x}, v{x}"));
            out.line(&format!("v_cvt_f32_f16 v{x}, v{x}"));
            out.line(&format!("v_maximum_f32 v4, |v{x}|, v4"));
        }
        out.line("s_mov_b32 exec_lo, s25");
    }
    out.comment("the token's largest magnitude over the eight waves, as the plain form takes it");
    wave_reduce(out, "v_maximum_f32", 4, 6);
    out.line("v_lshrrev_b32 v5, 5, v0");
    out.line("v_lshlrev_b32 v5, 2, v5");
    out.line("v_and_b32 v6, 31, v0");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v6");
    out.line("s_and_saveexec_b32 s25, vcc_lo");
    out.line("ds_store_b32 v5, v4 offset:32");
    out.line("s_mov_b32 exec_lo, s25");
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line("v_mov_b32 v7, 0");
    out.line("v_mov_b32 v4, 0");
    for wave in 0..8 {
        out.line(&format!("ds_load_b32 v6, v7 offset:{}", 32 + 4 * wave));
        out.line("s_wait_dscnt 0x0");
        out.line("v_maximum_f32 v4, v6, v4");
    }
    out.line("v_maximum_f32 v4, 0x0da24260, v4");
    out.line(&format!(
        "v_mul_f32 v4, {:#010x}, v4",
        (1.0f32 / 448.0).to_bits()
    ));
    out.line("v_rcp_f32 v6, v4");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v0");
    out.line("s_and_saveexec_b32 s25, vcc_lo");
    out.line("s_lshl_b32 s26, s18, 2");
    out.line("v_mov_b32 v7, s26");
    out.line("global_store_dword v7, v4, s[10:11]");
    out.line("s_mov_b32 exec_lo, s25");
    out.line(&format!("s_mov_b32 s26, {:#010x}", 448.0f32.to_bits()));
    out.line(&format!("s_mov_b32 s27, {:#010x}", (-448.0f32).to_bits()));
    for j in 0..RMS_GROUPS {
        out.line(&format!("v_add_u32 v2, {}, v0", 256 * j));
        out.line("v_cmp_gt_u32_e32 vcc_lo, s19, v2");
        out.line("s_and_saveexec_b32 s25, vcc_lo");
        let at = value(j);
        for index in 0..8 {
            out.line(&format!("v_mul_f32 v{0}, v6, v{0}", at + index));
            out.line(&format!("v_maximum_f32 v{0}, s27, v{0}", at + index));
            out.line(&format!("v_minimum_f32 v{0}, s26, v{0}", at + index));
        }
        out.line(&format!("v_cvt_pk_fp8_f32 v60, v{}, v{}", at, at + 1));
        out.line(&format!(
            "v_cvt_pk_fp8_f32 v60, v{}, v{} op_sel:[0,0,1]",
            at + 2,
            at + 3
        ));
        out.line(&format!("v_cvt_pk_fp8_f32 v61, v{}, v{}", at + 4, at + 5));
        out.line(&format!(
            "v_cvt_pk_fp8_f32 v61, v{}, v{} op_sel:[0,0,1]",
            at + 6,
            at + 7
        ));
        out.line("v_lshlrev_b32 v7, 7, v2");
        out.line("v_add_u32 v7, s21, v7");
        out.line("global_store_dwordx2 v7, v[60:61], s[8:9]");
        out.line("s_mov_b32 exec_lo, s25");
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
}
/// **The gated activation's E4M3 quantization** (TF-P02-095 S17, after the reference design's
/// `silu_mul_quant`): the wide half-precision tile the product's mode 2 wrote and the tokens'
/// maxima it folded become the E4M3 tile the down product reads, a lane's sixteen bytes to its
/// eight at the same place, under `max |x| / 448` a token, with the scale beside it. One thread a
/// lane slot, every load and store contiguous across the wave.
///
/// Arguments: `0x00` the wide tile, `0x08` the maxima (`f32` bits), `0x10` the E4M3 tile, `0x18`
/// the token scales, `0x20` the features (a multiple of 128). Grid: tokens * features / 2048
/// workgroups of 256 threads; a workgroup's eight tiles lie in one row of sixteen tokens.
pub fn write_half_fp8() -> String {
    let mut out = Source::new(
        "half_fp8_gfx1201_v1.s",
        "Prototype gfx1201 E4M3 quantization of the W4A8 gated activation (TF-P02-095 S17, lossy, default off): the wide half-precision tile and the tokens' maxima the gated product wrote become the fragment-tiled E4M3 tile under max|x|/448 a token, one thread a lane's slot.",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s12, s[0:1], 0x20");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("the workgroup's first tile, its row of sixteen tokens and its feature tile");
    out.line("s_lshl_b32 s14, ttmp9, 3");
    out.line("s_lshr_b32 s13, s12, 4");
    out.divide("s14", "s13", 5, 6, 7);
    out.line("v_readfirstlane_b32 s15, v5");
    out.line("v_readfirstlane_b32 s16, v6");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_and_b32 v2, 15, v1");
    out.line("s_lshl_b32 s17, s15, 4");
    out.line("v_add_u32 v2, s17, v2");
    out.line("v_lshlrev_b32 v3, 2, v2");
    out.line("s_lshl_b32 s18, ttmp9, 8");
    out.line("v_add_u32 v4, s18, v0");
    out.line("v_lshlrev_b32 v5, 4, v4");
    out.line("global_load_dwordx4 v[8:11], v5, s[4:5]");
    out.line("global_load_dword v6, v3, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_maximum_f32 v6, 0x0da24260, v6");
    out.line(&format!(
        "v_mul_f32 v6, {:#010x}, v6",
        (1.0f32 / 448.0).to_bits()
    ));
    out.line("v_rcp_f32 v7, v6");
    out.comment("the feature tile zero's first sixteen lanes write their tokens' scales");
    out.line("s_cmp_eq_u32 s16, 0");
    out.line("s_cbranch_scc0 .Lscaled");
    out.line("v_cmp_gt_u32_e32 vcc_lo, 16, v0");
    out.line("s_and_saveexec_b32 s19, vcc_lo");
    out.line("global_store_dword v3, v6, s[10:11]");
    out.line("s_mov_b32 exec_lo, s19");
    out.label(".Lscaled");
    out.line(&format!("s_mov_b32 s20, {:#010x}", 448.0f32.to_bits()));
    out.line(&format!("s_mov_b32 s21, {:#010x}", (-448.0f32).to_bits()));
    for register in 0..4 {
        out.line(&format!(
            "v_cvt_f32_f16 v{}, v{}",
            12 + 2 * register,
            8 + register
        ));
        out.line(&format!(
            "v_lshrrev_b32 v{}, 16, v{}",
            13 + 2 * register,
            8 + register
        ));
        out.line(&format!("v_cvt_f32_f16 v{0}, v{0}", 13 + 2 * register));
    }
    for value in 12..20 {
        out.line(&format!("v_mul_f32 v{value}, v7, v{value}"));
        out.line(&format!("v_maximum_f32 v{value}, s21, v{value}"));
        out.line(&format!("v_minimum_f32 v{value}, s20, v{value}"));
    }
    out.line("v_cvt_pk_fp8_f32 v20, v12, v13");
    out.line("v_cvt_pk_fp8_f32 v20, v14, v15 op_sel:[0,0,1]");
    out.line("v_cvt_pk_fp8_f32 v21, v16, v17");
    out.line("v_cvt_pk_fp8_f32 v21, v18, v19 op_sel:[0,0,1]");
    out.line("v_lshlrev_b32 v5, 3, v4");
    out.line("global_store_dwordx2 v5, v[20:21], s[8:9]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

#[cfg(test)]
mod tests {
    /// E4M3 to a number, subnormals included.
    fn decode(code: u8) -> f64 {
        let exponent = i32::from((code >> 3) & 0x0f);
        let mantissa = f64::from(code & 7);
        let magnitude = if exponent == 0 {
            mantissa / 8.0 * 2f64.powi(-6)
        } else {
            (1.0 + mantissa / 8.0) * 2f64.powi(exponent - 7)
        };
        if code & 0x80 == 0 {
            magnitude
        } else {
            -magnitude
        }
    }

    /// **The narrow shapes' workgroups and group segments** are the numbers the backend's program
    /// list declares for them (`Program::workgroup_size` and `group_segment_bytes`), and a slab's
    /// activation share is a whole load a thread.
    #[test]
    fn the_narrow_shapes_are_what_the_backend_declares() {
        for (shape, threads, segment) in [
            (super::R32_T16, 64, 6_400),
            (super::R64_T16, 128, 10_496),
            (super::R64_T64, 128, 16_640),
        ] {
            assert_eq!(shape.threads(), threads);
            assert_eq!(shape.segment_bytes(), segment);
            assert!(matches!(shape.staged_activation_bytes(), 8 | 16 | 32));
        }
    }

    /// **Every E2M1 magnitude times `2^d` is an E4M3 number for `-8 <= d <= 6`**, which is the
    /// range the fold's table claims exact, and none of them reaches E4M3's largest finite code.
    #[test]
    fn the_fold_is_exact_over_fifteen_binades() {
        let magnitudes = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for distance in -8i32..=6 {
            for magnitude in magnitudes {
                let value = magnitude * 2f64.powi(distance);
                assert!(value <= 384.0, "{magnitude} at {distance}");
                assert!(
                    (0u8..0x7f).any(|code| decode(code) == value),
                    "{magnitude} at {distance} has no E4M3 code"
                );
            }
        }
        assert!(!(0u8..0x7f).any(|code| decode(code) == 0.5 * 2f64.powi(-9)));
    }

    /// **`RmsFp8`'s lanes that hold no group read no register they never loaded** (ADR-0063
    /// amendment of 2026-11-08, point 7). A row of 5,120 values is 640 groups of eight, so threads
    /// 128 to 255 hold no third group; their values are zero, and their weights were whatever an
    /// earlier wave left in those registers, multiplied into the row's largest magnitude
    /// (`0 · NaN` or `0 · inf` is NaN). The number forms dropped that NaN; the NaN-carrying forms
    /// made the token's scale NaN, which is the served pair's rows of nothing but NaN. Run on the
    /// wave interpreter with every vector register stale NaN or zero: the program answers every
    /// code and scale bit for bit as main's number forms did, the program without the cleared
    /// weights answers a NaN scale, and a NaN element makes its own token's scale NaN alone.
    #[test]
    fn rms_fp8_reads_no_stale_register_and_keeps_every_finite_bit() {
        use super::super::wave::Grid;
        const WIDTH: usize = 5_120;
        const TOKENS: usize = 3;
        const ROWS: usize = 4096;
        const WEIGHT: usize = ROWS + TOKENS * WIDTH * 4;
        const TILE: usize = WEIGHT + WIDTH * 4;
        const SCALES: usize = TILE + 16 * WIDTH;
        const END: usize = SCALES + 64;
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut draw = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut rows: Vec<f32> = (0..TOKENS * WIDTH)
            .map(|at| {
                let unit = (draw() >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                match at % 97 {
                    0 => 0.0,
                    1 => unit * 3.0e4,
                    2 => unit * 1.0e-30,
                    _ => unit * (1u32 << (at % 11)) as f32,
                }
            })
            .collect();
        let weights: Vec<f32> = (0..WIDTH)
            .map(|_| (draw() >> 40) as f32 / (1u64 << 24) as f32 + 0.25)
            .collect();
        let run = |source: &str, rows: &[f32], stale: u32| -> Vec<u8> {
            let mut memory = vec![0u8; END];
            let put = |memory: &mut Vec<u8>, at: usize, word: u64| {
                memory[at..at + 8].copy_from_slice(&word.to_le_bytes());
            };
            put(&mut memory, 0x00, ROWS as u64);
            put(&mut memory, 0x08, WEIGHT as u64);
            put(&mut memory, 0x10, TILE as u64);
            put(&mut memory, 0x18, SCALES as u64);
            put(
                &mut memory,
                0x20,
                WIDTH as u64 | (u64::from(1.0e-6f32.to_bits()) << 32),
            );
            put(&mut memory, 0x28, u64::from((1.0 / WIDTH as f32).to_bits()));
            for (at, value) in rows.iter().enumerate() {
                memory[ROWS + 4 * at..ROWS + 4 * at + 4].copy_from_slice(&value.to_le_bytes());
            }
            for (at, value) in weights.iter().enumerate() {
                memory[WEIGHT + 4 * at..WEIGHT + 4 * at + 4].copy_from_slice(&value.to_le_bytes());
            }
            let mut grid = Grid::new(memory);
            grid.stale = stale;
            grid.dispatch(source, 256, TOKENS as u32, 0);
            grid.memory[TILE..END].to_vec()
        };
        let scales = |answer: &[u8]| -> Vec<f32> {
            (0..TOKENS)
                .map(|token| {
                    let at = SCALES - TILE + 4 * token;
                    f32::from_le_bytes(answer[at..at + 4].try_into().unwrap())
                })
                .collect()
        };
        let fixed = super::write_rms();
        // the program as it stood: no cleared weights, and main's number forms
        let mut uncleared = fixed.clone();
        for register in 32..56 {
            uncleared = uncleared.replacen(&format!("v_mov_b32 v{register}, 0\n"), "", 1);
        }
        assert_eq!(
            uncleared.len() + 24 * "v_mov_b32 v32, 0\n".len(),
            fixed.len()
        );
        let main = uncleared
            .replace("v_maximum_f32", "v_max_num_f32")
            .replace("v_minimum_f32", "v_min_num_f32");
        let nan = 0x7fc0_0000;
        let clean = run(&fixed, &rows, 0);
        assert!(
            scales(&clean)
                .iter()
                .all(|scale| scale.is_finite() && *scale > 0.0)
        );
        assert_eq!(
            run(&fixed, &rows, nan),
            clean,
            "stale NaN registers move a code or a scale"
        );
        assert_eq!(run(&fixed, &rows, f32::INFINITY.to_bits()), clean);
        assert_eq!(
            run(&main, &rows, nan),
            clean,
            "a finite row does not keep main's bits"
        );
        assert_eq!(run(&main, &rows, 0), clean);
        // the failure: the NaN-carrying forms over the registers nobody loaded
        assert!(
            scales(&run(&uncleared, &rows, nan))
                .iter()
                .all(|scale| scale.is_nan()),
            "the uncleared weights no longer reach the maximum"
        );
        // a NaN element answers its own token's NaN scale, and no other token's bits move
        rows[WIDTH + 77] = f32::NAN;
        let poisoned = run(&fixed, &rows, nan);
        let held = scales(&poisoned);
        assert!(held[1].is_nan());
        assert_eq!(held[0].to_bits(), scales(&clean)[0].to_bits());
        assert_eq!(held[2].to_bits(), scales(&clean)[2].to_bits());
    }
}
