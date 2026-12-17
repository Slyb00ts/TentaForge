// =============================================================================
// File: small.rs
// Description: The four short programs of the Qwen blocks: the elementwise pass whose operation and source strides are arguments, the rotary over the leading dimensions of a head, the causal convolution that walks a whole chunk with its window in registers, and the batched append of a chunk's keys and values into the block cache.
// Example: kernel-forge elementwise backends/amd/asm/elementwise_gfx1201_v1.s
// =============================================================================

use super::attention_decode::Values;
use crate::asm::{INVERSE_TURN, LN2, LOG2E, Source};

/// Threads of the causal convolution's workgroup, which is one head's channels: the length
/// normalization that follows it sums exactly this many, so the two are one pass.
const THREADS: usize = 128;

/// `out = f(a, b, c)` over a vector, where every source is addressed as workgroup times its own
/// stride plus the thread. A flat pass is the case where every stride equals the width.
/// Where the elementwise pass reads the byte offset of a compressed exchange's scales, for its
/// operation 8 (TF-P02-095 S19, the lossy decode mode).
pub const ELEMENTWISE_EXCHANGE_ARGUMENT: usize = 0x40;
/// **How an addition's operands are read** (TF-P02-104, the BF16 exchange of every group size): for
/// operations 4 and 7 the word at [`ELEMENTWISE_EXCHANGE_ARGUMENT`] holds `a`'s form in bits 0-1 and
/// `b`'s in bits 2-3 ([`OPERAND_B_SHIFT`]): zero an `f32` value as it stands, [`OPERAND_ROUNDED`] an
/// `f32` value rounded to BF16 (`exchange_bf16::round`, a card's own partial), [`OPERAND_STORED`] a
/// BF16 value two bytes at the element's index (a partial another card sent, or this card's own
/// packed one). Every addition is then the `f32` addition of the values so read, in the operation's
/// order; a zero word is the plain `f32` addition, whose instructions are unchanged.
pub const OPERAND_ROUNDED: u32 = 1;
pub const OPERAND_STORED: u32 = 2;
pub const OPERAND_B_SHIFT: u32 = 2;

/// **Where the elementwise pass reads the other card's buffer of the half form** (the pair decode series of
/// 2026-12-17): zero none, else the half form is stored there too, at the same place as in this card's (`0x48`), so a
/// pair's gather needs no copy of it. [`SIGMOID_GATE_PEER_ARGUMENT`]'s place.
pub const ELEMENTWISE_PEER_ARGUMENT: usize = 0x50;

pub fn elementwise() -> String {
    let mut out = Source::new(
        "elementwise_gfx1201_v1.s",
        "Project-owned gfx1201 elementwise pass with the operation and every source stride as arguments: gate by a sigmoid, gate by a SiLU, form the recurrence decay from a softplus, or add. The transcendentals are the base-two ones the hardware has, converted by the two constants they need, and the softplus is clamped where its exponent would overflow.",
    );
    // s[4:5] out, s[6:7] a, s[8:9] b, s10 count, s11 operation, s[12:13] c,
    // s16 width, s17 output stride, s18 stride of a, s19 stride of b, s20 stride of c
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line("s_load_dwordx4 s[16:19], s[0:1], 0x28");
    out.line("s_load_dword s20, s[0:1], 0x38");
    out.comment(
        "the half-precision form the next product reads, when the caller wants this pass to",
    );
    out.comment(
        "write it: a conversion is a pass over the row this one already holds, and a dispatch",
    );
    out.comment("of its own for it costs an ordered packet");
    out.line("s_load_dwordx2 s[24:25], s[0:1], 0x48");
    out.comment("s[30:31]: the other card's buffer of the half form (zero none), which the half is stored into too");
    out.line(&format!(
        "s_load_dwordx2 s[30:31], s[0:1], {ELEMENTWISE_PEER_ARGUMENT:#x}"
    ));
    out.comment("s26: the byte offset of a compressed exchange's scales (operation 8, S19)");
    out.line(&format!(
        "s_load_dword s26, s[0:1], {ELEMENTWISE_EXCHANGE_ARGUMENT:#x}"
    ));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_mov_b32 s21, ttmp9");
    out.line("v_cmp_lt_u32 vcc_lo, v0, s16");
    out.line("s_and_saveexec_b32 s14, vcc_lo");
    out.line("s_cbranch_execz .Ldone");
    out.line("s_mul_i32 s15, s21, s16");
    out.line("v_add_u32 v1, s15, v0");
    out.line("v_cmp_lt_u32 vcc_lo, v1, s10");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("s_cbranch_execz .Ldone");
    for (register, stride) in [(2, "s17"), (3, "s18"), (4, "s19"), (5, "s20")] {
        out.line(&format!("s_mul_i32 s22, s21, {stride}"));
        out.line(&format!("v_add_u32 v{register}, s22, v0"));
        out.line(&format!("v_lshlrev_b32 v{register}, 2, v{register}"));
    }
    out.comment("operation 10 packs a BF16 exchange's partial (TF-P02-104), and an addition whose");
    out.comment("operands name their forms (s26, OPERAND_*) reads them in those forms: own loads");
    out.line("s_cmp_eq_u32 s11, 10");
    out.line("s_cbranch_scc1 .Lpackbf16");
    out.line("s_cmp_eq_u32 s26, 0");
    out.line("s_cbranch_scc1 .Lloads");
    out.line("s_cmp_eq_u32 s11, 4");
    out.line("s_cbranch_scc1 .Loperands");
    out.line("s_cmp_eq_u32 s11, 7");
    out.line("s_cbranch_scc1 .Loperands");
    out.label(".Lloads");
    out.line("global_load_dword v6, v3, s[6:7]");
    out.line("global_load_dword v7, v4, s[8:9]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_cmp_eq_u32 s11, 5");
    out.line("s_cbranch_scc1 .Lscale");
    out.line("s_cmp_eq_u32 s11, 6");
    out.line("s_cbranch_scc1 .Laddscale");
    out.line("s_cmp_eq_u32 s11, 4");
    out.line("s_cbranch_scc1 .Ladd");
    out.line("s_cmp_eq_u32 s11, 7");
    out.line("s_cbranch_scc1 .Ladd3");
    out.line("s_cmp_eq_u32 s11, 8");
    out.line("s_cbranch_scc1 .Ladd3compressed");
    out.line("s_cmp_eq_u32 s11, 9");
    out.line("s_cbranch_scc1 .Ldecode");
    out.line("s_cmp_eq_u32 s11, 2");
    out.line("s_cbranch_scc1 .Ldecay");
    out.comment("sigmoid of the second source, then a product");
    out.line(&format!("v_mul_f32 v8, {LOG2E}, v7"));
    out.line("v_xor_b32 v8, 0x80000000, v8");
    out.line("v_exp_f32 v8, v8");
    out.line("s_nop 1");
    out.line("v_add_f32 v8, 1.0, v8");
    out.line("v_rcp_f32 v8, v8");
    out.line("s_nop 1");
    out.line("s_cmp_eq_u32 s11, 1");
    out.line("s_cbranch_scc0 .Lstore_gate");
    out.line("v_mul_f32 v8, v7, v8");
    out.label(".Lstore_gate");
    out.line("v_mul_f32 v6, v6, v8");
    out.line("s_branch .Lstore");
    out.comment("the recurrence decay: a softplus of a sum, scaled");
    out.label(".Ldecay");
    out.line("v_add_f32 v9, v6, v7");
    out.line(&format!("v_mul_f32 v8, {LOG2E}, v9"));
    out.line("v_exp_f32 v8, v8");
    out.line("s_nop 1");
    out.line("v_add_f32 v8, 1.0, v8");
    out.line("v_log_f32 v8, v8");
    out.line("s_nop 1");
    out.line(&format!("v_mul_f32 v8, {LN2}, v8"));
    out.comment("past twenty the exponent overflows and the function is its own argument");
    out.line("v_cmp_gt_f32 vcc_lo, v9, 0x41a00000");
    out.line("v_cndmask_b32 v8, v8, v9, vcc_lo");
    out.line("global_load_dword v10, v5, s[12:13]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_mul_f32 v6, v8, v10");
    out.line("s_branch .Lstore");
    out.label(".Ladd");
    out.line("v_add_f32 v6, v6, v7");
    out.line("s_branch .Lstore");
    out.comment(
        "the third source added to the sum of the first two, in that order: the two cards of a",
    );
    out.comment(
        "tensor-parallel pass sum their partials the same way round and then add the residual",
    );
    out.label(".Ladd3");
    out.line("v_add_f32 v6, v6, v7");
    out.line("global_load_dword v10, v5, s[12:13]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_add_f32 v6, v10, v6");
    out.line("s_branch .Lstore");
    out.comment(
        "the same over a compressed exchange (S19): the two partials are E4M3 codes at the",
    );
    out.comment("element's index under one scale a sixteen at s26 + index / 16 * 4");
    out.label(".Ladd3compressed");
    for (address, base, code, scale) in [(3, "s[6:7]", 9, 13), (4, "s[8:9]", 11, 14)] {
        out.line(&format!("v_lshrrev_b32 v8, 2, v{address}"));
        out.line(&format!("global_load_ubyte v{code}, v8, {base}"));
        out.line(&format!("v_lshrrev_b32 v12, 6, v{address}"));
        out.line("v_lshlrev_b32 v12, 2, v12");
        out.line("v_add_u32 v12, s26, v12");
        out.line(&format!("global_load_dword v{scale}, v12, {base}"));
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_cvt_pk_f32_fp8_e64 v[7:8], v9");
    out.line("v_mul_f32 v6, v13, v7");
    out.line("v_cvt_pk_f32_fp8_e64 v[7:8], v11");
    out.line("v_mul_f32 v7, v14, v7");
    out.line("s_branch .Ladd3");
    out.comment(
        "operation 9 decodes the first source's compressed exchange alone (ADR-0049 S24-9): its",
    );
    out.comment(
        "E4M3 code at the element's index times its sixteen's scale at s26 + index / 16 * 4, the",
    );
    out.comment("value operation 8 adds, so a group past a pair sums the rank tree over it");
    out.label(".Ldecode");
    out.line("v_lshrrev_b32 v8, 2, v3");
    out.line("global_load_ubyte v9, v8, s[6:7]");
    out.line("v_lshrrev_b32 v12, 6, v3");
    out.line("v_lshlrev_b32 v12, 2, v12");
    out.line("v_add_u32 v12, s26, v12");
    out.line("global_load_dword v13, v12, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_cvt_pk_f32_fp8_e64 v[7:8], v9");
    out.line("v_mul_f32 v6, v13, v7");
    out.line("s_branch .Lstore");
    out.comment("the BF16 exchange (TF-P02-104): each operand of an addition in its own form,");
    out.comment("an f32 value, a card's own f32 partial rounded to BF16, or a stored BF16 value");
    out.label(".Loperands");
    out.comment("both loads in flight before one wait: s27 is a's form, s28 b's");
    let operands = [
        ("a", 0, 3, "s[6:7]", 6, "s27", 8),
        ("b", OPERAND_B_SHIFT, 4, "s[8:9]", 7, "s28", 10),
    ];
    for (name, shift, address, base, value, form, half) in operands {
        out.line(&format!("s_bfe_u32 {form}, s26, {:#x}", (2 << 16) | shift));
        out.line(&format!("s_cmp_eq_u32 {form}, {OPERAND_STORED}"));
        out.line(&format!("s_cbranch_scc1 .Lstored_{name}"));
        out.line(&format!("global_load_dword v{value}, v{address}, {base}"));
        out.line(&format!("s_branch .Lissued_{name}"));
        out.label(&format!(".Lstored_{name}"));
        out.line(&format!("v_lshrrev_b32 v{half}, 1, v{address}"));
        out.line(&format!("global_load_u16 v{value}, v{half}, {base}"));
        out.label(&format!(".Lissued_{name}"));
    }
    out.line("s_waitcnt vmcnt(0)");
    for (name, _, _, _, value, form, _) in operands {
        out.line(&format!("s_cmp_eq_u32 {form}, {OPERAND_STORED}"));
        out.line(&format!("s_cbranch_scc1 .Lwiden_{name}"));
        out.line(&format!("s_cmp_eq_u32 {form}, {OPERAND_ROUNDED}"));
        out.line(&format!("s_cbranch_scc0 .Lread_{name}"));
        super::exchange_bf16::round_in_place(&mut out, value, 9);
        out.line(&format!("s_branch .Lread_{name}"));
        out.label(&format!(".Lwiden_{name}"));
        out.line(&format!("v_lshlrev_b32 v{value}, 16, v{value}"));
        out.label(&format!(".Lread_{name}"));
    }
    out.line("s_cmp_eq_u32 s11, 4");
    out.line("s_cbranch_scc1 .Ladd");
    out.line("s_branch .Ladd3");
    out.comment(
        "operation 10: bf16(a) packed into the output, two bytes a value, for a partial no",
    );
    out.comment("product mirrors (the copy road, and every leaf of a group past a pair)");
    out.label(".Lpackbf16");
    out.line("global_load_dword v6, v3, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    super::exchange_bf16::round(&mut out, 6, 9);
    out.line("v_lshrrev_b32 v9, 16, v9");
    out.line("v_lshrrev_b32 v8, 1, v2");
    out.line("global_store_short v8, v9, s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_branch .Ldone");
    out.label(".Laddscale");
    out.line("v_add_f32 v6, v6, v7");
    out.label(".Lscale");
    out.line("v_mov_b32 v9, 0");
    out.line("global_load_dword v10, v9, s[12:13]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_mul_f32 v6, v6, v10");
    out.label(".Lstore");
    out.line("global_store_dword v2, v6, s[4:5]");
    out.comment(
        "The flat half-precision form holds each group of eight in the order a single mask",
    );
    out.comment("over a packed word produces, which is an involution on the group, so a thread");
    out.comment("finds its own slot with three bit operations.");
    out.line("s_cmp_eq_u64 s[24:25], 0");
    out.line("s_cbranch_scc1 .Lnohalf");
    out.line("v_cvt_f16_f32 v11, v6");
    out.line("v_and_b32 v12, 7, v1");
    out.line("v_and_b32 v13, 1, v12");
    out.line("v_lshlrev_b32 v13, 1, v13");
    out.line("v_bfe_u32 v14, v12, 1, 1");
    out.line("v_and_b32 v15, -4, v1");
    out.line("v_or3_b32 v15, v15, v13, v14");
    out.line("v_lshlrev_b32 v15, 1, v15");
    out.line("global_store_short v15, v11, s[24:25]");
    out.line("s_cmp_eq_u64 s[30:31], 0");
    out.line("s_cbranch_scc1 .Lnohalf");
    out.line("global_store_short v15, v11, s[30:31]");
    out.label(".Lnohalf");
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Ldone");
    out.line("s_mov_b32 exec_lo, s14");
    out.line("s_endpgm");
    out.finish()
}

/// Where [`sigmoid_gate_half_mx`] reads the other card's buffer of the half form: the first eight
/// bytes past the elementwise pass's arguments. `SIGMOID_GATE_PEER_ARGUMENT` on the host side.
pub const SIGMOID_GATE_PEER_ARGUMENT: usize = 80;
/// Where [`sigmoid_gate_half_mx`] reads the tile it stores a batched step's rows into (TF-P02-104,
/// dispatch lever E on the batched step): the bytes of one group of sixteen tokens of the tile (zero:
/// the flat form of one token), and beside it the heads a token holds. `SIGMOID_GATE_TILE_ARGUMENT`
/// on the host side.
pub const SIGMOID_GATE_TILE_ARGUMENT: usize = 88;
/// Where [`sigmoid_gate_half_mx`] reads how far a token's flat row of the gather reaches past this
/// card's columns (TF-P02-104, the flat rows of a batched step of up to eight rows): the columns of
/// the other cards' heads, zero for one token's row. Token `t` of the flat form stores at its own
/// row, `t` times the whole row, so the flat form of several rows is the single token's row by row.
/// `SIGMOID_GATE_ROW_ARGUMENT` on the host side.
pub const SIGMOID_GATE_ROW_ARGUMENT: usize = 96;

/// **The attention's output gate of one token with the MXFP4 activation quantization of its half
/// form folded in, stored on both cards of a pair** (TF-P02-104, dispatch lever E): [`elementwise`]'s
/// arguments, grid and instructions for operation 0 (`a · sigmoid(b)`, the single-precision row
/// written in place), then what `mx_quantize::write` does to the half form [`elementwise`] writes:
/// each value narrowed by the half form's own instruction and widened back exactly, the block's
/// largest magnitude met across the wave (a workgroup is one head of 256 and a wave holds one whole
/// aligned block of thirty-two: `row_xmask` 1, 2, 4 and 8, then the other row of sixteen, a maximum,
/// so the order does not matter), each value rounded by `mx_quantize`'s instructions and narrowed by
/// its `v_cvt_pk_rtz_f16_f32`. The half lands in the flat form's slot of this card's buffer (`0x48`)
/// and of the other card's ([`SIGMOID_GATE_PEER_ARGUMENT`]), so the copy into the other card's
/// buffer and the quantization of the gathered row after the exchange both go. The caller's width
/// is a multiple of thirty-two and its count a multiple of the width, so a wave is whole.
///
/// **A batched step's rows store into the tile** ([`SIGMOID_GATE_TILE_ARGUMENT`] names a group's
/// bytes): the same grid, a workgroup a head of a token, and the same instructions on every value,
/// only the half's address the tile's — column `c` of token `t` at `(t / 16) · group + (c / 16) ·
/// 512 + 16 · (t mod 16) + 256 · ((c / 8) mod 2)` and the flat form's slot of `c mod 8` within the
/// eight — where `PrefillHalfMx` stores the half it forms from the same single-precision value, so
/// the gate and both cards' conversions with their quantization go.
pub fn sigmoid_gate_half_mx() -> String {
    let mut out = Source::new(
        "sigmoid_gate_half_mx_gfx1201_v1.s",
        "Project-owned gfx1201 attention output gate, a * sigmoid(b) as the elementwise pass forms it, with the dynamic MXFP4 activation quantize-dequantize of its half form folded in (Quark's even E8M0 scale and round-half-to-even E2M1 elements over a block of thirty-two held by one wave), the half form stored into this card's and the other card's gather buffer: one token's flat row, or a batched step's tile.",
    );
    // s[4:5] out, s[6:7] a, s[8:9] b, s10 count, s11 operation (0), s16 width, s17 output stride,
    // s18 stride of a, s19 stride of b, s[24:25] this card's half form, s[26:27] the other card's,
    // s32 the tile's group bytes (zero: the flat form), s33 the heads a token holds
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[16:19], s[0:1], 0x28");
    out.line("s_load_dwordx2 s[24:25], s[0:1], 0x48");
    out.line(&format!(
        "s_load_dwordx2 s[26:27], s[0:1], {SIGMOID_GATE_PEER_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dwordx2 s[32:33], s[0:1], {SIGMOID_GATE_TILE_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dword s38, s[0:1], {SIGMOID_GATE_ROW_ARGUMENT:#x}"
    ));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_mov_b32 s21, ttmp9");
    out.line("v_cmp_lt_u32 vcc_lo, v0, s16");
    out.line("s_and_saveexec_b32 s14, vcc_lo");
    out.line("s_cbranch_execz .Ldone");
    out.line("s_mul_i32 s15, s21, s16");
    out.line("v_add_u32 v1, s15, v0");
    out.line("v_cmp_lt_u32 vcc_lo, v1, s10");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("s_cbranch_execz .Ldone");
    for (register, stride) in [(2, "s17"), (3, "s18"), (4, "s19")] {
        out.line(&format!("s_mul_i32 s22, s21, {stride}"));
        out.line(&format!("v_add_u32 v{register}, s22, v0"));
        out.line(&format!("v_lshlrev_b32 v{register}, 2, v{register}"));
    }
    out.line("global_load_dword v6, v3, s[6:7]");
    out.line("global_load_dword v7, v4, s[8:9]");
    out.line("s_waitcnt vmcnt(0)");
    out.comment(
        "sigmoid of the second source, then a product (the elementwise pass's operation 0)",
    );
    out.line(&format!("v_mul_f32 v8, {LOG2E}, v7"));
    out.line("v_xor_b32 v8, 0x80000000, v8");
    out.line("v_exp_f32 v8, v8");
    out.line("s_nop 1");
    out.line("v_add_f32 v8, 1.0, v8");
    out.line("v_rcp_f32 v8, v8");
    out.line("s_nop 1");
    out.line("v_mul_f32 v6, v6, v8");
    out.line("global_store_dword v2, v6, s[4:5]");
    out.comment("the half form's narrowing, and the half widened back, exactly");
    out.line("v_cvt_f16_f32 v11, v6");
    out.line("v_cvt_f32_f16 v16, v11");
    out.comment("amax over the block: this lane's value, then the wave's thirty-two");
    out.line("v_mov_b32 v60, 0");
    out.line("v_maximum_f32 v60, |v16|, v60");
    for mask in [1, 2, 4, 8] {
        out.line(&format!(
            "v_maximum_f32 v60, v60, v60 row_xmask:{mask} row_mask:0xf bank_mask:0xf"
        ));
    }
    out.line("s_mov_b32 s28, 0x76543210");
    out.line("s_mov_b32 s29, 0xfedcba98");
    out.line("v_permlanex16_b32 v61, v60, s28, s29");
    out.line("v_maximum_f32 v60, v60, v61");
    out.comment("mx_quantize's scale and its three roundings, on this lane's value");
    out.line("v_add_u32 v60, 0x200000, v60");
    out.line("v_bfe_u32 v60, v60, 23, 8");
    out.line("v_subrev_nc_u32 v60, 129, v60");
    out.line("v_max_i32 v60, 0xffffff81, v60");
    out.line("v_add_u32 v61, 127, v60");
    out.line("v_lshlrev_b32 v61, 23, v61");
    out.line("v_sub_nc_u32 v62, 127, v60");
    out.line("v_lshlrev_b32 v62, 23, v62");
    out.line("s_mov_b32 s23, 0x80000000");
    out.line("v_mul_f32 v63, v62, |v16|");
    out.line("v_add_f32 v64, v63, v63");
    out.line("v_rndne_f32 v64, v64");
    out.line("v_mul_f32 v64, 0.5, v64");
    out.line("v_rndne_f32 v65, v63");
    out.line("v_mul_f32 v66, 0.5, v63");
    out.line("v_rndne_f32 v66, v66");
    out.line("v_add_f32 v66, v66, v66");
    out.line("v_minimum_f32 v66, 0x40c00000, v66");
    out.line("v_cmp_gt_f32 vcc_lo, 4.0, v63");
    out.line("v_cndmask_b32 v66, v66, v65, vcc_lo");
    out.line("v_cmp_gt_f32 vcc_lo, 2.0, v63");
    out.line("v_cndmask_b32 v66, v66, v64, vcc_lo");
    out.line("v_mul_f32 v66, v61, v66");
    out.line("v_and_b32 v67, s23, v16");
    out.line("v_cmp_neq_f32 vcc_lo, 0, v66");
    out.line("v_cndmask_b32 v67, 0, v67, vcc_lo");
    out.line("v_or_b32 v16, v66, v67");
    out.comment("narrowed as mx_quantize narrows it; the low half is this value");
    out.line("v_cvt_pk_rtz_f16_f32 v11, v16, v16");
    out.line("s_cmp_eq_u32 s32, 0");
    out.line("s_cbranch_scc1 .Lflat");
    out.comment("the tile's slot: the token s34 and the column v20 of this card's heads");
    out.divide("s21", "s33", 20, 21, 22);
    out.line("v_readfirstlane_b32 s34, v20");
    out.line("v_readfirstlane_b32 s35, v21");
    out.line("s_mul_i32 s35, s35, s16");
    out.line("v_add_u32 v20, s35, v0");
    out.comment("the token's group and its lane: (t / 16) group + 16 (t mod 16)");
    out.line("s_lshr_b32 s36, s34, 4");
    out.line("s_mul_i32 s36, s36, s32");
    out.line("s_and_b32 s37, s34, 15");
    out.line("s_lshl_b32 s37, s37, 4");
    out.line("s_add_u32 s36, s36, s37");
    out.comment(
        "the column's sixteen (512 bytes each), its half of them (256) and its slot of eight",
    );
    out.line("v_lshrrev_b32 v21, 4, v20");
    out.line("v_lshlrev_b32 v21, 9, v21");
    out.line("v_bfe_u32 v22, v20, 3, 1");
    out.line("v_lshlrev_b32 v22, 8, v22");
    out.line("v_add_u32 v21, v21, v22");
    out.line("v_add_u32 v21, s36, v21");
    out.line("v_and_b32 v12, 7, v20");
    out.line("v_and_b32 v13, 1, v12");
    out.line("v_lshlrev_b32 v13, 1, v13");
    out.line("v_bfe_u32 v14, v12, 1, 1");
    out.line("v_and_b32 v15, 4, v12");
    out.line("v_or3_b32 v15, v15, v13, v14");
    out.line("v_lshlrev_b32 v15, 1, v15");
    out.line("v_add_u32 v15, v21, v15");
    out.line("s_branch .Laddressed");
    out.label(".Lflat");
    out.comment("flat rows (s38 nonzero): token t = workgroup / heads stores at its own row, the");
    out.comment("columns past this card's heads (s38) stepped over once a token before it");
    out.line("s_cmp_eq_u32 s38, 0");
    out.line("s_cbranch_scc1 .Lflatone");
    out.divide("s21", "s33", 20, 21, 22);
    out.line("v_readfirstlane_b32 s34, v20");
    out.line("s_mul_i32 s34, s34, s38");
    out.line("v_add_u32 v1, s34, v1");
    out.label(".Lflatone");
    out.comment("the flat half form's slot, as the elementwise pass finds it");
    out.line("v_and_b32 v12, 7, v1");
    out.line("v_and_b32 v13, 1, v12");
    out.line("v_lshlrev_b32 v13, 1, v13");
    out.line("v_bfe_u32 v14, v12, 1, 1");
    out.line("v_and_b32 v15, -4, v1");
    out.line("v_or3_b32 v15, v15, v13, v14");
    out.line("v_lshlrev_b32 v15, 1, v15");
    out.label(".Laddressed");
    out.line("global_store_short v15, v11, s[24:25]");
    out.line("global_store_short v15, v11, s[26:27]");
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Ldone");
    out.line("s_mov_b32 exec_lo, s14");
    out.line("s_endpgm");
    out.finish()
}

/// Head width of [`head_norm_rotary_fp8`]: a gated attention head.
pub const HEAD_PREPARATION_WIDTH: u32 = 256;
/// Rotated width of [`head_norm_rotary_fp8`]: the leading quarter of the head.
pub const HEAD_PREPARATION_ROTATED: u32 = 64;
/// The cache row [`head_norm_rotary_fp8`]'s append writes: two key heads, one card's of a pair
/// (`attention_fp8::write_append(512)`'s).
pub const HEAD_PREPARATION_CACHE_ROW: u32 = 512;
/// Where [`head_norm_rotary_fp8`] reads its row fold (TF-P02-104, dispatch lever D on the batched
/// step): the first sixteen bytes past its arguments. `HEAD_PREPARATION_FOLD_ARGUMENT` on the host.
pub const HEAD_PREPARATION_FOLD_ARGUMENT: u32 = 96;

/// **A gated attention head's preparation in one program a head row** (TF-P02-104, dispatch lever
/// D): the weighted root-mean-square norm of a head of 256 (`norm_row::write_rows`' arithmetic for
/// a row of two waves: four columns a thread, the same fused squares, wave sums and the two waves'
/// sums added from zero, the same scale and weight), the neox rotary of its leading 64 elements
/// (`rotary_partial`'s angle from the base, turn, sine, cosine, products and difference or sum, a
/// pair's partner eight lanes along, so element `i` and `i + 32` meet by `row_ror:8`), and — when
/// the key cache is named — the FP8 E4M3 append of the head and of its value row
/// (`attention_fp8::write_append(512)`'s scale `max|x| / 448` from the head's largest magnitude, its
/// floor, reciprocal, clamp and codes, at its addresses). One workgroup of two waves a head row; the
/// row's token is the row over the heads, its key head the remainder. Every value written — the
/// single-precision head, the codes and the two scales — is the one the norm, the rotary and the
/// append write in turn.
///
/// **A batched step's rows run it through the row fold** ([`HEAD_PREPARATION_FOLD_ARGUMENT`]), as
/// the rotary and the append it replaces there do: one entry a row whose slot 0 moves the output,
/// slot 1 the value source, slot 2 the seat's block-table row, slot 3 the cache position, slot 4 the
/// rotary position and slot 5 the source — the append's entry, which carries all six for a key head,
/// and the query rotary's, which carries the output, the rotary position and the projection's row
/// for a query head (its slots 1 to 3 move registers a query head, naming no keys, never reads). A
/// dispatch that names no rows is the unfolded one.
pub fn head_norm_rotary_fp8() -> String {
    use super::BLOCK_POSITIONS;
    let row = HEAD_PREPARATION_CACHE_ROW;
    let head = HEAD_PREPARATION_WIDTH;
    let block_bytes = super::attention_fp8::block_bytes(row);
    let mut out = Source::new(
        "head_norm_rotary_fp8_gfx1201_v1.s",
        "Project-owned gfx1201 preparation of a gated attention head of 256 in one pass: the weighted root-mean-square norm, the neox rotary of the leading 64 elements and, for a key head, the FP8 E4M3 append of the head and its value row under one scale a position and key head, each step the separate norm's, rotary's and append's arithmetic in their order.",
    );
    out.comment("s[4:5] out, s[6:7] source, s[8:9] weights, s10 heads, s11 rotary first position,");
    out.comment("s12 epsilon, s13 inverse width, s14 frequency base, s15 inverse rotated width,");
    out.comment("s16 source stride, s17 cache first position, s[18:19] keys (zero: no append),");
    out.comment("s[20:21] values, s[22:23] value source, s[24:25] the seat's block-table row");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx8 s[12:19], s[0:1], 0x20");
    out.line("s_load_dwordx8 s[20:27], s[0:1], 0x40");
    out.row_fold_load(HEAD_PREPARATION_FOLD_ARGUMENT);
    out.line("s_waitcnt lgkmcnt(0)");
    out.row_fold(30, &[(0, 4), (5, 6), (1, 22), (2, 24)], &[(3, 17), (4, 11)]);
    out.line(&format!("s_lshl_b32 s31, s30, {}", head.trailing_zeros()));
    out.line("s_mul_i32 s32, s30, s16");
    out.line("s_cmp_eq_u32 s16, 0");
    out.line("s_cselect_b32 s32, s31, s32");
    out.comment("the thread's four columns of the head, as the norm numbers them");
    out.line("v_lshrrev_b32 v7, 5, v0");
    out.line("v_and_b32 v8, 31, v0");
    out.line("v_lshlrev_b32 v1, 2, v0");
    out.line("v_mov_b32 v2, 0");
    out.line("v_add_u32 v4, s32, v1");
    out.line("v_lshlrev_b32 v4, 2, v4");
    out.line("global_load_dwordx4 v[16:19], v4, s[6:7]");
    out.line("v_lshlrev_b32 v15, 2, v1");
    out.line("global_load_dwordx4 v[20:23], v15, s[8:9]");
    out.line("s_waitcnt vmcnt(0)");
    for index in 0..4 {
        out.line(&format!("v_fmac_f32 v2, v{0}, v{0}", 16 + index));
    }
    out.comment("across the wave, as the norm does");
    for shift in [1, 2, 4, 8] {
        out.line(&format!(
            "v_add_f32 v2, v2, v2 row_shr:{shift} bound_ctrl:0"
        ));
    }
    out.line("v_readlane_b32 s33, v2, 15");
    out.line("v_mov_b32 v6, s33");
    out.line("v_add_f32 v2, v2, v6");
    out.line("v_readlane_b32 s33, v2, 31");
    out.line("v_lshlrev_b32 v9, 2, v7");
    out.line("v_mov_b32 v10, s33");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v8");
    out.line("s_and_saveexec_b32 s34, vcc_lo");
    out.line("ds_store_b32 v9, v10");
    out.line("s_mov_b32 exec_lo, s34");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.comment("the two waves' sums, in order, from zero");
    out.line("v_mov_b32 v11, 0");
    out.line("v_mov_b32 v12, 0");
    out.line("ds_load_b32 v13, v11");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_add_f32 v12, v12, v13");
    out.line("ds_load_b32 v13, v11 offset:4");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_add_f32 v12, v12, v13");
    out.line("v_mul_f32 v12, s13, v12");
    out.line("v_add_f32 v12, s12, v12");
    out.line("v_sqrt_f32 v12, v12");
    out.line("v_rcp_f32 v14, v12");
    for index in 0..4 {
        out.line(&format!("v_mul_f32 v{0}, v14, v{0}", 16 + index));
        out.line(&format!(
            "v_mul_f32 v{0}, v{1}, v{0}",
            16 + index,
            20 + index
        ));
    }
    out.comment("the row's token and key head, and the token's rotary position");
    out.divide("s30", "s10", 3, 25, 26);
    out.line("v_readfirstlane_b32 s36, v3");
    out.line("v_readfirstlane_b32 s35, v25");
    out.line("v_add_u32 v3, s11, v3");
    out.line("v_cvt_f32_u32 v28, v3");
    out.comment(
        "the rotary: elements 0..63 are lanes 0..15 of the first wave, i beside i + 32 eight",
    );
    out.comment(
        "lanes along; a low lane forms x_i cos - x_(i+32) sin, a high lane x_i sin + x_(i+32) cos",
    );
    out.line(&format!(
        "v_cmp_gt_u32 vcc_lo, {}, v0",
        HEAD_PREPARATION_ROTATED / 4
    ));
    out.line("s_and_saveexec_b32 s34, vcc_lo");
    out.line("s_cbranch_execz .Lturned");
    out.line("v_and_b32 v29, 7, v8");
    out.line("v_lshlrev_b32 v29, 2, v29");
    out.line("v_mov_b32 v31, s14");
    out.line("v_log_f32 v31, v31");
    out.line("s_nop 1");
    for slot in 0..4u32 {
        let x = 16 + slot;
        out.comment(&format!("slot {slot}: pair index 4 (lane mod 8) + {slot}"));
        out.line(&format!("v_add_u32 v30, {slot}, v29"));
        out.line("v_cvt_f32_u32 v30, v30");
        out.line("v_add_f32 v30, v30, v30");
        out.line("v_mul_f32 v30, s15, v30");
        out.line("v_mul_f32 v32, v30, v31");
        out.line("v_xor_b32 v32, 0x80000000, v32");
        out.line("v_exp_f32 v32, v32");
        out.line("s_nop 1");
        out.line("v_mul_f32 v33, v28, v32");
        out.line(&format!("v_mul_f32 v33, {INVERSE_TURN}, v33"));
        out.line("v_fract_f32 v34, v33");
        out.line("v_sin_f32 v35, v34");
        out.line("v_cos_f32 v36, v34");
        out.line("s_nop 1");
        out.line(&format!(
            "v_mov_b32_dpp v37, v{x} row_ror:8 row_mask:0xf bank_mask:0xf"
        ));
        out.line("s_nop 1");
        out.line(&format!("v_mul_f32 v38, v{x}, v36"));
        out.line("v_mul_f32 v39, v37, v35");
        out.line("v_sub_f32 v40, v38, v39");
        out.line("v_add_f32 v41, v39, v38");
        out.line("v_cmp_gt_u32 vcc_lo, 8, v8");
        out.line(&format!("v_cndmask_b32 v{x}, v41, v40, vcc_lo"));
    }
    out.label(".Lturned");
    out.line("s_mov_b32 exec_lo, s34");
    out.line("v_add_u32 v24, s31, v1");
    out.line("v_lshlrev_b32 v24, 2, v24");
    out.line("global_store_dwordx4 v24, v[16:19], s[4:5]");
    out.line("s_cmp_eq_u64 s[18:19], 0");
    out.line("s_cbranch_scc1 .Ldone");
    out.comment("the append: the value row beside the key head, and the position's block");
    out.line("global_load_dwordx4 v[44:47], v24, s[22:23]");
    out.line("s_add_u32 s37, s17, s36");
    out.line(&format!(
        "s_lshr_b32 s38, s37, {}",
        BLOCK_POSITIONS.trailing_zeros()
    ));
    out.line("s_lshl_b32 s38, s38, 2");
    out.line("s_load_dword s39, s[24:25], s38");
    out.line(&format!("s_and_b32 s40, s37, {}", BLOCK_POSITIONS - 1));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line(&format!("s_mul_i32 s39, s39, {block_bytes}"));
    out.line("s_mov_b32 s28, 0x76543210");
    out.line("s_mov_b32 s29, 0xfedcba98");
    out.line(&format!("s_mov_b32 s41, {}", hex(E4M3_LIMIT)));
    out.line(&format!("s_mov_b32 s42, {}", hex(-E4M3_LIMIT)));
    out.line("s_waitcnt vmcnt(0)");
    for (first, amax, slot) in [(16u32, 48u32, 8u32), (44, 50, 16)] {
        // **The cache's codes stay numbers** (ADR-0063 amendment of 2026-11-08): this maximum, the
        // scale's floor and the clamp keep the `_num_` forms, so a NaN key or value is cached as a
        // saturated code, never a NaN code. The cache is read by other rows, by later positions
        // and, under the attention's masks, by rows that weight a position zero (`0 * NaN` is NaN):
        // a NaN code written by one row — a pass's padding row, or a seat whose state broke — would
        // reach rows that never held one. The row that holds the NaN still answers no token: its
        // own query and its activations carry the NaN to its head.
        out.comment("the head's largest magnitude: the thread's four, the wave, then both waves");
        out.line(&format!("v_mov_b32 v{amax}, 0"));
        for index in 0..4 {
            out.line(&format!(
                "v_max_num_f32 v{amax}, |v{}|, v{amax}",
                first + index
            ));
        }
        for mask in [1, 2, 4, 8] {
            out.line(&format!(
                "v_max_num_f32_dpp v{amax}, v{amax}, v{amax} row_xmask:{mask} row_mask:0xf bank_mask:0xf"
            ));
        }
        out.line(&format!("v_permlanex16_b32 v49, v{amax}, s28, s29"));
        out.line(&format!("v_max_num_f32 v{amax}, v49, v{amax}"));
        out.line("v_cmp_eq_u32 vcc_lo, 0, v8");
        out.line("s_and_saveexec_b32 s34, vcc_lo");
        out.line(&format!("ds_store_b32 v9, v{amax} offset:{slot}"));
        out.line("s_mov_b32 exec_lo, s34");
    }
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    for (amax, slot) in [(48u32, 8u32), (50, 16)] {
        out.line(&format!("ds_load_b32 v49, v11 offset:{slot}"));
        out.line(&format!("ds_load_b32 v51, v11 offset:{}", slot + 4));
        out.line("s_waitcnt lgkmcnt(0)");
        out.line("v_max_num_f32 v49, v51, v49");
        out.line(&format!("v_max_num_f32 v{amax}, v49, v{amax}"));
    }
    for (first, scale, inverse) in [(16u32, 48u32, 52u32), (44, 50, 53)] {
        out.comment("its scale, kept from zero, and the reciprocal the codes are formed with");
        out.line(&format!("v_max_num_f32 v{scale}, 0x0da24260, v{scale}"));
        out.line(&format!(
            "v_mul_f32 v{scale}, {}, v{scale}",
            hex(1.0 / E4M3_LIMIT)
        ));
        out.line(&format!("v_rcp_f32 v{inverse}, v{scale}"));
        out.line("s_nop 1");
        for index in 0..4 {
            let x = first + index;
            out.line(&format!("v_mul_f32 v{x}, v{inverse}, v{x}"));
            out.line(&format!("v_med3_num_f32 v{x}, v{x}, s42, s41"));
        }
    }
    out.comment("the codes: keys v54, values v55, four columns a register");
    for (first, codes) in [(16u32, 54u32), (44, 55)] {
        out.line(&format!(
            "v_cvt_pk_fp8_f32 v{codes}, v{first}, v{}",
            first + 1
        ));
        out.line(&format!(
            "v_cvt_pk_fp8_f32 v{codes}, v{}, v{} op_sel:[0,0,1]",
            first + 2,
            first + 3
        ));
    }
    out.comment("keys, position-major: block + p * row + head * 256 + column");
    out.line(&format!("s_mul_i32 s43, s40, {row}"));
    out.line("s_add_u32 s43, s39, s43");
    out.line(&format!("s_mul_i32 s44, s35, {head}"));
    out.line("s_add_u32 s43, s43, s44");
    out.line("v_add_u32 v56, s43, v1");
    out.line("global_store_dword v56, v54, s[18:19]");
    out.comment("values, transposed: block + head * 4096 + column * 16 + p");
    out.line(&format!("s_mul_i32 s43, s35, {}", head * BLOCK_POSITIONS));
    out.line("s_add_u32 s43, s39, s43");
    out.line("s_add_u32 s43, s43, s40");
    out.line("v_lshlrev_b32 v57, 4, v1");
    out.line("v_add_u32 v57, s43, v57");
    out.line("v_lshrrev_b32 v58, 8, v55");
    for (register, column) in [(55u32, 0u32), (58, 1)] {
        out.line(&format!(
            "global_store_b8 v57, v{register}, s[20:21] offset:{}",
            16 * column
        ));
        out.line(&format!(
            "global_store_d16_hi_b8 v57, v{register}, s[20:21] offset:{}",
            16 * (column + 2)
        ));
    }
    out.comment("the two scales, from the first thread: block + 16 * row + head * 64 + p * 4");
    out.line(&format!("s_mul_i32 s43, s35, {}", 4 * BLOCK_POSITIONS));
    out.line(&format!("s_add_u32 s43, s43, {}", BLOCK_POSITIONS * row));
    out.line("s_lshl_b32 s44, s40, 2");
    out.line("s_add_u32 s43, s43, s44");
    out.line("s_add_u32 s43, s39, s43");
    out.line("v_mov_b32 v59, s43");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v0");
    out.line("s_and_saveexec_b32 s34, vcc_lo");
    out.line("global_store_dword v59, v48, s[18:19]");
    out.line("global_store_dword v59, v50, s[20:21]");
    out.line("s_mov_b32 exec_lo, s34");
    out.label(".Ldone");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// E4M3's largest finite value, the FP8 append's clamp.
const E4M3_LIMIT: f32 = 448.0;

fn hex(value: f32) -> String {
    format!("{:#010x}", value.to_bits())
}

/// Rotates the leading dimensions of a head, pairing element `i` with `i + rot/2`.
pub fn rotary_partial() -> String {
    rotary_partial_turning(
        Source::new(
            "rotary_partial_gfx1201_v1.s",
            "Project-owned gfx1201 rotary over the leading dimensions of a head, pairing element i with i + rot/2 as the neox ordering does, and leaving everything past the rotated width untouched. One workgroup per head row; the position comes from the row and the head count.",
        ),
        false,
    )
}

/// Bytes one row of [`rotary_imrope`]'s position table takes: `t`, `row`, `column` and a pad,
/// each a `u32`.
pub const IMROPE_POSITION_ROW_BYTES: u32 = 16;

/// **The interleaved multi-section rotary** (IMROPE, ADR-0065 slice S4a-2): [`rotary_partial`]
/// with one change, where a pair's position comes from.
///
/// [`rotary_partial`] turns every pair of a row at `first + row`. This reads, at kernel argument
/// `0x40`, a table of [`IMROPE_POSITION_ROW_BYTES`] a row of the dispatch — three absolute position
/// ids `t`, `row`, `column` — and turns pair `j` at the id of its stream: `j % 3 == 1` and
/// `j < 3 * sections[1]` the row id, `j % 3 == 2` and `j < 3 * sections[2]` the column id, and
/// every other pair (`j % 3 == 0` and `j < 3 * sections[0]`, and any pair no section covers) the
/// `t` id; the three section lengths are the `u32` arguments at `0x48`, `0x4c` and `0x50`. The
/// first position (`0x14`) is not read. Every other instruction is [`rotary_partial`]'s, so a row
/// whose three ids are one position `p` is turned exactly as [`rotary_partial`] turns the row at
/// `p`, bit for bit. The table is indexed by the dispatch's own row and the fold does not move it.
pub fn rotary_imrope() -> String {
    rotary_partial_turning(
        Source::new(
            "rotary_imrope_gfx1201_v1.s",
            "Project-owned gfx1201 interleaved multi-section rotary (IMROPE) over the leading dimensions of a head in the neox pairing: the rotary_partial program with each pair's position read from a per-row table of three position ids (t, row, column) by its section, so a row of three equal ids is turned as rotary_partial turns it.",
        ),
        true,
    )
}

/// The body [`rotary_partial`] and [`rotary_imrope`] share; `imrope` reads each pair's position
/// from the position table instead of `first + row`.
fn rotary_partial_turning(mut out: Source, imrope: bool) -> String {
    // s[4:5] values, s6 head width, s7 rotated width, s8 heads, s9 first position,
    // s12 frequency base, s13 one over the rotated width
    // the fold at 0x30: slot 0 moves the values, slot 1 the first position
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.row_fold_load(0x30);
    if imrope {
        // s[20:21] the position table, s22..s24 the sections of t, row and column
        out.line("s_load_dwordx4 s[20:23], s[0:1], 0x40");
        out.line("s_load_dword s24, s[0:1], 0x50");
    }
    out.line("s_waitcnt lgkmcnt(0)");
    out.row_fold(16, &[(0, 4)], &[(1, 9)]);
    out.line("s_lshr_b32 s17, s7, 1");
    out.line("v_cmp_lt_u32 vcc_lo, v0, s17");
    out.line("s_and_saveexec_b32 s18, vcc_lo");
    out.line("s_cbranch_execz .Ldone");
    out.comment("the row's own position, which is the token this head belongs to");
    out.divide("s16", "s8", 3, 21, 20);
    if imrope {
        out.comment("the pair's section: j % 3 names the stream, three times its length bounds it");
        out.line("v_mul_lo_u32 v12, 0xaaab, v0");
        out.line("v_lshrrev_b32 v12, 17, v12");
        out.line("v_mul_lo_u32 v13, 3, v12");
        out.line("v_sub_u32 v13, v0, v13");
        out.line("s_mul_i32 s25, s22, 3");
        out.line("s_mul_i32 s26, s23, 3");
        out.line("s_mul_i32 s27, s24, 3");
        out.line("v_mov_b32 v14, s25");
        out.line("v_cmp_eq_u32 vcc_lo, 1, v13");
        out.line("v_mov_b32 v15, s26");
        out.line("v_cndmask_b32 v14, v14, v15, vcc_lo");
        out.line("v_cmp_eq_u32 vcc_lo, 2, v13");
        out.line("v_mov_b32 v15, s27");
        out.line("v_cndmask_b32 v14, v14, v15, vcc_lo");
        out.line("v_lshlrev_b32 v15, 2, v13");
        out.comment("a pair past its section's pairs reads the t stream");
        out.line("v_cmp_lt_u32 vcc_lo, v0, v14");
        out.line("v_cndmask_b32 v15, 0, v15, vcc_lo");
        out.comment("the row's ids, then the one of this pair's stream");
        out.line(&format!(
            "v_lshlrev_b32 v14, {}, v3",
            IMROPE_POSITION_ROW_BYTES.trailing_zeros()
        ));
        out.line("v_add_u32 v14, v14, v15");
        out.line("global_load_dword v3, v14, s[20:21]");
        out.line("s_waitcnt vmcnt(0)");
    } else {
        out.line("v_add_u32 v3, s9, v3");
    }
    out.line("v_cvt_f32_u32 v4, v3");
    out.line("s_cmp_eq_u64 s[14:15], 0");
    out.line("s_cbranch_scc0 .Ltableangle");
    out.comment("the angle of this pair: position times the base raised to a negative fraction");
    out.line("v_cvt_f32_u32 v5, v0");
    out.line("v_add_f32 v5, v5, v5");
    out.line("v_mul_f32 v5, s13, v5");
    out.line("v_mov_b32 v6, s12");
    out.line("v_log_f32 v6, v6");
    out.line("s_nop 1");
    out.line("v_mul_f32 v6, v5, v6");
    out.line("v_xor_b32 v6, 0x80000000, v6");
    out.line("v_exp_f32 v6, v6");
    out.line("s_nop 1");
    out.line("v_mul_f32 v7, v4, v6");
    out.comment("the hardware's sine and cosine take turns, not radians");
    out.line(&format!("v_mul_f32 v8, {INVERSE_TURN}, v7"));
    out.line("s_branch .Langleready");
    out.label(".Ltableangle");
    out.line("v_lshlrev_b32 v5, 3, v0");
    out.line("global_load_dwordx2 v[6:7], v5, s[14:15]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_mul_f32 v8, v4, v6");
    out.line("v_xor_b32 v9, 0x80000000, v8");
    out.line("v_fma_f32 v9, v4, v6, v9");
    out.line("v_fma_f32 v9, v4, v7, v9");
    out.line("v_fract_f32 v8, v8");
    out.line("v_add_f32 v8, v8, v9");
    out.label(".Langleready");
    out.line("v_fract_f32 v9, v8");
    out.line("v_sin_f32 v10, v9");
    out.line("v_cos_f32 v11, v9");
    out.line("s_nop 1");
    out.line("s_mul_i32 s19, s16, s6");
    out.line("v_add_u32 v12, s19, v0");
    out.line("v_lshlrev_b32 v12, 2, v12");
    out.line("v_add_u32 v13, s17, v0");
    out.line("v_add_u32 v13, s19, v13");
    out.line("v_lshlrev_b32 v13, 2, v13");
    out.line("global_load_dword v14, v12, s[4:5]");
    out.line("global_load_dword v15, v13, s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_mul_f32 v16, v14, v11");
    out.line("v_mul_f32 v17, v15, v10");
    out.line("v_sub_f32 v16, v16, v17");
    out.line("v_mul_f32 v18, v14, v10");
    out.line("v_mul_f32 v19, v15, v11");
    out.line("v_add_f32 v18, v18, v19");
    out.line("global_store_dword v12, v16, s[4:5]");
    out.line("global_store_dword v13, v18, s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Ldone");
    out.line("s_mov_b32 exec_lo, s18");
    out.line("s_endpgm");
    out.finish()
}

/// **A head's norm and its rotary in one pass** (TF-P02-079, the speed slice): one wave a head row
/// of a hundred and twenty-eight elements, rotated over all of them.
///
/// The two passes it replaces were the norm the rows of a model share — two hundred and fifty-six
/// threads, of which one wave holds a head, and a workgroup barrier to sum eight partial sums of
/// which seven are zero — and a rotary of sixty-four threads a head. Every arithmetic step is
/// theirs, in their order: the same fused squares, the same row shifts and the same two lanes read
/// back, so the sum the other seven waves only ever added zeros to is the same sum; the same scale
/// by the reciprocal root and then the weight; the same angle from the same logarithm and
/// exponent, the same turn, and the same products and difference or sum of a pair. A lane holds
/// four neighbouring elements, so element `i`'s partner `i + 64` is in the lane sixteen along, and
/// one cross-row permutation brings it over. The answer is bit for bit the two passes' answer.
pub fn head_norm_rotary() -> String {
    head_norm_rotary_with(false)
}

/// **[`head_norm_rotary`] with each row's position read from a table** (TF-P02-104 S4, the DSpine
/// draft): the rows of several seats' blocks, each at its own positions, in one dispatch. Argument
/// `0x30` is the table, `u32` a row; the first position at `0x1c` is not read. Every arithmetic step
/// is [`head_norm_rotary`]'s, so a row's answer is the one it has there at the same position.
pub fn head_norm_rotary_rows() -> String {
    head_norm_rotary_with(true)
}

fn head_norm_rotary_with(rows: bool) -> String {
    let mut out = if rows {
        Source::new(
            "head_norm_rotary_rows_gfx1201_v1.s",
            "Project-owned gfx1201 root-mean-square norm of a head of 128 elements and the neox rotary of all of it at the row's own position read from a table, one wave a head row, with every arithmetic step in the order the separate norm and rotary programs take, so the answer is theirs bit for bit.",
        )
    } else {
        Source::new(
            "head_norm_rotary_gfx1201_v1.s",
            "Project-owned gfx1201 root-mean-square norm of a head of 128 elements and the neox rotary of all of it, one wave a head row, with every arithmetic step in the order the separate norm and rotary programs take, so the answer is theirs bit for bit.",
        )
    };
    // s[4:5] out, s[6:7] source, s[8:9] weights, s10 heads, s11 first position,
    // s12 epsilon, s13 one over the head width, s14 frequency base, s15 one over the rotated width
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    if rows {
        out.comment("s[20:21] each row's position");
        out.line("s_load_dwordx2 s[20:21], s[0:1], 0x30");
    }
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_mov_b32 s16, ttmp9");
    out.comment("this lane's four elements: the head row is the workgroup, a lane holds four");
    out.line("v_lshlrev_b32 v1, 2, v0");
    out.line("s_lshl_b32 s17, s16, 7");
    out.line("v_add_u32 v4, s17, v1");
    out.line("v_lshlrev_b32 v4, 2, v4");
    out.line("v_lshlrev_b32 v15, 2, v1");
    out.line("global_load_dwordx4 v[16:19], v4, s[6:7]");
    out.line("global_load_dwordx4 v[20:23], v15, s[8:9]");
    out.line("v_mov_b32 v2, 0");
    out.line("s_waitcnt vmcnt(0)");
    for index in 0..4 {
        out.line(&format!("v_fmac_f32 v2, v{0}, v{0}", 16 + index));
    }
    out.comment("across the wave, exactly as the shared norm sums its first wave");
    for shift in [1, 2, 4, 8] {
        out.line(&format!(
            "v_add_f32 v2, v2, v2 row_shr:{shift} bound_ctrl:0"
        ));
    }
    out.line("v_readlane_b32 s18, v2, 15");
    out.line("v_mov_b32 v6, s18");
    out.line("v_add_f32 v2, v2, v6");
    out.line("v_readlane_b32 s18, v2, 31");
    out.line("v_mov_b32 v12, s18");
    out.line("v_mul_f32 v12, s13, v12");
    out.line("v_add_f32 v12, s12, v12");
    out.line("v_sqrt_f32 v12, v12");
    out.line("v_rcp_f32 v14, v12");
    for index in 0..4 {
        out.line(&format!("v_mul_f32 v{0}, v14, v{0}", 16 + index));
        out.line(&format!(
            "v_mul_f32 v{0}, v{1}, v{0}",
            16 + index,
            20 + index
        ));
    }
    out.comment("the row's own position, which is the token this head belongs to");
    out.divide("s16", "s10", 3, 21, 25);
    if rows {
        out.line("v_lshlrev_b32 v3, 2, v3");
        out.line("global_load_dword v3, v3, s[20:21]");
        out.line("s_waitcnt vmcnt(0)");
    } else {
        out.line("v_add_u32 v3, s11, v3");
    }
    out.line("v_cvt_f32_u32 v4, v3");
    out.comment("each element's pair index, whichever half of the head it is in");
    out.line("v_and_b32 v24, 15, v0");
    out.line("v_lshlrev_b32 v24, 2, v24");
    out.line("v_mov_b32 v26, s14");
    out.line("v_log_f32 v26, v26");
    out.line("s_nop 1");
    for index in 0..4 {
        out.line(&format!("v_add_u32 v5, {index}, v24"));
        out.line("v_cvt_f32_u32 v5, v5");
        out.line("v_add_f32 v5, v5, v5");
        out.line("v_mul_f32 v5, s15, v5");
        out.line("v_mul_f32 v6, v5, v26");
        out.line("v_xor_b32 v6, 0x80000000, v6");
        out.line("v_exp_f32 v6, v6");
        out.line("s_nop 1");
        out.line("v_mul_f32 v7, v4, v6");
        out.line(&format!("v_mul_f32 v8, {INVERSE_TURN}, v7"));
        out.line("v_fract_f32 v9, v8");
        out.line(&format!("v_sin_f32 v{}, v9", 28 + index));
        out.line(&format!("v_cos_f32 v{}, v9", 32 + index));
        out.line("s_nop 1");
    }
    out.comment("the partner sixteen lanes along: the other half of the head");
    out.line("s_mov_b32 s28, 0x76543210");
    out.line("s_mov_b32 s29, 0xfedcba98");
    for index in 0..4 {
        out.line(&format!(
            "v_permlanex16_b32 v{}, v{}, s28, s29",
            36 + index,
            16 + index
        ));
    }
    out.comment(
        "the first half takes first * cos - second * sin, the second first * sin + second * cos",
    );
    out.line("v_cmp_gt_u32 vcc_lo, 16, v0");
    for index in 0..4 {
        let (own, partner, sine, cosine) = (16 + index, 36 + index, 28 + index, 32 + index);
        out.line(&format!("v_mul_f32 v40, v{own}, v{cosine}"));
        out.line(&format!("v_mul_f32 v41, v{partner}, v{sine}"));
        out.line("v_sub_f32 v40, v40, v41");
        out.line(&format!("v_mul_f32 v42, v{partner}, v{sine}"));
        out.line(&format!("v_mul_f32 v43, v{own}, v{cosine}"));
        out.line("v_add_f32 v42, v42, v43");
        out.line(&format!("v_cndmask_b32 v{own}, v42, v40, vcc_lo"));
    }
    out.line("v_lshlrev_b32 v1, 2, v0");
    out.line("v_add_u32 v44, s17, v1");
    out.line("v_lshlrev_b32 v44, 2, v44");
    out.line("global_store_dwordx4 v44, v[16:19], s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// **The rotary over adjacent pairs, its frequencies read from a table** (TF-P02-079, Nemotron):
/// llama.cpp's Llama form, which turns elements `2i` and `2i + 1` of a head together — the form a
/// Llama file's permuted query and key heads are written for — at frequency `table[i]`, which the
/// host computes once from the base and the Llama-3 divisors. One workgroup a head row; the
/// position comes from the row and the head count, as in [`rotary_partial`], and the products and
/// the difference or sum of a pair are that program's.
pub fn rotary_pairs_table() -> String {
    let mut out = Source::new(
        "rotary_pairs_table_gfx1201_v1.s",
        "Project-owned gfx1201 rotary over adjacent pairs of a head, element 2i with 2i + 1 as llama.cpp's Llama form pairs them, at a per-pair rate in turns a position read from a table the host computes once as a high and a low single-precision part. The turn is position times the rate with the product's rounding error kept by a fused multiply-add and the whole turns dropped before the error is added, so the angle stays exact to a few units of 2^-24 turns at any position. One workgroup per head row; the position comes from the row and the head count.",
    );
    // s[4:5] values, s6 head width, s7 rotated width, s8 heads, s9 first position,
    // s[14:15] the frequency table
    // the fold at 0x30, as the rotary's: slot 0 moves the values, slot 1 the first position
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.row_fold_load(0x30);
    out.line("s_waitcnt lgkmcnt(0)");
    out.row_fold(16, &[(0, 4)], &[(1, 9)]);
    out.line("s_lshr_b32 s17, s7, 1");
    out.line("v_cmp_lt_u32 vcc_lo, v0, s17");
    out.line("s_and_saveexec_b32 s18, vcc_lo");
    out.line("s_cbranch_execz .Ldone");
    out.comment("the row's own position, which is the token this head belongs to");
    out.divide("s16", "s8", 3, 21, 20);
    out.line("v_add_u32 v3, s9, v3");
    out.line("v_cvt_f32_u32 v4, v3");
    out.comment("this pair's rate in turns a position, high and low parts, from the table");
    out.line("v_lshlrev_b32 v5, 3, v0");
    out.line("global_load_dwordx2 v[6:7], v5, s[14:15]");
    out.line("s_waitcnt vmcnt(0)");
    out.comment(
        "**The turn, compensated** (TF-P02-079 Nemotron review L-3): t = p·hi rounded, its exact",
    );
    out.comment(
        "error e by a fused multiply-add, the whole turns of t dropped (exact), then e and p·lo",
    );
    out.comment(
        "added to the fraction: the angle no longer loses the bits a large p·hi spends on whole turns",
    );
    out.line("v_mul_f32 v8, v4, v6");
    out.line("v_fma_f32 v20, v4, v6, -v8");
    out.line("v_fract_f32 v9, v8");
    out.line("v_add_f32 v9, v9, v20");
    out.line("v_fma_f32 v9, v4, v7, v9");
    out.comment("the hardware's sine and cosine take turns, not radians");
    out.line("v_fract_f32 v9, v9");
    out.line("v_sin_f32 v10, v9");
    out.line("v_cos_f32 v11, v9");
    out.line("s_nop 1");
    out.comment("the pair: elements 2i and 2i + 1 of this head row");
    out.line("s_mul_i32 s19, s16, s6");
    out.line("v_lshlrev_b32 v12, 1, v0");
    out.line("v_add_u32 v12, s19, v12");
    out.line("v_lshlrev_b32 v12, 2, v12");
    out.line("global_load_dwordx2 v[14:15], v12, s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_mul_f32 v16, v14, v11");
    out.line("v_mul_f32 v17, v15, v10");
    out.line("v_sub_f32 v16, v16, v17");
    out.line("v_mul_f32 v18, v14, v10");
    out.line("v_mul_f32 v19, v15, v11");
    out.line("v_add_f32 v17, v18, v19");
    out.line("global_store_dwordx2 v12, v[16:17], s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Ldone");
    out.line("s_mov_b32 exec_lo, s18");
    out.line("s_endpgm");
    out.finish()
}

/// **The mean of a run of rows, column by column** (TF-P02-079, ABI 19's mean pooling): one
/// thread a column, summing every row of the run in order and multiplying by one over their number,
/// which the host passes. A workgroup covers two hundred and fifty-six columns.
pub fn row_mean() -> String {
    let mut out = Source::new(
        "row_mean_gfx1201_v1.s",
        "Project-owned gfx1201 column-wise mean of a run of rows: one thread a column sums the run in row order and multiplies by one over its length, which the host passes. Two hundred and fifty-six columns a workgroup.",
    );
    // s[4:5] out, s[6:7] the run's first row, s8 the row width, s9 the rows, s10 one over the rows
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_lshl_b32 s12, ttmp9, 8");
    out.line("v_add_u32 v1, s12, v0");
    out.line("v_cmp_gt_u32 vcc_lo, s8, v1");
    out.line("s_and_saveexec_b32 s13, vcc_lo");
    out.line("s_cbranch_execz .Ldone");
    out.line("v_mov_b32 v2, 0");
    out.line("v_lshlrev_b32 v3, 2, v1");
    out.line("s_lshl_b32 s14, s8, 2");
    out.line("s_mov_b32 s15, 0");
    out.label(".Lrow");
    out.line("global_load_dword v4, v3, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_add_f32 v2, v2, v4");
    out.line("v_add_u32 v3, s14, v3");
    out.line("s_add_u32 s15, s15, 1");
    out.line("s_cmp_lt_u32 s15, s9");
    out.line("s_cbranch_scc1 .Lrow");
    out.line("v_mul_f32 v2, s10, v2");
    out.line("v_lshlrev_b32 v3, 2, v1");
    out.line("global_store_dword v3, v2, s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Ldone");
    out.line("s_mov_b32 exec_lo, s13");
    out.line("s_endpgm");
    out.finish()
}

/// The causal convolution of the recurrence, over a whole chunk.
pub fn conv_causal() -> String {
    let mut out = Source::new(
        "conv_causal_gfx1201_v1.s",
        "Project-owned gfx1201 causal convolution of the recurrence channels over a whole chunk, with the window carried in device state and the activation folded in. Every thread owns one channel across every tap and every token, so the window lives in registers for the length of the chunk and neither reading it nor advancing it needs a barrier.",
    );
    // s[4:5] out, s[6:7] input, s[8:9] window, s10 channels, s11 kernel, s[12:13] weight, s14 tokens,
    // s24 epsilon, s25 the query half's scale, s26 the heads the query half holds, s27 the heads
    // both normalized halves hold together
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line("s_load_dword s14, s[0:1], 0x28");
    out.line("s_load_dwordx4 s[24:27], s[0:1], 0x2c");
    // s28: the token slices a head is cut into, as a shift (TF-P02-095 S16); zero for one
    out.line("s_load_dword s28, s[0:1], 0x3c");
    // the fold at 0x40: slot 0 moves the output, slot 1 the input, slot 2 the window
    out.row_fold_load(0x40);
    out.line("s_waitcnt lgkmcnt(0)");
    out.row_fold(15, &[(0, 4), (1, 6), (2, 8)], &[]);
    out.comment(
        "**A head's tokens cut into slices** (TF-P02-095 S16): an output reads four inputs",
    );
    out.comment(
        "and nothing it wrote, so each slice of tokens is its own workgroup and walks only",
    );
    out.comment(
        "its own tokens, every one computed exactly as before. s30 the slice, s15 the head,",
    );
    out.comment("s32 the slice's first token and s33 the one past its last.");
    out.line("s_lshl_b32 s29, 1, s28");
    out.line("s_sub_u32 s29, s29, 1");
    out.line("s_and_b32 s30, s15, s29");
    out.line("s_lshr_b32 s15, s15, s28");
    out.line("s_add_u32 s31, s14, s29");
    out.line("s_lshr_b32 s31, s31, s28");
    out.line("s_mul_i32 s32, s30, s31");
    out.line("s_add_u32 s33, s32, s31");
    out.line("s_min_u32 s33, s33, s14");
    out.line("s_cmp_lt_u32 s32, s33");
    out.line("s_cbranch_scc0 .Lempty");
    out.line(&format!("s_mul_i32 s16, s15, {THREADS}"));
    out.line("v_add_u32 v1, s16, v0");
    out.line("v_cmp_lt_u32 vcc_lo, v1, s10");
    out.line("s_and_saveexec_b32 s17, vcc_lo");
    out.line("s_cbranch_execz .Ldone");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("s_lshl_b32 s18, s10, 2");
    out.line("v_mov_b32 v20, v2");
    out.line("v_add_u32 v21, s18, v20");
    out.line("v_add_u32 v22, s18, v21");
    out.line("v_lshlrev_b32 v7, 4, v1");
    out.line("global_load_dwordx4 v[8:11], v7, s[12:13]");
    out.comment(
        "the first slice continues the window; a later one reads its three inputs before it",
    );
    out.line("s_cmp_eq_u32 s32, 0");
    out.line("s_cbranch_scc0 .Lfromrows");
    out.line("global_load_dword v4, v20, s[8:9]");
    out.line("global_load_dword v5, v21, s[8:9]");
    out.line("global_load_dword v6, v22, s[8:9]");
    out.line("s_cmp_eq_u32 s28, 0");
    out.line("s_cbranch_scc1 .Lwindowed");
    out.comment("Cut into slices, the first one writes the window the next chunk continues from:");
    out.comment("the chunk's last three inputs, once it has read the window this one continues.");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_sub_u32 s34, s14, 3");
    out.line("s_mul_i32 s34, s34, s18");
    out.line("v_add_u32 v23, s34, v2");
    out.line("global_load_dword v24, v23, s[6:7]");
    out.line("v_add_u32 v23, s18, v23");
    out.line("global_load_dword v25, v23, s[6:7]");
    out.line("v_add_u32 v23, s18, v23");
    out.line("global_load_dword v26, v23, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("global_store_dword v20, v24, s[8:9]");
    out.line("global_store_dword v21, v25, s[8:9]");
    out.line("global_store_dword v22, v26, s[8:9]");
    out.line("s_branch .Lwindowed");
    out.label(".Lfromrows");
    out.line("s_sub_u32 s34, s32, 3");
    out.line("s_mul_i32 s34, s34, s18");
    out.line("v_add_u32 v23, s34, v2");
    out.line("global_load_dword v4, v23, s[6:7]");
    out.line("v_add_u32 v23, s18, v23");
    out.line("global_load_dword v5, v23, s[6:7]");
    out.line("v_add_u32 v23, s18, v23");
    out.line("global_load_dword v6, v23, s[6:7]");
    out.label(".Lwindowed");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_mul_i32 s34, s32, s18");
    out.line("v_add_u32 v13, s34, v2");
    out.line("s_mov_b32 s19, s32");
    out.label(".Ltoken");
    out.line("global_load_dword v3, v13, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_mul_f32 v12, v4, v8");
    out.line("v_fmac_f32 v12, v5, v9");
    out.line("v_fmac_f32 v12, v6, v10");
    out.line("v_fmac_f32 v12, v3, v11");
    out.comment("the activation belongs to the same pass, because it reads what was just written");
    out.line(&format!("v_mul_f32 v14, {LOG2E}, v12"));
    out.line("v_xor_b32 v14, 0x80000000, v14");
    out.line("v_exp_f32 v14, v14");
    out.line("s_nop 1");
    out.line("v_add_f32 v14, 1.0, v14");
    out.line("v_rcp_f32 v14, v14");
    out.line("s_nop 1");
    out.line("v_mul_f32 v12, v12, v14");
    out.comment(
        "The length normalization of a head belongs to this pass: a workgroup owns exactly",
    );
    out.comment(
        "one head's channels, so the sum it needs is its own and a second dispatch over the",
    );
    out.comment("same row would only be a launch and a round trip. The value channels take none.");
    out.line("s_cmp_ge_u32 s15, s27");
    out.line("s_cbranch_scc1 .Lplain");
    out.line("v_mul_f32 v15, v12, v12");
    for shift in [1, 2, 4, 8] {
        out.line(&format!(
            "v_add_f32 v15, v15, v15 row_shr:{shift} bound_ctrl:0"
        ));
    }
    out.line("v_readlane_b32 s20, v15, 15");
    out.line("v_mov_b32 v16, s20");
    out.line("v_add_f32 v15, v15, v16");
    out.line("v_readlane_b32 s20, v15, 31");
    out.line("v_lshrrev_b32 v17, 5, v0");
    out.line("v_and_b32 v18, 31, v0");
    out.line("v_lshlrev_b32 v19, 2, v17");
    out.line("v_mov_b32 v23, s20");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v18");
    out.line("s_and_saveexec_b32 s21, vcc_lo");
    out.line("ds_store_b32 v19, v23");
    out.line("s_mov_b32 exec_lo, s21");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line("v_mov_b32 v24, 0");
    out.line("v_mov_b32 v25, 0");
    for wave in 0..THREADS / 32 {
        out.line(&format!("ds_load_b32 v26, v24 offset:{}", wave * 4));
        out.line("s_waitcnt lgkmcnt(0)");
        out.line("v_add_f32 v25, v25, v26");
    }
    out.comment("the divisor is clamped from below rather than having epsilon added to the sum");
    out.line("v_sqrt_f32 v25, v25");
    out.line("v_max_f32 v25, s24, v25");
    out.line("v_rcp_f32 v25, v25");
    out.line("s_nop 1");
    out.comment("the query half carries the recurrence's own scale, the key half carries one");
    out.line("v_mov_b32 v26, 1.0");
    out.line("v_mov_b32 v27, s25");
    out.line("s_cmp_lt_u32 s15, s26");
    out.line("s_cselect_b32 s23, 1, 0");
    out.line("s_cmp_eq_u32 s23, 0");
    out.line("s_cbranch_scc1 .Lkeyhalf");
    out.line("v_mov_b32 v26, v27");
    out.label(".Lkeyhalf");
    out.line("v_mul_f32 v25, v26, v25");
    out.line("v_mul_f32 v12, v25, v12");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.label(".Lplain");
    out.line("global_store_dword v13, v12, s[4:5]");
    out.line("v_mov_b32 v4, v5");
    out.line("v_mov_b32 v5, v6");
    out.line("v_mov_b32 v6, v3");
    out.line("v_add_u32 v13, s18, v13");
    out.line("s_add_u32 s19, s19, 1");
    out.line("s_cmp_lt_u32 s19, s33");
    out.line("s_cbranch_scc1 .Ltoken");
    out.comment("the window the next chunk continues from, when the head is one slice");
    out.line("s_cmp_eq_u32 s28, 0");
    out.line("s_cbranch_scc0 .Lsliced");
    out.line("global_store_dword v20, v4, s[8:9]");
    out.line("global_store_dword v21, v5, s[8:9]");
    out.line("global_store_dword v22, v6, s[8:9]");
    out.label(".Lsliced");
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Ldone");
    out.line("s_mov_b32 exec_lo, s17");
    out.label(".Lempty");
    out.line("s_endpgm");
    out.finish()
}

/// Elements one cache position holds across the key heads, and the threads that write a quarter
/// of them.
const POSITION_ELEMENTS: u32 = 1024;
const APPEND_THREADS: u32 = 256;
/// A cache block is sixteen positions, which the instruction set chose (`TF-P02-054`).
const LOG_KV_BLOCK: u32 = 4;

/// The batched key and value cache append.
pub fn kv_append_batched() -> String {
    append_batched(
        POSITION_ELEMENTS,
        false,
        Source::new(
            "kv_append_batched_gfx1201_v1.s",
            "Project-owned gfx1201 batched key and value cache append. A token holds exactly the cache stride of one position, so the flat identifier is already the offset from the first position of the chunk. The layer's first element is passed in, not derived from a fixed stride, so the cache is sized by the context a run needs.",
        ),
    )
}

/// **The same append over a cache row of two thousand and forty-eight elements** (the routed
/// engine, ADR-0066 amendment of 2026-11-05: sixteen key heads of 128): a workgroup writes an eighth
/// of a position, and every shift that was the thousand-and-twenty-four-element row's is this row's.
pub fn kv_append_batched_2048() -> String {
    append_batched(
        2048,
        false,
        Source::new(
            "kv_append_batched_2048_gfx1201_v1.s",
            "Project-owned gfx1201 batched key and value cache append over a cache row of two thousand and forty-eight elements (sixteen key heads of one hundred and twenty-eight, the routed engine). The thousand-and-twenty-four-element program's body with this row's shifts: a workgroup writes an eighth of a position, so the block it lives in is still a scalar.",
        ),
    )
}

/// **The same append over a cache row of five hundred and twelve elements** (TF-P02-079,
/// Nemotron: eight key heads of sixty-four): a workgroup writes half a position instead of a
/// quarter, and every shift that was the thousand-and-twenty-four-element row's is this row's.
pub fn kv_append_batched_512() -> String {
    append_batched(
        512,
        false,
        Source::new(
            "kv_append_batched_512_gfx1201_v1.s",
            "Project-owned gfx1201 batched key and value cache append over a cache row of five hundred and twelve elements. The thousand-and-twenty-four-element program's body with this row's shifts: a workgroup writes half a position, so the block it lives in is still a scalar.",
        ),
    )
}

/// **The same append into the qwen4exp sparse attention's cache** (ADR-0068 §9): a row of five hundred and twelve,
/// a pool block's key rows its sixteen positions' then one row of its block keys, so a key lands at row `p + p / 16`
/// of its block-table position `p`; the value as the row of five hundred and twelve's.
pub fn kv_append_batched_512_indexed() -> String {
    append_batched(
        512,
        true,
        Source::new(
            "kv_append_batched_512_indexed_gfx1201_v1.s",
            "Project-owned gfx1201 batched key and value cache append over a cache row of five hundred and twelve elements into the qwen4exp sparse attention's cache: a pool block's key rows are its sixteen positions' and then one row of its block keys, so a key lands one row further a block before it; the value is the row of five hundred and twelve's.",
        ),
    )
}

/// **The same indexed append over a cache row of two hundred and fifty-six elements** (ADR-0049 amendment of
/// 2026-12-11: a card of Qwen4-35B-A3B's tensor group caches its one key head): a pool block's key rows its sixteen
/// positions' then the two rows its four block keys of 128 take, so a key lands two rows further a block before it.
pub fn kv_append_batched_256_indexed() -> String {
    append_batched(
        256,
        true,
        Source::new(
            "kv_append_batched_256_indexed_gfx1201_v1.s",
            "Project-owned gfx1201 batched key and value cache append over a cache row of two hundred and fifty-six elements into the qwen4exp sparse attention's cache on a tensor group's card (one key head): a pool block's key rows are its sixteen positions' and then the two rows of its block keys, so a key lands two rows further a block before it; the value is the row of two hundred and fifty-six's.",
        ),
    )
}

/// **The same append over a cache row of two hundred and fifty-six elements** (ADR-0049 slice
/// S24-7: a card of a tensor-parallel group that caches one key head of 256): a workgroup writes a
/// whole position, and every shift that was the thousand-and-twenty-four-element row's is this
/// row's.
pub fn kv_append_batched_256() -> String {
    append_batched(
        256,
        false,
        Source::new(
            "kv_append_batched_256_gfx1201_v1.s",
            "Project-owned gfx1201 batched key and value cache append over a cache row of two hundred and fifty-six elements (one key head of a tensor-parallel group's card). The thousand-and-twenty-four-element program's body with this row's shifts: a workgroup writes a whole position, so the block it lives in is still a scalar.",
        ),
    )
}

/// **The same append over a cache row of a hundred and twenty-eight elements** (ADR-0049 slice
/// S24-7b: a card of a dense tensor-parallel group that caches one key head of 128): a workgroup
/// of a hundred and twenty-eight threads writes one position.
pub fn kv_append_batched_128() -> String {
    append_rows(
        128,
        Source::new(
            "kv_append_batched_128_gfx1201_v1.s",
            "Project-owned gfx1201 batched key and value cache append over a cache row of a hundred and twenty-eight elements (one key head of a dense tensor-parallel group's card). The thousand-and-twenty-four-element program's walk with a workgroup of a hundred and twenty-eight threads a key head of a position, so the block it lives in is still a scalar.",
        ),
    )
}

/// **The same append over a cache row of three hundred and eighty-four elements** (ADR-0049
/// slice S24-7b: a card of a dense tensor-parallel group that caches three key heads of 128): a
/// workgroup of a hundred and twenty-eight threads writes one key head of a position, three of them
/// a position, which a row of no power of two needs.
pub fn kv_append_batched_384() -> String {
    append_rows(
        384,
        Source::new(
            "kv_append_batched_384_gfx1201_v1.s",
            "Project-owned gfx1201 batched key and value cache append over a cache row of three hundred and eighty-four elements (three key heads of a dense tensor-parallel group's card). The thousand-and-twenty-four-element program's walk with a workgroup of a hundred and twenty-eight threads a key head of a position, the position a scalar division by three, so the block it lives in is still a scalar.",
        ),
    )
}

/// Threads of [`append_rows`]'s workgroup: one key head of a hundred and twenty-eight elements.
pub const APPEND_ROW_THREADS: u32 = 128;

/// **The batched append of a row of `position_elements`, a whole number of key heads of 128**, a
/// workgroup a key head of a position: [`append_batched`]'s loads, block lookup and conversion,
/// with the position and the element inside its row taken from the identifier by the key heads a
/// position holds. The arithmetic is a conversion and a store, the same for every element.
fn append_rows(position_elements: u32, mut out: Source) -> String {
    let heads = position_elements / APPEND_ROW_THREADS;
    assert!(
        position_elements.is_multiple_of(APPEND_ROW_THREADS) && matches!(heads, 1 | 3),
        "a row of one or three key heads of 128"
    );
    out.comment(
        "**A workgroup writes one key head of one position, so the block it lives in is a scalar.**",
    );
    // s[4:5] keys, s[6:7] values, s[8:9] key source, s[10:11] value source, s12 first position,
    // s13 the layer's first element, s[16:17] the block row
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s12, s[0:1], 0x20");
    out.line("s_load_dword s13, s[0:1], 0x24");
    out.line("s_load_dwordx2 s[16:17], s[0:1], 0x28");
    out.row_fold_load(0x30);
    out.line("s_waitcnt lgkmcnt(0)");
    out.row_fold(20, &[(0, 8), (1, 10), (2, 16)], &[(3, 12)]);
    out.line(&format!(
        "v_lshl_add_u32 v1, s20, {}, v0",
        APPEND_ROW_THREADS.trailing_zeros()
    ));
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("global_load_dword v3, v2, s[8:9]");
    out.line("global_load_dword v4, v2, s[10:11]");
    out.comment(
        "which position of the chunk this workgroup writes, and where its row starts in it",
    );
    if heads == 1 {
        out.line("s_mov_b32 s14, s20");
    } else {
        out.comment("a division by three, exact for every identifier below two to the thirty-one");
        out.line("s_mul_hi_u32 s14, s20, 0xaaaaaaab");
        out.line("s_lshr_b32 s14, s14, 1");
    }
    out.scalar_times("s21", "s14", position_elements as usize);
    out.comment("where this workgroup's position stands, and where the block table says it lives");
    out.line("s_add_u32 s14, s12, s14");
    out.line(&format!("s_lshr_b32 s15, s14, {LOG_KV_BLOCK}"));
    out.line("s_lshl_b32 s15, s15, 2");
    out.line("s_load_dword s18, s[16:17], s15");
    out.line(&format!("s_and_b32 s19, s14, {}", (1 << LOG_KV_BLOCK) - 1));
    out.scalar_times("s19", "s19", position_elements as usize);
    out.line("s_waitcnt lgkmcnt(0)");
    out.scalar_times("s18", "s18", (position_elements << LOG_KV_BLOCK) as usize);
    out.line("s_add_u32 s18, s18, s19");
    out.line("s_add_u32 s18, s13, s18");
    out.comment("the element inside the position's row");
    out.line("v_subrev_u32 v5, s21, v1");
    out.line("v_add_u32 v5, s18, v5");
    out.line("v_lshlrev_b32 v5, 1, v5");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_cvt_f16_f32 v3, v3");
    out.line("v_cvt_f16_f32 v4, v4");
    out.line("global_store_short v5, v3, s[4:5]");
    out.line("global_store_short v5, v4, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// **The batched interleaved rotary embedding over a token of any number of heads of 128**
/// (ADR-0049 slice S24-7b): `rotary_batched`'s pair, coefficients and arithmetic, with the token a
/// pair belongs to found by dividing its head row by the heads a token holds (the argument at
/// `0x20`) rather than by a shift — a card of a dense tensor-parallel group that holds three key
/// heads turns twelve query heads and three key heads a token, and neither is a power of two.
pub fn rotary_batched_heads() -> String {
    let mut out = Source::new(
        "rotary_batched_heads_gfx1201_v1.s",
        "Project-owned gfx1201 batched interleaved rotary embedding over tokens of any number of heads of a hundred and twenty-eight elements. One thread owns one pair; the token is the pair's head row divided by the heads a token holds, and the head-relative coefficient index is the pair inside its head, so every pair is turned by the coefficients and in the operation order rotary_batched uses.",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s12, s[0:1], 0x20");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_lshl_add_u32 v1, ttmp9, 8, v0");
    out.line("v_lshlrev_b32 v2, 3, v1");
    out.comment("the pair's head row, then the token: the row over the heads a token holds");
    out.line("v_lshrrev_b32 v13, 6, v1");
    out.divide("v13", "s12", 3, 14, 15);
    out.line("v_lshlrev_b32 v3, 6, v3");
    out.line("v_and_b32 v12, 63, v1");
    out.line("v_add_u32 v3, v12, v3");
    out.line("v_lshlrev_b32 v3, 2, v3");
    out.line("global_load_dwordx2 v[4:5], v2, s[6:7]");
    out.line("global_load_dword v6, v3, s[8:9]");
    out.line("global_load_dword v7, v3, s[10:11]");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("two products and one add, in the order the reference uses, as rotary_batched");
    out.line("v_mul_f32 v8, v4, v6");
    out.line("v_mul_f32 v10, v5, v7");
    out.line("v_sub_f32 v8, v8, v10");
    out.line("v_mul_f32 v9, v4, v7");
    out.line("v_mul_f32 v11, v5, v6");
    out.line("v_add_f32 v9, v9, v11");
    out.line("global_store_dwordx2 v2, v[8:9], s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

fn append_batched(position_elements: u32, indexed: bool, mut out: Source) -> String {
    assert_eq!(
        position_elements % APPEND_THREADS,
        0,
        "a workgroup spans more than one position, so the block it writes is not a scalar"
    );
    let quarters = (position_elements / APPEND_THREADS).trailing_zeros();
    out.comment(
        "**A workgroup writes one position, so the block it lives in is a scalar.** Two hundred",
    );
    out.comment(
        "and fifty-six threads cover a quarter of a position's thousand and twenty-four elements,",
    );
    out.comment(
        "which is what lets the block table be read once for the group instead of once a lane.",
    );
    // s[4:5] keys, s[6:7] values, s[8:9] key source, s[10:11] value source, s12 first position,
    // s13 the layer's first element, s[16:17] the block row
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s12, s[0:1], 0x20");
    out.line("s_load_dword s13, s[0:1], 0x24");
    out.line("s_load_dwordx2 s[16:17], s[0:1], 0x28");
    // the fold at 0x30: slots 0 and 1 move the two sources, slot 2 the block row, slot 3 the
    // first position
    out.row_fold_load(0x30);
    out.line("s_waitcnt lgkmcnt(0)");
    out.row_fold(20, &[(0, 8), (1, 10), (2, 16)], &[(3, 12)]);
    out.line(&format!(
        "v_lshl_add_u32 v1, s20, {}, v0",
        APPEND_THREADS.trailing_zeros()
    ));
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("global_load_dword v3, v2, s[8:9]");
    out.line("global_load_dword v4, v2, s[10:11]");
    out.comment("where this workgroup's position stands, and where the block table says it lives");
    out.line(&format!("s_lshr_b32 s14, s20, {quarters}"));
    out.line("s_add_u32 s14, s12, s14");
    out.line(&format!("s_lshr_b32 s15, s14, {LOG_KV_BLOCK}"));
    out.line("s_lshl_b32 s15, s15, 2");
    out.line("s_load_dword s18, s[16:17], s15");
    out.line(&format!("s_and_b32 s19, s14, {}", (1 << LOG_KV_BLOCK) - 1));
    out.line(&format!(
        "s_lshl_b32 s19, s19, {}",
        position_elements.trailing_zeros()
    ));
    out.line("s_waitcnt lgkmcnt(0)");
    if indexed {
        out.comment(
            "the block keys' elements of the blocks before this one, in the key's elements",
        );
        out.line(&format!(
            "s_lshl_b32 s23, s18, {}",
            super::qsa::BLOCK_KEY_ELEMENTS.trailing_zeros()
        ));
    }
    out.line(&format!(
        "s_lshl_b32 s18, s18, {}",
        LOG_KV_BLOCK + position_elements.trailing_zeros()
    ));
    out.line("s_add_u32 s18, s18, s19");
    out.line("s_add_u32 s18, s13, s18");
    out.line(&format!("v_and_b32 v5, {}, v1", position_elements - 1));
    out.line("v_add_u32 v5, s18, v5");
    let key = if indexed {
        out.line("v_add_u32 v6, s23, v5");
        out.line("v_lshlrev_b32 v6, 1, v6");
        "v6"
    } else {
        "v5"
    };
    out.line("v_lshlrev_b32 v5, 1, v5");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_cvt_f16_f32 v3, v3");
    out.line("v_cvt_f16_f32 v4, v4");
    out.line(&format!("global_store_short {key}, v3, s[4:5]"));
    out.line("global_store_short v5, v4, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// Bytes one position of the four-bit key cache occupies: five hundred and twelve of nibbles, then
/// the thirty-two half-precision scales those nibbles stand under. The same row
/// `kv_pack_int4_gfx1201_v1.s` writes and `attention_decode_int4k_gfx1201_v1.s` reads.
const INT4_ROW_BYTES: u32 = 576;
/// Where a row's scales begin, which is also how many bytes of nibbles precede them.
const INT4_SCALE_PLANE: u32 = 512;
/// Elements one block holds under one scale, which is exactly a wave of this workgroup.
const INT4_BLOCK_ELEMENTS: u32 = 32;

/// The seven midpoints of the four-bit grid under a block's own scale, in `first .. first + 6`.
///
/// A code is chosen by comparing against these, never by dividing: a midpoint of a uniform grid is
/// `k + 0.5`, which carries at most four significand bits here, and a half-precision scale carries
/// eleven, so every product is exact in single precision and the comparison **is** nearest with ties
/// to even. The comparisons alternate strict and non-strict because the even code alternates side.
pub(super) fn int4_midpoints(out: &mut Source, first: u32, scale: u32) {
    for (index, half) in [
        "0x3f000000",
        "0x3fc00000",
        "0x40200000",
        "0x40600000",
        "0x40900000",
        "0x40b00000",
        "0x40d00000",
    ]
    .into_iter()
    .enumerate()
    {
        out.line(&format!(
            "v_mul_f32 v{}, {half}, v{scale}",
            first + index as u32
        ));
    }
}

/// One value turned into its four-bit code, by the midpoints [`int4_midpoints`] left behind.
pub(super) fn int4_code(out: &mut Source, value: u32, first: u32, code: u32, scratch: u32) {
    out.line(&format!("v_and_b32 v{scratch}, 0x7fffffff, v{value}"));
    out.line(&format!("v_mov_b32 v{code}, 0"));
    for index in 0..7u32 {
        let comparison = if index % 2 == 0 {
            "v_cmp_lt_f32"
        } else {
            "v_cmp_le_f32"
        };
        out.line(&format!(
            "{comparison} vcc_lo, v{}, v{scratch}",
            first + index
        ));
        out.line(&format!(
            "v_add_co_ci_u32 v{code}, vcc_lo, v{code}, 0, vcc_lo"
        ));
    }
    out.comment(
        "a negative value takes the two's complement of its magnitude; the grid has one zero",
    );
    out.line(&format!("v_sub_u32 v{scratch}, 0, v{code}"));
    out.line(&format!("v_cmp_gt_f32 vcc_lo, 0, v{value}"));
    out.line(&format!(
        "v_cndmask_b32 v{code}, v{code}, v{scratch}, vcc_lo"
    ));
    out.line(&format!("v_and_b32 v{code}, 15, v{code}"));
}

/// **The batched append with the key written in four bits.**
///
/// The same walk as [`kv_append_batched`] — a workgroup a position, a thread an element, the block
/// table read once for the group — with the key packed into the row the resident cache holds instead
/// of narrowed to a half. The value is untouched and still half precision: a value has to become a
/// number in the reader because its weight changes with the position, so narrowing it is a step of
/// its own with its own price.
///
/// **A block is a wave here.** Thirty-two elements under one scale, thirty-two lanes, and the
/// elements of a position arrive in order across the threads — so the peak that chooses the scale is
/// a reduction inside a wave and needs no local memory and no barrier. `kv_pack_int4` gives a whole
/// block to a lane instead, because it packs a row at a time; this packs the row a prompt is writing
/// anyway, and the two produce the same bytes because both are held to `encode_int4_row`.
pub fn kv_append_batched_int4() -> String {
    append_batched_int4(Values::Half)
}

/// The same append with the value stream in eight-bit floats: one `v_cvt_pk_fp8_f32` where the
/// half-precision variant takes a `v_cvt_f16_f32`, a byte stored where it stored two, and no shift
/// on the address because a row of codes is already counted in bytes.
pub fn kv_append_batched_int4_fp8_values() -> String {
    append_batched_int4(Values::Fp8)
}

fn append_batched_int4(values: Values) -> String {
    let narrow_values = values == Values::Fp8;
    let mut out = if narrow_values {
        Source::new(
            "kv_append_batched_int4k_fp8v_gfx1201_v1.s",
            "Project-owned gfx1201 batched cache append that writes the key in four bits under a half-precision scale a block of thirty-two, planar and paged, and the value in eight-bit floats. The same program as the half-precision-value variant beside it in its last four lines only: the value row is a byte an element, e4m3, no block scale.",
        )
    } else {
        Source::new(
            "kv_append_batched_int4_gfx1201_v1.s",
            "Project-owned gfx1201 batched cache append that writes the key in four bits under a half-precision scale a block of thirty-two, planar and paged, and the value in half precision. The row is the one the resident cache holds: five hundred and twelve bytes of nibbles then thirty-two scales, sixteen positions to a page.",
        )
    };
    assert_eq!(
        POSITION_ELEMENTS % APPEND_THREADS,
        0,
        "a workgroup spans more than one position, so the block it writes is not a scalar"
    );
    assert_eq!(
        APPEND_THREADS % INT4_BLOCK_ELEMENTS,
        0,
        "a wave does not cover a whole block, so the peak that chooses a scale would cross waves"
    );
    let quarters = (POSITION_ELEMENTS / APPEND_THREADS).trailing_zeros();
    out.comment("**A workgroup writes one position and a wave writes one block of it.** The block");
    out.comment(
        "table is read once for the group, and the peak a scale is chosen by never leaves a wave.",
    );
    out.comment(
        "**The layer is named by the pointer and by nothing else.** The half-precision append takes",
    );
    out.comment(
        "a first element beside it; here the two pools count in different units — the key row in",
    );
    out.comment(
        "bytes, because four bits an element is not a shift of an index, and the value row in",
    );
    out.comment("elements — so one number could not serve both and the caller passes neither.");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s12, s[0:1], 0x20");
    out.line("s_load_dwordx2 s[16:17], s[0:1], 0x28");
    out.row_fold_load(0x30);
    out.line("s_waitcnt lgkmcnt(0)");
    out.row_fold(20, &[(0, 8), (1, 10), (2, 16)], &[(3, 12)]);
    out.line("s_mov_b32 s26, 0x76543210");
    out.line("s_mov_b32 s27, 0xfedcba98");
    out.line(&format!(
        "v_lshl_add_u32 v1, s20, {}, v0",
        APPEND_THREADS.trailing_zeros()
    ));
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("global_load_dword v3, v2, s[8:9]");
    out.line("global_load_dword v4, v2, s[10:11]");
    out.comment("where this workgroup's position stands, and where the block table says it lives");
    out.line(&format!("s_lshr_b32 s14, s20, {quarters}"));
    out.line("s_add_u32 s14, s12, s14");
    out.line(&format!("s_lshr_b32 s15, s14, {LOG_KV_BLOCK}"));
    out.line("s_lshl_b32 s15, s15, 2");
    out.line("s_load_dword s19, s[16:17], s15");
    out.line(&format!("s_and_b32 s21, s14, {}", (1 << LOG_KV_BLOCK) - 1));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line(&format!("s_lshl_b32 s19, s19, {LOG_KV_BLOCK}"));
    out.line("s_add_u32 s19, s19, s21");
    out.comment("the same row, counted in bytes for the key and in elements for the value");
    out.line(&format!("s_mul_i32 s18, s19, {INT4_ROW_BYTES}"));
    out.line(&format!(
        "s_lshl_b32 s23, s19, {}",
        POSITION_ELEMENTS.trailing_zeros()
    ));
    out.line(&format!("v_and_b32 v5, {}, v1", POSITION_ELEMENTS - 1));
    out.line("s_waitcnt vmcnt(0)");
    out.comment("the block's extreme, over the thirty-two lanes that hold it");
    out.line("v_and_b32 v6, 0x7fffffff, v3");
    out.line("s_nop 1");
    for step in [
        "quad_perm:[1,0,3,2]",
        "quad_perm:[2,3,0,1]",
        "row_half_mirror",
        "row_mirror",
    ] {
        out.line(&format!(
            "v_max_f32 v6, v6, v6 {step} row_mask:0xf bank_mask:0xf"
        ));
    }
    out.comment("and across the two halves of the wave, which no row pattern reaches");
    out.line("s_nop 1");
    out.line("v_permlanex16_b32 v7, v6, s26, s27");
    out.line("v_max_f32 v6, v6, v7");
    out.comment(
        "seven is the largest code this grid names, and the scale saturates where half precision",
    );
    out.comment(
        "ends rather than becoming an infinity that would decode the whole block to infinities",
    );
    out.line("v_mul_f32 v6, 0x3e124925, v6");
    out.line("v_min_f32 v6, 0x477fe000, v6");
    out.line("v_cvt_f16_f32 v7, v6");
    out.line("v_and_b32 v7, 0xffff, v7");
    out.comment("the scale that quantizes is the scale that is stored");
    out.line("v_cvt_f32_f16 v8, v7");
    int4_midpoints(&mut out, 9, 8);
    int4_code(&mut out, 3, 9, 17, 16);
    out.comment("a block whose scale is zero holds nothing, so it stores nothing");
    out.line("v_cmp_lt_f32 vcc_lo, 0, v8");
    out.line("v_cndmask_b32 v17, 0, v17, vcc_lo");
    out.comment(
        "**A byte is two elements, so an even lane writes it.** The odd neighbour's code comes",
    );
    out.comment(
        "across by the same swap the peak's first step uses, and the odd lanes stand aside.",
    );
    out.line("s_nop 1");
    out.line("v_mov_b32 v18, v17 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf");
    out.line("v_lshl_or_b32 v19, v18, 4, v17");
    out.line("v_lshrrev_b32 v20, 1, v5");
    out.line("v_add_u32 v20, s18, v20");
    out.line("v_and_b32 v21, 1, v0");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v21");
    out.line("s_mov_b32 s24, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("global_store_byte v20, v19, s[4:5]");
    out.line("s_mov_b32 exec_lo, s24");
    out.comment("and one scale a block, written by the lane the block begins at");
    out.line(&format!(
        "v_lshrrev_b32 v22, {}, v5",
        INT4_BLOCK_ELEMENTS.trailing_zeros()
    ));
    out.line("v_lshlrev_b32 v22, 1, v22");
    out.line(&format!("v_add_u32 v22, {INT4_SCALE_PLANE}, v22"));
    out.line("v_add_u32 v22, s18, v22");
    out.line(&format!("v_and_b32 v21, {}, v0", INT4_BLOCK_ELEMENTS - 1));
    out.line("v_cmp_eq_u32 vcc_lo, 0, v21");
    out.line("s_mov_b32 s24, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("global_store_short v22, v7, s[4:5]");
    out.line("s_mov_b32 exec_lo, s24");
    if narrow_values {
        out.comment(
            "**The value is narrowed where the key was**, to the format the readers read it in: one",
        );
        out.comment(
            "byte an element, so the element index is already the byte offset and nothing doubles",
        );
        out.comment("it, and the code the packing instruction leaves in the low byte is the one.");
        out.line("v_add_u32 v23, s23, v5");
        out.line("v_cvt_pk_fp8_f32 v4, v4, v4");
        out.line("global_store_byte v23, v4, s[6:7]");
    } else {
        out.comment("the value is untouched: still half precision, still addressed in elements");
        out.line("v_add_u32 v23, s23, v5");
        out.line("v_lshlrev_b32 v23, 1, v23");
        out.line("v_cvt_f16_f32 v4, v4");
        out.line("global_store_short v23, v4, s[6:7]");
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// **The device's real-time clock, written to a slot** (TF-P02-095 S16, diagnostic): one wave
/// reads the 100 MHz `REALTIME` counter through `s_sendmsg_rtn_b64` and stores it at `slot · 8`
/// bytes into a buffer, so a plan with a stamp before each barrier dispatch says when every
/// dispatch group ended, on the device, without a submission of its own. Every lane stores the
/// same eight bytes at the same address.
pub fn stamp() -> String {
    let mut out = Source::new(
        "stamp_gfx1201_v1.s",
        "Project-owned gfx1201 diagnostic stamp: one wave reads the device's 100 MHz real-time counter and stores it into the slot the host names, so a pass is timed on the device between its dispatches.",
    );
    // s[4:5] the stamps, s6 the slot
    out.line("s_load_dwordx2 s[4:5], s[0:1], 0x0");
    out.line("s_load_dword s6, s[0:1], 0x8");
    out.line("s_sendmsg_rtn_b64 s[8:9], sendmsg(MSG_RTN_GET_REALTIME)");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_lshl_b32 s6, s6, 3");
    out.line("v_mov_b32 v0, s6");
    out.line("v_mov_b32 v1, s8");
    out.line("v_mov_b32 v2, s9");
    out.line("global_store_dwordx2 v0, v[1:2], s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}
