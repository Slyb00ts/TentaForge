// =============================================================================
// File: norm_row.rs
// Description: One workgroup of two hundred and fifty-six threads per row, over a width the host passes rather than one compiled in, in two shapes: root-mean-square against a weight vector, and the plain length norm whose divisor is clamped from below.
// Example: kernel-forge rms-row backends/amd/asm/rms_row_gfx1201_v1.s
// =============================================================================

use crate::asm::Source;

/// The negation of `log2(e)`, which turns `exp(-x)` into the base-two exponent the hardware has.
const LOG2E_NEGATED: &str = "0xbfb8aa3b";

const THREADS: usize = 256;
const WAVES: usize = THREADS / 32;
/// The half-precision form the matrix products read, when the caller asks for it: a second pass
/// over the same row would cost a dispatch and a round trip through memory for a conversion this
/// pass already has the values for.
///
/// Two shapes of this pass were written and reverted. Writing the lane-major tile a prompt's
/// products read: one workgroup owns one row, and a row reaches sixteen bytes of every two hundred
/// and fifty-six of that tile, so the store scatters and the prompt goes `1302 -> 1113 t/s`.
/// Issuing four whole passes over the row before waiting on any of them: it needs ninety-six
/// registers, and a prompt runs two hundred and fifty-six workgroups of this pass, so it goes
/// `1308 -> 1280 t/s` for `+0.09 t/s` of continuation.
///
/// **The batched step's products read a tile, and since `TF-P02-063` this pass can write one.**
/// The scatter above was a prompt's: two hundred and fifty-six workgroups each reaching sixteen
/// bytes of every two hundred and fifty-six. A batched step runs sixteen of them over a hundred
/// and sixty kilobytes, and what it was paying for instead was the conversion pass it needed
/// because this one could not write the tile: a dispatch and a barrier, about fifteen microseconds
/// of a drained board, a hundred and thirty-two times a step. A lane owns four consecutive columns
/// and `HALF_LANE_ORDER` keeps those inside one eight-byte half of a lane's slot, so the tile
/// store is the same `dwordx2` the flat one is, at a different address: `tile_address` below.
fn half_form(out: &mut Source, bank: u32, mx: bool) {
    out.line("s_cmp_eq_u32 s21, 0");
    out.line("s_cbranch_scc1 .Lnohalf");
    if mx {
        out.comment(
            "the per-token E4M3 form writes nothing here: it meets the row's maximum of the",
        );
        out.comment(
            "halves this pass would write, and writes them in a third pass ([`fp8_half_form`])",
        );
        out.line(&format!("s_cmp_lt_u32 s50, {FP8_MODE}"));
        out.line("s_cbranch_scc1 .Lnotfp8");
        for index in 0..4 {
            out.line(&format!("v_cvt_f16_f32 v25, v{}", bank + index));
            out.line("v_cvt_f32_f16 v25, v25");
            out.line(&format!(
                "v_maximum_f32 v{FP8_MAXIMUM}, |v25|, v{FP8_MAXIMUM}"
            ));
        }
        out.comment(
            "the codes forms write a half form too, for the planes kept on the checkpoint's",
        );
        out.comment("MXFP4 quantization: the plain halves (mode 3), or their MXFP4 form (mode 4)");
        out.line(&format!("s_cmp_eq_u32 s50, {FP8_CODES_MODE}"));
        out.line("s_cbranch_scc1 .Lplainhalf");
        out.line(&format!("s_cmp_eq_u32 s50, {FP8_CODES_MX_MODE}"));
        out.line("s_cbranch_scc1 .Lmxhalf");
        out.line("s_branch .Lnohalf");
        out.label(".Lnotfp8");
        out.line("s_cmp_eq_u32 s50, 0");
        out.line("s_cbranch_scc1 .Lplainhalf");
        out.label(".Lmxhalf");
        mx_half_form(out, bank);
        half_store(out, 3, "mx");
        out.line("s_branch .Lnohalf");
        out.label(".Lplainhalf");
    }
    out.line(&format!("v_cvt_f16_f32 v25, v{bank}"));
    out.line(&format!("v_cvt_f16_f32 v26, v{}", bank + 2));
    out.line(&format!("v_cvt_f16_f32 v27, v{}", bank + 1));
    out.line(&format!("v_cvt_f16_f32 v28, v{}", bank + 3));
    out.line("v_pack_b32_f16 v29, v25, v26");
    out.line("v_pack_b32_f16 v30, v27, v28");
    out.comment("the half form lands where the row it belongs to lands, not at the offset inside");
    out.comment("it: a per-head normalization writes its own head's slice of the token");
    half_store(out, 3, "");
    out.label(".Lnohalf");
}

/// **The half form with the W4A4 profile's MXFP4 activation quantization folded in**
/// (TF-P02-095 S17, `s50` nonzero): what `mx_quantize_half` leaves in the half form this pass
/// writes, in the same pass. A thread holds four consecutive columns of its row, so the eight
/// threads of an aligned group of eight lanes hold one 32-element block: each of the four values is
/// narrowed as the plain half form narrows it and widened back exactly, the block's largest
/// magnitude is met across the eight lanes (`row_xmask` 1, 2 and 4, a maximum, so the order does not
/// matter), and each value is rounded by `mx_quantize::write`'s instructions in its order, then
/// packed by its narrowing (`v_cvt_pk_rtz_f16_f32`) into `v[29:30]` in the plain form's slots.
fn mx_half_form(out: &mut Source, bank: u32) {
    let value = |index: u32| 40 + index;
    for index in 0..4 {
        out.line(&format!("v_cvt_f16_f32 v25, v{}", bank + index));
        out.line(&format!("v_cvt_f32_f16 v{}, v25", value(index)));
    }
    out.line("v_mov_b32 v44, 0");
    for index in 0..4 {
        out.line(&format!("v_maximum_f32 v44, |v{}|, v44", value(index)));
    }
    for mask in [1, 2, 4] {
        out.line(&format!("v_maximum_f32 v44, v44, v44 row_xmask:{mask}"));
    }
    out.line("v_add_u32 v44, 0x200000, v44");
    out.line("v_bfe_u32 v44, v44, 23, 8");
    out.line("v_subrev_nc_u32 v44, 129, v44");
    out.line("v_max_i32 v44, 0xffffff81, v44");
    out.line("v_add_u32 v45, 127, v44");
    out.line("v_lshlrev_b32 v45, 23, v45");
    out.line("v_sub_nc_u32 v46, 127, v44");
    out.line("v_lshlrev_b32 v46, 23, v46");
    out.line("s_mov_b32 s51, 0x80000000");
    for index in 0..4 {
        let x = value(index);
        out.line(&format!("v_mul_f32 v27, v46, |v{x}|"));
        out.line("v_add_f32 v28, v27, v27");
        out.line("v_rndne_f32 v28, v28");
        out.line("v_mul_f32 v28, 0.5, v28");
        out.line("v_rndne_f32 v29, v27");
        out.line("v_mul_f32 v30, 0.5, v27");
        out.line("v_rndne_f32 v30, v30");
        out.line("v_add_f32 v30, v30, v30");
        out.line("v_minimum_f32 v30, 0x40c00000, v30");
        out.line("v_cmp_gt_f32 vcc_lo, 4.0, v27");
        out.line("v_cndmask_b32 v30, v30, v29, vcc_lo");
        out.line("v_cmp_gt_f32 vcc_lo, 2.0, v27");
        out.line("v_cndmask_b32 v30, v30, v28, vcc_lo");
        out.line("v_mul_f32 v30, v45, v30");
        out.line(&format!("v_and_b32 v47, s51, v{x}"));
        out.line("v_cmp_neq_f32 vcc_lo, 0, v30");
        out.line("v_cndmask_b32 v47, 0, v47, vcc_lo");
        out.line(&format!("v_or_b32 v{x}, v30, v47"));
    }
    out.line(&format!(
        "v_cvt_pk_rtz_f16_f32 v29, v{}, v{}",
        value(0),
        value(2)
    ));
    out.line(&format!(
        "v_cvt_pk_rtz_f16_f32 v30, v{}, v{}",
        value(1),
        value(3)
    ));
}

/// **The value of [`MX_ARGUMENT`] that asks for the per-token E4M3 half form** (TF-P02-104, the
/// `decode-activation` FP8 option, slice S2-1): the half form the pass would write, rounded to E4M3
/// under the row's scale `max |h| / 448` and written back as the halves of the dequantized values —
/// what `Fp8QuantizeHalf` (`mx_quantize::write_fp8`) leaves after the plain half form, bit for bit.
/// One workgroup is the token's whole row, so its maximum is met in the workgroup.
pub const FP8_MODE: u32 = 2;
/// **The value of [`MX_ARGUMENT`] that asks for the codes form** (TF-P02-104 S2-2b, the narrow W4A8
/// products' producer): the plain half form, and then the row's E4M3 codes under the same scale, as
/// `Fp8QuantizeHalf`'s codes form writes them from those halves, into the narrow products' tile at
/// [`FP8_CODES_ARGUMENT`] (the row is token `t` of its tile, `t` the workgroup) and the scale at
/// [`FP8_SCALES_ARGUMENT`] word `t`.
pub const FP8_CODES_MODE: u32 = 3;
/// **The codes form with the MXFP4 half form** (TF-P02-104 S2-2b): mode 1's half form (what
/// `MxQuantizeHalf` leaves after the plain one), and the E4M3 codes of the plain halves as
/// [`FP8_CODES_MODE`] writes them: the normalization whose row a narrow W4A8 product and a plane kept on
/// the checkpoint's quantization both read writes both operands in one dispatch.
pub const FP8_CODES_MX_MODE: u32 = 4;
/// Where the codes form reads the E4M3 tile and the token scales.
pub const FP8_CODES_ARGUMENT: usize = 0x70;
pub const FP8_SCALES_ARGUMENT: usize = 0x78;
// one sixteen-byte load reads both
const _: () = assert!(FP8_SCALES_ARGUMENT == FP8_CODES_ARGUMENT + 8);
/// The register a thread's maximum of its halves accumulates in, and the scale and its reciprocal.
const FP8_MAXIMUM: u32 = 60;
const FP8_SCALE: u32 = 61;
const FP8_RECIPROCAL: u32 = 62;

/// **The third pass of the per-token E4M3 half form**: the workgroup's maximum of the halves (the
/// waves' maxima through the group segment at 32, after the sum's eight words), the scale and its
/// reciprocal as `mx_quantize::write_fp8` forms them, then the row read back from the output it has
/// just written, each value narrowed as the plain half form narrows it, widened back, rounded to
/// E4M3 and dequantized by `write_fp8`'s instructions, narrowed to half and stored where the plain
/// form stores it. NaN-propagating throughout (`v_maximum_f32`/`v_minimum_f32`), as `write_fp8`: a NaN
/// half makes the row's scale and every half it writes NaN.
fn fp8_half_form(out: &mut Source) {
    out.line("s_cmp_eq_u32 s21, 0");
    out.line("s_cbranch_scc1 .Lfp8done");
    out.line(&format!("s_cmp_lt_u32 s50, {FP8_MODE}"));
    out.line("s_cbranch_scc1 .Lfp8done");
    out.comment(
        "the row's maximum: a wave's sixteen-lane rows, its two halves, then its eight waves",
    );
    for mask in [1, 2, 4, 8] {
        out.line(&format!(
            "v_maximum_f32 v{FP8_MAXIMUM}, v{FP8_MAXIMUM}, v{FP8_MAXIMUM} row_xmask:{mask} row_mask:0xf bank_mask:0xf"
        ));
    }
    out.line("s_mov_b32 s53, 0x76543210");
    out.line("s_mov_b32 s54, 0xfedcba98");
    out.line(&format!("v_permlanex16_b32 v63, v{FP8_MAXIMUM}, s53, s54"));
    out.line(&format!(
        "v_maximum_f32 v{FP8_MAXIMUM}, v63, v{FP8_MAXIMUM}"
    ));
    out.line("v_lshrrev_b32 v7, 5, v0");
    out.line("v_and_b32 v8, 31, v0");
    out.line("v_lshlrev_b32 v9, 2, v7");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v8");
    out.line("s_and_saveexec_b32 s17, vcc_lo");
    out.line(&format!("ds_store_b32 v9, v{FP8_MAXIMUM} offset:32"));
    out.line("s_mov_b32 exec_lo, s17");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line("v_mov_b32 v11, 0");
    out.line(&format!("v_mov_b32 v{FP8_SCALE}, 0"));
    for wave in 0..WAVES {
        out.line(&format!("ds_load_b32 v13, v11 offset:{}", 32 + wave * 4));
        out.line("s_waitcnt lgkmcnt(0)");
        out.line(&format!("v_maximum_f32 v{FP8_SCALE}, v13, v{FP8_SCALE}"));
    }
    out.comment("the scale, kept from zero, and its reciprocal: write_fp8's three instructions");
    out.line(&format!(
        "v_maximum_f32 v{FP8_SCALE}, 0x0da24260, v{FP8_SCALE}"
    ));
    out.line(&format!(
        "v_mul_f32 v{FP8_SCALE}, {:#010x}, v{FP8_SCALE}",
        (1.0f32 / 448.0).to_bits()
    ));
    out.line(&format!("v_rcp_f32 v{FP8_RECIPROCAL}, v{FP8_SCALE}"));
    out.line(&format!("s_mov_b32 s53, {:#010x}", 448.0f32.to_bits()));
    out.line(&format!("s_mov_b32 s54, {:#010x}", (-448.0f32).to_bits()));
    out.comment(
        "the codes forms: thread zero writes the scale; s55 the token's place in the tile,",
    );
    out.comment("(t / 16) * width * 16 + (t mod 16) * 8, t the workgroup");
    out.line(&format!("s_cmp_lt_u32 s50, {FP8_CODES_MODE}"));
    out.line("s_cbranch_scc1 .Lfp8noscale");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v0");
    out.line("s_and_saveexec_b32 s17, vcc_lo");
    out.line("s_lshl_b32 s18, ttmp9, 2");
    out.line("v_mov_b32 v26, s18");
    out.line(&format!("global_store_dword v26, v{FP8_SCALE}, s[58:59]"));
    out.line("s_mov_b32 exec_lo, s17");
    out.line("s_lshr_b32 s55, ttmp9, 4");
    out.line("s_mul_i32 s55, s55, s10");
    out.line("s_lshl_b32 s55, s55, 4");
    out.line("s_and_b32 s18, ttmp9, 15");
    out.line("s_lshl_b32 s18, s18, 3");
    out.line("s_add_u32 s55, s55, s18");
    out.label(".Lfp8noscale");
    out.comment(
        "the row this workgroup wrote is read back: its stores waited for, the cache dropped",
    );
    out.line("s_wait_storecnt 0x0");
    out.line("global_inv scope:SCOPE_SE");
    out.line("s_mov_b32 s16, 0");
    out.label(".Lfp8pass");
    out.line("v_add_u32 v3, s16, v1");
    out.line("v_cmp_lt_u32 vcc_lo, v3, s10");
    out.line("s_and_saveexec_b32 s17, vcc_lo");
    out.line("v_add_u32 v24, s15, v3");
    out.line("v_lshlrev_b32 v24, 2, v24");
    out.line("global_load_dwordx4 v[16:19], v24, s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    for index in 0..4 {
        let value = 16 + index;
        out.line(&format!("v_cvt_f16_f32 v25, v{value}"));
        out.line(&format!("v_cvt_f32_f16 v{value}, v25"));
        out.line(&format!("v_mul_f32 v{value}, v{FP8_RECIPROCAL}, v{value}"));
        out.line(&format!("v_maximum_f32 v{value}, s54, v{value}"));
        out.line(&format!("v_minimum_f32 v{value}, s53, v{value}"));
    }
    out.line("v_cvt_pk_fp8_f32 v66, v16, v17");
    out.line("v_cvt_pk_fp8_f32 v66, v18, v19 op_sel:[0,0,1]");
    out.comment(
        "the codes forms: the four codes at (c / 8) * 128 + c mod 8 past the token's place",
    );
    out.line(&format!("s_cmp_lt_u32 s50, {FP8_CODES_MODE}"));
    out.line("s_cbranch_scc1 .Lfp8halves");
    out.line("v_lshrrev_b32 v26, 3, v3");
    out.line("v_lshlrev_b32 v26, 7, v26");
    out.line("v_and_b32 v27, 7, v3");
    out.line("v_add3_u32 v26, v26, v27, s55");
    out.line("global_store_dword v26, v66, s[56:57]");
    out.line("s_branch .Lfp8next");
    out.label(".Lfp8halves");
    out.line("v_cvt_pk_f32_fp8 v[64:65], v66 op_sel:[0,0]");
    out.line(&format!("v_mul_f32 v16, v{FP8_SCALE}, v64"));
    out.line(&format!("v_mul_f32 v17, v{FP8_SCALE}, v65"));
    out.line("v_cvt_pk_f32_fp8 v[64:65], v66 op_sel:[1,0]");
    out.line(&format!("v_mul_f32 v18, v{FP8_SCALE}, v64"));
    out.line(&format!("v_mul_f32 v19, v{FP8_SCALE}, v65"));
    out.comment("narrowed and packed in the plain form's slots");
    out.line("v_cvt_f16_f32 v25, v16");
    out.line("v_cvt_f16_f32 v26, v18");
    out.line("v_cvt_f16_f32 v27, v17");
    out.line("v_cvt_f16_f32 v28, v19");
    out.line("v_pack_b32_f16 v29, v25, v26");
    out.line("v_pack_b32_f16 v30, v27, v28");
    half_store(out, 3, "fp8");
    out.label(".Lfp8next");
    out.line("s_mov_b32 exec_lo, s17");
    out.line(&format!("s_add_u32 s16, s16, {}", THREADS * 4));
    out.line("s_cmp_lt_u32 s16, s10");
    out.line("s_cbranch_scc1 .Lfp8pass");
    out.label(".Lfp8done");
}

/// The half-precision form written out of the unrolled pass, which carries its own column.
fn wide_half_form(out: &mut Source, bank: u32, column: u32, step: u32) {
    out.line("s_cmp_eq_u32 s21, 0");
    out.line(&format!("s_cbranch_scc1 .Lnohalfwide{step}"));
    out.line(&format!("v_cvt_f16_f32 v25, v{bank}"));
    out.line(&format!("v_cvt_f16_f32 v26, v{}", bank + 2));
    out.line(&format!("v_cvt_f16_f32 v27, v{}", bank + 1));
    out.line(&format!("v_cvt_f16_f32 v28, v{}", bank + 3));
    out.line("v_pack_b32_f16 v29, v25, v26");
    out.line("v_pack_b32_f16 v30, v27, v28");
    half_store(out, column, &format!("wide{step}"));
    out.label(&format!(".Lnohalfwide{step}"));
}

/// The packed four halves in `v[29:30]` go to the flat row, or to the lane-major tile when the
/// caller declared one.
///
/// The tile puts token `t` of a group of sixteen and column `c` at
/// `(t / 16) * columns * 32 + (c / 8) * 256 + (c % 8) * 2 + (t % 16) * 16` bytes — what
/// `reference_half_activation_tile` spells out, with the eight slots of a lane in
/// `HALF_LANE_ORDER`, which is why four columns from a multiple of four are one contiguous store.
/// Everything that depends on the row alone is `s40`, formed once in the prologue.
fn half_store(out: &mut Source, column: u32, suffix: &str) {
    out.line("s_cmp_eq_u32 s36, 0");
    out.line(&format!("s_cbranch_scc1 .Lflathalf{suffix}"));
    out.line(&format!("v_lshrrev_b32 v31, 3, v{column}"));
    out.line("v_lshlrev_b32 v31, 8, v31");
    out.line(&format!("v_and_b32 v25, 7, v{column}"));
    out.line("v_lshlrev_b32 v25, 1, v25");
    out.line("v_add_u32 v31, v31, v25");
    out.line("v_add_u32 v31, s40, v31");
    out.line("global_store_dwordx2 v31, v[29:30], s[22:23]");
    out.line(&format!("s_branch .Lhalfstored{suffix}"));
    out.label(&format!(".Lflathalf{suffix}"));
    out.line(&format!("v_add_u32 v31, s15, v{column}"));
    out.line("v_lshlrev_b32 v31, 1, v31");
    out.line("global_store_dwordx2 v31, v[29:30], s[22:23]");
    out.label(&format!(".Lhalfstored{suffix}"));
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    /// Root mean square, against a weight vector, with epsilon added to the mean.
    RootMeanSquare,
    /// Plain length, with the divisor clamped from below by epsilon rather than offset by it, and
    /// a constant post-scale the caller folds in.
    Length,
}

/// Whole passes over the row kept in flight at once, for `write_wide`.
///
/// **The wide form is generated and measures nothing, and that null is the point.** A prompt cannot
/// afford its ninety-six registers — `1308 -> 1280 t/s` — so it was built as a second program for
/// the continuation alone, where one workgroup runs and the register file is idle. Continuation:
/// `27.68 -> 27.68 t/s`, twice. What a small normalization costs a step is not its own latency; it
/// is owning a barrier group, about `4.6 us` measured here by withholding the drain, and no amount
/// of making the pass faster removes that. Only removing the pass does.
const UNROLL: usize = 4;
/// Where the host asks the plain weighted form to MXFP4-quantize its half form as it writes it
/// (TF-P02-095 S17), zero for the plain half form: `norm_row_mx_argument` on the host side.
pub const MX_ARGUMENT: usize = 0x68;
/// **Where the host writes the byte offset of a compressed exchange's scales** (TF-P02-095 S19, the
/// lossy decode mode), zero for `f32` partials: the sixteen-token product's E4M3 exchange
/// (`gemm_mxfp4::EXCHANGE_ARGUMENT`), codes at the element's own index, one byte each, and one
/// scale a sixteen elements at `offset + index / 16 * 4`, in both partials.
pub const EXCHANGE_ARGUMENT: usize = 0x64;
/// **The bit of the exchange word that names its operands' forms** (TF-P02-104, the AMD tensor
/// group's BF16 exchange, every group size): bits 0-1 of the word are the first partial's form and
/// bits 2-3 the second's, as the elementwise pass's additions read them (`small::OPERAND_ROUNDED`,
/// an `f32` partial rounded to BF16 as the other cards' were, `small::OPERAND_STORED`, BF16 values
/// two bytes at the element's index, zero an `f32` value), and the two are added in `f32` in that
/// order. The pair's word is `ROUNDED | STORED << 2`. Never beside a scales' offset.
pub const EXCHANGE_FORMS: u32 = 1 << 31;
const BLOCK: usize = THREADS * 4;
const SOURCE: u32 = 48;
const WEIGHT_ADDRESS: u32 = 52;
const INPUT: u32 = 56;
const WEIGHT: u32 = 72;
const COLUMN: u32 = 88;

pub fn write(shape: Shape) -> String {
    body(shape, false, NormGate::Silu)
}

/// **A gate through its logistic alone** (Qwen4-35B-A3B's recurrence, `output_gate_type` sigmoid):
/// [`write`]'s weighted program, the gate's multiplier `sigmoid(g)` where the hybrid's is
/// `g * sigmoid(g)`. Every other instruction is [`write`]'s.
pub fn write_sigmoid() -> String {
    body(Shape::RootMeanSquare, false, NormGate::Sigmoid)
}

/// **What a gated normalization multiplies its row by**: the hybrid's `g * sigmoid(g)` (SiLU) or
/// the logistic alone. A program without a gate address reads neither.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum NormGate {
    Silu,
    Sigmoid,
}

/// The gate's multiplier from the logistic in `v[36..40]` of the gate in `v[32..36]`: SiLU
/// multiplies the two, the logistic alone is already there.
fn gate_multiplier(out: &mut Source, gate: NormGate) {
    if gate == NormGate::Sigmoid {
        return;
    }
    for index in 0..4 {
        out.line(&format!(
            "v_mul_f32 v{0}, v{1}, v{0}",
            36 + index,
            32 + index
        ));
    }
}

/// The same program with the passes above in flight, for the caller that runs one workgroup.
pub fn write_wide(shape: Shape) -> String {
    body(shape, true, NormGate::Silu)
}

fn body(shape: Shape, wide: bool, gate: NormGate) -> String {
    // Only the plain weighted form folds an exchange's partials in (the hidden state's own norm).
    let fold = shape == Shape::RootMeanSquare && !wide;
    let mut out = match (shape, wide) {
        (Shape::RootMeanSquare, true) => Source::new(
            "rms_row_wide_gfx1201_v1.s",
            "Project-owned gfx1201 root-mean-square normalization of one row per workgroup, with four whole passes over the row in flight at once. This is the shape a continuation runs: one workgroup, one row, nothing else resident to cover a memory latency.",
        ),
        (Shape::Length, true) => Source::new(
            "l2_row_wide_gfx1201_v1.s",
            "The length normalization in the same shape, kept only so the pair is generated from one source.",
        ),
        (Shape::RootMeanSquare, false) if gate == NormGate::Sigmoid => Source::new(
            "rms_row_sigmoid_gfx1201_v1.s",
            "Project-owned gfx1201 root-mean-square normalization of one row per workgroup, the weighted program with its optional gate through the logistic alone (Qwen4-35B-A3B's recurrence output gate).",
        ),
        (Shape::RootMeanSquare, false) => Source::new(
            "rms_row_gfx1201_v1.s",
            "Project-owned gfx1201 root-mean-square normalization of one row per workgroup, over a width the host passes, against a weight vector. One kernel serves the hidden state, an attention head and a recurrence head.",
        ),
        (Shape::Length, false) => Source::new(
            "l2_row_gfx1201_v1.s",
            "Project-owned gfx1201 length normalization of one row per workgroup. The divisor is clamped from below by epsilon rather than having it added to the sum, which is what the recurrence's query and key normalization is defined to do, and a constant post-scale is folded into the same pass.",
        ),
    };
    // s[4:5] output, s[6:7] input, s[8:9] weight, s10 width, s12 epsilon, s13 inverse width or
    // post-scale, s24 source stride, s25 source base, s26 rows per group, s27 group stride,
    // s[22:23] the optional half-precision output, s[34:35] the optional gate, s36 the columns of
    // the tile the half form goes to when it is a tile, s37 the rows of one token in it
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line("s_load_dwordx4 s[24:27], s[0:1], 0x28");
    out.line("s_load_dwordx2 s[22:23], s[0:1], 0x38");
    out.line("s_load_dwordx2 s[34:35], s[0:1], 0x40");
    out.line("s_load_dwordx2 s[36:37], s[0:1], 0x48");
    if fold {
        out.comment(
            "the pending sum of a tensor-parallel exchange: s[44:45] and s[46:47] are the two",
        );
        out.comment("partials, s48 the rows that carry one; a zero address means no fold");
        out.line("s_load_dwordx4 s[44:47], s[0:1], 0x50");
        out.line("s_load_dword s48, s[0:1], 0x60");
        out.comment("s52: the partials are a compressed exchange, its scales at this offset (S19)");
        out.line(&format!("s_load_dword s52, s[0:1], {EXCHANGE_ARGUMENT:#x}"));
        out.comment("s50: the half form is MXFP4-quantized as it is written (TF-P02-095 S17)");
        out.line(&format!("s_load_dword s50, s[0:1], {MX_ARGUMENT:#x}"));
        out.comment("s[56:57] and s[58:59]: the codes form's E4M3 tile and token scales (S2-2b)");
        out.line(&format!(
            "s_load_dwordx4 s[56:59], s[0:1], {FP8_CODES_ARGUMENT:#x}"
        ));
    }
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_mov_b32 s14, ttmp9");
    if fold {
        out.line("s_cmp_eq_u64 s[44:45], 0");
        out.line("s_cselect_b32 s49, 0, 1");
        out.line("s_cmp_ge_u32 s14, s48");
        out.line("s_cselect_b32 s49, 0, s49");
    }
    out.line("s_mul_i32 s15, s14, s10");
    out.line("s_mul_i32 s28, s14, s24");
    out.line("s_add_u32 s28, s25, s28");
    out.line("s_cmp_eq_u32 s24, 0");
    out.line("s_cselect_b32 s28, s15, s28");
    out.comment("Rows that belong to a group whose stride differs from the row stride — the heads");
    out.comment("of one token inside a chunk, whose blocks are contiguous but whose tokens are a");
    out.comment("channel span apart — need both, and are normalized where they lie.");
    out.line("s_cmp_eq_u32 s26, 0");
    out.line("s_cbranch_scc1 .Lplain");
    out.divide("s14", "s26", 32, 34, 30);
    out.line("v_readfirstlane_b32 s29, v32");
    out.line("v_readfirstlane_b32 s30, v34");
    out.line("s_mul_i32 s28, s29, s27");
    out.line("s_mul_i32 s31, s30, s10");
    out.line("s_add_u32 s28, s31, s28");
    out.line("s_add_u32 s28, s25, s28");
    out.line("s_mov_b32 s15, s28");
    out.label(".Lplain");
    out.comment("A tile's rows are plain rows, `s37` of them to a token: the token and the head");
    out.comment("this row is come apart here, and the part of the tile address that is theirs");
    out.comment("alone is formed once.");
    out.line("s_cmp_eq_u32 s36, 0");
    out.line("s_cbranch_scc1 .Lnotile");
    out.divide("s14", "s37", 32, 34, 30);
    out.line("v_readfirstlane_b32 s38, v32");
    out.line("v_readfirstlane_b32 s39, v34");
    out.line("s_lshr_b32 s40, s38, 4");
    out.line("s_mul_i32 s40, s40, s36");
    out.line("s_lshl_b32 s40, s40, 5");
    out.line("s_and_b32 s41, s38, 15");
    out.line("s_lshl_b32 s41, s41, 4");
    out.line("s_add_u32 s40, s40, s41");
    out.line("s_mul_i32 s41, s39, s10");
    out.line("s_lshl_b32 s41, s41, 5");
    out.line("s_add_u32 s40, s40, s41");
    out.label(".Lnotile");
    out.line("v_lshlrev_b32 v1, 2, v0");
    out.line("v_mov_b32 v2, 0");
    out.line("s_mov_b32 s16, 0");
    out.comment("Four elements to a thread. Every width this model normalizes is a multiple of");
    out.comment("four, and one element to a thread spent both passes waiting on a four-byte load");
    out.comment("that nothing could overlap.");
    out.comment("Holding the whole row in registers across both passes was measured and reverted:");
    out.comment(
        "it left the continuation where it was and cost a prompt `1044 -> 1020 t/s`, which",
    );
    out.comment(
        "is what ninety-six registers do to a pass a prompt runs two hundred and fifty-six",
    );
    out.comment("workgroups of.");
    if wide {
        out.comment("Four whole passes over the row are issued before any of them is waited on;");
        out.comment("what the row has left over after those goes through the masked body below.");
        out.label(".Lsumwide");
        out.line(&format!("s_add_u32 s19, s16, {}", UNROLL * BLOCK));
        out.line("s_cmp_gt_u32 s19, s10");
        out.line("s_cbranch_scc1 .Lsum");
        for step in 0..UNROLL {
            let address = SOURCE + step as u32;
            out.line(&format!("v_add_u32 v{address}, s16, v1"));
            out.line(&format!(
                "v_add_u32 v{address}, {}, v{address}",
                step * BLOCK
            ));
            out.line(&format!("v_add_u32 v{address}, s28, v{address}"));
            out.line(&format!("v_lshlrev_b32 v{address}, 2, v{address}"));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{address}, s[6:7]",
                INPUT + step as u32 * 4,
                INPUT + step as u32 * 4 + 3
            ));
        }
        out.line("s_waitcnt vmcnt(0)");
        for index in 0..UNROLL as u32 * 4 {
            out.line(&format!("v_fmac_f32 v2, v{0}, v{0}", INPUT + index));
        }
        out.line(&format!("s_add_u32 s16, s16, {}", UNROLL * BLOCK));
        out.line("s_branch .Lsumwide");
    }
    out.label(".Lsum");
    out.line("v_add_u32 v3, s16, v1");
    out.line("v_cmp_lt_u32 vcc_lo, v3, s10");
    out.line("s_and_saveexec_b32 s17, vcc_lo");
    out.line("v_add_u32 v4, s28, v3");
    out.line("v_lshlrev_b32 v4, 2, v4");
    out.line("global_load_dwordx4 v[16:19], v4, s[6:7]");
    if fold {
        out.comment("A row that carries the sum of an exchange's two partials takes it here: the");
        out.comment(
            "residual plus the sum of the two, in the order the elementwise pass added them,",
        );
        out.comment("written back so that the next block adds onto it, and then normalized.");
        out.line("s_cmp_eq_u32 s49, 0");
        out.line("s_cbranch_scc1 .Lnofold");
        out.line(&format!(
            "s_bitcmp1_b32 s52, {}",
            EXCHANGE_FORMS.trailing_zeros()
        ));
        out.line("s_cbranch_scc1 .Lfoldforms");
        out.line("s_cmp_eq_u32 s52, 0");
        out.line("s_cbranch_scc0 .Lfoldcompressed");
        out.line("global_load_dwordx4 v[20:23], v4, s[44:45]");
        out.line("global_load_dwordx4 v[32:35], v4, s[46:47]");
        out.line("s_waitcnt vmcnt(0)");
        out.line("s_branch .Lfoldsum");
        out.comment(
            "the BF16 exchange (EXCHANGE_FORMS): each partial's four values in the form its bits",
        );
        out.comment(
            "name, f32, f32 rounded to BF16, or four stored BF16 values at half the offset",
        );
        out.label(".Lfoldforms");
        out.comment(
            "both partials' loads in flight before one wait: s53 the first's form, s54 the",
        );
        out.comment("second's; stored values are read at half the element's offset (v36)");
        out.line("v_lshrrev_b32 v36, 1, v4");
        let operands = [
            ("a", 0, "s[44:45]", 20, "s53", 38),
            (
                "b",
                super::small::OPERAND_B_SHIFT,
                "s[46:47]",
                32,
                "s54",
                42,
            ),
        ];
        for (name, shift, pointer, into, form, halves) in operands {
            out.line(&format!("s_bfe_u32 {form}, s52, {:#x}", (2 << 16) | shift));
            out.line(&format!(
                "s_cmp_eq_u32 {form}, {}",
                super::small::OPERAND_STORED
            ));
            out.line(&format!("s_cbranch_scc1 .Lfoldstored_{name}"));
            out.line(&format!(
                "global_load_dwordx4 v[{into}:{}], v4, {pointer}",
                into + 3
            ));
            out.line(&format!("s_branch .Lfoldissued_{name}"));
            out.label(&format!(".Lfoldstored_{name}"));
            out.line(&format!(
                "global_load_dwordx2 v[{halves}:{}], v36, {pointer}",
                halves + 1
            ));
            out.label(&format!(".Lfoldissued_{name}"));
        }
        out.line("s_waitcnt vmcnt(0)");
        for (name, _, _, into, form, halves) in operands {
            out.line(&format!(
                "s_cmp_eq_u32 {form}, {}",
                super::small::OPERAND_STORED
            ));
            out.line(&format!("s_cbranch_scc1 .Lfoldwiden_{name}"));
            out.line(&format!(
                "s_cmp_eq_u32 {form}, {}",
                super::small::OPERAND_ROUNDED
            ));
            out.line(&format!("s_cbranch_scc0 .Lfoldread_{name}"));
            for index in 0..4 {
                super::exchange_bf16::round_in_place(&mut out, into + index, 40);
            }
            out.line(&format!("s_branch .Lfoldread_{name}"));
            out.label(&format!(".Lfoldwiden_{name}"));
            out.line(&format!("v_lshlrev_b32 v{into}, 16, v{halves}"));
            out.line(&format!("v_and_b32 v{}, 0xffff0000, v{halves}", into + 1));
            out.line(&format!("v_lshlrev_b32 v{}, 16, v{}", into + 2, halves + 1));
            out.line(&format!(
                "v_and_b32 v{}, 0xffff0000, v{}",
                into + 3,
                halves + 1
            ));
            out.label(&format!(".Lfoldread_{name}"));
        }
        out.line("s_branch .Lfoldsum");
        out.comment(
            "a compressed exchange: four E4M3 codes at the element's index in each partial",
        );
        out.comment("and the scale of their sixteen at s52 + index / 16 * 4");
        out.label(".Lfoldcompressed");
        out.line("v_lshrrev_b32 v36, 2, v4");
        out.line("global_load_dword v40, v36, s[44:45]");
        out.line("global_load_dword v41, v36, s[46:47]");
        out.line("v_lshrrev_b32 v37, 6, v4");
        out.line("v_lshlrev_b32 v37, 2, v37");
        out.line("v_add_u32 v37, s52, v37");
        out.line("global_load_dword v38, v37, s[44:45]");
        out.line("global_load_dword v39, v37, s[46:47]");
        out.line("s_waitcnt vmcnt(0)");
        for (codes, into, scale) in [(40, 20, 38), (41, 32, 39)] {
            out.line(&format!(
                "v_cvt_pk_f32_fp8_e64 v[{into}:{}], v{codes}",
                into + 1
            ));
            out.line(&format!(
                "v_cvt_pk_f32_fp8_e64 v[{}:{}], v{codes} op_sel:[1,0]",
                into + 2,
                into + 3
            ));
            for index in 0..4 {
                out.line(&format!("v_mul_f32 v{0}, v{scale}, v{0}", into + index));
            }
        }
        out.label(".Lfoldsum");
        for index in 0..4 {
            out.line(&format!(
                "v_add_f32 v{0}, v{0}, v{1}",
                20 + index,
                32 + index
            ));
        }
        for index in 0..4 {
            out.line(&format!(
                "v_add_f32 v{0}, v{0}, v{1}",
                16 + index,
                20 + index
            ));
        }
        out.line("global_store_dwordx4 v4, v[16:19], s[6:7]");
        out.label(".Lnofold");
    }
    out.line("s_waitcnt vmcnt(0)");
    for index in 0..4 {
        out.line(&format!("v_fmac_f32 v2, v{0}, v{0}", 16 + index));
    }
    out.line("s_mov_b32 exec_lo, s17");
    out.line(&format!("s_add_u32 s16, s16, {}", THREADS * 4));
    out.line("s_cmp_lt_u32 s16, s10");
    out.line("s_cbranch_scc1 .Lsum");
    if fold {
        out.comment(
            "the second pass reads the row back, and what this wave wrote has to be what it",
        );
        out.comment("reads: the stores are waited for and the vector cache is dropped");
        out.line("s_cmp_eq_u32 s49, 0");
        out.line("s_cbranch_scc1 .Lnoinvalidate");
        out.line("s_wait_storecnt 0x0");
        out.line("global_inv scope:SCOPE_SE");
        out.label(".Lnoinvalidate");
    }
    out.comment("across the wave, then across the workgroup");
    for shift in [1, 2, 4, 8] {
        out.line(&format!(
            "v_add_f32 v2, v2, v2 row_shr:{shift} bound_ctrl:0"
        ));
    }
    out.line("v_readlane_b32 s18, v2, 15");
    out.line("v_mov_b32 v6, s18");
    out.line("v_add_f32 v2, v2, v6");
    out.line("v_readlane_b32 s18, v2, 31");
    out.line("v_lshrrev_b32 v7, 5, v0");
    out.line("v_and_b32 v8, 31, v0");
    out.line("v_lshlrev_b32 v9, 2, v7");
    out.line("v_mov_b32 v10, s18");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v8");
    out.line("s_and_saveexec_b32 s17, vcc_lo");
    out.line("ds_store_b32 v9, v10");
    out.line("s_mov_b32 exec_lo, s17");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line("v_mov_b32 v11, 0");
    out.line("v_mov_b32 v12, 0");
    for wave in 0..WAVES {
        out.line(&format!("ds_load_b32 v13, v11 offset:{}", wave * 4));
        out.line("s_waitcnt lgkmcnt(0)");
        out.line("v_add_f32 v12, v12, v13");
    }
    match shape {
        Shape::RootMeanSquare => {
            out.line("v_mul_f32 v12, s13, v12");
            out.line("v_add_f32 v12, s12, v12");
            out.line("v_sqrt_f32 v12, v12");
            out.line("v_rcp_f32 v14, v12");
        }
        Shape::Length => {
            out.line("v_sqrt_f32 v12, v12");
            out.line("v_max_f32 v12, s12, v12");
            out.line("v_rcp_f32 v14, v12");
            out.line("s_nop 1");
            out.comment("the recurrence scales its query by one over the square root of the state");
            out.comment("width, which is a constant folded here rather than into a second pass");
            out.line("v_mul_f32 v14, s13, v14");
        }
    }
    out.comment("pass two: scale, and for the weighted shape apply the weight");
    out.line("s_mov_b32 s16, 0");
    if fold {
        out.line(&format!("v_mov_b32 v{FP8_MAXIMUM}, 0"));
    }
    out.line("s_cmp_eq_u64 s[22:23], 0");
    out.line("s_cselect_b32 s21, 0, 1");
    out.line("s_cmp_eq_u64 s[34:35], 0");
    out.line("s_cselect_b32 s33, 0, 1");
    if wide {
        out.comment("The same four passes in flight on the way back out. A gated normalization");
        out.comment("keeps to the body below, which is the only one that reads a gate.");
        out.label(".Lscalewide");
        if shape == Shape::RootMeanSquare {
            out.line("s_cmp_eq_u64 s[8:9], 0");
            out.line("s_cbranch_scc1 .Lscale");
        }
        out.line("s_cmp_eq_u32 s33, 0");
        out.line("s_cbranch_scc0 .Lscale");
        out.line(&format!("s_add_u32 s19, s16, {}", UNROLL * BLOCK));
        out.line("s_cmp_gt_u32 s19, s10");
        out.line("s_cbranch_scc1 .Lscale");
        for step in 0..UNROLL as u32 {
            let (address, column) = (SOURCE + step, COLUMN + step);
            out.line(&format!("v_add_u32 v{column}, s16, v1"));
            out.line(&format!(
                "v_add_u32 v{column}, {}, v{column}",
                step as usize * BLOCK
            ));
            out.line(&format!("v_add_u32 v{address}, s28, v{column}"));
            out.line(&format!("v_lshlrev_b32 v{address}, 2, v{address}"));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{address}, s[6:7]",
                INPUT + step * 4,
                INPUT + step * 4 + 3
            ));
            if shape == Shape::RootMeanSquare {
                let weight = WEIGHT_ADDRESS + step;
                out.line(&format!("v_lshlrev_b32 v{weight}, 2, v{column}"));
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{weight}, s[8:9]",
                    WEIGHT + step * 4,
                    WEIGHT + step * 4 + 3
                ));
            }
        }
        out.line("s_waitcnt vmcnt(0)");
        for step in 0..UNROLL as u32 {
            let (address, column) = (SOURCE + step, COLUMN + step);
            for index in 0..4 {
                let value = INPUT + step * 4 + index;
                out.line(&format!("v_mul_f32 v{value}, v14, v{value}"));
                if shape == Shape::RootMeanSquare {
                    out.line(&format!(
                        "v_mul_f32 v{value}, v{}, v{value}",
                        WEIGHT + step * 4 + index
                    ));
                }
            }
            out.line(&format!("v_add_u32 v{address}, s15, v{column}"));
            out.line(&format!("v_lshlrev_b32 v{address}, 2, v{address}"));
            out.line(&format!(
                "global_store_dwordx4 v{address}, v[{}:{}], s[4:5]",
                INPUT + step * 4,
                INPUT + step * 4 + 3
            ));
            wide_half_form(&mut out, INPUT + step * 4, column, step);
        }
        out.line(&format!("s_add_u32 s16, s16, {}", UNROLL * BLOCK));
        out.line("s_branch .Lscalewide");
    }
    out.label(".Lscale");
    out.line("v_add_u32 v3, s16, v1");
    out.line("v_cmp_lt_u32 vcc_lo, v3, s10");
    out.line("s_and_saveexec_b32 s17, vcc_lo");
    out.line("v_add_u32 v4, s28, v3");
    out.line("v_lshlrev_b32 v4, 2, v4");
    out.line("v_add_u32 v24, s15, v3");
    out.line("v_lshlrev_b32 v24, 2, v24");
    out.line("global_load_dwordx4 v[16:19], v4, s[6:7]");
    if shape == Shape::RootMeanSquare {
        for register in 20..24 {
            out.line(&format!("v_mov_b32 v{register}, 1.0"));
        }
        out.line("s_cmp_eq_u64 s[8:9], 0");
        out.line("s_cbranch_scc1 .Lunitweight");
        out.line("v_lshlrev_b32 v15, 2, v3");
        out.line("global_load_dwordx4 v[20:23], v15, s[8:9]");
        out.label(".Lunitweight");
    }
    out.line("s_waitcnt vmcnt(0)");
    for index in 0..4 {
        out.line(&format!("v_mul_f32 v{0}, v14, v{0}", 16 + index));
        if shape == Shape::RootMeanSquare {
            out.line(&format!(
                "v_mul_f32 v{0}, v{1}, v{0}",
                16 + index,
                20 + index
            ));
        }
    }
    out.comment(
        "A gated normalization is this pass with one more multiplier: the gate through its",
    );
    out.comment("own logistic, times what the norm produced. A second dispatch over the same row");
    out.comment("would cost a launch and a round trip for four instructions of work.");
    out.line("s_cmp_eq_u32 s33, 0");
    out.line("s_cbranch_scc1 .Lnogate");
    out.line("global_load_dwordx4 v[32:35], v4, s[34:35]");
    out.line("s_waitcnt vmcnt(0)");
    for index in 0..4 {
        out.line(&format!(
            "v_mul_f32 v{}, {LOG2E_NEGATED}, v{}",
            36 + index,
            32 + index
        ));
    }
    for index in 0..4 {
        out.line(&format!("v_exp_f32 v{0}, v{0}", 36 + index));
    }
    for index in 0..4 {
        out.line(&format!("v_add_f32 v{0}, 1.0, v{0}", 36 + index));
    }
    for index in 0..4 {
        out.line(&format!("v_rcp_f32 v{0}, v{0}", 36 + index));
    }
    gate_multiplier(&mut out, gate);
    for index in 0..4 {
        out.line(&format!(
            "v_mul_f32 v{0}, v{1}, v{0}",
            16 + index,
            36 + index
        ));
    }
    out.label(".Lnogate");
    out.line("global_store_dwordx4 v24, v[16:19], s[4:5]");
    half_form(&mut out, 16, fold);
    out.line("s_mov_b32 exec_lo, s17");
    out.line(&format!("s_add_u32 s16, s16, {}", THREADS * 4));
    out.line("s_cmp_lt_u32 s16, s10");
    out.line("s_cbranch_scc1 .Lscale");
    if fold {
        fp8_half_form(&mut out);
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// **Several rows a workgroup, a row's waves its own** (TF-P02-095 S18): the weighted
/// root-mean-square normalization of rows of 128 or 256 elements — a recurrence head's gated norm, an
/// attention head's query or key norm — eight or four rows to a workgroup of 256 threads, one or
/// two waves a row. [`write`]'s program runs one row a workgroup whatever the width, so a prompt's
/// gated norm is a workgroup for every head of every token and seven of its eight waves hold
/// nothing.
///
/// **The same bits as [`write`]'s program.** A thread holds the same four columns of its row, sums
/// their squares in the same order and reduces them across its wave by the same steps; where the
/// one-row program then adds the eight waves' sums in order from zero — the row's own one or two,
/// then zeros, which add exactly — this one adds the row's own in the same order from zero. The
/// scale, the weight and the gate are the same instructions on the same values. Arguments are
/// [`write`]'s; the caller sets no grouped rows, no half form and no tile, and its row count is a
/// multiple of the rows a workgroup takes.
pub fn write_rows() -> String {
    rows_body(NormGate::Silu)
}

/// [`write_rows`] with the gate through its logistic alone ([`write_sigmoid`]'s rows form).
pub fn write_rows_sigmoid() -> String {
    rows_body(NormGate::Sigmoid)
}

fn rows_body(gate: NormGate) -> String {
    let mut out = Source::new(
        if gate == NormGate::Sigmoid {
            "rms_rows_sigmoid_gfx1201_v1.s"
        } else {
            "rms_rows_gfx1201_v1.s"
        },
        if gate == NormGate::Sigmoid {
            "Project-owned gfx1201 root-mean-square normalization of eight rows of 128 or four of 256 per workgroup, the rows program with its optional gate through the logistic alone (Qwen4-35B-A3B's recurrence output gate)."
        } else {
            "Project-owned gfx1201 root-mean-square normalization of eight rows of 128 or four of 256 per workgroup, one or two waves a row, against a weight vector and an optional gate through its logistic. The one-row program's arithmetic per row, in the same order, without the six or seven idle waves a narrow row leaves it."
        },
    );
    out.comment("s[4:5] output, s[6:7] input, s[8:9] weight, s10 width (128 or 256), s12 epsilon,");
    out.comment(
        "s13 inverse width, s24 source stride, s25 source base, s[34:35] the optional gate",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line("s_load_dwordx4 s[24:27], s[0:1], 0x28");
    out.line("s_load_dwordx2 s[34:35], s[0:1], 0x40");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment(
        "a row is s61 waves (one or two), a workgroup 8 / s61 rows: this wave's row and part",
    );
    out.line("v_lshrrev_b32 v7, 5, v0");
    out.line("v_readfirstlane_b32 s60, v7");
    out.line("s_lshr_b32 s61, s10, 7");
    out.line("s_lshr_b32 s62, s61, 1");
    out.line(&format!("s_lshr_b32 s63, {WAVES}, s62"));
    out.line("s_lshr_b32 s64, s60, s62");
    out.line("s_sub_u32 s65, s61, 1");
    out.line("s_and_b32 s65, s60, s65");
    out.line("s_mul_i32 s14, s63, ttmp9");
    out.line("s_add_u32 s14, s14, s64");
    out.line("s_mul_i32 s15, s14, s10");
    out.line("s_mul_i32 s28, s14, s24");
    out.line("s_add_u32 s28, s25, s28");
    out.line("s_cmp_eq_u32 s24, 0");
    out.line("s_cselect_b32 s28, s15, s28");
    out.comment("the thread's four columns of its row, as the one-row program numbers them");
    out.line("v_and_b32 v8, 31, v0");
    out.line("s_lshl_b32 s66, s65, 5");
    out.line("v_add_u32 v1, s66, v8");
    out.line("v_lshlrev_b32 v1, 2, v1");
    out.line("v_mov_b32 v2, 0");
    out.line("v_add_u32 v4, s28, v1");
    out.line("v_lshlrev_b32 v4, 2, v4");
    out.line("global_load_dwordx4 v[16:19], v4, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    for index in 0..4 {
        out.line(&format!("v_fmac_f32 v2, v{0}, v{0}", 16 + index));
    }
    out.comment("across the wave, as the one-row program does");
    for shift in [1, 2, 4, 8] {
        out.line(&format!(
            "v_add_f32 v2, v2, v2 row_shr:{shift} bound_ctrl:0"
        ));
    }
    out.line("v_readlane_b32 s18, v2, 15");
    out.line("v_mov_b32 v6, s18");
    out.line("v_add_f32 v2, v2, v6");
    out.line("v_readlane_b32 s18, v2, 31");
    out.line("v_lshlrev_b32 v9, 2, v7");
    out.line("v_mov_b32 v10, s18");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v8");
    out.line("s_and_saveexec_b32 s17, vcc_lo");
    out.line("ds_store_b32 v9, v10");
    out.line("s_mov_b32 exec_lo, s17");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.comment("the row's own waves' sums, in order, from zero");
    out.line("s_lshl_b32 s67, s64, s62");
    out.line("s_lshl_b32 s67, s67, 2");
    out.line("v_mov_b32 v11, s67");
    out.line("v_mov_b32 v12, 0");
    out.line("ds_load_b32 v13, v11");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_add_f32 v12, v12, v13");
    out.line("s_cmp_eq_u32 s62, 0");
    out.line("s_cbranch_scc1 .Lsummed");
    out.line("ds_load_b32 v13, v11 offset:4");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_add_f32 v12, v12, v13");
    out.label(".Lsummed");
    out.line("v_mul_f32 v12, s13, v12");
    out.line("v_add_f32 v12, s12, v12");
    out.line("v_sqrt_f32 v12, v12");
    out.line("v_rcp_f32 v14, v12");
    out.line("s_cmp_eq_u64 s[34:35], 0");
    out.line("s_cselect_b32 s33, 0, 1");
    out.line("v_add_u32 v24, s15, v1");
    out.line("v_lshlrev_b32 v24, 2, v24");
    out.line("global_load_dwordx4 v[16:19], v4, s[6:7]");
    for register in 20..24 {
        out.line(&format!("v_mov_b32 v{register}, 1.0"));
    }
    out.line("s_cmp_eq_u64 s[8:9], 0");
    out.line("s_cbranch_scc1 .Lunitweight");
    out.line("v_lshlrev_b32 v15, 2, v1");
    out.line("global_load_dwordx4 v[20:23], v15, s[8:9]");
    out.label(".Lunitweight");
    out.line("s_waitcnt vmcnt(0)");
    for index in 0..4 {
        out.line(&format!("v_mul_f32 v{0}, v14, v{0}", 16 + index));
        out.line(&format!(
            "v_mul_f32 v{0}, v{1}, v{0}",
            16 + index,
            20 + index
        ));
    }
    out.line("s_cmp_eq_u32 s33, 0");
    out.line("s_cbranch_scc1 .Lnogate");
    out.line("global_load_dwordx4 v[32:35], v4, s[34:35]");
    out.line("s_waitcnt vmcnt(0)");
    for index in 0..4 {
        out.line(&format!(
            "v_mul_f32 v{}, {LOG2E_NEGATED}, v{}",
            36 + index,
            32 + index
        ));
    }
    for index in 0..4 {
        out.line(&format!("v_exp_f32 v{0}, v{0}", 36 + index));
    }
    for index in 0..4 {
        out.line(&format!("v_add_f32 v{0}, 1.0, v{0}", 36 + index));
    }
    for index in 0..4 {
        out.line(&format!("v_rcp_f32 v{0}, v{0}", 36 + index));
    }
    gate_multiplier(&mut out, gate);
    for index in 0..4 {
        out.line(&format!(
            "v_mul_f32 v{0}, v{1}, v{0}",
            16 + index,
            36 + index
        ));
    }
    out.label(".Lnogate");
    out.line("global_store_dwordx4 v24, v[16:19], s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

#[cfg(test)]
mod row_isolation_tests {
    //! **A row's normalization reads no row but its own**, on the wave interpreter: the gated
    //! per-head norm a prompt's recurrence runs in place over its output, with the rows a pass did not
    //! write holding NaN, answers every written row as it does with those rows holding zeros.
    use super::super::wave::Grid;

    const WIDTH: usize = 128;

    /// Runs `program` in place over `rows` rows of `WIDTH` (`real` of them written, the rest `fill`),
    /// gated, with `workgroups` workgroups; answers every row's bits.
    fn run(program: &str, rows: usize, real: usize, fill: f32, workgroups: u32) -> Vec<u32> {
        const DATA: usize = 4096;
        let bytes = rows * WIDTH * 4;
        let (gate, weight) = (DATA + bytes, DATA + 2 * bytes);
        let mut memory = vec![0_u8; weight + WIDTH * 4];
        let mut put =
            |at: usize, value: u64| memory[at..at + 8].copy_from_slice(&value.to_le_bytes());
        put(0, DATA as u64); // output
        put(8, DATA as u64); // input, in place
        put(16, weight as u64);
        put(24, WIDTH as u64);
        put(
            32,
            u64::from(1e-6_f32.to_bits()) | (u64::from((1.0 / WIDTH as f32).to_bits()) << 32),
        );
        put(0x40, gate as u64);
        for row in 0..rows {
            for column in 0..WIDTH {
                let value = if row < real {
                    ((row * 31 + column * 7) % 97) as f32 / 13.0 - 3.0
                } else {
                    fill
                };
                let at = DATA + (row * WIDTH + column) * 4;
                memory[at..at + 4].copy_from_slice(&value.to_le_bytes());
                let at = gate + (row * WIDTH + column) * 4;
                let g = if row < real {
                    (column % 11) as f32 / 5.0 - 1.0
                } else {
                    fill
                };
                memory[at..at + 4].copy_from_slice(&g.to_le_bytes());
            }
        }
        for column in 0..WIDTH {
            let at = weight + column * 4;
            memory[at..at + 4].copy_from_slice(&(1.0 + column as f32 / 256.0).to_le_bytes());
        }
        let mut grid = Grid::new(memory);
        grid.dispatch(program, super::THREADS, workgroups, 0);
        (0..rows * WIDTH)
            .map(|index| {
                let at = DATA + index * 4;
                u32::from_le_bytes(grid.memory[at..at + 4].try_into().unwrap())
            })
            .collect()
    }

    #[test]
    fn a_rows_normalization_reads_no_other_row() {
        let (rows, real) = (64, 37);
        for (name, program, workgroups) in [
            (
                "rms_row",
                super::write(super::Shape::RootMeanSquare),
                rows as u32,
            ),
            ("rms_rows", super::write_rows(), (rows / 8) as u32),
        ] {
            let zeros = run(&program, rows, real, 0.0, workgroups);
            let nans = run(&program, rows, real, f32::NAN, workgroups);
            assert_eq!(
                zeros[..real * WIDTH],
                nans[..real * WIDTH],
                "{name}: a written row moved with what the unwritten rows hold"
            );
        }
    }
}
