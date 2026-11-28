// =============================================================================
// File: activation.rs
// Description: The two conversions that hand a single token to the matrix products. A prompt is converted into a tile of sixteen columns, because that is what a matrix instruction covers; a continuation has one token, and materialising sixteen copies of it costs sixteen times the activation traffic for the same answer. These write the token itself, in the element order the products consume.
// Example: kernel-forge half-flat backends/amd/asm/half_flat_gfx1201_v1.s
// =============================================================================

use crate::asm::Source;

/// Elements one thread converts, which is half a contraction step and therefore the unit the
/// matrix products read with one instruction.
const PER_THREAD: usize = 8;
const THREADS: usize = 256;

/// The shared opening: which eight elements this thread owns, and whether they exist.
fn preamble(out: &mut Source, count: &str) {
    out.line(&format!(
        "v_lshl_add_u32 v1, ttmp9, {}, v0",
        THREADS.ilog2()
    ));
    out.line(&format!("v_lshlrev_b32 v2, {}, v1", PER_THREAD.ilog2()));
    out.comment("The width need not divide the workgroup, so the tail is masked rather than");
    out.comment("rounded up into whatever follows the buffer.");
    out.line(&format!("v_cmp_gt_u32 vcc_lo, {count}, v2"));
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("s_cbranch_execz .Ldone");
    out.line("v_lshlrev_b32 v3, 2, v2");
    out.line("v_lshlrev_b32 v4, 1, v2");
}

/// The eight converted values, packed in the order a single mask over a packed-nibble word
/// produces, which is the order the matrix products consume.
fn pack(out: &mut Source, first: u32) {
    let order = [0, 2, 1, 3, 4, 6, 5, 7];
    for (slot, element) in order.iter().enumerate() {
        out.line(&format!(
            "v_cvt_f16_f32 v{}, v{}",
            18 + slot,
            first + element
        ));
    }
    for pair in 0..4 {
        out.line(&format!(
            "v_pack_b32_f16 v{}, v{}, v{}",
            26 + pair,
            18 + 2 * pair,
            19 + 2 * pair
        ));
    }
}

pub fn half_flat() -> String {
    let mut out = Source::new(
        "half_flat_gfx1201_v1.s",
        "gfx1201 conversion of one token into the half-precision vector the single-token matrix products read. Each thread owns the eight values one lane reads for half a contraction step, so the store is sixteen contiguous bytes and the token is held once rather than once per column of a tile.",
    );
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dword s8, s[0:1], 0x10");
    out.line("s_waitcnt lgkmcnt(0)");
    preamble(&mut out, "s8");
    out.line("global_load_dwordx4 v[10:13], v3, s[6:7]");
    out.line("global_load_dwordx4 v[14:17], v3, s[6:7] offset:16");
    out.line("s_waitcnt vmcnt(0)");
    pack(&mut out, 10);
    out.line("global_store_dwordx4 v4, v[26:29], s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// **The conversion of flat rows with the MXFP4 activation quantization folded in** (TF-P02-104,
/// the flat rows of a batched step of up to eight rows): `half_flat`'s arguments, grid and loads,
/// then [`mx_quantize_lane`] on the eight values, so every half written is the one `HalfFlat` then
/// `MxQuantizeHalf` write in turn. The count must be a multiple of thirty-two, so a quad is whole
/// or masked whole; several rows of a width of whole blocks are one longer row of blocks.
pub fn half_flat_mx() -> String {
    let mut out = Source::new(
        "half_flat_mx_gfx1201_v1.s",
        "gfx1201 conversion of flat rows into the half-precision vectors the single-token matrix products read, with the dynamic MXFP4 activation quantize-dequantize folded in: half_flat's loads, then Quark's even E8M0 scale and round-half-to-even E2M1 elements over a block of thirty-two held by four lanes, each result exact in half precision.",
    );
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dword s8, s[0:1], 0x10");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_mov_b32 s21, 0x80000000");
    preamble(&mut out, "s8");
    out.line("global_load_dwordx4 v[10:13], v3, s[6:7]");
    out.line("global_load_dwordx4 v[14:17], v3, s[6:7] offset:16");
    out.line("s_waitcnt vmcnt(0)");
    mx_quantize_lane(&mut out);
    out.line("global_store_dwordx4 v4, v[26:29], s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

pub fn silu_half_flat() -> String {
    let mut out = Source::new(
        "silu_half_flat_gfx1201_v1.s",
        "gfx1201 gated activation of one token, written straight into the half-precision vector the single-token matrix products read. The gate through its own logistic times the up projection, in the element order those products consume.",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s12, s[0:1], 0x20");
    out.line("s_waitcnt lgkmcnt(0)");
    preamble(&mut out, "s12");
    out.line("global_load_dwordx4 v[10:13], v3, s[6:7]");
    out.line("global_load_dwordx4 v[14:17], v3, s[6:7] offset:16");
    out.line("global_load_dwordx4 v[30:33], v3, s[8:9]");
    out.line("global_load_dwordx4 v[34:37], v3, s[8:9] offset:16");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("the gate through its own logistic, times the up projection");
    for index in 0..8 {
        out.line(&format!("v_mul_f32 v{}, v{}, s10", 18 + index, 10 + index));
    }
    for index in 0..8 {
        out.line(&format!("v_exp_f32 v{0}, v{0}", 18 + index));
    }
    for index in 0..8 {
        out.line(&format!("v_add_f32 v{0}, s11, v{0}", 18 + index));
    }
    for index in 0..8 {
        out.line(&format!("v_rcp_f32 v{0}, v{0}", 18 + index));
    }
    for index in 0..8 {
        out.line(&format!(
            "v_mul_f32 v{0}, v{0}, v{1}",
            10 + index,
            30 + index
        ));
    }
    for index in 0..8 {
        out.line(&format!(
            "v_mul_f32 v{0}, v{0}, v{1}",
            10 + index,
            18 + index
        ));
    }
    pack(&mut out, 10);
    out.line("global_store_dwordx4 v4, v[26:29], s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// **`mx_quantize::write`'s quantize-dequantize of the eight values `v10..v17` a lane holds, packed
/// into `v[26:29]` in the order the single-token products read** (TF-P02-104): each value narrowed
/// to half precision and widened back exactly (the store and the load a conversion and the
/// quantization make between them), the block's largest magnitude met over the quad of four lanes
/// that holds it, the scale and the three roundings, and the packing `silu_half_flat` packs. `s21`
/// holds the sign mask.
fn mx_quantize_lane(out: &mut Source) {
    out.comment("the narrowing the store made, and the half widened back, exactly");
    for index in 0..8 {
        out.line(&format!("v_cvt_f16_f32 v26, v{}", 10 + index));
        out.line(&format!("v_cvt_f32_f16 v{}, v26", 10 + index));
    }
    out.comment("amax over the block: this lane's eight, then the quad's four lanes");
    out.line("v_mov_b32 v60, 0");
    for index in 0..8 {
        out.line(&format!("v_maximum_f32 v60, |v{}|, v60", 10 + index));
    }
    out.line("v_maximum_f32 v60, v60, v60 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf");
    out.line("v_maximum_f32 v60, v60, v60 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf");
    out.line("v_add_u32 v60, 0x200000, v60");
    out.line("v_bfe_u32 v60, v60, 23, 8");
    out.line("v_subrev_nc_u32 v60, 129, v60");
    out.line("v_max_i32 v60, 0xffffff81, v60");
    out.line("v_add_u32 v61, 127, v60");
    out.line("v_lshlrev_b32 v61, 23, v61");
    out.line("v_sub_nc_u32 v62, 127, v60");
    out.line("v_lshlrev_b32 v62, 23, v62");
    for index in 0..8 {
        let x = 10 + index;
        out.line(&format!("v_mul_f32 v63, v62, |v{x}|"));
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
        out.line(&format!("v_and_b32 v67, s21, v{x}"));
        out.line("v_cmp_neq_f32 vcc_lo, 0, v66");
        out.line("v_cndmask_b32 v67, 0, v67, vcc_lo");
        out.line(&format!("v_or_b32 v{x}, v66, v67"));
    }
    out.comment("packed where silu_half_flat packs them: 0 2, 1 3, 4 6, 5 7");
    let order = [0, 2, 1, 3, 4, 6, 5, 7];
    for pair in 0..4 {
        out.line(&format!(
            "v_cvt_pk_rtz_f16_f32 v{}, v{}, v{}",
            26 + pair,
            10 + order[2 * pair],
            10 + order[2 * pair + 1]
        ));
    }
}

/// **The single-token gated activation with the MXFP4 activation quantization folded in**
/// (TF-P02-104, barrier levers): `silu_half_flat`'s arguments, grid and per-element instructions in
/// the same order, then what `mx_quantize::write` does to the halves it leaves, with the block of
/// thirty-two held by four neighbouring lanes. Each lane narrows its eight values to half precision
/// and widens them back exactly (the store and the load the two programs make between them), the
/// largest magnitude of the block is the maximum of the four lanes' (`v_maximum_f32`, which carries a NaN, over a
/// quad: the maximum does not depend on the order it is taken in), the scale and the three
/// roundings are `mx_quantize`'s, and the packed words land where `silu_half_flat`'s did. Every half
/// written is the one the two programs write in turn. The width must be a multiple of thirty-two,
/// so a quad is whole or masked whole.
pub fn silu_half_flat_mx() -> String {
    let mut out = Source::new(
        "silu_half_flat_mx_gfx1201_v1.s",
        "gfx1201 gated activation of one token with the dynamic MXFP4 activation quantize-dequantize folded in: silu_half_flat's per-element instructions, then Quark's even E8M0 scale and round-half-to-even E2M1 elements over a block of thirty-two held by four lanes, each result exact in half precision, written in the order the single-token matrix products read.",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s12, s[0:1], 0x20");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_mov_b32 s21, 0x80000000");
    preamble(&mut out, "s12");
    out.line("global_load_dwordx4 v[10:13], v3, s[6:7]");
    out.line("global_load_dwordx4 v[14:17], v3, s[6:7] offset:16");
    out.line("global_load_dwordx4 v[30:33], v3, s[8:9]");
    out.line("global_load_dwordx4 v[34:37], v3, s[8:9] offset:16");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("the gate through its own logistic, times the up projection (silu_half_flat's)");
    for index in 0..8 {
        out.line(&format!("v_mul_f32 v{}, v{}, s10", 18 + index, 10 + index));
    }
    for index in 0..8 {
        out.line(&format!("v_exp_f32 v{0}, v{0}", 18 + index));
    }
    for index in 0..8 {
        out.line(&format!("v_add_f32 v{0}, s11, v{0}", 18 + index));
    }
    for index in 0..8 {
        out.line(&format!("v_rcp_f32 v{0}, v{0}", 18 + index));
    }
    for index in 0..8 {
        out.line(&format!(
            "v_mul_f32 v{0}, v{0}, v{1}",
            10 + index,
            30 + index
        ));
    }
    for index in 0..8 {
        out.line(&format!(
            "v_mul_f32 v{0}, v{0}, v{1}",
            10 + index,
            18 + index
        ));
    }
    mx_quantize_lane(&mut out);
    out.line("global_store_dwordx4 v4, v[26:29], s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// Where [`silu_half_flat_fp8`] reads the address of its two words (the token's maximum, then the
/// workgroups' counter), and the count of its workgroups.
pub const FP8_TAIL_ARGUMENT: usize = 0x28;
pub const FP8_GROUPS_ARGUMENT: usize = 0x30;
/// **Where the codes form reads the E4M3 tile and the token's scale** (TF-P02-104 S2-2b, the narrow
/// W4A8 products' producer): with a nonzero tile, the closing workgroup writes the row's E4M3 codes
/// (`Fp8QuantizeHalf`'s codes form of the same halves) into token zero of the tile and the scale into
/// word zero, and leaves the halves as `SiluHalfFlat` wrote them.
pub const FP8_CODES_ARGUMENT: usize = 0x38;
pub const FP8_SCALES_ARGUMENT: usize = 0x40;
const _: () = assert!(FP8_SCALES_ARGUMENT == FP8_CODES_ARGUMENT + 8);

/// **The single-token gated activation with the per-token E4M3 quantize-dequantize folded in**
/// (TF-P02-104, the `decode-activation` FP8 option, slice S2-2): `silu_half_flat`'s arguments, grid,
/// per-element instructions and stores, then each workgroup's largest magnitude of the halves it
/// wrote (a fixed tree of maxima: NaN-propagating, `v_maximum_f32`) into the token's maximum word by an
/// unsigned atomic maximum (a non-negative single's bits order as the single does, and a NaN's above
/// every number, so a NaN carries), and the workgroup that closes the row (the counter, announced after
/// its stores and its maximum land) rounds the whole row in place by `mx_quantize::write_fp8`'s
/// instructions under the scale `max(amax, 1e-30) · (1/448)`, then sets both words back to zero. Every
/// half written is the one `SiluHalfFlat` then `Fp8QuantizeHalf` write, bit for bit (a NaN row: NaN
/// halves in both). No wave leaves early: a lane past the width holds nothing and takes part in the
/// barriers.
pub fn silu_half_flat_fp8() -> String {
    let mut out = Source::new(
        "silu_half_flat_fp8_gfx1201_v1.s",
        "gfx1201 gated activation of one token with the per-token E4M3 quantize-dequantize folded in: silu_half_flat's per-element instructions and stores, the row's largest magnitude met across workgroups by an atomic maximum, and the workgroup that closes the row rounds it to E4M3 under max|x|/448 in place.",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s12, s[0:1], 0x20");
    out.line(&format!(
        "s_load_dwordx2 s[14:15], s[0:1], {FP8_TAIL_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dword s16, s[0:1], {FP8_GROUPS_ARGUMENT:#x}"
    ));
    out.comment("s[28:29] the codes form's E4M3 tile (zero: the halves rounded in place), s[30:31] its scale");
    out.line(&format!(
        "s_load_dwordx4 s[28:31], s[0:1], {FP8_CODES_ARGUMENT:#x}"
    ));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line(&format!(
        "v_lshl_add_u32 v1, ttmp9, {}, v0",
        THREADS.ilog2()
    ));
    out.line(&format!("v_lshlrev_b32 v2, {}, v1", PER_THREAD.ilog2()));
    out.line("v_lshlrev_b32 v3, 2, v2");
    out.line("v_lshlrev_b32 v4, 1, v2");
    out.line("v_mov_b32 v60, 0");
    out.line("s_mov_b32 s20, exec_lo");
    out.line("v_cmp_gt_u32 vcc_lo, s12, v2");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("s_cbranch_execz .Lwritten");
    out.line("global_load_dwordx4 v[10:13], v3, s[6:7]");
    out.line("global_load_dwordx4 v[14:17], v3, s[6:7] offset:16");
    out.line("global_load_dwordx4 v[30:33], v3, s[8:9]");
    out.line("global_load_dwordx4 v[34:37], v3, s[8:9] offset:16");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("the gate through its own logistic, times the up projection (silu_half_flat's)");
    for index in 0..8 {
        out.line(&format!("v_mul_f32 v{}, v{}, s10", 18 + index, 10 + index));
    }
    for index in 0..8 {
        out.line(&format!("v_exp_f32 v{0}, v{0}", 18 + index));
    }
    for index in 0..8 {
        out.line(&format!("v_add_f32 v{0}, s11, v{0}", 18 + index));
    }
    for index in 0..8 {
        out.line(&format!("v_rcp_f32 v{0}, v{0}", 18 + index));
    }
    for index in 0..8 {
        out.line(&format!(
            "v_mul_f32 v{0}, v{0}, v{1}",
            10 + index,
            30 + index
        ));
    }
    for index in 0..8 {
        out.line(&format!(
            "v_mul_f32 v{0}, v{0}, v{1}",
            10 + index,
            18 + index
        ));
    }
    pack(&mut out, 10);
    out.line("global_store_dwordx4 v4, v[26:29], s[4:5]");
    out.comment("this lane's largest magnitude of the eight halves it wrote");
    for pair in 0..4 {
        out.line(&format!("v_cvt_f32_f16 v40, v{}", 26 + pair));
        out.line(&format!("v_lshrrev_b32 v41, 16, v{}", 26 + pair));
        out.line("v_cvt_f32_f16 v41, v41");
        out.line("v_maximum_f32 v60, |v40|, v60");
        out.line("v_maximum_f32 v60, |v41|, v60");
    }
    out.label(".Lwritten");
    out.line("s_mov_b32 exec_lo, s20");
    out.comment("the workgroup's maximum: a wave's rows, its halves, then its eight waves");
    for mask in [1, 2, 4, 8] {
        out.line(&format!(
            "v_maximum_f32 v60, v60, v60 row_xmask:{mask} row_mask:0xf bank_mask:0xf"
        ));
    }
    out.line("s_mov_b32 s22, 0x76543210");
    out.line("s_mov_b32 s23, 0xfedcba98");
    out.line("v_permlanex16_b32 v63, v60, s22, s23");
    out.line("v_maximum_f32 v60, v63, v60");
    out.line("v_lshrrev_b32 v7, 5, v0");
    out.line("v_and_b32 v8, 31, v0");
    out.line("v_lshlrev_b32 v9, 2, v7");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v8");
    out.line("s_and_saveexec_b32 s17, vcc_lo");
    out.line("ds_store_b32 v9, v60");
    out.line("s_mov_b32 exec_lo, s17");
    out.comment("every wave's stores land before the workgroup announces itself");
    out.line("s_wait_storecnt 0x0");
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.comment("thread zero: the maximum, then the counter; the answer goes through local memory");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v0");
    out.line("s_and_saveexec_b32 s17, vcc_lo");
    out.line("v_mov_b32 v11, 0");
    out.line("v_mov_b32 v60, 0");
    for wave in 0..THREADS / 32 {
        out.line(&format!("ds_load_b32 v13, v11 offset:{}", wave * 4));
        out.line("s_wait_dscnt 0x0");
        out.line("v_maximum_f32 v60, v13, v60");
    }
    out.line("global_atomic_max_u32 v11, v60, s[14:15] scope:SCOPE_DEV");
    out.line("s_wait_storecnt 0x0");
    out.line("v_mov_b32 v12, 1");
    out.line("global_atomic_add_u32 v13, v11, v12, s[14:15] offset:4 th:TH_ATOMIC_RETURN scope:SCOPE_DEV");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_add_u32 v13, 1, v13");
    out.line("v_mov_b32 v12, 0");
    out.line("v_cmp_eq_u32 vcc_lo, s16, v13");
    out.line("v_cndmask_b32 v12, 0, 1, vcc_lo");
    out.line("ds_store_b32 v11, v12 offset:32");
    out.line("s_wait_dscnt 0x0");
    out.line("s_mov_b32 exec_lo, s17");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line("v_mov_b32 v11, 0");
    out.line("ds_load_b32 v12, v11 offset:32");
    out.line("s_wait_dscnt 0x0");
    out.line("v_readfirstlane_b32 s18, v12");
    out.line("s_cmp_eq_u32 s18, 0");
    out.line("s_cbranch_scc1 .Ldone");
    out.comment(
        "the workgroup that closed the row: what the others wrote, from the level-two cache",
    );
    out.line("global_inv scope:SCOPE_DEV");
    out.line("global_load_dword v61, v11, s[14:15] scope:SCOPE_DEV");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("both words back to zero for the next row, once every wave has read the maximum");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v0");
    out.line("s_and_saveexec_b32 s17, vcc_lo");
    out.line("v_mov_b32 v12, 0");
    out.line("global_store_dwordx2 v11, v[11:12], s[14:15]");
    out.line("s_mov_b32 exec_lo, s17");
    out.comment("the scale, kept from zero, and its reciprocal: write_fp8's three instructions");
    out.line("v_maximum_f32 v61, 0x0da24260, v61");
    out.line(&format!(
        "v_mul_f32 v61, {:#010x}, v61",
        (1.0f32 / 448.0).to_bits()
    ));
    out.line("v_rcp_f32 v62, v61");
    out.line(&format!("s_mov_b32 s24, {:#010x}", 448.0f32.to_bits()));
    out.line(&format!("s_mov_b32 s25, {:#010x}", (-448.0f32).to_bits()));
    out.comment("the codes form: thread zero writes the token's scale");
    out.line("s_cmp_eq_u64 s[28:29], 0");
    out.line("s_cbranch_scc1 .Lnoscale");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v0");
    out.line("s_and_saveexec_b32 s17, vcc_lo");
    out.line("global_store_dword v11, v61, s[30:31]");
    out.line("s_mov_b32 exec_lo, s17");
    out.label(".Lnoscale");
    out.comment("the row, eight halves a thread a turn, rounded in place (or to codes)");
    out.line("v_lshlrev_b32 v2, 3, v0");
    out.line("s_mov_b32 s19, exec_lo");
    out.label(".Lround");
    out.line("v_cmp_gt_u32 vcc_lo, s12, v2");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("s_cbranch_execz .Lrounded");
    out.line("v_lshlrev_b32 v4, 1, v2");
    out.line("global_load_dwordx4 v[26:29], v4, s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    for pair in 0..4 {
        out.line(&format!("v_cvt_f32_f16 v{}, v{}", 10 + 2 * pair, 26 + pair));
        out.line(&format!(
            "v_lshrrev_b32 v{}, 16, v{}",
            11 + 2 * pair,
            26 + pair
        ));
        out.line(&format!("v_cvt_f32_f16 v{0}, v{0}", 11 + 2 * pair));
    }
    for value in 10..18 {
        out.line(&format!("v_mul_f32 v{value}, v62, v{value}"));
        out.line(&format!("v_maximum_f32 v{value}, s25, v{value}"));
        out.line(&format!("v_minimum_f32 v{value}, s24, v{value}"));
    }
    out.comment(
        "the codes form: the eight codes in contraction order (the halves stand 0 2 1 3 4 6 5 7)",
    );
    out.comment("at (c / 8) * 128 of the tile, token zero's lane");
    out.line("s_cmp_eq_u64 s[28:29], 0");
    out.line("s_cbranch_scc1 .Lhalves");
    out.line("v_cvt_pk_fp8_f32 v66, v10, v12");
    out.line("v_cvt_pk_fp8_f32 v66, v11, v13 op_sel:[0,0,1]");
    out.line("v_cvt_pk_fp8_f32 v67, v14, v16");
    out.line("v_cvt_pk_fp8_f32 v67, v15, v17 op_sel:[0,0,1]");
    out.line("v_lshlrev_b32 v5, 4, v2");
    out.line("global_store_dwordx2 v5, v[66:67], s[28:29]");
    out.line(&format!("v_add_u32 v2, {}, v2", THREADS * PER_THREAD));
    out.line("s_branch .Lround");
    out.label(".Lhalves");
    for quad in 0..2 {
        let first = 10 + 4 * quad;
        out.line(&format!("v_cvt_pk_fp8_f32 v66, v{first}, v{}", first + 1));
        out.line(&format!(
            "v_cvt_pk_fp8_f32 v66, v{}, v{} op_sel:[0,0,1]",
            first + 2,
            first + 3
        ));
        out.line("v_cvt_pk_f32_fp8 v[64:65], v66 op_sel:[0,0]");
        out.line(&format!("v_mul_f32 v{first}, v61, v64"));
        out.line(&format!("v_mul_f32 v{}, v61, v65", first + 1));
        out.line("v_cvt_pk_f32_fp8 v[64:65], v66 op_sel:[1,0]");
        out.line(&format!("v_mul_f32 v{}, v61, v64", first + 2));
        out.line(&format!("v_mul_f32 v{}, v61, v65", first + 3));
    }
    for value in 10..18 {
        out.line(&format!("v_cvt_f16_f32 v{value}, v{value}"));
    }
    for pair in 0..4 {
        out.line(&format!(
            "v_pack_b32_f16 v{}, v{}, v{}",
            26 + pair,
            10 + 2 * pair,
            11 + 2 * pair
        ));
    }
    out.line("global_store_dwordx4 v4, v[26:29], s[4:5]");
    out.line(&format!("v_add_u32 v2, {}, v2", THREADS * PER_THREAD));
    out.line("s_branch .Lround");
    out.label(".Lrounded");
    out.line("s_mov_b32 exec_lo, s19");
    out.label(".Ldone");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// The group segment [`silu_half_flat_fp8`] uses: eight waves' maxima, then the closing flag.
pub const FP8_GROUP_SEGMENT: usize = 64;

/// Tanh-GELU gating into either a flat vector or the lane-major sixteen-token tile.
pub fn gelu_tanh_half() -> String {
    let mut out = Source::new(
        "gelu_tanh_half_gfx1201_v1.s",
        "Project-owned gfx1201 tanh-GELU gate times the up projection, converted to the half-precision matrix operand. The explicit mode selects one flat token or a sixteen-token lane-major tile; the cubic uses single precision and the tanh is evaluated through its logistic identity.",
    );
    for line in [
        "s_load_dwordx8 s[4:11], s[0:1], 0x0",
        "s_load_dwordx4 s[12:15], s[0:1], 0x20",
        "s_load_dword s17, s[0:1], 0x30",
        "s_load_dword s18, s[0:1], 0x34",
        "s_waitcnt lgkmcnt(0)",
        "s_cmp_eq_u32 s18, 0",
        "s_cbranch_scc0 .Ltile",
    ] {
        out.line(line);
    }
    preamble(&mut out, "s15");
    out.line("v_mov_b32 v5, v3");
    out.line("v_mov_b32 v7, v4");
    out.line("s_mov_b32 s13, 1");
    out.line("s_branch .Laddressready");
    out.label(".Ltile");
    for line in [
        "s_lshl_b32 s19, 1, s17",
        "s_add_u32 s19, s19, -1",
        "v_mov_b32 v40, ttmp9",
        "v_lshrrev_b32 v41, s17, v40",
        "v_and_b32 v42, s19, v40",
        "v_mul_lo_u32 v43, s13, v42",
        "v_and_b32 v1, 31, v0",
        "v_lshrrev_b32 v2, 5, v0",
        "v_and_b32 v3, 15, v1",
        "v_lshrrev_b32 v4, 4, v1",
        "v_lshl_add_u32 v5, v41, 4, v3",
        "v_mul_lo_u32 v5, s12, v5",
        "v_lshlrev_b32 v6, 4, v2",
        "v_add_u32 v5, v6, v5",
        "v_lshlrev_b32 v6, 3, v4",
        "v_add_u32 v5, v6, v5",
        "v_lshlrev_b32 v5, 2, v5",
        "v_lshlrev_b32 v6, 9, v43",
        "v_add_u32 v5, v6, v5",
        "v_mul_lo_u32 v7, s14, v41",
        "v_lshlrev_b32 v8, 9, v2",
        "v_add_u32 v7, v8, v7",
        "v_lshlrev_b32 v8, 4, v1",
        "v_add_u32 v7, v8, v7",
        "v_lshlrev_b32 v8, 12, v43",
        "v_add_u32 v7, v8, v7",
    ] {
        out.line(line);
    }
    out.label(".Laddressready");
    out.line("s_mov_b32 s16, 0");
    out.label(".Lstep");
    out.line("global_load_dwordx4 v[10:13], v5, s[6:7]");
    out.line("global_load_dwordx4 v[14:17], v5, s[6:7] offset:16");
    out.line("global_load_dwordx4 v[30:33], v5, s[8:9]");
    out.line("global_load_dwordx4 v[34:37], v5, s[8:9] offset:16");
    out.line("s_waitcnt vmcnt(0)");
    let cubic = format!("{:#010x}", 0.044_715f32.to_bits());
    let factor = format!(
        "{:#010x}",
        ((-2.0f64 * (2.0 / std::f64::consts::PI).sqrt() * std::f64::consts::LOG2_E) as f32)
            .to_bits()
    );
    for index in 0..8 {
        let x = 10 + index;
        let y = 18 + index;
        out.line(&format!("v_mul_f32 v{y}, v{x}, v{x}"));
        out.line(&format!("v_mul_f32 v{y}, v{y}, v{x}"));
        out.line(&format!("v_fma_f32 v{y}, {cubic}, v{y}, v{x}"));
        out.line(&format!("v_mul_f32 v{y}, {factor}, v{y}"));
    }
    for index in 0..8 {
        out.line(&format!("v_exp_f32 v{0}, v{0}", 18 + index));
    }
    for index in 0..8 {
        out.line(&format!("v_add_f32 v{0}, 1.0, v{0}", 18 + index));
    }
    for index in 0..8 {
        out.line(&format!("v_rcp_f32 v{0}, v{0}", 18 + index));
    }
    for index in 0..8 {
        out.line(&format!(
            "v_mul_f32 v{0}, v{0}, v{1}",
            10 + index,
            30 + index
        ));
        out.line(&format!(
            "v_mul_f32 v{0}, v{0}, v{1}",
            10 + index,
            18 + index
        ));
    }
    pack(&mut out, 10);
    out.line("global_store_dwordx4 v7, v[26:29], s[4:5]");
    out.line("v_add_u32 v5, 0x200, v5");
    out.line("v_add_u32 v7, 0x1000, v7");
    out.line("s_add_u32 s16, s16, 1");
    out.line("s_cmp_lt_u32 s16, s13");
    out.line("s_cbranch_scc1 .Lstep");
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}
