// =============================================================================
// File: fp8_channel.rs
// Description: The W8A8 FP8 product of a release's FP8 matrices as released (resident code 199, fp8-e4m3-channel): the per-token E4M3 activation quantizer and the products on v_wmma_f32_16x16x16_fp8_fp8 for a prompt pass (128 rows by 256 tokens) and for a decode step or verify pass (the narrow shapes).
// Example: kernel-forge fp8-channel-t256 backends/amd/asm/fp8_channel_t256_gfx1201_v1.s
// =============================================================================

//! **The definition these programs compute** (TF-P02-139, the release's `W8A8Fp8` path with dynamic
//! per-token activations; `evidence/TF-P02-139/qwen38-27b-nvfp4-fp8-as-released-20261113.md` §8):
//!
//! - **The activation of token `t`** ([`write_activation`]): `a = max_c |x[t, c]|` over the
//!   token's whole row (NaN-propagating, `v_maximum_f32`), `s_t = max(a / 448, FLOOR)` with
//!   [`FLOOR`] `= 1 / (448 · 512)`, and each code `q = e4m3(min(max(x / s_t, -448), 448))`: the
//!   quotient correctly rounded to `f32` (the IEEE division idiom, never `x · (1 / s_t)`), then
//!   to E4M3 nearest even. A NaN element makes `s_t` and every code of its token NaN; a zero row
//!   takes the floor. `x` is the half-precision activation the engine holds.
//! - **The weights** are the release's codes and its per-row scale (`W[r, c] = e4m3(code[r, c]) ·
//!   scale[r]`), resident code 199: rows interleaved in groups of 32, step-major, a step 256 codes
//!   of a row in column order (`(r / 32) · steps · 8192 + step · 8192 + (r % 32) · 256 + c % 256`),
//!   rows padded to 128 with `+0`; then one `f32` scale a stored row at
//!   `stored_rows · columns + 4 · r`, whose address the host hands the product at
//!   [`ROW_SCALES_ARGUMENT`].
//! - **The product** `y[t, r] = (acc · scale[r]) · s_t`, two `f32` products in that order, where
//!   `acc` is one accumulator over the contraction: `acc = wmma(acc, A_g, B_g)` for the
//!   sixteen-value groups `g` in ascending order from `+0`, each `wmma` the matrix unit's own sum of
//!   its sixteen products and `C` (the interpreter's `wave::fp8_wmma_element` models it as the exact
//!   sum rounded once, which the unit answers wherever that sum is exact in every order). With the
//!   accumulate word, `y` is added to what the output holds.
//!
//! **Every product shape computes every row this way**, so a row's bits are the same alone and in
//! any batch, in the prompt product and in each narrow product, and a decode token answers the bits
//! its prompt row would.

use crate::asm::{LoadQueue, Source};

/// Bytes of one tile of the eight-bit activations: thirty-two lanes of eight codes.
pub const TILE_BYTES: usize = 256;
/// Rows one workgroup of the prompt product answers.
pub const GROUP_ROWS: usize = 128;
/// Tokens one workgroup of the prompt product answers.
pub const GROUP_TOKENS: usize = 256;
/// Bytes one 256-column step of a row occupies: its 256 codes.
pub const STEP_BYTES: usize = 256;
/// The group segment the prompt product declares: two slab buffers.
pub const SEGMENT_BYTES: usize = 2 * 8 * 4 * 256;
/// The smallest token scale, `1 / (448 · 512)` rounded once to `f32` (the release's runtime floor).
pub const FLOOR: f32 = 1.0 / (448.0 * 512.0);

/// Where the host writes the token scales among the products' arguments.
pub const TOKEN_SCALES_ARGUMENT: usize = 0x38;
/// Where it writes the address of the rows' `f32` scales (the record's tail).
pub const ROW_SCALES_ARGUMENT: usize = 0x40;
/// Where it writes whether the result is added to what the output holds (the residual stream).
pub const ACCUMULATE_ARGUMENT: usize = 0x50;
/// The mirror's rows (`f32`, or BF16 under `gemm_mxfp4::MIRROR_BF16`) and its address.
pub const MIRROR_ROWS_ARGUMENT: usize = 0x6c;
pub const MIRROR_ARGUMENT: usize = 0x70;
/// The plane's row-group shift (5 for the interleaved record).
pub const GROUP_SHIFT_ARGUMENT: usize = 0x78;
/// **The tokens of a narrow product's tile the output holds**, zero for all of them: a single
/// step's product reads its token as token zero of a sixteen-token tile and stores that one row.
pub const STORED_TOKENS_ARGUMENT: usize = 0x98;

/// Where [`write_activation`] reads its words: `0x00` the half-precision activations, `0x08` the
/// blocks of 32 values of the pass, `0x0c` the blocks a token, `0x10` the tile layout (zero: the
/// row layout), `0x14` the 256-value steps a token, `0x18` the E4M3 tile, `0x20` the token scales.
pub const ACTIVATION_CODES_ARGUMENT: usize = 0x18;
/// The token scales' word, read with the tile's in one sixteen-byte load.
pub const ACTIVATION_SCALES_ARGUMENT: usize = 0x20;
const _: () = assert!(ACTIVATION_SCALES_ARGUMENT == ACTIVATION_CODES_ARGUMENT + 8);
/// Where [`write_activation`] reads a tensor group's gathered maxima (zero: the row's own), and at
/// `0x30` the ranks and at `0x34` the bytes between two ranks' maxima.
pub const ACTIVATION_MAXIMA_ARGUMENT: usize = 0x28;
/// The group segment [`write_activation`] reads and writes.
pub const ACTIVATION_SEGMENT_BYTES: usize = 1_280;

/// **`output = numerator / denominator`, correctly rounded** (the IEEE division idiom): five
/// scratch registers `t..t + 4`, `vcc` clobbered.
fn divide(out: &mut Source, output: usize, numerator: &str, denominator: &str, t: usize) {
    let (t0, t1, t2, t3, t4) = (t, t + 1, t + 2, t + 3, t + 4);
    out.line(&format!(
        "v_div_scale_f32 v{t0}, null, {denominator}, {denominator}, {numerator}"
    ));
    out.line(&format!("v_rcp_f32 v{t1}, v{t0}"));
    out.line(&format!("v_xor_b32 v{t0}, 0x80000000, v{t0}"));
    out.line(&format!("v_fma_f32 v{t2}, v{t0}, v{t1}, 1.0"));
    out.line(&format!("v_fmac_f32 v{t1}, v{t2}, v{t1}"));
    out.line(&format!(
        "v_div_scale_f32 v{t2}, vcc_lo, {numerator}, {denominator}, {numerator}"
    ));
    out.line(&format!("v_mul_f32 v{t3}, v{t2}, v{t1}"));
    out.line(&format!("v_fma_f32 v{t4}, v{t0}, v{t3}, v{t2}"));
    out.line(&format!("v_fmac_f32 v{t3}, v{t4}, v{t1}"));
    out.line(&format!("v_fmac_f32 v{t2}, v{t0}, v{t3}"));
    out.line(&format!("v_div_fmas_f32 v{t0}, v{t2}, v{t1}, v{t3}"));
    out.line(&format!(
        "v_div_fixup_f32 v{output}, v{t0}, {denominator}, {numerator}"
    ));
}

/// **The per-token E4M3 activation quantizer** (the module's first rule): one workgroup of 256
/// threads a token of the pass, over the row layout (a token's blocks one after another) or the
/// tile layout of the half-precision activation (`gemm::reference_half_activation_tile`), as
/// `Fp8QuantizeHalf` reads them. It writes the token's scale and its codes into the E4M3 tile the
/// products read (256 bytes a sixteen-token by sixteen-value tile, a lane's eight codes in
/// contraction order) at the token's tile place whatever layout its halves came in, so a single
/// step's row is the first token of tile zero.
///
/// **A tensor group's row-parallel product** (TF-P02-139, owner decision of 2026-11-13: one token
/// scale over the whole row) names at [`ACTIVATION_MAXIMA_ARGUMENT`] the gathered maxima every
/// card's [`write_maximum`] wrote of its share of the row (`ranks` of them, `stride` bytes apart, one
/// `f32` a token): the token's maximum is then the largest of them, which is the whole row's
/// maximum exactly (a maximum is exact and its order moves no bit), and the scale and codes are one
/// card's.
#[must_use]
pub fn write_activation() -> String {
    quantizer(false)
}

/// **The first half of a tensor group's activation quantization**: each token's largest magnitude
/// over this card's share of the row, written as one `f32` a token at `0x18` and, where `0x20` is
/// nonzero, into the peer's buffer there too. Arguments `0x00` to `0x17` are
/// [`write_activation`]'s.
#[must_use]
pub fn write_maximum() -> String {
    quantizer(true)
}

#[allow(clippy::too_many_lines)]
fn quantizer(maximum: bool) -> String {
    let mut out = if maximum {
        Source::new(
            "fp8_channel_maximum_gfx1201_v1.s",
            "Project-owned gfx1201 first half of a tensor group's FP8 activation quantization (fp8-e4m3-channel, TF-P02-139), one workgroup a token: the token's largest magnitude over this card's share of its row, a NaN-propagating fixed tree, written into this card's buffer and the peer's.",
        )
    } else {
        Source::new(
            "fp8_channel_activation_gfx1201_v1.s",
            "Project-owned gfx1201 per-token E4M3 activation quantizer of the FP8 W8A8 product (fp8-e4m3-channel, TF-P02-139), one workgroup a token: the token's largest magnitude over its whole row (or the largest of a tensor group's gathered maxima), its scale max(max|x| / 448, 1 / (448 * 512)) and each value x / s correctly rounded, clamped to +-448 and rounded to E4M3 nearest even, written into the eight-bit tile the products read.",
        )
    };
    out.comment(
        "s[4:5] activations, s6 blocks, s7 blocks a token, s8 tile layout, s9 steps a token",
    );
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[8:9], s[0:1], 0x10");
    out.comment("s[20:21] the E4M3 tile, s[22:23] the token scales");
    out.line(&format!(
        "s_load_dwordx4 s[20:23], s[0:1], {ACTIVATION_CODES_ARGUMENT:#x}"
    ));
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment(
        "the token t: s10 = t * blocks a token (row), s11 = t / 16 * S, s12 = 16 (t mod 16)",
    );
    out.line("s_mov_b32 s13, ttmp9");
    out.line("s_mul_i32 s10, s13, s7");
    out.line("s_lshr_b32 s11, s13, 4");
    out.line("s_mul_i32 s11, s11, s9");
    out.line("s_and_b32 s12, s13, 15");
    out.line("s_lshl_b32 s12, s12, 4");
    out.line("s_mov_b32 s14, exec_lo");
    if !maximum {
        out.comment("s[24:25] a tensor group's gathered maxima (zero: this row's own), s26 ranks, s27 stride");
        out.line(&format!(
            "s_load_dwordx4 s[24:27], s[0:1], {ACTIVATION_MAXIMA_ARGUMENT:#x}"
        ));
        out.line("s_waitcnt lgkmcnt(0)");
        out.line("s_cmp_eq_u64 s[24:25], 0");
        out.line("s_cbranch_scc0 .Lgathered");
    }
    // the four 16-byte chunks of block v1 into v2..v5 and the block's tile place A into v9
    let address = |out: &mut Source, pass: usize| {
        out.comment("the block's place in the tile layout, A = tile * 512 + 16 (t mod 16): v9");
        out.comment("tile = ((t / 16 * S + b / 8) * 8 + b mod 8) * 2");
        out.line("v_lshrrev_b32 v9, 3, v1");
        out.line("v_add_u32 v9, s11, v9");
        out.line("v_lshlrev_b32 v9, 3, v9");
        out.line("v_and_b32 v10, 7, v1");
        out.line("v_add_u32 v9, v9, v10");
        out.line("v_lshlrev_b32 v9, 10, v9");
        out.line("v_add_u32 v9, s12, v9");
        out.comment("the four 16-byte chunks of the block's halves: v2, v3, v4, v5");
        out.line("s_cmp_eq_u32 s8, 0");
        out.line(&format!("s_cbranch_scc0 .Ltile{pass}"));
        out.line("v_add_u32 v2, s10, v1");
        out.line("v_lshlrev_b32 v2, 6, v2");
        out.line("v_add_u32 v3, 16, v2");
        out.line("v_add_u32 v4, 32, v2");
        out.line("v_add_u32 v5, 48, v2");
        out.line(&format!("s_branch .Laddressed{pass}"));
        out.label(&format!(".Ltile{pass}"));
        out.line("v_mov_b32 v2, v9");
        out.line("v_add_u32 v3, 0x100, v2");
        out.line("v_add_u32 v4, 0x200, v2");
        out.line("v_add_u32 v5, 0x300, v2");
        out.label(&format!(".Laddressed{pass}"));
        for (chunk, address) in [2, 3, 4, 5].into_iter().enumerate() {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{address}, s[4:5]",
                12 + 4 * chunk,
                15 + 4 * chunk
            ));
        }
        out.line("s_waitcnt vmcnt(0)");
        for pair in 0..16 {
            let (low, high) = (28 + 2 * pair, 29 + 2 * pair);
            out.line(&format!("v_cvt_f32_f16 v{low}, v{}", 12 + pair));
            out.line(&format!("v_lshrrev_b32 v{high}, 16, v{}", 12 + pair));
            out.line(&format!("v_cvt_f32_f16 v{high}, v{high}"));
        }
    };

    out.comment("pass one: the largest magnitude of this thread's blocks, v60");
    out.line("v_mov_b32 v60, 0");
    out.line("v_mov_b32 v1, v0");
    out.label(".Lblock0");
    out.line("v_cmp_gt_u32 vcc_lo, s7, v1");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("s_cbranch_execz .Lblocks_done0");
    address(&mut out, 0);
    for value in 0..32 {
        out.line(&format!("v_maximum_f32 v60, |v{}|, v60", 28 + value));
    }
    out.line("v_add_u32 v1, 0x100, v1");
    out.line("s_branch .Lblock0");
    out.label(".Lblocks_done0");
    out.line("s_mov_b32 exec_lo, s14");
    out.comment("the token's maximum: every thread's through the group segment, a fixed tree");
    out.line("v_lshlrev_b32 v6, 2, v0");
    out.line("ds_store_b32 v6, v60");
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line("v_lshrrev_b32 v7, 5, v0");
    out.line("v_readfirstlane_b32 s13, v7");
    out.line("s_cmp_eq_u32 s13, 0");
    out.line("s_cbranch_scc0 .Lreduced");
    out.comment(
        "wave zero: lane l the maximum of threads l, l + 32, ..., l + 224, then of the 32 lanes",
    );
    out.line("v_and_b32 v8, 31, v0");
    out.line("v_lshlrev_b32 v8, 2, v8");
    out.line("v_mov_b32 v61, 0");
    for wave in 0..8 {
        out.line(&format!("ds_load_b32 v63, v8 offset:{}", 128 * wave));
        out.line("s_wait_dscnt 0x0");
        out.line("v_maximum_f32 v61, v63, v61");
    }
    out.line("ds_store_b32 v8, v61 offset:1024");
    out.line("s_wait_dscnt 0x0");
    out.line("v_mov_b32 v8, 0");
    out.line("v_mov_b32 v61, 0");
    for lane in 0..32 {
        out.line(&format!("ds_load_b32 v63, v8 offset:{}", 1024 + 4 * lane));
        out.line("s_wait_dscnt 0x0");
        out.line("v_maximum_f32 v61, v63, v61");
    }
    out.line("ds_store_b32 v8, v61 offset:1152");
    out.line("s_wait_dscnt 0x0");
    out.label(".Lreduced");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line("v_mov_b32 v8, 0");
    out.line("ds_load_b32 v61, v8 offset:1152");
    out.line("s_wait_dscnt 0x0");
    if maximum {
        out.comment("the share's maximum, by thread zero, into this card's buffer and the peer's");
        out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v0");
        out.line("s_and_saveexec_b32 s17, vcc_lo");
        out.line("s_lshl_b32 s18, ttmp9, 2");
        out.line("v_mov_b32 v6, s18");
        out.line("global_store_dword v6, v61, s[20:21]");
        out.line("s_cmp_eq_u64 s[22:23], 0");
        out.line("s_cbranch_scc1 .Lnopeer");
        out.line("global_store_dword v6, v61, s[22:23]");
        out.label(".Lnopeer");
        out.line("s_mov_b32 exec_lo, s17");
        out.line("s_waitcnt vmcnt(0)");
        out.line("s_endpgm");
        return out.finish();
    }
    out.line("s_branch .Lscale");
    out.comment("**The gathered maxima**: the largest of the ranks' maxima of this token, from +0");
    out.label(".Lgathered");
    out.line("v_mov_b32 v61, 0");
    out.line("s_lshl_b32 s18, ttmp9, 2");
    out.line("s_mov_b32 s19, 0");
    out.label(".Lranks");
    out.line("v_mov_b32 v6, s18");
    out.line("global_load_dword v63, v6, s[24:25]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_maximum_f32 v61, v63, v61");
    out.line("s_add_u32 s18, s18, s27");
    out.line("s_add_u32 s19, s19, 1");
    out.line("s_cmp_lt_u32 s19, s26");
    out.line("s_cbranch_scc1 .Lranks");
    out.label(".Lscale");
    out.comment("the scale: max(a / 448, floor), the quotient correctly rounded; a NaN stays NaN");
    out.line(&format!("v_mov_b32 v62, {:#010x}", 448.0f32.to_bits()));
    divide(&mut out, 61, "v61", "v62", 64);
    out.line(&format!(
        "v_maximum_f32 v61, {:#010x}, v61",
        FLOOR.to_bits()
    ));
    out.comment("the token's scale, by thread zero");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v0");
    out.line("s_and_saveexec_b32 s17, vcc_lo");
    out.line("s_lshl_b32 s18, ttmp9, 2");
    out.line("v_mov_b32 v6, s18");
    out.line("global_store_dword v6, v61, s[22:23]");
    out.line("s_mov_b32 exec_lo, s17");
    out.line(&format!("s_mov_b32 s18, {:#010x}", 448.0f32.to_bits()));
    out.line(&format!("s_mov_b32 s19, {:#010x}", (-448.0f32).to_bits()));

    out.comment("pass two: each value x / s, clamped to +-448, as its E4M3 code");
    out.line("v_mov_b32 v1, v0");
    out.label(".Lblock1");
    out.line("v_cmp_gt_u32 vcc_lo, s7, v1");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("s_cbranch_execz .Lblocks_done1");
    address(&mut out, 1);
    out.comment("the codes' place: A / 2");
    out.line("v_lshrrev_b32 v6, 1, v9");
    for value in 28..60 {
        divide(&mut out, value, &format!("v{value}"), "v61", 64);
        out.line(&format!("v_maximum_f32 v{value}, s19, v{value}"));
        out.line(&format!("v_minimum_f32 v{value}, s18, v{value}"));
    }
    out.comment("the codes in contraction order: a chunk's eight halves stand 0 2 1 3 4 6 5 7 in");
    out.comment(
        "both layouts (gemm's HALF_LANE_ORDER), so element k of chunk c is v(28 + 8c + order[k])",
    );
    const ORDER: [usize; 8] = [0, 2, 1, 3, 4, 6, 5, 7];
    for chunk in 0..4 {
        let at = |element: usize| 28 + 8 * chunk + ORDER[element];
        for half in 0..2 {
            let register = 70 + 2 * chunk + half;
            out.line(&format!(
                "v_cvt_pk_fp8_f32 v{register}, v{}, v{}",
                at(4 * half),
                at(4 * half + 1)
            ));
            out.line(&format!(
                "v_cvt_pk_fp8_f32 v{register}, v{}, v{} op_sel:[0,0,1]",
                at(4 * half + 2),
                at(4 * half + 3)
            ));
        }
    }
    for chunk in 0..4 {
        out.line(&format!(
            "global_store_dwordx2 v6, v[{}:{}], s[20:21] offset:{}",
            70 + 2 * chunk,
            71 + 2 * chunk,
            128 * chunk
        ));
    }
    out.line("v_add_u32 v1, 0x100, v1");
    out.line("s_branch .Lblock1");
    out.label(".Lblocks_done1");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// **The prompt product**: a workgroup of eight waves multiplies 128 rows by 256 tokens, wave `w`
/// the 64 rows `(w % 2) * 64` by the 64 tokens `(w / 2) * 64` — four row tiles by four token tiles,
/// sixteen accumulators, sixteen matrix instructions a sixteen-value group and nothing else in the
/// inner loop (the W4A8 prompt product's tiling, `mxfp4_w4a8::write`, with the codes staged as
/// released instead of folded from E2M1).
///
/// Arguments: `0x00` output `f32 [token][row]`, `0x08` weights (the code-199 record), `0x10` the
/// E4M3 activation tile, `0x18` steps, `0x1c` the output row stride, `0x20`/`0x24` the 256-token
/// tiles as a shift and a mask, [`TOKEN_SCALES_ARGUMENT`], [`ROW_SCALES_ARGUMENT`],
/// [`ACCUMULATE_ARGUMENT`], the mirror ([`MIRROR_ROWS_ARGUMENT`], [`MIRROR_ARGUMENT`]: `f32` rows
/// or BF16 values, as the half-precision products'), [`GROUP_SHIFT_ARGUMENT`].
///
/// **The weights.** Each 64-value slab (a quarter of a step) of the 128 rows is staged once through
/// the group segment in fragment order — 256 contiguous bytes a row tile and sixteen-value group,
/// a lane's eight codes where the matrix instruction reads them — by the 256 threads, thread `t`
/// the row `t / 2` and the slab's groups `2 (t % 2)` and `2 (t % 2) + 1`: two sixteen-byte loads
/// of the row's codes, each one group, its first eight codes the lane of the row's tile and its
/// last eight the lane sixteen on. Two slab buffers, one barrier a slab. Loads are never
/// predicated: the plane's rows are a multiple of 128 and a pass a multiple of 256 tokens, which
/// the caller checks.
#[allow(clippy::too_many_lines)]
#[must_use]
pub fn write() -> String {
    const TM: usize = 4;
    const TN: usize = 4;
    const KS: usize = 4;
    const SLAB_BYTES: usize = 8 * KS * 256;
    let acc = |i: usize, jj: usize| 8 + 8 * (i * TN + jj);
    let afrag = |i: usize, ks: usize| 136 + 2 * (i * KS + ks);
    let wfrag = |b: usize, jj: usize| 168 + 8 * b + 2 * jj;
    // a step's codes: slab q, group k of the thread's two
    let codes = |q: usize, k: usize| 184 + 8 * q + 4 * k;
    let (t0, t1, t2, t3) = (216, 217, 218, 219);
    let (store_at, read_at, a_off, wcode) = (220, 221, 222, 223);
    let read_hi = 224;

    let mut out = Source::new(
        "fp8_channel_t256_gfx1201_v1.s",
        "Project-owned gfx1201 FP8 W8A8 prompt product of a release's FP8 matrices as released (resident code 199, fp8-e4m3-channel, TF-P02-139) on v_wmma_f32_16x16x16_fp8_fp8: eight waves multiply 128 rows by 256 tokens, four row tiles by four token tiles a wave; the codes are staged once a 64-value slab through the group segment in fragment order, the E4M3 activations read straight into the matrix operands; each value is one accumulator over the contraction in ascending sixteen-value groups, times its row's scale and then its token's.",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line(&format!(
        "s_load_dwordx2 s[30:31], s[0:1], {TOKEN_SCALES_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dwordx2 s[36:37], s[0:1], {ROW_SCALES_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dword s32, s[0:1], {ACCUMULATE_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dword s25, s[0:1], {GROUP_SHIFT_ARGUMENT:#x}"
    ));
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
    out.comment("the staging row t / 2 and half t % 2, and the row's step-zero codes of its half");
    out.line("v_lshrrev_b32 v5, 1, v0");
    out.line("v_and_b32 v6, 1, v0");
    out.line("v_add_u32 v9, s17, v5");
    out.line("v_lshrrev_b32 v10, s25, v9");
    out.line(&format!("v_mul_lo_u32 v{wcode}, s18, v10"));
    out.line("v_and_b32 v10, s27, v9");
    out.line(&format!("v_mul_u32_u24 v10, {STEP_BYTES}, v10"));
    out.line(&format!("v_add_u32 v{wcode}, v10, v{wcode}"));
    out.line("v_lshlrev_b32 v11, 5, v6");
    out.line(&format!("v_add_u32 v{wcode}, v11, v{wcode}"));
    let mut queue = LoadQueue::default();
    let load_codes = |out: &mut Source| {
        for q in 0..4 {
            for k in 0..2 {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{wcode}, s[6:7] offset:{}",
                    codes(q, k),
                    codes(q, k) + 3,
                    64 * q + 16 * k
                ));
            }
        }
    };
    out.comment("step zero's codes of this thread's half of its four slabs");
    load_codes(&mut out);
    queue.issue("codes", 8);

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
    out.comment("the wave's row tiles 4w..4w+3: two kilobytes on for the third and fourth");
    out.line("s_lshl_b32 s39, s28, 12");
    out.line(&format!("v_add_u32 v{read_at}, s39, v{a_off}"));
    out.line(&format!("v_add_u32 v{read_hi}, 2048, v{read_at}"));
    out.comment("the staging store: row tile r / 16, lane r % 16, the half's two groups at 512 h");
    out.line("v_lshrrev_b32 v11, 4, v5");
    out.line("v_lshlrev_b32 v11, 10, v11");
    out.line("v_and_b32 v12, 15, v5");
    out.line("v_lshl_add_u32 v11, v12, 3, v11");
    out.line("v_lshlrev_b32 v12, 9, v6");
    out.line(&format!("v_add_u32 v{store_at}, v12, v11"));
    out.line("s_add_i32 s24, s10, -1");
    for index in 0..8 * TM * TN {
        out.line(&format!("v_mov_b32 v{}, 0", 8 + index));
    }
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
        out.comment("the slab's two groups of this row: eight codes a lane, two lanes a group");
        for k in 0..2 {
            for half in 0..2 {
                let source = codes(q, k) + 2 * half;
                out.line(&format!(
                    "ds_store_b64 v{store_at}, v[{source}:{}] offset:{}",
                    source + 1,
                    (q % 2) * SLAB_BYTES + k * 256 + half * 128
                ));
            }
        }
        if q == 3 {
            out.comment("the next step's codes, the last step's again on the last");
            out.line("s_cmp_lt_u32 s21, s24");
            out.line("s_cselect_b32 s39, s26, 0");
            out.line(&format!("v_add_u32 v{wcode}, s39, v{wcode}"));
            load_codes(&mut out);
            queue.issue("next codes", 8);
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

    out.comment("each value times its row's scale and then its token's (the last step's codes");
    out.comment("loaded again are in flight into the registers the row scales take)");
    out.line("s_waitcnt vmcnt(0)");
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
    out.line(&format!("v_lshlrev_b32 v{t3}, 2, v{t2}"));
    let factor = |jj: usize, e: usize| 184 + 8 * jj + e;
    for jj in 0..TN {
        for half in 0..2 {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{t3}, s[36:37] offset:{}",
                factor(jj, 4 * half),
                factor(jj, 4 * half) + 3,
                64 * jj + 16 * half
            ));
        }
    }
    out.line("s_waitcnt vmcnt(0)");
    for i in 0..TM {
        for jj in 0..TN {
            for e in 0..8 {
                let target = acc(i, jj) + e;
                out.line(&format!(
                    "v_mul_f32 v{target}, v{target}, v{}",
                    factor(jj, e)
                ));
                out.line(&format!("v_mul_f32 v{target}, v{target}, v{}", 136 + i));
            }
        }
    }
    let address = |out: &mut Source, i: usize| {
        out.line(&format!("v_add_u32 v{t3}, {}, v{t0}", 16 * i));
        out.line(&format!("v_mul_lo_u32 v{t3}, s11, v{t3}"));
        out.line(&format!("v_add_u32 v{t3}, v{t2}, v{t3}"));
        out.line(&format!("v_lshlrev_b32 v{t3}, 2, v{t3}"));
    };
    let store = |out: &mut Source, i: usize| {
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
    };
    out.comment("the result, token major: added to what the output holds when s32 says so");
    out.line("s_cmp_eq_u32 s32, 0");
    out.line("s_cbranch_scc1 .Lstore");
    for i in 0..TM {
        address(&mut out, i);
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
                    "v_add_f32 v{target}, v{target}, v{}",
                    140 + 8 * jj + e
                ));
            }
        }
        store(&mut out, i);
    }
    out.line("s_branch .Lstored");
    out.label(".Lstore");
    for i in 0..TM {
        address(&mut out, i);
        store(&mut out, i);
    }
    out.label(".Lstored");
    out.comment("the mirror holds the tokens below its row count: f32 rows, or BF16 values");
    super::gemm_mxfp4::mirror_block(&mut out, (t1, 225), |out, bf16| {
        for i in 0..TM {
            out.line(&format!("v_add_u32 v{t3}, {}, v{t0}", 16 * i));
            out.line(&format!("v_cmp_gt_u32_e32 vcc_lo, s33, v{t3}"));
            out.line("s_and_saveexec_b32 s39, vcc_lo");
            out.line(&format!("v_mul_lo_u32 v{t3}, s11, v{t3}"));
            out.line(&format!("v_add_u32 v{t3}, v{t2}, v{t3}"));
            out.line(&format!("v_lshlrev_b32 v{t3}, 2, v{t3}"));
            for jj in 0..TN {
                out.line(&format!("v_add_u32 v226, {}, v{t3}", 64 * jj));
                super::gemm_mxfp4::mirror_store(out, acc(i, jj), 226, bf16);
            }
            out.line("s_mov_b32 exec_lo, s39");
        }
    });
    out.label(".Lnomirror");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// **The shape of a decode or verify FP8 product**: `row_waves` waves of sixteen rows each, every
/// wave over all of the workgroup's `token_tiles` sixteen-token tiles.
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

    /// The group segment: two slab buffers.
    #[must_use]
    pub const fn segment_bytes(self) -> usize {
        2 * self.buffer_bytes()
    }

    /// Bytes of a slab's activation tiles one thread stages.
    const fn staged_activation_bytes(self) -> usize {
        1024 * self.token_tiles / self.threads()
    }

    /// The program's file name.
    #[must_use]
    pub fn file(self) -> String {
        format!(
            "fp8_channel_r{}_t{}_gfx1201_v1.s",
            self.rows(),
            self.tokens()
        )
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
/// Sixty-four rows by sixty-four tokens: the verify pass's and a short prompt's shape.
pub const R64_T64: NarrowShape = NarrowShape {
    row_waves: 4,
    token_tiles: 4,
};

/// Slabs of weights and activations a thread has in flight: two 256-value steps.
const NARROW_RING: usize = 8;

/// **The FP8 product of a decode step, a verify pass or a short prompt**: the prompt product's
/// arithmetic ([`write`]) at a narrow shape. Each wave owns sixteen rows over every token of the
/// workgroup; every value is one accumulator over the contraction in ascending steps, slabs and
/// sixteen-value groups, one `v_wmma_f32_16x16x16_fp8_fp8` a group, from the same weight and
/// activation fragments, scaled once at the end by its row's scale and then its token's, so a row
/// answers the prompt product's bits and every narrow shape's.
///
/// **What differs is how the bytes arrive.** Every global load runs two steps ahead in a ring of
/// eight slabs a thread (its two groups' 32 codes of the slab and its share of the slab's
/// activation tiles); the activations are staged through the group segment beside the weights,
/// one barrier a slab. A plane's steps must be even.
///
/// Arguments: [`write`]'s, and [`STORED_TOKENS_ARGUMENT`] the tokens of a tile the output holds.
#[allow(clippy::too_many_lines)]
#[must_use]
pub fn write_narrow(shape: NarrowShape) -> String {
    let (waves, tm) = (shape.row_waves, shape.token_tiles);
    assert!(matches!(waves, 2 | 4) && matches!(tm, 1 | 2 | 4));
    let staged = shape.staged_activation_bytes();
    assert!(matches!(staged, 8 | 16 | 32));
    let act_regs = staged / 4;
    let buffer = shape.buffer_bytes();
    let acc = |i: usize| 16 + 8 * i;
    let wfrag = |b: usize| 48 + 2 * b;
    let afrag = |b: usize, i: usize| 52 + 8 * b + 2 * i;
    let (t0, t1, t2, t3) = (80, 81, 82, 83);
    let (store_w, store_a, read_w, read_a, wcode, acur) = (85, 86, 87, 88, 91, 90);
    let codes = |j: usize, k: usize| 192 + 8 * j + 4 * k;
    let act = |j: usize| 128 + act_regs * j;

    let mut out = Source::new(
        &shape.file(),
        &format!(
            "Project-owned gfx1201 FP8 W8A8 decode, verify and short-prompt product of a release's FP8 matrices as released (resident code 199, fp8-e4m3-channel, TF-P02-139) on v_wmma_f32_16x16x16_fp8_fp8: {waves} waves of sixteen rows each over {} tokens; the prompt product's fragment order and accumulation, every global load two steps ahead in a ring of eight slabs, codes and activations staged through the group segment one barrier a slab.",
            shape.tokens()
        ),
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line(&format!(
        "s_load_dwordx2 s[30:31], s[0:1], {TOKEN_SCALES_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dwordx2 s[36:37], s[0:1], {ROW_SCALES_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dword s32, s[0:1], {ACCUMULATE_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dword s25, s[0:1], {GROUP_SHIFT_ARGUMENT:#x}"
    ));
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
    out.comment("the staging row t / 2 and half t % 2, and its step-zero codes of its half");
    out.line("v_lshrrev_b32 v5, 1, v0");
    out.line("v_and_b32 v6, 1, v0");
    out.line("v_add_u32 v9, s17, v5");
    out.line("v_lshrrev_b32 v10, s25, v9");
    out.line(&format!("v_mul_lo_u32 v{wcode}, s18, v10"));
    out.line("v_and_b32 v10, s27, v9");
    out.line(&format!("v_mul_u32_u24 v10, {STEP_BYTES}, v10"));
    out.line(&format!("v_add_u32 v{wcode}, v10, v{wcode}"));
    out.line("v_lshlrev_b32 v11, 5, v6");
    out.line(&format!("v_add_u32 v{wcode}, v11, v{wcode}"));
    let mut queue = LoadQueue::default();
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

    // the loads of slab `j` of the ring: the half-row's two groups of codes (after moving the
    // cursor to the step at its first slab, except for step zero) and the activation share
    let issue = |out: &mut Source, queue: &mut LoadQueue, j: usize, first: bool, tag: &str| {
        let q = j % 4;
        let mut count = 0;
        if q == 0 && !first {
            out.line(&format!("v_add_u32 v{wcode}, s26, v{wcode}"));
        }
        for k in 0..2 {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{wcode}, s[6:7] offset:{}",
                codes(j, k),
                codes(j, k) + 3,
                64 * q + 16 * k
            ));
            count += 1;
        }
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

    out.comment(
        "the staging stores: row tile r / 16, lane r % 16, the half's groups at 512 h; the activations'",
    );
    out.line("v_lshrrev_b32 v11, 4, v5");
    out.line("v_lshlrev_b32 v11, 10, v11");
    out.line("v_and_b32 v12, 15, v5");
    out.line("v_lshl_add_u32 v11, v12, 3, v11");
    out.line("v_lshlrev_b32 v12, 9, v6");
    out.line(&format!("v_add_u32 v{store_w}, v12, v11"));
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
    for index in 0..8 * tm {
        out.line(&format!("v_mov_b32 v{}, 0", acc(0) + index));
    }

    // slab `j` of the ring: stage it, then (in the loop) load slab `j` two steps on, then multiply
    // it out of the group segment
    let slab = |out: &mut Source, queue: &mut LoadQueue, j: usize, load_ahead: bool| {
        let base = (j % 2) * buffer;
        queue.wait(out, &format!("slab{j}"));
        out.comment(&format!(
            "slab {j}: the row's two groups, eight codes a lane, and the activation share"
        ));
        for k in 0..2 {
            for half in 0..2 {
                let source = codes(j, k) + 2 * half;
                out.line(&format!(
                    "ds_store_b64 v{store_w}, v[{source}:{}] offset:{}",
                    source + 1,
                    base + k * 256 + half * 128
                ));
            }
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

    out.comment("each value times its row's scale and then its token's");
    let (tscale, factor, held) = (|i: usize| 96 + i, |e: usize| 104 + e, 112);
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
    out.line(&format!("v_lshlrev_b32 v{t3}, 2, v{t2}"));
    for half in 0..2 {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{t3}, s[36:37] offset:{}",
            factor(4 * half),
            factor(4 * half) + 3,
            16 * half
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    for i in 0..tm {
        for e in 0..8 {
            let target = acc(i) + e;
            out.line(&format!("v_mul_f32 v{target}, v{target}, v{}", factor(e)));
            out.line(&format!("v_mul_f32 v{target}, v{target}, v{}", tscale(i)));
        }
    }
    let address = |out: &mut Source, i: usize| {
        out.line(&format!("v_add_u32 v{t3}, {}, v{t0}", 16 * i));
        out.line(&format!("v_mul_lo_u32 v{t3}, s11, v{t3}"));
        out.line(&format!("v_add_u32 v{t3}, v{t2}, v{t3}"));
        out.line(&format!("v_lshlrev_b32 v{t3}, 2, v{t3}"));
    };
    let store = |out: &mut Source, i: usize| {
        let source = acc(i);
        out.line(&format!(
            "global_store_dwordx4 v{t3}, v[{source}:{}], s[4:5]",
            source + 3
        ));
        out.line(&format!(
            "global_store_dwordx4 v{t3}, v[{}:{}], s[4:5] offset:16",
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
            out.line(&format!("v_add_f32 v{target}, v{target}, v{}", held + e));
        }
        store(&mut out, i);
        out.line("s_mov_b32 exec_lo, s44");
    }
    out.line("s_branch .Lstored");
    out.label(".Lstore");
    for i in 0..tm {
        held_tokens(&mut out, i);
        address(&mut out, i);
        store(&mut out, i);
        out.line("s_mov_b32 exec_lo, s44");
    }
    out.label(".Lstored");
    out.comment("the mirror holds the tokens below its row count: f32 rows, or BF16 values");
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
    out.finish()
}

#[cfg(test)]
mod tests;
