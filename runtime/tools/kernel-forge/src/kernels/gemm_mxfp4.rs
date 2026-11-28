// =============================================================================
// File: gemm_mxfp4.rs
// Description: The MXFP4 matrix product on half-precision WMMA, the NVFP4 product with the scale path replaced: the four-bit E2M1 code is placed bit for bit into a half-precision number, where it reads as its own value times 2^-14; the E8M0 block scale becomes the single 2^(e-127) by one shift, times 2^14, and is applied by one packed multiply.
// Example: kernel-forge gemm-mxfp4 backends/amd/asm/mxfp4_gemm_f16_gfx1201_v1.s
// =============================================================================

//! **This is `super::gemm_nvfp4` with the scale path replaced, and nothing else** (TF-P02-095). The
//! resident step (`tenta_execution_artifact::relay_mxfp4_step`) is 136 bytes: the eight E8M0 scales
//! of the step's 32-element blocks, then the 128 code bytes in exactly the NVFP4 step's order — for
//! each half of a sixteen-element group's contraction step one dword per group, a lane that carries
//! half `h` reading the sixteen dwords at `8 + 64h`, byte `b` of a dword holding element `b` low and
//! `b + 4` high. So the codes become half-precision pairs by the NVFP4 product's own four
//! instructions a pair, and group `g` of sixteen takes scale `g / 2`.
//!
//! **The scale.** An E8M0 byte `e` is `2^(e − 127)`, which is the single whose bits are `e << 23`
//! (exact for `1 ≤ e ≤ 254`; `e = 0` reads `+0` where the format says `2^-127`). It is multiplied
//! by `S`, which the host passes as `2^14` (an MXFP4 plane's tensor scale is one), rounded to half
//! precision once (to nearest even) and multiplies the eight codes a lane holds. The weight the
//! matrix instruction sees is `E2M1 · 2^-14 · f16(2^(e − 113))`, **exactly `E2M1 · 2^(e − 127)`
//! for `104 ≤ e ≤ 128` and only there**: at `e = 129` the half-precision scale is `2^16`, which
//! rounds to infinity (a zero code then makes NaN), and below 104 the smallest code `0.5` falls
//! under the least subnormal `2^-24`. The transcoder refuses every other scale byte
//! (`tenta_execution_artifact::MXFP4_EXACT_SCALES`, derived from this arithmetic in
//! `the_exact_mxfp4_scales_follow_from_the_product`); the admitted file's scales lie in
//! `107..=128`.
//!
//! **The activations are the half-precision operand as before.** Under the W4A4 profile they have
//! already been quantized MXFP4 by `mx_quantize_half` (every value an E2M1 code times a power of
//! two, exact in half precision), so each product of the matrix instruction is exact and only the
//! single-precision accumulation rounds.

use crate::asm::{LoadQueue, Source};

pub(super) const KERNEL: &str = "mxfp4_gemm_f16";

/// Row tiles a wave covers. One, as for `Q6_K`.
const ROW_TILES: usize = 1;

/// Waves a workgroup holds: the same shapes as `Q6_K`, for the same reasons.
pub const TILED_WAVES: usize = 8;
pub const FLAT_WAVES: usize = 2;
/// Waves a workgroup of the pipelined sixteen-token tile holds (TF-P02-095 S12).
pub const MICRO_WAVES: usize = 4;
/// Token tiles the wide product carries, which is the shape that keeps the bare name.
const WIDE_TOKEN_TILES: usize = 4;
/// Bytes one 256-element step of a row occupies: eight E8M0 scales and a hundred and twenty-eight
/// bytes of codes.
pub const MXFP4_STEP_BYTES: usize = 136;
/// Where the block scales end and the codes begin inside a step.
pub(super) const CODES_OFFSET: usize = 8;
/// **How a code dword becomes four packed pairs of half-precision weights**: for each register of
/// the matrix operand, the shift that puts a pair's magnitudes at bits 9..11 of each half and the
/// shift that puts their signs at bit 15 (negative is a right shift). With [`MAGNITUDE_MASK`] and
/// [`SIGN_MASK`] they turn byte `b` of the dword — element `b` low, element `b + 4` high — into the
/// contraction pairs `(0,2) (1,3) (4,6) (5,7)`. `pairs_follow_the_resident_step` below holds the
/// three together against the transcoder's layout.
const PAIRS: [(i32, i32); 4] = [(9, 12), (1, 4), (5, 8), (-3, 0)];
// The sign is only ever moved left (or not at all); the emitter has no right shift for it.
const _: () = {
    let mut index = 0;
    while index < PAIRS.len() {
        assert!(PAIRS[index].1 >= 0, "a sign shift is a left shift");
        index += 1;
    }
};
/// The magnitude field of both halves of a register.
pub(super) const MAGNITUDE_MASK: u32 = 0x0e00_0e00;
/// The sign bit of both halves of a register.
pub(super) const SIGN_MASK: u32 = 0x8000_8000;

/// **A code dword's four packed pairs of half-precision weights**, into `operand..operand + 4`,
/// with `pair..pair + 8` as scratch: for each pair, the magnitudes shifted to bits 9..11 of each
/// half, the signs to bit 15, and the two merged ([`PAIRS`]). Issued a stage at a time over the
/// four pairs (TF-P02-095 S12) — every pair's shift, then every pair's sign, then every merge — so
/// no instruction waits on the one issued just before it; the instructions, and the bits, are each
/// pair's own.
pub(super) fn unpack_pairs(out: &mut Source, word: usize, operand: usize, pair: usize) {
    for (index, (magnitude, _)) in PAIRS.iter().enumerate() {
        let placed = pair + 2 * index;
        if *magnitude >= 0 {
            out.line(&format!("v_lshlrev_b32 v{placed}, {magnitude}, v{word}"));
        } else {
            out.line(&format!("v_lshrrev_b32 v{placed}, {}, v{word}", -magnitude));
        }
    }
    for (index, (_, sign)) in PAIRS.iter().enumerate() {
        if *sign > 0 {
            let signed = pair + 2 * index + 1;
            out.line(&format!("v_lshlrev_b32 v{signed}, {sign}, v{word}"));
        }
    }
    for (index, (_, sign)) in PAIRS.iter().enumerate() {
        let signed = pair + 2 * index + 1;
        if *sign > 0 {
            out.line(&format!("v_and_b32 v{signed}, s23, v{signed}"));
        } else {
            out.line(&format!("v_and_b32 v{signed}, s23, v{word}"));
        }
    }
    for index in 0..PAIRS.len() {
        let (placed, signed) = (pair + 2 * index, pair + 2 * index + 1);
        out.line(&format!(
            "v_and_or_b32 v{}, v{placed}, s22, v{signed}",
            operand + index
        ));
    }
}

/// Where the host writes `S = 2^14` among the product's arguments: the NVFP4 product's slot.
pub const TENSOR_SCALE_ARGUMENT: usize = super::gemm_nvfp4::TENSOR_SCALE_ARGUMENT;

/// **Where the host writes how a row's sum is cut into canonical pieces** (TF-P02-095 S9, ADR-0049
/// slice S24-3), zero for a sum that is not cut. The contraction a tensor-parallel group splits is
/// cut into `2^d` fixed leaves (the canonical depth, `tenta_tensor_parallel::partition`); a card
/// sums each leaf it holds from zero and combines them by the balanced tree, so a card on its own
/// and every group of 2, 4 or 8 cards answer the same bits, and every width the same (the cut is a
/// property of the row, not of the program). The word's low half names the card's pieces, in
/// order: bits 0..16 the shorter piece's steps `q` (at least one), bits 16..24 a mask whose bit `k`
/// makes piece `k` one step longer, bits 24..28 `h`, the pieces held being `2^h`, at most
/// `2^CUT_LEVELS`. Its high half is the mirror's tokens ([`MIRROR_ROWS_ARGUMENT`]).
///
/// **The tree is a binary counter.** When piece `k` ends, its sum is added to the sum kept at
/// level `b` for every low bit `b` of `k` that is one, in order (the kept one first), and the result
/// is kept at the first level whose bit is zero; after the last piece the levels below `h` are
/// added in order. So the leaves combine as `((P0 + P1) + (P2 + P3)) + ((P4 + P5) + (P6 + P7))`,
/// and `h = 1` is S9's one cut: the first half plus the second.
///
/// The pipelined forms keep level zero in registers the loop leaves alone and the two above it in
/// the group segment, a lane's eight values at its own place. The tiled forms have no such
/// registers to spare (the wide and the 256-token products hold 64 accumulators a lane), so at a
/// piece's end they store a level where the result goes (level zero: the output, or the rows of
/// [`CUT_ROWS_ARGUMENT`]) or where the host names ([`CUT_LEVEL_ONE_ARGUMENT`],
/// [`CUT_LEVEL_TWO_ARGUMENT`]), laid out as the output, and load it back where it is added: the
/// rows are written by their own lane only, and a piece ends at the top of a step, where no load
/// of the step is in flight.
pub const SPLIT_ARGUMENT: usize = 0x68;

/// **The levels a cut sum keeps at most**: `2^CUT_LEVELS` pieces, the canonical depth three
/// (ADR-0049 ruling O1) on one card.
pub const CUT_LEVELS: u32 = 3;

/// **Where the tiled products keep levels one and two of a cut sum** (ADR-0049 slice S24-3): two
/// buffers laid out as the output, read only when the word's `h` is two or more.
pub const CUT_LEVEL_ONE_ARGUMENT: usize = 0x88;
pub const CUT_LEVEL_TWO_ARGUMENT: usize = 0x90;

/// The scalars a cut sum walks: the shorter piece, the mask, `h`, the piece in progress, the step
/// the piece in progress ends at, a scratch.
pub(super) const CUT_SHORT: &str = "s48";
pub(super) const CUT_MASK: &str = "s49";
pub(super) const CUT_HELD: &str = "s50";
pub(super) const CUT_PIECE: &str = "s51";
pub(super) const CUT_END: &str = "s52";
pub(super) const CUT_SCRATCH: &str = "s53";
/// Where a tiled product holds the two level buffers' addresses.
pub(super) const CUT_LEVEL_ONE: &str = "s[56:57]";
pub(super) const CUT_LEVEL_TWO: &str = "s[58:59]";

/// **The cut's scalars from the word in `s32`**, once its load has landed: the end of piece zero,
/// or a step no row reaches when the sum is not cut.
pub(super) fn cut_setup(out: &mut Source) {
    out.comment("the pieces the row's sum is cut into (SPLIT_ARGUMENT): the shorter piece, the");
    out.comment("pieces one step longer, their count as a power of two, and where piece zero ends");
    out.line(&format!("s_and_b32 {CUT_SHORT}, 0xffff, s32"));
    out.line(&format!("s_bfe_u32 {CUT_MASK}, s32, 0x80010"));
    out.line(&format!("s_bfe_u32 {CUT_HELD}, s32, 0x40018"));
    out.line(&format!("s_mov_b32 {CUT_PIECE}, 0"));
    out.line(&format!("s_and_b32 {CUT_SCRATCH}, 1, {CUT_MASK}"));
    out.line(&format!("s_add_u32 {CUT_END}, {CUT_SHORT}, {CUT_SCRATCH}"));
    out.line("s_cmp_eq_u32 s32, 0");
    out.line(&format!("s_cselect_b32 {CUT_END}, -1, {CUT_END}"));
}

/// **The next piece begins**: its number, and the step it ends at.
pub(super) fn cut_advance(out: &mut Source) {
    out.line(&format!("s_add_u32 {CUT_PIECE}, {CUT_PIECE}, 1"));
    out.line(&format!(
        "s_lshr_b32 {CUT_SCRATCH}, {CUT_MASK}, {CUT_PIECE}"
    ));
    out.line(&format!("s_and_b32 {CUT_SCRATCH}, 1, {CUT_SCRATCH}"));
    out.line(&format!("s_add_u32 {CUT_END}, {CUT_END}, {CUT_SHORT}"));
    out.line(&format!("s_add_u32 {CUT_END}, {CUT_END}, {CUT_SCRATCH}"));
}

/// **Where the host writes a second output the pipelined products also store their rows to**
/// (TF-P02-095 S12), zero for none: a tensor-parallel pair's partial sum, written into the other
/// card's buffer as it is written into this card's, so no copy pass carries it across. The rows
/// mirrored are the first `MIRROR_ROWS_ARGUMENT` tokens of the tile — the pass's real rows.
pub const MIRROR_ARGUMENT: usize = 0x70;
pub const MIRROR_ROWS_ARGUMENT: usize = 0x6c;
/// **The bit of the mirror's tokens word that sends the mirror as BF16** (TF-P02-104, the AMD
/// tensor group's default exchange, owner decision of 2026-11-08): each value the mirror takes is
/// rounded to BF16 by [`super::exchange_bf16::round`] and stored two bytes a value at
/// `(token * stride + row) * 2`, half the bytes the `f32` rows cross the bus as. The product's own
/// output keeps its `f32` rows; the sum that reads the two partials rounds its own the same way.
pub const MIRROR_BF16: u32 = 1 << MIRROR_BF16_BIT;
/// The bit's place in the word.
pub const MIRROR_BF16_BIT: u32 = 31;

/// **The mirror's block of a product's epilogue**: nothing without a mirror, else the rows `emit`
/// stores — as `f32` rows (`emit(out, None)`), or, when the tokens word carries [`MIRROR_BF16`],
/// cleared from `s33` first, as BF16 values (`emit(out, Some(scratch))`, two scratch registers).
/// The caller places `.Lnomirror` after it.
pub(super) fn mirror_block(
    out: &mut Source,
    scratch: (usize, usize),
    mut emit: impl FnMut(&mut Source, Option<(usize, usize)>),
) {
    out.line("s_cmp_eq_u64 s[34:35], 0");
    out.line("s_cbranch_scc1 .Lnomirror");
    out.line(&format!("s_bitcmp1_b32 s33, {MIRROR_BF16_BIT}"));
    out.line("s_cbranch_scc1 .Lmirrorbf16");
    emit(out, None);
    out.line("s_branch .Lnomirror");
    out.comment("the BF16 exchange: each value rounded to BF16, two bytes a value (MIRROR_BF16)");
    out.label(".Lmirrorbf16");
    out.line(&format!("s_bitset0_b32 s33, {MIRROR_BF16_BIT}"));
    emit(out, Some(scratch));
}

/// **One lane's eight rows of one token into the mirror**, `address` the byte offset of their
/// `f32` form: two sixteen-byte stores, or with `bf16` the eight values rounded and packed into
/// `source..source + 4` and one sixteen-byte store at half the offset (`address` and the
/// accumulator are the epilogue's last use).
pub(super) fn mirror_store(
    out: &mut Source,
    source: usize,
    address: usize,
    bf16: Option<(usize, usize)>,
) {
    match bf16 {
        None => {
            out.line(&format!(
                "global_store_dwordx4 v{address}, v[{source}:{}], s[34:35]",
                source + 3
            ));
            out.line(&format!(
                "global_store_dwordx4 v{address}, v[{}:{}], s[34:35] offset:16",
                source + 4,
                source + 7
            ));
        }
        Some((t0, t1)) => {
            super::exchange_bf16::pack_eight(out, source, t0, t1);
            out.line(&format!("v_lshrrev_b32 v{address}, 1, v{address}"));
            out.line(&format!(
                "global_store_dwordx4 v{address}, v[{source}:{}], s[34:35]",
                source + 3
            ));
        }
    }
}
/// **Where the host asks the sixteen-token product to compress the tensor-parallel exchange it
/// writes** (TF-P02-095 S19, the lossy decode mode): the byte offset of the scales in the output
/// and the mirror, zero for `f32` rows. Compressed, a token's sixteen features of a wave are E4M3
/// codes under one single-precision scale, `max |x| / 448`: the codes at `token * stride + feature`,
/// one byte a value, the scale at `offset + (token * stride + feature) / 16 * 4`.
pub const EXCHANGE_ARGUMENT: usize = 0x58;

/// **Stores or loads every accumulator of a tiled product at its place in the output**, the
/// epilogue's own addresses (`places`: row tile, token tile and the first of the eight registers).
/// `tmp` to `tmp + 2` are scratch. A flat form writes only the lanes of its first column, as its
/// epilogue does, and gives the other lanes back their mask afterwards.
#[allow(clippy::too_many_arguments)]
fn output_rows(
    out: &mut Source,
    places: &[(usize, usize, usize)],
    load: bool,
    flat: bool,
    tmp: usize,
    tbase: usize,
    rowb: usize,
    base: &str,
) {
    if flat {
        out.line("s_mov_b32 s33, exec_lo");
        out.line("v_cmp_eq_u32 vcc_lo, 0, v3");
        out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    }
    out.line(&format!("v_lshlrev_b32 v{}, 3, v4", tmp + 2));
    for &(row_tile, tile, register) in places {
        out.line(&format!("v_add_u32 v{tmp}, v{tbase}, v3"));
        if tile > 0 {
            out.line(&format!("v_add_u32 v{tmp}, {}, v{tmp}", 16 * tile));
        }
        out.line(&format!("v_mul_lo_u32 v{tmp}, s11, v{tmp}"));
        out.line(&format!("v_add_u32 v{}, v{rowb}, v{}", tmp + 1, tmp + 2));
        if row_tile > 0 {
            out.line(&format!(
                "v_add_u32 v{0}, {1}, v{0}",
                tmp + 1,
                16 * row_tile
            ));
        }
        out.line(&format!("v_add_u32 v{tmp}, v{}, v{tmp}", tmp + 1));
        out.line(&format!("v_lshlrev_b32 v{tmp}, 2, v{tmp}"));
        for (half, offset) in [(0, ""), (4, " offset:16")] {
            if load {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{tmp}, {base}{offset}",
                    register + half,
                    register + half + 3
                ));
            } else {
                out.line(&format!(
                    "global_store_dwordx4 v{tmp}, v[{}:{}], {base}{offset}",
                    register + half,
                    register + half + 3
                ));
            }
        }
    }
    if flat {
        out.line("s_mov_b32 exec_lo, s33");
    }
}

/// **A tiled product's rows of one level of a cut sum**: the output's own places, from `base`.
#[allow(clippy::too_many_arguments)]
fn level_rows(
    out: &mut Source,
    accumulators: &[(usize, usize, usize)],
    scratch: Option<usize>,
    flat: bool,
    tmp: usize,
    tbase: usize,
    rowb: usize,
    base: &str,
) {
    match scratch {
        // stored from the accumulators themselves
        None => output_rows(out, accumulators, false, flat, tmp, tbase, rowb, base),
        // loaded into `scratch`, eight registers a place, and added before the accumulators: the
        // kept sum first, the piece's second
        Some(scratch) => {
            let loaded: Vec<(usize, usize, usize)> = accumulators
                .iter()
                .enumerate()
                .map(|(index, &(row_tile, tile, _))| (row_tile, tile, scratch + 8 * index))
                .collect();
            output_rows(out, &loaded, true, flat, tmp, tbase, rowb, base);
            out.line("s_waitcnt vmcnt(0)");
            for (&(_, _, register), &(_, _, first)) in accumulators.iter().zip(&loaded) {
                for index in 0..8 {
                    out.line(&format!(
                        "v_add_f32 v{0}, v{1}, v{0}",
                        register + index,
                        first + index
                    ));
                }
            }
        }
    }
}

/// Every accumulator back to zero, for the next piece.
fn zero_accumulators(out: &mut Source, accumulators: &[(usize, usize, usize)]) {
    for &(_, _, register) in accumulators {
        for index in 0..8 {
            out.line(&format!("v_mov_b32 v{}, 0", register + index));
        }
    }
}

/// **The end of a piece at the top of a tiled product's step** (ADR-0049 slice S24-3): at the step
/// the piece in progress ends at, its sum joins the levels the piece's number carries through and
/// is kept at the first free one (see [`SPLIT_ARGUMENT`]), and every accumulator starts again from
/// zero. Before the step's own loads, so nothing is in flight and the `scratch` it borrows holds
/// nothing yet. Level zero is at `base`; at most piece six of eight ends here, so level two is
/// never added to inside the loop.
#[allow(clippy::too_many_arguments)]
fn cut_at_step(
    out: &mut Source,
    accumulators: &[(usize, usize, usize)],
    scratch: usize,
    flat: bool,
    tmp: usize,
    tbase: usize,
    rowb: usize,
    base: &str,
) {
    out.comment("a piece ends at this step (SPLIT_ARGUMENT): it joins the levels its number");
    out.comment("carries through and is kept at the first free one, and the next starts from zero");
    out.line(&format!("s_cmp_eq_u32 s21, {CUT_END}"));
    out.line("s_cbranch_scc0 .Lstep_body");
    out.line(&format!("s_bitcmp1_b32 {CUT_PIECE}, 0"));
    out.line("s_cbranch_scc1 .Lcut_carry0");
    level_rows(out, accumulators, None, flat, tmp, tbase, rowb, base);
    out.line("s_branch .Lcut_kept");
    out.label(".Lcut_carry0");
    level_rows(
        out,
        accumulators,
        Some(scratch),
        flat,
        tmp,
        tbase,
        rowb,
        base,
    );
    out.line(&format!("s_bitcmp1_b32 {CUT_PIECE}, 1"));
    out.line("s_cbranch_scc1 .Lcut_carry1");
    level_rows(
        out,
        accumulators,
        None,
        flat,
        tmp,
        tbase,
        rowb,
        CUT_LEVEL_ONE,
    );
    out.line("s_branch .Lcut_kept");
    out.label(".Lcut_carry1");
    level_rows(
        out,
        accumulators,
        Some(scratch),
        flat,
        tmp,
        tbase,
        rowb,
        CUT_LEVEL_ONE,
    );
    level_rows(
        out,
        accumulators,
        None,
        flat,
        tmp,
        tbase,
        rowb,
        CUT_LEVEL_TWO,
    );
    out.label(".Lcut_kept");
    zero_accumulators(out, accumulators);
    cut_advance(out);
    out.label(".Lstep_body");
}

/// **A cut sum's end**: the last piece joins every level below `h`, in order, each loaded back into
/// `scratch` and added before it — for `h = 1` the first half plus the second.
#[allow(clippy::too_many_arguments)]
fn add_cut_sum(
    out: &mut Source,
    accumulators: &[(usize, usize, usize)],
    scratch: usize,
    flat: bool,
    tmp: usize,
    tbase: usize,
    rowb: usize,
    base: &str,
) {
    out.comment("a cut sum is the last piece added to every level it carries through");
    out.line("s_cmp_eq_u32 s32, 0");
    out.line("s_cbranch_scc1 .Lwhole");
    level_rows(
        out,
        accumulators,
        Some(scratch),
        flat,
        tmp,
        tbase,
        rowb,
        base,
    );
    out.line(&format!("s_cmp_lt_u32 {CUT_HELD}, 2"));
    out.line("s_cbranch_scc1 .Lwhole");
    level_rows(
        out,
        accumulators,
        Some(scratch),
        flat,
        tmp,
        tbase,
        rowb,
        CUT_LEVEL_ONE,
    );
    out.line(&format!("s_cmp_lt_u32 {CUT_HELD}, 3"));
    out.line("s_cbranch_scc1 .Lwhole");
    level_rows(
        out,
        accumulators,
        Some(scratch),
        flat,
        tmp,
        tbase,
        rowb,
        CUT_LEVEL_TWO,
    );
    out.label(".Lwhole");
}

/// **Where the host asks a product to add its result to what the output holds** (TF-P02-095
/// S18), zero for a plain store: the word every product's arguments carry (`gemm_arguments`'
/// accumulate), which a residual stream's product sets in place of the elementwise addition after
/// it — the 256-token product and the pipelined single- and sixteen-token ones, never together
/// with a mirror.
pub const ACCUMULATE_ARGUMENT: usize = 0x30;
/// Where it reads the rows a cut sum's first half is kept in while the second is summed, zero for
/// the output itself: a product that adds into the residual stream keeps them out of it.
pub const CUT_ROWS_ARGUMENT: usize = 0x38;

/// **The residual added in the epilogue** (TF-P02-095 S18, `s37` nonzero): what the output holds
/// is loaded into `scratch` and added to every accumulator, the same single addition of the same
/// two values the addition pass made, so the same bits.
#[allow(clippy::too_many_arguments)]
fn add_residual(
    out: &mut Source,
    accumulators: &[(usize, usize, usize)],
    scratch: usize,
    tmp: usize,
    tbase: usize,
    rowb: usize,
) {
    out.comment("the residual the result is added to, when there is one (ACCUMULATE_ARGUMENT)");
    out.line("s_cmp_eq_u32 s37, 0");
    out.line("s_cbranch_scc1 .Lnoresidual");
    let loaded: Vec<(usize, usize, usize)> = accumulators
        .iter()
        .enumerate()
        .map(|(index, &(row_tile, tile, _))| (row_tile, tile, scratch + 8 * index))
        .collect();
    output_rows(out, &loaded, true, false, tmp, tbase, rowb, "s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    for (&(_, _, register), &(_, _, residual)) in accumulators.iter().zip(&loaded) {
        for index in 0..8 {
            out.line(&format!(
                "v_add_f32 v{0}, v{1}, v{0}",
                register + index,
                residual + index
            ));
        }
    }
    out.label(".Lnoresidual");
}

/// `token_tiles` of one is the single-token form a continuation uses.
pub fn write(token_tiles: usize) -> String {
    if token_tiles == 1 {
        write_flat_pipelined()
    } else {
        write_shaped(token_tiles, false)
    }
}

/// The sixteen-token tile, pipelined as the single-token form is.
pub fn write_t16() -> String {
    write_tile_pipelined()
}

/// Steps the pipelined single-token form keeps a lane's weights for: the one it computes and the
/// three it has already asked for. The loop is unrolled by this many steps; a row whose steps are
/// not a multiple of it (a tensor-parallel shard of `ffn_down` has 34, TF-P02-095 S9) runs its last
/// round with the steps past the row skipped: their loads are the clamped re-reads every round
/// issues anyway, so the waits still count what they count, and no product of them is summed.
pub const FLAT_PIPELINE_STEPS: usize = 4;

/// **The single-token form, software-pipelined** (TF-P02-095).
///
/// A continuation's product is a stream of weights that only a few waves read: a 5120-row output
/// is 160 workgroups of two waves, two and a half a SIMD, so a wave that asks for one step and
/// waits for it leaves the memory system idle while it computes. Measured through the product
/// that asked a step at a time, `ffn_down` (5120 rows of 17408) streamed at 403-430 GB/s.
///
/// Here a lane asks for its weights three steps ahead and for its activations one step ahead, in an
/// order that lets every wait name exactly what the step about to be computed needs: in each step
/// the lane issues `A(t + 1)` then `W(t + 3)`, so when it waits for `A(t)` the loads still out are
/// `W(t + 2)`, `A(t + 1)` and `W(t + 3)` — 26 of them — and the step computes while three steps of
/// traffic are in flight. A step past the row's last is clamped to the last (re-read, never past
/// the plane). The arithmetic is the tiled forms', step by step and group by group in the same
/// order into one accumulator, so a row answers bit for bit what the sixteen-token tile answers.
pub fn write_flat_pipelined() -> String {
    write_pipelined(true, false)
}

/// **The same pipeline over one sixteen-token tile** (TF-P02-095): a batched decode step or a
/// verify pass of up to sixteen rows, which reads the weights exactly as a single token does and
/// the activations from the lane-major tile, and stores the whole tile.
pub fn write_tile_pipelined() -> String {
    write_pipelined(false, false)
}

/// Where the sixteen-token gated product reads its up projection's weights (TF-P02-095 S18): a
/// word every product's arguments write zero (`gemm_arguments`' normalization block).
pub const GLU_T16_UP_ARGUMENT: usize = 0x40;
/// Features one workgroup of the sixteen-token gated product answers: a block of the activation's
/// quantization, two waves of gate rows and two of up rows.
pub const GLU_T16_FEATURES: usize = 32;

/// **The sixteen-token tile of the gate and the up projection with the gated activation and its
/// quantization as the epilogue** (TF-P02-095 S18, the verify pass's twin of [`write_glu`]): a
/// workgroup is thirty-two features, waves zero and one the gate's two row tiles and waves two
/// and three the up projection's, each walking its rows exactly as the sixteen-token tile walks
/// them. The four accumulators meet in the group segment and wave zero forms the block: for each
/// token the gated activation of the thirty-two features, its narrowing and its MXFP4
/// quantization by `mx_quantize::block_tail`, the instructions `SiluHalfMx` runs on the two rows
/// the products wrote, into the tile the down product reads. The two single-precision rows are
/// never written.
pub fn write_tile_pipelined_glu() -> String {
    write_pipelined(false, true)
}

/// **The register a pipelined product addresses its group-segment levels with**: a lane's eight
/// values at thirty-two bytes times its place in the workgroup. Above every register the loop
/// holds.
const LEVEL_ADDRESS: usize = 253;

/// **The group segment a pipelined product of `waves` waves keeps levels one and two of a cut sum
/// in** (ADR-0049 slice S24-3): a lane's eight values a level.
#[must_use]
pub const fn pipelined_cut_segment(waves: usize) -> usize {
    2 * waves * 32 * 32
}

/// A pipelined product's level `level` (one or two) of a cut sum, at its lane's place: stored from
/// the accumulator, or loaded into `scratch` and added before it.
fn pipelined_level(
    out: &mut Source,
    level: usize,
    acc: usize,
    scratch: Option<usize>,
    waves: usize,
) {
    let offset = (level - 1) * waves * 32 * 32;
    out.line(&format!("v_lshlrev_b32 v{LEVEL_ADDRESS}, 5, v0"));
    match scratch {
        None => {
            out.line(&format!(
                "ds_store_b128 v{LEVEL_ADDRESS}, v[{acc}:{}] offset:{offset}",
                acc + 3
            ));
            out.line(&format!(
                "ds_store_b128 v{LEVEL_ADDRESS}, v[{}:{}] offset:{}",
                acc + 4,
                acc + 7,
                offset + 16
            ));
        }
        Some(scratch) => {
            out.line(&format!(
                "ds_load_b128 v[{scratch}:{}], v{LEVEL_ADDRESS} offset:{offset}",
                scratch + 3
            ));
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v{LEVEL_ADDRESS} offset:{}",
                scratch + 4,
                scratch + 7,
                offset + 16
            ));
            out.line("s_waitcnt lgkmcnt(0)");
            for index in 0..8 {
                out.line(&format!(
                    "v_add_f32 v{0}, v{1}, v{0}",
                    acc + index,
                    scratch + index
                ));
            }
        }
    }
}

/// **The end of a piece in a pipelined product's step `sub`** (ADR-0049 slice S24-3): as
/// [`cut_at_step`], with level zero in `saved` and levels one and two in the group segment, so the
/// loads in flight are not waited on. `scratch` is eight registers the step computes afresh (its
/// scales).
fn pipelined_piece_end(
    out: &mut Source,
    sub: usize,
    acc: usize,
    saved: &[usize; 8],
    scratch: usize,
    waves: usize,
) {
    out.line(&format!("s_cmp_eq_u32 s31, {CUT_END}"));
    out.line(&format!("s_cbranch_scc0 .Lstep_body{sub}"));
    out.line(&format!("s_bitcmp1_b32 {CUT_PIECE}, 0"));
    out.line(&format!("s_cbranch_scc1 .Lcut_carry0_{sub}"));
    for (index, register) in saved.iter().enumerate() {
        out.line(&format!("v_mov_b32 v{register}, v{}", acc + index));
    }
    out.line(&format!("s_branch .Lcut_kept{sub}"));
    out.label(&format!(".Lcut_carry0_{sub}"));
    for (index, register) in saved.iter().enumerate() {
        out.line(&format!("v_add_f32 v{0}, v{register}, v{0}", acc + index));
    }
    out.line(&format!("s_bitcmp1_b32 {CUT_PIECE}, 1"));
    out.line(&format!("s_cbranch_scc1 .Lcut_carry1_{sub}"));
    pipelined_level(out, 1, acc, None, waves);
    out.line(&format!("s_branch .Lcut_kept{sub}"));
    out.label(&format!(".Lcut_carry1_{sub}"));
    pipelined_level(out, 1, acc, Some(scratch), waves);
    pipelined_level(out, 2, acc, None, waves);
    out.label(&format!(".Lcut_kept{sub}"));
    for index in 0..8 {
        out.line(&format!("v_mov_b32 v{}, 0", acc + index));
    }
    cut_advance(out);
}

/// **A pipelined product's cut sum's end**: as [`add_cut_sum`], level zero from `saved`.
fn pipelined_cut_end(
    out: &mut Source,
    acc: usize,
    saved: &[usize; 8],
    scratch: usize,
    waves: usize,
) {
    out.comment("a cut sum is the last piece added to every level it carries through");
    out.line("s_cmp_eq_u32 s32, 0");
    out.line("s_cbranch_scc1 .Lwhole");
    for (index, register) in saved.iter().enumerate() {
        out.line(&format!("v_add_f32 v{0}, v{register}, v{0}", acc + index));
    }
    out.line(&format!("s_cmp_lt_u32 {CUT_HELD}, 2"));
    out.line("s_cbranch_scc1 .Lwhole");
    pipelined_level(out, 1, acc, Some(scratch), waves);
    out.line(&format!("s_cmp_lt_u32 {CUT_HELD}, 3"));
    out.line("s_cbranch_scc1 .Lwhole");
    pipelined_level(out, 2, acc, Some(scratch), waves);
    out.label(".Lwhole");
}

fn write_pipelined(flat: bool, glu: bool) -> String {
    const W_LOADS: usize = 5;
    const A_LOADS: usize = 16;
    // registers
    let af = 8;
    // The second operand bank: the lane terms v1..v4 are the set-up's, and the epilogue derives
    // the two it reads again from v0.
    let spare = 4;
    let acc = 12;
    let dsc = 20;
    let pair = 28;
    let wh = 37;
    let wq = 38;
    let xq = 39;
    let rowb = 40;
    let tbase = 41;
    let tmp = 42;
    let address_w = 46;
    let address_c = 47;
    let address_a = 48;
    let weights = |set: usize| 52 + 18 * set;
    let activations = |set: usize| 124 + 64 * set;
    // The sum of the steps before the cut: registers the loop leaves alone. `tmp` is only the
    // set-up's and the epilogue's, and the epilogue starts after the two sums are added.
    let saved = [tmp, tmp + 1, tmp + 2, tmp + 3, 49, 50, 51, 252];
    let waves = if flat { FLAT_WAVES } else { MICRO_WAVES };
    let rows_per_group = if glu { GLU_T16_FEATURES } else { 16 * waves };

    let mut out = if glu {
        Source::new(
            &format!("{KERNEL}_t16_glu_gfx1201_v1.s"),
            "gfx1201 MXFP4 gate and up products over one sixteen-token tile on half-precision WMMA, software-pipelined as the sixteen-token tile is, with the gated activation and its dynamic MXFP4 quantization as the epilogue: thirty-two features a workgroup, the four accumulators met in the group segment and the block formed by SiluHalfMx's instructions.",
        )
    } else {
        Source::new(
            &format!("{KERNEL}{}_gfx1201_v1.s", if flat { "_t1" } else { "_t16" }),
            "gfx1201 MXFP4 matrix product over one token on half-precision WMMA, software-pipelined: each lane keeps its weights three steps and its activations one step ahead of the step it computes. The E2M1 code is placed bit for bit into a half-precision number, where it reads as its own value times 2^-14; the E8M0 block scale becomes 2^(e-127) by one shift, is multiplied by 2^14 and applied by one packed multiply.",
        )
    };
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line(&format!(
        "s_load_dword s24, s[0:1], {TENSOR_SCALE_ARGUMENT:#x}"
    ));
    out.line("s_load_dword s25, s[0:1], 0x78");
    out.line(&format!("s_load_dword s32, s[0:1], {SPLIT_ARGUMENT:#x}"));
    out.line(&format!(
        "s_load_dwordx2 s[34:35], s[0:1], {MIRROR_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dword s33, s[0:1], {MIRROR_ROWS_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dword s38, s[0:1], {ACCUMULATE_ARGUMENT:#x}"
    ));
    if glu {
        out.line(&format!(
            "s_load_dwordx2 s[44:45], s[0:1], {GLU_T16_UP_ARGUMENT:#x}"
        ));
    }
    let exchange = !flat && !glu;
    if exchange {
        out.line(&format!("s_load_dword s40, s[0:1], {EXCHANGE_ARGUMENT:#x}"));
    }
    out.line("s_waitcnt lgkmcnt(0)");
    // the gated product's rows are never cut: a feed-forward splits its gate and up by their rows
    let cut = !glu;
    if cut {
        cut_setup(&mut out);
    }
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    out.line("s_mov_b32 s14, ttmp9");
    if flat {
        out.comment("one token tile: every workgroup a row group; s13 is the flat rows less one");
        out.comment("(FLAT_ROWS_ARGUMENT), zero for the single token");
        out.line("s_mov_b32 s15, 0");
        out.line("s_mov_b32 s16, s14");
    } else {
        out.line("s_and_b32 s15, s14, s13");
        out.line("s_lshr_b32 s16, s14, s12");
    }
    out.line(&format!("s_mul_i32 s17, s16, {rows_per_group}"));
    out.line("s_lshl_b32 s19, s15, 4");
    out.comment("A shift of zero is row-major and anything else is a group stride with an offset");
    out.comment("inside it, exactly as for the other resident products.");
    out.line(&format!("s_mul_i32 s18, s10, {MXFP4_STEP_BYTES}"));
    out.line("s_lshl_b32 s18, s18, s25");
    out.line(&format!("s_lshl_b32 s26, {MXFP4_STEP_BYTES}, s25"));
    out.line("s_lshl_b32 s27, 1, s25");
    out.line("s_add_i32 s27, s27, -1");
    out.comment("the last step of a row, which every later one is clamped to");
    out.line("s_add_i32 s28, s10, -1");
    out.comment("the magnitude field and the sign bit of both halves of a register");
    out.line(&format!("s_mov_b32 s22, {MAGNITUDE_MASK:#010x}"));
    out.line(&format!("s_mov_b32 s23, {SIGN_MASK:#010x}"));
    if glu {
        out.comment("waves two and three walk the up projection's rows, the same rows of it");
        out.line("v_readfirstlane_b32 s46, v2");
        out.line("s_cmp_ge_u32 s46, 2");
        out.line("s_cselect_b64 s[6:7], s[44:45], s[6:7]");
    }
    out.line(&format!(
        "v_and_b32 v{tmp}, {}, v2",
        if glu { 1 } else { waves - 1 }
    ));
    out.line(&format!("v_mul_u32_u24 v{rowb}, 16, v{tmp}"));
    out.line(&format!("v_add_u32 v{rowb}, s17, v{rowb}"));
    out.line(&format!(
        "v_lshrrev_b32 v{tbase}, {}, v2",
        (waves - 1).ilog2() + 1
    ));
    out.line(&format!("v_mul_u32_u24 v{tbase}, 16, v{tbase}"));
    out.line(&format!("v_add_u32 v{tbase}, s19, v{tbase}"));
    out.comment(
        "this lane's row's step zero, and its half of every group's codes after the scales",
    );
    out.line(&format!("v_lshlrev_b32 v{}, 6, v4", tmp + 1));
    out.line(&format!("v_add_u32 v{tmp}, v{rowb}, v3"));
    out.line(&format!("v_lshrrev_b32 v{}, s25, v{tmp}", tmp + 2));
    out.line(&format!("v_mul_lo_u32 v{wh}, s18, v{}", tmp + 2));
    out.line(&format!("v_and_b32 v{}, s27, v{tmp}", tmp + 2));
    out.line(&format!(
        "v_mul_u32_u24 v{0}, {MXFP4_STEP_BYTES}, v{0}",
        tmp + 2
    ));
    out.line(&format!("v_add_u32 v{wh}, v{}, v{wh}", tmp + 2));
    out.line(&format!("v_add_u32 v{wq}, v{}, v{wh}", tmp + 1));
    if flat {
        out.comment("Each row held once: the lane term is which half of the contraction step it");
        out.comment("carries, its column's row the lane's, the last row standing for the columns");
        out.comment("past the rows (their sums are never written).");
        out.line("s_mul_i32 s20, s10, 512");
        out.line(&format!("v_min_u32 v{}, s13, v3", tmp + 3));
        out.line(&format!("v_mul_lo_u32 v{xq}, s20, v{}", tmp + 3));
        out.line(&format!("v_lshlrev_b32 v{}, 4, v4", tmp + 2));
        out.line(&format!("v_add_u32 v{xq}, v{xq}, v{}", tmp + 2));
    } else {
        out.comment("The lane-major tile: sixteen bytes a lane in each 512-byte matrix step, the");
        out.comment("tile row of this wave's sixteen tokens at its own stride.");
        out.line(&format!("s_mul_i32 s20, s10, {}", 16 * 512));
        out.line(&format!("v_lshlrev_b32 v{}, 4, v1", tmp + 2));
        out.line(&format!("v_lshrrev_b32 v{}, 4, v{tbase}", tmp + 3));
        out.line(&format!("v_mul_lo_u32 v{xq}, s20, v{}", tmp + 3));
        out.line(&format!("v_add_u32 v{xq}, v{xq}, v{}", tmp + 2));
    }
    for index in 0..8 {
        out.line(&format!("v_mov_b32 v{}, 0", acc + index));
    }
    if cut {
        out.comment("level zero of a cut sum (SPLIT_ARGUMENT)");
        for register in saved {
            out.line(&format!("v_mov_b32 v{register}, 0"));
        }
    }
    // `step` names the scalar holding the step number the loads are for, clamped to the row
    let issue_weights = |out: &mut Source, set: usize, step: &str| {
        out.line(&format!("s_min_u32 s29, {step}, s28"));
        out.line("s_mul_i32 s29, s29, s26");
        out.line(&format!("v_add_u32 v{address_w}, s29, v{wh}"));
        out.line(&format!("v_add_u32 v{address_c}, s29, v{wq}"));
        out.line(&format!(
            "global_load_dwordx2 v[{}:{}], v{address_w}, s[6:7]",
            weights(set),
            weights(set) + 1
        ));
        for quad in 0..4 {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{address_c}, s[6:7] offset:{}",
                weights(set) + 2 + 4 * quad,
                weights(set) + 5 + 4 * quad,
                CODES_OFFSET + 16 * quad
            ));
        }
    };
    let issue_activations = |out: &mut Source, set: usize, step: &str| {
        out.line(&format!("s_min_u32 s30, {step}, s28"));
        // a step of activations: 512 bytes of the single token, 8192 of the tile
        out.line(&format!(
            "s_lshl_b32 s30, s30, {}",
            if flat { 9 } else { 13 }
        ));
        out.line(&format!("v_add_u32 v{address_a}, s30, v{xq}"));
        for group in 0..16 {
            let offset = if flat {
                32 * group
            } else {
                512 * (group % 8) + 4096 * (group / 8)
            };
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{address_a}, s[8:9] offset:{offset}",
                activations(set) + 4 * group,
                activations(set) + 3 + 4 * group,
            ));
        }
    };
    out.comment("the prologue: W(0), W(1), A(0), W(2), in the order the loop's waits count on");
    out.line("s_mov_b32 s21, 0");
    out.line("s_mov_b32 s31, 1");
    issue_weights(&mut out, 0, "s21");
    issue_weights(&mut out, 1, "s31");
    issue_activations(&mut out, 0, "s21");
    out.line("s_mov_b32 s31, 2");
    issue_weights(&mut out, 2, "s31");
    out.label(".Lsuperblock");
    for sub in 0..FLAT_PIPELINE_STEPS {
        out.comment(&format!(
            "step t = s21 + {sub}: ask for A(t + 1) and W(t + 3), then wait for A(t) and W(t)"
        ));
        out.line(&format!("s_add_u32 s31, s21, {}", sub + 1));
        issue_activations(&mut out, (sub + 1) % 2, "s31");
        out.line(&format!("s_add_u32 s31, s21, {}", sub + 3));
        issue_weights(&mut out, (sub + 3) % FLAT_PIPELINE_STEPS, "s31");
        out.line(&format!("s_waitcnt vmcnt({})", W_LOADS + A_LOADS + W_LOADS));
        out.comment(
            "a step past the row's last is not summed; a piece of a cut sum ends at a step",
        );
        out.line(&format!("s_add_u32 s31, s21, {sub}"));
        out.line("s_cmp_ge_u32 s31, s10");
        out.line(&format!("s_cbranch_scc1 .Lstep_end{sub}"));
        if cut {
            pipelined_piece_end(&mut out, sub, acc, &saved, dsc, waves);
        }
        out.label(&format!(".Lstep_body{sub}"));
        let set = weights(sub % FLAT_PIPELINE_STEPS);
        let act = activations(sub % 2);
        out.comment(
            "byte e of a scale is the single e << 23, then times 2^14, then half precision",
        );
        // **Every stage of the eight scales at once, and the half-precision scale in place**
        // (TF-P02-095 S12): the same four instructions a scale, issued a stage at a time so none
        // waits on the one before it; the two groups of a scale read its half-precision value from
        // the scale's own register, which is the conversion each group made before.
        for block in 0..8 {
            out.line(&format!(
                "v_bfe_u32 v{}, v{}, {}, 8",
                dsc + block,
                set + block / 4,
                8 * (block % 4)
            ));
        }
        for block in 0..8 {
            out.line(&format!("v_lshlrev_b32 v{0}, 23, v{0}", dsc + block));
        }
        for block in 0..8 {
            out.line(&format!("v_mul_f32 v{0}, s24, v{0}", dsc + block));
        }
        for block in 0..8 {
            out.line(&format!("v_cvt_f16_f32 v{0}, v{0}", dsc + block));
        }
        // **One group's operand is unpacked while the matrix instruction of the group before it
        // runs** (TF-P02-095 S12): two operand banks, so the unpack never writes what the
        // instruction before it is still reading; the four pairs of a group issued a stage at a
        // time. The matrix instructions are the same sixteen in the same order into the one
        // accumulator, so the row is the same bits.
        let banks = [af, spare];
        let unpack = |out: &mut Source, group: usize| {
            let bank = banks[group % 2];
            unpack_pairs(out, set + 2 + group, bank, pair);
            for index in 0..4 {
                out.line(&format!(
                    "v_pk_mul_f16 v{0}, v{0}, v{1} op_sel_hi:[1,0]",
                    bank + index,
                    dsc + group / 2
                ));
            }
        };
        unpack(&mut out, 0);
        for group in 0..16 {
            let bank = banks[group % 2];
            out.line(&format!(
                "v_wmma_f32_16x16x16_f16 v[{acc}:{}], v[{bank}:{}], v[{}:{}], v[{acc}:{}]",
                acc + 7,
                bank + 3,
                act + 4 * group,
                act + 4 * group + 3,
                acc + 7
            ));
            if group + 1 < 16 {
                unpack(&mut out, group + 1);
            }
        }
        out.label(&format!(".Lstep_end{sub}"));
    }
    out.line(&format!("s_add_u32 s21, s21, {FLAT_PIPELINE_STEPS}"));
    out.line("s_cmp_lt_u32 s21, s10");
    out.line("s_cbranch_scc1 .Lsuperblock");
    out.comment("the loads still out past the last step are clamped re-reads; let them land");
    out.line("s_waitcnt vmcnt(0)");
    if cut {
        pipelined_cut_end(&mut out, acc, &saved, dsc, waves);
    }
    out.comment("the lane terms the epilogue reads, again: the loop's second operand bank held v4");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    if glu {
        glu_epilogue(&mut out, acc);
        return out.finish();
    }
    if flat {
        out.comment("Only the columns of the rows are written: the columns past them answered the");
        out.comment(
            "last row again, and the buffer downstream holds the rows, not sixteen columns.",
        );
        out.line("v_cmp_ge_u32 vcc_lo, s13, v3");
        out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    }
    out.line(&format!("v_lshlrev_b32 v{}, 3, v4", tmp + 2));
    out.line(&format!("v_add_u32 v{tmp}, v{tbase}, v3"));
    out.line(&format!("v_mul_lo_u32 v{tmp}, s11, v{tmp}"));
    out.line(&format!("v_add_u32 v{}, v{rowb}, v{}", tmp + 1, tmp + 2));
    out.line(&format!("v_add_u32 v{tmp}, v{}, v{tmp}", tmp + 1));
    out.line(&format!("v_lshlrev_b32 v{tmp}, 2, v{tmp}"));
    if exchange {
        out.comment("a compressed exchange (EXCHANGE_ARGUMENT) is written below instead");
        out.line("s_cmp_eq_u32 s40, 0");
        out.line("s_cbranch_scc0 .Lcompressed");
    }
    out.comment("an accumulating product adds the rows the output holds (ACCUMULATE_ARGUMENT):");
    out.comment("the residual stream plus the product, the elementwise pass's one addition");
    out.line("s_cmp_eq_u32 s38, 0");
    out.line("s_cbranch_scc1 .Lstore");
    let held = weights(0);
    out.line(&format!(
        "global_load_dwordx4 v[{held}:{}], v{tmp}, s[4:5]",
        held + 3
    ));
    out.line(&format!(
        "global_load_dwordx4 v[{}:{}], v{tmp}, s[4:5] offset:16",
        held + 4,
        held + 7
    ));
    out.line("s_waitcnt vmcnt(0)");
    for index in 0..8 {
        out.line(&format!(
            "v_add_f32 v{0}, v{1}, v{0}",
            acc + index,
            held + index
        ));
    }
    out.label(".Lstore");
    out.line(&format!(
        "global_store_dwordx4 v{tmp}, v[{acc}:{}], s[4:5]",
        acc + 3
    ));
    out.line(&format!(
        "global_store_dwordx4 v{tmp}, v[{}:{}], s[4:5] offset:16",
        acc + 4,
        acc + 7
    ));
    out.comment("the same rows into the mirror, when there is one (MIRROR_ARGUMENT), the pass's");
    out.comment("real tokens only");
    mirror_block(&mut out, (weights(1), weights(1) + 1), |out, bf16| {
        out.line(&format!("v_add_u32 v{}, v{tbase}, v3", tmp + 1));
        out.line(&format!("v_cmp_gt_u32 vcc_lo, s33, v{}", tmp + 1));
        out.line("s_and_saveexec_b32 s36, vcc_lo");
        mirror_store(out, acc, tmp, bf16);
        out.line("s_mov_b32 exec_lo, s36");
    });
    out.label(".Lnomirror");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    if exchange {
        compressed_exchange(&mut out, acc, tmp, tbase, weights(0));
    }
    out.finish()
}

/// **The compressed exchange** (TF-P02-095 S19, `s40` the scales' offset): lane `l` holds token
/// `l mod 16`'s eight features `8 (l / 16)` on of the wave's sixteen, so a token's scale is the
/// larger of its two lanes' maxima, met across the halves of the wave. Each value is scaled by
/// the scale's reciprocal, clamped to the largest E4M3 magnitude and narrowed to nearest (S17's
/// compressed exchange); the eight codes go to `token * stride + feature`, the scale to
/// `s40 + (token * stride + feature) / 16 * 4` from the lanes of the first half, here and, for the
/// pass's real tokens, in the mirror. `tmp` holds the byte offset of the lane's `f32` rows.
fn compressed_exchange(out: &mut Source, acc: usize, tmp: usize, tbase: usize, scratch: usize) {
    let (top, other, scale, inverse) = (scratch, scratch + 1, scratch + 2, scratch + 3);
    let (codes, at, scale_at, token) = (scratch + 4, scratch + 6, scratch + 7, scratch + 8);
    out.label(".Lcompressed");
    out.line("s_mov_b32 s62, 0x76543210");
    out.line("s_mov_b32 s63, 0xfedcba98");
    out.line(&format!("s_mov_b32 s44, {:#010x}", 448.0f32.to_bits()));
    out.line(&format!("s_mov_b32 s45, {:#010x}", (-448.0f32).to_bits()));
    out.line(&format!("v_mov_b32 v{top}, 0"));
    for index in 0..8 {
        out.line(&format!("v_maximum_f32 v{top}, |v{}|, v{top}", acc + index));
    }
    out.line(&format!("v_permlanex16_b32 v{other}, v{top}, s62, s63"));
    out.line(&format!("v_maximum_f32 v{top}, v{other}, v{top}"));
    out.line(&format!("v_maximum_f32 v{top}, 0x0da24260, v{top}"));
    out.line(&format!(
        "v_mul_f32 v{scale}, {:#010x}, v{top}",
        (1.0f32 / 448.0).to_bits()
    ));
    out.line(&format!("v_rcp_f32 v{inverse}, v{scale}"));
    out.line("s_nop 1");
    for index in 0..8 {
        let value = acc + index;
        out.line(&format!("v_mul_f32 v{value}, v{inverse}, v{value}"));
        out.line(&format!("v_maximum_f32 v{value}, s45, v{value}"));
        out.line(&format!("v_minimum_f32 v{value}, s44, v{value}"));
    }
    for word in 0..2 {
        let first = acc + 4 * word;
        out.line(&format!(
            "v_cvt_pk_fp8_f32 v{}, v{first}, v{}",
            codes + word,
            first + 1
        ));
        out.line(&format!(
            "v_cvt_pk_fp8_f32 v{}, v{}, v{} op_sel:[0,0,1]",
            codes + word,
            first + 2,
            first + 3
        ));
    }
    out.comment("the codes one byte a value, the scale a word a sixteen of a token's features");
    out.line(&format!("v_lshrrev_b32 v{at}, 2, v{tmp}"));
    out.line(&format!("v_lshrrev_b32 v{scale_at}, 6, v{tmp}"));
    out.line(&format!("v_lshlrev_b32 v{scale_at}, 2, v{scale_at}"));
    out.line(&format!("v_add_u32 v{scale_at}, s40, v{scale_at}"));
    out.line(&format!("v_add_u32 v{token}, v{tbase}, v3"));
    for (base, mirror) in [("s[4:5]", false), ("s[34:35]", true)] {
        if mirror {
            out.line("s_cmp_eq_u64 s[34:35], 0");
            out.line("s_cbranch_scc1 .Lcompressedend");
            out.line(&format!("v_cmp_gt_u32 vcc_lo, s33, v{token}"));
            out.line("s_and_saveexec_b32 s36, vcc_lo");
        }
        out.line(&format!(
            "global_store_dwordx2 v{at}, v[{codes}:{}], {base}",
            codes + 1
        ));
        out.line("v_cmp_gt_u32 vcc_lo, 16, v1");
        out.line("s_and_saveexec_b32 s37, vcc_lo");
        out.line(&format!("global_store_dword v{scale_at}, v{scale}, {base}"));
        out.line("s_mov_b32 exec_lo, s37");
        if mirror {
            out.line("s_mov_b32 exec_lo, s36");
        }
    }
    out.label(".Lcompressedend");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
}

/// **The sixteen-token gated product's epilogue**: every wave's sixteen rows of its sixteen tokens
/// into the group segment, then wave zero forms each token's block of thirty-two features — lane
/// `l` token `l mod 16`, half `l / 16` of the block, as `SiluHalfMx` lays a block out — and stores
/// it where `SiluHalfMx` stores it: `(column / 16) * 512 + 16 * token` from the tile's start, the
/// column the workgroup's first feature row plus sixteen a half.
fn glu_epilogue(out: &mut Source, acc: usize) {
    out.comment("the workgroup's group of sixteen tokens in the tile: its token tile times the");
    out.comment("bytes of a group, features * 32 (TF-P02-101; zero for a pass of one tile)");
    out.line("s_mul_i32 s47, s15, s11");
    out.line("s_lshl_b32 s47, s47, 5");
    out.comment("each wave's accumulator, a lane's eight rows of its token, into the segment");
    out.line("v_lshlrev_b32 v9, 5, v1");
    out.line("v_lshlrev_b32 v26, 10, v2");
    out.line("v_add_u32 v9, v26, v9");
    out.line(&format!("ds_store_b128 v9, v[{acc}:{}]", acc + 3));
    out.line(&format!(
        "ds_store_b128 v9, v[{}:{}] offset:16",
        acc + 4,
        acc + 7
    ));
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.comment("wave zero forms the blocks; the others are done");
    out.line("v_readfirstlane_b32 s46, v2");
    out.line("s_cmp_lg_u32 s46, 0");
    out.line("s_cbranch_scc1 .Lgluend");
    out.comment("this lane's sixteen gate rows and sixteen up rows of its token: rows 0-7 of its");
    out.comment("half's tile from the token's lane, rows 8-15 from the lane sixteen above");
    out.line("v_lshlrev_b32 v9, 10, v4");
    out.line("v_lshlrev_b32 v26, 5, v3");
    out.line("v_add_u32 v9, v26, v9");
    for (base, offset) in [(10, 0), (36, 2048)] {
        for (index, at) in [0, 16, 512, 528].into_iter().enumerate() {
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v9 offset:{}",
                base + 4 * index,
                base + 4 * index + 3,
                offset + at
            ));
        }
    }
    out.line("s_wait_dscnt 0x0");
    out.comment("SiluHalfMx's constants: minus log2 e, one, the sign mask, the identity lanes");
    out.line("s_mov_b32 s10, 0xbfb8aa3b");
    out.line("s_mov_b32 s11, 1.0");
    out.line("s_mov_b32 s21, 0x80000000");
    out.line("s_mov_b32 s40, 0x76543210");
    out.line("s_mov_b32 s41, 0xfedcba98");
    super::mx_quantize::block_tail(out, true);
    out.comment("the block's place in the tile: its half's first column over sixteen times 512,");
    out.comment("plus sixteen bytes a token");
    out.line("v_lshlrev_b32 v9, 4, v4");
    out.line("v_add_u32 v9, s17, v9");
    out.line("v_lshrrev_b32 v9, 4, v9");
    out.line("v_lshlrev_b32 v9, 9, v9");
    out.line("v_lshlrev_b32 v26, 4, v3");
    out.line("v_add_u32 v9, v26, v9");
    out.line("v_add_u32 v9, s47, v9");
    out.line("global_store_dwordx4 v9, v[28:31], s[4:5]");
    out.line("global_store_dwordx4 v9, v[32:35], s[4:5] offset:256");
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Lgluend");
    out.line("s_endpgm");
}

/// One token tile with `flat` false is the tiled sixteen-token shape a small batch wants.
///
/// The wide form (`WIDE_TOKEN_TILES`) is [`write_wide`]; this one keeps one row tile a wave and
/// eight waves a workgroup.
pub fn write_shaped(token_tiles: usize, flat: bool) -> String {
    if token_tiles == WIDE_TOKEN_TILES && !flat {
        return write_wide();
    }
    // **The thirty-two-token tile four waves a workgroup** (TF-P02-095 S12), as the sixteen-token
    // one: a 5120-row plane is eighty workgroups instead of forty on sixty-four compute units.
    let waves = if token_tiles == 2 && !flat {
        NARROW_WAVES
    } else {
        TILED_WAVES
    };
    write_rows(token_tiles, ROW_TILES, waves, flat)
}

/// Waves a workgroup of the thirty-two-token tile holds (TF-P02-095 S12).
pub const NARROW_WAVES: usize = 4;

/// Row tiles a wave of the wide product covers (TF-P02-095 S11).
const WIDE_ROW_TILES: usize = 2;
/// Waves a workgroup of the wide product holds: the same 128 rows a workgroup as before, now two
/// row tiles a wave.
pub const WIDE_WAVES: usize = 4;

/// **The wide product: 32 rows by 64 tokens a wave, four waves a workgroup** (TF-P02-095 S11).
///
/// A wave of the one-row-tile form reads a whole tile of activations from memory for every
/// matrix instruction it issues: sixteen tokens by sixteen contraction values, 512 bytes, for one
/// 16x16x16 product. Measured at 8192 prompt tokens on the 27B Quark file the product ran at 83
/// TFLOPS, 45 % of the 186.6 TFLOPS the card's half-precision instruction reaches, and was 73 % of
/// the whole prefill. Two row tiles a wave read each activation tile once for two products,
/// halving the activation traffic for the same weights; the workgroup keeps its 128 rows and 64
/// tokens, so the grid and every caller are unchanged. **Each output keeps its own accumulator and
/// takes the sixteen-element groups in the same order**, so every value is bit for bit what the
/// one-row-tile form answers.
pub fn write_wide() -> String {
    write_rows(WIDE_TOKEN_TILES, WIDE_ROW_TILES, WIDE_WAVES, false)
}

/// **The wide product at three token tiles: 32 rows by 48 tokens a wave, four waves a workgroup**
/// (TF-P02-101). A batched decode step or a verify pass of 33 to 48 rows is a pass of 64 whose
/// last sixteen rows are padding; the wide product computed them. This is [`write_wide`] with one
/// token tile fewer: the same rows, the same steps in the same order, every output its own
/// accumulator, so every row it answers is bit for bit the wide product's.
pub fn write_t48() -> String {
    write_rows(3, WIDE_ROW_TILES, WIDE_WAVES, false)
}

fn write_rows(token_tiles: usize, row_tiles: usize, waves: usize, flat: bool) -> String {
    assert!(
        !flat || token_tiles == 1,
        "the flat form carries one token and was asked for {token_tiles} tiles"
    );
    assert!(
        !flat || row_tiles == 1,
        "the flat form carries one row tile"
    );
    let token_tiles = token_tiles.max(1);
    #[allow(non_snake_case)]
    let TOKEN_TILES = token_tiles;
    // The code dwords this lane reads, one per group: a half-step's eight at a time in the tiled
    // forms, the whole step's sixteen in the flat one, which loads them together (TF-P02-095).
    let code = 8;
    let code_registers = if flat { 16 } else { 8 * row_tiles };
    let af = code + code_registers;
    // How many of the half-block's eight groups hold their activations at once; see `gemm_q6`.
    // **The flat form holds all eight** (TF-P02-095): a continuation's product is bound by the
    // round trips a step makes, and one wait a half-step instead of four took the MXFP4 product of
    // `ffn_down` from 403 to the figure the evidence records.
    let groups_held = if flat {
        8
    } else {
        (64 / (4 * TOKEN_TILES)).clamp(2, 8)
    };
    let b = af + 4 * row_tiles;
    let acc = b + 4 * TOKEN_TILES * groups_held;
    let dsc = acc + 8 * row_tiles * TOKEN_TILES;
    let wh_base = dsc + (8 * row_tiles).max(16);
    let wh = |row_tile: usize| wh_base + 2 * row_tile;
    let wq = |row_tile: usize| wh_base + 2 * row_tile + 1;
    let xq = wh_base + 2 * row_tiles;
    let xq2 = xq + TOKEN_TILES;
    let rowb = xq2 + TOKEN_TILES;
    let tbase = rowb + 1;
    let tmp = tbase + 1;
    let group = tmp + 4;
    // eight scratch registers for the four packed pairs, then the group scale in half precision
    let pair = tmp + 4;
    let half_scale = pair + 8;
    let accumulator = |row_tile: usize, tile: usize| acc + 8 * (TOKEN_TILES * row_tile + tile);

    let act = |bytes: usize| if flat { bytes / 16 } else { bytes };

    #[allow(non_snake_case)]
    let ROW_GROUPS = if flat { FLAT_WAVES } else { waves };
    let rows_per_group = 16 * row_tiles * ROW_GROUPS;
    let tokens_per_group = 16 * TOKEN_TILES;
    let token_shift = (tokens_per_group - 1).ilog2() + 1;

    let suffix = if flat {
        "_t1".to_string()
    } else if TOKEN_TILES == WIDE_TOKEN_TILES {
        String::new()
    } else {
        format!("_t{}", 16 * TOKEN_TILES)
    };
    let file = format!("{KERNEL}{suffix}_gfx1201_v1.s");
    let mut out = Source::new(
        &file,
        if row_tiles == 1 {
            "gfx1201 MXFP4 matrix product on half-precision WMMA. The four-bit E2M1 code is placed bit for bit into a half-precision number, where it reads as its own value times 2^-14; the E8M0 block scale becomes 2^(e-127) by one shift, is multiplied by 2^14 and applied by one packed multiply, so a single accumulator carries the contraction (two, added at the end, when the host cuts the row's sum)."
        } else {
            "gfx1201 MXFP4 matrix product on half-precision WMMA, two row tiles a wave so each activation tile read serves two matrix instructions. The four-bit E2M1 code is placed bit for bit into a half-precision number, where it reads as its own value times 2^-14; the E8M0 block scale becomes 2^(e-127) by one shift, is multiplied by 2^14 and applied by one packed multiply, so a single accumulator carries the contraction (two, added at the end, when the host cuts the row's sum)."
        },
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line(&format!(
        "s_load_dword s24, s[0:1], {TENSOR_SCALE_ARGUMENT:#x}"
    ));
    out.line("s_load_dword s25, s[0:1], 0x78");
    out.line(&format!("s_load_dword s32, s[0:1], {SPLIT_ARGUMENT:#x}"));
    out.line(&format!(
        "s_load_dwordx4 s[56:59], s[0:1], {CUT_LEVEL_ONE_ARGUMENT:#x}"
    ));
    out.line("s_waitcnt lgkmcnt(0)");
    cut_setup(&mut out);
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    out.line("s_mov_b32 s14, ttmp9");
    out.line("s_and_b32 s15, s14, s13");
    out.line("s_lshr_b32 s16, s14, s12");
    out.line(&format!("s_mul_i32 s17, s16, {rows_per_group}"));
    out.line(&format!("s_lshl_b32 s19, s15, {token_shift}"));
    out.comment("A shift of zero is row-major and anything else is a group stride with an offset");
    out.comment("inside it, exactly as for the other resident products.");
    out.line(&format!("s_mul_i32 s18, s10, {MXFP4_STEP_BYTES}"));
    out.line("s_lshl_b32 s18, s18, s25");
    out.line(&format!("s_lshl_b32 s26, {MXFP4_STEP_BYTES}, s25"));
    out.line("s_lshl_b32 s27, 1, s25");
    out.line("s_add_i32 s27, s27, -1");
    out.line(&format!("s_mul_i32 s20, s10, {}", 16 * 512));
    out.comment("the magnitude field and the sign bit of both halves of a register");
    out.line(&format!("s_mov_b32 s22, {MAGNITUDE_MASK:#010x}"));
    out.line(&format!("s_mov_b32 s23, {SIGN_MASK:#010x}"));
    out.line(&format!("v_and_b32 v{tmp}, {}, v2", ROW_GROUPS - 1));
    out.line(&format!(
        "v_mul_u32_u24 v{rowb}, {}, v{tmp}",
        16 * row_tiles
    ));
    out.line(&format!("v_add_u32 v{rowb}, s17, v{rowb}"));
    out.line(&format!(
        "v_lshrrev_b32 v{tbase}, {}, v2",
        (ROW_GROUPS - 1).ilog2() + 1
    ));
    out.line(&format!(
        "v_mul_u32_u24 v{tbase}, {}, v{tbase}",
        16 * TOKEN_TILES
    ));
    out.line(&format!("v_add_u32 v{tbase}, s19, v{tbase}"));
    out.comment("this lane's half of every group: sixty-four bytes a half, after the scales");
    out.line(&format!("v_lshlrev_b32 v{}, 6, v4", tmp + 1));
    for row_tile in 0..row_tiles {
        if row_tiles > 1 {
            out.comment(&format!("row tile {row_tile}: sixteen rows past the last"));
        }
        out.line(&format!("v_add_u32 v{tmp}, v{rowb}, v3"));
        if row_tile > 0 {
            out.line(&format!("v_add_u32 v{tmp}, {}, v{tmp}", 16 * row_tile));
        }
        out.line(&format!("v_lshrrev_b32 v{group}, s25, v{tmp}"));
        out.line(&format!("v_mul_lo_u32 v{}, s18, v{group}", wh(row_tile)));
        out.line(&format!("v_and_b32 v{group}, s27, v{tmp}"));
        out.line(&format!(
            "v_mul_u32_u24 v{group}, {MXFP4_STEP_BYTES}, v{group}"
        ));
        out.line(&format!("v_add_u32 v{0}, v{group}, v{0}", wh(row_tile)));
        out.line(&format!(
            "v_add_u32 v{}, v{}, v{}",
            wq(row_tile),
            tmp + 1,
            wh(row_tile)
        ));
    }
    if flat {
        out.comment(
            "One token, held once: the lane term is which half of the contraction step this",
        );
        out.comment("lane carries, and every column of the tile reads it.");
        out.line(&format!("v_lshlrev_b32 v{xq}, 4, v4"));
        out.line(&format!("v_add_u32 v{xq2}, {}, v{xq}", act(0x1000)));
    } else {
        out.comment(
            "The activation tile is stored lane-major: the sixteen bytes one lane reads for one",
        );
        out.comment(
            "matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte",
        );
        out.comment("tile, so one instruction fetches that whole tile rather than sixteen rows.");
        out.line(&format!("v_lshlrev_b32 v{}, 4, v1", tmp + 2));
        out.line(&format!("v_lshrrev_b32 v{}, 4, v{tbase}", tmp + 3));
        for tile in 0..TOKEN_TILES {
            out.line(&format!("v_add_u32 v{tmp}, {tile}, v{}", tmp + 3));
            out.line(&format!("v_mul_lo_u32 v{}, s20, v{tmp}", xq + tile));
            out.line(&format!("v_add_u32 v{0}, v{1}, v{0}", xq + tile, tmp + 2));
            out.line(&format!(
                "v_add_u32 v{}, 0x1000, v{}",
                xq2 + tile,
                xq + tile
            ));
        }
    }
    for index in 0..8 * row_tiles * TOKEN_TILES {
        out.line(&format!("v_mov_b32 v{}, 0", acc + index));
    }
    // every accumulator at its output place, for the cut (SPLIT_ARGUMENT)
    let places: Vec<(usize, usize, usize)> = (0..row_tiles)
        .flat_map(|row_tile| {
            (0..TOKEN_TILES).map(move |tile| (row_tile, tile, accumulator(row_tile, tile)))
        })
        .collect();
    // the activation registers are free once the loop is done: the first sum is loaded there
    assert!(
        4 * TOKEN_TILES * groups_held >= 8 * places.len(),
        "the activation registers hold a cut sum's first half"
    );
    out.line("s_mov_b32 s21, 0");
    out.label(".Lsuperblock");
    cut_at_step(&mut out, &places, b, flat, tmp, tbase, rowb, "s[4:5]");
    out.comment("the eight E8M0 block scales of this lane's row, issued with the codes and the");
    out.comment("first activations so that one wait covers all of them");
    for row_tile in 0..row_tiles {
        out.line(&format!(
            "global_load_dwordx2 v[{}:{}], v{}, s[6:7]",
            tmp + 2 * row_tile,
            tmp + 2 * row_tile + 1,
            wh(row_tile)
        ));
    }
    let scales = |out: &mut Source| {
        out.comment("byte e of a scale is the single e << 23, then times 2^14");
        for row_tile in 0..row_tiles {
            for block in 0..8 {
                out.line(&format!(
                    "v_bfe_u32 v{}, v{}, {}, 8",
                    dsc + 8 * row_tile + block,
                    tmp + 2 * row_tile + block / 4,
                    8 * (block % 4)
                ));
                out.line(&format!(
                    "v_lshlrev_b32 v{0}, 23, v{0}",
                    dsc + 8 * row_tile + block
                ));
                out.line(&format!(
                    "v_mul_f32 v{0}, s24, v{0}",
                    dsc + 8 * row_tile + block
                ));
            }
        }
    };
    let slot = |group_local: usize, tile: usize| {
        b + 4 * (TOKEN_TILES * (group_local % groups_held) + tile)
    };
    out.comment("two half blocks of eight groups");
    for half in 0..2 {
        // the flat form issues the whole step's codes at once, the tiled forms a half at a time
        let quads: Vec<usize> = match (flat, half) {
            (true, 0) => (0..4).collect(),
            (true, _) => Vec::new(),
            (false, _) => vec![2 * half, 2 * half + 1],
        };
        for row_tile in 0..row_tiles {
            for quad in &quads {
                let register = if flat {
                    code + 4 * quad
                } else {
                    code + 8 * row_tile + 4 * (quad % 2)
                };
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{}, s[6:7] offset:{}",
                    register,
                    register + 3,
                    wq(row_tile),
                    CODES_OFFSET + 16 * quad
                ));
            }
        }
        for local in 0..8 {
            let group = 8 * half + local;
            if local % groups_held == 0 {
                out.comment("Every group this bank holds is issued before any of them is waited");
                out.comment("on; the wait that follows covers the codes too.");
                for step in 0..groups_held {
                    for tile in 0..TOKEN_TILES {
                        let target = group + step;
                        let base = if target < 8 { xq } else { xq2 } + tile;
                        out.line(&format!(
                            "global_load_dwordx4 v[{}:{}], v{base}, s[8:9] offset:{}",
                            slot(local + step, tile),
                            slot(local + step, tile) + 3,
                            act((target % 8) * 512)
                        ));
                    }
                }
                out.line("s_waitcnt vmcnt(0)");
                if half == 0 && local == 0 {
                    scales(&mut out);
                }
            }
            for row_tile in 0..row_tiles {
                let word = code + local + if flat { 8 * half } else { 8 * row_tile };
                let operand = af + 4 * row_tile;
                out.comment(
                    "Four packed pairs, contraction values (0,2) (1,3) (4,6) (5,7): the magnitude",
                );
                out.comment("shifted to bits 9..11 of each half, the sign to bit 15.");
                unpack_pairs(&mut out, word, operand, pair);
                // group g of sixteen is half of 32-element block g / 2
                out.line(&format!(
                    "v_cvt_f16_f32 v{half_scale}, v{}",
                    dsc + 8 * row_tile + group / 2
                ));
                for index in 0..4 {
                    out.line(&format!(
                        "v_pk_mul_f16 v{0}, v{0}, v{half_scale} op_sel_hi:[1,0]",
                        operand + index
                    ));
                }
            }
            for row_tile in 0..row_tiles {
                let operand = af + 4 * row_tile;
                for tile in 0..TOKEN_TILES {
                    let target = accumulator(row_tile, tile);
                    out.line(&format!(
                        "v_wmma_f32_16x16x16_f16 v[{target}:{}], v[{operand}:{}], v[{}:{}], v[{target}:{}]",
                        target + 7,
                        operand + 3,
                        slot(local, tile),
                        slot(local, tile) + 3,
                        target + 7
                    ));
                }
            }
        }
    }
    for row_tile in 0..row_tiles {
        out.line(&format!("v_add_u32 v{0}, s26, v{0}", wh(row_tile)));
        out.line(&format!("v_add_u32 v{0}, s26, v{0}", wq(row_tile)));
    }
    let activation_step = act(16 * 512);
    for tile in 0..TOKEN_TILES {
        out.line(&format!(
            "v_add_u32 v{0}, {activation_step}, v{0}",
            xq + tile
        ));
        out.line(&format!(
            "v_add_u32 v{0}, {activation_step}, v{0}",
            xq2 + tile
        ));
    }
    out.line("s_add_u32 s21, s21, 1");
    out.line("s_cmp_lt_u32 s21, s10");
    out.line("s_cbranch_scc1 .Lsuperblock");
    add_cut_sum(&mut out, &places, b, flat, tmp, tbase, rowb, "s[4:5]");
    out.comment("the result, token major");
    if flat {
        out.comment(
            "Every column of the tile answered the same token, so only the first is written",
        );
        out.comment("and the buffer downstream holds one token rather than sixteen copies of it.");
        out.line("v_cmp_eq_u32 vcc_lo, 0, v3");
        out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    }
    out.line(&format!("v_lshlrev_b32 v{}, 3, v4", tmp + 2));
    for row_tile in 0..row_tiles {
        for tile in 0..TOKEN_TILES {
            let source = accumulator(row_tile, tile);
            out.line(&format!("v_add_u32 v{tmp}, v{tbase}, v3"));
            if tile > 0 {
                out.line(&format!("v_add_u32 v{tmp}, {}, v{tmp}", 16 * tile));
            }
            out.line(&format!("v_mul_lo_u32 v{tmp}, s11, v{tmp}"));
            out.line(&format!("v_add_u32 v{}, v{rowb}, v{}", tmp + 1, tmp + 2));
            if row_tile > 0 {
                out.line(&format!(
                    "v_add_u32 v{0}, {1}, v{0}",
                    tmp + 1,
                    16 * row_tile
                ));
            }
            out.line(&format!("v_add_u32 v{tmp}, v{}, v{tmp}", tmp + 1));
            out.line(&format!("v_lshlrev_b32 v{tmp}, 2, v{tmp}"));
            out.line(&format!(
                "global_store_dwordx4 v{tmp}, v[{source}:{}], s[4:5]",
                source + 3
            ));
            out.line(&format!(
                "global_store_dwordx4 v{tmp}, v[{}:{}], s[4:5] offset:16",
                source + 4,
                source + 7
            ));
        }
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// Waves a workgroup of the shared-unpack product holds, one per sixty-four tokens.
pub const SHARED_WAVES: usize = 4;
/// Row tiles the shared-unpack workgroup covers: the same two every wave multiplies.
const SHARED_ROW_TILES: usize = 2;
/// Groups of sixteen contraction values one exchange through the group segment carries: one a
/// wave, so each wave unpacks its own group of the four for both row tiles.
const SHARED_GROUPS: usize = SHARED_WAVES;
/// Bytes one unpacked operand of one row tile and one group occupies in the group segment: the
/// four registers of a wave's thirty-two lanes.
const SHARED_FRAGMENT_BYTES: usize = 32 * 16;
/// Bytes one exchange occupies; the segment holds two, so a wave writes the next while the others
/// still read this one.
const SHARED_EXCHANGE_BYTES: usize = SHARED_GROUPS * SHARED_ROW_TILES * SHARED_FRAGMENT_BYTES;
/// The group segment the shared-unpack product declares.
pub const SHARED_SEGMENT_BYTES: usize = 2 * SHARED_EXCHANGE_BYTES;
// `Program::Mxfp4GemmF16T256` declares this many bytes of group segment.
const _: () = assert!(SHARED_SEGMENT_BYTES == 8_192);

/// **The prompt product: 32 rows by 256 tokens a workgroup, the unpacked weights shared through
/// the group segment** (TF-P02-095 S11).
///
/// Measured on the card, the wide product spends a third of its time unpacking: with the unpack
/// left out (a probe, answers wrong) the same loads and matrix instructions ran at 145-150 TFLOPS
/// against 93 with it. The unpack of one row tile and one group of sixteen contraction values is
/// twenty instructions and feeds the four matrix instructions of the wave's sixty-four tokens, and
/// every sixty-four tokens of a prompt pass unpack the same weights again.
///
/// Here the four waves of a workgroup multiply the **same** thirty-two rows over four different
/// sixty-four-token spans, so a group's operand is unpacked once and read four times: in each
/// exchange of four groups, wave `w` unpacks group `4q + w` for both row tiles and stores the two
/// operands in the group segment, every wave waits at the barrier, then reads all eight operands
/// back and issues its thirty-two matrix instructions. The segment holds two exchanges, so the
/// next one is written while the last is still being read; one barrier an exchange covers both
/// hazards. A wave unpacks two operands for thirty-two matrix instructions instead of eight.
///
/// **The arithmetic is the wide product's**: the same operand bits, every output its own
/// accumulator, the sixteen-element groups taken in order, so every value is bit for bit what the
/// sixty-four-token form answers.
pub fn write_shared() -> String {
    write_shared_tiles(WIDE_TOKEN_TILES, SharedWeights::Mxfp4)
}

/// **The four-bit encoding a shared-unpack product reads** (TF-P02-139): MXFP4's 136-byte step (eight
/// E8M0 scales of 32-element blocks, then the codes) or NVFP4's 144-byte step (sixteen E4M3 scales of
/// 16-element groups, then the codes in the same order, `super::gemm_nvfp4`). The codes become
/// half-precision pairs by the same four instructions a pair; only where a group's scale lies and how
/// it becomes a single differ.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum SharedWeights {
    Mxfp4,
    Nvfp4,
}

impl SharedWeights {
    const fn step_bytes(self) -> usize {
        match self {
            Self::Mxfp4 => MXFP4_STEP_BYTES,
            Self::Nvfp4 => super::gemm_nvfp4::NVFP4_STEP_BYTES,
        }
    }

    const fn codes_offset(self) -> usize {
        match self {
            Self::Mxfp4 => CODES_OFFSET,
            Self::Nvfp4 => super::gemm_nvfp4::CODES_OFFSET,
        }
    }

    /// The scale dwords of a step a row tile holds: eight bytes, or sixteen.
    const fn scale_dwords(self) -> usize {
        self.codes_offset() / 4
    }

    const fn kernel(self) -> &'static str {
        match self {
            Self::Mxfp4 => KERNEL,
            Self::Nvfp4 => super::gemm_nvfp4::KERNEL,
        }
    }
}

/// [`write_shared`] at `token_tiles` sixteen-token tiles a wave, over `weights`.
pub(super) fn write_shared_tiles(token_tiles: usize, weights: SharedWeights) -> String {
    let row_tiles = SHARED_ROW_TILES;
    let groups = SHARED_GROUPS;
    // registers
    let acc = 8;
    let accumulator = |row_tile: usize, tile: usize| acc + 8 * (token_tiles * row_tile + tile);
    let b = acc + 8 * row_tiles * token_tiles;
    let slot = |group: usize, tile: usize| b + 4 * (token_tiles * group + tile);
    let operand = b + 4 * token_tiles * groups;
    let read = |group: usize, row_tile: usize| operand + 4 * (row_tiles * group + row_tile);
    let code = operand + 4 * row_tiles * groups;
    let codes = |row_tile: usize, exchange: usize| code + 4 * row_tile + exchange;
    let raw = code + 4 * row_tiles;
    let unpacked = raw + weights.scale_dwords() * row_tiles;
    let pair = unpacked + 4 * row_tiles;
    let half_scale = pair + 8;
    let scale = half_scale + 1;
    let wh = |row_tile: usize| scale + 1 + row_tile;
    let wq = |row_tile: usize| scale + 1 + row_tiles + row_tile;
    let xq = scale + 1 + 2 * row_tiles;
    let xq2 = xq + token_tiles;
    let rowb = xq2 + token_tiles;
    let tbase = rowb + 1;
    let tmp = tbase + 1;
    let store_at = tmp + 4;
    let load_at = store_at + 1;
    let scale_shift = load_at + 1;

    let rows_per_group = 16 * row_tiles;
    let tokens_per_group = 16 * token_tiles * SHARED_WAVES;
    let token_shift = (tokens_per_group - 1).ilog2() + 1;

    let mut out = Source::new(
        &format!("{}_t{tokens_per_group}_gfx1201_v1.s", weights.kernel()),
        if weights == SharedWeights::Nvfp4 {
            "gfx1201 NVFP4 matrix product of a prompt pass on half-precision WMMA: four waves multiply the same thirty-two rows over four sixty-four-token spans, and each group of sixteen contraction values is unpacked once by one wave and shared with the others through the group segment. The four-bit E2M1 code is placed bit for bit into a half-precision number, where it reads as its own value times 2^-14; the E4M3 group scale is converted by the card's FP8 convert, multiplied by the tensor's scale times 2^14 and applied by one packed multiply, so a single accumulator carries the contraction (two, added at the end, when the host cuts the row's sum)."
        } else if token_tiles == 1 {
            "gfx1201 MXFP4 matrix product of a decode batch on half-precision WMMA: four waves multiply the same thirty-two rows over four sixteen-token spans, and each group of sixteen contraction values is unpacked once by one wave and shared with the others through the group segment. The four-bit E2M1 code is placed bit for bit into a half-precision number, where it reads as its own value times 2^-14; the E8M0 block scale becomes 2^(e-127) by one shift, is multiplied by 2^14 and applied by one packed multiply, so a single accumulator carries the contraction (two, added at the end, when the host cuts the row's sum)."
        } else {
            "gfx1201 MXFP4 matrix product of a prompt pass on half-precision WMMA: four waves multiply the same thirty-two rows over four sixty-four-token spans, and each group of sixteen contraction values is unpacked once by one wave and shared with the others through the group segment. The four-bit E2M1 code is placed bit for bit into a half-precision number, where it reads as its own value times 2^-14; the E8M0 block scale becomes 2^(e-127) by one shift, is multiplied by 2^14 and applied by one packed multiply, so a single accumulator carries the contraction (two, added at the end, when the host cuts the row's sum)."
        },
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line(&format!(
        "s_load_dword s24, s[0:1], {TENSOR_SCALE_ARGUMENT:#x}"
    ));
    out.line("s_load_dword s25, s[0:1], 0x78");
    out.line(&format!("s_load_dword s32, s[0:1], {SPLIT_ARGUMENT:#x}"));
    out.comment("the mirror and the tokens it takes (TF-P02-095 S13; zero for none)");
    out.line(&format!(
        "s_load_dwordx2 s[34:35], s[0:1], {MIRROR_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dword s33, s[0:1], {MIRROR_ROWS_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dword s37, s[0:1], {ACCUMULATE_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dwordx2 s[38:39], s[0:1], {CUT_ROWS_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dwordx4 s[56:59], s[0:1], {CUT_LEVEL_ONE_ARGUMENT:#x}"
    ));
    out.line("s_waitcnt lgkmcnt(0)");
    cut_setup(&mut out);
    out.comment("where a cut sum's first half is kept: the output, unless the host names rows");
    out.line("s_cmp_eq_u64 s[38:39], 0");
    out.line("s_cselect_b64 s[38:39], s[4:5], s[38:39]");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    out.line("s_mov_b32 s14, ttmp9");
    out.line("s_and_b32 s15, s14, s13");
    out.line("s_lshr_b32 s16, s14, s12");
    out.line(&format!("s_mul_i32 s17, s16, {rows_per_group}"));
    out.line(&format!("s_lshl_b32 s19, s15, {token_shift}"));
    out.comment("A shift of zero is row-major and anything else is a group stride with an offset");
    out.comment("inside it, exactly as for the other resident products.");
    out.line(&format!("s_mul_i32 s18, s10, {}", weights.step_bytes()));
    out.line("s_lshl_b32 s18, s18, s25");
    out.line(&format!("s_lshl_b32 s26, {}, s25", weights.step_bytes()));
    out.line("s_lshl_b32 s27, 1, s25");
    out.line("s_add_i32 s27, s27, -1");
    out.line(&format!("s_mul_i32 s20, s10, {}", 16 * 512));
    out.comment("the magnitude field and the sign bit of both halves of a register");
    out.line(&format!("s_mov_b32 s22, {MAGNITUDE_MASK:#010x}"));
    out.line(&format!("s_mov_b32 s23, {SIGN_MASK:#010x}"));
    out.comment(&format!(
        "every wave the same rows; wave w the w-th {} tokens of the workgroup's",
        16 * token_tiles
    ));
    out.line(&format!("v_mov_b32 v{rowb}, s17"));
    out.line(&format!("v_mul_u32_u24 v{tbase}, {}, v2", 16 * token_tiles));
    out.line(&format!("v_add_u32 v{tbase}, s19, v{tbase}"));
    out.comment("this lane's half of every group: sixty-four bytes a half, after the scales; and");
    out.comment("the wave's own group of each exchange, four bytes a group");
    out.line(&format!("v_lshlrev_b32 v{}, 6, v4", tmp + 1));
    out.line(&format!("v_lshlrev_b32 v{}, 2, v2", tmp + 3));
    out.line(&format!("v_add_u32 v{0}, v{1}, v{0}", tmp + 1, tmp + 3));
    for row_tile in 0..row_tiles {
        out.comment(&format!("row tile {row_tile}"));
        out.line(&format!("v_add_u32 v{tmp}, v{rowb}, v3"));
        if row_tile > 0 {
            out.line(&format!("v_add_u32 v{tmp}, {}, v{tmp}", 16 * row_tile));
        }
        out.line(&format!("v_lshrrev_b32 v{}, s25, v{tmp}", tmp + 2));
        out.line(&format!(
            "v_mul_lo_u32 v{}, s18, v{}",
            wh(row_tile),
            tmp + 2
        ));
        out.line(&format!("v_and_b32 v{}, s27, v{tmp}", tmp + 2));
        out.line(&format!(
            "v_mul_u32_u24 v{0}, {1}, v{0}",
            tmp + 2,
            weights.step_bytes()
        ));
        out.line(&format!(
            "v_add_u32 v{0}, v{1}, v{0}",
            wh(row_tile),
            tmp + 2
        ));
        out.line(&format!(
            "v_add_u32 v{}, v{}, v{}",
            wq(row_tile),
            tmp + 1,
            wh(row_tile)
        ));
    }
    out.comment("The activation tile is stored lane-major, as for the wide product.");
    out.line(&format!("v_lshlrev_b32 v{}, 4, v1", tmp + 2));
    out.line(&format!("v_lshrrev_b32 v{}, 4, v{tbase}", tmp + 3));
    for tile in 0..token_tiles {
        out.line(&format!("v_add_u32 v{tmp}, {tile}, v{}", tmp + 3));
        out.line(&format!("v_mul_lo_u32 v{}, s20, v{tmp}", xq + tile));
        out.line(&format!("v_add_u32 v{0}, v{1}, v{0}", xq + tile, tmp + 2));
        out.line(&format!(
            "v_add_u32 v{}, 0x1000, v{}",
            xq2 + tile,
            xq + tile
        ));
    }
    out.comment(
        "Group segment addresses: a lane's sixteen bytes of an operand; the store adds the",
    );
    out.comment("wave's group of the exchange. The block of a wave's group is 2q + w / 2, whose");
    out.comment("byte in the scale dword is 2q mod 4 + w / 2.");
    out.line(&format!("v_lshlrev_b32 v{load_at}, 4, v1"));
    out.line(&format!(
        "v_mul_u32_u24 v{store_at}, {}, v2",
        row_tiles * SHARED_FRAGMENT_BYTES
    ));
    out.line(&format!("v_add_u32 v{store_at}, v{load_at}, v{store_at}"));
    if weights == SharedWeights::Nvfp4 {
        out.comment(
            "NVFP4: the wave's group of exchange e is group 4e + w, byte w of scale dword e",
        );
        out.line(&format!("v_lshlrev_b32 v{scale_shift}, 3, v2"));
    } else {
        out.line(&format!("v_lshrrev_b32 v{scale_shift}, 1, v2"));
        out.line(&format!("v_lshlrev_b32 v{scale_shift}, 3, v{scale_shift}"));
    }
    for index in 0..8 * row_tiles * token_tiles {
        out.line(&format!("v_mov_b32 v{}, 0", acc + index));
    }
    // every accumulator at its output place, for the cut (SPLIT_ARGUMENT); the activation
    // registers, free once the loop is done, take the first sum back
    let places: Vec<(usize, usize, usize)> = (0..row_tiles)
        .flat_map(|row_tile| {
            (0..token_tiles).map(move |tile| (row_tile, tile, accumulator(row_tile, tile)))
        })
        .collect();
    assert!(4 * token_tiles * groups >= 8 * places.len());
    out.line("s_mov_b32 s21, 0");
    out.label(".Lsuperblock");
    cut_at_step(&mut out, &places, b, false, tmp, tbase, rowb, "s[38:39]");
    out.comment("this step's scales and the codes of the wave's four groups, both row tiles");
    for row_tile in 0..row_tiles {
        let dwords = weights.scale_dwords();
        out.line(&format!(
            "global_load_dwordx{dwords} v[{}:{}], v{}, s[6:7]",
            raw + dwords * row_tile,
            raw + dwords * row_tile + dwords - 1,
            wh(row_tile)
        ));
        for exchange in 0..4 {
            out.line(&format!(
                "global_load_dword v{}, v{}, s[6:7] offset:{}",
                codes(row_tile, exchange),
                wq(row_tile),
                weights.codes_offset() + 16 * exchange
            ));
        }
    }
    for exchange in 0..4 {
        let buffer = (exchange % 2) * SHARED_EXCHANGE_BYTES;
        out.comment(&format!(
            "exchange {exchange}: groups {}..{}",
            4 * exchange,
            4 * exchange + 3
        ));
        for local in 0..groups {
            let group = 4 * exchange + local;
            for tile in 0..token_tiles {
                let base = if group < 8 { xq } else { xq2 } + tile;
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{base}, s[8:9] offset:{}",
                    slot(local, tile),
                    slot(local, tile) + 3,
                    (group % 8) * 512
                ));
            }
        }
        if exchange == 0 {
            out.comment("the scales and codes were issued first, so they land first");
            out.line(&format!("s_waitcnt vmcnt({})", groups * token_tiles));
        }
        for row_tile in 0..row_tiles {
            if weights == SharedWeights::Nvfp4 {
                out.comment("the wave's group's E4M3 scale, exact in single precision, times the");
                out.comment(
                    "tensor's scale and 2^14, in half precision: the wide product's weight",
                );
                out.line(&format!(
                    "v_lshrrev_b32 v{scale}, v{scale_shift}, v{}",
                    raw + 4 * row_tile + exchange
                ));
                out.line(&format!(
                    "v_cvt_pk_f32_fp8 v[{half_scale}:{scale}], v{scale}"
                ));
                out.line(&format!("v_mul_f32 v{scale}, s24, v{half_scale}"));
            } else {
                out.comment(
                    "the wave's group's block scale, 2^(e-127) times 2^14 in half precision",
                );
                out.line(&format!(
                    "v_lshrrev_b32 v{scale}, v{scale_shift}, v{}",
                    raw + 2 * row_tile + exchange / 2
                ));
                out.line(&format!(
                    "v_bfe_u32 v{scale}, v{scale}, {}, 8",
                    8 * ((2 * exchange) % 4)
                ));
                out.line(&format!("v_lshlrev_b32 v{scale}, 23, v{scale}"));
                out.line(&format!("v_mul_f32 v{scale}, s24, v{scale}"));
            }
            out.line(&format!("v_cvt_f16_f32 v{half_scale}, v{scale}"));
            let word = codes(row_tile, exchange);
            for (index, (magnitude, sign)) in PAIRS.iter().enumerate() {
                let (placed, signed) = (pair + 2 * index, pair + 2 * index + 1);
                if *magnitude >= 0 {
                    out.line(&format!("v_lshlrev_b32 v{placed}, {magnitude}, v{word}"));
                } else {
                    out.line(&format!("v_lshrrev_b32 v{placed}, {}, v{word}", -magnitude));
                }
                if *sign > 0 {
                    out.line(&format!("v_lshlrev_b32 v{signed}, {sign}, v{word}"));
                    out.line(&format!("v_and_b32 v{signed}, s23, v{signed}"));
                } else {
                    out.line(&format!("v_and_b32 v{signed}, s23, v{word}"));
                }
                out.line(&format!(
                    "v_and_or_b32 v{}, v{placed}, s22, v{signed}",
                    unpacked + 4 * row_tile + index
                ));
            }
            for index in 0..4 {
                out.line(&format!(
                    "v_pk_mul_f16 v{0}, v{0}, v{half_scale} op_sel_hi:[1,0]",
                    unpacked + 4 * row_tile + index
                ));
            }
            out.line(&format!(
                "ds_store_b128 v{store_at}, v[{}:{}] offset:{}",
                unpacked + 4 * row_tile,
                unpacked + 4 * row_tile + 3,
                buffer + row_tile * SHARED_FRAGMENT_BYTES
            ));
        }
        out.comment("every wave's operands are in the segment, and every wave is done with the");
        out.comment("exchange before last, whose half of the segment the next exchange writes");
        out.line("s_wait_dscnt 0x0");
        out.line("s_barrier_signal -1");
        out.line("s_barrier_wait -1");
        for local in 0..groups {
            for row_tile in 0..row_tiles {
                out.line(&format!(
                    "ds_load_b128 v[{}:{}], v{load_at} offset:{}",
                    read(local, row_tile),
                    read(local, row_tile) + 3,
                    buffer + (row_tiles * local + row_tile) * SHARED_FRAGMENT_BYTES
                ));
            }
        }
        out.line("s_waitcnt vmcnt(0)");
        for local in 0..groups {
            out.line(&format!(
                "s_wait_dscnt {:#x}",
                row_tiles * (groups - 1 - local)
            ));
            for row_tile in 0..row_tiles {
                for tile in 0..token_tiles {
                    let target = accumulator(row_tile, tile);
                    out.line(&format!(
                        "v_wmma_f32_16x16x16_f16 v[{target}:{}], v[{}:{}], v[{}:{}], v[{target}:{}]",
                        target + 7,
                        read(local, row_tile),
                        read(local, row_tile) + 3,
                        slot(local, tile),
                        slot(local, tile) + 3,
                        target + 7
                    ));
                }
            }
        }
    }
    for row_tile in 0..row_tiles {
        out.line(&format!("v_add_u32 v{0}, s26, v{0}", wh(row_tile)));
        out.line(&format!("v_add_u32 v{0}, s26, v{0}", wq(row_tile)));
    }
    for tile in 0..token_tiles {
        out.line(&format!("v_add_u32 v{0}, {1}, v{0}", xq + tile, 16 * 512));
        out.line(&format!("v_add_u32 v{0}, {1}, v{0}", xq2 + tile, 16 * 512));
    }
    out.line("s_add_u32 s21, s21, 1");
    out.line("s_cmp_lt_u32 s21, s10");
    out.line("s_cbranch_scc1 .Lsuperblock");
    add_cut_sum(&mut out, &places, b, false, tmp, tbase, rowb, "s[38:39]");
    add_residual(&mut out, &places, b, tmp, tbase, rowb);
    out.comment("the result, token major");
    out.line(&format!("v_lshlrev_b32 v{}, 3, v4", tmp + 2));
    for row_tile in 0..row_tiles {
        for tile in 0..token_tiles {
            let source = accumulator(row_tile, tile);
            out.line(&format!("v_add_u32 v{tmp}, v{tbase}, v3"));
            if tile > 0 {
                out.line(&format!("v_add_u32 v{tmp}, {}, v{tmp}", 16 * tile));
            }
            out.line(&format!("v_mul_lo_u32 v{tmp}, s11, v{tmp}"));
            out.line(&format!("v_add_u32 v{}, v{rowb}, v{}", tmp + 1, tmp + 2));
            if row_tile > 0 {
                out.line(&format!(
                    "v_add_u32 v{0}, {1}, v{0}",
                    tmp + 1,
                    16 * row_tile
                ));
            }
            out.line(&format!("v_add_u32 v{tmp}, v{}, v{tmp}", tmp + 1));
            out.line(&format!("v_lshlrev_b32 v{tmp}, 2, v{tmp}"));
            out.line(&format!(
                "global_store_dwordx4 v{tmp}, v[{source}:{}], s[4:5]",
                source + 3
            ));
            out.line(&format!(
                "global_store_dwordx4 v{tmp}, v[{}:{}], s[4:5] offset:16",
                source + 4,
                source + 7
            ));
        }
    }
    // **The same rows into the mirror, when there is one** (TF-P02-095 S13): a tensor-parallel
    // pair's partial, written into the other card's buffer as it is written into this card's, the
    // pass's real tokens only, so no copy pass carries it across.
    mirror_block(&mut out, (b, b + 1), |out, bf16| {
        for row_tile in 0..row_tiles {
            for tile in 0..token_tiles {
                let source = accumulator(row_tile, tile);
                out.line(&format!("v_add_u32 v{tmp}, v{tbase}, v3"));
                if tile > 0 {
                    out.line(&format!("v_add_u32 v{tmp}, {}, v{tmp}", 16 * tile));
                }
                out.line(&format!("v_cmp_gt_u32 vcc_lo, s33, v{tmp}"));
                out.line("s_and_saveexec_b32 s36, vcc_lo");
                out.line(&format!("v_mul_lo_u32 v{tmp}, s11, v{tmp}"));
                out.line(&format!("v_add_u32 v{}, v{rowb}, v{}", tmp + 1, tmp + 2));
                if row_tile > 0 {
                    out.line(&format!(
                        "v_add_u32 v{0}, {1}, v{0}",
                        tmp + 1,
                        16 * row_tile
                    ));
                }
                out.line(&format!("v_add_u32 v{tmp}, v{}, v{tmp}", tmp + 1));
                out.line(&format!("v_lshlrev_b32 v{tmp}, 2, v{tmp}"));
                mirror_store(out, source, tmp, bf16);
                out.line("s_mov_b32 exec_lo, s36");
            }
        }
    });
    out.label(".Lnomirror");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// Bytes one step of a sixteen-token activation tile occupies: sixteen groups of 512.
const SHARED_ACTIVATION_STEP_BYTES: usize = 16 * 512;

/// Where the host writes the up projection's weights among the gated product's arguments.
pub const GLU_UP_ARGUMENT: usize = 0x80;
/// The gated product's group segment: two exchanges of four groups by four row tiles.
pub const GLU_SEGMENT_BYTES: usize = 2 * 4 * 4 * 32 * 16;
const _: () = assert!(GLU_SEGMENT_BYTES == 16_384);
/// Features one workgroup of the gated product answers: two row tiles of the gate and the same
/// two of the up projection.
pub const GLU_FEATURES_PER_GROUP: usize = 32;

/// **The prompt's gate and up products with the gated activation and its quantization as their
/// epilogue** (TF-P02-095 S16).
///
/// A prompt pass ran the gate product and the up product into two single-precision rows, then
/// `SiluHalfMx` read both back, formed `gate · up · σ(gate)`, narrowed it to half precision and
/// quantized it in 32-element blocks into the tile the down product reads. At 256 tokens the two
/// rows are 36 MB that leave the card's caches before the activation reads them back.
///
/// Here one workgroup multiplies thirty-two features of the gate and the same thirty-two of the up
/// projection over the pass's 256 tokens — the 256-token product's shared unpack and pipeline over
/// four row tiles, two from each plane — and finishes in registers: a lane holds token `l mod 16`
/// and features `8h .. 8h + 7` (`h = l / 16`) of each row tile, which are exactly the eight
/// halves the tile's lane `l` carries for that group of sixteen features, and the two lanes `l`
/// and `l ± 16` hold a whole 32-element block between them. So each value goes through
/// `SiluHalfMx`'s instructions in their order (the logistic as `exp`, add one, reciprocal; gate
/// times up, times it; the narrowing and its exact widening; the block's largest magnitude across
/// the two lanes by `v_permlanex16_b32`; Quark's even scale and three-range rounding) and is stored
/// where that program stores it. The sums are the 256-token product's, bit for bit, so every half
/// of the tile is the one the three programs leave.
#[allow(clippy::too_many_lines)]
pub fn write_glu() -> String {
    let token_tiles = WIDE_TOKEN_TILES;
    let row_tiles = 4;
    let groups = SHARED_GROUPS;
    let exchange_bytes = groups * row_tiles * SHARED_FRAGMENT_BYTES;
    assert_eq!(2 * exchange_bytes, GLU_SEGMENT_BYTES);
    // registers
    let acc = 8;
    let accumulator = |row_tile: usize, tile: usize| acc + 8 * (token_tiles * row_tile + tile);
    let act = acc + 8 * row_tiles * token_tiles;
    // two buffers of a group's activation operands, a group in buffer `group % 2`
    let slot = |buffer: usize, tile: usize| act + 4 * (token_tiles * buffer + tile);
    let operand = act + 2 * 4 * token_tiles;
    // two buffers of a group's weight operands, a local group in buffer `local % 2`
    let read = |buffer: usize, row_tile: usize| operand + 4 * (row_tiles * buffer + row_tile);
    let code = operand + 2 * 4 * row_tiles;
    // two sets of an exchange's codes, exchange `e` in set `e % 2`
    let codes = |set: usize, row_tile: usize| code + row_tiles * set + row_tile;
    let raw = code + 2 * row_tiles;
    let unpacked = raw + 2 * row_tiles;
    let pair = unpacked + 4;
    let half_scale = pair + 8;
    let scale = half_scale + 1;
    let wh = |row_tile: usize| scale + 1 + row_tile;
    let wq = |row_tile: usize| scale + 1 + row_tiles + row_tile;
    let xq = scale + 1 + 2 * row_tiles;
    let rowb = xq + token_tiles;
    let tbase = rowb + 1;
    let tmp = tbase + 1;
    let store_at = tmp + 4;
    let load_at = store_at + 1;
    let scale_shift = load_at + 1;
    assert!(scale_shift < 256);
    // scalar bases of this step and the next: the gate's weights, the up projection's, activations
    let (gate_now, gate_next) = ("s[40:41]", "s[42:43]");
    let (tile_now, tile_next) = ("s[44:45]", "s[46:47]");
    let (up_now, up_next) = ("s[52:53]", "s[54:55]");
    let weights_now = |row_tile: usize| if row_tile < 2 { gate_now } else { up_now };
    let weights_next = |row_tile: usize| if row_tile < 2 { gate_next } else { up_next };

    let tokens_per_group = 16 * token_tiles * SHARED_WAVES;
    let token_shift = (tokens_per_group - 1).ilog2() + 1;

    let mut out = Source::new(
        "mxfp4_gemm_f16_t256_glu_gfx1201_v1.s",
        "gfx1201 MXFP4 gate and up products of a prompt pass on half-precision WMMA with the gated activation and its MXFP4 quantization as the epilogue: four waves multiply thirty-two features of the gate and the same thirty-two of the up projection over four sixty-four-token spans, each group of sixteen contraction values unpacked once and shared through the group segment, and every value then goes through SiluHalfMx's instructions in registers into the lane-major half-precision tile the down product reads.",
    );
    out.comment("s[4:5] tile, s[6:7] gate weights, s[8:9] activations, s10 steps, s11 features,");
    out.comment("s12/s13 token-tile shift and mask, s24 the code scale, s25 the row-group shift,");
    out.comment("s[30:31] up weights");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line(&format!(
        "s_load_dword s24, s[0:1], {TENSOR_SCALE_ARGUMENT:#x}"
    ));
    out.line("s_load_dword s25, s[0:1], 0x78");
    out.line(&format!(
        "s_load_dwordx2 s[30:31], s[0:1], {GLU_UP_ARGUMENT:#x}"
    ));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    out.line("s_mov_b32 s14, ttmp9");
    out.line("s_and_b32 s15, s14, s13");
    out.line("s_lshr_b32 s16, s14, s12");
    out.line(&format!("s_mul_i32 s17, s16, {GLU_FEATURES_PER_GROUP}"));
    out.line(&format!("s_lshl_b32 s19, s15, {token_shift}"));
    out.comment("A shift of zero is row-major and anything else is a group stride with an offset");
    out.comment("inside it, exactly as for the other resident products.");
    out.line(&format!("s_mul_i32 s18, s10, {MXFP4_STEP_BYTES}"));
    out.line("s_lshl_b32 s18, s18, s25");
    out.line(&format!("s_lshl_b32 s26, {MXFP4_STEP_BYTES}, s25"));
    out.line("s_lshl_b32 s27, 1, s25");
    out.line("s_add_i32 s27, s27, -1");
    out.line(&format!(
        "s_mul_i32 s20, s10, {SHARED_ACTIVATION_STEP_BYTES}"
    ));
    out.comment("the magnitude field and the sign bit of both halves of a register");
    out.line(&format!("s_mov_b32 s22, {MAGNITUDE_MASK:#010x}"));
    out.line(&format!("s_mov_b32 s23, {SIGN_MASK:#010x}"));
    out.comment("the first step's bases");
    out.line("s_mov_b64 s[40:41], s[6:7]");
    out.line("s_mov_b64 s[44:45], s[8:9]");
    out.line("s_mov_b64 s[52:53], s[30:31]");
    out.comment("every wave the same features; wave w the w-th sixty-four tokens of the group's");
    out.line(&format!("v_mov_b32 v{rowb}, s17"));
    out.line(&format!("v_mul_u32_u24 v{tbase}, {}, v2", 16 * token_tiles));
    out.line(&format!("v_add_u32 v{tbase}, s19, v{tbase}"));
    out.comment("this lane's half of every group: sixty-four bytes a half, after the scales; and");
    out.comment("the wave's own group of each exchange, four bytes a group");
    out.line(&format!("v_lshlrev_b32 v{}, 6, v4", tmp + 1));
    out.line(&format!("v_lshlrev_b32 v{}, 2, v2", tmp + 3));
    out.line(&format!("v_add_u32 v{0}, v{1}, v{0}", tmp + 1, tmp + 3));
    for row_tile in 0..row_tiles {
        out.comment(&format!(
            "row tile {row_tile}: features {}..{} of the {}",
            16 * (row_tile % 2),
            16 * (row_tile % 2) + 15,
            if row_tile < 2 {
                "gate"
            } else {
                "up projection"
            }
        ));
        out.line(&format!("v_add_u32 v{tmp}, v{rowb}, v3"));
        if row_tile % 2 > 0 {
            out.line(&format!("v_add_u32 v{tmp}, 16, v{tmp}"));
        }
        out.line(&format!("v_lshrrev_b32 v{}, s25, v{tmp}", tmp + 2));
        out.line(&format!(
            "v_mul_lo_u32 v{}, s18, v{}",
            wh(row_tile),
            tmp + 2
        ));
        out.line(&format!("v_and_b32 v{}, s27, v{tmp}", tmp + 2));
        out.line(&format!(
            "v_mul_u32_u24 v{0}, {MXFP4_STEP_BYTES}, v{0}",
            tmp + 2
        ));
        out.line(&format!(
            "v_add_u32 v{0}, v{1}, v{0}",
            wh(row_tile),
            tmp + 2
        ));
        out.line(&format!(
            "v_add_u32 v{}, v{}, v{}",
            wq(row_tile),
            tmp + 1,
            wh(row_tile)
        ));
    }
    out.comment("The activation tile is stored lane-major, as for the wide product.");
    out.line(&format!("v_lshlrev_b32 v{}, 4, v1", tmp + 2));
    out.line(&format!("v_lshrrev_b32 v{}, 4, v{tbase}", tmp + 3));
    for tile in 0..token_tiles {
        out.line(&format!("v_add_u32 v{tmp}, {tile}, v{}", tmp + 3));
        out.line(&format!("v_mul_lo_u32 v{}, s20, v{tmp}", xq + tile));
        out.line(&format!("v_add_u32 v{0}, v{1}, v{0}", xq + tile, tmp + 2));
    }
    out.comment(
        "Group segment addresses: a lane's sixteen bytes of an operand; the store adds the",
    );
    out.comment("wave's group of the exchange. The block of a wave's group is 2q + w / 2, whose");
    out.comment("byte in the scale dword is 2q mod 4 + w / 2.");
    out.line(&format!("v_lshlrev_b32 v{load_at}, 4, v1"));
    out.line(&format!(
        "v_mul_u32_u24 v{store_at}, {}, v2",
        row_tiles * SHARED_FRAGMENT_BYTES
    ));
    out.line(&format!("v_add_u32 v{store_at}, v{load_at}, v{store_at}"));
    out.line(&format!("v_lshrrev_b32 v{scale_shift}, 1, v2"));
    out.line(&format!("v_lshlrev_b32 v{scale_shift}, 3, v{scale_shift}"));
    for index in 0..8 * row_tiles * token_tiles {
        out.line(&format!("v_mov_b32 v{}, 0", acc + index));
    }
    // A step's scales, an exchange's codes and a group's activation operands.
    let load_scales = |out: &mut Source, next: bool| {
        for row_tile in 0..row_tiles {
            out.line(&format!(
                "global_load_dwordx2 v[{}:{}], v{}, {}",
                raw + 2 * row_tile,
                raw + 2 * row_tile + 1,
                wh(row_tile),
                if next {
                    weights_next(row_tile)
                } else {
                    weights_now(row_tile)
                }
            ));
        }
    };
    let load_codes = |out: &mut Source, next: bool, exchange: usize| {
        for row_tile in 0..row_tiles {
            out.line(&format!(
                "global_load_dword v{}, v{}, {} offset:{}",
                codes(exchange % 2, row_tile),
                wq(row_tile),
                if next {
                    weights_next(row_tile)
                } else {
                    weights_now(row_tile)
                },
                CODES_OFFSET + 16 * exchange
            ));
        }
    };
    let load_group = |out: &mut Source, base: &str, group: usize| {
        for tile in 0..token_tiles {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{}, {base} offset:{}",
                slot(group % 2, tile),
                slot(group % 2, tile) + 3,
                xq + tile,
                group * 512
            ));
        }
    };
    let unpack = |out: &mut Source, exchange: usize, set: usize, buffer: usize| {
        for row_tile in 0..row_tiles {
            out.comment("the wave's group's block scale, 2^(e-127) times 2^14 in half precision");
            out.line(&format!(
                "v_lshrrev_b32 v{scale}, v{scale_shift}, v{}",
                raw + 2 * row_tile + exchange / 2
            ));
            out.line(&format!(
                "v_bfe_u32 v{scale}, v{scale}, {}, 8",
                8 * ((2 * exchange) % 4)
            ));
            out.line(&format!("v_lshlrev_b32 v{scale}, 23, v{scale}"));
            out.line(&format!("v_mul_f32 v{scale}, s24, v{scale}"));
            out.line(&format!("v_cvt_f16_f32 v{half_scale}, v{scale}"));
            let word = codes(set, row_tile);
            for (index, (magnitude, sign)) in PAIRS.iter().enumerate() {
                let (placed, signed) = (pair + 2 * index, pair + 2 * index + 1);
                if *magnitude >= 0 {
                    out.line(&format!("v_lshlrev_b32 v{placed}, {magnitude}, v{word}"));
                } else {
                    out.line(&format!("v_lshrrev_b32 v{placed}, {}, v{word}", -magnitude));
                }
                if *sign > 0 {
                    out.line(&format!("v_lshlrev_b32 v{signed}, {sign}, v{word}"));
                    out.line(&format!("v_and_b32 v{signed}, s23, v{signed}"));
                } else {
                    out.line(&format!("v_and_b32 v{signed}, s23, v{word}"));
                }
                out.line(&format!(
                    "v_and_or_b32 v{}, v{placed}, s22, v{signed}",
                    unpacked + index
                ));
            }
            for index in 0..4 {
                out.line(&format!(
                    "v_pk_mul_f16 v{0}, v{0}, v{half_scale} op_sel_hi:[1,0]",
                    unpacked + index
                ));
            }
            out.line(&format!(
                "ds_store_b128 v{store_at}, v[{}:{}] offset:{}",
                unpacked,
                unpacked + 3,
                buffer + row_tile * SHARED_FRAGMENT_BYTES
            ));
        }
    };
    let mut queue = LoadQueue::default();
    out.comment("the first step's scales, its first two exchanges' codes and its first two groups");
    load_scales(&mut out, false);
    queue.issue("raw", row_tiles);
    load_codes(&mut out, false, 0);
    queue.issue("codes 0", row_tiles);
    load_codes(&mut out, false, 1);
    queue.issue("codes 1", row_tiles);
    load_group(&mut out, tile_now, 0);
    queue.issue("group 0", token_tiles);
    load_group(&mut out, tile_now, 1);
    queue.issue("group 1", token_tiles);
    queue.wait(&mut out, "codes 1");
    out.comment("the first exchange's operands");
    unpack(&mut out, 0, 0, 0);
    let top = queue.clone();
    out.line("s_mov_b32 s21, 0");
    out.label(".Lsuperblock");
    out.comment("the next step's bases, or this step's again at the last: its loads stay inside");
    out.line("s_add_u32 s48, s21, 1");
    out.line("s_cmp_lt_u32 s48, s10");
    out.line("s_cselect_b32 s49, s26, 0");
    out.line(&format!(
        "s_cselect_b32 s50, {SHARED_ACTIVATION_STEP_BYTES:#x}, 0"
    ));
    out.line("s_add_u32 s42, s40, s49");
    out.line("s_addc_u32 s43, s41, 0");
    out.line("s_add_u32 s54, s52, s49");
    out.line("s_addc_u32 s55, s53, 0");
    out.line("s_add_u32 s46, s44, s50");
    out.line("s_addc_u32 s47, s45, 0");
    for exchange in 0..4 {
        let buffer = (exchange % 2) * exchange_bytes;
        out.comment(&format!(
            "exchange {exchange}: groups {}..{}",
            4 * exchange,
            4 * exchange + 3
        ));
        out.comment("every wave's operands of this exchange are in the segment, and every wave is");
        out.comment("done with the last one, whose half of the segment the next unpack writes");
        out.line("s_wait_dscnt 0x0");
        out.line("s_barrier_signal -1");
        out.line("s_barrier_wait -1");
        let load_operands = |out: &mut Source, local: usize| {
            for row_tile in 0..row_tiles {
                out.line(&format!(
                    "ds_load_b128 v[{}:{}], v{load_at} offset:{}",
                    read(local % 2, row_tile),
                    read(local % 2, row_tile) + 3,
                    buffer + (row_tiles * local + row_tile) * SHARED_FRAGMENT_BYTES
                ));
            }
        };
        load_operands(&mut out, 0);
        out.comment("the next exchange's operands, while this one's are read");
        let next = (exchange + 1) % 4;
        if exchange == 3 {
            queue.wait(&mut out, "next codes 0");
        } else {
            queue.wait(&mut out, &format!("codes {next}"));
        }
        unpack(&mut out, next, next % 2, (next % 2) * exchange_bytes);
        if exchange == 2 {
            out.comment("the next step's scales, the step's own all read");
            load_scales(&mut out, true);
            queue.issue("next raw", row_tiles);
        }
        if exchange >= 2 {
            load_codes(&mut out, true, exchange - 2);
            queue.issue(&format!("next codes {}", exchange - 2), row_tiles);
        } else {
            load_codes(&mut out, false, exchange + 2);
            queue.issue(&format!("codes {}", exchange + 2), row_tiles);
        }
        for local in 0..groups {
            let group = 4 * exchange + local;
            if local + 1 < groups {
                load_operands(&mut out, local + 1);
            }
            queue.wait(&mut out, &format!("group {group}"));
            let after = match local {
                0 => 2 * row_tiles,
                _ if local + 1 < groups => row_tiles,
                _ => 0,
            };
            out.line(&format!("s_wait_dscnt {after:#x}"));
            for row_tile in 0..row_tiles {
                for tile in 0..token_tiles {
                    let target = accumulator(row_tile, tile);
                    out.line(&format!(
                        "v_wmma_f32_16x16x16_f16 v[{target}:{}], v[{}:{}], v[{}:{}], v[{target}:{}]",
                        target + 7,
                        read(local % 2, row_tile),
                        read(local % 2, row_tile) + 3,
                        slot(group % 2, tile),
                        slot(group % 2, tile) + 3,
                        target + 7
                    ));
                }
            }
            if group + 2 < 16 {
                load_group(&mut out, tile_now, group + 2);
                queue.issue(&format!("group {}", group + 2), token_tiles);
            } else {
                load_group(&mut out, tile_next, group + 2 - 16);
                queue.issue(&format!("next group {}", group + 2 - 16), token_tiles);
            }
        }
    }
    queue.next_step();
    assert_eq!(queue, top, "the loop leaves the loads it found");
    out.line("s_mov_b64 s[40:41], s[42:43]");
    out.line("s_mov_b64 s[44:45], s[46:47]");
    out.line("s_mov_b64 s[52:53], s[54:55]");
    out.line("s_add_u32 s21, s21, 1");
    out.line("s_cmp_lt_u32 s21, s10");
    out.line("s_cbranch_scc1 .Lsuperblock");
    out.comment("the loads the last step issued for a step that is not there");
    out.line("s_waitcnt vmcnt(0)");
    // ---- the epilogue: SiluHalfMx in registers -----------------------------------------------
    out.comment("**The gated activation of every value, then its block quantization**, token tile");
    out.comment(
        "by token tile: v[x] the gate value of feature 8h + i of row tile r (x = 16 r' + i",
    );
    out.comment("over the two gate tiles), its up value beside it, the tile's halves at the end.");
    let values = act; // sixteen values a lane: two row tiles of eight
    let logistic = act + 16;
    let (amax, other) = (act + 17, act + 18);
    let (two_s, two_minus_s) = (act + 19, act + 20);
    let (y, r0, r1, r2, sign) = (act + 21, act + 22, act + 23, act + 24, act + 25);
    let packed = act + 26; // eight dwords
    let address = act + 34;
    assert!(address < code + 2 * row_tiles);
    out.line("s_mov_b32 s21, 0x80000000");
    out.line("s_mov_b32 s56, 0x76543210");
    out.line("s_mov_b32 s57, 0xfedcba98");
    out.comment("the lane's slot in the tile: 16 (t mod 16) + 256 h past its group of features");
    out.line(&format!("v_lshlrev_b32 v{tmp}, 4, v3"));
    out.line(&format!("v_lshlrev_b32 v{}, 8, v4", tmp + 1));
    out.line(&format!("v_add_u32 v{tmp}, v{tmp}, v{}", tmp + 1));
    out.comment("and the group's two sets of sixteen features: (feature / 16) * 512");
    out.line(&format!("v_lshlrev_b32 v{}, 5, v{rowb}", tmp + 1));
    out.line(&format!("v_add_u32 v{tmp}, v{tmp}, v{}", tmp + 1));
    out.comment("the bytes of one group of sixteen tokens: features * 32");
    out.line("s_lshl_b32 s58, s11, 5");
    for tile in 0..token_tiles {
        out.comment(&format!("token tile {tile}"));
        for half in 0..2 {
            for index in 0..8 {
                let x = values + 8 * half + index;
                let gate = accumulator(half, tile) + index;
                let up = accumulator(2 + half, tile) + index;
                out.line(&format!("v_mul_f32 v{logistic}, v{gate}, 0xbfb8aa3b"));
                out.line(&format!("v_exp_f32 v{logistic}, v{logistic}"));
                out.line(&format!("v_add_f32 v{logistic}, 1.0, v{logistic}"));
                out.line(&format!("v_rcp_f32 v{logistic}, v{logistic}"));
                out.line(&format!("v_mul_f32 v{x}, v{gate}, v{up}"));
                out.line(&format!("v_mul_f32 v{x}, v{x}, v{logistic}"));
            }
        }
        out.comment("the conversion's narrowing, and the half widened back, exactly");
        for index in 0..16 {
            out.line(&format!("v_cvt_f16_f32 v{logistic}, v{}", values + index));
            out.line(&format!("v_cvt_f32_f16 v{}, v{logistic}", values + index));
        }
        out.comment("amax over the block: this lane's sixteen, then the other half's lane");
        out.line(&format!("v_mov_b32 v{amax}, 0"));
        for index in 0..16 {
            out.line(&format!(
                "v_maximum_f32 v{amax}, |v{}|, v{amax}",
                values + index
            ));
        }
        out.line(&format!("v_permlanex16_b32 v{other}, v{amax}, s56, s57"));
        out.line(&format!("v_maximum_f32 v{amax}, v{amax}, v{other}"));
        out.line(&format!("v_add_u32 v{amax}, 0x200000, v{amax}"));
        out.line(&format!("v_bfe_u32 v{amax}, v{amax}, 23, 8"));
        out.line(&format!("v_subrev_nc_u32 v{amax}, 129, v{amax}"));
        out.line(&format!("v_max_i32 v{amax}, 0xffffff81, v{amax}"));
        out.line(&format!("v_add_u32 v{two_s}, 127, v{amax}"));
        out.line(&format!("v_lshlrev_b32 v{two_s}, 23, v{two_s}"));
        out.line(&format!("v_sub_nc_u32 v{two_minus_s}, 127, v{amax}"));
        out.line(&format!("v_lshlrev_b32 v{two_minus_s}, 23, v{two_minus_s}"));
        for index in 0..16 {
            let x = values + index;
            out.line(&format!("v_mul_f32 v{y}, v{two_minus_s}, |v{x}|"));
            out.line(&format!("v_add_f32 v{r0}, v{y}, v{y}"));
            out.line(&format!("v_rndne_f32 v{r0}, v{r0}"));
            out.line(&format!("v_mul_f32 v{r0}, 0.5, v{r0}"));
            out.line(&format!("v_rndne_f32 v{r1}, v{y}"));
            out.line(&format!("v_mul_f32 v{r2}, 0.5, v{y}"));
            out.line(&format!("v_rndne_f32 v{r2}, v{r2}"));
            out.line(&format!("v_add_f32 v{r2}, v{r2}, v{r2}"));
            out.line(&format!("v_minimum_f32 v{r2}, 0x40c00000, v{r2}"));
            out.line(&format!("v_cmp_gt_f32 vcc_lo, 4.0, v{y}"));
            out.line(&format!("v_cndmask_b32 v{r2}, v{r2}, v{r1}, vcc_lo"));
            out.line(&format!("v_cmp_gt_f32 vcc_lo, 2.0, v{y}"));
            out.line(&format!("v_cndmask_b32 v{r2}, v{r2}, v{r0}, vcc_lo"));
            out.line(&format!("v_mul_f32 v{r2}, v{two_s}, v{r2}"));
            out.line(&format!("v_and_b32 v{sign}, s21, v{x}"));
            out.line(&format!("v_cmp_neq_f32 vcc_lo, 0, v{r2}"));
            out.line(&format!("v_cndmask_b32 v{sign}, 0, v{sign}, vcc_lo"));
            out.line(&format!("v_or_b32 v{x}, v{r2}, v{sign}"));
        }
        out.comment("narrowed and packed in the lane order the products read: 0 2, 1 3, 4 6, 5 7");
        for half in 0..2 {
            let base = values + 8 * half;
            for (index, (low, high)) in [(0, 2), (1, 3), (4, 6), (5, 7)].into_iter().enumerate() {
                out.line(&format!(
                    "v_cvt_pk_rtz_f16_f32 v{}, v{}, v{}",
                    packed + 4 * half + index,
                    base + low,
                    base + high
                ));
            }
        }
        out.comment(
            "the token tile's group of sixteen tokens: (tbase / 16 + tile) * features * 32",
        );
        out.line(&format!("v_lshrrev_b32 v{address}, 4, v{tbase}"));
        if tile > 0 {
            out.line(&format!("v_add_u32 v{address}, {tile}, v{address}"));
        }
        out.line(&format!("v_mul_lo_u32 v{address}, s58, v{address}"));
        out.line(&format!("v_add_u32 v{address}, v{tmp}, v{address}"));
        out.line(&format!(
            "global_store_dwordx4 v{address}, v[{}:{}], s[4:5]",
            packed,
            packed + 3
        ));
        out.line(&format!(
            "global_store_dwordx4 v{address}, v[{}:{}], s[4:5] offset:512",
            packed + 4,
            packed + 7
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// **A cost probe of the FP8 path, not a product** (TF-P02-095 S4). The wide tile's loads, grid and
/// loop with the weight path an exact MXFP4 product on `v_wmma_f32_16x16x16_fp8_fp8` would run:
/// each E2M1 code turned into its E4M3 byte by one `v_perm_b32` lookup a four codes and its sign
/// OR-ed in, the matrix instruction over a fresh accumulator each 32-element block, and the block
/// added into the running one at `2^(e_w + e_a)` by a multiply and a fused multiply-add a value —
/// the per-block rescale an exact product with its scales outside the instruction must pay. Its
/// answers are not the product's (the activation operand reads the half-precision tile's first
/// eight bytes); its time is what the FP8 path costs, which is what the decision needs.
pub fn write_fp8_cost_probe(token_tiles: usize) -> String {
    let flat = false;
    assert!(
        !flat || token_tiles == 1,
        "the flat form carries one token and was asked for {token_tiles} tiles"
    );
    let token_tiles = token_tiles.max(1);
    #[allow(non_snake_case)]
    let TOKEN_TILES = token_tiles;
    // The code dwords this lane reads, one per group: a half-step's eight at a time in the tiled
    // forms, the whole step's sixteen in the flat one, which loads them together (TF-P02-095).
    let code = 8;
    let af = code + if flat { 16 } else { 8 };
    // How many of the half-block's eight groups hold their activations at once; see `gemm_q6`.
    // **The flat form holds all eight** (TF-P02-095): a continuation's product is bound by the
    // round trips a step makes, and one wait a half-step instead of four took the MXFP4 product of
    // `ffn_down` from 403 to the figure the evidence records.
    let groups_held = if flat {
        8
    } else {
        (64 / (4 * TOKEN_TILES)).clamp(2, 8)
    };
    let b = af + 4;
    let acc = b + 4 * TOKEN_TILES * groups_held;
    // the per-block accumulators, eight a token tile, past everything the product uses
    let block_acc = 200;
    let dsc = acc + 8 * ROW_TILES * TOKEN_TILES;
    let wh = dsc + 16;
    let wq = wh + 1;
    let xq = wq + 1;
    let xq2 = xq + TOKEN_TILES;
    let rowb = xq2 + TOKEN_TILES;
    let tbase = rowb + 1;
    let tmp = tbase + 1;
    let group = tmp + 4;
    // eight scratch registers for the four packed pairs, then the group scale in half precision
    let pair = tmp + 4;
    let half_scale = pair + 8;

    let act = |bytes: usize| if flat { bytes / 16 } else { bytes };

    #[allow(non_snake_case)]
    let ROW_GROUPS = if flat { FLAT_WAVES } else { TILED_WAVES };
    let rows_per_group = 16 * ROW_TILES * ROW_GROUPS;
    let tokens_per_group = 16 * TOKEN_TILES;
    let token_shift = (tokens_per_group - 1).ilog2() + 1;

    let suffix = if flat {
        "_t1".to_string()
    } else if TOKEN_TILES == WIDE_TOKEN_TILES {
        String::new()
    } else {
        format!("_t{}", 16 * TOKEN_TILES)
    };
    let file = format!("mxfp4_fp8_cost_probe{suffix}_gfx1201_v1.s");
    let mut out = Source::new(
        &file,
        "gfx1201 MXFP4 matrix product on half-precision WMMA. The four-bit E2M1 code is placed bit for bit into a half-precision number, where it reads as its own value times 2^-14; the E8M0 block scale becomes 2^(e-127) by one shift, is multiplied by 2^14 and applied by one packed multiply, so a single accumulator carries the whole contraction.",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line(&format!(
        "s_load_dword s24, s[0:1], {TENSOR_SCALE_ARGUMENT:#x}"
    ));
    out.line("s_load_dword s25, s[0:1], 0x78");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    out.line("s_mov_b32 s14, ttmp9");
    out.line("s_and_b32 s15, s14, s13");
    out.line("s_lshr_b32 s16, s14, s12");
    out.line(&format!("s_mul_i32 s17, s16, {rows_per_group}"));
    out.line(&format!("s_lshl_b32 s19, s15, {token_shift}"));
    out.comment("A shift of zero is row-major and anything else is a group stride with an offset");
    out.comment("inside it, exactly as for the other resident products.");
    out.line(&format!("s_mul_i32 s18, s10, {MXFP4_STEP_BYTES}"));
    out.line("s_lshl_b32 s18, s18, s25");
    out.line(&format!("s_lshl_b32 s26, {MXFP4_STEP_BYTES}, s25"));
    out.line("s_lshl_b32 s27, 1, s25");
    out.line("s_add_i32 s27, s27, -1");
    out.line(&format!("s_mul_i32 s20, s10, {}", 16 * 512));
    out.comment("the magnitude field and the sign bit of both halves of a register");
    out.line(&format!("s_mov_b32 s22, {MAGNITUDE_MASK:#010x}"));
    out.line(&format!("s_mov_b32 s23, {SIGN_MASK:#010x}"));
    out.line(&format!("v_and_b32 v{tmp}, {}, v2", ROW_GROUPS - 1));
    out.line(&format!(
        "v_mul_u32_u24 v{rowb}, {}, v{tmp}",
        16 * ROW_TILES
    ));
    out.line(&format!("v_add_u32 v{rowb}, s17, v{rowb}"));
    out.line(&format!(
        "v_lshrrev_b32 v{tbase}, {}, v2",
        (ROW_GROUPS - 1).ilog2() + 1
    ));
    out.line(&format!(
        "v_mul_u32_u24 v{tbase}, {}, v{tbase}",
        16 * TOKEN_TILES
    ));
    out.line(&format!("v_add_u32 v{tbase}, s19, v{tbase}"));
    out.comment("this lane's half of every group: sixty-four bytes a half, after the scales");
    out.line(&format!("v_lshlrev_b32 v{}, 6, v4", tmp + 1));
    out.line(&format!("v_add_u32 v{tmp}, v{rowb}, v3"));
    out.line(&format!("v_lshrrev_b32 v{group}, s25, v{tmp}"));
    out.line(&format!("v_mul_lo_u32 v{wh}, s18, v{group}"));
    out.line(&format!("v_and_b32 v{group}, s27, v{tmp}"));
    out.line(&format!(
        "v_mul_u32_u24 v{group}, {MXFP4_STEP_BYTES}, v{group}"
    ));
    out.line(&format!("v_add_u32 v{wh}, v{group}, v{wh}"));
    out.line(&format!("v_add_u32 v{wq}, v{}, v{wh}", tmp + 1));
    if flat {
        out.comment(
            "One token, held once: the lane term is which half of the contraction step this",
        );
        out.comment("lane carries, and every column of the tile reads it.");
        out.line(&format!("v_lshlrev_b32 v{xq}, 4, v4"));
        out.line(&format!("v_add_u32 v{xq2}, {}, v{xq}", act(0x1000)));
    } else {
        out.comment(
            "The activation tile is stored lane-major: the sixteen bytes one lane reads for one",
        );
        out.comment(
            "matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte",
        );
        out.comment("tile, so one instruction fetches that whole tile rather than sixteen rows.");
        out.line(&format!("v_lshlrev_b32 v{}, 4, v1", tmp + 2));
        out.line(&format!("v_lshrrev_b32 v{}, 4, v{tbase}", tmp + 3));
        for tile in 0..TOKEN_TILES {
            out.line(&format!("v_add_u32 v{tmp}, {tile}, v{}", tmp + 3));
            out.line(&format!("v_mul_lo_u32 v{}, s20, v{tmp}", xq + tile));
            out.line(&format!("v_add_u32 v{0}, v{1}, v{0}", xq + tile, tmp + 2));
            out.line(&format!(
                "v_add_u32 v{}, 0x1000, v{}",
                xq2 + tile,
                xq + tile
            ));
        }
    }
    for index in 0..8 * ROW_TILES * TOKEN_TILES {
        out.line(&format!("v_mov_b32 v{}, 0", acc + index));
    }
    out.line("s_mov_b32 s21, 0");
    out.label(".Lsuperblock");
    out.comment("the eight E8M0 block scales of this lane's row, issued with the codes and the");
    out.comment("first activations so that one wait covers all of them");
    out.line(&format!(
        "global_load_dwordx2 v[{tmp}:{}], v{wh}, s[6:7]",
        tmp + 1
    ));
    let scales = |out: &mut Source| {
        out.comment("byte e of a scale is the single e << 23, then times 2^14");
        for block in 0..8 {
            out.line(&format!(
                "v_bfe_u32 v{}, v{}, {}, 8",
                dsc + block,
                tmp + block / 4,
                8 * (block % 4)
            ));
            out.line(&format!("v_lshlrev_b32 v{0}, 23, v{0}", dsc + block));
            out.line(&format!("v_mul_f32 v{0}, s24, v{0}", dsc + block));
        }
    };
    let slot = |group_local: usize, tile: usize| {
        b + 4 * (TOKEN_TILES * (group_local % groups_held) + tile)
    };
    out.comment("two half blocks of eight groups");
    for half in 0..2 {
        // the flat form issues the whole step's codes at once, the tiled forms a half at a time
        let quads: Vec<usize> = match (flat, half) {
            (true, 0) => (0..4).collect(),
            (true, _) => Vec::new(),
            (false, _) => vec![2 * half, 2 * half + 1],
        };
        for quad in quads {
            let register = if flat {
                code + 4 * quad
            } else {
                code + 4 * (quad % 2)
            };
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{wq}, s[6:7] offset:{}",
                register,
                register + 3,
                CODES_OFFSET + 16 * quad
            ));
        }
        for local in 0..8 {
            let group = 8 * half + local;
            if local % groups_held == 0 {
                out.comment("Every group this bank holds is issued before any of them is waited");
                out.comment("on; the wait that follows covers the codes too.");
                for step in 0..groups_held {
                    for tile in 0..TOKEN_TILES {
                        let target = group + step;
                        let base = if target < 8 { xq } else { xq2 } + tile;
                        out.line(&format!(
                            "global_load_dwordx4 v[{}:{}], v{base}, s[8:9] offset:{}",
                            slot(local + step, tile),
                            slot(local + step, tile) + 3,
                            act((target % 8) * 512)
                        ));
                    }
                }
                out.line("s_waitcnt vmcnt(0)");
                if half == 0 && local == 0 {
                    scales(&mut out);
                }
            }
            let word = code + local;
            out.comment("E2M1 to E4M3: one byte lookup a four codes, the sign OR-ed in");
            out.line(&format!("v_and_b32 v{pair}, 0x07070707, v{word}"));
            out.line(&format!("v_perm_b32 v{af}, s23, s22, v{pair}"));
            out.line(&format!("v_lshlrev_b32 v{}, 4, v{word}", pair + 1));
            out.line(&format!("v_and_b32 v{0}, 0x80808080, v{0}", pair + 1));
            out.line(&format!("v_or_b32 v{af}, v{af}, v{}", pair + 1));
            out.line(&format!("v_lshrrev_b32 v{pair}, 4, v{word}"));
            out.line(&format!("v_and_b32 v{pair}, 0x07070707, v{pair}"));
            out.line(&format!("v_perm_b32 v{}, s23, s22, v{pair}", af + 1));
            out.line(&format!("v_and_b32 v{}, 0x80808080, v{word}", pair + 1));
            out.line(&format!("v_or_b32 v{0}, v{0}, v{1}", af + 1, pair + 1));
            for tile in 0..TOKEN_TILES {
                let target = block_acc + 8 * tile;
                let accumulate = if group % 2 == 0 {
                    "0".to_string()
                } else {
                    format!("v[{target}:{}]", target + 7)
                };
                out.line(&format!(
                    "v_wmma_f32_16x16x16_fp8_fp8 v[{target}:{}], v[{af}:{}], v[{}:{}], {accumulate}",
                    target + 7,
                    af + 1,
                    slot(local, tile),
                    slot(local, tile) + 1,
                ));
            }
            if group % 2 == 1 {
                out.comment("the block's rows' scales, 2^(e_w), from the eight scale bytes");
                for row in 0..8 {
                    out.line(&format!(
                        "v_bfe_u32 v{}, v{}, {}, 8",
                        pair + row,
                        dsc + row % 4,
                        8 * (row % 4)
                    ));
                    out.line(&format!("v_lshlrev_b32 v{0}, 23, v{0}", pair + row));
                }
                for tile in 0..TOKEN_TILES {
                    out.comment("times the token's 2^(e_a), then into the running accumulator");
                    for index in 0..8 {
                        out.line(&format!(
                            "v_mul_f32 v{half_scale}, v{}, v{}",
                            pair + index,
                            dsc + 8 + tile
                        ));
                        out.line(&format!(
                            "v_fmac_f32 v{}, v{}, v{half_scale}",
                            acc + 8 * tile + index,
                            block_acc + 8 * tile + index
                        ));
                    }
                }
            }
        }
    }
    out.line(&format!("v_add_u32 v{wh}, s26, v{wh}"));
    out.line(&format!("v_add_u32 v{wq}, s26, v{wq}"));
    let activation_step = act(16 * 512);
    for tile in 0..TOKEN_TILES {
        out.line(&format!(
            "v_add_u32 v{0}, {activation_step}, v{0}",
            xq + tile
        ));
        out.line(&format!(
            "v_add_u32 v{0}, {activation_step}, v{0}",
            xq2 + tile
        ));
    }
    out.line("s_add_u32 s21, s21, 1");
    out.line("s_cmp_lt_u32 s21, s10");
    out.line("s_cbranch_scc1 .Lsuperblock");
    out.comment("the result, token major");
    if flat {
        out.comment(
            "Every column of the tile answered the same token, so only the first is written",
        );
        out.comment("and the buffer downstream holds one token rather than sixteen copies of it.");
        out.line("v_cmp_eq_u32 vcc_lo, 0, v3");
        out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    }
    out.line(&format!("v_lshlrev_b32 v{}, 3, v4", tmp + 2));
    for tile in 0..TOKEN_TILES {
        let source = acc + 8 * tile;
        out.line(&format!("v_add_u32 v{tmp}, v{tbase}, v3"));
        if tile > 0 {
            out.line(&format!("v_add_u32 v{tmp}, {}, v{tmp}", 16 * tile));
        }
        out.line(&format!("v_mul_lo_u32 v{tmp}, s11, v{tmp}"));
        out.line(&format!("v_add_u32 v{}, v{rowb}, v{}", tmp + 1, tmp + 2));
        out.line(&format!("v_add_u32 v{tmp}, v{}, v{tmp}", tmp + 1));
        out.line(&format!("v_lshlrev_b32 v{tmp}, 2, v{tmp}"));
        out.line(&format!(
            "global_store_dwordx4 v{tmp}, v[{source}:{}], s[4:5]",
            source + 3
        ));
        out.line(&format!(
            "global_store_dwordx4 v{tmp}, v[{}:{}], s[4:5] offset:16",
            source + 4,
            source + 7
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

#[cfg(test)]
mod tests {
    use super::{MAGNITUDE_MASK, PAIRS, SIGN_MASK};

    /// The dword a lane that carries half `half` of group `group` reads from a resident step, when
    /// the step's only nonzero code is `code` at element `16 * group + 8 * half + element`.
    fn resident_dword(group: usize, half: usize, element: usize, code: u8) -> (u32, u8) {
        // one 256-element step as eight ggml MXFP4 blocks: element j of block b is the low nibble of
        // byte 1 + j (j < 16) or the high nibble of byte 1 + j - 16
        let mut source = vec![0_u8; 136];
        for block in 0..8 {
            source[block * 17] = 120 + block as u8;
        }
        let column = 16 * group + 8 * half + element;
        let (block, j) = (column / 32, column % 32);
        let byte = &mut source[block * 17 + 1 + j % 16];
        *byte |= if j < 16 { code } else { code << 4 };
        let mut resident = vec![0_u8; 136];
        tenta_execution_artifact::relay_mxfp4_step(&source, &mut resident).expect("the transcoder");
        let at = super::CODES_OFFSET + 64 * half + 4 * group;
        (
            u32::from_le_bytes(resident[at..at + 4].try_into().expect("a dword")),
            resident[group / 2],
        )
    }

    fn register(word: u32, (magnitude, sign): (i32, i32)) -> u32 {
        let placed = if magnitude >= 0 {
            word << magnitude
        } else {
            word >> -magnitude
        };
        let signed = if sign > 0 { word << sign } else { word } & SIGN_MASK;
        (placed & MAGNITUDE_MASK) | signed
    }

    /// **Every code of a dword lands where the matrix operand expects it, as its own value times
    /// `2^-14`, and its group reads its own block's scale** — the NVFP4 product's pair order over the
    /// MXFP4 step the transcoder writes, walked over every code in every place of two groups.
    #[test]
    fn pairs_and_scales_follow_the_resident_step() {
        const ORDER: [(usize, usize); 4] = [(0, 2), (1, 3), (4, 6), (5, 7)];
        const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let half = |bits: u16| -> f32 {
            let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
            let exponent = i32::from((bits >> 10) & 0x1f);
            let mantissa = f32::from(bits & 0x3ff);
            if exponent == 0 {
                sign * mantissa * 2f32.powi(-24)
            } else {
                sign * (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15)
            }
        };
        for group in [5, 10] {
            for element in 0..8 {
                for code in 0..16_u32 {
                    let (word, scale) = resident_dword(group, 1, element, code as u8);
                    assert_eq!(
                        scale,
                        120 + (group / 2) as u8,
                        "group {group}'s block scale"
                    );
                    let expected = if code & 8 != 0 { -1.0 } else { 1.0 }
                        * E2M1[(code & 7) as usize]
                        * 2f32.powi(-14);
                    let mut found = 0;
                    for (index, pair) in PAIRS.iter().enumerate() {
                        let value = register(word, *pair);
                        for (slot, owner) in
                            [ORDER[index].0, ORDER[index].1].into_iter().enumerate()
                        {
                            let got = half((value >> (16 * slot)) as u16);
                            if owner == element {
                                assert_eq!(got.to_bits(), expected.to_bits());
                                found += 1;
                            } else {
                                assert_eq!(got.abs(), 0.0);
                            }
                        }
                    }
                    assert_eq!(found, 1);
                }
            }
        }
    }
}
