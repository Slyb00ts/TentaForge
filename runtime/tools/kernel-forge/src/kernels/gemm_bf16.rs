// =============================================================================
// File: gemm_bf16.rs
// Description: The BF16 matrix product on half-precision WMMA, for a BF16 head kept as its own bits: each BF16 value is widened to single precision by a shift, multiplied by 2^16 and narrowed to half precision, the result multiplied back by 2^-16; the NVFP4 product's row and token tiles, activation tiles and epilogue otherwise.
// Example: kernel-forge gemm-bf16 backends/amd/asm/bf16_gemm_f16_gfx1201_v1.s
// =============================================================================

//! **The head of the Quark W4A4 file is BF16 as published** (TF-P02-095, ADR-0016 amendment of
//! 2026-10-16), 248320 rows of 5120, read whole by every decode step. This is `super::gemm_mxfp4`'s
//! product with the weight path replaced: the same row tile, wave shape, activation tiles, group
//! holding and epilogue.
//!
//! **The resident step** (`tenta_execution_artifact::relay_bf16_step`) is 512 bytes: the 256 BF16
//! values of a row's step, the bits unchanged, ordered so that a lane carrying half `h` of a
//! sixteen-element group's contraction step reads its eight values as one sixteen-byte load at
//! `256h + 16g`, in the order `0, 2, 1, 3, 4, 6, 5, 7` the shared activation tile is written in.
//!
//! **The weight.** A BF16 value `w` is the single `w << 16`. It is multiplied by `2^16`, exact, and
//! narrowed to half precision toward zero: exact for every `|w|` in `[2^-24, 2^-1)` whose last
//! significant bit is at least `2^-40` — every value of the admitted head but 47 of its 1.27e9, the
//! smallest, below `2^-31` (`evidence/TF-P02-095/mxfp4/README.md`). The `2^16` keeps a small
//! weight out of half precision's subnormal range, and the accumulators are multiplied by
//! `2^-16` before they are stored, which is exact. **The registry row (code 71) is generic, the
//! exactness is not**: a value with `|w| ≥ 1` leaves half precision's finite range after the
//! `2^16`, and one whose last significant bit is below `2^-40` is truncated. The admitted head's
//! largest magnitude has exponent −2, so only its 47 smallest values are inexact; the transcoder
//! does not check another file's range.
//!
//! **The scale is the caller's word** ([`SCALE_ARGUMENT`], 2026-12-15): the single-precision bits of
//! a power of two `2^k`, `0 ≤ k ≤ 16`, the weights multiplied by it and the accumulators by
//! `2^-k`; zero is `2^16`, the head's, so a caller that writes no word keeps its bits. A plane
//! whose values reach past one takes a smaller `k`: at `2^k` a value is exact for every `|w|` below
//! `2^(16-k)` whose last significant bit is at least `2^-(24+k)` (Gemma 4's `BF16` release at `2^8`:
//! its largest magnitude 4.125, every value of it exact but those under `2^-25`).

use crate::asm::Source;

const KERNEL: &str = "bf16_gemm_f16";

/// Row tiles a wave covers. One, as for `Q6_K`.
const ROW_TILES: usize = 1;

/// Waves a workgroup holds: the same shapes as `Q6_K`, for the same reasons.
pub const TILED_WAVES: usize = 8;
pub const FLAT_WAVES: usize = 2;
/// Token tiles the wide product carries, which is the shape that keeps the bare name.
const WIDE_TOKEN_TILES: usize = 4;
/// Bytes one 256-element step of a row occupies: 256 BF16 values.
pub const BF16_STEP_BYTES: usize = 512;
/// **Where the host writes a second output the tiled forms also store their rows to**
/// (TF-P02-095 S22), zero for none, and how many tokens of the tile it takes: a tensor-parallel
/// pair's half of the head written into the other card's buffer of whole rows as it is written
/// into this card's, so no copy pass carries it across. `super::gemm_mxfp4`'s words.
pub const MIRROR_ARGUMENT: usize = super::gemm_mxfp4::MIRROR_ARGUMENT;
pub const MIRROR_ROWS_ARGUMENT: usize = super::gemm_mxfp4::MIRROR_ROWS_ARGUMENT;
/// `2^16` as single-precision bits: the widening a zero [`SCALE_ARGUMENT`] names.
const WIDEN: u32 = 0x4780_0000;
/// `2^-k`'s bits are this less `2^k`'s, for a power of two: the exponent field `254 - (127 + k)`.
const INVERSE: u32 = 0x7f00_0000;
/// **Where the host writes the widening's scale** (2026-12-15): `2^k`'s single-precision bits, zero for `2^16`. Past
/// every other word of the four forms (the single token's stream-read fold ends at `0xb8`).
pub const SCALE_ARGUMENT: usize = 0xb8;

/// **What the plane's two-byte values are, and so how a lane reads them.**
#[derive(Clone, Copy, PartialEq, Eq)]
enum Encoding {
    /// BF16 in the order of the resident step `relay_bf16_step` writes, widened by the product.
    Bf16,
    /// **Half precision as the file stores it, row after row** (Gemma 4's per-layer projection,
    /// ADR-0016 amendment of 2026-12-02, slice 5): the weight is the operand, so nothing is widened
    /// or taken back. A lane reads its half `h` of group `g` at `32g + 16h` of the row's step, and
    /// two byte permutes a dword pair put the values in the activation tile's order
    /// (`0, 2, 1, 3, 4, 6, 5, 7`). No single-token form: a single token is a sixteen-token tile's
    /// column.
    F16,
}

/// `token_tiles` of one is the single-token form a continuation uses.
pub fn write(token_tiles: usize) -> String {
    write_shaped(token_tiles, token_tiles == 1)
}

/// One token tile with `flat` false is the tiled sixteen-token shape a small batch wants.
pub fn write_shaped(token_tiles: usize, flat: bool) -> String {
    write_encoded(token_tiles, flat, Encoding::Bf16)
}

/// The half-precision product of a row-major `F16` plane at `token_tiles` sixteen-token tiles
/// ([`Encoding::F16`]).
pub fn write_f16(token_tiles: usize) -> String {
    write_encoded(token_tiles, false, Encoding::F16)
}

fn write_encoded(token_tiles: usize, flat: bool, encoding: Encoding) -> String {
    let f16 = encoding == Encoding::F16;
    assert!(!(f16 && flat), "the F16 product has no single-token form");
    assert!(
        !flat || token_tiles == 1,
        "the flat form carries one token and was asked for {token_tiles} tiles"
    );
    let token_tiles = token_tiles.max(1);
    #[allow(non_snake_case)]
    let TOKEN_TILES = token_tiles;
    // thirty-two value dwords: the eight groups of a half-step this lane reads, four a group
    let code = 8;
    // **The single token holds a whole step's values** (both halves' sixty-four dwords, and all eight groups' activations
    // of a half at once): a step is one stop on memory instead of five, the order of every sum unchanged (cold weights,
    // the R9700: 2,048 rows of 4,096 33.2 -> 30.3 us, Qwen4's stream read of 260 rows of 8,192 11.8 -> 11.6)
    let af = code + if flat { 64 } else { 32 };
    // How many of the half-block's eight groups hold their activations at once; see `gemm_q6`.
    let groups_held = if flat {
        8
    } else {
        (64 / (4 * TOKEN_TILES)).clamp(2, 8)
    };
    let b = af + 4;
    let acc = b + 4 * TOKEN_TILES * groups_held;
    let wh = acc + 8 * ROW_TILES * TOKEN_TILES;
    let wq = wh + 1;
    let xq = wq + 1;
    let xq2 = xq + TOKEN_TILES;
    let rowb = xq2 + TOKEN_TILES;
    let tbase = rowb + 1;
    let tmp = tbase + 1;
    let group = tmp + 4;
    // two scratch registers for one widened pair
    let pair = tmp + 4;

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
    let kernel = if f16 { "f16_gemm_f16" } else { KERNEL };
    let file = format!("{kernel}{suffix}_gfx1201_v1.s");
    let mut out = Source::new(
        &file,
        if f16 {
            "gfx1201 F16 matrix product on half-precision WMMA over a row-major plane: each lane's eight values of a group are two byte permutes a dword pair into the activation tile's order."
        } else {
            "gfx1201 BF16 matrix product on half-precision WMMA. Each BF16 value is widened to single precision by a shift, multiplied by 2^16 and narrowed to half precision; the accumulators are multiplied by 2^-16 before they are stored."
        },
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line("s_load_dword s25, s[0:1], 0x78");
    out.comment("the mirror and the tokens it takes (TF-P02-095 S22; zero for none)");
    out.line(&format!(
        "s_load_dwordx2 s[34:35], s[0:1], {MIRROR_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dword s33, s[0:1], {MIRROR_ROWS_ARGUMENT:#x}"
    ));
    if !f16 {
        out.line(&format!(
            "s_load_dwordx2 s[38:39], s[0:1], {:#x}",
            super::gemm_q8::SLICE_ARGUMENT
        ));
    }
    if f16 {
        out.comment(
            "the narrowed copy's scale, 2^k's bits (zero for none: the file's own half values)",
        );
    } else {
        out.comment("the widening's scale, 2^k's bits (zero for 2^16)");
    }
    out.line(&format!("s_load_dword s22, s[0:1], {SCALE_ARGUMENT:#x}"));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    if f16 {
        out.line("s_mov_b32 s14, ttmp9");
    } else {
        super::gemm_q8::slice_prologue(&mut out);
    }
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
    out.line(&format!("s_lshl_b32 s19, s15, {token_shift}"));
    out.comment("A shift of zero is row-major and anything else is a group stride with an offset");
    out.comment("inside it, exactly as for the other resident products.");
    out.line(&format!("s_mul_i32 s18, s10, {BF16_STEP_BYTES}"));
    out.line("s_lshl_b32 s18, s18, s25");
    out.line(&format!("s_lshl_b32 s26, {BF16_STEP_BYTES}, s25"));
    out.line("s_lshl_b32 s27, 1, s25");
    out.line("s_add_i32 s27, s27, -1");
    out.line(&format!("s_mul_i32 s20, s10, {}", 16 * 512));
    if !f16 {
        out.comment("2^k (2^16 where the word is zero) and 2^-k");
        out.line("s_cmp_eq_u32 s22, 0");
        out.line(&format!("s_cselect_b32 s22, {WIDEN:#010x}, s22"));
        out.line(&format!("s_sub_u32 s23, {INVERSE:#010x}, s22"));
    }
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
    if f16 {
        out.comment("this lane's half of every group: sixteen bytes a half");
        out.line(&format!("v_lshlrev_b32 v{}, 4, v4", tmp + 1));
    } else {
        out.comment("this lane's half of every group: two hundred and fifty-six bytes a half");
        out.line(&format!("v_lshlrev_b32 v{}, 8, v4", tmp + 1));
    }
    out.line(&format!("v_add_u32 v{tmp}, v{rowb}, v3"));
    out.line(&format!("v_lshrrev_b32 v{group}, s25, v{tmp}"));
    out.line(&format!("v_mul_lo_u32 v{wh}, s18, v{group}"));
    out.line(&format!("v_and_b32 v{group}, s27, v{tmp}"));
    out.line(&format!(
        "v_mul_u32_u24 v{group}, {BF16_STEP_BYTES}, v{group}"
    ));
    out.line(&format!("v_add_u32 v{wh}, v{group}, v{wh}"));
    out.line(&format!("v_add_u32 v{wq}, v{}, v{wh}", tmp + 1));
    if flat {
        out.comment("Each row held once: the lane term is which half of the contraction step this");
        out.comment("lane carries, its column's row the lane's, the last row standing for the");
        out.comment("columns past the rows (their sums are never written).");
        out.line(&format!("s_mul_i32 s24, s10, {BF16_STEP_BYTES}"));
        out.line(&format!("v_min_u32 v{}, s13, v3", tmp + 3));
        out.line(&format!("v_mul_lo_u32 v{xq}, s24, v{}", tmp + 3));
        out.line(&format!("v_lshlrev_b32 v{}, 4, v4", tmp + 2));
        out.line(&format!("v_add_u32 v{xq}, v{xq}, v{}", tmp + 2));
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
    if !f16 {
        super::gemm_q8::slice_bases(&mut out, act(16 * 512));
    }
    out.line("s_mov_b32 s21, 0");
    out.label(".Lsuperblock");
    let slot = |group_local: usize, tile: usize| {
        b + 4 * (TOKEN_TILES * (group_local % groups_held) + tile)
    };
    out.comment("two half blocks of eight groups");
    for half in 0..2 {
        // the single token's codes of a half sit in their own registers, both halves issued at the first
        let held = if flat { 32 * half } else { 0 };
        for quad in (0..8).filter(|_| !flat || half == 0) {
            if flat {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{wq}, s[6:7] offset:{}",
                    code + 32 + 4 * quad,
                    code + 32 + 4 * quad + 3,
                    128 + 16 * quad
                ));
            }
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{wq}, s[6:7] offset:{}",
                code + 4 * quad,
                code + 4 * quad + 3,
                if f16 {
                    256 * half + 32 * quad
                } else {
                    128 * half + 16 * quad
                }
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
            }
            if f16 {
                out.comment("the values 0..7 in the tile's order: (0, 2), (1, 3), (4, 6), (5, 7)");
                for pair_of in 0..2 {
                    let (low, high) = (
                        code + 4 * local + 2 * pair_of,
                        code + 4 * local + 2 * pair_of + 1,
                    );
                    out.line(&format!(
                        "v_perm_b32 v{}, v{high}, v{low}, 0x05040100",
                        af + 2 * pair_of
                    ));
                    out.line(&format!(
                        "v_perm_b32 v{}, v{high}, v{low}, 0x07060302",
                        af + 2 * pair_of + 1
                    ));
                }
            }
            if !f16 {
                out.comment(
                    "each dword two BF16 values: widened, times 2^k, narrowed to a half pair",
                );
            }
            for index in (0..4).filter(|_| !f16) {
                let word = code + held + 4 * local + index;
                out.line(&format!("v_lshlrev_b32 v{pair}, 16, v{word}"));
                out.line(&format!("v_and_b32 v{}, 0xffff0000, v{word}", pair + 1));
                out.line(&format!("v_mul_f32 v{pair}, s22, v{pair}"));
                out.line(&format!("v_mul_f32 v{0}, s22, v{0}", pair + 1));
                out.line(&format!(
                    "v_cvt_pk_rtz_f16_f32 v{}, v{pair}, v{}",
                    af + index,
                    pair + 1
                ));
            }
            for tile in 0..TOKEN_TILES {
                let target = acc + 8 * tile;
                out.line(&format!(
                    "v_wmma_f32_16x16x16_f16 v[{target}:{}], v[{af}:{}], v[{}:{}], v[{target}:{}]",
                    target + 7,
                    af + 3,
                    slot(local, tile),
                    slot(local, tile) + 3,
                    target + 7
                ));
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
    if f16 {
        out.comment("a copy narrowed from BF16 at 2^k gives its 2^-k back, exactly as the BF16 form does; zero none");
        out.line("s_cmp_eq_u32 s22, 0");
        out.line("s_cbranch_scc1 .Lunscaled");
        out.line(&format!("s_sub_u32 s23, {INVERSE:#010x}, s22"));
    } else {
        out.comment("the 2^k the weights carried, taken back");
    }
    for index in 0..8 * ROW_TILES * TOKEN_TILES {
        out.line(&format!("v_mul_f32 v{0}, s23, v{0}", acc + index));
    }
    if f16 {
        out.label(".Lunscaled");
    }
    out.comment("the result, token major");
    if flat {
        out.comment("Only the columns of the rows are written: the columns past them answered the");
        out.comment(
            "last row again, and the buffer downstream holds the rows, not sixteen columns.",
        );
        out.line("v_cmp_ge_u32 vcc_lo, s13, v3");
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
        {
            out.comment("the same rows into the mirror, when there is one, its tokens only");
            out.line("s_cmp_eq_u64 s[34:35], 0");
            out.line(&format!("s_cbranch_scc1 .Lnomirror{tile}"));
            out.line(&format!("v_add_u32 v{}, v{tbase}, v3", tmp + 1));
            if tile > 0 {
                out.line(&format!("v_add_u32 v{0}, {1}, v{0}", tmp + 1, 16 * tile));
            }
            out.line(&format!("v_cmp_gt_u32 vcc_lo, s33, v{}", tmp + 1));
            out.line("s_and_saveexec_b32 s36, vcc_lo");
            out.line(&format!(
                "global_store_dwordx4 v{tmp}, v[{source}:{}], s[34:35]",
                source + 3
            ));
            out.line(&format!(
                "global_store_dwordx4 v{tmp}, v[{}:{}], s[34:35] offset:16",
                source + 4,
                source + 7
            ));
            out.line("s_mov_b32 exec_lo, s36");
            out.label(&format!(".Lnomirror{tile}"));
        }
    }
    if flat {
        super::gemm_q8::stream_fold(&mut out, rows_per_group);
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

#[cfg(test)]
mod tests {
    /// **The widening is exact on every BF16 value of the range it claims**, as the card computes
    /// it: `w << 16` times `2^16`, narrowed toward zero, is `w · 2^16` in half precision.
    #[test]
    fn the_widening_is_exact_over_its_range() {
        for bits in 0..=u16::MAX {
            let value = f32::from_bits(u32::from(bits) << 16);
            let magnitude = value.abs();
            if !(2f32.powi(-24)..0.5).contains(&magnitude) {
                continue;
            }
            // the last significant bit of a BF16 value is 2^(e - 7)
            let exponent = ((bits >> 7) & 0xff) as i32 - 127;
            if exponent - 7 < -40 {
                continue;
            }
            let scaled = value * 65_536.0;
            let half = half_toward_zero(scaled);
            assert_eq!(f32::from(half) / 65_536.0, value, "{bits:#06x}");
        }
    }

    /// **At `2^k` the widening is exact below `2^(16-k)`** down to a last significant bit of `2^-(24+k)`, and the
    /// inverse the program takes is `2^-k`'s bits: Gemma 4's `2^8` over every BF16 value of that range.
    #[test]
    fn a_smaller_scale_is_exact_past_one() {
        for k in [0_i32, 4, 8, 12, 16] {
            let scale = 2f32.powi(k);
            assert_eq!(
                f32::from_bits(super::INVERSE - scale.to_bits()),
                2f32.powi(-k),
                "{k}"
            );
            for bits in 0..=u16::MAX {
                let value = f32::from_bits(u32::from(bits) << 16);
                let magnitude = value.abs();
                if !(2f32.powi(-24 - k)..2f32.powi(16 - k)).contains(&magnitude) {
                    continue;
                }
                let exponent = ((bits >> 7) & 0xff) as i32 - 127;
                if exponent - 7 < -24 - k {
                    continue;
                }
                let half = half_toward_zero(value * scale);
                assert_eq!(f32::from(half) / scale, value, "k={k} {bits:#06x}");
            }
        }
    }

    /// Narrowing toward zero, as `v_cvt_pk_rtz_f16_f32` does, in a form `f32` can check.
    struct Half(f32);
    impl From<Half> for f32 {
        fn from(half: Half) -> Self {
            half.0
        }
    }
    fn half_toward_zero(value: f32) -> Half {
        // a half-precision value has eleven significant bits and a least step of 2^-24
        let magnitude = value.abs();
        let step = if magnitude < 2f32.powi(-14) {
            2f32.powi(-24)
        } else {
            2f32.powi(magnitude.log2().floor() as i32 - 10)
        };
        Half(((magnitude / step).trunc() * step).copysign(value))
    }
}
