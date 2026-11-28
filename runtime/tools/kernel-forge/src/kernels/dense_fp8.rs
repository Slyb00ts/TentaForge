// =============================================================================
// File: dense_fp8.rs
// Description: The dense engine's FP8 key and value cache (ADR-0050 amendment of 2026-11-27): S14's scheme at heads of 128, one E4M3 code an element under one single-precision scale a position and key head. This file writes the batched append of a prompt chunk and holds the layout every reader of that cache addresses by.
// Example: kernel-forge kv-append-fp8-h128 backends/amd/asm/kv_append_fp8_h128_gfx1201_v1.s
// =============================================================================

//! **The cache.** A block of sixteen positions of one layer, over a cache row of
//! `E = 128 · key heads` elements:
//!
//! - **keys**: `16 · E` bytes of E4M3 codes, position-major (`p · E + head · 128 + dimension`), then
//!   `heads · 16` single-precision scales, head-major (`16 · E + head · 64 + p · 4`): 16,896 bytes
//!   at the dense engine's eight key heads. A scale is a power of two, `2^(k - 7)` where `2^k` is
//!   the binade of the head's largest magnitude (held up to `1e-30`), so the largest code of a head
//!   lies in `[128, 256]` (a quotient from 248 rounds up to 256), nothing is clamped, and both the quotient a code is rounded from and the
//!   product a reader forms with the scale are exact;
//! - **values**: `16 · E` bytes of plain E4M3 codes, position-major, no scale, a magnitude past the
//!   format's 448 written as 448: 16,384 bytes. This is
//!   TF-P02-067's value stream (`kv_append_batched_int4k_fp8v`), which that card's quality profile
//!   measured as costing nothing beside the key stream
//!   (`evidence/TF-P02-067/quality-profile-of-a-narrow-cache.md`) and which the prompt attention
//!   reads into the eight-bit matrix product where it lies.
//!
//! A position of a layer is 2,080 bytes against the half-precision cache's 4,096.
//!
//! **A NaN or an infinity is written as the NaN code**, in both streams (`x + 0 · x` is `x` for a
//! finite `x` and a NaN otherwise), so every reader widens it to a NaN and it reaches the pick; the
//! scale of its head is formed from the finite elements.

use super::BLOCK_POSITIONS;
use crate::asm::Source;

/// Elements of one head.
pub const HEAD_DIM: u32 = 128;
/// Elements one cache position holds across the dense engine's key heads: the prompt attention's
/// cache stride.
pub const ROW: u32 = super::attention_flash::KV_STRIDE as u32;
/// E4M3's largest finite magnitude, which a value past it is written as.
const E4M3_MAX: f32 = 448.0;
/// The smallest maximum a scale is formed from (`1e-30`), which keeps a head of zeros a scale.
pub(super) const LEAST_MAXIMUM: &str = "0x0da24260";
/// Binades the scale lies under its head's largest magnitude: the largest code is in `[2^7, 2^8]`.
pub const SCALE_BINADES: u32 = 7;

/// Bytes one block of the key stream occupies over a cache row of `row` elements: the codes, then a
/// scale a position and head.
#[must_use]
pub const fn key_block_bytes(row: u32) -> u32 {
    BLOCK_POSITIONS * row + row / HEAD_DIM * BLOCK_POSITIONS * 4
}

/// Bytes one block of the value stream occupies: the codes.
#[must_use]
pub const fn value_block_bytes(row: u32) -> u32 {
    BLOCK_POSITIONS * row
}

/// Where a key block's scales begin, in bytes.
#[must_use]
pub const fn scale_plane(row: u32) -> u32 {
    BLOCK_POSITIONS * row
}

/// The file the append is written to.
pub const APPEND_FILE: &str = "kv_append_fp8_h128_gfx1201_v1.s";

/// The file the append of a share of `key_heads` key heads is written to.
pub fn append_share_file(key_heads: u32) -> &'static str {
    match key_heads {
        1 => "kv_append_fp8_h128_keys1_gfx1201_v1.s",
        2 => "kv_append_fp8_h128_keys2_gfx1201_v1.s",
        3 => "kv_append_fp8_h128_keys3_gfx1201_v1.s",
        _ => "kv_append_fp8_h128_keys4_gfx1201_v1.s",
    }
}

/// **The batched append over one card's share of the key heads on a tensor-parallel group**
/// (ADR-0050 amendment of 2026-11-27, the group's slice): a cache row of `key_heads` heads of 128,
/// its key block `16 · row` codes and then `key_heads · 16` scales. A wave is a position and one
/// of the share's key heads: the grid is the key heads rounded up to a power of two, so a share
/// of three runs four waves a position and the fourth writes nothing.
#[must_use]
pub fn write_append_share(key_heads: u32) -> String {
    assert!(
        (1..=4).contains(&key_heads),
        "a dense share holds one to four key heads"
    );
    emit_append(key_heads)
}

/// **The batched append**: one wave a position and key head, four elements a lane. The arguments
/// are the half-precision append's (`0x00` keys, `0x08` values, `0x10` key source, `0x18` value
/// source in single precision `[position][row]`, `0x20` first position, `0x28` the seat's
/// block-table row, `0x30` the row fold); the grid is `row / 128` workgroups of one wave a
/// position.
#[must_use]
pub fn write_append() -> String {
    emit_append(ROW / HEAD_DIM)
}

/// The append over a cache row of `heads` key heads: the whole model's eight, or a share's.
fn emit_append(heads: u32) -> String {
    let row = heads * HEAD_DIM;
    // the waves a position: the key heads, rounded up to a power of two
    let waves = heads.next_power_of_two();
    let mut out = if row == ROW {
        Source::new(
            APPEND_FILE,
            "Project-owned gfx1201 batched append of the dense engine's FP8 E4M3 key and value cache (ADR-0050 amendment of 2026-11-27, lossy, the operator's word only): one wave a position's key head of 128 elements. A key is its code under the head's power-of-two scale, the scales after a block's codes; a value is its plain code. A NaN or an infinity is written as the NaN code.",
        )
    } else {
        Source::new(
            append_share_file(heads),
            &format!(
                "Project-owned gfx1201 batched append of the dense engine's FP8 E4M3 key and value cache over one card's share of a tensor-parallel group's key heads (ADR-0050 amendment of 2026-11-27): a cache row of {heads} key heads of 128, {waves} waves a position, each the arithmetic of the whole model's append for its head."
            ),
        )
    };
    out.comment("s[4:5] keys, s[6:7] values, s[8:9] key source, s[10:11] value source,");
    out.comment("s12 first position, s[16:17] the block row");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s12, s[0:1], 0x20");
    out.line("s_load_dwordx2 s[16:17], s[0:1], 0x28");
    out.row_fold_load(0x30);
    out.line("s_waitcnt lgkmcnt(0)");
    out.row_fold(20, &[(0, 8), (1, 10), (2, 16)], &[(3, 12)]);
    out.comment("this wave's key head s21 and position s14");
    out.line(&format!("s_and_b32 s21, s20, {}", waves - 1));
    out.line(&format!("s_lshr_b32 s14, s20, {}", waves.trailing_zeros()));
    if waves == heads {
        out.line("s_add_u32 s14, s12, s14");
        out.comment("the source: 128 elements a wave, four a lane");
        out.line("v_lshlrev_b32 v1, 4, v0");
        out.line(&format!(
            "s_lshl_b32 s22, s20, {}",
            (HEAD_DIM * 4).trailing_zeros()
        ));
    } else {
        out.comment("a wave past the share's key heads writes nothing");
        out.line(&format!("s_cmp_lt_u32 s21, {heads}"));
        out.line("s_cbranch_scc1 .Lhead");
        out.line("s_endpgm");
        out.label(".Lhead");
        out.comment(
            "the source: 128 elements a wave, four a lane, a row of the key heads a position",
        );
        out.line("v_lshlrev_b32 v1, 4, v0");
        out.line(&format!("s_mul_i32 s22, s14, {}", row * 4));
        out.line(&format!(
            "s_lshl_b32 s15, s21, {}",
            (HEAD_DIM * 4).trailing_zeros()
        ));
        out.line("s_add_u32 s22, s22, s15");
        out.line("s_add_u32 s14, s12, s14");
    }
    out.line("v_add_u32 v1, s22, v1");
    out.line("global_load_dwordx4 v[2:5], v1, s[8:9]");
    out.line("global_load_dwordx4 v[6:9], v1, s[10:11]");
    out.comment("the block the position lives in, and its place there");
    out.line(&format!(
        "s_lshr_b32 s15, s14, {}",
        BLOCK_POSITIONS.trailing_zeros()
    ));
    out.line("s_lshl_b32 s15, s15, 2");
    out.line("s_load_dword s18, s[16:17], s15");
    out.line(&format!("s_and_b32 s19, s14, {}", BLOCK_POSITIONS - 1));
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("s23 the key block, s24 the value block, in bytes");
    out.line(&format!("s_mul_i32 s23, s18, {}", key_block_bytes(row)));
    out.line(&format!("s_mul_i32 s24, s18, {}", value_block_bytes(row)));
    out.line("s_mov_b32 s28, 0x76543210");
    out.line("s_mov_b32 s29, 0xfedcba98");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("an element that is no finite number becomes a NaN: x + 0 * x");
    for register in 2..6 {
        out.line(&format!("v_mul_f32 v14, 0, v{register}"));
        out.line(&format!("v_add_f32 v{register}, v14, v{register}"));
    }
    out.comment("a value past the format's range is its largest magnitude: the conversion alone");
    out.comment("answers the NaN code there, which is kept for what is no finite number");
    out.line(&format!("s_mov_b32 s30, {:#010x}", E4M3_MAX.to_bits()));
    out.line(&format!("s_mov_b32 s31, {:#010x}", (-E4M3_MAX).to_bits()));
    for register in 6..10 {
        out.line(&format!("v_mul_f32 v14, 0, v{register}"));
        out.line(&format!(
            "v_med3_num_f32 v{register}, v{register}, s31, s30"
        ));
        out.line(&format!("v_add_f32 v{register}, v14, v{register}"));
    }
    out.comment("the head's largest finite magnitude, over the wave");
    out.line("v_mov_b32 v10, 0");
    for register in 2..6 {
        out.line(&format!("v_max_num_f32 v10, |v{register}|, v10"));
    }
    for mask in [1, 2, 4, 8] {
        out.line(&format!(
            "v_max_num_f32_dpp v10, v10, v10 row_xmask:{mask} row_mask:0xf bank_mask:0xf"
        ));
    }
    out.line("v_permlanex16_b32 v14, v10, s28, s29");
    out.line("v_max_num_f32 v10, v14, v10");
    out.line(&format!("v_max_num_f32 v10, {LEAST_MAXIMUM}, v10"));
    out.comment("the scale: seven binades under the maximum's own; its reciprocal is exact");
    out.line("v_and_b32 v10, 0x7f800000, v10");
    out.line(&format!(
        "v_subrev_u32 v10, {:#010x}, v10",
        SCALE_BINADES << 23
    ));
    out.line("v_sub_u32 v12, 0x7f000000, v10");
    for register in 2..6 {
        out.line(&format!("v_mul_f32 v{register}, v12, v{register}"));
    }
    out.comment("the codes, four a lane: keys v16, values v17");
    for (first, codes) in [(2u32, 16u32), (6, 17)] {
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
    out.comment("position-major, both streams: block + p * row + head * 128 + lane * 4");
    if row.is_power_of_two() {
        out.line(&format!("s_lshl_b32 s26, s19, {}", row.trailing_zeros()));
    } else {
        out.line(&format!("s_mul_i32 s26, s19, {row}"));
    }
    out.line(&format!(
        "s_lshl_b32 s27, s21, {}",
        HEAD_DIM.trailing_zeros()
    ));
    out.line("s_add_u32 s26, s26, s27");
    out.line("v_lshlrev_b32 v18, 2, v0");
    out.line("v_add_u32 v18, s26, v18");
    out.line("v_add_u32 v19, s24, v18");
    out.line("v_add_u32 v18, s23, v18");
    out.line("global_store_dword v18, v16, s[4:5]");
    out.line("global_store_dword v19, v17, s[6:7]");
    out.comment("the key scale, from lane zero: block + 16 * row + head * 64 + p * 4");
    out.line(&format!("s_mul_i32 s26, s21, {}", 4 * BLOCK_POSITIONS));
    out.line(&format!("s_add_u32 s26, s26, {}", scale_plane(row)));
    out.line("s_lshl_b32 s27, s19, 2");
    out.line("s_add_u32 s26, s26, s27");
    out.line("s_add_u32 s26, s23, s26");
    out.line("v_mov_b32 v20, s26");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v0");
    out.line("s_and_saveexec_b32 s27, vcc_lo");
    out.line("global_store_dword v20, v10, s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}
