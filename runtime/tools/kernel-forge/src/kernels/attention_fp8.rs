// =============================================================================
// File: attention_fp8.rs
// Description: A lossy prototype (TF-P02-095 S14, default off): the hybrid's key and value cache held as FP8 E4M3 codes under one single-precision scale a position and key head, the append that writes it, and the matrix-unit attention that reads it for a prompt, a verify run and a single step alike, flash-decoding style, with the fold of its slices.
// Example: kernel-forge attention-fp8 backends/amd/asm/attention_fp8_gfx1201_v1.s
// =============================================================================

//! **The cache.** A block of sixteen positions of one layer holds, for a cache row of `E`
//! elements (`E = 256 · key heads`), first the codes, then the scales:
//!
//! - keys: `16 · E` bytes of codes, position-major (`p · E + head · 256 + dimension`), then
//!   `heads · 16` single-precision scales, head-major (`16 · E + head · 64 + p · 4`);
//! - values: the same bytes, but the codes of one head are stored **transposed** inside the
//!   block (`head · 4096 + dimension · 16 + p`), so that the matrix unit's value operand — eight
//!   consecutive positions of one dimension — is eight consecutive bytes; the scales follow as for
//!   the keys.
//!
//! A block is `16 · E + E / 4` bytes: 0.508 of the half-precision block at four key heads, 0.516 at
//! the two a card of a tensor-parallel pair caches. The scale of a position's head is
//! `max |x| / 448` over its 256 elements (`448` is E4M3's largest finite value), so the head's
//! largest element lands on the top code and no element saturates; a code is `x / scale` rounded
//! to nearest even by `v_cvt_pk_fp8_f32` after a clamp to `±448`.
//!
//! **The reader** is `attention_flash_decode` (S13's matrix-unit decode prototype) over this
//! cache. One wave owns sixteen queries of one key head — a run's rows times the six query heads
//! that share it — over one slice of the key history (a power of two of positions, an argument:
//! 512 for a step, larger for a prompt). Its changes:
//!
//! - the key codes widen in registers (`v_cvt_pk_f32_fp8`, `v_cvt_pk_rtz_f16_f32`, exact: every
//!   E4M3 value is a half-precision value) into the half-precision operand, and the depth is
//!   permuted so a lane's 128 elements are contiguous — the query is loaded permuted alike, so
//!   the score is the same sum;
//! - each score is multiplied by its key's scale (single precision, after the product);
//! - each softmax weight is multiplied by its value's scale times `2^12` before it narrows to half
//!   precision (the total is summed from the unscaled weights, and the record takes the `2^12`
//!   back), so the value codes enter the second product as they are, widened exactly;
//! - the scales arrive through the scalar cache, sixteen a block, and each lane picks the eight of
//!   its half of the tile.
//!
//! **The record a slice leaves** (TF-P02-104 lever H, ADR-0050 amendment of 2026-11-08): its
//! maximum and total in single precision, and its accumulator divided by its total in half
//! precision, saturated at `±65,504` ([`half_record`]), as vLLM's R4D decode leaves its split
//! records. Divided by the total, an element is a softmax average of the slice's values, so it is
//! bounded by their largest magnitude; the fold weights each record by `exp(m - max)` times its
//! total. 520 bytes a query and slice where the single-precision accumulator took 1,032.

use super::BLOCK_POSITIONS;
use crate::asm::Source;

/// Query heads that share one key head.
pub const GROUP: u32 = 6;
/// **Where the attention and its fold read the step's row table** (TF-P02-104): the first 16-aligned
/// kernarg offset past each program's last argument. A zero table is the unfolded dispatch of one
/// run, which the verify, packed and prompt passes keep. `ATTENTION_FOLD_ARGUMENT` and
/// `FOLD_FOLD_ARGUMENT` on the host side.
pub const ATTENTION_FOLD_ARGUMENT: u32 = 0x60;
pub const FOLD_FOLD_ARGUMENT: u32 = 0x30;
/// The slots of the table's Attention entry the two programs add to their arguments: the query
/// row (also the attended row of the fold, slot 0), the seat's block-table row, the position and the
/// first query (`row * query heads`).
pub const FOLD_QUERY_SLOT: u32 = 1;
pub const FOLD_ATTENDED_SLOT: u32 = 0;
pub const FOLD_BLOCK_ROW_SLOT: u32 = 10;
pub const FOLD_POSITION_SLOT: u32 = 7;
pub const FOLD_QUERIES_SLOT: u32 = 11;
/// **The slot of a row's slice shift** (TF-P02-104 lever G): a batched step's seats stand at their
/// own lengths, and each row's slices are cut by its own length (the host's `fp8_row_shift`), so the
/// attention's `s51` and the fold's `s25` are row zero's plus this slot's delta.
pub const FOLD_SHIFT_SLOT: u32 = 12;
const HEAD_DIM: u32 = 256;
const TILE: u32 = 16;
const DIM_TILES: u32 = HEAD_DIM / TILE;
/// Dimension tiles a stage widens: the operand bank is thirty-two registers.
const STAGE: u32 = 8;
/// E4M3's largest finite value.
const E4M3_MAX: f32 = 448.0;
/// The factor the softmax weights carry into the half-precision operand, and the fold removes.
pub const WEIGHT_SHIFT: i32 = 12;

/// Bytes one block of a cache row of `row` elements takes.
#[must_use]
pub const fn block_bytes(row: u32) -> u32 {
    BLOCK_POSITIONS * row + row / 4
}

fn hex(value: f32) -> String {
    format!("{:#010x}", value.to_bits())
}

/// **The append**: one wave a position and key head. The arguments are the half-precision
/// append's — `0x00` keys, `0x08` values, `0x10` key source, `0x18` value source (single
/// precision, `[position][row]`), `0x20` first position, `0x24` the layer's first element (zero),
/// `0x28` the seat's block-table row, `0x30` the row fold — and so is the grid: `row / 256`
/// workgroups a position.
#[allow(clippy::too_many_lines)]
pub fn write_append(row: u32) -> String {
    assert!(
        row.is_power_of_two() && row >= HEAD_DIM,
        "a row of whole heads"
    );
    let heads = row / HEAD_DIM;
    let file = format!("kv_append_fp8_r{row}_gfx1201_v1.s");
    let mut out = Source::new(
        &file,
        &format!(
            "Prototype gfx1201 append of the FP8 E4M3 key and value cache over a cache row of {row} elements (TF-P02-095 S14, lossy, default off): one wave a position's key head, the head's scale max|x|/448 in single precision, codes rounded to nearest even, keys position-major and values transposed inside their block of sixteen positions."
        ),
    );
    out.comment("s[4:5] keys, s[6:7] values, s[8:9] key source, s[10:11] value source,");
    out.comment("s12 first position, s13 the layer's first element, s[16:17] the block row");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s12, s[0:1], 0x20");
    out.line("s_load_dword s13, s[0:1], 0x24");
    out.line("s_load_dwordx2 s[16:17], s[0:1], 0x28");
    out.row_fold_load(0x30);
    out.line("s_waitcnt lgkmcnt(0)");
    out.row_fold(20, &[(0, 8), (1, 10), (2, 16)], &[(3, 12)]);
    out.comment("this wave's key head s21 and position s14");
    out.line(&format!("s_and_b32 s21, s20, {}", heads - 1));
    out.line(&format!("s_lshr_b32 s14, s20, {}", heads.trailing_zeros()));
    out.line("s_add_u32 s14, s12, s14");
    out.comment("the source: 256 elements a wave, eight a lane");
    out.line("v_lshlrev_b32 v1, 5, v0");
    out.line("s_lshl_b32 s22, s20, 10");
    out.line("v_add_u32 v1, s22, v1");
    out.line("global_load_dwordx4 v[2:5], v1, s[8:9]");
    out.line("global_load_dwordx4 v[6:9], v1, s[8:9] offset:16");
    out.line("global_load_dwordx4 v[10:13], v1, s[10:11]");
    out.line("global_load_dwordx4 v[14:17], v1, s[10:11] offset:16");
    out.comment("the block the position lives in, and its place there");
    out.line(&format!(
        "s_lshr_b32 s15, s14, {}",
        BLOCK_POSITIONS.trailing_zeros()
    ));
    out.line("s_lshl_b32 s15, s15, 2");
    out.line("s_load_dword s18, s[16:17], s15");
    out.line(&format!("s_and_b32 s19, s14, {}", BLOCK_POSITIONS - 1));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line(&format!("s_mul_i32 s18, s18, {}", block_bytes(row)));
    out.line("s_mov_b32 s28, 0x76543210");
    out.line("s_mov_b32 s29, 0xfedcba98");
    out.line(&format!("s_mov_b32 s23, {}", hex(E4M3_MAX)));
    out.line(&format!("s_mov_b32 s24, {}", hex(-E4M3_MAX)));
    out.line("s_waitcnt vmcnt(0)");
    for (first, amax, scale, inverse) in [(2u32, 18u32, 18u32, 20u32), (10, 19, 19, 21)] {
        out.comment("the head's largest magnitude, over the wave");
        out.line(&format!("v_mov_b32 v{amax}, 0"));
        for index in 0..8 {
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
        out.line(&format!("v_permlanex16_b32 v22, v{amax}, s28, s29"));
        out.line(&format!("v_max_num_f32 v{amax}, v22, v{amax}"));
        out.comment("its scale, kept from zero, and the reciprocal the codes are formed with");
        out.line(&format!("v_max_num_f32 v{amax}, 0x0da24260, v{amax}"));
        out.line(&format!(
            "v_mul_f32 v{scale}, {}, v{amax}",
            hex(1.0 / E4M3_MAX)
        ));
        out.line(&format!("v_rcp_f32 v{inverse}, v{scale}"));
        out.line("s_nop 1");
        for index in 0..8 {
            let x = first + index;
            out.line(&format!("v_mul_f32 v{x}, v{inverse}, v{x}"));
            out.line(&format!("v_med3_num_f32 v{x}, v{x}, s24, s23"));
        }
    }
    out.comment("the codes: keys v[22:23], values v[24:25], two values a half of a register");
    for (first, codes) in [(2u32, 22u32), (10, 24)] {
        for word in 0..2 {
            let x = first + 4 * word;
            out.line(&format!(
                "v_cvt_pk_fp8_f32 v{}, v{x}, v{}",
                codes + word,
                x + 1
            ));
            out.line(&format!(
                "v_cvt_pk_fp8_f32 v{}, v{}, v{} op_sel:[0,0,1]",
                codes + word,
                x + 2,
                x + 3
            ));
        }
    }
    out.comment("keys, position-major: block + p * row + head * 256 + lane * 8");
    out.line(&format!("s_mul_i32 s25, s19, {row}"));
    out.line("s_add_u32 s25, s18, s25");
    out.line(&format!("s_mul_i32 s26, s21, {HEAD_DIM}"));
    out.line("s_add_u32 s25, s25, s26");
    out.line("v_lshlrev_b32 v26, 3, v0");
    out.line("v_add_u32 v26, s25, v26");
    out.line("global_store_dwordx2 v26, v[22:23], s[4:5]");
    out.comment("values, transposed: block + head * 4096 + (lane * 8 + i) * 16 + p");
    out.line(&format!(
        "s_mul_i32 s25, s21, {}",
        HEAD_DIM * BLOCK_POSITIONS
    ));
    out.line("s_add_u32 s25, s18, s25");
    out.line("s_add_u32 s25, s25, s19");
    out.line("v_lshlrev_b32 v27, 7, v0");
    out.line("v_add_u32 v27, s25, v27");
    out.line("v_lshrrev_b32 v28, 8, v24");
    out.line("v_lshrrev_b32 v29, 8, v25");
    // a register's byte 0 is dimension `base`, its byte 2 (the high half's low byte) `base + 2`
    for (register, base) in [(24u32, 0u32), (28, 1), (25, 4), (29, 5)] {
        out.line(&format!(
            "global_store_b8 v27, v{register}, s[6:7] offset:{}",
            16 * base
        ));
        out.line(&format!(
            "global_store_d16_hi_b8 v27, v{register}, s[6:7] offset:{}",
            16 * (base + 2)
        ));
    }
    out.comment("the two scales, from lane zero: block + 16 * row + head * 64 + p * 4");
    out.line(&format!("s_mul_i32 s25, s21, {}", 4 * BLOCK_POSITIONS));
    out.line(&format!("s_add_u32 s25, s25, {}", BLOCK_POSITIONS * row));
    out.line("s_lshl_b32 s26, s19, 2");
    out.line("s_add_u32 s25, s25, s26");
    out.line("s_add_u32 s25, s18, s25");
    out.line("v_mov_b32 v30, s25");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v0");
    out.line("s_and_saveexec_b32 s27, vcc_lo");
    out.line("global_store_dword v30, v18, s[4:5]");
    out.line("global_store_dword v30, v19, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// Widens sixteen registers of codes at `raw` into thirty-two of half-precision pairs at `wide`
/// (`raw = wide + 16`, in place, in order), with `temporary` and the one after it for the single
/// precision in between. Exact: every E4M3 value is a half-precision value.
fn widen(out: &mut Source, wide: u32, temporary: u32) {
    let raw = wide + 16;
    for register in 0..16 {
        for half in 0..2 {
            out.line(&format!(
                "v_cvt_pk_f32_fp8 v[{temporary}:{}], v{}{}",
                temporary + 1,
                raw + register,
                if half == 1 { " op_sel:[1,0]" } else { "" }
            ));
            out.line(&format!(
                "v_cvt_pk_rtz_f16_f32 v{}, v{temporary}, v{}",
                wide + 2 * register + half,
                temporary + 1
            ));
        }
    }
}

/// **The value codes of the key tile's positions past `reach` set to zero** (ADR-0063 amendment of
/// 2026-11-08), in the half-precision operand `wide` four registers a slot holds after [`widen`]:
/// lane `l` holds positions `s26 + 8 (l / 16) + k`, register `j` of a slot positions `2j` and
/// `2j + 1` in its halves. Taken only on a key tile that reaches past `reach` (the farthest
/// position a row of the tile attends, exclusive), where every query weighs those positions zero:
/// a block's leftover codes there, a NaN included, contribute nothing, and a tile wholly inside the
/// reach is untouched, so a finite cache answers the bits it answered.
fn mask_values_past_reach(
    out: &mut Source,
    wide: u32,
    slots: u32,
    reach: &str,
    keyidx: u32,
    tmp: u32,
    label: &str,
) {
    out.line(&format!("s_add_u32 s55, s26, {TILE}"));
    out.line(&format!("s_cmp_le_u32 s55, {reach}"));
    out.line(&format!("s_cbranch_scc1 {label}"));
    out.comment(
        "this lane's positions left inside the reach: reach - (tile start + its eight's base)",
    );
    out.line(&format!("s_sub_u32 s55, {reach}, s26"));
    out.line(&format!("v_sub_nc_u32 v{tmp}, s55, v{keyidx}"));
    for slot in 0..slots {
        for register in 0..4 {
            let (low, high) = (2 * register, 2 * register + 1);
            out.line(&format!("v_cmp_lt_i32_e32 vcc_lo, {low}, v{tmp}"));
            out.line(&format!(
                "v_cndmask_b32_e64 v{}, 0, 0xffff, vcc_lo",
                tmp + 1
            ));
            out.line(&format!("v_cmp_lt_i32_e32 vcc_lo, {high}, v{tmp}"));
            out.line(&format!(
                "v_cndmask_b32_e64 v{}, 0, 0xffff0000, vcc_lo",
                tmp + 2
            ));
            out.line(&format!("v_or_b32 v{0}, v{0}, v{1}", tmp + 1, tmp + 2));
            out.line(&format!(
                "v_and_b32 v{0}, v{1}, v{0}",
                wide + 4 * slot + register,
                tmp + 1
            ));
        }
    }
    out.label(label);
}

/// **[`mask_values_past_reach`] for the shared program's value image**: one unit is one
/// dimension's sixteen positions of the key tile at `s26`, eight registers of position pairs after
/// [`widen_unit`] (register `j` positions `2j` and `2j + 1`), the same positions in every lane, so
/// the bound is scalar: positions at or past `reach` (the workgroup's) are set to zero, on a tile
/// that reaches past it alone.
fn mask_value_unit_past_reach(out: &mut Source, wide: u32, reach: &str, label: &str) {
    out.line(&format!("s_add_u32 s55, s26, {TILE}"));
    out.line(&format!("s_cmp_le_u32 s55, {reach}"));
    out.line(&format!("s_cbranch_scc1 {label}"));
    out.line(&format!("s_sub_u32 s55, {reach}, s26"));
    for register in 0..8 {
        let (low, high) = (2 * register, 2 * register + 1);
        out.line(&format!("s_cmp_lt_u32 {low}, s55"));
        out.line("s_cselect_b32 s2, 0xffff, 0");
        out.line(&format!("s_cmp_lt_u32 {high}, s55"));
        out.line("s_cselect_b32 s3, 0xffff0000, 0");
        out.line("s_or_b32 s2, s2, s3");
        out.line(&format!("v_and_b32 v{0}, s2, v{0}", wide + register));
    }
    out.label(label);
}

/// **The attention's registers**: the queries, the accumulator, the scores, the operand bank, the
/// running maximum and total, the query and position registers, the mask constant, the temporaries
/// and the scalar banks of the block's key and value scales. One table for both programs, so the
/// arithmetic they share is one text.
#[derive(Clone, Copy)]
struct Registers {
    qf: u32,
    o: u32,
    s: u32,
    kv: u32,
    maxv: u32,
    den: u32,
    qaddr: u32,
    keyidx: u32,
    qidx: u32,
    negbig: u32,
    tmp: u32,
    key_scales: u32,
    value_scales: u32,
}

const REGISTERS: Registers = {
    let qf = 8;
    let o = qf + 4 * DIM_TILES;
    let s = o + 8 * DIM_TILES;
    let kv = s + 8;
    let maxv = kv + 4 * STAGE;
    let den = maxv + 1;
    let qaddr = den + 3;
    let keyidx = qaddr + 1;
    let qidx = keyidx + 1;
    let negbig = qidx + 1;
    Registers {
        qf,
        o,
        s,
        kv,
        maxv,
        den,
        qaddr,
        keyidx,
        qidx,
        negbig,
        tmp: negbig + 1,
        key_scales: 64,
        value_scales: 80,
    }
};

/// **Steps 2 to 9 of a key tile** (the design's section 1.5): each score times its key's scale and
/// the head width's, the causal mask, the tile's maximum, `alpha` (left in `tmp + 3`), the weights
/// and the total, and the weights times their value's scale and `2^12`, narrowed and packed into
/// the scores' first four registers. The scales must have landed.
fn scores_to_weights(out: &mut Source, registers: Registers) {
    let Registers {
        s,
        kv,
        maxv,
        den,
        keyidx,
        qidx,
        negbig,
        tmp,
        key_scales,
        value_scales,
        ..
    } = registers;
    let scale = hex(1.0f32 / (HEAD_DIM as f32).sqrt());
    let weight_shift = hex(2.0f32.powi(WEIGHT_SHIFT));
    for index in 0..8 {
        out.line(&format!("v_mov_b32 v{tmp}, s{}", key_scales + index));
        out.line(&format!(
            "v_cndmask_b32_e64 v{tmp}, v{tmp}, s{}, s50",
            key_scales + 8 + index
        ));
        out.line(&format!("v_mul_f32 v{0}, v{tmp}, v{0}", s + index));
        out.line(&format!("v_mul_f32 v{0}, {scale}, v{0}", s + index));
    }
    out.comment(
        "causal bound without a branch: a key past this lane's query is pushed out of range",
    );
    out.line(&format!("v_add_u32 v{tmp}, s26, v{keyidx}"));
    for index in 0..8 {
        out.line(&format!("v_add_u32 v{}, {index}, v{tmp}", tmp + 1));
        out.line(&format!("v_cmp_le_u32_e32 vcc_lo, v{}, v{qidx}", tmp + 1));
        out.line(&format!(
            "v_cndmask_b32_e32 v{0}, v{negbig}, v{0}, vcc_lo",
            s + index
        ));
    }
    out.comment("row maximum: eight registers of this lane, then the other half of the wave");
    out.line(&format!("v_max3_f32 v{tmp}, v{s}, v{}, v{}", s + 1, s + 2));
    out.line(&format!(
        "v_max3_f32 v{tmp}, v{tmp}, v{}, v{}",
        s + 3,
        s + 4
    ));
    out.line(&format!(
        "v_max3_f32 v{tmp}, v{tmp}, v{}, v{}",
        s + 5,
        s + 6
    ));
    out.line(&format!("v_max_f32 v{tmp}, v{tmp}, v{}", s + 7));
    out.line(&format!("v_permlanex16_b32 v{}, v{tmp}, s28, s29", tmp + 1));
    out.line(&format!("v_max_f32 v{tmp}, v{tmp}, v{}", tmp + 1));
    out.line(&format!("v_max_f32 v{}, v{maxv}, v{tmp}", tmp + 2));
    out.line(&format!("v_sub_f32 v{}, v{maxv}, v{}", tmp + 3, tmp + 2));
    out.line(&format!("v_mul_f32 v{0}, 0x3fb8aa3b, v{0}", tmp + 3));
    out.line(&format!("v_exp_f32 v{0}, v{0}", tmp + 3));
    out.line(&format!("v_mov_b32 v{maxv}, v{}", tmp + 2));
    for index in 0..8 {
        out.line(&format!("v_sub_f32 v{0}, v{0}, v{1}", s + index, tmp + 2));
    }
    for index in 0..8 {
        out.line(&format!("v_mul_f32 v{0}, 0x3fb8aa3b, v{0}", s + index));
    }
    for index in 0..8 {
        out.line(&format!("v_exp_f32 v{0}, v{0}", s + index));
    }
    out.line(&format!("v_add_f32 v{}, v{s}, v{}", tmp + 4, s + 1));
    for index in 2..8 {
        out.line(&format!("v_add_f32 v{0}, v{0}, v{1}", tmp + 4, s + index));
    }
    out.line(&format!(
        "v_permlanex16_b32 v{}, v{}, s28, s29",
        tmp + 5,
        tmp + 4
    ));
    out.line(&format!("v_add_f32 v{0}, v{0}, v{1}", tmp + 4, tmp + 5));
    out.line(&format!("v_mul_f32 v{den}, v{den}, v{}", tmp + 3));
    out.line(&format!("v_add_f32 v{den}, v{den}, v{}", tmp + 4));
    out.comment("each weight times its value's scale and 2^12, after the total took it unscaled");
    for index in 0..8 {
        out.line(&format!("v_mov_b32 v{tmp}, s{}", value_scales + index));
        out.line(&format!(
            "v_cndmask_b32_e64 v{tmp}, v{tmp}, s{}, s50",
            value_scales + 8 + index
        ));
        out.line(&format!("v_mul_f32 v{tmp}, {weight_shift}, v{tmp}"));
        out.line(&format!("v_mul_f32 v{0}, v{tmp}, v{0}", s + index));
    }
    out.comment(
        "a masked key's weight is zero whatever its value's scale holds (ADR-0063 amendment",
    );
    out.comment(
        "of 2026-11-08): a position past a query's reach weighs exactly zero already, so a",
    );
    out.comment(
        "finite scale answers the same bits, and a block's leftover non-finite scale nothing",
    );
    out.line(&format!("v_add_u32 v{}, s26, v{keyidx}", tmp + 1));
    for index in 0..8 {
        out.line(&format!("v_add_u32 v{}, {index}, v{}", tmp + 2, tmp + 1));
        out.line(&format!("v_cmp_le_u32_e32 vcc_lo, v{}, v{qidx}", tmp + 2));
        out.line(&format!(
            "v_cndmask_b32_e32 v{0}, 0, v{0}, vcc_lo",
            s + index
        ));
    }
    for index in 0..8 {
        out.line(&format!("v_cvt_f16_f32 v{}, v{}", kv + index, s + index));
    }
    for index in 0..4 {
        out.line(&format!(
            "v_pack_b32_f16 v{}, v{}, v{}",
            s + index,
            kv + 2 * index,
            kv + 2 * index + 1
        ));
    }
}

/// Half precision's largest finite value: a record's element saturates at it, never at infinity.
pub const RECORD_HALF_MAX: f32 = 65_504.0;
/// Bytes of one slice's record of a query: 256 half-precision elements (the slice's maximum and
/// total stay single precision, in the maxima buffer). The host's `FP8_ACCUMULATOR_BYTES`.
pub const RECORD_BYTES: u32 = HEAD_DIM * 2;

/// **One dimension tile's half of a slice's record** (TF-P02-104 lever H, ADR-0050 amendment of
/// 2026-11-08): the eight accumulator sums at `first` times `inverse` (the reciprocal of the slice's
/// total times `2^-12`, so each is the slice's softmax average of its values), each held to
/// `±`[`RECORD_HALF_MAX`] so a value past half precision's range saturates instead of rounding to
/// infinity, rounded to nearest even into half precision, and packed in dimension order into
/// `first .. first + 4` (a pair a register, the lower dimension in the low half).
pub fn half_record(out: &mut Source, first: u32, inverse: u32) {
    for register in first..first + 8 {
        out.line(&format!("v_mul_f32 v{register}, v{register}, v{inverse}"));
        out.line(&format!(
            "v_min_num_f32 v{register}, {}, v{register}",
            hex(RECORD_HALF_MAX)
        ));
        out.line(&format!(
            "v_max_num_f32 v{register}, {}, v{register}",
            hex(-RECORD_HALF_MAX)
        ));
        out.line(&format!("v_cvt_f16_f32 v{register}, v{register}"));
    }
    for pair in 0..4 {
        out.line(&format!(
            "v_pack_b32_f16 v{}, v{}, v{}",
            first + pair,
            first + 2 * pair,
            first + 2 * pair + 1
        ));
    }
}

/// **The record of every row the slice reaches**, at its query's place: the slice's maximum and
/// total in single precision, its accumulator normalised into half precision ([`half_record`]);
/// then the end of the program (`.Ldone`).
fn store_partial(out: &mut Source, registers: Registers) {
    let Registers {
        o,
        maxv,
        den,
        qaddr,
        tmp,
        ..
    } = registers;
    out.comment("the record of a row this slice reaches, at its query's place");
    out.line(&format!("v_add_u32 v{tmp}, s21, v2"));
    out.divide(
        &format!("v{tmp}"),
        &format!("{GROUP}"),
        tmp + 1,
        tmp + 2,
        tmp + 3,
    );
    out.comment("stored when the row is the run's and the slice starts before its reach");
    out.line(&format!("v_cmp_gt_u32_e32 vcc_lo, s16, v{}", tmp + 1));
    out.line("s_and_saveexec_b32 s33, vcc_lo");
    out.line("s_cbranch_execz .Ldone");
    out.line("s_lshl_b32 s45, s39, s51");
    out.line(&format!("v_add_u32 v{}, s14, v{}", tmp + 3, tmp + 1));
    out.line(&format!("v_cmp_ge_u32_e64 vcc_lo, v{}, s45", tmp + 3));
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("s_cbranch_execz .Ldone");
    out.comment("the query's place: the run's first, plus row times the run's queries a row, plus");
    out.comment("its head; a slice's partials stand `s37` queries after the slice before");
    out.line(&format!("s_mul_i32 s46, s15, {GROUP}"));
    out.line(&format!("v_mul_lo_u32 v{}, s46, v{}", tmp + 3, tmp + 1));
    out.line(&format!("s_mul_i32 s47, s31, {GROUP}"));
    out.line(&format!("v_add_u32 v{0}, s47, v{0}", tmp + 3));
    out.line(&format!("v_add_u32 v{0}, v{1}, v{0}", tmp + 3, tmp + 2));
    out.line(&format!("v_add_u32 v{0}, s38, v{0}", tmp + 3));
    out.line("s_mul_i32 s48, s39, s37");
    out.line(&format!("v_add_u32 v{0}, s48, v{0}", tmp + 3));
    out.comment("its maximum and total, from the lanes of the first half");
    out.line(&format!("v_lshlrev_b32 v{}, 3, v{}", tmp + 4, tmp + 3));
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v3");
    out.line("s_and_saveexec_b32 s49, vcc_lo");
    out.line(&format!(
        "global_store_dword v{}, v{maxv}, s[12:13]",
        tmp + 4
    ));
    out.line(&format!(
        "global_store_dword v{}, v{den}, s[12:13] offset:4",
        tmp + 4
    ));
    out.line("s_mov_b32 exec_lo, s49");
    out.comment(
        "its record: the accumulator over the total, the weights' 2^12 taken back, in half",
    );
    out.comment("precision, eight dimensions a lane a dimension tile");
    let inverse = tmp + 5;
    out.line(&format!("v_rcp_f32 v{inverse}, v{den}"));
    out.line("s_nop 1");
    out.line(&format!(
        "v_mul_f32 v{inverse}, {}, v{inverse}",
        hex(2.0f32.powi(-WEIGHT_SHIFT))
    ));
    out.line(&format!("v_lshlrev_b32 v{qaddr}, 8, v{}", tmp + 3));
    out.line(&format!("v_lshlrev_b32 v{tmp}, 3, v3"));
    out.line(&format!("v_add_u32 v{qaddr}, v{tmp}, v{qaddr}"));
    out.line(&format!("v_lshlrev_b32 v{qaddr}, 1, v{qaddr}"));
    for dimension in 0..DIM_TILES {
        let first = o + 8 * dimension;
        half_record(out, first, inverse);
        out.line(&format!(
            "global_store_dwordx4 v{qaddr}, v[{first}:{}], s[4:5] offset:{}",
            first + 3,
            32 * dimension
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Ldone");
    out.line("s_mov_b32 exec_lo, s33");
    out.line("s_endpgm");
}

/// **The attention.** Arguments: `0x00` partial accumulators, `0x08` query (single precision,
/// `[row][query heads · 256]`), `0x10` keys, `0x18` values, `0x20` the seat's block-table row,
/// `0x28` partial maxima and totals, `0x30` the run's first position, `0x34` the layer's first
/// element (zero), `0x38` the run's rows, `0x3c` key heads, `0x40` the query row stride (elements),
/// `0x44` the cache row (elements), `0x48` query tiles, `0x4c` queries a slice of the partials,
/// `0x50` the run's first query in the partials, `0x54` the slice's positions as a shift. Grid:
/// `slices · tiles · key heads`.
#[allow(clippy::too_many_lines)]
pub fn write() -> String {
    let Registers {
        qf,
        o,
        s,
        kv,
        maxv,
        den,
        qaddr,
        keyidx,
        qidx,
        negbig,
        tmp,
        key_scales,
        value_scales,
    } = REGISTERS;
    let kaddr = den + 1;
    let vaddr = kaddr + 1;
    let kbase = tmp + 6;
    let vbase = tmp + 7;
    assert!(vbase <= 255, "the registers outgrow the file");
    // the scales of a block's head: keys s[64:79], values s[80:95]
    let mut out = Source::new(
        "attention_fp8_gfx1201_v1.s",
        "Prototype gfx1201 attention over the FP8 E4M3 cache of heads of two hundred and fifty-six (TF-P02-095 S14, lossy, default off): one wave owns sixteen queries of one key head — a run's rows times the six query heads that share it — over one slice of the key history, widens the key codes into the half-precision operand, scales each score by its key's scale and each softmax weight by its value's, and leaves its maximum, its total and its accumulator over its total in half precision for the fold.",
    );
    out.comment("s[4:5] partial accumulators, s[6:7] query, s[8:9] keys, s[10:11] values,");
    out.comment("s[40:41] the seat's block-table row, s[12:13] partial maxima and totals,");
    out.comment("s14 the run's first position, s18 the first slice, s16 the run's rows,");
    out.comment("s15 key heads, s34 the query row stride, s35 the cache row, s36 query tiles,");
    out.comment("s37 queries a slice of the partials, s38 the run's first query in the partials,");
    out.comment("s51 the slice's positions as a shift");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[40:41], s[0:1], 0x20");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x28");
    out.line("s_load_dword s14, s[0:1], 0x30");
    out.line("s_load_dword s18, s[0:1], 0x34");
    out.line("s_load_dword s16, s[0:1], 0x38");
    out.line("s_load_dword s15, s[0:1], 0x3c");
    out.line("s_load_dword s34, s[0:1], 0x40");
    out.line("s_load_dword s35, s[0:1], 0x44");
    out.line("s_load_dword s36, s[0:1], 0x48");
    out.line("s_load_dword s37, s[0:1], 0x4c");
    out.line("s_load_dword s38, s[0:1], 0x50");
    out.line("s_load_dword s51, s[0:1], 0x54");
    out.row_fold_load(ATTENTION_FOLD_ARGUMENT);
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment(
        "a step of several seats is one dispatch over its row table (TF-P02-104): the row's",
    );
    out.comment(
        "query, block-table row, first position and first query are row zero's plus its entry",
    );
    out.comment(
        "(slots 1, 10, 7 and 11), its slice shift row zero's plus slot 12, and the identifier",
    );
    out.comment("below is the group the fold cut out");
    out.row_fold(
        19,
        &[(FOLD_QUERY_SLOT, 6), (FOLD_BLOCK_ROW_SLOT, 40)],
        &[
            (FOLD_POSITION_SLOT, 14),
            (FOLD_QUERIES_SLOT, 38),
            (FOLD_SHIFT_SLOT, 51),
        ],
    );
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_and_b32 v2, 15, v1");
    out.line("v_lshrrev_b32 v3, 4, v1");
    out.comment("the identifier: (slice * tiles + tile) * key heads + key head");
    out.divide("s19", "s15", 5, 6, 4);
    out.line("v_readfirstlane_b32 s20, v5");
    out.line("v_readfirstlane_b32 s31, v6");
    out.divide("s20", "s36", 5, 6, 4);
    out.line("v_readfirstlane_b32 s39, v5");
    out.comment("a dispatch over a run of slices names the first: the slice is absolute, so a record stands at its place");
    out.line("s_add_u32 s39, s39, s18");
    out.line("v_readfirstlane_b32 s30, v6");
    out.line(&format!("s_lshl_b32 s21, s30, {}", TILE.ilog2()));
    out.comment("the slice's first position, and the farthest reach of the tile's rows");
    out.line("s_lshl_b32 s26, s39, s51");
    out.line("s_lshl_b32 s52, 1, s51");
    out.line(&format!("s_add_u32 s24, s21, {}", TILE - 1));
    out.divide("s24", &format!("{GROUP}"), 5, 6, 4);
    out.line("v_readfirstlane_b32 s24, v5");
    out.line("s_sub_u32 s17, s16, 1");
    out.line("s_min_u32 s24, s24, s17");
    out.line("s_add_u32 s24, s24, s14");
    out.line("s_add_u32 s24, s24, 1");
    out.line("s_add_u32 s25, s26, s52");
    out.line("s_min_u32 s25, s25, s24");
    out.comment("a slice no row of this tile reaches leaves at once");
    out.line("s_cmp_ge_u32 s26, s25");
    out.line("s_cbranch_scc0 .Lreached");
    out.line("s_endpgm");
    out.label(".Lreached");
    out.comment("tiles to walk: up to the slice's end, from the slice's first");
    out.line(&format!("s_add_u32 s25, s25, {}", TILE - 1));
    out.line(&format!("s_lshr_b32 s25, s25, {}", TILE.ilog2()));
    out.line(&format!("s_lshr_b32 s27, s26, {}", TILE.ilog2()));
    out.comment("this lane's query: its row of the run and its head among the six");
    out.line(&format!("v_add_u32 v{tmp}, s21, v2"));
    out.divide(
        &format!("v{tmp}"),
        &format!("{GROUP}"),
        tmp + 1,
        tmp + 2,
        tmp + 3,
    );
    out.comment("a row past the run's last is held to it, computed and never stored");
    out.line(&format!("v_min_u32 v{}, s17, v{}", tmp + 1, tmp + 1));
    out.line(&format!("v_add_u32 v{qidx}, s14, v{}", tmp + 1));
    out.comment(
        "the query: row times the row stride, plus the head's, plus this lane's half of the",
    );
    out.comment("depth (128 elements: the depth is permuted so a lane's key bytes are contiguous)");
    out.line(&format!("v_mul_lo_u32 v{qaddr}, s34, v{}", tmp + 1));
    out.line(&format!("s_mul_i32 s23, s31, {}", GROUP * HEAD_DIM));
    out.line(&format!("v_add_u32 v{qaddr}, s23, v{qaddr}"));
    out.line(&format!("v_lshlrev_b32 v{}, 8, v{}", tmp + 2, tmp + 2));
    out.line(&format!("v_add_u32 v{qaddr}, v{}, v{qaddr}", tmp + 2));
    out.line(&format!("v_lshlrev_b32 v{tmp}, 7, v3"));
    out.line(&format!("v_add_u32 v{qaddr}, v{tmp}, v{qaddr}"));
    out.line(&format!("v_lshlrev_b32 v{qaddr}, 2, v{qaddr}"));
    out.line(&format!("v_lshlrev_b32 v{keyidx}, 3, v3"));
    out.line(&format!("v_mov_b32 v{negbig}, 0xf149f2ca"));
    out.line("s_mov_b32 s28, 0x76543210");
    out.line("s_mov_b32 s29, 0xfedcba98");
    let scratch = kv;
    for pair in 0..DIM_TILES / 2 {
        for half in 0..2 {
            let dimension = 2 * pair + half;
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{qaddr}, s[6:7] offset:{}",
                scratch + 8 * half,
                scratch + 8 * half + 3,
                32 * dimension
            ));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{qaddr}, s[6:7] offset:{}",
                scratch + 8 * half + 4,
                scratch + 8 * half + 7,
                32 * dimension + 16
            ));
        }
        out.line("s_waitcnt vmcnt(0)");
        for half in 0..2 {
            let dimension = 2 * pair + half;
            for index in 0..8 {
                out.line(&format!(
                    "v_cvt_f16_f32 v{0}, v{0}",
                    scratch + 8 * half + index
                ));
            }
            for index in 0..4 {
                out.line(&format!(
                    "v_pack_b32_f16 v{}, v{}, v{}",
                    qf + 4 * dimension + index,
                    scratch + 8 * half + 2 * index,
                    scratch + 8 * half + 2 * index + 1
                ));
            }
        }
    }
    out.comment("the key head's bytes: position-major codes, transposed value codes, and scales");
    out.line(&format!("s_mul_i32 s22, s31, {HEAD_DIM}"));
    out.comment(
        "key operand address: key is the lane modulo sixteen, its half's 128 contiguous codes",
    );
    out.line(&format!("v_mul_lo_u32 v{kbase}, s35, v2"));
    out.line(&format!("v_add_u32 v{kbase}, s22, v{kbase}"));
    out.line(&format!("v_lshlrev_b32 v{tmp}, 7, v3"));
    out.line(&format!("v_add_u32 v{kbase}, v{tmp}, v{kbase}"));
    out.comment(
        "value operand address: dimension lane modulo sixteen, eight positions of its half",
    );
    out.line(&format!(
        "s_mul_i32 s45, s31, {}",
        HEAD_DIM * BLOCK_POSITIONS
    ));
    out.line(&format!("v_lshlrev_b32 v{vbase}, 4, v2"));
    out.line(&format!("v_add_u32 v{vbase}, s45, v{vbase}"));
    out.line(&format!("v_lshlrev_b32 v{tmp}, 3, v3"));
    out.line(&format!("v_add_u32 v{vbase}, v{tmp}, v{vbase}"));
    out.comment("a block in bytes, 16 * row + row / 4, and this head's scales in it");
    out.line(&format!("s_lshl_b32 s44, s35, {}", BLOCK_POSITIONS.ilog2()));
    out.line("s_lshr_b32 s46, s35, 2");
    out.line("s_add_u32 s44, s44, s46");
    out.line(&format!("s_lshl_b32 s53, s35, {}", BLOCK_POSITIONS.ilog2()));
    out.line(&format!(
        "s_lshl_b32 s46, s31, {}",
        (4 * BLOCK_POSITIONS).ilog2()
    ));
    out.line("s_add_u32 s53, s53, s46");
    out.comment(
        "the lanes of the second half of the wave hold the tile's positions eight to fifteen",
    );
    out.line("s_mov_b32 s50, 0xffff0000");
    out.line(&format!("v_mov_b32 v{maxv}, v{negbig}"));
    out.line(&format!("v_mov_b32 v{den}, 0"));
    for index in 0..8 * DIM_TILES {
        out.line(&format!("v_mov_b32 v{}, 0", o + index));
    }
    out.label(".Lkeytile");
    out.line(&format!("s_lshr_b32 s42, s26, {}", BLOCK_POSITIONS.ilog2()));
    out.line("s_lshl_b32 s42, s42, 2");
    out.line("s_load_dword s43, s[40:41], s42");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_mul_i32 s43, s43, s44");
    out.comment("the block's scales of this head, through the scalar cache");
    out.line("s_add_u32 s54, s43, s53");
    out.line("s_add_u32 s56, s8, s54");
    out.line("s_addc_u32 s57, s9, 0");
    out.line("s_add_u32 s58, s10, s54");
    out.line("s_addc_u32 s59, s11, 0");
    out.line(&format!(
        "s_load_dwordx16 s[{key_scales}:{}], s[56:57], 0x0",
        key_scales + 15
    ));
    out.line(&format!(
        "s_load_dwordx16 s[{value_scales}:{}], s[58:59], 0x0",
        value_scales + 15
    ));
    out.line(&format!("v_add_u32 v{kaddr}, s43, v{kbase}"));
    out.line(&format!("v_add_u32 v{vaddr}, s43, v{vbase}"));
    for index in 0..8 {
        out.line(&format!("v_mov_b32 v{}, 0", s + index));
    }
    for group in 0..DIM_TILES / STAGE {
        for load in 0..4 {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{kaddr}, s[8:9] offset:{}",
                kv + 16 + 4 * load,
                kv + 16 + 4 * load + 3,
                64 * group + 16 * load
            ));
        }
        out.line("s_waitcnt vmcnt(0)");
        widen(&mut out, kv, tmp);
        for slot in 0..STAGE {
            let dimension = group * STAGE + slot;
            out.line(&format!(
                "v_wmma_f32_16x16x16_f16 v[{s}:{}], v[{}:{}], v[{}:{}], v[{s}:{}]",
                s + 7,
                kv + 4 * slot,
                kv + 4 * slot + 3,
                qf + 4 * dimension,
                qf + 4 * dimension + 3,
                s + 7
            ));
        }
    }
    out.comment("each score times its key's scale, then the head width's");
    out.line("s_waitcnt lgkmcnt(0)");
    scores_to_weights(&mut out, REGISTERS);
    for index in 0..8 * DIM_TILES {
        out.line(&format!("v_mul_f32 v{0}, v{0}, v{1}", o + index, tmp + 3));
    }
    for group in 0..DIM_TILES / STAGE {
        for slot in 0..STAGE {
            let dimension = group * STAGE + slot;
            out.line(&format!(
                "global_load_dwordx2 v[{}:{}], v{vaddr}, s[10:11] offset:{}",
                kv + 16 + 2 * slot,
                kv + 16 + 2 * slot + 1,
                HEAD_DIM * dimension
            ));
        }
        out.line("s_waitcnt vmcnt(0)");
        widen(&mut out, kv, tmp);
        mask_values_past_reach(
            &mut out,
            kv,
            STAGE,
            "s24",
            keyidx,
            tmp,
            &format!(".Lvaluesinside{group}"),
        );
        for slot in 0..STAGE {
            let dimension = group * STAGE + slot;
            out.line(&format!(
                "v_wmma_f32_16x16x16_f16 v[{0}:{1}], v[{2}:{3}], v[{s}:{4}], v[{0}:{1}]",
                o + 8 * dimension,
                o + 8 * dimension + 7,
                kv + 4 * slot,
                kv + 4 * slot + 3,
                s + 3
            ));
        }
    }
    out.line(&format!("s_add_u32 s26, s26, {TILE}"));
    out.line("s_add_u32 s27, s27, 1");
    out.line("s_cmp_lt_u32 s27, s25");
    out.line("s_cbranch_scc1 .Lkeytile");
    store_partial(&mut out, REGISTERS);
    out.finish()
}

/// Slices the fold loads ahead of the one it folds: its two walks over a row's slices (the largest
/// maximum, then the weighted totals and sums) issue this many slices' loads at once and fold them in
/// ascending order as each lands, then fold the rest one at a time. The loads are the ones the
/// one-at-a-time walk makes and every slice is folded by the same instructions in the same order,
/// so an answer's bits do not depend on it; it only takes the round trips out of the chain.
pub const FOLD_PREFETCH: u32 = 8;
/// The fold's first register past the ones its prologue and its one-at-a-time walk use.
const FOLD_RING: u32 = 12;
/// Registers the fold declares: its ring of addresses and loaded values at [`FOLD_PREFETCH`]
/// slices (`compute_pgm_rsrc1` of `attention_fp8_fold_spec` grants them in granules of eight).
pub const FOLD_REGISTERS: u32 = FOLD_RING + 2 * (FOLD_PREFETCH + 1) + 3 * FOLD_PREFETCH;

/// **A walk of the fold over the slices `s22 .. s17`**, `FOLD_PREFETCH` at a time and then one at a
/// time. Each stream (`address`, its stride from one slice to the next, the base, the load and the
/// registers a slice's load fills) gets a ring of `FOLD_PREFETCH + 1` address registers, so no load
/// reads an address a later instruction rewrites, and `FOLD_PREFETCH` slots of values; `fold` emits
/// one slice's work given its slot and each stream's first value register. Leaves `s22` at `s17`
/// and each `address` past the last slice.
fn fold_prefetched(
    out: &mut Source,
    label: &str,
    streams: &[(&str, &str, &str, &str, u32)],
    fold: &mut dyn FnMut(&mut Source, u32, &[u32]),
) {
    let depth = FOLD_PREFETCH;
    let mut next = FOLD_RING;
    let mut rings = Vec::new();
    for _ in streams {
        rings.push(next);
        next += depth + 1;
    }
    let mut values = Vec::new();
    for &(_, _, _, _, width) in streams {
        values.push(next);
        next += width * depth;
    }
    assert!(
        next <= FOLD_REGISTERS,
        "the fold's ring outgrows its registers"
    );
    let loads_a_slice: u32 = u32::try_from(streams.len()).expect("a few streams");
    out.comment(&format!(
        "{depth} slices at a time while {depth} remain: every load issued, then each slice folded"
    ));
    out.comment("in ascending order once its own loads have landed");
    out.label(&format!("{label}_ahead"));
    out.line(&format!("s_add_u32 s28, s22, {depth}"));
    out.line("s_cmp_gt_u32 s28, s17");
    out.line(&format!("s_cbranch_scc1 {label}"));
    for (stream, &(address, stride, _, _, _)) in streams.iter().enumerate() {
        let ring = rings[stream];
        out.line(&format!("v_mov_b32 v{ring}, {address}"));
        for slot in 0..depth {
            out.line(&format!(
                "v_add_u32 v{}, {stride}, v{}",
                ring + slot + 1,
                ring + slot
            ));
        }
    }
    for slot in 0..depth {
        for (stream, &(_, _, base, load, width)) in streams.iter().enumerate() {
            let target = values[stream] + width * slot;
            let registers = if width == 1 {
                format!("v{target}")
            } else {
                format!("v[{target}:{}]", target + width - 1)
            };
            out.line(&format!(
                "{load} {registers}, v{}, {base}",
                rings[stream] + slot
            ));
        }
    }
    for slot in 0..depth {
        // the loads' own counter: the walk stores nothing, so no wait names the stores
        out.line(&format!(
            "s_wait_loadcnt {:#x}",
            loads_a_slice * (depth - 1 - slot)
        ));
        fold(out, slot, &values);
    }
    for (stream, &(address, _, _, _, _)) in streams.iter().enumerate() {
        out.line(&format!("v_mov_b32 {address}, v{}", rings[stream] + depth));
    }
    out.line("s_mov_b32 s22, s28");
    out.line(&format!("s_branch {label}_ahead"));
    out.comment("the rest one at a time, in the first slot");
    out.label(label);
    out.line("s_cmp_ge_u32 s22, s17");
    out.line(&format!("s_cbranch_scc1 {label}_done"));
    for (stream, &(address, _, base, load, width)) in streams.iter().enumerate() {
        let target = values[stream];
        let registers = if width == 1 {
            format!("v{target}")
        } else {
            format!("v[{target}:{}]", target + width - 1)
        };
        out.line(&format!("{load} {registers}, {address}, {base}"));
    }
    out.line("s_wait_loadcnt 0x0");
    fold(out, 0, &values);
    for &(address, stride, _, _, _) in streams {
        out.line(&format!("v_add_u32 {address}, {stride}, {address}"));
    }
    out.line("s_add_u32 s22, s22, 1");
    out.line(&format!("s_branch {label}"));
    out.label(&format!("{label}_done"));
}

/// Bytes from one key to the next in the shared program's image of a key tile: 256 half-precision
/// elements and sixteen bytes of padding against bank conflicts.
pub const SHARED_KEY_STRIDE: u32 = 528;
/// Where the image's values start: after the sixteen keys.
pub const SHARED_VALUE_REGION: u32 = BLOCK_POSITIONS * SHARED_KEY_STRIDE;
/// Workgroup memory of the shared program: one key tile of one key head, keys then values, half
/// precision (`8,448 + 8,192`).
pub const SHARED_IMAGE_BYTES: u32 = SHARED_VALUE_REGION + HEAD_DIM * BLOCK_POSITIONS * 2;
/// Bytes of one copy unit: sixteen codes, which widen into thirty-two bytes of the image.
const UNIT: u32 = 16;
/// Copy units of a half tile (the keys or the values of sixteen positions of one head).
const UNITS: u32 = HEAD_DIM * BLOCK_POSITIONS / UNIT;
const _: () = assert!(
    SHARED_IMAGE_BYTES <= 64 * 1024,
    "the image fits a workgroup's local memory"
);

/// The query tiles a workgroup of the shared program holds, and the programs written for them.
pub const SHARED_WAVES: [u32; 4] = [3, 4, 5, 6];
/// Where the shared program reads its workgroups a (slice, key head).
pub const SHARED_GROUPS_ARGUMENT: u32 = 0x58;

/// **Widens one copy unit**: four registers of codes at `raw` into eight of half-precision pairs at
/// `wide`, by the instructions [`widen`] uses, in the codes' order.
fn widen_unit(out: &mut Source, raw: u32, wide: u32, temporary: u32) {
    for register in 0..4 {
        for half in 0..2 {
            out.line(&format!(
                "v_cvt_pk_f32_fp8 v[{temporary}:{}], v{}{}",
                temporary + 1,
                raw + register,
                if half == 1 { " op_sel:[1,0]" } else { "" }
            ));
            out.line(&format!(
                "v_cvt_pk_rtz_f16_f32 v{}, v{temporary}, v{}",
                wide + 2 * register + half,
                temporary + 1
            ));
        }
    }
}

/// **The attention of a verify run's query tiles over one shared copy of each key tile** (lever B,
/// TF-P02-104): a workgroup of `waves` waves holds `waves` query tiles of one (slice, key head);
/// every wave copies a share of each key tile's key and value codes from memory once, widens them
/// once into the workgroup's half-precision image ([`SHARED_IMAGE_BYTES`]), and every wave whose
/// tile walks that key tile reads its matrix operands from the image. A wave's arithmetic is
/// [`write`]'s: the same operand values (the image is the widened codes in their own order), the
/// same instructions ([`scores_to_weights`], the rescale, the products, [`store_partial`]) in the
/// same order over the key tiles of its own walk, so a row's bits are its single step's.
///
/// One buffer, two barriers a key tile: the keys of tile `t` are in the image at the first, the
/// values at the second; the next tile's keys are loaded while the scores are formed and its
/// values while the values are summed.
///
/// Arguments: [`write`]'s (`0x00` to `0x54`), then `0x58` the workgroups a (slice, key head): the
/// query tiles over `waves`, rounded up. Grid: `slices · groups · key heads`; a workgroup of
/// `32 · waves` threads.
#[allow(clippy::too_many_lines)]
pub fn write_shared(waves: u32) -> String {
    assert!(
        SHARED_WAVES.contains(&waves),
        "a shared width this program is written for"
    );
    let Registers {
        qf,
        o,
        s,
        kv,
        maxv,
        den,
        qaddr,
        keyidx,
        qidx,
        negbig,
        tmp,
        key_scales,
        value_scales,
    } = REGISTERS;
    let threads = 32 * waves;
    let units = UNITS.div_ceil(threads);
    // the copy's staging (a unit's four registers), its per-unit key offsets, and the copy and
    // read bases; the operand bank is `kv .. kv + 16`, four operands of four registers
    let staging = kv + 16;
    let kglob = staging + 4 * units;
    let vglob = kglob + units;
    let (ks, vs) = (den + 1, den + 2);
    let (kr, vr) = (tmp + 6, tmp + 7);
    assert!(
        vglob < maxv,
        "the copy's registers reach the running maximum"
    );
    assert!(
        kr == 254 && vr == 255,
        "the read bases are the file's last two registers"
    );
    let file = format!("attention_fp8_shared{waves}_gfx1201_v1.s");
    let mut out = Source::new(
        &file,
        &format!(
            "Prototype gfx1201 attention over the FP8 E4M3 cache (TF-P02-104, lever B): a workgroup of {waves} waves holds {waves} query tiles of one key head and slice, copies each key tile's codes from memory once, widens them once into a half-precision image in workgroup memory, and every wave reads its matrix operands from the image; each wave's arithmetic and walk are the one-wave program's."
        ),
    );
    out.comment("s[4:5] partial accumulators, s[6:7] query, s[8:9] keys, s[10:11] values,");
    out.comment("s[40:41] the seat's block-table row, s[12:13] partial maxima and totals,");
    out.comment("s14 the run's first position, s18 the first slice, s16 the run's rows,");
    out.comment("s15 key heads, s34 the query row stride, s35 the cache row, s36 query tiles,");
    out.comment("s37 queries a slice of the partials, s38 the run's first query in the partials,");
    out.comment("s51 the slice's positions as a shift, s96 workgroups a slice and key head");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[40:41], s[0:1], 0x20");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x28");
    out.line("s_load_dword s14, s[0:1], 0x30");
    out.line("s_load_dword s18, s[0:1], 0x34");
    out.line("s_load_dword s16, s[0:1], 0x38");
    out.line("s_load_dword s15, s[0:1], 0x3c");
    out.line("s_load_dword s34, s[0:1], 0x40");
    out.line("s_load_dword s35, s[0:1], 0x44");
    out.line("s_load_dword s36, s[0:1], 0x48");
    out.line("s_load_dword s37, s[0:1], 0x4c");
    out.line("s_load_dword s38, s[0:1], 0x50");
    out.line("s_load_dword s51, s[0:1], 0x54");
    out.line(&format!(
        "s_load_dword s96, s[0:1], {SHARED_GROUPS_ARGUMENT:#x}"
    ));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_mov_b32 s19, ttmp9");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_and_b32 v2, 15, v1");
    out.line("v_lshrrev_b32 v3, 4, v1");
    out.comment("this wave of the workgroup, s97");
    out.line("v_lshrrev_b32 v4, 5, v0");
    out.line("v_readfirstlane_b32 s97, v4");
    out.comment("the identifier: (slice * groups + group) * key heads + key head");
    out.divide("s19", "s15", 5, 6, 4);
    out.line("v_readfirstlane_b32 s20, v5");
    out.line("v_readfirstlane_b32 s31, v6");
    out.divide("s20", "s96", 5, 6, 4);
    out.line("v_readfirstlane_b32 s39, v5");
    out.comment("a dispatch over a run of slices names the first: the slice is absolute, so a record stands at its place");
    out.line("s_add_u32 s39, s39, s18");
    out.line("v_readfirstlane_b32 s30, v6");
    out.comment("this wave's query tile: the group's first plus the wave");
    out.line(&format!("s_mul_i32 s30, s30, {waves}"));
    out.line("s_add_u32 s30, s30, s97");
    out.line(&format!("s_lshl_b32 s21, s30, {}", TILE.ilog2()));
    out.comment("the slice's first position, and the farthest reach of this tile's rows");
    out.line("s_lshl_b32 s26, s39, s51");
    out.line("s_lshl_b32 s52, 1, s51");
    out.line(&format!("s_add_u32 s24, s21, {}", TILE - 1));
    out.divide("s24", &format!("{GROUP}"), 5, 6, 4);
    out.line("v_readfirstlane_b32 s24, v5");
    out.line("s_sub_u32 s17, s16, 1");
    out.line("s_min_u32 s24, s24, s17");
    out.line("s_add_u32 s24, s24, s14");
    out.line("s_add_u32 s24, s24, 1");
    out.line("s_add_u32 s25, s26, s52");
    out.line("s_min_u32 s25, s25, s24");
    out.comment(
        "a wave past the run's last tile reaches nothing: it copies and meets the barriers",
    );
    out.line("s_cmp_lt_u32 s30, s36");
    out.line("s_cselect_b32 s25, s25, s26");
    out.comment("the workgroup's reach: its last real tile's, which every wave computes alike");
    out.line("s_sub_u32 s102, s30, s97");
    out.line(&format!("s_add_u32 s102, s102, {}", waves - 1));
    out.line("s_sub_u32 s103, s36, 1");
    out.line("s_min_u32 s102, s102, s103");
    out.line(&format!("s_lshl_b32 s102, s102, {}", TILE.ilog2()));
    out.line(&format!("s_add_u32 s102, s102, {}", TILE - 1));
    out.divide("s102", &format!("{GROUP}"), 5, 6, 4);
    out.line("v_readfirstlane_b32 s102, v5");
    out.line("s_min_u32 s102, s102, s17");
    out.line("s_add_u32 s102, s102, s14");
    out.line("s_add_u32 s102, s102, 1");
    out.line("s_add_u32 s103, s26, s52");
    out.line("s_min_u32 s99, s103, s102");
    out.comment("the workgroup's reach as a position, for the value image's last tile");
    out.line("s_mov_b32 s105, s99");
    out.comment("a slice no row of the workgroup reaches: every wave leaves before any barrier");
    out.line("s_cmp_ge_u32 s26, s99");
    out.line("s_cbranch_scc0 .Lreached");
    out.line("s_endpgm");
    out.label(".Lreached");
    out.comment("key tiles: this wave's walk ends at s25, the workgroup's at s99, from s27");
    out.line(&format!("s_add_u32 s25, s25, {}", TILE - 1));
    out.line(&format!("s_lshr_b32 s25, s25, {}", TILE.ilog2()));
    out.line(&format!("s_add_u32 s99, s99, {}", TILE - 1));
    out.line(&format!("s_lshr_b32 s99, s99, {}", TILE.ilog2()));
    out.line(&format!("s_lshr_b32 s27, s26, {}", TILE.ilog2()));
    out.comment("whether this wave walks any key tile, and so stores any partial");
    out.line("s_cmp_gt_u32 s25, s27");
    out.line("s_cselect_b32 s98, 1, 0");
    out.comment("this lane's query: its row of the run and its head among the six");
    out.line(&format!("v_add_u32 v{tmp}, s21, v2"));
    out.divide(
        &format!("v{tmp}"),
        &format!("{GROUP}"),
        tmp + 1,
        tmp + 2,
        tmp + 3,
    );
    out.comment("a row past the run's last is held to it, computed and never stored");
    out.line(&format!("v_min_u32 v{}, s17, v{}", tmp + 1, tmp + 1));
    out.line(&format!("v_add_u32 v{qidx}, s14, v{}", tmp + 1));
    out.comment(
        "the query: row times the row stride, plus the head's, plus this lane's half of the",
    );
    out.comment("depth (128 elements: the depth is permuted so a lane's key bytes are contiguous)");
    out.line(&format!("v_mul_lo_u32 v{qaddr}, s34, v{}", tmp + 1));
    out.line(&format!("s_mul_i32 s23, s31, {}", GROUP * HEAD_DIM));
    out.line(&format!("v_add_u32 v{qaddr}, s23, v{qaddr}"));
    out.line(&format!("v_lshlrev_b32 v{}, 8, v{}", tmp + 2, tmp + 2));
    out.line(&format!("v_add_u32 v{qaddr}, v{}, v{qaddr}", tmp + 2));
    out.line(&format!("v_lshlrev_b32 v{tmp}, 7, v3"));
    out.line(&format!("v_add_u32 v{qaddr}, v{tmp}, v{qaddr}"));
    out.line(&format!("v_lshlrev_b32 v{qaddr}, 2, v{qaddr}"));
    out.line(&format!("v_lshlrev_b32 v{keyidx}, 3, v3"));
    out.line(&format!("v_mov_b32 v{negbig}, 0xf149f2ca"));
    out.line("s_mov_b32 s28, 0x76543210");
    out.line("s_mov_b32 s29, 0xfedcba98");
    let scratch = kv;
    for pair in 0..DIM_TILES / 2 {
        for half in 0..2 {
            let dimension = 2 * pair + half;
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{qaddr}, s[6:7] offset:{}",
                scratch + 8 * half,
                scratch + 8 * half + 3,
                32 * dimension
            ));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{qaddr}, s[6:7] offset:{}",
                scratch + 8 * half + 4,
                scratch + 8 * half + 7,
                32 * dimension + 16
            ));
        }
        out.line("s_waitcnt vmcnt(0)");
        for half in 0..2 {
            let dimension = 2 * pair + half;
            for index in 0..8 {
                out.line(&format!(
                    "v_cvt_f16_f32 v{0}, v{0}",
                    scratch + 8 * half + index
                ));
            }
            for index in 0..4 {
                out.line(&format!(
                    "v_pack_b32_f16 v{}, v{}, v{}",
                    qf + 4 * dimension + index,
                    scratch + 8 * half + 2 * index,
                    scratch + 8 * half + 2 * index + 1
                ));
            }
        }
    }
    out.comment("the key head's codes in a block: keys at head * 256, values at head * 4096");
    out.line(&format!("s_mul_i32 s22, s31, {HEAD_DIM}"));
    out.line(&format!(
        "s_mul_i32 s45, s31, {}",
        HEAD_DIM * BLOCK_POSITIONS
    ));
    out.comment(&format!(
        "the copy: thread v0 moves units v0 + {threads} k (k < {units}) of each half tile; a key unit"
    ));
    out.comment("is sixteen codes of one key, a value unit one dimension's sixteen positions");
    out.line(&format!("v_lshrrev_b32 v{tmp}, 4, v0"));
    out.line(&format!("v_and_b32 v{}, 15, v0", tmp + 1));
    out.line(&format!("v_mul_lo_u32 v{kglob}, s35, v{tmp}"));
    out.line(&format!("v_add_u32 v{kglob}, s22, v{kglob}"));
    out.line(&format!("v_lshlrev_b32 v{}, 4, v{}", tmp + 2, tmp + 1));
    out.line(&format!("v_add_u32 v{kglob}, v{}, v{kglob}", tmp + 2));
    out.line(&format!("s_mul_i32 s103, s35, {}", 2 * waves));
    for unit in 1..units {
        out.line(&format!(
            "v_add_u32 v{}, s103, v{}",
            kglob + unit,
            kglob + unit - 1
        ));
    }
    out.line(&format!(
        "v_mul_u32_u24 v{ks}, {SHARED_KEY_STRIDE:#x}, v{tmp}"
    ));
    out.line(&format!("v_lshlrev_b32 v{}, 5, v{}", tmp + 2, tmp + 1));
    out.line(&format!("v_add_u32 v{ks}, v{}, v{ks}", tmp + 2));
    out.line(&format!("v_lshlrev_b32 v{vglob}, 4, v0"));
    out.line(&format!("v_add_u32 v{vglob}, s45, v{vglob}"));
    out.line(&format!("v_lshlrev_b32 v{vs}, 5, v0"));
    out.line(&format!("v_add_u32 v{vs}, {SHARED_VALUE_REGION:#x}, v{vs}"));
    out.comment("the reads: key lane % 16's half of the depth, value dimension lane % 16's half");
    out.comment("of the positions");
    out.line(&format!("v_mul_u32_u24 v{kr}, {SHARED_KEY_STRIDE:#x}, v2"));
    out.line(&format!("v_lshlrev_b32 v{tmp}, 8, v3"));
    out.line(&format!("v_add_u32 v{kr}, v{tmp}, v{kr}"));
    out.line(&format!("v_lshlrev_b32 v{vr}, 5, v2"));
    out.line(&format!("v_lshlrev_b32 v{tmp}, 4, v3"));
    out.line(&format!("v_add_u32 v{vr}, v{tmp}, v{vr}"));
    out.line(&format!("v_add_u32 v{vr}, {SHARED_VALUE_REGION:#x}, v{vr}"));
    let partial = units * threads > UNITS;
    if partial {
        out.comment(&format!(
            "the last unit is copied by the threads below {}",
            UNITS - (units - 1) * threads
        ));
        out.line(&format!(
            "v_cmp_gt_u32_e32 vcc_lo, {}, v0",
            UNITS - (units - 1) * threads
        ));
        out.line("s_mov_b32 s100, vcc_lo");
    }
    out.comment("a block in bytes, 16 * row + row / 4, and this head's scales in it");
    out.line(&format!("s_lshl_b32 s44, s35, {}", BLOCK_POSITIONS.ilog2()));
    out.line("s_lshr_b32 s46, s35, 2");
    out.line("s_add_u32 s44, s44, s46");
    out.line(&format!("s_lshl_b32 s53, s35, {}", BLOCK_POSITIONS.ilog2()));
    out.line(&format!(
        "s_lshl_b32 s46, s31, {}",
        (4 * BLOCK_POSITIONS).ilog2()
    ));
    out.line("s_add_u32 s53, s53, s46");
    out.comment(
        "the lanes of the second half of the wave hold the tile's positions eight to fifteen",
    );
    out.line("s_mov_b32 s50, 0xffff0000");
    out.line(&format!("v_mov_b32 v{maxv}, v{negbig}"));
    out.line(&format!("v_mov_b32 v{den}, 0"));
    for index in 0..8 * DIM_TILES {
        out.line(&format!("v_mov_b32 v{}, 0", o + index));
    }
    let masked = |out: &mut Source, unit: u32, body: &mut dyn FnMut(&mut Source)| {
        let last = partial && unit == units - 1;
        if last {
            out.line("s_mov_b32 exec_lo, s100");
        }
        body(out);
        if last {
            out.line("s_mov_b32 exec_lo, -1");
        }
    };
    // the block at the key tile whose first position is `position`: its offset s101, its keys
    // s[60:61] and values s[62:63]
    let block = |out: &mut Source, position: &str| {
        out.line(&format!(
            "s_lshr_b32 s42, {position}, {}",
            BLOCK_POSITIONS.ilog2()
        ));
        out.line("s_lshl_b32 s42, s42, 2");
        out.line("s_load_dword s101, s[40:41], s42");
        out.line("s_wait_kmcnt 0x0");
        out.line("s_mul_i32 s101, s101, s44");
        out.line("s_add_u32 s60, s8, s101");
        out.line("s_addc_u32 s61, s9, 0");
        out.line("s_add_u32 s62, s10, s101");
        out.line("s_addc_u32 s63, s11, 0");
    };
    // the block's scales of this head, through the scalar cache
    let scales = |out: &mut Source| {
        out.line("s_add_u32 s54, s101, s53");
        out.line("s_add_u32 s56, s8, s54");
        out.line("s_addc_u32 s57, s9, 0");
        out.line("s_add_u32 s58, s10, s54");
        out.line("s_addc_u32 s59, s11, 0");
        out.line(&format!(
            "s_load_dwordx16 s[{key_scales}:{}], s[56:57], 0x0",
            key_scales + 15
        ));
        out.line(&format!(
            "s_load_dwordx16 s[{value_scales}:{}], s[58:59], 0x0",
            value_scales + 15
        ));
    };
    let issue_keys = |out: &mut Source| {
        for unit in 0..units {
            masked(out, unit, &mut |out| {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{}, s[60:61]",
                    staging + 4 * unit,
                    staging + 4 * unit + 3,
                    kglob + unit
                ));
            });
        }
    };
    let issue_values = |out: &mut Source| {
        for unit in 0..units {
            masked(out, unit, &mut |out| {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{vglob}, s[62:63] offset:{}",
                    staging + 4 * unit,
                    staging + 4 * unit + 3,
                    UNIT * threads * unit
                ));
            });
        }
    };
    // widens the staged units into the image at `base`, unit k `step` bytes after unit k - 1; a
    // value unit (one dimension's sixteen positions) of a tile past the workgroup's reach has the
    // positions past it set to zero (`mask_value_unit_past_reach`)
    let store = |out: &mut Source, base: u32, step: u32, values: bool| {
        out.line("s_wait_loadcnt 0x0");
        for unit in 0..units {
            masked(out, unit, &mut |out| {
                widen_unit(out, staging + 4 * unit, kv, tmp);
                if values {
                    mask_value_unit_past_reach(out, kv, "s105", &format!(".Lunitinside{unit}"));
                }
                for part in 0..2 {
                    out.line(&format!(
                        "ds_store_b128 v{base}, v[{}:{}] offset:{}",
                        kv + 4 * part,
                        kv + 4 * part + 3,
                        step * unit + 16 * part
                    ));
                }
            });
        }
    };
    let barrier = |out: &mut Source| {
        out.line("s_wait_dscnt 0x0");
        out.line("s_barrier_signal -1");
        out.line("s_barrier_wait -1");
    };
    // sixteen operands from the image at `base` + `stride` j, through a ring of four in the bank,
    // each followed by its product
    let products =
        |out: &mut Source, base: u32, stride: u32, product: &dyn Fn(u32, u32) -> String| {
            let slot = |operand: u32| kv + 4 * (operand % 4);
            for operand in 0..4 {
                out.line(&format!(
                    "ds_load_b128 v[{}:{}], v{base} offset:{}",
                    slot(operand),
                    slot(operand) + 3,
                    stride * operand
                ));
            }
            for operand in 0..DIM_TILES {
                out.line(&format!(
                    "s_wait_dscnt {:#x}",
                    3.min(DIM_TILES - 1 - operand)
                ));
                out.line(&product(operand, slot(operand)));
                if operand + 4 < DIM_TILES {
                    out.line(&format!(
                        "ds_load_b128 v[{}:{}], v{base} offset:{}",
                        slot(operand),
                        slot(operand) + 3,
                        stride * (operand + 4)
                    ));
                }
            }
        };
    let key_step = 2 * waves * SHARED_KEY_STRIDE;
    let value_step = 2 * UNIT * threads;
    out.comment("the first key tile: its keys into the image, its values on their way");
    block(&mut out, "s26");
    scales(&mut out);
    issue_keys(&mut out);
    store(&mut out, ks, key_step, false);
    issue_values(&mut out);
    out.label(".Lkeytile");
    out.comment("first barrier: this tile's keys are in the image, nobody still reads values");
    barrier(&mut out);
    store(&mut out, vs, value_step, true);
    out.comment("the next tile's keys on their way while the scores are formed");
    out.line("s_add_u32 s102, s27, 1");
    out.line("s_cmp_lt_u32 s102, s99");
    out.line("s_cbranch_scc0 .Lkeysissued");
    out.line(&format!("s_add_u32 s104, s26, {TILE}"));
    block(&mut out, "s104");
    issue_keys(&mut out);
    out.label(".Lkeysissued");
    out.line("s_cmp_lt_u32 s27, s25");
    out.line("s_cbranch_scc0 .Lscored");
    for index in 0..8 {
        out.line(&format!("v_mov_b32 v{}, 0", s + index));
    }
    products(&mut out, kr, 16, &|operand, slot| {
        format!(
            "v_wmma_f32_16x16x16_f16 v[{s}:{}], v[{slot}:{}], v[{}:{}], v[{s}:{}]",
            s + 7,
            slot + 3,
            qf + 4 * operand,
            qf + 4 * operand + 3,
            s + 7
        )
    });
    out.comment("each score times its key's scale, then the head width's");
    out.line("s_wait_kmcnt 0x0");
    scores_to_weights(&mut out, REGISTERS);
    out.label(".Lscored");
    out.comment("second barrier: this tile's values are in the image, nobody still reads keys");
    barrier(&mut out);
    out.comment("the next tile's keys into the image, its values and scales on their way");
    out.line("s_add_u32 s102, s27, 1");
    out.line("s_cmp_lt_u32 s102, s99");
    out.line("s_cbranch_scc0 .Lvaluesissued");
    store(&mut out, ks, key_step, false);
    issue_values(&mut out);
    scales(&mut out);
    out.label(".Lvaluesissued");
    out.line("s_cmp_lt_u32 s27, s25");
    out.line("s_cbranch_scc0 .Lsummed");
    for index in 0..8 * DIM_TILES {
        out.line(&format!("v_mul_f32 v{0}, v{0}, v{1}", o + index, tmp + 3));
    }
    products(&mut out, vr, 32 * TILE, &|operand, slot| {
        format!(
            "v_wmma_f32_16x16x16_f16 v[{0}:{1}], v[{slot}:{2}], v[{s}:{3}], v[{0}:{1}]",
            o + 8 * operand,
            o + 8 * operand + 7,
            slot + 3,
            s + 3
        )
    });
    out.label(".Lsummed");
    out.line(&format!("s_add_u32 s26, s26, {TILE}"));
    out.line("s_add_u32 s27, s27, 1");
    out.line("s_cmp_lt_u32 s27, s99");
    out.line("s_cbranch_scc1 .Lkeytile");
    out.comment("a wave that walked no key tile stores nothing");
    out.line("s_cmp_eq_u32 s98, 0");
    out.line("s_cbranch_scc1 .Ldone");
    store_partial(&mut out, REGISTERS);
    out.finish()
}

/// **The fold of a query's slices**: one workgroup a query, a thread a dimension. The largest
/// maximum over the slices the query's row reaches, then each slice's weight `exp(m - max)` times
/// its total, those weights and the weighted half-precision records ([`half_record`]) summed in
/// slice order, and the answer the sum times the reciprocal of the weights' sum.
///
/// Arguments: `0x00` partial accumulators, `0x08` partial maxima and totals, `0x10` the answer
/// (`f32 [row][heads · 256]`), `0x18` the run's first position, `0x1c` query heads, `0x20` queries
/// a slice of the partials, `0x24` the run's first query in them, `0x28` the slice's positions as
/// a shift.
pub fn write_fold() -> String {
    let mut out = Source::new(
        "attention_fp8_fold_gfx1201_v1.s",
        "Prototype gfx1201 fold of the FP8 cache attention's slices (TF-P02-095 S14): one workgroup a query and a thread a dimension; the half-precision records of the slices its row reaches are weighted by their totals, folded in slice order and normalised.",
    );
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[8:9], s[0:1], 0x10");
    out.line("s_load_dword s10, s[0:1], 0x18");
    out.line("s_load_dword s11, s[0:1], 0x1c");
    out.line("s_load_dword s12, s[0:1], 0x20");
    out.line("s_load_dword s13, s[0:1], 0x24");
    out.line("s_load_dword s25, s[0:1], 0x28");
    out.row_fold_load(FOLD_FOLD_ARGUMENT);
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment(
        "a step of several seats is one dispatch over its row table: the row's attended row,",
    );
    out.comment(
        "first position, first query and slice shift are row zero's plus its entry, and the group",
    );
    out.comment("is the head");
    out.row_fold(
        14,
        &[(FOLD_ATTENDED_SLOT, 8)],
        &[
            (FOLD_POSITION_SLOT, 10),
            (FOLD_QUERIES_SLOT, 13),
            (FOLD_SHIFT_SLOT, 25),
        ],
    );
    out.comment("the query: its row of the run and its head");
    out.divide("s14", "s11", 5, 6, 4);
    out.line("v_readfirstlane_b32 s15, v5");
    out.line("v_readfirstlane_b32 s16, v6");
    out.comment("the slices its row reaches: (first + row + slice) >> shift");
    out.line("s_lshl_b32 s26, 1, s25");
    out.line("s_add_u32 s17, s10, s15");
    out.line("s_add_u32 s17, s17, s26");
    out.line("s_lshr_b32 s17, s17, s25");
    out.comment("the query's place in the partials, and the stride from one slice to the next");
    out.line("s_add_u32 s18, s13, s14");
    out.line("s_lshl_b32 s19, s12, 3");
    out.line(&format!("s_lshl_b32 s20, s12, {}", RECORD_BYTES.ilog2()));
    out.comment("the largest maximum, in slice order");
    out.line("s_lshl_b32 s21, s18, 3");
    out.line("v_mov_b32 v1, s21");
    out.line("v_mov_b32 v2, 0xff800000");
    out.line("s_mov_b32 s22, 0");
    fold_prefetched(
        &mut out,
        ".Lmax",
        &[("v1", "s19", "s[6:7]", "global_load_dword", 1)],
        &mut |out, slot, values| {
            out.line(&format!("v_max_f32 v2, v2, v{}", values[0] + slot));
        },
    );
    out.comment("each slice's weight times its total, and its record, summed in slice order");
    out.line("v_mov_b32 v1, s21");
    out.line(&format!("s_lshl_b32 s23, s18, {}", RECORD_BYTES.ilog2()));
    out.line("v_lshlrev_b32 v4, 1, v0");
    out.line("v_add_u32 v4, s23, v4");
    out.line("v_mov_b32 v5, 0");
    out.line("v_mov_b32 v6, 0");
    out.line("s_mov_b32 s22, 0");
    fold_prefetched(
        &mut out,
        ".Lfold",
        &[
            ("v1", "s19", "s[6:7]", "global_load_dwordx2", 2),
            ("v4", "s20", "s[4:5]", "global_load_u16", 1),
        ],
        &mut |out, slot, values| {
            let (maximum, total) = (values[0] + 2 * slot, values[0] + 2 * slot + 1);
            let record = values[1] + slot;
            out.line(&format!("v_sub_f32 v11, v{maximum}, v2"));
            out.line("v_mul_f32 v11, 0x3fb8aa3b, v11");
            out.line("v_exp_f32 v11, v11");
            out.line("s_nop 1");
            out.line(&format!("v_mul_f32 v11, v11, v{total}"));
            out.line(&format!("v_cvt_f32_f16 v{record}, v{record}"));
            out.line("v_add_f32 v5, v5, v11");
            out.line(&format!("v_fmac_f32 v6, v11, v{record}"));
        },
    );
    out.line("v_rcp_f32 v5, v5");
    out.line("s_nop 1");
    out.line("v_mul_f32 v6, v6, v5");
    out.comment("the answer: row times the row of heads, plus the head, plus the dimension");
    out.line("s_mul_i32 s24, s15, s11");
    out.line("s_add_u32 s24, s24, s16");
    out.line("s_lshl_b32 s24, s24, 10");
    out.line("v_lshlrev_b32 v7, 2, v0");
    out.line("v_add_u32 v7, s24, v7");
    out.line("global_store_dword v7, v6, s[8:9]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A block is its codes and then sixty-four bytes of scales a key head.
    #[test]
    fn the_blocks_are_the_rows_the_catalogue_counts() {
        assert_eq!(block_bytes(512), 8_320);
        assert_eq!(block_bytes(1_024), 16_640);
        // the scales of a block are sixty-four bytes a head, after its codes
        assert_eq!(block_bytes(512) - BLOCK_POSITIONS * 512, 2 * 64);
    }
    /// **The shared program's arithmetic is the one-wave program's** (lever B): the scores' sixteen
    /// products take the same query operands in the same order, steps 2 to 9 and the rescale are
    /// the same text, the value products accumulate the same registers in the same order with the
    /// same weights, and the partial is stored by the same text; only the operands' source differs
    /// (the image in workgroup memory, read at sixteen bytes a key and 512 a value tile). Two
    /// barriers a key tile, and every image address the copy and the reads reach lies inside
    /// [`SHARED_IMAGE_BYTES`].
    ///
    /// **Mutation.** Read a key operand at another depth, sum the value tiles in another order,
    /// drop a barrier or let a copy unit overrun the image: this fails.
    #[test]
    fn the_shared_program_computes_what_the_one_wave_program_computes() {
        let alone = write();
        let code = |text: &str| -> Vec<String> {
            text.lines()
                .map(str::trim)
                .filter(|line| !line.is_empty() && !line.starts_with("//"))
                .map(str::to_owned)
                .collect()
        };
        // the scores' products write v[200:207], the value products the accumulator
        let products = |lines: &[String], scores: bool| -> Vec<String> {
            lines
                .iter()
                .filter(|line| line.starts_with("v_wmma_f32_16x16x16_f16 "))
                .filter(|line| line.starts_with("v_wmma_f32_16x16x16_f16 v[200:207]") == scores)
                .map(|line| {
                    let fields: Vec<&str> = line.split(", ").collect();
                    // destination, query or weight operand, accumulator: the operand bank aside
                    format!("{} {} {}", fields[0], fields[2], fields[3])
                })
                .collect()
        };
        let block = |lines: &[String], first: &str, last: &str| -> Vec<String> {
            let start = lines
                .iter()
                .position(|line| line == first)
                .expect("its start");
            let end = lines[start..]
                .iter()
                .position(|line| line == last)
                .expect("its end");
            lines[start..=start + end].to_vec()
        };
        let one = code(&alone);
        for waves in SHARED_WAVES {
            let shared = code(&write_shared(waves));
            assert_eq!(
                products(&one, true),
                products(&shared, true),
                "{waves} waves: the scores' products"
            );
            assert_eq!(
                products(&one, false),
                products(&shared, false),
                "{waves} waves: the value products"
            );
            for (first, last) in [
                ("v_mov_b32 v248, s64", "v_pack_b32_f16 v203, v214, v215"),
                ("v_mul_f32 v72, v72, v251", "v_mul_f32 v199, v199, v251"),
                ("v_add_u32 v248, s21, v2", "s_endpgm"),
            ] {
                let tail_of = |lines: &[String]| -> Vec<String> {
                    let starts: Vec<usize> = lines
                        .iter()
                        .enumerate()
                        .filter(|(_, line)| *line == first)
                        .map(|(at, _)| at)
                        .collect();
                    block(&lines[*starts.last().expect("a start")..], first, last)
                };
                assert_eq!(tail_of(&one), tail_of(&shared), "{waves} waves: {first}");
            }
            let barriers = shared
                .iter()
                .filter(|line| *line == "s_barrier_signal -1")
                .count();
            assert_eq!(barriers, 2, "{waves} waves: two barriers a key tile");
            let threads = 32 * waves;
            let units = UNITS.div_ceil(threads);
            assert!(
                units * threads >= UNITS,
                "{waves} waves: the copy covers a half tile"
            );
            // the last key unit (key 15, part 15) ends inside the key region, the last value unit
            // (dimension 255) at the image's end; a unit past the half tile is masked off
            let last_key = (UNITS - 1) / 16 * SHARED_KEY_STRIDE + 32 * ((UNITS - 1) % 16) + 32;
            assert!(last_key <= SHARED_VALUE_REGION);
            assert_eq!(SHARED_VALUE_REGION + 32 * UNITS, SHARED_IMAGE_BYTES);
            if units * threads > UNITS {
                let below = UNITS - (units - 1) * threads;
                assert!(
                    shared.contains(&format!("v_cmp_gt_u32_e32 vcc_lo, {below}, v0")),
                    "{waves} waves: the last unit is masked to the threads below {below}"
                );
            }
        }
    }

    /// **The fold folds every slice in ascending order with the instructions of the one-at-a-time
    /// walk**, `FOLD_PREFETCH` at a time: each walk's batch issues its loads in slot order from
    /// ascending ring addresses, then waits for one slot's loads at a time (the wait counts fall to
    /// zero) and folds that slot, slot after slot; a slot's work is the tail's with its registers.
    ///
    /// **Mutation.** Fold the slots in another order, wait one slot short, or let two slots share a
    /// value register: this fails.
    #[test]
    fn the_fold_prefetch_keeps_the_slice_order() {
        let text = write_fold();
        let lines: Vec<&str> = text
            .lines()
            .map(str::trim)
            .filter(|line| !line.starts_with("//"))
            .collect();
        let depth = FOLD_PREFETCH as usize;
        for (label, loads, work) in [(".Lmax", 1usize, 1usize), (".Lfold", 2, 8)] {
            let ahead = lines
                .iter()
                .position(|line| *line == format!("{label}_ahead:"))
                .expect("the batch");
            let tail = lines
                .iter()
                .position(|line| *line == format!("{label}:"))
                .expect("the tail");
            let batch = &lines[ahead..tail];
            let issued: Vec<&&str> = batch
                .iter()
                .filter(|line| line.starts_with("global_load"))
                .collect();
            assert_eq!(issued.len(), loads * depth, "{label}: one batch's loads");
            let first_wait = batch
                .iter()
                .position(|line| line.starts_with("s_wait_loadcnt"))
                .expect("a wait");
            assert!(
                batch[..first_wait]
                    .iter()
                    .filter(|line| line.starts_with("global_load"))
                    .count()
                    == loads * depth,
                "{label}: every load is issued before the first wait"
            );
            let mut previous: Option<Vec<u32>> = None;
            for slot in 0..depth {
                let wait = batch
                    .iter()
                    .enumerate()
                    .filter(|(_, line)| line.starts_with("s_wait_loadcnt"))
                    .nth(slot)
                    .map(|(at, _)| at)
                    .expect("a wait a slot");
                assert_eq!(
                    batch[wait],
                    format!("s_wait_loadcnt {:#x}", loads * (depth - 1 - slot)),
                    "{label}: slot {slot} waits for its own loads"
                );
                let body = &batch[wait + 1..wait + 1 + work];
                let registers: Vec<u32> = body
                    .iter()
                    .flat_map(|line| {
                        line.split(|c: char| !c.is_ascii_alphanumeric())
                            .filter_map(|word| word.strip_prefix('v')?.parse::<u32>().ok())
                            .filter(|register| *register >= FOLD_RING)
                            .collect::<Vec<_>>()
                    })
                    .collect();
                assert!(
                    !registers.is_empty(),
                    "{label}: slot {slot} reads its values"
                );
                if let Some(previous) = &previous {
                    assert!(
                        registers
                            .iter()
                            .zip(previous)
                            .all(|(now, before)| now > before),
                        "{label}: slot {slot} reads the registers after slot {}'s",
                        slot - 1
                    );
                }
                previous = Some(registers);
            }
            let tail_body: Vec<String> = lines[tail..]
                .iter()
                .skip_while(|line| !line.starts_with("s_wait_loadcnt"))
                .skip(1)
                .take(work)
                .map(|line| {
                    line.split(", ")
                        .map(|word| {
                            if word
                                .strip_prefix('v')
                                .and_then(|n| n.parse::<u32>().ok())
                                .is_some_and(|n| n >= FOLD_RING)
                            {
                                "ring"
                            } else {
                                word
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .collect();
            let first_wait_body: Vec<String> = batch[first_wait + 1..first_wait + 1 + work]
                .iter()
                .map(|line| {
                    line.split(", ")
                        .map(|word| {
                            if word
                                .strip_prefix('v')
                                .and_then(|n| n.parse::<u32>().ok())
                                .is_some_and(|n| n >= FOLD_RING)
                            {
                                "ring"
                            } else {
                                word
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(", ")
                })
                .collect();
            assert_eq!(
                tail_body, first_wait_body,
                "{label}: a batch's slot is the tail's slice"
            );
        }
    }

    fn put(memory: &mut [u8], at: usize, bytes: &[u8]) {
        memory[at..at + bytes.len()].copy_from_slice(bytes);
    }

    fn word(memory: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(memory[at..at + 4].try_into().expect("a word"))
    }

    /// A value from `seed` and `index`, spread over a few binades either side of one.
    fn spread(seed: u64, index: usize) -> f32 {
        let mut value = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(index as u64)
            .wrapping_mul(1_442_695_040_888_963_407);
        value ^= value >> 29;
        let unit = (value % 1_000_003) as f32 / 1_000_003.0 - 0.5;
        unit * 2f32.powi((value >> 40) as i32 % 9 - 4)
    }

    /// The record element [`half_record`] leaves for `sum` over a slice whose total is `total`, as
    /// the interpreter's arithmetic answers it: the reciprocal rounded once, times `2^-12`, the
    /// product, the clamp, half precision to nearest even.
    fn record_of(sum: f32, total: f32) -> u16 {
        let inverse = (1.0 / f64::from(total)) as f32 * 2f32.powi(-WEIGHT_SHIFT);
        let average = (sum * inverse).clamp(-RECORD_HALF_MAX, RECORD_HALF_MAX);
        crate::kernels::lane::f64_to_f16(f64::from(average))
    }

    /// **A slice's record is its accumulator over its total in half precision, saturated, never
    /// infinite** (lever H), run on the CPU through the wave interpreter: [`half_record`] over a
    /// wave's eight sums a lane, for totals of one to 2,048 positions, sums whose average lands in
    /// half precision's normal and subnormal ranges, exactly at `65,504`, just past it (where
    /// rounding to nearest would give infinity) and far past it either way; each packed half is the
    /// lane's sum in dimension order.
    ///
    /// **Mutation.** Drop the clamp (the past-the-top sums round to infinity), pack the pairs the
    /// other way round, or scale by the total instead of its reciprocal: this fails.
    #[test]
    fn a_record_is_its_average_in_half_precision_saturated() {
        let (sums_at, totals_at, records_at) = (1_024usize, 4_096usize, 8_192usize);
        let shift = 2f32.powi(WEIGHT_SHIFT);
        let mut memory = vec![0u8; 16_384];
        put(&mut memory, 0, &(sums_at as u64).to_le_bytes());
        put(&mut memory, 8, &(totals_at as u64).to_le_bytes());
        put(&mut memory, 16, &(records_at as u64).to_le_bytes());
        let mut sums = Vec::new();
        let mut totals = Vec::new();
        for lane in 0..32usize {
            let total = [1.0f32, 3.0, 301.0, 512.0, 2_048.0, 7.25][lane % 6];
            totals.push(total);
            put(&mut memory, totals_at + 4 * lane, &total.to_le_bytes());
            for element in 0..8usize {
                let average = match (lane, element) {
                    (0, 0) => RECORD_HALF_MAX,
                    (0, 1) => -RECORD_HALF_MAX,
                    (0, 2) => 65_520.0,
                    (0, 3) => -65_519.0,
                    (0, 4) => 1.0e9,
                    (0, 5) => -3.0e30,
                    (0, 6) => 3.0e-6,
                    (0, 7) => -2.0e-8,
                    _ => spread(lane as u64, element) * 100.0,
                };
                let sum = average * total * shift;
                sums.push(sum);
                put(
                    &mut memory,
                    sums_at + 4 * (8 * lane + element),
                    &sum.to_le_bytes(),
                );
            }
        }
        let mut out = Source::new("record.s", "the record of a slice, alone");
        out.line("s_load_dwordx4 s[2:5], s[0:1], 0x0");
        out.line("s_load_dwordx2 s[6:7], s[0:1], 0x10");
        out.line("s_waitcnt lgkmcnt(0)");
        out.line("v_lshlrev_b32 v1, 5, v0");
        out.line("global_load_dwordx4 v[16:19], v1, s[2:3]");
        out.line("global_load_dwordx4 v[20:23], v1, s[2:3] offset:16");
        out.line("v_lshlrev_b32 v2, 2, v0");
        out.line("global_load_dword v24, v2, s[4:5]");
        out.line("s_waitcnt vmcnt(0)");
        out.line("v_rcp_f32 v25, v24");
        out.line(&format!(
            "v_mul_f32 v25, {}, v25",
            hex(2.0f32.powi(-WEIGHT_SHIFT))
        ));
        half_record(&mut out, 16, 25);
        out.line("v_lshlrev_b32 v3, 4, v0");
        out.line("global_store_dwordx4 v3, v[16:19], s[6:7]");
        out.line("s_endpgm");
        let mut grid = super::super::wave::Grid::new(memory);
        grid.dispatch(&out.finish(), 32, 1, 0);
        for lane in 0..32usize {
            for element in 0..8usize {
                let packed = word(&grid.memory, records_at + 16 * lane + 4 * (element / 2));
                let half = (if element % 2 == 0 {
                    packed & 0xffff
                } else {
                    packed >> 16
                }) as u16;
                let expected = record_of(sums[8 * lane + element], totals[lane]);
                assert_eq!(
                    half, expected,
                    "lane {lane} element {element}: {half:#06x}, expected {expected:#06x}"
                );
                assert_ne!(
                    half & 0x7c00,
                    0x7c00,
                    "lane {lane} element {element} is not finite"
                );
            }
        }
        // the top and past it saturate; the tiny ones are half-precision subnormals, kept
        let lane_zero: Vec<u16> = (0..8)
            .map(|element| {
                let packed = word(&grid.memory, records_at + 4 * (element / 2));
                (if element % 2 == 0 {
                    packed & 0xffff
                } else {
                    packed >> 16
                }) as u16
            })
            .collect();
        assert_eq!(
            &lane_zero[..6],
            &[0x7bff, 0xfbff, 0x7bff, 0xfbff, 0x7bff, 0xfbff]
        );
        assert!(
            lane_zero[6] & 0x7c00 == 0 && lane_zero[6] != 0,
            "{:#06x}",
            lane_zero[6]
        );
    }

    /// **The fold weights each slice's record by `exp(m - max)` times its total, in slice order**
    /// (lever H), run on the CPU through the wave interpreter: [`write_fold`] whole over three rows of
    /// twelve heads whose rows reach 18 and 19 slices of 512 (two batches of [`FOLD_PREFETCH`] and the
    /// rest one at a time) and one row of one slice, against the same arithmetic written out on the
    /// host in that order. The records hold saturated, subnormal and signed values; every answer is
    /// finite.
    ///
    /// **Mutation.** Weight a record without its total, sum the slices in another order, read a
    /// record at the single-precision stride, or keep the `2^-12` the record already took back: an
    /// answer differs.
    #[test]
    fn the_fold_weights_each_record_by_its_total_in_slice_order() {
        const HEADS: usize = 12;
        let (records_at, maxima_at, answers_at) = (1usize << 16, 1usize << 24, 3usize << 23);
        let log2e = f32::from_bits(0x3fb8_aa3b);
        for (first, rows) in [(512 * 18 - 2, 3usize), (40, 1)] {
            let queries = rows * HEADS;
            let reach = |row: usize| (first + row + 1).div_ceil(512);
            let slices = reach(rows - 1);
            let mut memory = vec![0u8; answers_at + queries * 1_024];
            for (at, value) in [
                (0usize, records_at as u64),
                (8, maxima_at as u64),
                (16, answers_at as u64),
            ] {
                put(&mut memory, at, &value.to_le_bytes());
            }
            for (at, value) in [
                (0x18usize, first as u32),
                (0x1c, HEADS as u32),
                (0x20, queries as u32),
                (0x24, 0),
                (0x28, 9),
            ] {
                put(&mut memory, at, &value.to_le_bytes());
            }
            let record = |slice: usize, query: usize, dimension: usize| -> u16 {
                match (slice + query + dimension) % 97 {
                    0 => 0x7bff,
                    1 => 0xfbff,
                    2 => 0x0003,
                    3 => 0x8201,
                    _ => crate::kernels::lane::f64_to_f16(f64::from(spread(
                        (slice * 131 + query) as u64,
                        dimension,
                    ))),
                }
            };
            let maximum = |slice: usize, query: usize| spread(7 + query as u64, slice) * 40.0;
            let total =
                |slice: usize, query: usize| 1.0 + (spread(11 + slice as u64, query) + 0.5) * 511.0;
            for slice in 0..slices {
                for query in 0..queries {
                    let unit = slice * queries + query;
                    put(
                        &mut memory,
                        maxima_at + 8 * unit,
                        &maximum(slice, query).to_le_bytes(),
                    );
                    put(
                        &mut memory,
                        maxima_at + 8 * unit + 4,
                        &total(slice, query).to_le_bytes(),
                    );
                    for dimension in 0..256 {
                        put(
                            &mut memory,
                            records_at + unit * RECORD_BYTES as usize + 2 * dimension,
                            &record(slice, query, dimension).to_le_bytes(),
                        );
                    }
                }
            }
            let mut grid = super::super::wave::Grid::new(memory);
            grid.dispatch(&write_fold(), 256, queries as u32, 0);
            for query in 0..queries {
                let row = query / HEADS;
                let reached = reach(row);
                let mut most = f32::NEG_INFINITY;
                for slice in 0..reached {
                    most = most.max(maximum(slice, query));
                }
                for dimension in 0..256 {
                    let (mut weights, mut sum) = (0.0f32, 0.0f32);
                    for slice in 0..reached {
                        let exponent = log2e * (maximum(slice, query) - most);
                        let weight = (f64::from(exponent).exp2() as f32) * total(slice, query);
                        let value =
                            crate::kernels::lane::f16_to_f32(record(slice, query, dimension));
                        weights += weight;
                        sum = weight.mul_add(value, sum);
                    }
                    let expected = sum * ((1.0 / f64::from(weights)) as f32);
                    let got = f32::from_bits(word(
                        &grid.memory,
                        answers_at + 4 * (query * 256 + dimension),
                    ));
                    assert!(
                        got.is_finite(),
                        "first {first} query {query} dimension {dimension}"
                    );
                    assert_eq!(
                        got.to_bits(),
                        expected.to_bits(),
                        "first {first} query {query} dimension {dimension}: {got}, expected {expected}"
                    );
                }
            }
        }
    }

    /// **A batched step's fold cuts each row by its own slice shift** (lever G), run on the CPU
    /// through the wave interpreter: [`write_fold`] whole over a row table of two seats, row zero at
    /// 900 positions in slices of 512 (two) and row one at 3,000 in slices of 1,024 (three: its
    /// table entry's [`FOLD_SHIFT_SLOT`] delta of one), each against the arithmetic written out on
    /// the host with its own slices.
    ///
    /// **Mutation.** Fold slot 12 into another register, or read row one's slices at row zero's
    /// shift: an answer differs.
    #[test]
    fn the_folded_fold_cuts_each_row_by_its_own_shift() {
        const HEADS: usize = 12;
        let (records_at, maxima_at, answers_at, table_at) =
            (1usize << 16, 1usize << 20, 1usize << 21, 1usize << 12);
        let log2e = f32::from_bits(0x3fb8_aa3b);
        let rows: [(usize, u32); 2] = [(900, 9), (3_000, 10)];
        let queries = rows.len() * HEADS;
        let mut memory = vec![0u8; answers_at + queries * 1_024];
        for (at, value) in [
            (0usize, records_at as u64),
            (8, maxima_at as u64),
            (16, answers_at as u64),
            // the row table: its address, the row shift (two rows: one bit) and the rows
            (0x30, table_at as u64),
            (0x38, 1 | (2 << 32)),
        ] {
            put(&mut memory, at, &value.to_le_bytes());
        }
        for (at, value) in [
            (0x18usize, rows[0].0 as u32),
            (0x1c, HEADS as u32),
            (0x20, queries as u32),
            (0x24, 0),
            (0x28, rows[0].1),
        ] {
            put(&mut memory, at, &value.to_le_bytes());
        }
        // row one's entry: its attended row, its position, its first query and its shift, each
        // against row zero's
        let entry = table_at + 128;
        for (slot, value) in [
            (FOLD_ATTENDED_SLOT, (HEADS * 1_024) as u64),
            (FOLD_POSITION_SLOT, (rows[1].0 - rows[0].0) as u64),
            (FOLD_QUERIES_SLOT, HEADS as u64),
            (FOLD_SHIFT_SLOT, u64::from(rows[1].1 - rows[0].1)),
        ] {
            put(&mut memory, entry + 8 * slot as usize, &value.to_le_bytes());
        }
        let reach = |row: usize| (rows[row].0 + 1).div_ceil(1 << rows[row].1);
        assert_eq!((reach(0), reach(1)), (2, 3));
        let record = |slice: usize, query: usize, dimension: usize| -> u16 {
            crate::kernels::lane::f64_to_f16(f64::from(spread(
                (slice * 131 + query) as u64,
                dimension,
            )))
        };
        let maximum = |slice: usize, query: usize| spread(7 + query as u64, slice) * 40.0;
        let total =
            |slice: usize, query: usize| 1.0 + (spread(11 + slice as u64, query) + 0.5) * 511.0;
        for slice in 0..3 {
            for query in 0..queries {
                let unit = slice * queries + query;
                put(
                    &mut memory,
                    maxima_at + 8 * unit,
                    &maximum(slice, query).to_le_bytes(),
                );
                put(
                    &mut memory,
                    maxima_at + 8 * unit + 4,
                    &total(slice, query).to_le_bytes(),
                );
                for dimension in 0..256 {
                    put(
                        &mut memory,
                        records_at + unit * RECORD_BYTES as usize + 2 * dimension,
                        &record(slice, query, dimension).to_le_bytes(),
                    );
                }
            }
        }
        let mut grid = super::super::wave::Grid::new(memory);
        grid.dispatch(&write_fold(), 256, (HEADS << 1) as u32, 0);
        for query in 0..queries {
            let reached = reach(query / HEADS);
            let mut most = f32::NEG_INFINITY;
            for slice in 0..reached {
                most = most.max(maximum(slice, query));
            }
            for dimension in 0..256 {
                let (mut weights, mut sum) = (0.0f32, 0.0f32);
                for slice in 0..reached {
                    let exponent = log2e * (maximum(slice, query) - most);
                    let weight = (f64::from(exponent).exp2() as f32) * total(slice, query);
                    weights += weight;
                    sum = weight.mul_add(
                        crate::kernels::lane::f16_to_f32(record(slice, query, dimension)),
                        sum,
                    );
                }
                let expected = sum * ((1.0 / f64::from(weights)) as f32);
                let got = f32::from_bits(word(
                    &grid.memory,
                    answers_at + 4 * (query * 256 + dimension),
                ));
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "query {query} dimension {dimension}: {got}, expected {expected}"
                );
            }
        }
    }
}
