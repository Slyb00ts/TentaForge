// =============================================================================
// File: gemma4.rs
// Description: Gemma 4's own programs on gfx1201 (ADR-0016 amendment of 2026-12-02, slice 5): the root-mean-square norm, the GELU-tanh gate (each with the rotary or the half-precision tile they fuse), the gathers and the scaled sum; the norm also writes an owning layer's keys and values into the paged pool; its products are the dense engine's (`gemm_q4`'s Q4_0 format, `gemm_q6`, `gemm_bf16`'s F16 encoding).
// Example: kernel-forge gemma4-norm backends/amd/asm/gemma4_norm_gfx1201_v1.s
// =============================================================================

//! Every program keeps single-precision denormals and fuses nothing its definition does not.

use super::sampling::divide_f32;
use crate::asm::Source;

/// The pattern of a binary32 NaN the gather answers for a non-finite row (the CPU's `f32::NAN`).
const QUIET_NAN: u32 = 0x7fc0_0000;

/// The bytes of one block of the norm's arguments; a chained block follows the one before at this distance.
pub const NORM_BLOCK_BYTES: u32 = 128;
/// Threads of the norm's workgroup: one segment a workgroup.
pub const NORM_THREADS: u32 = 256;
/// The widest segment the norm takes: fifteen values a lane (Gemma 4 12B's width of 3,840; E4B's is 2,560, E2B's
/// 1,536). A narrower segment skips the lane's values past its own, so its sums and its order are a narrower
/// program's.
pub const NORM_WIDEST: u32 = 3840;
/// The widest segment the wide norm takes: twenty-one values a lane (Gemma 4 31B's width of 5,376). Its own program,
/// so the narrower models keep the norm's eleven granules.
pub const NORM_WIDE_WIDEST: u32 = 5376;

/// **Where a norm program holds a lane's values**: the widest segment it takes, the first register of the lane's values
/// and the first of the output's values the add reads (the weights are at `v52` in both).
#[derive(Clone, Copy)]
struct NormLayout {
    widest: u32,
    values: u32,
    adds: u32,
    /// The first register of the second norm's weights, fetched with the first norm's loads, or `None` where the
    /// second norm fetches them into the first's registers once the first is stored.
    seconds: Option<u32>,
    /// The first register of a folded norm's received partial ([`NORM_FOLD_FLAG`]), one a lane's value, then one
    /// scratch register.
    fold: u32,
    /// **Whether the second norm reads its own ε** (Muse Glimmer's: the post-norms' 1e-8 before the pre-norms' 1e-5):
    /// the word at [`NORM_SECOND_EPSILON`], where the first norm reads `0x28`'s.
    second_epsilon: bool,
}

impl NormLayout {
    /// The values a lane holds at the widest segment.
    const fn lanes(self) -> u32 {
        self.widest / NORM_THREADS
    }
}

/// The norm's: `v[8:22]` the values, `v[52:66]` the weights, `v[67:81]` the added output; eleven granules.
const NORM_NARROW: NormLayout = NormLayout {
    widest: NORM_WIDEST,
    values: 8,
    adds: 67,
    seconds: None,
    fold: 30,
    second_epsilon: false,
};

/// The wide norm's: `v[82:102]` the values (above every register another stage takes), `v[52:72]` the weights (the pool's
/// conversions reach `v60` once the weights are read), `v[103:123]` the added output, `v[124:144]` the second norm's
/// weights (fetched with the first norm's loads, so the second waits on no memory); nineteen granules.
const NORM_WIDE: NormLayout = NormLayout {
    widest: NORM_WIDE_WIDEST,
    values: 82,
    adds: 103,
    seconds: Some(124),
    fold: 30,
    second_epsilon: false,
};

/// The widest segment Muse Glimmer's norm takes: twenty-six values a lane (Muse Glimmer 1.5 30B's hidden row of 6,656).
pub const NORM_MUSE_WIDEST: u32 = 6656;
/// **Where Muse Glimmer's norm reads its second norm's ε** (the bits of an `f32`): the last word of the block.
pub const NORM_SECOND_EPSILON: u32 = 0x7c;

/// **Muse Glimmer's norm**: `v[82:107]` the values, `v[52:77]` the weights, `v[108:133]` the added output, `v[134:159]`
/// the second norm's weights (fetched with the first's loads), `v[160:185]` a folded norm's received partial and `v186`
/// its scratch; the second norm reads its own ε.
const NORM_MUSE: NormLayout = NormLayout {
    widest: NORM_MUSE_WIDEST,
    values: 82,
    adds: 108,
    seconds: Some(134),
    fold: 160,
    second_epsilon: true,
};
/// Threads of the GELU gate's workgroup: one value a lane.
pub const GELU_THREADS: u32 = 256;

fn barrier(out: &mut Source) {
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
}

/// **The root-mean-square norm of segments** (Gemma 4's four sandwich norms, its query, key and value head norms,
/// the per-layer input norm and the final norm), in the card's own reduction order: lane `l` of the workgroup squares
/// and adds its values `l, l + 256, …` in ascending order, each wave adds its lanes by the xor butterfly of
/// `ds_swizzle`, and every lane adds the eight waves' sums as `((0+1)+(2+3))+((4+5)+(6+7))`; then
/// `r = 1 / sqrt(sum / W + ε)` (the division IEEE's, the root `v_sqrt_f32`'s) and each value `(x · r) · w` (`x · r`
/// where no weight is given). Under the add flag the result is added into the output (`h += norm(x) · w`); where a
/// scale is given the output is then multiplied by it (`layer_output_scale`). Kernel arguments: the output (`0x00`),
/// the input (`0x08`), the weight of `W` values or 0 (`0x10`), the scale's address or 0 (`0x18`), the segments
/// (`0x20`), `W` (`0x24`, a multiple of 256 up to 3,840; [`norm_wide`]'s to 5,376), ε's bits (`0x28`), the flags (`0x2c`, bit 0 add, bit 1
/// a second norm), `W` as binary32 (`0x30`), the half-precision tile's address or 0 (`0x38`), and the second norm's
/// weight or 0 (`0x40`) and output (`0x48`), and the rotary's (bit 2; never with a tile or a second norm): the
/// resident angle table (`0x50`, a row a position), `log2` of the segments a row (`0x58`) and the row table
/// (`0x60`, sixteen bytes a row, the row's position at byte 8).
///
/// **Where the pool flag is set** (bit 3; never with a tile or a second norm), each stored segment is also written into
/// the paged pool, rounded by `v_cvt_f16_f32` (to nearest, ties to even): an owning layer's keys and values.
/// Segment `t` is head `t & (2^s − 1)` of row `t >> s` (`s` at `0x58`, the row table at `0x60` as the rotary reads them), the row's seat's position `p` in
/// block `table[p / 16]` of its seat's own table row, pool row `16 · block + p % 16`, the head's `W` elements at the
/// place's element offset plus `head · W`; the pool's address (`0x68`), the pool row's bytes (`0x70`) and the place's
/// element offset (`0x74`). **The program trusts the row table** as the attention does: the engine promises every
/// row's position within its seat's mapped blocks before the dispatch.
///
/// **Where the input's segments a row are given** (`0x78`, non-zero only beside a rotary or a pool, whose `s` it
/// reads), segment `t` reads segment `(t >> s) · n + (t & (2^s − 1))` of the input, and is stored as segment `t`: one
/// head kind of rows that carry several (a layer's query, key and value heads of one product), read where they lie.
///
/// **Where a second norm is asked**, the stored segment `h` is normed again in the same workgroup, `h` held in the
/// lane's registers in the order the first norm loaded `x`: the squares and sums of a norm that read `h` from
/// memory, bit for bit (the sandwich's `h += norm(o) · w_post`, then `x' = norm(h) · w_ffn`); it is neither added nor
/// scaled.
///
/// **Where flag bit 4 is set, another block of arguments follows** [`NORM_BLOCK_BYTES`] past this one: the
/// dispatch's workgroups past this block's segments are the next block's, segment `t - segments` of it, block after
/// block, so the head norms of one layer's query, key and value (each its own block: its weight, its rotary or its pool)
/// run as one dispatch, each workgroup the program a dispatch of its block alone would run, bit for bit. A workgroup
/// past the last block's segments ends.
///
/// **Where a tile is given, the norm also writes the products' activation** (the dense engine's `norm_stage`): each
/// value it stores last, rounded by `v_cvt_f16_f32` as `PrefillHalf` rounds it, at segment `t`'s place in the lane-major
/// tile `PrefillHalf` writes (sixteen segments a group, sixteen bytes a lane of eight values ordered
/// `0, 2, 1, 3, 4, 6, 5, 7`). The stored values pass through the group segment so that one lane writes eight
/// neighbours: the norm's own reduction order is unchanged. **Where flag bit 7 is set beside a tile**, the tile's
/// halves are the W4A4 profile's MXFP4 activation of the next product, what `MxQuantizeHalf` leaves over the plain tile
/// ([`mx_tile_eight`]). **Where flag bit 8 is set beside a tile**, the tile is also quantized into the FP8 prompt
/// products' operand ([`NORM_CODES_FLAG`]).
pub fn norm() -> String {
    norm_program(NORM_NARROW, "gemma4_norm_gfx1201_v1.s")
}

/// **The wide norm**: [`norm`]'s program for segments up to [`NORM_WIDE_WIDEST`] (the 31B's hidden row), its lane's
/// values and the added output in registers above the narrow program's, so [`norm`] keeps its eleven granules. Its
/// arithmetic is [`norm`]'s, instruction for instruction.
pub fn norm_wide() -> String {
    norm_program(NORM_WIDE, "gemma4_norm_wide_gfx1201_v1.s")
}

/// **Muse Glimmer's norm** (ADR-0016 amendment of 2026-12-19, kind 18): [`norm`]'s program for segments up to
/// [`NORM_MUSE_WIDEST`] (the 30B's hidden row), its second norm reading its own ε at [`NORM_SECOND_EPSILON`] (the
/// sandwich's `h += norm(o; 1e-8) · w_post`, then `x' = norm(h; 1e-5) · w_pre`). Its arithmetic is [`norm`]'s,
/// instruction for instruction.
pub fn norm_muse() -> String {
    norm_program(NORM_MUSE, "muse_glimmer_norm_gfx1201_v1.s")
}

/// The norm's program over `layout`, written to `file`.
#[allow(clippy::too_many_lines)]
fn norm_program(layout: NormLayout, file: &str) -> String {
    let mut out = Source::new(
        file,
        &format!(
            "Project-owned gfx1201 root-mean-square norm of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one workgroup a segment of W values (a multiple of 256 up to {}), each lane's squares in ascending order, the wave's by the ds_swizzle xor butterfly, the eight waves' by a fixed tree, r = 1 / sqrt(sum / W + eps) by the IEEE division over v_sqrt_f32, (x * r) * w or x * r, written or added into the output, then multiplied by a scale where one is given; a second norm of the stored segment where one is asked, and the half-precision tile of the last stored where one is given; denormals kept.",
            layout.widest
        ),
    );
    out.comment("s61 the workgroup's segment of its block: the chain's blocks of 128 bytes taken in turn while the");
    out.comment("segment lies past a block's segments and its flag bit 4 says another block follows (s[0:1] moved to it)");
    out.line("s_mov_b32 s61, ttmp9");
    out.label(".Ln_block");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_cmp_lt_u32 s61, s12");
    out.line("s_cbranch_scc1 .Ln_block_found");
    out.line("s_bitcmp1_b32 s15, 4");
    out.line("s_cbranch_scc0 .Ln_end");
    out.line("s_sub_u32 s61, s61, s12");
    out.line(&format!("s_add_u32 s0, s0, {NORM_BLOCK_BYTES}"));
    out.line("s_addc_u32 s1, s1, 0");
    out.line("s_branch .Ln_block");
    out.label(".Ln_block_found");
    out.comment("s[4:5] out, s[6:7] x, s[8:9] weight, s[10:11] scale, s12 segments, s13 W, s14 eps, s15 flags, s16 W as f32, s[22:23] tile, s[32:33] the second weight, s[34:35] the second output");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_load_dword s16, s[0:1], 0x30");
    out.line("s_load_dwordx2 s[22:23], s[0:1], 0x38");
    out.line("s_load_dwordx4 s[32:35], s[0:1], 0x40");
    out.comment("s[40:41] the angle table, s38 log2 of the segments a row, s[42:43] the row table");
    out.line("s_load_dwordx2 s[40:41], s[0:1], 0x50");
    out.line("s_load_dword s38, s[0:1], 0x58");
    out.line("s_load_dwordx2 s[42:43], s[0:1], 0x60");
    out.comment("s[44:45] the pool, s46 its row's bytes, s47 the place's element offset");
    out.line("s_load_dwordx4 s[44:47], s[0:1], 0x68");
    out.comment("s58 the input's segments a row, or 0 where the input's segments lie back to back");
    out.line("s_load_dword s58, s[0:1], 0x78");
    if layout.second_epsilon {
        out.comment("s62 the second norm's epsilon");
        out.line(&format!(
            "s_load_dword s62, s[0:1], {NORM_SECOND_EPSILON:#x}"
        ));
    }
    out.line("s_wait_kmcnt 0x0");
    out.line("s_cmp_ge_u32 s61, s12");
    out.line("s_cbranch_scc1 .Ln_end");
    out.comment("v1: the lane's first element; v2 its byte offset in the segment's rows");
    out.line("s_mul_i32 s17, s61, s13");
    out.line("v_add_nc_u32 v1, s17, v0");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.comment("v7 the lane's input byte offset: the segment's own, or where s58 names the input's segments a row,");
    out.comment("segment (t >> s38) · s58 + (t & (2^s38 - 1)) of the input");
    out.line("v_mov_b32 v7, v2");
    out.line("s_cmp_eq_u32 s58, 0");
    out.line("s_cbranch_scc1 .Ln_input_placed");
    out.line("s_lshr_b32 s59, s61, s38");
    out.line("s_mul_i32 s59, s59, s58");
    out.line("s_lshl_b32 s60, 1, s38");
    out.line("s_sub_u32 s60, s60, 1");
    out.line("s_and_b32 s60, s61, s60");
    out.line("s_add_u32 s59, s59, s60");
    out.line("s_mul_i32 s59, s59, s13");
    out.line("v_add_nc_u32 v7, s59, v0");
    out.line("v_lshlrev_b32 v7, 2, v7");
    out.label(".Ln_input_placed");
    out.line("s_lshr_b32 s18, s13, 8");
    out.comment("every load of the norm issued before one wait: the lane's values, its weights and the output it adds into");
    for j in 0..layout.lanes() {
        out.line(&format!("s_cmp_ge_u32 {j}, s18"));
        out.line(&format!("s_cbranch_scc1 .Ln_fetched{j}"));
        out.line(&format!(
            "global_load_dword v{}, v7, s[6:7] offset:{}",
            layout.values + j,
            1024 * j
        ));
        out.label(&format!(".Ln_fetched{j}"));
    }
    norm_fold_issue(&mut out, layout);
    out.comment("the scale's word asked beside the loads, waited on only where it is applied");
    out.line("s_cmp_eq_u64 s[10:11], 0");
    out.line("s_cselect_b32 s20, 0, 1");
    out.line("s_cbranch_scc1 .Ln_no_scale");
    out.line("s_load_dword s21, s[10:11], 0x0");
    out.label(".Ln_no_scale");
    norm_fetch(
        &mut out,
        layout,
        "a",
        "s[8:9]",
        Some("s[4:5]"),
        NORM_WEIGHTS,
    );
    if let Some(seconds) = layout.seconds {
        out.comment("the second norm's weights asked beside the first's loads");
        out.line("s_bitcmp1_b32 s15, 1");
        out.line("s_cbranch_scc0 .Ln_seconds_asked");
        norm_fetch(&mut out, layout, "s", "s[32:33]", None, seconds);
        out.label(".Ln_seconds_asked");
    }
    out.line("s_wait_loadcnt 0x0");
    norm_fold_add(&mut out, layout);
    norm_reduce(&mut out, layout, "a", 0, "s14");
    out.line("s_wait_kmcnt 0x0");
    norm_apply(
        &mut out,
        layout,
        "a",
        "s[8:9]",
        "s[4:5]",
        true,
        NORM_WEIGHTS,
    );
    out.comment("the second norm of the stored segment, its wave sums in their own words");
    out.line("s_bitcmp1_b32 s15, 1");
    out.line("s_cbranch_scc0 .Ln_tile");
    let seconds = if let Some(seconds) = layout.seconds {
        seconds
    } else {
        norm_fetch(&mut out, layout, "b", "s[32:33]", None, NORM_WEIGHTS);
        out.line("s_wait_loadcnt 0x0");
        NORM_WEIGHTS
    };
    norm_reduce(
        &mut out,
        layout,
        "b",
        NORM_SECOND_SUMS,
        if layout.second_epsilon { "s62" } else { "s14" },
    );
    norm_apply(
        &mut out, layout, "b", "s[32:33]", "s[34:35]", false, seconds,
    );
    out.label(".Ln_tile");
    norm_rotary(&mut out, layout);
    norm_pool(&mut out, layout);
    out.comment(
        "the tile: lane q of the first W / 8 converts values 8q .. 8q + 7 of the last stored segment",
    );
    out.line("s_cmp_eq_u64 s[22:23], 0");
    out.line("s_cbranch_scc1 .Ln_end");
    out.line("v_lshlrev_b32 v30, 2, v0");
    for j in 0..layout.lanes() {
        out.line(&format!("s_cmp_ge_u32 {j}, s18"));
        out.line(&format!("s_cbranch_scc1 .Ln_passed{j}"));
        out.line(&format!(
            "ds_store_b32 v30, v{} offset:{}",
            layout.values + j,
            NORM_TILE_BYTES + 1024 * j
        ));
        out.label(&format!(".Ln_passed{j}"));
    }
    norm_codes_maximum(&mut out, layout);
    barrier(&mut out);
    out.line("s_lshr_b32 s24, s13, 3");
    out.line("s_wait_dscnt 0x0");
    norm_codes_scale(&mut out, layout);
    out.comment("s25 segment t's place: (t >> 4) * 32 W + (t & 15) * 16");
    out.line("s_lshr_b32 s25, s61, 4");
    out.line("s_lshl_b32 s26, s13, 5");
    out.line("s_mul_i32 s25, s25, s26");
    out.line("s_and_b32 s26, s61, 15");
    out.line("s_lshl_b32 s26, s26, 4");
    out.line("s_add_u32 s25, s25, s26");
    // a pass of the workgroup's lanes converts 256 runs of eight; W / 8 runs past 2,048
    for pass in 0..layout.widest.div_ceil(8 * NORM_THREADS) {
        out.comment(&format!(
            "pass {pass}: lane q = {} + the lane converts values 8q .. 8q + 7 where q < W / 8",
            pass * NORM_THREADS
        ));
        out.line(&format!("v_add_nc_u32 v29, {}, v0", pass * NORM_THREADS));
        out.line("v_cmp_gt_u32 vcc_lo, s24, v29");
        out.line("s_and_saveexec_b32 s19, vcc_lo");
        out.line(&format!("s_cbranch_execz .Ln_tile_passed{pass}"));
        out.line("v_lshlrev_b32 v30, 5, v29");
        out.line(&format!(
            "ds_load_b128 v[32:35], v30 offset:{NORM_TILE_BYTES}"
        ));
        out.line(&format!(
            "ds_load_b128 v[36:39], v30 offset:{}",
            NORM_TILE_BYTES + 16
        ));
        out.comment("value 8q's place: (q >> 4) * 4096 + ((q >> 1) & 7) * 512 + (q & 1) * 256");
        out.line("v_lshrrev_b32 v31, 4, v29");
        out.line("v_lshlrev_b32 v31, 12, v31");
        out.line("v_bfe_u32 v40, v29, 1, 3");
        out.line("v_lshl_add_u32 v31, v40, 9, v31");
        out.line("v_and_b32 v40, 1, v29");
        out.line("v_lshl_add_u32 v31, v40, 8, v31");
        out.line("v_add_nc_u32 v31, s25, v31");
        out.line("s_wait_dscnt 0x0");
        out.comment("flag bit 7: the tile's halves MXFP4-quantized as MxQuantizeHalf leaves them");
        out.line("s_bitcmp1_b32 s15, 7");
        out.line(&format!("s_cbranch_scc1 .Ln_tile_mx{pass}"));
        out.comment("within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them");
        for (slot, source) in [32, 34, 33, 35, 36, 38, 37, 39].into_iter().enumerate() {
            out.line(&format!("v_cvt_f16_f32 v{}, v{source}", 40 + slot));
        }
        for pair in 0..4 {
            out.line(&format!(
                "v_pack_b32_f16 v{}, v{}, v{}",
                48 + pair,
                40 + 2 * pair,
                41 + 2 * pair
            ));
        }
        out.line(&format!("s_branch .Ln_tile_store{pass}"));
        out.label(&format!(".Ln_tile_mx{pass}"));
        mx_tile_eight(&mut out, 32, 40, 48);
        out.label(&format!(".Ln_tile_store{pass}"));
        out.line("global_store_dwordx4 v31, v[48:51], s[22:23]");
        norm_codes_eight(&mut out, pass);
        out.label(&format!(".Ln_tile_passed{pass}"));
        out.line("s_mov_b32 exec_lo, s19");
    }
    out.label(".Ln_end");
    out.line("s_endpgm");
    out.finish()
}

/// **The received partial's registers of a folded norm** ([`NORM_FOLD_FLAG`]): `v30` up, a lane's values, then one
/// scratch register, below the weights at `v52` (the wide norm's 21 and its scratch end at `v51`); nothing between the
/// loads and the fold's add writes them (the weights' offset is `v29`, the reduction's words `v24` to `v28`).
const fn fold_registers(layout: NormLayout) -> u32 {
    layout.fold
}

const _: () = assert!(fold_registers(NORM_WIDE) + NORM_WIDE.lanes() < NORM_WEIGHTS);
const _: () = assert!(fold_registers(NORM_NARROW) + NORM_NARROW.lanes() < NORM_WEIGHTS);
// (Muse Glimmer's received partial lies above the second norm's weights, below the 256 registers of a wave)
const _: () = assert!(
    NORM_WEIGHTS + NORM_MUSE.lanes() <= NORM_MUSE.values
        && NORM_MUSE.values + NORM_MUSE.lanes() <= NORM_MUSE.adds
        && NORM_MUSE.adds + NORM_MUSE.lanes() == 134
        && 134 + NORM_MUSE.lanes() <= fold_registers(NORM_MUSE)
        && fold_registers(NORM_MUSE) + NORM_MUSE.lanes() < 255
);

/// **A folded norm's received loads**, issued beside the input's ([`NORM_FOLD_FLAG`]): `s[28:29]` the received partial,
/// `s30` its forms; `f32` values at the input's offsets, or BF16 values at half of them.
fn norm_fold_issue(out: &mut Source, layout: NormLayout) {
    let received = fold_registers(layout);
    out.comment(
        "a pair's fold (flag bit 9): the received partial's values beside the input's, f32 or BF16",
    );
    out.line(&format!("s_bitcmp1_b32 s15, {NORM_FOLD_FLAG}"));
    out.line("s_cbranch_scc0 .Ln_fold_issued");
    out.line(&format!(
        "s_load_dwordx2 s[28:29], s[0:1], {NORM_FOLD_RECEIVED:#x}"
    ));
    out.line(&format!("s_load_dword s30, s[0:1], {NORM_FOLD_FORMS:#x}"));
    out.line("s_wait_kmcnt 0x0");
    out.line("s_bitcmp1_b32 s30, 1");
    out.line("s_cbranch_scc1 .Ln_fold_bf16");
    for j in 0..layout.lanes() {
        out.line(&format!("s_cmp_ge_u32 {j}, s18"));
        out.line(&format!("s_cbranch_scc1 .Ln_fold_f{j}"));
        out.line(&format!(
            "global_load_dword v{}, v7, s[28:29] offset:{}",
            received + j,
            1024 * j
        ));
        out.label(&format!(".Ln_fold_f{j}"));
    }
    out.line("s_branch .Ln_fold_issued");
    out.label(".Ln_fold_bf16");
    out.line("v_lshrrev_b32 v6, 1, v7");
    for j in 0..layout.lanes() {
        out.line(&format!("s_cmp_ge_u32 {j}, s18"));
        out.line(&format!("s_cbranch_scc1 .Ln_fold_b{j}"));
        out.line(&format!(
            "global_load_u16 v{}, v6, s[28:29] offset:{}",
            received + j,
            512 * j
        ));
        out.label(&format!(".Ln_fold_b{j}"));
    }
    out.label(".Ln_fold_issued");
}

/// **A folded norm's input made the pair's sum** once its loads have landed: each value `own + received`, this card's
/// own rounded to BF16 where the forms say so (bit 0) and the received widened from BF16 (bit 1), as the all-reduce's
/// add reads them.
fn norm_fold_add(out: &mut Source, layout: NormLayout) {
    let received = fold_registers(layout);
    let scratch = received + layout.lanes();
    out.line(&format!("s_bitcmp1_b32 s15, {NORM_FOLD_FLAG}"));
    out.line("s_cbranch_scc0 .Ln_folded");
    for j in 0..layout.lanes() {
        let (own, peer) = (layout.values + j, received + j);
        out.line(&format!("s_cmp_ge_u32 {j}, s18"));
        out.line(&format!("s_cbranch_scc1 .Ln_fold_added{j}"));
        out.line("s_bitcmp1_b32 s30, 1");
        out.line(&format!("s_cbranch_scc0 .Ln_fold_wide{j}"));
        out.line(&format!("v_lshlrev_b32 v{peer}, 16, v{peer}"));
        out.label(&format!(".Ln_fold_wide{j}"));
        out.line("s_bitcmp1_b32 s30, 0");
        out.line(&format!("s_cbranch_scc0 .Ln_fold_own{j}"));
        super::exchange_bf16::round_in_place(out, own as usize, scratch as usize);
        out.label(&format!(".Ln_fold_own{j}"));
        out.line(&format!("v_add_f32 v{own}, v{own}, v{peer}"));
        out.label(&format!(".Ln_fold_added{j}"));
    }
    out.label(".Ln_folded");
}

/// Segments of a head norm's workgroup: one a wave.
pub const HEAD_NORM_SEGMENTS: u32 = 8;
/// The widest head the head norm takes (Gemma 4's full layers' 512; its sliding layers' heads are 256).
pub const HEAD_NORM_WIDEST: u32 = 512;

/// **The head norm**: [`norm`]'s program for a layer's query, key and value heads (segments of 256 or 512 values,
/// weighted or not, rotated and written into the pool as [`norm`] rotates and writes them, its chain of blocks and its
/// rows of other segments), one segment a wave and eight a workgroup, bit for bit [`norm`]'s answer. Lane `i` of the
/// wave holds the values `32w + i + 256j` that lane `32w + i` of [`norm`]'s workgroup holds (`w` its wave, `j` the
/// value of the lane), so every square, every sum and every swizzle of [`norm`]'s reduction is the same operation on
/// the same operands: the lane adds its squares for each `w` in ascending `j`, swizzles each of the eight sums by
/// [`norm`]'s butterfly and adds the eight as [`norm`]'s tree adds its waves' sums. A rotary's partner lies in the
/// same lane (`w ^ 4` of a head of 256, `j ^ 1` of a head of 512), so nothing passes through the group segment and the
/// workgroup holds none: no barrier, eight segments where [`norm`] held one and fifteen kilobytes of group segment.
///
/// Kernel arguments: [`norm`]'s blocks, without the add, the scale, the second norm and the tile (the host refuses
/// them); a wave's segment is `8 · workgroup + wave` of the chain. A wave past the last block's segments ends.
#[allow(clippy::too_many_lines)]
pub fn head_norm() -> String {
    let mut out = Source::new(
        "gemma4_head_norm_gfx1201_v1.s",
        "Project-owned gfx1201 head norm of Gemma 4 (the query, key and value head norms, their rotary and their pool write): one wave a segment of 256 or 512 values and eight a workgroup, lane i holding values 32w + i + 256j, each of the eight sums of squares in ascending j, swizzled by the xor butterfly and added by the norm's fixed tree, r = 1 / sqrt(sum / W + eps) by the IEEE division over v_sqrt_f32, (x * r) * w or x * r, rotated with the partner in the lane's own registers, written into the output and the paged pool: the norm program's bits with no group segment; denormals kept.",
    );
    let value = |w: u32, j: u32| 8 + 2 * w + j;
    let weight = |w: u32, j: u32| 24 + 2 * w + j;
    let place = |w: u32, j: u32| 128 * w + 1024 * j;
    out.comment("s61 the wave's segment of the chain: 8 * workgroup + wave, then of its block");
    out.line("v_lshrrev_b32 v3, 5, v0");
    out.line("v_readfirstlane_b32 s61, v3");
    out.line("s_lshl_b32 s60, ttmp9, 3");
    out.line("s_add_u32 s61, s61, s60");
    out.line("v_and_b32 v1, 31, v0");
    out.label(".Lh_block");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_cmp_lt_u32 s61, s12");
    out.line("s_cbranch_scc1 .Lh_block_found");
    out.line("s_bitcmp1_b32 s15, 4");
    out.line("s_cbranch_scc0 .Lh_end");
    out.line("s_sub_u32 s61, s61, s12");
    out.line(&format!("s_add_u32 s0, s0, {NORM_BLOCK_BYTES}"));
    out.line("s_addc_u32 s1, s1, 0");
    out.line("s_branch .Lh_block");
    out.label(".Lh_block_found");
    out.comment("s[4:5] out, s[6:7] x, s[8:9] weight, s12 segments, s13 W, s14 eps, s15 flags, s16 W as f32");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s16, s[0:1], 0x30");
    out.comment("s[40:41] the angle table, s38 log2 of the segments a row, s[42:43] the row table");
    out.line("s_load_dwordx2 s[40:41], s[0:1], 0x50");
    out.line("s_load_dword s38, s[0:1], 0x58");
    out.line("s_load_dwordx2 s[42:43], s[0:1], 0x60");
    out.comment("s[44:45] the pool, s46 its row's bytes, s47 the place's element offset; s58 the input's segments a row");
    out.line("s_load_dwordx4 s[44:47], s[0:1], 0x68");
    out.line("s_load_dword s58, s[0:1], 0x78");
    out.line("s_wait_kmcnt 0x0");
    out.comment("v2 the lane's byte offset in the output: segment t's row, then 4i");
    out.line("s_mul_i32 s17, s61, s13");
    out.line("s_lshl_b32 s17, s17, 2");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("v_add_nc_u32 v2, s17, v2");
    out.comment("v7 the lane's input byte offset: the segment's own, or segment (t >> s38) * s58 + (t & (2^s38 - 1))");
    out.line("v_mov_b32 v7, v2");
    out.line("s_cmp_eq_u32 s58, 0");
    out.line("s_cbranch_scc1 .Lh_input_placed");
    out.line("s_lshr_b32 s59, s61, s38");
    out.line("s_mul_i32 s59, s59, s58");
    out.line("s_lshl_b32 s60, 1, s38");
    out.line("s_sub_u32 s60, s60, 1");
    out.line("s_and_b32 s60, s61, s60");
    out.line("s_add_u32 s59, s59, s60");
    out.line("s_mul_i32 s59, s59, s13");
    out.line("s_lshl_b32 s59, s59, 2");
    out.line("v_lshlrev_b32 v7, 2, v1");
    out.line("v_add_nc_u32 v7, s59, v7");
    out.label(".Lh_input_placed");
    out.line("s_lshr_b32 s18, s13, 8");
    out.comment(
        "every load before one wait: the values and the weights (v4 the weight's byte offset 4i)",
    );
    out.line("v_lshlrev_b32 v4, 2, v1");
    for j in 0..HEAD_NORM_WIDEST / 256 {
        out.line(&format!("s_cmp_ge_u32 {j}, s18"));
        out.line(&format!("s_cbranch_scc1 .Lh_fetched{j}"));
        for w in 0..8 {
            out.line(&format!(
                "global_load_dword v{}, v7, s[6:7] offset:{}",
                value(w, j),
                place(w, j)
            ));
        }
        out.line("s_cmp_eq_u64 s[8:9], 0");
        out.line(&format!("s_cbranch_scc1 .Lh_fetched{j}"));
        for w in 0..8 {
            out.line(&format!(
                "global_load_dword v{}, v4, s[8:9] offset:{}",
                weight(w, j),
                place(w, j)
            ));
        }
        out.label(&format!(".Lh_fetched{j}"));
    }
    out.line("s_wait_loadcnt 0x0");
    out.comment("the eight sums v[40:47], each the squares of lane 32w + i of the norm's workgroup in ascending order");
    for w in 0..8 {
        out.line(&format!("v_mov_b32 v{}, 0", 40 + w));
    }
    for j in 0..HEAD_NORM_WIDEST / 256 {
        out.line(&format!("s_cmp_ge_u32 {j}, s18"));
        out.line(&format!("s_cbranch_scc1 .Lh_squared{j}"));
        for w in 0..8 {
            let x = value(w, j);
            out.line(&format!("v_mul_f32 v{}, v{x}, v{x}", 48 + w));
            out.line(&format!("v_add_f32 v{}, v{}, v{}", 40 + w, 40 + w, 48 + w));
        }
        out.label(&format!(".Lh_squared{j}"));
    }
    out.comment("each sum's wave butterfly, the norm's");
    for mask in [1, 2, 4, 8, 16] {
        for w in 0..8 {
            out.line(&format!(
                "ds_swizzle_b32 v{}, v{} offset:swizzle(SWAP,{mask})",
                48 + w,
                40 + w
            ));
        }
        out.line("s_wait_dscnt 0x0");
        for w in 0..8 {
            out.line(&format!("v_add_f32 v{}, v{}, v{}", 40 + w, 40 + w, 48 + w));
        }
    }
    out.comment("the norm's fixed tree over its eight waves' sums");
    out.line("v_add_f32 v40, v40, v41");
    out.line("v_add_f32 v42, v42, v43");
    out.line("v_add_f32 v44, v44, v45");
    out.line("v_add_f32 v46, v46, v47");
    out.line("v_add_f32 v40, v40, v42");
    out.line("v_add_f32 v44, v44, v46");
    out.line("v_add_f32 v40, v40, v44");
    out.comment("r = 1 / sqrt(sum / W + eps) into v58");
    out.line("v_mov_b32 v56, s16");
    divide_f32(&mut out, 57, 40, 56, [48, 49, 50, 51, 52]);
    out.line("v_add_f32 v57, s14, v57");
    out.line("v_sqrt_f32 v57, v57");
    out.line("v_mov_b32 v56, 1.0");
    divide_f32(&mut out, 58, 56, 57, [48, 49, 50, 51, 52]);
    out.comment("(x * r) * w, or x * r");
    for j in 0..HEAD_NORM_WIDEST / 256 {
        out.line(&format!("s_cmp_ge_u32 {j}, s18"));
        out.line(&format!("s_cbranch_scc1 .Lh_applied{j}"));
        for w in 0..8 {
            out.line(&format!(
                "v_mul_f32 v{}, v{}, v58",
                value(w, j),
                value(w, j)
            ));
        }
        out.line("s_cmp_eq_u64 s[8:9], 0");
        out.line(&format!("s_cbranch_scc1 .Lh_applied{j}"));
        for w in 0..8 {
            out.line(&format!(
                "v_mul_f32 v{}, v{}, v{}",
                value(w, j),
                value(w, j),
                weight(w, j)
            ));
        }
        out.label(&format!(".Lh_applied{j}"));
    }
    head_norm_rotary(&mut out);
    out.comment("the stored segment");
    for j in 0..HEAD_NORM_WIDEST / 256 {
        out.line(&format!("s_cmp_ge_u32 {j}, s18"));
        out.line(&format!("s_cbranch_scc1 .Lh_stored{j}"));
        for w in 0..8 {
            out.line(&format!(
                "global_store_dword v2, v{}, s[4:5] offset:{}",
                value(w, j),
                place(w, j)
            ));
        }
        out.label(&format!(".Lh_stored{j}"));
    }
    head_norm_pool(&mut out);
    out.label(".Lh_end");
    out.line("s_endpgm");
    out.finish()
}

/// **The head norm's rotary** (flag bit 2), [`norm_rotary`]'s arithmetic: value `e` and its partner `e ± W/2` (the
/// same lane's `w ^ 4` of a head of 256, `j ^ 1` of a head of 512) share pair `p = e mod W/2`'s cosine `c` and sine
/// `s` (`p` and `W/2 + p` of the angle row), the lower `e·c − partner·s` and the upper `e·c + partner·s`, each
/// product and the sum rounded once, every operand in [`norm_rotary`]'s order.
fn head_norm_rotary(out: &mut Source) {
    out.line("s_bitcmp1_b32 s15, 2");
    out.line("s_cbranch_scc0 .Lh_rotated");
    out.comment("s37 the angle row's bytes: the row's position (its entry at byte 8) * W * 4; s39 W/2's bytes");
    out.line("s_lshr_b32 s37, s61, s38");
    out.line("s_lshl_b32 s37, s37, 4");
    out.line("s_load_dword s37, s[42:43], s37 offset:0x8");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_mul_i32 s37, s37, s13");
    out.line("s_lshl_b32 s37, s37, 2");
    out.line("s_lshl_b32 s39, s13, 1");
    out.line("v_add_nc_u32 v5, s37, v4");
    out.comment(
        "pair p's cosine and sine: c at v[64 + k], s at v[72 + k], pair k = the lane's p = 32k + i",
    );
    out.line("s_cmp_eq_u32 s18, 1");
    out.line("s_cbranch_scc0 .Lh_rotary512");
    // a head of 256: pairs k = w for w < 4, partner w ^ 4
    for k in 0..4 {
        out.line(&format!(
            "global_load_dword v{}, v5, s[40:41] offset:{}",
            64 + k,
            128 * k
        ));
        out.line(&format!(
            "global_load_dword v{}, v5, s[40:41] offset:{}",
            72 + k,
            512 + 128 * k
        ));
    }
    out.line("s_wait_loadcnt 0x0");
    for k in 0..4 {
        rotate_pair(out, 8 + 2 * k, 8 + 2 * (k + 4), 64 + k, 72 + k);
    }
    out.line("s_branch .Lh_rotated");
    out.label(".Lh_rotary512");
    // a head of 512: pairs k = w, partner j ^ 1; the sine at W/2 = 256 values past
    for k in 0..8 {
        out.line(&format!(
            "global_load_dword v{}, v5, s[40:41] offset:{}",
            64 + k,
            128 * k
        ));
        out.line(&format!(
            "global_load_dword v{}, v5, s[40:41] offset:{}",
            72 + k,
            1024 + 128 * k
        ));
    }
    out.line("s_wait_loadcnt 0x0");
    for k in 0..8 {
        rotate_pair(out, 8 + 2 * k, 9 + 2 * k, 64 + k, 72 + k);
    }
    out.label(".Lh_rotated");
}

/// One pair of the rotary in place: `lower = lower·c − upper·s`, `upper = upper·c + lower·s` from the values before,
/// in [`norm_rotary`]'s operand order (own times cosine, partner times sine, then their difference or sum).
fn rotate_pair(out: &mut Source, lower: u32, upper: u32, cosine: u32, sine: u32) {
    out.line(&format!("v_mul_f32 v80, v{lower}, v{cosine}"));
    out.line(&format!("v_mul_f32 v81, v{upper}, v{sine}"));
    out.line(&format!("v_mul_f32 v82, v{upper}, v{cosine}"));
    out.line(&format!("v_mul_f32 v83, v{lower}, v{sine}"));
    out.line(&format!("v_sub_f32 v{lower}, v80, v81"));
    out.line(&format!("v_add_f32 v{upper}, v82, v83"));
}

/// **The head norm's pool write** (flag bit 3), [`norm_pool`]'s rounding and place at the entry's pool position (its
/// fourth word: the position itself, or a sliced group's position among its card's rows, ADR-0049 amendment of
/// 2026-12-12), and nothing where the entry names no table row: halves, or under bit 5 or 6 the FP8
/// cache's codes (keys times [`GEMMA4_FP8_KEY_SCALE`], values in runs of [`GEMMA4_FP8_VALUE_RUN`]).
fn head_norm_pool(out: &mut Source) {
    let place = |w: u32, j: u32| 32 * w + 256 * j;
    out.line("s_bitcmp1_b32 s15, 3");
    out.line("s_cbranch_scc0 .Lh_pooled");
    out.comment("s48 the row (t >> s38), s49 its head; the row's entry: its seat's table row s[52:53], its pool position s55");
    out.line("s_lshr_b32 s48, s61, s38");
    out.line("s_lshl_b32 s49, 1, s38");
    out.line("s_sub_u32 s49, s49, 1");
    out.line("s_and_b32 s49, s61, s49");
    out.line("s_lshl_b32 s48, s48, 4");
    out.line("s_load_dwordx4 s[52:55], s[42:43], s48");
    out.line("s_wait_kmcnt 0x0");
    out.comment("**a row whose entry names no table row writes no pool row** (ADR-0049 amendment of 2026-12-12): a sliced");
    out.comment("group's card holds only its own slice's rows, the others' entries null");
    out.line("s_cmp_eq_u64 s[52:53], 0");
    out.line("s_cbranch_scc1 .Lh_pooled");
    out.line("s_lshr_b32 s50, s55, 4");
    out.line("s_lshl_b32 s50, s50, 2");
    out.line("s_load_dword s51, s[52:53], s50");
    out.line("s_wait_kmcnt 0x0");
    out.comment("pool row 16 * block + p % 16, its bytes from the pool");
    out.line("s_and_b32 s50, s55, 15");
    out.line("s_lshl_b32 s51, s51, 4");
    out.line("s_or_b32 s51, s51, s50");
    out.line("s_mul_i32 s56, s51, s46");
    out.line("s_mul_hi_u32 s57, s51, s46");
    out.line("s_add_u32 s56, s44, s56");
    out.line("s_addc_u32 s57, s45, s57");
    out.comment("s50 the head's first element: the place's offset plus head * W");
    out.line("s_mul_i32 s50, s49, s13");
    out.line("s_add_u32 s50, s50, s47");
    out.line("s_and_b32 s59, s15, 0x60");
    out.line("s_cmp_eq_u32 s59, 0");
    out.line("s_cbranch_scc0 .Lh_pool_codes");
    out.comment("halves: two bytes an element");
    out.line("s_lshl_b32 s50, s50, 1");
    out.line("s_add_u32 s56, s56, s50");
    out.line("s_addc_u32 s57, s57, 0");
    out.line("v_lshlrev_b32 v6, 1, v1");
    for j in 0..HEAD_NORM_WIDEST / 256 {
        out.line(&format!("s_cmp_ge_u32 {j}, s18"));
        out.line(&format!("s_cbranch_scc1 .Lh_p_done{j}"));
        for w in 0..8 {
            out.line(&format!("v_cvt_f16_f32 v{}, v{}", 48 + w, 8 + 2 * w + j));
            out.line(&format!(
                "global_store_short v6, v{}, s[56:57] offset:{}",
                48 + w,
                2 * place(w, j)
            ));
        }
        out.label(&format!(".Lh_p_done{j}"));
    }
    out.line("s_branch .Lh_pooled");
    out.label(".Lh_pool_codes");
    out.comment("**the FP8 cache**: a byte an element");
    out.line("s_add_u32 s56, s56, s50");
    out.line("s_addc_u32 s57, s57, 0");
    out.comment("s59 the factor a code is formed with (keys: the key scale; values: one), s[24:25] the clamp");
    out.line("s_bitcmp1_b32 s15, 5");
    out.line(&format!(
        "s_cselect_b32 s59, {:#010x}, 1.0",
        GEMMA4_FP8_KEY_SCALE.to_bits()
    ));
    out.line(&format!("s_mov_b32 s24, {:#010x}", (-448.0f32).to_bits()));
    out.line(&format!("s_mov_b32 s25, {:#010x}", 448.0f32.to_bits()));
    out.comment("v6 the lane's byte in its run of 32: the lane itself for keys, its value run's place for values");
    out.line("v_mov_b32 v6, v1");
    out.line("s_bitcmp1_b32 s15, 6");
    out.line("s_cbranch_scc0 .Lh_pool_placed");
    out.line("v_and_b32 v48, 15, v1");
    out.line("v_lshlrev_b32 v48, 1, v48");
    out.line("v_bfe_u32 v49, v1, 4, 1");
    out.line("v_or_b32 v6, v48, v49");
    out.label(".Lh_pool_placed");
    for j in 0..HEAD_NORM_WIDEST / 256 {
        out.line(&format!("s_cmp_ge_u32 {j}, s18"));
        out.line(&format!("s_cbranch_scc1 .Lh_c_done{j}"));
        for w in 0..8 {
            out.line(&format!("v_mul_f32 v48, s59, v{}", 8 + 2 * w + j));
            out.line("v_med3_num_f32 v49, v48, s24, s25");
            out.line("v_mul_f32 v50, 0, v48");
            out.line("v_add_f32 v49, v49, v50");
            out.line("v_cvt_pk_fp8_f32 v51, v49, v49");
            out.line(&format!(
                "global_store_b8 v6, v51, s[56:57] offset:{}",
                place(w, j)
            ));
        }
        out.label(&format!(".Lh_c_done{j}"));
    }
    out.label(".Lh_pooled");
}

/// **The rotary of a head norm's segment** (flag bit 2), the CPU oracle's `rotate_halves` over the stored head: the
/// segment's values pass through the group segment, and value `e` of the head is `a·c − b·s` with its partner
/// `b = e + W/2` where `e < W/2`, else `b·c + a·s` with `a = e − W/2`, each product and the sum rounded once; the
/// cosine and sine of pair `i` at `i` and `W/2 + i` of the angle table's row of the position that row `t >> s38` of
/// the row table names.
fn norm_rotary(out: &mut Source, layout: NormLayout) {
    out.line("s_bitcmp1_b32 s15, 2");
    out.line("s_cbranch_scc0 .Ln_rotated");
    out.line("v_lshlrev_b32 v30, 2, v0");
    for j in 0..layout.lanes() {
        out.line(&format!("s_cmp_ge_u32 {j}, s18"));
        out.line(&format!("s_cbranch_scc1 .Ln_r_passed{j}"));
        out.line(&format!(
            "ds_store_b32 v30, v{} offset:{}",
            layout.values + j,
            NORM_TILE_BYTES + 1024 * j
        ));
        out.label(&format!(".Ln_r_passed{j}"));
    }
    barrier(out);
    out.comment("s36 W/2, s39 its bytes; s37 the row (t >> s38), its entry's position, then the angle row's bytes: position * W * 4");
    out.line("s_lshr_b32 s36, s13, 1");
    out.line("s_lshl_b32 s39, s36, 2");
    out.line("s_lshr_b32 s37, s61, s38");
    out.line("s_lshl_b32 s37, s37, 4");
    out.line("s_add_u32 s42, s42, s37");
    out.line("s_addc_u32 s43, s43, 0");
    out.line("s_load_dword s37, s[42:43], 0x8");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_mul_i32 s37, s37, s13");
    out.line("s_lshl_b32 s37, s37, 2");
    for j in 0..layout.lanes() {
        let value = layout.values + j;
        out.line(&format!("s_cmp_ge_u32 {j}, s18"));
        out.line(&format!("s_cbranch_scc1 .Ln_r_done{j}"));
        out.comment("v40 e, v43 its partner, v44 the pair i");
        out.line(&format!("v_add_nc_u32 v40, {}, v0", 256 * j));
        out.line("v_add_nc_u32 v41, s36, v40");
        out.line("v_subrev_nc_u32 v42, s36, v40");
        out.line("v_cmp_gt_u32 vcc_lo, s36, v40");
        out.line("v_cndmask_b32 v43, v42, v41, vcc_lo");
        out.line("v_cndmask_b32 v44, v42, v40, vcc_lo");
        out.line("v_lshlrev_b32 v43, 2, v43");
        out.line(&format!("ds_load_b32 v45, v43 offset:{NORM_TILE_BYTES}"));
        out.line("v_lshlrev_b32 v44, 2, v44");
        out.line("v_add_nc_u32 v44, s37, v44");
        out.line("v_add_nc_u32 v31, s39, v44");
        out.line("global_load_dword v46, v44, s[40:41]");
        out.line("global_load_dword v47, v31, s[40:41]");
        out.line("s_wait_dscnt 0x0");
        out.line("s_wait_loadcnt 0x0");
        out.comment("own * c, partner * s: a*c - b*s below the half, b*c + a*s above");
        out.line(&format!("v_mul_f32 v48, v{value}, v46"));
        out.line("v_mul_f32 v49, v45, v47");
        out.line("v_sub_f32 v50, v48, v49");
        out.line("v_add_f32 v51, v48, v49");
        out.line(&format!("v_cndmask_b32 v{value}, v51, v50, vcc_lo"));
        out.line(&format!(
            "global_store_dword v2, v{value}, s[4:5] offset:{}",
            1024 * j
        ));
        out.label(&format!(".Ln_r_done{j}"));
    }
    out.label(".Ln_rotated");
}

/// **The stored segment into the paged pool** (flag bit 3): the address of the segment's row and head in the pool,
/// each lane's values rounded by `v_cvt_f16_f32` (to nearest, ties to even: `tenta_quant`'s `f32_to_fp16` for every
/// finite value) and stored as halves.
///
/// **Under flag bit 5 or 6 the pool is Gemma 4's FP8 cache** (ADR-0050 amendment of 2026-12-07): a byte an element, the
/// row's bytes its elements, each value an E4M3 code rounded by `v_cvt_pk_fp8_f32` (to nearest, ties to even) after a
/// clamp to `±448`, a value that is no finite number the NaN code (`0 · x` added after the clamp). Bit 5 writes keys:
/// the value times [`GEMMA4_FP8_KEY_SCALE`] (a power of two, exact), element `e` at byte `e`. Bit 6 writes values: the
/// value as it is, element `e` of each run of 32 at byte `2 · e` of the run for `e < 16` and `2 · (e − 16) + 1`
/// otherwise, so that a transposed load of a run as sixteen pairs of bytes hands a lane dimension `m` in its pair's
/// low byte and `m + 16` in its high byte (the run of [`GEMMA4_FP8_VALUE_RUN`] the attention's `widen_value_run` reads).
fn norm_pool(out: &mut Source, layout: NormLayout) {
    out.line("s_bitcmp1_b32 s15, 3");
    out.line("s_cbranch_scc0 .Ln_pooled");
    out.comment("s48 the row (t >> s38), s49 its head; the row's entry: its seat's table row s[52:53], its pool position s55");
    out.line("s_lshr_b32 s48, s61, s38");
    out.line("s_lshl_b32 s49, 1, s38");
    out.line("s_sub_u32 s49, s49, 1");
    out.line("s_and_b32 s49, s61, s49");
    out.line("s_load_dwordx2 s[42:43], s[0:1], 0x60");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_lshl_b32 s48, s48, 4");
    out.line("s_load_dwordx4 s[52:55], s[42:43], s48");
    out.line("s_wait_kmcnt 0x0");
    out.comment("**a row whose entry names no table row writes no pool row** (ADR-0049 amendment of 2026-12-12)");
    out.line("s_cmp_eq_u64 s[52:53], 0");
    out.line("s_cbranch_scc1 .Ln_pooled");
    out.line("s_lshr_b32 s50, s55, 4");
    out.line("s_lshl_b32 s50, s50, 2");
    out.line("s_load_dword s51, s[52:53], s50");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_and_b32 s50, s15, 0x60");
    out.line("s_cmp_eq_u32 s50, 0");
    out.line("s_cbranch_scc0 .Ln_pool_codes");
    out.comment("pool row 16 · block + p % 16; its bytes plus the place's and the head's elements, two bytes each");
    out.line("s_and_b32 s50, s55, 15");
    out.line("s_lshl_b32 s51, s51, 4");
    out.line("s_or_b32 s51, s51, s50");
    out.line("s_mul_i32 s56, s51, s46");
    out.line("s_mul_hi_u32 s57, s51, s46");
    out.line("s_mul_i32 s50, s49, s13");
    out.line("s_add_u32 s50, s50, s47");
    out.line("s_lshl_b32 s50, s50, 1");
    out.line("s_add_u32 s56, s56, s50");
    out.line("s_addc_u32 s57, s57, 0");
    out.line("s_add_u32 s56, s44, s56");
    out.line("s_addc_u32 s57, s45, s57");
    out.line("v_lshlrev_b32 v30, 1, v0");
    for j in 0..layout.lanes() {
        out.line(&format!("s_cmp_ge_u32 {j}, s18"));
        out.line(&format!("s_cbranch_scc1 .Ln_p_done{j}"));
        out.line(&format!(
            "v_cvt_f16_f32 v{}, v{}",
            40 + j,
            layout.values + j
        ));
        out.line(&format!(
            "global_store_short v30, v{}, s[56:57] offset:{}",
            40 + j,
            512 * j
        ));
        out.label(&format!(".Ln_p_done{j}"));
    }
    out.line("s_branch .Ln_pooled");
    out.label(".Ln_pool_codes");
    out.comment("**the FP8 cache**: pool row 16 · block + p % 16; its bytes plus the place's and the head's elements, a byte each");
    out.line("s_and_b32 s50, s55, 15");
    out.line("s_lshl_b32 s51, s51, 4");
    out.line("s_or_b32 s51, s51, s50");
    out.line("s_mul_i32 s56, s51, s46");
    out.line("s_mul_hi_u32 s57, s51, s46");
    out.line("s_mul_i32 s50, s49, s13");
    out.line("s_add_u32 s50, s50, s47");
    out.line("s_add_u32 s56, s56, s50");
    out.line("s_addc_u32 s57, s57, 0");
    out.line("s_add_u32 s56, s44, s56");
    out.line("s_addc_u32 s57, s45, s57");
    out.comment("s59 the factor a code is formed with (keys: the key scale; values: one), s[24:25] the clamp");
    out.line("s_bitcmp1_b32 s15, 5");
    out.line(&format!(
        "s_cselect_b32 s59, {:#010x}, 1.0",
        GEMMA4_FP8_KEY_SCALE.to_bits()
    ));
    out.line(&format!("s_mov_b32 s24, {:#010x}", (-448.0f32).to_bits()));
    out.line(&format!("s_mov_b32 s25, {:#010x}", 448.0f32.to_bits()));
    out.comment("v30 the lane's byte in its run of 32: the lane itself for keys, its value run's place for values");
    out.line("v_mov_b32 v30, v0");
    out.line("s_bitcmp1_b32 s15, 6");
    out.line("s_cbranch_scc0 .Ln_pool_placed");
    out.line("v_and_b32 v40, 15, v0");
    out.line("v_lshlrev_b32 v40, 1, v40");
    out.line("v_bfe_u32 v41, v0, 4, 1");
    out.line(&format!(
        "v_and_b32 v30, {:#x}, v0",
        !(GEMMA4_FP8_VALUE_RUN - 1)
    ));
    out.line("v_or3_b32 v30, v30, v40, v41");
    out.label(".Ln_pool_placed");
    for j in 0..layout.lanes() {
        out.line(&format!("s_cmp_ge_u32 {j}, s18"));
        out.line(&format!("s_cbranch_scc1 .Ln_c_done{j}"));
        out.line(&format!("v_mul_f32 v41, s59, v{}", layout.values + j));
        out.line("v_med3_num_f32 v42, v41, s24, s25");
        out.line("v_mul_f32 v43, 0, v41");
        out.line("v_add_f32 v42, v42, v43");
        out.line("v_cvt_pk_fp8_f32 v44, v42, v42");
        out.line(&format!(
            "global_store_b8 v30, v44, s[56:57] offset:{}",
            256 * j
        ));
        out.label(&format!(".Ln_c_done{j}"));
    }
    out.label(".Ln_pooled");
}

/// **The factor Gemma 4's FP8 cache holds a key at** (ADR-0050 amendment of 2026-12-07): a key is stored as the E4M3
/// code of `16 · k` and the attention multiplies each score by `1 / 16`, both exact. Gemma's keys are root-mean-square
/// normed heads times the file's `attn_k_norm` weight, so `|k| <= sqrt(W) · max |w|` (the 31B's files: at most 2.1),
/// and the factor lifts them out of E4M3's subnormal binades without reaching `448`; the backend admits the cache only
/// where every layer's bound times the factor stays below `448`.
pub const GEMMA4_FP8_KEY_SCALE: f32 = 16.0;

/// **Elements of one run of Gemma 4's FP8 value row** whose bytes the writer interleaves: a transposed load of 32
/// bytes as sixteen pairs hands lane `m` dimensions `m` and `m + 16` of the run.
pub const GEMMA4_FP8_VALUE_RUN: u32 = 32;

/// **Where the FP8 prompt's codes are written beside the tile** (flag bit 8, never with bit 7): each stored segment's
/// token is also quantized as `MxActivationFp8Maximum` and `MxActivationFp8` quantize the plain tile, bit for bit: the
/// token's largest magnitude over its halves widened back (`v_maximum_f32`, whose order moves no bit of a number), kept
/// from zero, its scale `max · (1/448)` stored as token `t`'s at `0x60`, and each half widened, times the scale's
/// `v_rcp_f32`, clamped to `±448` and rounded by `v_cvt_pk_fp8_f32` into the eight-bit tile at `0x50`, value `8q`'s code
/// at half the byte place of its half in the tile (a lane's codes in contraction order `0 .. 7`). The two words are the
/// rotary's, which a tile never has.
pub const NORM_CODES_FLAG: u32 = 8;

/// **The flag bit of a norm whose input is a pair's two partials** (the pair scaling series, 2026-12-12; the mixed
/// engine's `RmsRow` fold on Gemma 4's road): the input at `0x08` is this card's partial, and the block's next
/// [`NORM_BLOCK_BYTES`] hold the peer's received partial (`+0x00`) and its forms (`+0x08`: bit 0 this card's own
/// rounded to BF16, bit 1 the received stored as BF16, two bytes a value); each value the norm reads is `own + received`
/// in `f32`, the pair's all-reduce add with the same operands, so the norm answers the bits it answered over the sum.
/// Never beside bit 4 (the fold's words take the next block's place).
pub const NORM_FOLD_FLAG: u32 = 9;
/// The fold's words, past the norm's block: the received partial's address and its forms.
pub const NORM_FOLD_RECEIVED: u32 = NORM_BLOCK_BYTES;
pub const NORM_FOLD_FORMS: u32 = NORM_BLOCK_BYTES + 8;

/// The group segment's bytes before the eight waves' largest magnitudes: the sums and the tile's values.
const fn norm_maxima_at(layout: NormLayout) -> u32 {
    NORM_TILE_BYTES + 4 * layout.widest
}

/// **The token's largest magnitude, wave by wave** (flag bit 8): each lane's over its stored values rounded to half
/// precision and widened back, the wave's by the xor butterfly, each wave's into the group segment past the tile's
/// values; the barrier the tile's pass waits on publishes them.
fn norm_codes_maximum(out: &mut Source, layout: NormLayout) {
    out.line(&format!("s_bitcmp1_b32 s15, {NORM_CODES_FLAG}"));
    out.line("s_cbranch_scc0 .Ln_no_maximum");
    out.line("v_mov_b32 v24, 0");
    for j in 0..layout.lanes() {
        out.line(&format!("s_cmp_ge_u32 {j}, s18"));
        out.line(&format!("s_cbranch_scc1 .Ln_m_done{j}"));
        out.line(&format!("v_cvt_f16_f32 v25, v{}", layout.values + j));
        out.line("v_cvt_f32_f16 v25, v25");
        out.line("v_maximum_f32 v24, |v25|, v24");
        out.label(&format!(".Ln_m_done{j}"));
    }
    for mask in [1, 2, 4, 8, 16] {
        out.line(&format!(
            "ds_swizzle_b32 v25, v24 offset:swizzle(SWAP,{mask})"
        ));
        out.line("s_wait_dscnt 0x0");
        out.line("v_maximum_f32 v24, v25, v24");
    }
    out.line("v_and_b32 v4, 31, v0");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v4");
    out.line("s_and_saveexec_b32 s19, vcc_lo");
    out.line("v_lshrrev_b32 v3, 5, v0");
    out.line("v_lshlrev_b32 v3, 2, v3");
    out.line(&format!(
        "ds_store_b32 v3, v24 offset:{}",
        norm_maxima_at(layout)
    ));
    out.line("s_mov_b32 exec_lo, s19");
    out.label(".Ln_no_maximum");
}

/// **The token's scale and its reciprocal** (flag bit 8, after the tile's barrier): the eight waves' maxima folded and
/// kept from zero as `MxActivationFp8` keeps it, `v26` the scale `max · (1/448)` (lane zero stores it as token `t`'s),
/// `v27` its `v_rcp_f32`, `s28` and `s29` the clamp's `-448` and `448`.
fn norm_codes_scale(out: &mut Source, layout: NormLayout) {
    out.line(&format!("s_bitcmp1_b32 s15, {NORM_CODES_FLAG}"));
    out.line("s_cbranch_scc0 .Ln_scaled");
    out.line("v_mov_b32 v3, 0");
    for wave in 0..8 {
        out.line(&format!(
            "ds_load_b32 v{}, v3 offset:{}",
            40 + wave,
            norm_maxima_at(layout) + 4 * wave
        ));
    }
    out.line("s_wait_dscnt 0x0");
    out.line("v_mov_b32 v24, 0");
    for wave in 0..8 {
        out.line(&format!("v_maximum_f32 v24, v{}, v24", 40 + wave));
    }
    out.line("v_maximum_f32 v24, 0x0da24260, v24");
    out.line(&format!(
        "v_mul_f32 v26, {:#010x}, v24",
        (1.0f32 / 448.0).to_bits()
    ));
    out.line("v_rcp_f32 v27, v26");
    out.line(&format!("s_mov_b32 s28, {:#010x}", (-448.0f32).to_bits()));
    out.line(&format!("s_mov_b32 s29, {:#010x}", 448.0f32.to_bits()));
    out.line("v_cmp_eq_u32 vcc_lo, 0, v0");
    out.line("s_and_saveexec_b32 s19, vcc_lo");
    out.line("s_lshl_b32 s27, s61, 2");
    out.line("v_mov_b32 v3, s27");
    out.line("global_store_dword v3, v26, s[42:43]");
    out.line("s_mov_b32 exec_lo, s19");
    out.label(".Ln_scaled");
}

/// **A tile lane's eight codes** (flag bit 8): the lane's values `8q .. 8q + 7` in `v[32:39]` rounded to half precision
/// as the tile holds them, widened, multiplied by the reciprocal in `v27`, clamped by `s28` and `s29` (the IEEE
/// 754-2019 maximum and minimum, `MxActivationFp8`'s order of operands) and rounded by `v_cvt_pk_fp8_f32` into the
/// eight-bit tile at half the half tile's byte place `v31`. `v[52:62]` are clobbered (the weights, read by then).
fn norm_codes_eight(out: &mut Source, pass: u32) {
    out.line(&format!("s_bitcmp1_b32 s15, {NORM_CODES_FLAG}"));
    out.line(&format!("s_cbranch_scc0 .Ln_codes_passed{pass}"));
    for value in 0..8 {
        let (source, code) = (32 + value, 52 + value);
        out.line(&format!("v_cvt_f16_f32 v{code}, v{source}"));
        out.line(&format!("v_cvt_f32_f16 v{code}, v{code}"));
        out.line(&format!("v_mul_f32 v{code}, v27, v{code}"));
        out.line(&format!("v_maximum_f32 v{code}, s28, v{code}"));
        out.line(&format!("v_minimum_f32 v{code}, s29, v{code}"));
    }
    out.line("v_cvt_pk_fp8_f32 v60, v52, v53");
    out.line("v_cvt_pk_fp8_f32 v60, v54, v55 op_sel:[0,0,1]");
    out.line("v_cvt_pk_fp8_f32 v61, v56, v57");
    out.line("v_cvt_pk_fp8_f32 v61, v58, v59 op_sel:[0,0,1]");
    out.line("v_lshrrev_b32 v62, 1, v31");
    out.line("global_store_dwordx2 v62, v[60:61], s[40:41]");
    out.label(&format!(".Ln_codes_passed{pass}"));
}

/// The lane's weights, in both layouts: above every register the program's other stages hold while the weights are read.
const NORM_WEIGHTS: u32 = 52;
/// The group segment's words of the second norm's wave sums, past the first's.
pub const NORM_SECOND_SUMS: u32 = 32;
/// Where the stored segment passes to the tile in the group segment, past both norms' wave sums.
pub const NORM_TILE_BYTES: u32 = 64;

/// **One norm's loads issued, none waited on**: the lane's weights into `v[52:72]` where a weight is given and, where
/// `output` is given and the add flag is set, the output's values the add reads into `v[103:123]`. The caller waits once
/// for these and the values the norm reads, so the lane's loads are in flight together.
fn norm_fetch(
    out: &mut Source,
    layout: NormLayout,
    stage: &str,
    weight_address: &str,
    output: Option<&str>,
    weights: u32,
) {
    out.line("v_lshlrev_b32 v29, 2, v0");
    for j in 0..layout.lanes() {
        out.line(&format!("s_cmp_ge_u32 {j}, s18"));
        out.line(&format!("s_cbranch_scc1 .Ln_{stage}_fetched{j}"));
        out.line(&format!("s_cmp_eq_u64 {weight_address}, 0"));
        out.line(&format!("s_cbranch_scc1 .Ln_{stage}_no_weight{j}"));
        out.line(&format!(
            "global_load_dword v{}, v29, {weight_address} offset:{}",
            weights + j,
            1024 * j
        ));
        out.label(&format!(".Ln_{stage}_no_weight{j}"));
        if let Some(output) = output {
            out.line("s_bitcmp1_b32 s15, 0");
            out.line(&format!("s_cbranch_scc0 .Ln_{stage}_fetched{j}"));
            out.line(&format!(
                "global_load_dword v{}, v2, {output} offset:{}",
                layout.adds + j,
                1024 * j
            ));
        }
        out.label(&format!(".Ln_{stage}_fetched{j}"));
    }
}

/// **One norm's `r` into `v28`**: the squares of the lane's values (already in its registers) added in ascending
/// order, the wave's by the xor butterfly, the eight waves' through the group segment at `sums` by the fixed tree,
/// then `r = 1 / sqrt(sum / W + eps)`.
fn norm_reduce(out: &mut Source, layout: NormLayout, stage: &str, sums: u32, epsilon: &str) {
    let (sum, scratch) = (24, 25);
    out.line(&format!("v_mov_b32 v{sum}, 0"));
    for j in 0..layout.lanes() {
        let value = layout.values + j;
        out.line(&format!("s_cmp_ge_u32 {j}, s18"));
        out.line(&format!("s_cbranch_scc1 .Ln_{stage}_loaded{j}"));
        out.line(&format!("v_mul_f32 v{scratch}, v{value}, v{value}"));
        out.line(&format!("v_add_f32 v{sum}, v{sum}, v{scratch}"));
        out.label(&format!(".Ln_{stage}_loaded{j}"));
    }
    out.comment("the wave's sum by the xor butterfly, every lane the same value");
    for mask in [1, 2, 4, 8, 16] {
        out.line(&format!(
            "ds_swizzle_b32 v{scratch}, v{sum} offset:swizzle(SWAP,{mask})"
        ));
        out.line("s_wait_dscnt 0x0");
        out.line(&format!("v_add_f32 v{sum}, v{sum}, v{scratch}"));
    }
    out.comment("the eight waves' sums through the group segment, added by the fixed tree");
    out.line("v_lshrrev_b32 v3, 5, v0");
    out.line("v_and_b32 v4, 31, v0");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v4");
    out.line("s_and_saveexec_b32 s19, vcc_lo");
    out.line("v_lshlrev_b32 v3, 2, v3");
    out.line(&format!("ds_store_b32 v3, v{sum} offset:{sums}"));
    out.line("s_mov_b32 exec_lo, s19");
    barrier(out);
    out.line("v_mov_b32 v3, 0");
    for wave in 0..8 {
        out.line(&format!(
            "ds_load_b32 v{}, v3 offset:{}",
            26 + wave,
            sums + 4 * wave
        ));
    }
    out.line("s_wait_dscnt 0x0");
    out.line("v_add_f32 v26, v26, v27");
    out.line("v_add_f32 v28, v28, v29");
    out.line("v_add_f32 v30, v30, v31");
    out.line("v_add_f32 v32, v32, v33");
    out.line("v_add_f32 v26, v26, v28");
    out.line("v_add_f32 v30, v30, v32");
    out.line(&format!("v_add_f32 v{sum}, v26, v30"));
    out.comment("r = 1 / sqrt(sum / W + eps)");
    out.line("v_mov_b32 v26, s16");
    divide_f32(out, 27, sum, 26, [40, 41, 42, 43, 44]);
    out.line(&format!("v_add_f32 v27, {epsilon}, v27"));
    out.line("v_sqrt_f32 v27, v27");
    out.line("v_mov_b32 v26, 1.0");
    divide_f32(out, 28, 26, 27, [40, 41, 42, 43, 44]);
    out.comment("v29: the weight's byte offset (the lane's place in the segment)");
    out.line("v_lshlrev_b32 v29, 2, v0");
}

/// **One norm's values stored** (its weights and the output's values fetched by [`norm_fetch`]): each `(x · r) · w`
/// (`x · r` where the weight's address is 0); where `full`, added into the output under the add flag and multiplied by the scale where one is given.
fn norm_apply(
    out: &mut Source,
    layout: NormLayout,
    stage: &str,
    weight_address: &str,
    output: &str,
    full: bool,
    weights: u32,
) {
    for j in 0..layout.lanes() {
        let (value, weight) = (layout.values + j, weights + j);
        out.line(&format!("s_cmp_ge_u32 {j}, s18"));
        out.line(&format!("s_cbranch_scc1 .Ln_{stage}_done{j}"));
        out.line(&format!("v_mul_f32 v{value}, v{value}, v28"));
        out.line(&format!("s_cmp_eq_u64 {weight_address}, 0"));
        out.line(&format!("s_cbranch_scc1 .Ln_{stage}_unweighted{j}"));
        out.line(&format!("v_mul_f32 v{value}, v{value}, v{weight}"));
        out.label(&format!(".Ln_{stage}_unweighted{j}"));
        if full {
            out.line("s_bitcmp1_b32 s15, 0");
            out.line(&format!("s_cbranch_scc0 .Ln_{stage}_written{j}"));
            out.line(&format!(
                "v_add_f32 v{value}, v{}, v{value}",
                layout.adds + j
            ));
            out.label(&format!(".Ln_{stage}_written{j}"));
            out.line("s_cmp_eq_u32 s20, 0");
            out.line(&format!("s_cbranch_scc1 .Ln_{stage}_store{j}"));
            out.line(&format!("v_mul_f32 v{value}, s21, v{value}"));
            out.label(&format!(".Ln_{stage}_store{j}"));
        }
        out.line(&format!(
            "global_store_dword v2, v{value}, {output} offset:{}",
            1024 * j
        ));
        out.label(&format!(".Ln_{stage}_done{j}"));
    }
}

/// **A tile lane's eight values MXFP4-quantized as `MxQuantizeHalf` leaves them** (the W4A4 profile's activation of the
/// next product, folded into the tile's writer: the norm's flag bit 7, the gate's word at `0x24`). The lane holds values
/// `8q .. 8q + 7` of its row in `v[first : first + 7]` (binary32), so the four aligned lanes `4b .. 4b + 3` hold the
/// row's block `b` of 32: each value is narrowed as the plain tile narrows it (`v_cvt_f16_f32`) and widened back
/// exactly, the block's largest magnitude met across the four lanes (`row_xmask` 1 and 2, a maximum, so its order
/// moves no bit), and each value rounded by `mx_quantize::write`'s instructions in its order (the same NaN rule: the
/// IEEE 754-2019 maximum and minimum), then narrowed by `v_cvt_pk_rtz_f16_f32` into `v[packed : packed + 3]` in the
/// plain tile's slots `0, 2, 1, 3, 4, 6, 5, 7`. `v[temps : temps + 7]` are clobbered, and `vcc_lo`. Every lane of an
/// aligned four runs it or none does (a row's lanes are whole blocks).
fn mx_tile_eight(out: &mut Source, first: u32, temps: u32, packed: u32) {
    let (amax, up, down, y, half, one, two, sign) = (
        temps,
        temps + 1,
        temps + 2,
        temps + 3,
        temps + 4,
        temps + 5,
        temps + 6,
        temps + 7,
    );
    for index in 0..8 {
        out.line(&format!("v_cvt_f16_f32 v{amax}, v{}", first + index));
        out.line(&format!("v_cvt_f32_f16 v{}, v{amax}", first + index));
    }
    out.line(&format!("v_mov_b32 v{amax}, 0"));
    for index in 0..8 {
        out.line(&format!(
            "v_maximum_f32 v{amax}, |v{}|, v{amax}",
            first + index
        ));
    }
    for mask in [1, 2] {
        out.line(&format!(
            "v_maximum_f32 v{amax}, v{amax}, v{amax} row_xmask:{mask}"
        ));
    }
    out.comment(
        "the block's exponent, rounded to one mantissa bit; s = max(E - 129, -127), 2^s and 2^-s",
    );
    out.line(&format!("v_add_nc_u32 v{amax}, 0x200000, v{amax}"));
    out.line(&format!("v_bfe_u32 v{amax}, v{amax}, 23, 8"));
    out.line(&format!("v_subrev_nc_u32 v{amax}, 129, v{amax}"));
    out.line(&format!("v_max_i32 v{amax}, 0xffffff81, v{amax}"));
    out.line(&format!("v_add_nc_u32 v{up}, 127, v{amax}"));
    out.line(&format!("v_lshlrev_b32 v{up}, 23, v{up}"));
    out.line(&format!("v_sub_nc_u32 v{down}, 127, v{amax}"));
    out.line(&format!("v_lshlrev_b32 v{down}, 23, v{down}"));
    for index in 0..8 {
        let x = first + index;
        out.line(&format!("v_mul_f32 v{y}, v{down}, |v{x}|"));
        out.line(&format!("v_add_f32 v{half}, v{y}, v{y}"));
        out.line(&format!("v_rndne_f32 v{half}, v{half}"));
        out.line(&format!("v_mul_f32 v{half}, 0.5, v{half}"));
        out.line(&format!("v_rndne_f32 v{one}, v{y}"));
        out.line(&format!("v_mul_f32 v{two}, 0.5, v{y}"));
        out.line(&format!("v_rndne_f32 v{two}, v{two}"));
        out.line(&format!("v_add_f32 v{two}, v{two}, v{two}"));
        out.line(&format!("v_minimum_f32 v{two}, 0x40c00000, v{two}"));
        out.line(&format!("v_cmp_gt_f32 vcc_lo, 4.0, v{y}"));
        out.line(&format!("v_cndmask_b32 v{two}, v{two}, v{one}, vcc_lo"));
        out.line(&format!("v_cmp_gt_f32 vcc_lo, 2.0, v{y}"));
        out.line(&format!("v_cndmask_b32 v{two}, v{two}, v{half}, vcc_lo"));
        out.line(&format!("v_mul_f32 v{two}, v{up}, v{two}"));
        out.line(&format!("v_and_b32 v{sign}, 0x80000000, v{x}"));
        out.line(&format!("v_cmp_neq_f32 vcc_lo, 0, v{two}"));
        out.line(&format!("v_cndmask_b32 v{sign}, 0, v{sign}, vcc_lo"));
        out.line(&format!("v_or_b32 v{x}, v{two}, v{sign}"));
    }
    out.comment("narrowed exactly in the plain tile's slots: (0, 2), (1, 3), (4, 6), (5, 7)");
    for (pair, (low, high)) in [(0, 2), (1, 3), (4, 6), (5, 7)].into_iter().enumerate() {
        out.line(&format!(
            "v_cvt_pk_rtz_f16_f32 v{}, v{}, v{}",
            packed + pair as u32,
            first + low,
            first + high
        ));
    }
}

/// **The GELU-tanh gate**, one lane a value: `out = gelu(g) · u` with `gelu(x) = 0.5 · x · (1 + tanh(y))` computed as
/// its equal `x / (1 + e)`, `y = √(2/π) · (x + 0.044715 · x³)` in binary32 and `e = 2^(−2·log2(e)·y)` by
/// `v_exp_f32`, the quotient IEEE's: no cancellation on either side of zero. Value `i`'s other operand is element
/// `(i >> s) · stride + (i & (2^s − 1))`: the per-layer input of one layer, a row's 256 values `stride` apart (a shift
/// of 31 and a stride of 0 read the operand whole). Kernel arguments: the output (`0x00`, 0 where only the tile is
/// read: no binary32 value is stored), the gate (`0x08`), the
/// other operand (`0x10`), the count (`0x18`), the shift `s` (`0x1c`), the stride (`0x20`), the half-precision
/// tile's address or 0 (`0x28`), the workgroups a row `n` (`0x30`) and `⌈2³² / n⌉` or 0 where `n` is one (`0x34`).
///
/// **Where a tile is given, the gate also writes the next product's activation**, as the norm does: the output's rows
/// are `256 · n` wide, a workgroup's values one row's, each value rounded by `v_cvt_f16_f32` at its place in
/// `PrefillHalf`'s tile (row `t` the tile's token `t`), passed through the group segment so that one lane writes
/// eight neighbours; where the word at `0x24` is nonzero, its halves MXFP4-quantized as `MxQuantizeHalf` leaves them
/// ([`mx_tile_eight`]).
pub fn gelu_gate() -> String {
    let mut out = Source::new(
        "gemma4_gelu_gate_gfx1201_v1.s",
        "Project-owned gfx1201 GELU-tanh gate of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one lane a value, out = (g / (1 + e)) * u in binary32 with u read at (i >> s) * stride + (i & (2^s - 1)), the tanh GELU's equal form, y = sqrt(2/pi) * (g + 0.044715 * g^3), e = v_exp_f32(-2 log2(e) y), the quotient by the IEEE division; denormals kept.",
    );
    out.comment(
        "s[4:5] out, s[6:7] gate, s[8:9] other, s10 count, s11 the other's shift, s14 its stride",
    );
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[8:11], s[0:1], 0x10");
    out.line("s_load_dword s14, s[0:1], 0x20");
    out.comment("s[22:23] the tile, s24 the workgroups a row, s25 the reciprocal of them");
    out.line("s_load_dwordx2 s[22:23], s[0:1], 0x28");
    out.line("s_load_dwordx2 s[24:25], s[0:1], 0x30");
    out.comment("s16 the tile's MXFP4 quantization (nonzero) or the plain halves");
    out.line("s_load_dword s16, s[0:1], 0x24");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_lshl_b32 s12, ttmp9, 8");
    out.line("v_add_nc_u32 v1, s12, v0");
    out.line("v_cmp_gt_u32 vcc_lo, s10, v1");
    out.line("s_and_saveexec_b32 s13, vcc_lo");
    out.line("s_cbranch_execz .Lg_end");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.comment("the other operand's element: (i >> s) * stride + (i & (2^s - 1))");
    out.line("s_lshl_b32 s15, 1, s11");
    out.line("s_sub_u32 s15, s15, 1");
    out.line("v_lshrrev_b32 v20, s11, v1");
    out.line("v_mul_lo_u32 v20, v20, s14");
    out.line("v_and_b32 v21, s15, v1");
    out.line("v_add_nc_u32 v20, v20, v21");
    out.line("v_lshlrev_b32 v20, 2, v20");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("global_load_dword v4, v20, s[8:9]");
    out.line("s_wait_loadcnt 0x0");
    out.comment("y = sqrt(2/pi) * (x + 0.044715 * x^3)");
    out.line("v_mul_f32 v5, v3, v3");
    out.line("v_mul_f32 v5, v5, v3");
    out.line("v_mul_f32 v5, 0x3d372713, v5");
    out.line("v_add_f32 v5, v3, v5");
    out.line("v_mul_f32 v5, 0x3f4c422a, v5");
    out.comment("x / (1 + 2^(-2 log2(e) y))");
    out.line("v_mul_f32 v7, 0xc038aa3b, v5");
    out.line("v_exp_f32 v7, v7");
    out.line("v_add_f32 v9, 1.0, v7");
    divide_f32(&mut out, 10, 3, 9, [11, 12, 13, 14, 15]);
    out.line("v_mul_f32 v3, v10, v4");
    out.comment("the binary32 output, where one is named");
    out.line("s_cmp_eq_u64 s[4:5], 0");
    out.line("s_cbranch_scc1 .Lg_stored");
    out.line("global_store_dword v2, v3, s[4:5]");
    out.label(".Lg_stored");
    out.comment("the tile: lane q of the first 32 converts values 8q .. 8q + 7 of the workgroup's");
    out.line("s_cmp_eq_u64 s[22:23], 0");
    out.line("s_cbranch_scc1 .Lg_end");
    out.line("v_lshlrev_b32 v22, 2, v0");
    out.line("ds_store_b32 v22, v3");
    barrier(&mut out);
    out.line("v_cmp_gt_u32 vcc_lo, 32, v0");
    out.line("s_and_saveexec_b32 s13, vcc_lo");
    out.line("s_cbranch_execz .Lg_end");
    out.line("v_lshlrev_b32 v22, 5, v0");
    out.line("ds_load_b128 v[24:27], v22");
    out.line("ds_load_b128 v[28:31], v22 offset:16");
    out.comment("row t = wg / n, its step u = wg - t n; t's place (t >> 4) * 8192 n + (t & 15) * 16, the step's 2 u * 4096");
    out.line("s_mov_b32 s26, ttmp9");
    out.line("s_cmp_eq_u32 s25, 0");
    out.line("s_cbranch_scc1 .Lg_row");
    out.line("s_mul_hi_u32 s26, ttmp9, s25");
    out.label(".Lg_row");
    out.line("s_mul_i32 s27, s26, s24");
    out.line("s_sub_u32 s27, ttmp9, s27");
    out.line("s_lshl_b32 s27, s27, 13");
    out.line("s_lshr_b32 s28, s26, 4");
    out.line("s_lshl_b32 s29, s24, 13");
    out.line("s_mul_i32 s28, s28, s29");
    out.line("s_add_u32 s27, s27, s28");
    out.line("s_and_b32 s28, s26, 15");
    out.line("s_lshl_b32 s28, s28, 4");
    out.line("s_add_u32 s27, s27, s28");
    out.comment(
        "value 8q's place in the step: (q >> 4) * 4096 + ((q >> 1) & 7) * 512 + (q & 1) * 256",
    );
    out.line("v_lshrrev_b32 v23, 4, v0");
    out.line("v_lshlrev_b32 v23, 12, v23");
    out.line("v_bfe_u32 v32, v0, 1, 3");
    out.line("v_lshl_add_u32 v23, v32, 9, v23");
    out.line("v_and_b32 v32, 1, v0");
    out.line("v_lshl_add_u32 v23, v32, 8, v23");
    out.line("v_add_nc_u32 v23, s27, v23");
    out.line("s_wait_dscnt 0x0");
    out.comment("s16 nonzero: the tile's halves MXFP4-quantized as MxQuantizeHalf leaves them");
    out.line("s_cmp_lg_u32 s16, 0");
    out.line("s_cbranch_scc1 .Lg_tile_mx");
    out.comment("within a lane the eight values in the order 0, 2, 1, 3, 4, 6, 5, 7, as PrefillHalf stores them");
    for (slot, source) in [24, 26, 25, 27, 28, 30, 29, 31].into_iter().enumerate() {
        out.line(&format!("v_cvt_f16_f32 v{}, v{source}", 32 + slot));
    }
    for pair in 0..4 {
        out.line(&format!(
            "v_pack_b32_f16 v{}, v{}, v{}",
            24 + pair,
            32 + 2 * pair,
            33 + 2 * pair
        ));
    }
    out.line("s_branch .Lg_tile_store");
    out.label(".Lg_tile_mx");
    mx_tile_eight(&mut out, 24, 32, 24);
    out.label(".Lg_tile_store");
    out.line("global_store_dwordx4 v23, v[24:27], s[22:23]");
    out.label(".Lg_end");
    out.line("s_endpgm");
    out.finish()
}

/// Threads of the gather's and the scaled sum's workgroups: the sum one lane a value, the gather one lane an element of
/// a 256-value step.
pub const ELEMENT_THREADS: u32 = 256;

/// **A `Q6_K` table's rows gathered by token** (`gemma4-gather`): one workgroup a row, one lane an element of each
/// 256-value step, `((d · f32(sc)) · f32(q − 32)) · scale` in binary32 (the CPU's `dequantize_q6k` and the engine's scale
/// after it). Kernel arguments: the binary32 rows (`0x00`), the table (`0x08`, row-major 210-byte steps), the tokens
/// (`0x10`, `u32`), the scale (`0x18`), the steps a row (`0x1c`), the table's rows (`0x20`), the table's group shift
/// (`0x24`: zero row-major; `g` the interleaved layout, rows in groups of `2^g` whose steps lie together, step `k` of row
/// `t` at `((t >> g) · S · 2^g + k · 2^g + (t mod 2^g)) · 210`). A token at or past the table's rows reads nothing and
/// writes a row of NaN (the host refuses such a token before it dispatches).
pub fn gather() -> String {
    let mut out = Source::new(
        "gemma4_gather_gfx1201_v1.s",
        "Project-owned gfx1201 gather of Gemma 4's Q6_K tables (ADR-0016 amendment of 2026-12-02, slice 5): one workgroup a token's row, one lane an element of each 256-value step, value ((d * f32(sc)) * f32(q - 32)) * scale in binary32, every product rounded once; the CPU oracle's dequantize_q6k and the engine's scale bit for bit, denormals kept; a token past the table's rows reads nothing and writes a NaN row.",
    );
    out.comment(
        "s[4:5] out, s[6:7] table, s[8:9] tokens, s10 scale, s11 steps, s20 the table's rows, s21 its group shift",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[20:21], s[0:1], 0x20");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_lshl_b32 s12, ttmp9, 2");
    out.line("s_load_dword s13, s[8:9], s12");
    out.line("s_mul_i32 s14, s11, 210");
    out.line("s_wait_kmcnt 0x0");
    out.comment(
        "s15: the token's row in the table; s16: the row's first value in the output, in bytes",
    );
    out.comment("(t >> g) * S * 210 << g, then (t mod 2^g) * 210; s23 the bytes between two of the row's steps");
    out.line("s_lshr_b32 s15, s13, s21");
    out.line("s_mul_i32 s15, s15, s14");
    out.line("s_lshl_b32 s15, s15, s21");
    out.line("s_lshl_b32 s22, 1, s21");
    out.line("s_add_i32 s22, s22, -1");
    out.line("s_and_b32 s22, s13, s22");
    out.line("s_mul_i32 s22, s22, 210");
    out.line("s_add_u32 s15, s15, s22");
    out.line("s_lshl_b32 s23, 210, s21");
    out.line("s_mul_i32 s16, ttmp9, s11");
    out.line("s_lshl_b32 s16, s16, 10");
    out.comment(
        "v2 half, v3 lane, v4 quarter: the element's ql byte, qh byte and scale byte, the shifts",
    );
    out.line("v_lshrrev_b32 v2, 7, v0");
    out.line("v_and_b32 v3, 31, v0");
    out.line("v_bfe_u32 v4, v0, 5, 2");
    out.comment("v5 = half*64 + lane + 32*(quarter & 1): the ql byte");
    out.line("v_and_b32 v5, 1, v4");
    out.line("v_lshlrev_b32 v5, 5, v5");
    out.line("v_lshl_add_u32 v5, v2, 6, v5");
    out.line("v_add_nc_u32 v5, v5, v3");
    out.comment("v6 = 128 + half*32 + lane: the qh byte");
    out.line("v_lshl_add_u32 v6, v2, 5, v3");
    out.line("v_add_nc_u32 v6, 0x80, v6");
    out.comment("v7 = 192 + half*8 + lane/16 + 2*quarter: the scale byte");
    out.line("v_lshrrev_b32 v7, 4, v3");
    out.line("v_lshl_add_u32 v7, v2, 3, v7");
    out.line("v_lshl_add_u32 v7, v4, 1, v7");
    out.line("v_add_nc_u32 v7, 0xc0, v7");
    out.comment("v8: the nibble shift 4*(quarter >> 1); v9: the pair shift 2*quarter");
    out.line("v_lshrrev_b32 v8, 1, v4");
    out.line("v_lshlrev_b32 v8, 2, v8");
    out.line("v_lshlrev_b32 v9, 1, v4");
    out.comment("v10: the lane's output byte offset of the first step");
    out.line("v_lshlrev_b32 v10, 2, v0");
    out.line("v_add_nc_u32 v10, s16, v10");
    out.line("s_mov_b32 s17, 0");
    out.comment("a token past the table's rows: a NaN row, nothing read");
    out.line("s_cmp_lt_u32 s13, s20");
    out.line("s_cbranch_scc1 .Lg_step");
    out.line(&format!("v_mov_b32 v19, {QUIET_NAN:#010x}"));
    out.label(".Lg_nan");
    out.line("global_store_dword v10, v19, s[4:5]");
    out.line("v_add_nc_u32 v10, 0x400, v10");
    out.line("s_add_u32 s17, s17, 1");
    out.line("s_cmp_lt_u32 s17, s11");
    out.line("s_cbranch_scc1 .Lg_nan");
    out.line("s_endpgm");
    out.label(".Lg_step");
    out.line("s_mul_i32 s18, s17, s23");
    out.line("s_add_u32 s18, s18, s15");
    out.line("v_add_nc_u32 v11, s18, v5");
    out.line("v_add_nc_u32 v12, s18, v6");
    out.line("v_add_nc_u32 v13, s18, v7");
    out.line("v_mov_b32 v14, s18");
    out.line("global_load_u8 v15, v11, s[6:7]");
    out.line("global_load_u8 v16, v12, s[6:7]");
    out.line("global_load_i8 v17, v13, s[6:7]");
    out.line("global_load_u16 v18, v14, s[6:7] offset:208");
    out.line("s_wait_loadcnt 0x0");
    out.comment("q = ((ql >> nibble) & 15) | (((qh >> pair) & 3) << 4), less 32");
    out.line("v_lshrrev_b32 v15, v8, v15");
    out.line("v_and_b32 v15, 15, v15");
    out.line("v_lshrrev_b32 v16, v9, v16");
    out.line("v_and_b32 v16, 3, v16");
    out.line("v_lshl_or_b32 v15, v16, 4, v15");
    out.line("v_subrev_nc_u32 v15, 32, v15");
    out.line("v_cvt_f32_i32 v15, v15");
    out.line("v_cvt_f32_i32 v17, v17");
    out.line("v_cvt_f32_f16 v18, v18");
    out.comment("((d * sc) * q) * scale");
    out.line("v_mul_f32 v19, v18, v17");
    out.line("v_mul_f32 v19, v19, v15");
    out.line("v_mul_f32 v19, s10, v19");
    out.line("global_store_dword v10, v19, s[4:5]");
    out.line("v_add_nc_u32 v10, 0x400, v10");
    out.line("s_add_u32 s17, s17, 1");
    out.line("s_cmp_lt_u32 s17, s11");
    out.line("s_cbranch_scc1 .Lg_step");
    out.line("s_endpgm");
    out.finish()
}

/// Threads of the interleave's workgroup: one lane a 256-value step of its row, the row's steps taken 64 at a time.
pub const INTERLEAVE_THREADS: u32 = 64;

/// Rows a group of the interleaved layout holds together: the dense engine's resident layout's (`resident::INTERLEAVE`).
pub const INTERLEAVE_GROUP_ROWS: u32 = 32;

/// Bytes of one 256-value step of a `Q4_0` row: eight 18-byte blocks, moved as nine sixteen-byte quads.
pub const INTERLEAVE_STEP_BYTES: u32 = 144;

/// Halfwords the interleave moves at a time on its halfword road (a step of another width, a `Q6_K` row's 210 bytes,
/// which lie two-byte aligned): a step's bytes are a whole number of these runs.
pub const INTERLEAVE_HALFWORD_RUN: u32 = 15;

/// The interleave's mode word that measures a `BF16` plane's magnitudes instead of moving it ([`interleave`]).
pub const INTERLEAVE_MEASURE: u32 = 2;

/// Bytes of the `BF16` step the measuring mode reads: 256 values, moved in as thirty-two quads.
pub const INTERLEAVE_MEASURE_STEP_BYTES: u32 = 512;

/// The interleave's mode word that narrows a `BF16` plane to its half-precision copy in place ([`interleave`]).
pub const INTERLEAVE_NARROW: u32 = 3;

/// Where the narrowing mode reads its scale, `2^k`'s single-precision bits ([`interleave`]).
pub const INTERLEAVE_SCALE_ARGUMENT: u32 = 0x1c;

/// **A plane's rows copied into the interleaved layout, or as they lie** (`gemma4-interleave`): one workgroup a row `r`,
/// one lane a step `k` of it, the step's `B` bytes moved by loads and stores alone, so every bit is kept: a `Q4_0` step
/// (`B` = 144) as nine sixteen-byte quads, any other (`B` a whole number of [`INTERLEAVE_HALFWORD_RUN`] halfwords, a
/// `Q6_K` step's 210) as runs of halfwords. The source is row-major, step `k` of row `r` at `(r · S + k) · B`; the
/// destination is the same where the mode word is zero, and the dense engine's interleaved layout where it is one, rows
/// in groups of [`INTERLEAVE_GROUP_ROWS`] whose steps lie together: `((r / 32) · S · 32 + k · 32 + r mod 32) · B`.
/// **Mode two measures a `BF16` plane** ([`INTERLEAVE_MEASURE`], a 512-byte step, 2026-12-16): nothing is moved; each
/// lane takes the packed sixteen-bit maximum of `|bits|` (the sign cleared) over its steps' values, a magnitude's order,
/// and stores the dword at the destination's `4 · (64 · r + lane)`, so the host reads a plane's largest magnitude (and
/// any infinity or NaN, past `0x7f80`) without reading the plane. **Mode three narrows a `BF16` plane in place**
/// ([`INTERLEAVE_NARROW`], the half copy of 2026-12-16): each 512-byte step of the resident `BF16` order (value `e` at
/// `256h + 16g` in the lane order `0, 2, 1, 3, 4, 6, 5, 7`) becomes the `F16` product's row-major step, each value `w`
/// written as `w · 2^k` narrowed toward zero, exactly the half value the `BF16` product forms in its tile (the same
/// multiply, the same conversion, single-precision denormals flushed as that product's float mode flushes them), so the
/// `F16` product over the copy at the same scale answers its bits. Kernel arguments: the destination (`0x00`), the
/// source (`0x08`), the steps a row `S` (`0x10`), the mode (`0x14`), the step's bytes `B` (`0x18`), the narrowing's
/// scale (`0x1c`). A plane's bytes are below 2^32, and its steps below 2^24.
pub fn interleave() -> String {
    let mut out = Source::new(
        "gemma4_interleave_gfx1201_v1.s",
        "Project-owned gfx1201 copy of a Q4_0 or Q6_K plane into the interleaved layout (rows in groups of 32 whose 256-value steps lie together) or as it lies: one workgroup a row, one lane a step moved by loads and stores alone, a 144-byte step as nine 16-byte quads and any other as runs of halfwords.",
    );
    out.comment(
        "s[4:5] destination, s[6:7] source, s8 steps a row, s9 the mode (0 as it lies), s16 a step's bytes",
    );
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[8:9], s[0:1], 0x10");
    out.line("s_load_dword s16, s[0:1], 0x18");
    out.comment("s18 the narrowing's scale");
    out.line(&format!(
        "s_load_dword s18, s[0:1], {INTERLEAVE_SCALE_ARGUMENT:#x}"
    ));
    out.line("s_wait_kmcnt 0x0");
    out.comment("s10 the row; s11 its first step in the source; s12 its first step in the destination, s14 the steps");
    out.comment("between two of its steps there");
    out.line("s_mov_b32 s10, ttmp9");
    out.line("s_mul_i32 s11, s10, s8");
    out.line("s_mov_b32 s12, s11");
    out.line("s_mov_b32 s14, 1");
    out.line("s_cmp_eq_u32 s9, 1");
    out.line("s_cbranch_scc0 .Li_placed");
    out.line(&format!(
        "s_lshr_b32 s12, s10, {}",
        INTERLEAVE_GROUP_ROWS.ilog2()
    ));
    out.line("s_mul_i32 s12, s12, s8");
    out.line(&format!(
        "s_lshl_b32 s12, s12, {}",
        INTERLEAVE_GROUP_ROWS.ilog2()
    ));
    out.line(&format!(
        "s_and_b32 s13, s10, {}",
        INTERLEAVE_GROUP_ROWS - 1
    ));
    out.line("s_add_u32 s12, s12, s13");
    out.line(&format!("s_mov_b32 s14, {INTERLEAVE_GROUP_ROWS}"));
    out.label(".Li_placed");
    out.comment("v1 the lane's step; v132 the measuring mode's packed maximum");
    out.line("v_mov_b32 v1, v0");
    out.line("v_mov_b32 v132, 0");
    out.label(".Li_step");
    out.line("v_cmp_gt_u32 vcc_lo, s8, v1");
    out.line("s_and_saveexec_b32 s15, vcc_lo");
    out.line("s_cbranch_execz .Li_end");
    out.comment("v2 the step's source bytes, v3 its destination bytes");
    out.line("v_add_nc_u32 v2, s11, v1");
    out.line("v_mul_u32_u24 v2, s16, v2");
    out.line("v_mul_u32_u24 v3, s14, v1");
    out.line("v_add_nc_u32 v3, s12, v3");
    out.line("v_mul_u32_u24 v3, s16, v3");
    out.line(&format!("s_cmp_eq_u32 s9, {INTERLEAVE_MEASURE}"));
    out.line("s_cbranch_scc1 .Li_measure");
    out.line(&format!("s_cmp_eq_u32 s9, {INTERLEAVE_NARROW}"));
    out.line("s_cbranch_scc1 .Li_narrow");
    out.line(&format!("s_cmp_eq_u32 s16, {INTERLEAVE_STEP_BYTES}"));
    out.line("s_cbranch_scc0 .Li_halfwords");
    let quads = INTERLEAVE_STEP_BYTES / 16;
    for quad in 0..quads {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v2, s[6:7] offset:{}",
            4 + 4 * quad,
            7 + 4 * quad,
            16 * quad
        ));
    }
    out.line("s_wait_loadcnt 0x0");
    for quad in 0..quads {
        out.line(&format!(
            "global_store_dwordx4 v3, v[{}:{}], s[4:5] offset:{}",
            4 + 4 * quad,
            7 + 4 * quad,
            16 * quad
        ));
    }
    out.line("s_branch .Li_next");
    out.comment("another step's width: runs of halfwords, s17 the bytes moved so far");
    out.label(".Li_halfwords");
    out.line("s_mov_b32 s17, 0");
    out.label(".Li_run");
    for half in 0..INTERLEAVE_HALFWORD_RUN {
        out.line(&format!(
            "global_load_u16 v{}, v2, s[6:7] offset:{}",
            4 + half,
            2 * half
        ));
    }
    out.line("s_wait_loadcnt 0x0");
    for half in 0..INTERLEAVE_HALFWORD_RUN {
        out.line(&format!(
            "global_store_short v3, v{}, s[4:5] offset:{}",
            4 + half,
            2 * half
        ));
    }
    out.line(&format!(
        "v_add_nc_u32 v2, {}, v2",
        2 * INTERLEAVE_HALFWORD_RUN
    ));
    out.line(&format!(
        "v_add_nc_u32 v3, {}, v3",
        2 * INTERLEAVE_HALFWORD_RUN
    ));
    out.line(&format!(
        "s_add_u32 s17, s17, {}",
        2 * INTERLEAVE_HALFWORD_RUN
    ));
    out.line("s_cmp_lt_u32 s17, s16");
    out.line("s_cbranch_scc1 .Li_run");
    out.line("s_branch .Li_next");
    out.comment("a BF16 step's magnitudes: thirty-two quads, every halfword's sign cleared, one packed maximum");
    out.label(".Li_measure");
    let quads = INTERLEAVE_MEASURE_STEP_BYTES / 16;
    for quad in 0..quads {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v2, s[6:7] offset:{}",
            4 + 4 * quad,
            7 + 4 * quad,
            16 * quad
        ));
    }
    out.line("s_wait_loadcnt 0x0");
    for word in 0..4 * quads {
        out.line(&format!("v_and_b32 v{0}, 0x7fff7fff, v{0}", 4 + word));
        out.line(&format!("v_pk_max_u16 v132, v132, v{}", 4 + word));
    }
    out.line("s_branch .Li_next");
    out.comment("a BF16 step narrowed in place: single-precision denormals flushed, as the BF16 product's float mode");
    out.label(".Li_narrow");
    out.line("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 2), 0");
    for quad in 0..quads {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v2, s[6:7] offset:{}",
            4 + 4 * quad,
            7 + 4 * quad,
            16 * quad
        ));
    }
    out.line("s_wait_loadcnt 0x0");
    for quad in 0..quads {
        let word = 4 + 4 * quad;
        out.comment("words (0, 2) (1, 3) (4, 6) (5, 7) become (0, 1) (2, 3) (4, 5) (6, 7)");
        for pair in [0, 2] {
            let (first, second) = (word + pair, word + pair + 1);
            out.line(&format!("v_lshlrev_b32 v134, 16, v{first}"));
            out.line(&format!("v_lshlrev_b32 v135, 16, v{second}"));
            out.line(&format!("v_and_b32 v136, 0xffff0000, v{first}"));
            out.line(&format!("v_and_b32 v137, 0xffff0000, v{second}"));
            for scratch in 134..138 {
                out.line(&format!("v_mul_f32 v{scratch}, s18, v{scratch}"));
            }
            out.line(&format!("v_cvt_pk_rtz_f16_f32 v{first}, v134, v135"));
            out.line(&format!("v_cvt_pk_rtz_f16_f32 v{second}, v136, v137"));
        }
    }
    for quad in 0..quads {
        let (group, half) = (quad % 16, quad / 16);
        out.line(&format!(
            "global_store_dwordx4 v3, v[{}:{}], s[4:5] offset:{}",
            4 + 4 * quad,
            7 + 4 * quad,
            32 * group + 16 * half
        ));
    }
    out.label(".Li_next");
    out.line("s_mov_b32 exec_lo, s15");
    out.line(&format!("v_add_nc_u32 v1, {INTERLEAVE_THREADS}, v1"));
    out.line("s_branch .Li_step");
    out.label(".Li_end");
    out.line(&format!("s_cmp_eq_u32 s9, {INTERLEAVE_MEASURE}"));
    out.line("s_cbranch_scc0 .Li_done");
    out.comment("every lane's maximum, at 4 (64 r + lane): the whole wave again");
    out.line("s_mov_b32 exec_lo, s15");
    out.line(&format!(
        "s_lshl_b32 s13, s10, {}",
        INTERLEAVE_THREADS.ilog2()
    ));
    out.line("v_add_nc_u32 v133, s13, v0");
    out.line("v_lshlrev_b32 v133, 2, v133");
    out.line("global_store_dword v133, v132, s[4:5]");
    out.label(".Li_done");
    out.line("s_endpgm");
    out.finish()
}

/// **A scaled sum** (`gemma4-scale-add`): `out[i] = (x[i] + y[i]) · s`, or `x[i] · s` where the add flag is clear, in
/// binary32 (the engine's per-layer input: the projection's `hidden^−½` before its norm, and `(normed + table) · 2^−½`).
/// Kernel arguments: out (`0x00`), x (`0x08`), y (`0x10`), the count (`0x18`), s (`0x1c`), the add flag (`0x20`).
pub fn scale_add() -> String {
    let mut out = Source::new(
        "gemma4_scale_add_gfx1201_v1.s",
        "Project-owned gfx1201 scaled sum of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one lane a value, out = (x + y) * s, or x * s without the add, in binary32 with each operation rounded once; the CPU oracle's bits, denormals kept.",
    );
    out.comment("s[4:5] out, s[6:7] x, s[8:9] y, s10 count, s11 s, s12 add");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s12, s[0:1], 0x20");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_lshl_b32 s13, ttmp9, 8");
    out.line("v_add_nc_u32 v1, s13, v0");
    out.line("v_cmp_gt_u32 vcc_lo, s10, v1");
    out.line("s_and_saveexec_b32 s14, vcc_lo");
    out.line("s_cbranch_execz .Ls_end");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("s_cmp_eq_u32 s12, 0");
    out.line("s_cbranch_scc1 .Ls_scale");
    out.line("global_load_dword v4, v2, s[8:9]");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_add_f32 v3, v3, v4");
    out.label(".Ls_scale");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_mul_f32 v3, s11, v3");
    out.line("global_store_dword v2, v3, s[4:5]");
    out.label(".Ls_end");
    out.line("s_endpgm");
    out.finish()
}
