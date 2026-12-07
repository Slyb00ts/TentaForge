// =============================================================================
// File: lone_row_q4k.rs
// Description: The Q4_K product of a lone decode row (plan role 23, ADR-0050 amendment of 2026-12-07): a row's 256-value steps split over the waves of its workgroup, each lane eight values of each of its wave's steps in a fixed f32 order, the lanes summed by the xor tree 16, 8, 4, 2, 1 and the waves by a fixed pairwise tree.
// Example: kernel-forge gemm-q4-lone backends/amd/asm/q4_lone_row_gfx1201_v1.s
// =============================================================================

//! **The order** (the definition the AMD backend's `lone_row_device_tests::lone_row_q4k_definition` writes on the host):
//!
//! - [`WAVES_PER_ROW`] wave32s a weight row, [`ROWS_PER_GROUP`] rows a workgroup; wave `w` of a row takes the row's
//!   steps `w`, `w + W`, `w + 2W`, … (`W` the waves a row), so the row's steps are split across its waves;
//! - lane `l` takes sub-block `l / 4` of each of its wave's steps, values `8 (l mod 4)` to `8 (l mod 4) + 7`, so value
//!   `j` of the lane's step is element `8l + j` of the step; its eight codes are one `dwordx2` (the low nibbles of an
//!   even sub-block, the high of an odd one), so a row's 128 code bytes are read contiguously;
//! - the step's 16-byte header (`d`, `dmin`, the twelve bytes of six-bit scales and minimums) is one scalar load;
//! - its eight activations are one `dwordx4`, halves in the lane order the half rows are written in (positions
//!   `0, 2, 1, 3, 4, 6, 5, 7`): from the flat half row (`HalfFlat`, `SiluHalfFlat`) at `16 l` bytes into the step's
//!   512, or from token zero of the sixteen-token tile (`RmsBatched`'s half form) at `256 l` into the step's 8 KiB;
//! - each weight is `fma(d·sc, q, −dmin·m)` in `f32` (`d·sc` and `dmin·m` products of a half and an integer below 64,
//!   exact), and the lane's sum is `fma(w, x, acc)` from `+0.0`, its values ascending, its wave's steps ascending;
//! - a wave's 32 lane sums are added by the xor tree 16, 8, 4, 2, 1; the row's `W` wave sums by the pairwise tree
//!   (`(s0 + s1) + (s2 + s3)` for four), and the row's first wave writes it, adding what the output holds where the
//!   product accumulates;
//! - a wave issues the loads of its first [`DEPTH`] steps before it computes any, and each step's computation is
//!   preceded by the loads of the step `DEPTH - 1` after it.
//!
//! The kernel descriptor flushes `f32` denormals (`0xe00c_…`, as every program of this backend): a value the host
//! definition keeps below `f32`'s least normal is zero here.

use crate::asm::Source;

/// Bytes of one `Q4_K` block of 256 values.
const BLOCK_BYTES: usize = 144;
/// Rows a workgroup answers.
pub const ROWS_PER_GROUP: usize = 2;
/// Waves a row's steps are split over (a power of two).
pub const WAVES_PER_ROW: usize = 2;
/// Steps a wave has in flight.
pub const DEPTH: usize = 4;

/// The first header scalar of a register set.
const fn header(set: usize) -> usize {
    40 + 4 * set
}

/// The two code registers of a set.
const fn codes(set: usize) -> usize {
    42 + 6 * set
}

/// The four activation registers of a set.
const fn activations(set: usize) -> usize {
    44 + 6 * set
}

/// The program reading its activations from the flat half row (`tile_column` false) or from token zero of the
/// sixteen-token tile (`tile_column` true).
#[must_use]
pub fn write(tile_column: bool) -> String {
    write_shaped(tile_column, WAVES_PER_ROW, DEPTH)
}

/// [`write`] with `waves` a row (a power of two, at most eight) and `depth` steps in flight (two to six). Private: the
/// emitted programs are [`write`]'s shape alone, which `--check` holds to the host's constants.
fn write_shaped(tile_column: bool, waves: usize, depth: usize) -> String {
    assert!(waves.is_power_of_two() && waves <= 8 && (2..=6).contains(&depth));
    let (file, layout) = if tile_column {
        (
            "q4_lone_row_c_gfx1201_v1.s",
            "token zero of the sixteen-token half tile the normalization writes",
        )
    } else {
        (
            "q4_lone_row_gfx1201_v1.s",
            "the flat half row the conversions write",
        )
    };
    let description = format!(
        "gfx1201 Q4_K product of a lone decode row (plan role 23, ADR-0050 amendment of 2026-12-07) over {layout}: {waves} waves a row, wave w its steps w, w + {waves}, ..., lane l the eight values 8l to 8l + 7 of each, each weight fma(d*sc, q, -dmin*m) and the lane's sum fma(w, x, acc) in f32 in ascending order, the lanes added by the xor tree 16, 8, 4, 2, 1 and the waves by the pairwise tree, {depth} steps of a wave in flight."
    );
    let wave_shift = waves.trailing_zeros();
    // a lane's activation bytes inside a step, and a step's
    let (lane_bytes, step_bytes) = if tile_column {
        (256_u32, 8_192_u32)
    } else {
        (16, 512)
    };
    let mut out = Source::new(file, &description);
    out.comment("s[4:5] output, s[6:7] weights, s[8:9] activation, s10 steps, s11 rows");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.comment("s12: add the product to what the output holds; s13: the plane's row-group shift");
    out.line("s_load_dword s12, s[0:1], 0x30");
    out.line("s_load_dword s13, s[0:1], 0x78");
    out.line("s_wait_kmcnt 0x0");
    out.comment(
        "s15 the wave in its workgroup, s17 its row there, s18 its share of the row's steps",
    );
    out.line("v_lshrrev_b32 v1, 5, v0");
    out.line("v_readfirstlane_b32 s15, v1");
    out.line(&format!("s_lshr_b32 s17, s15, {wave_shift}"));
    out.line(&format!("s_and_b32 s18, s15, {}", waves - 1));
    out.comment("the wave's row");
    out.line(&format!("s_mul_i32 s14, ttmp9, {ROWS_PER_GROUP}"));
    out.line("s_add_u32 s14, s14, s17");
    out.line("s_cmp_ge_u32 s14, s11");
    // A wave past the plane's rows ends here, before the barrier its workgroup's other waves wait at below. With one
    // valid row in a workgroup the barrier would rely on the ended waves leaving its count; that is never reached: the
    // host runs this program only over planes of whole workgroups (`chunk::runs_lone_product`), so both rows are valid.
    out.line("s_cbranch_scc1 .Lend");
    out.comment("the row's first step: (row >> shift) * steps * 144 << shift + (row & mask) * 144");
    out.line("s_lshr_b32 s15, s14, s13");
    out.line(&format!("s_mul_i32 s15, s15, {BLOCK_BYTES}"));
    out.line("s_mul_i32 s15, s15, s10");
    out.line("s_lshl_b32 s15, s15, s13");
    out.line("s_lshl_b32 s16, 1, s13");
    out.line("s_add_i32 s16, s16, -1");
    out.line("s_and_b32 s16, s14, s16");
    out.line(&format!("s_mul_i32 s16, s16, {BLOCK_BYTES}"));
    out.line("s_add_u32 s15, s15, s16");
    out.comment(
        "s30: a step's stride in the plane, 144 << shift; the wave's first step is its share's",
    );
    out.line(&format!("s_lshl_b32 s30, {BLOCK_BYTES}, s13"));
    out.line("s_mul_i32 s16, s30, s18");
    out.line("s_add_u32 s15, s15, s16");
    out.line("s_add_u32 s24, s6, s15");
    out.line("s_addc_u32 s25, s7, 0");
    out.line(&format!("s_mul_i32 s16, s18, {step_bytes}"));
    out.line("s_add_u32 s28, s8, s16");
    out.line("s_addc_u32 s29, s9, 0");
    out.comment("s26, s31: the strides of the wave's steps in the plane and the activations");
    out.line(&format!("s_lshl_b32 s26, s30, {wave_shift}"));
    out.line(&format!("s_mov_b32 s31, {}", step_bytes * waves as u32));
    out.comment(
        "s32 the wave's steps left to compute, s20 left to issue: (steps - share + W - 1) / W",
    );
    out.line("s_sub_u32 s32, s10, s18");
    out.line(&format!("s_add_u32 s32, s32, {}", waves - 1));
    out.line(&format!("s_lshr_b32 s32, s32, {wave_shift}"));
    out.line("s_mov_b32 s20, s32");
    out.comment(
        "lane constants: v1 lane, v2 its code bytes past the header, v3 its activation bytes",
    );
    out.line("v_and_b32 v1, 31, v0");
    out.comment(
        "code bytes: 32 (s / 2) + 8 k with s = l / 4, k = l mod 4, past the 16-byte header",
    );
    out.line("v_lshrrev_b32 v2, 3, v1");
    out.line("v_lshlrev_b32 v2, 5, v2");
    out.line("v_and_b32 v20, 3, v1");
    out.line("v_lshl_add_u32 v2, v20, 3, v2");
    out.line("v_add_u32 v2, 16, v2");
    out.line(&format!("v_mul_u32_u24 v3, {lane_bytes}, v1"));
    out.comment("v4: the nibble's shift, 4 for an odd sub-block");
    out.line("v_lshrrev_b32 v4, 2, v1");
    out.line("v_and_b32 v4, 1, v4");
    out.line("v_lshlrev_b32 v4, 2, v4");
    out.comment("v5, v6, v7: the scale's bit offset 8 (s mod 4) and that plus 4 and 6; vcc the sub-blocks 4 to 7");
    out.line("v_lshrrev_b32 v5, 2, v1");
    out.line("v_and_b32 v5, 3, v5");
    out.line("v_lshlrev_b32 v5, 3, v5");
    out.line("v_add_u32 v6, 4, v5");
    out.line("v_add_u32 v7, 6, v5");
    out.line("v_cmp_le_u32 vcc_lo, 16, v1");
    out.line("v_mov_b32 v41, 0");
    out.line("s_cmp_eq_u32 s32, 0");
    out.line("s_cbranch_scc1 .Lsum");
    out.comment("the first steps' loads, all before any is computed");
    for set in 0..depth - 1 {
        out.line("s_cmp_eq_u32 s20, 0");
        out.line("s_cbranch_scc1 .Lstep0");
        issue(&mut out, set);
    }
    for set in 0..depth {
        out.label(&format!(".Lstep{set}"));
        out.comment("this step's header and every header issued before it");
        out.line("s_wait_kmcnt 0x0");
        out.line("s_cmp_eq_u32 s20, 0");
        out.line(&format!("s_cbranch_scc1 .Ltail{set}"));
        out.comment(&format!(
            "the loads of the step {} after this one, ahead of this step's arithmetic",
            depth - 1
        ));
        issue(&mut out, (set + depth - 1) % depth);
        out.line(&format!("s_wait_loadcnt {:#x}", 2 * (depth - 1)));
        out.line(&format!("s_branch .Lcompute{set}"));
        out.label(&format!(".Ltail{set}"));
        out.comment("past the last issue: the steps behind this one still in flight are s32 - 1");
        out.line("s_sub_u32 s33, s32, 1");
        for behind in 0..depth - 1 {
            out.line(&format!("s_cmp_eq_u32 s33, {behind}"));
            out.line(&format!("s_cbranch_scc1 .Lwait{set}x{behind}"));
        }
        for behind in 0..depth - 1 {
            out.label(&format!(".Lwait{set}x{behind}"));
            out.line(&format!("s_wait_loadcnt {:#x}", 2 * behind));
            out.line(&format!("s_branch .Lcompute{set}"));
        }
        out.label(&format!(".Lcompute{set}"));
        compute(&mut out, set);
        out.line("s_sub_u32 s32, s32, 1");
        out.line("s_cmp_eq_u32 s32, 0");
        out.line("s_cbranch_scc1 .Lsum");
        if set == depth - 1 {
            out.line("s_branch .Lstep0");
        }
    }
    out.label(".Lsum");
    out.comment("the lanes' sums by the xor tree 16, 8, 4, 2, 1");
    out.line("s_mov_b32 s34, 0x76543210");
    out.line("s_mov_b32 s35, 0xfedcba98");
    out.line("v_permlanex16_b32 v20, v41, s34, s35");
    out.line("v_add_f32 v41, v41, v20");
    for distance in [8, 4, 2, 1] {
        out.line("s_nop 1");
        out.line(&format!(
            "v_add_f32_dpp v41, v41, v41 row_xmask:{distance} row_mask:0xf bank_mask:0xf"
        ));
    }
    out.line("s_nop 1");
    out.line("s_mov_b32 exec_lo, 1");
    if waves > 1 {
        out.comment("each wave's sum into the workgroup's memory at 4 (row * W + share)");
        out.line("v_lshrrev_b32 v20, 5, v0");
        out.line("v_lshlrev_b32 v20, 2, v20");
        out.line("ds_store_b32 v20, v41");
        out.line("s_wait_dscnt 0x0");
        out.line("s_barrier_signal -1");
        out.line("s_barrier_wait -1");
        out.comment("the row's first wave adds the row's wave sums by the pairwise tree");
        out.line("s_cmp_eq_u32 s18, 0");
        out.line("s_cbranch_scc0 .Lend");
        out.line(&format!("s_lshl_b32 s16, s17, {}", wave_shift + 2));
        out.line("v_mov_b32 v20, s16");
        for share in 0..waves {
            out.line(&format!(
                "ds_load_b32 v{}, v20 offset:{}",
                21 + share,
                4 * share
            ));
        }
        out.line("s_wait_dscnt 0x0");
        // pairwise: the sums at v21.. combined level by level into the lower of each pair
        let mut width = waves;
        while width > 1 {
            for pair in 0..width / 2 {
                let stride = waves / width;
                let low = 21 + 2 * pair * stride;
                let high = low + stride;
                out.line(&format!("v_add_f32 v{low}, v{low}, v{high}"));
            }
            width /= 2;
        }
        out.line("v_mov_b32 v41, v21");
    }
    out.comment(
        "lane 0 writes the row, adding what the output holds where the product accumulates",
    );
    out.line("s_lshl_b32 s15, s14, 2");
    out.line("v_mov_b32 v20, s15");
    out.line("s_cmp_eq_u32 s12, 0");
    out.line("s_cbranch_scc1 .Lstore");
    out.line("global_load_dword v21, v20, s[4:5]");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_add_f32 v41, v21, v41");
    out.label(".Lstore");
    out.line("global_store_dword v20, v41, s[4:5]");
    out.label(".Lend");
    out.line("s_endpgm");
    out.finish()
}

/// The loads of the step `s[24:25]` and `s[28:29]` point at, into `set`, both pointers a wave's step on, and one step
/// fewer left to issue.
fn issue(out: &mut Source, set: usize) {
    let header = header(set);
    let codes = codes(set);
    let activations = activations(set);
    out.line(&format!(
        "s_load_dwordx4 s[{header}:{}], s[24:25], 0x0",
        header + 3
    ));
    out.line(&format!(
        "global_load_dwordx2 v[{codes}:{}], v2, s[24:25]",
        codes + 1
    ));
    out.line(&format!(
        "global_load_dwordx4 v[{activations}:{}], v3, s[28:29]",
        activations + 3
    ));
    out.line("s_add_u32 s24, s24, s26");
    out.line("s_addc_u32 s25, s25, 0");
    out.line("s_add_u32 s28, s28, s31");
    out.line("s_addc_u32 s29, s29, 0");
    out.line("s_sub_u32 s20, s20, 1");
}

/// The lane's eight values of the step in `set` into its sum `v41`.
fn compute(out: &mut Source, set: usize) {
    let h = header(set);
    let codes = codes(set);
    let x = activations(set);
    out.comment("the sub-block's scale: bits 8j..8j+5 of bytes 0-3, or for j >= 4 the low nibble of byte j + 4 under the top bits of byte j - 4");
    out.line(&format!("v_bfe_u32 v20, s{}, v5, 6", h + 1));
    out.line(&format!("v_bfe_u32 v21, s{}, v5, 4", h + 3));
    out.line(&format!("v_bfe_u32 v22, s{}, v7, 2", h + 1));
    out.line("v_lshl_or_b32 v21, v22, 4, v21");
    out.line("v_cndmask_b32 v20, v20, v21, vcc_lo");
    out.comment(
        "its minimum: bytes 4-7, or the high nibble of byte j + 4 under the top bits of byte j",
    );
    out.line(&format!("v_bfe_u32 v23, s{}, v5, 6", h + 2));
    out.line(&format!("v_bfe_u32 v24, s{}, v6, 4", h + 3));
    out.line(&format!("v_bfe_u32 v25, s{}, v7, 2", h + 2));
    out.line("v_lshl_or_b32 v24, v25, 4, v24");
    out.line("v_cndmask_b32 v23, v23, v24, vcc_lo");
    out.line("v_cvt_f32_u32 v20, v20");
    out.line("v_cvt_f32_u32 v23, v23");
    out.comment("d and dmin, then d*sc and dmin*m, both exact");
    out.line(&format!("v_cvt_f32_f16 v26, s{h}"));
    out.line(&format!("s_lshr_b32 s33, s{h}, 16"));
    out.line("v_cvt_f32_f16 v27, s33");
    out.line("v_mul_f32 v20, v26, v20");
    out.line("v_mul_f32 v23, v27, v23");
    out.comment("the eight codes: the lane's nibble of each byte");
    out.line(&format!("v_lshrrev_b32 v28, v4, v{codes}"));
    out.line(&format!("v_lshrrev_b32 v29, v4, v{}", codes + 1));
    out.line("v_and_b32 v28, 0x0f0f0f0f, v28");
    out.line("v_and_b32 v29, 0x0f0f0f0f, v29");
    for (index, (source, byte)) in [
        (28, 0),
        (28, 1),
        (28, 2),
        (28, 3),
        (29, 0),
        (29, 1),
        (29, 2),
        (29, 3),
    ]
    .into_iter()
    .enumerate()
    {
        out.line(&format!("v_cvt_f32_ubyte{byte} v{}, v{source}", 30 + index));
    }
    out.comment("value j's activation sits at lane position 0, 2, 1, 3, 4, 6, 5, 7");
    for value in 0..8_usize {
        let position = [0_usize, 2, 1, 3, 4, 6, 5, 7][value];
        out.line(&format!("v_fma_f32 v38, v20, v{}, -v23", 30 + value));
        out.line(&format!(
            "v_fma_mix_f32 v41, v38, v{}, v41 op_sel:[0,{},0] op_sel_hi:[0,1,0]",
            x + position / 2,
            position % 2
        ));
    }
}
