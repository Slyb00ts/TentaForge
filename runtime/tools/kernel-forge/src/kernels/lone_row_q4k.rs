// =============================================================================
// File: lone_row_q4k.rs
// Description: The Q4_K product of a lone decode row (plan role 23, ADR-0050 amendment of 2026-12-06): one wave32 a weight row, each lane eight values of every 256-value step in a fixed f32 order, the lanes summed by the xor tree 16, 8, 4, 2, 1.
// Example: kernel-forge gemm-q4-lone backends/amd/asm/q4_lone_row_gfx1201_v1.s
// =============================================================================

//! **The order** (the definition the AMD backend's `lone_row_device_tests::lone_row_q4k_definition` writes on the host):
//!
//! - one wave32 a weight row, two waves a workgroup of 64 threads, so a workgroup answers rows `2g` and `2g + 1`;
//! - lane `l` takes sub-block `l / 4` of every step, values `8 (l mod 4)` to `8 (l mod 4) + 7`, so value `j` of the
//!   lane's step is element `8l + j` of the step; its eight codes are one `dwordx2` (the low nibbles of an even
//!   sub-block, the high of an odd one), so a row's 128 code bytes are read contiguously;
//! - the step's 16-byte header (`d`, `dmin`, the twelve bytes of six-bit scales and minimums) is one scalar load;
//! - its eight activations are one `dwordx4`, halves in the lane order the half rows are written in (positions
//!   `0, 2, 1, 3, 4, 6, 5, 7`): from the flat half row (`HalfFlat`, `SiluHalfFlat`) at `16 l` bytes into the step's
//!   512, or from token zero of the sixteen-token tile (`RmsBatched`'s half form) at `256 l` into the step's 8 KiB;
//! - each weight is `fma(d·sc, q, −dmin·m)` in `f32` (`d·sc` and `dmin·m` products of a half and an integer below 64,
//!   exact), and the lane's sum is `fma(w, x, acc)` from `+0.0`, its values ascending, its steps ascending;
//! - the 32 lanes' sums are added by the xor tree 16, 8, 4, 2, 1, and lane 0 writes the row, adding what the output
//!   holds where the product accumulates;
//! - the next step's header, codes and activations are issued before the current step is computed.
//!
//! The kernel descriptor flushes `f32` denormals (`0xe00c_…`, as every program of this backend): a value the host
//! definition keeps below `f32`'s least normal is zero here.

use crate::asm::Source;

/// Bytes of one `Q4_K` block of 256 values.
const BLOCK_BYTES: usize = 144;
/// Rows a workgroup answers.
pub const ROWS_PER_GROUP: usize = 2;

/// The program reading its activations from the flat half row (`tile_column` false) or from token zero of the
/// sixteen-token tile (`tile_column` true).
#[must_use]
pub fn write(tile_column: bool) -> String {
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
        "gfx1201 Q4_K product of a lone decode row (plan role 23, ADR-0050 amendment of 2026-12-06) over {layout}: one wave32 a row, lane l the eight values 8l to 8l + 7 of every 256-value step, each weight fma(d*sc, q, -dmin*m) and the lane's sum fma(w, x, acc) in f32 in ascending order, the lanes added by the xor tree 16, 8, 4, 2, 1, the next step's loads issued before the current step is computed."
    );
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
    out.comment("the wave's row: two a workgroup");
    out.line("v_lshrrev_b32 v1, 5, v0");
    out.line("v_readfirstlane_b32 s15, v1");
    out.line(&format!("s_mul_i32 s14, ttmp9, {ROWS_PER_GROUP}"));
    out.line("s_add_u32 s14, s14, s15");
    out.line("s_cmp_ge_u32 s14, s11");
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
    out.line("s_add_u32 s24, s6, s15");
    out.line("s_addc_u32 s25, s7, 0");
    out.comment("s30: a step's stride in the plane, 144 << shift");
    out.line(&format!("s_lshl_b32 s30, {BLOCK_BYTES}, s13"));
    out.line("s_mov_b64 s[28:29], s[8:9]");
    out.line("s_mov_b32 s32, s10");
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
    out.comment("step zero into set A: its header, codes and activations");
    issue(&mut out, Set::A, step_bytes);
    for (set, other) in [(Set::A, Set::B), (Set::B, Set::A)] {
        out.label(&format!(".Lstep{}", set.name()));
        out.comment("this step's header landed while the step before computed");
        out.line("s_wait_kmcnt 0x0");
        out.line("s_cmp_eq_u32 s32, 1");
        out.line(&format!("s_cbranch_scc1 .Llast{}", set.name()));
        out.comment("the next step's loads, ahead of this step's arithmetic");
        issue(&mut out, other, step_bytes);
        out.line("s_wait_loadcnt 0x2");
        out.line(&format!("s_branch .Lcompute{}", set.name()));
        out.label(&format!(".Llast{}", set.name()));
        out.line("s_wait_loadcnt 0x0");
        out.label(&format!(".Lcompute{}", set.name()));
        compute(&mut out, set);
        out.line("s_sub_u32 s32, s32, 1");
        out.line("s_cmp_eq_u32 s32, 0");
        out.line("s_cbranch_scc1 .Lsum");
        if set == Set::B {
            out.line("s_branch .LstepA");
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
    out.comment(
        "lane 0 writes the row, adding what the output holds where the product accumulates",
    );
    out.line("s_nop 1");
    out.line("s_mov_b32 exec_lo, 1");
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

/// One of the two register sets a step's bytes land in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Set {
    A,
    B,
}

impl Set {
    const fn name(self) -> &'static str {
        match self {
            Self::A => "A",
            Self::B => "B",
        }
    }

    /// The first of the four header scalars.
    const fn header(self) -> u32 {
        match self {
            Self::A => 16,
            Self::B => 20,
        }
    }

    /// The two code registers.
    const fn codes(self) -> u32 {
        match self {
            Self::A => 8,
            Self::B => 14,
        }
    }

    /// The four activation registers.
    const fn activations(self) -> u32 {
        match self {
            Self::A => 10,
            Self::B => 16,
        }
    }
}

/// The loads of the step `s[24:25]` and `s[28:29]` point at, into `set`, and both pointers a step on.
fn issue(out: &mut Source, set: Set, step_bytes: u32) {
    let header = set.header();
    let codes = set.codes();
    let activations = set.activations();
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
    out.line("s_add_u32 s24, s24, s30");
    out.line("s_addc_u32 s25, s25, 0");
    out.line(&format!("s_add_u32 s28, s28, {step_bytes}"));
    out.line("s_addc_u32 s29, s29, 0");
}

/// The lane's eight values of the step in `set` into its sum `v41`.
fn compute(out: &mut Source, set: Set) {
    let h = set.header();
    let codes = set.codes();
    let x = set.activations();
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
    for value in 0..8_u32 {
        let position = [0_u32, 2, 1, 3, 4, 6, 5, 7][value as usize];
        out.line(&format!("v_fma_f32 v38, v20, v{}, -v23", 30 + value));
        out.line(&format!(
            "v_fma_mix_f32 v41, v38, v{}, v41 op_sel:[0,{},0] op_sel_hi:[0,1,0]",
            x + position / 2,
            position % 2
        ));
    }
}
