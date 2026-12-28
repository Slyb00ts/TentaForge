// =============================================================================
// File: nano_pick.rs
// Description: A peak, count and validity bit per 2,048 vocabulary entries of a Nano readout, then the greedy record of the two halves.
// Example: kernel-forge nano-pick-peaks backends/amd/asm/nano_pick_peaks_gfx1201_v1.s
// =============================================================================

//! Each half of a row has 64 groups. A group writes eight bytes. The first word holds the
//! original index in bits 0..19 (all ones for absence), the count above negative infinity in
//! bits 19..31 and an indication of any NaN or positive infinity in bit 31. The second word
//! keeps the winning value's bits. A greedy pick ignores bit 31. Two halves fit in 1,024 bytes.

use super::nano_product::ops;
use crate::asm::Source;

/// Select the bit for row s16 in s[12:15], leaving it in SCC.
pub(super) fn picked(out: &mut Source) {
    ops(
        out,
        "s_bitcmp1_b32 s16, 5
s_cselect_b32 s17, s13, s12
s_cselect_b32 s18, s15, s14
s_bitcmp1_b32 s16, 6
s_cselect_b32 s17, s18, s17
s_and_b32 s18, s16, 31
s_bitcmp1_b32 s17, s18",
    );
}

/// Combine a partial with the one in v4, v8, v12. An absent index is UINT_MAX, so an actual
/// negative infinity beats it. Equal zeros keep the original bits at the lower index.
pub(super) fn combine(out: &mut Source, value: u32, index: u32, count: u32) {
    ops(
        out,
        &format!(
            "v_cmp_lt_f32_e64 s24, v4, v{value}
v_cmp_eq_f32_e64 s25, v4, v{value}
v_cmp_gt_u32_e64 s26, v8, v{index}
v_add_nc_u32_e32 v12, v12, v{count}
s_and_b32 s25, s25, s26
s_or_b32 s24, s24, s25
v_cndmask_b32_e64 v4, v4, v{value}, s24
v_cndmask_b32_e64 v8, v8, v{index}, s24"
        ),
    );
}

/// A butterfly, once over the 32 lanes. Only lane zero writes the result.
pub(super) fn fold(out: &mut Source) {
    for step in [
        "quad_perm:[1,0,3,2]",
        "quad_perm:[2,3,0,1]",
        "row_half_mirror",
        "row_mirror",
    ] {
        for (dst, src) in [(5, 4), (9, 8), (13, 12)] {
            out.line(&format!(
                "v_mov_b32 v{dst}, v{src} {step} row_mask:0xf bank_mask:0xf"
            ));
        }
        combine(out, 5, 9, 13);
    }
    for (dst, src) in [(5, 4), (9, 8), (13, 12)] {
        out.line(&format!("v_permlanex16_b32 v{dst}, v{src}, 0, 0"));
    }
    combine(out, 5, 9, 13);
    out.line("s_mov_b32 exec_lo, 1");
}

const BANK: u32 = 24;
const QUADS: u32 = 16;

/// A wave reads a group of 2,048 words. Each lane holds four words in each of 16 stripes.
/// The input stride is in bytes. The first word is 0 or 131,072. The other card uses a half stride and copies
/// unselected rows. A local scan of either half of a whole row leaves unselected rows alone.
pub fn peaks() -> String {
    let mut out = Source::new(
        "nano_pick_peaks_gfx1201_v1.s",
        "Nano readout peaks, a wave of 32 lanes for each group of 2,048 words on either card.",
    );
    out.comment("s[4:5] input, s[6:7] results, s8 stride, s9 first word, s[10:11] whole-row copy destination, s[12:15] rows asking for peaks");
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
s_lshr_b32 s16, ttmp9, 6
s_and_b32 s19, ttmp9, 63
s_lshl_b32 s20, s19, 13
s_lshl_b32 s21, s16, 20
v_lshlrev_b32_e32 v1, 4, v0
s_waitcnt lgkmcnt(0)",
    );
    picked(&mut out);
    ops(
        &mut out,
        "s_cselect_b32 s23, 1, 0
s_cmp_eq_u32 s8, 0x80000
s_cselect_b32 s17, 1, 0
s_or_b32 s17, s17, s23
s_cbranch_scc0 .Lend
s_mul_i32 s18, s16, s8
s_add_u32 s18, s18, s20
v_add_nc_u32_e32 v2, s18, v1",
    );
    for q in (0..QUADS).rev() {
        let v = BANK + q * 4;
        out.line(&format!(
            "global_load_dwordx4 v[{v}:{}], v2, s[4:5] offset:{}",
            v + 3,
            q * 512
        ));
    }
    ops(
        &mut out,
        "s_cmp_eq_u32 s23, 0
s_cbranch_scc1 .Lcopy
v_mov_b32_e32 v16, 0xff800000
v_mov_b32_e32 v17, 0x10000",
    );
    for j in 0..4 {
        out.line(&format!("v_mov_b32_e32 v{}, v16", 4 + j));
        out.line(&format!("v_mov_b32_e32 v{}, -1", 8 + j));
        out.line(&format!("v_mov_b32_e32 v{}, 0", 12 + j));
    }
    out.comment(
        "Four independent columns. Scan backwards, taking equality, to keep the first word.",
    );
    out.comment("The low and high halves of each count hold at most 2,048 apiece.");
    for q in (0..QUADS).rev() {
        out.line(&format!("s_wait_loadcnt {q}"));
        for j in 0..4 {
            let at = q * 4 + j;
            let (x, best, token, count) = (BANK + at, 4 + j, 8 + j, 12 + j);
            ops(
                &mut out,
                &format!(
                    "v_cmp_class_f32 s27, v{x}, 0x203
v_cmp_le_f32_e64 s28, v{best}, v{x}
v_cmp_lt_f32_e64 s29, v16, v{x}
v_cndmask_b32_e64 v18, 0, v17, s27
v_cndmask_b32_e64 v{best}, v{best}, v{x}, s28
v_cndmask_b32_e64 v{token}, v{token}, {at}, s28
v_add_co_ci_u32_e64 v{count}, null, v{count}, v18, s29"
                ),
            );
        }
    }
    for j in 1..4 {
        combine(&mut out, 4 + j, 8 + j, 12 + j);
    }
    out.comment("Expand the lane's ordinal to the absolute index before comparing lanes.");
    ops(
        &mut out,
        "s_lshl_b32 s18, s19, 11
s_add_u32 s18, s18, s9
v_lshlrev_b32_e32 v1, 2, v0
v_lshrrev_b32_e32 v2, 2, v8
v_lshlrev_b32_e32 v2, 7, v2
v_and_b32_e32 v3, 3, v8
v_add3_u32 v2, v2, v1, v3
v_add_nc_u32_e32 v2, s18, v2
v_cmp_eq_u32_e32 vcc_lo, -1, v8
v_cndmask_b32_e32 v8, v2, v8, vcc_lo",
    );
    fold(&mut out);
    ops(
        &mut out,
        "s_lshl_b32 s18, s16, 10
s_lshl_b32 s19, s19, 3
s_lshr_b32 s20, s9, 8
s_add_u32 s18, s18, s20
s_add_u32 s18, s18, s19
v_mov_b32_e32 v1, s18
v_lshrrev_b32_e32 v5, 16, v12
v_cmp_ne_u32_e32 vcc_lo, 0, v5
v_cndmask_b32_e32 v5, 0, v17, vcc_lo
v_lshlrev_b32_e32 v5, 15, v5
v_and_b32_e32 v2, 0x7ffff, v8
v_lshlrev_b32_e32 v3, 19, v12
v_or3_b32 v2, v2, v3, v5
v_mov_b32_e32 v3, v4
global_store_dwordx2 v1, v[2:3], s[6:7]
s_wait_storecnt 0
s_endpgm",
    );
    out.label(".Lcopy");
    out.comment("A whole row or an ordinary pick needs the actual logits on card zero.");
    ops(
        &mut out,
        "s_add_u32 s18, s20, s21
v_add_nc_u32_e32 v1, s18, v1
s_wait_loadcnt 0",
    );
    for q in 0..QUADS {
        let v = BANK + q * 4;
        out.line(&format!(
            "global_store_dwordx4 v1, v[{v}:{}], s[10:11] offset:{}",
            v + 3,
            q * 512
        ));
    }
    out.line("s_wait_storecnt 0");
    out.label(".Lend");
    out.line("s_endpgm");
    out.finish()
}

/// One wave for a row of 128 partials. The fourth word in the host's greedy record is reserved.
pub fn greedy() -> String {
    let mut out = Source::new(
        "nano_pick_greedy_gfx1201_v1.s",
        "Nano greedy selection over the partials of both cards, a wave per row.",
    );
    out.comment("s[4:5] partials, s[6:7] selection words, s[8:9] records, s[12:15] greedy rows");
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
s_mov_b32 s16, ttmp9
s_lshl_b32 s19, s16, 10
v_lshlrev_b32_e32 v1, 3, v0
v_add_nc_u32_e32 v1, s19, v1
s_waitcnt lgkmcnt(0)",
    );
    picked(&mut out);
    out.line("s_cbranch_scc0 .Lend");
    for j in 0..4 {
        let v = BANK + 2 * j;
        out.line(&format!(
            "global_load_dwordx2 v[{v}:{}], v1, s[4:5] offset:{}",
            v + 1,
            j * 256
        ));
    }
    out.line("s_wait_loadcnt 0");
    for j in 0..4 {
        let v = BANK + 2 * j;
        out.line(&format!("v_bfe_u32 v{}, v{v}, 19, 12", 12 + j));
        out.line(&format!("v_and_b32_e32 v{}, 0x7ffff, v{v}", 8 + j));
        out.line(&format!("v_mov_b32_e32 v{}, v{}", 4 + j, v + 1));
    }
    for j in 1..4 {
        combine(&mut out, 4 + j, 8 + j, 12 + j);
    }
    fold(&mut out);
    ops(
        &mut out,
        "s_lshl_b32 s18, s16, 2
s_lshl_b32 s19, s16, 4
v_mov_b32_e32 v1, s18
v_mov_b32_e32 v6, s19
v_cmp_eq_u32_e32 vcc_lo, 0x7ffff, v8
v_cndmask_b32_e64 v8, v8, -1, vcc_lo
v_mov_b32_e32 v2, v8
v_mov_b32_e32 v3, v12
v_mov_b32_e32 v5, 0
global_store_dword v1, v8, s[6:7]
global_store_dwordx4 v6, v[2:5], s[8:9]
s_wait_storecnt 0",
    );
    out.label(".Lend");
    out.line("s_endpgm");
    out.finish()
}
