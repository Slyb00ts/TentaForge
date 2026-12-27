// =============================================================================
// File: nano_head.rs
// Description: The programs only NemoChonk Nano's own prediction head needs on gfx1201: the two normed rows it reads beside each other, and the row it drafts from behind a check nobody has read.
// Example: kernel-forge nano-head-join backends/amd/asm/nano_head_join_gfx1201_v1.s
// =============================================================================

//! The head's attention, its cache and its experts are those of a step of the target. What a row finds by its entry of
//! [`NANO_HEAD_ROW`] bytes here is the address of the normed row before it, the entry's first word.

use super::nano_product::ops;
use super::nano_recurrent::over_lanes;
use crate::asm::Source;

/// Bytes of a row's entry.
pub const NANO_HEAD_ROW: usize = 32;
/// Columns of a residual row.
const WIDTH: usize = 3072;
/// The most rows of a check that [`kept`] chooses from, and the words the host says of them, of which the last five are none.
const RUN_ROWS: usize = 8;
const RUN_WORDS: usize = 16;

/// Moves the scalar pair `base` on by `bytes` for every row before `row`.
fn behind(out: &mut Source, base: u32, row: &str, bytes: usize) {
    out.line(&format!("s_mul_i32 s46, {row}, {bytes}"));
    out.line(&format!("s_add_u32 s{base}, s{base}, s46"));
    out.line(&format!("s_addc_u32 s{0}, s{0}, 0", base + 1));
}

/// **The two rows the head reads, normed and beside each other.** Arguments: `0x00` the embeddings of the tokens, 3,072 a
/// row, `0x08` the entries, `0x10` the gains of the embedding and of the row before, 3,072 each, `0x18` the joined rows of
/// 6,144. Workgroup `row * 2 + side` is one wave, a lane every 32nd group of four columns. A row is divided by the root of
/// its mean square and 1e-5.
pub fn join() -> String {
    let mut out = Source::new(
        "nano_head_join_gfx1201_v1.s",
        "The normed embedding of a token and the normed row before it, for the Nano head.",
    );
    const X: usize = 8;
    const QUADS: usize = WIDTH / 128;
    const GAIN: usize = X + 4 * QUADS;
    ops(
        &mut out,
        &format!(
            "s_load_dwordx8 s[4:11], s[0:1], 0x0
v_and_b32 v0, 31, v0
v_lshlrev_b32 v1, 4, v0
v_mov_b32 v2, 0
s_mov_b32 s40, 0x76543210
s_mov_b32 s41, 0xfedcba98
s_lshr_b32 s12, ttmp9, 1
s_and_b32 s13, ttmp9, 1
s_lshl_b32 s14, s12, {}
s_waitcnt lgkmcnt(0)
s_load_dwordx2 s[16:17], s[6:7], s14",
            NANO_HEAD_ROW.trailing_zeros()
        ),
    );
    behind(&mut out, 4, "s12", WIDTH * 4);
    behind(&mut out, 8, "s13", WIDTH * 4);
    behind(&mut out, 10, "ttmp9", WIDTH * 4);
    ops(
        &mut out,
        "s_waitcnt lgkmcnt(0)
s_cmp_eq_u32 s13, 0
s_cselect_b64 s[4:5], s[4:5], s[16:17]",
    );
    for (to, base) in [(X, 4), (GAIN, 8)] {
        for quad in 0..QUADS {
            let v = to + 4 * quad;
            out.line(&format!(
                "global_load_dwordx4 v[{v}:{}], v1, s[{base}:{}] offset:{}",
                v + 3,
                base + 1,
                512 * quad
            ));
        }
    }
    out.line("s_waitcnt vmcnt(0)");
    for i in 0..4 * QUADS {
        out.line(&format!("v_fma_f32 v2, v{0}, v{0}, v2", X + i));
    }
    over_lanes(&mut out, 2, 3);
    ops(
        &mut out,
        &format!(
            "v_mul_f32 v2, {:#x}, v2
v_add_f32 v2, {:#x}, v2
v_sqrt_f32 v2, v2
v_rcp_f32 v2, v2",
            (1. / WIDTH as f32).to_bits(),
            1e-5_f32.to_bits()
        ),
    );
    for quad in 0..QUADS {
        let v = X + 4 * quad;
        for i in 0..4 {
            out.line(&format!("v_mul_f32 v{0}, v{0}, v2", v + i));
        }
        for i in 0..4 {
            out.line(&format!(
                "v_mul_f32 v{0}, v{0}, v{1}",
                v + i,
                v + i + GAIN - X
            ));
        }
        out.line(&format!(
            "global_store_dwordx4 v1, v[{v}:{}], s[10:11] offset:{}",
            v + 3,
            512 * quad
        ));
    }
    out.line("s_endpgm");
    out.finish()
}

/// **The row of a check that a draft goes on from, chosen by the check's own picks**: the last one the target keeps, behind the
/// proposals that are what it picked itself. Arguments: `0x00` the runs, [`RUN_WORDS`] words each: the place of the run's first
/// pick, its rows, its first position, the place of the entry behind its first row, and the tokens of its rows but for the
/// first; `0x08` the picks, a word a row of the check; `0x10` the entries of the draft's rows, [`NANO_HEAD_ROW`] bytes each;
/// `0x18` how many positions a row sees; `0x20` and `0x28` how many of them lie in either run of its blocks; `0x30` the place
/// of the pick that is a row's token. Workgroup `row` is one wave of which one lane writes the words and the entry of `row`.
pub fn kept() -> String {
    let mut out = Source::new(
        "nano_head_kept_gfx1201_v1.s",
        "The last row of a check that the target keeps, as the first one of a draft behind it, for the Nano head.",
    );
    const RUN: usize = 20;
    const GIVEN: usize = RUN + 4;
    const PICKED: usize = 36;
    ops(
        &mut out,
        &format!(
            "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
s_load_dwordx2 s[16:17], s[0:1], 0x30
s_lshl_b32 s18, ttmp9, {}
s_mov_b32 s44, 1
s_mov_b32 s45, 1
s_waitcnt lgkmcnt(0)
s_load_dwordx16 s[{RUN}:{}], s[4:5], s18
s_waitcnt lgkmcnt(0)
s_lshl_b32 s19, s{RUN}, 2
s_load_dwordx8 s[{PICKED}:{}], s[6:7], s19
s_waitcnt lgkmcnt(0)",
            (RUN_WORDS * 4).trailing_zeros(),
            RUN + RUN_WORDS - 1,
            PICKED + RUN_ROWS - 1,
        ),
    );
    // s44 stays one while the row in front picked this one's token, s45 is how many rows stay.
    for row in 1..RUN_ROWS {
        ops(
            &mut out,
            &format!(
                "s_cmp_lt_u32 {row}, s{}
s_cselect_b32 s46, 1, 0
s_cmp_eq_u32 s{}, s{}
s_cselect_b32 s47, 1, 0
s_and_b32 s44, s44, s46
s_and_b32 s44, s44, s47
s_add_u32 s45, s45, s44",
                RUN + 1,
                PICKED + row - 1,
                GIVEN + row - 1,
            ),
        );
    }
    ops(
        &mut out,
        &format!(
            "s_add_u32 s46, s{RUN}, s45
s_sub_u32 s46, s46, 1
s_add_u32 s47, s{}, s45
s_sub_u32 s47, s47, 1
s_lshl_b32 s47, s47, {}
s_load_dwordx8 s[52:59], s[8:9], s47
s_add_u32 s48, s{}, s45
s_add_u32 s48, s48, 1
s_lshr_b32 s49, s48, 5
s_lshl_b32 s49, s49, 4
s_and_b32 s50, s48, 31
s_min_u32 s50, s50, 16
s_add_u32 s49, s49, s50
s_sub_u32 s50, s48, s49
s_lshl_b32 s51, ttmp9, 2
s_lshl_b32 s18, ttmp9, {}
s_mov_b32 exec_lo, 1
s_waitcnt lgkmcnt(0)
v_mov_b32 v0, s51
v_mov_b32 v1, s18
v_mov_b32 v2, s48
v_mov_b32 v3, s49
v_mov_b32 v4, s50
v_mov_b32 v5, s46",
            RUN + 3,
            NANO_HEAD_ROW.trailing_zeros(),
            RUN + 2,
            NANO_HEAD_ROW.trailing_zeros(),
        ),
    );
    for word in 0..8 {
        out.line(&format!("v_mov_b32 v{}, s{}", 8 + word, 52 + word));
    }
    ops(
        &mut out,
        "global_store_dword v0, v2, s[10:11]
global_store_dword v0, v3, s[12:13]
global_store_dword v0, v4, s[14:15]
global_store_dword v0, v5, s[16:17]
global_store_dwordx4 v1, v[8:11], s[8:9]
global_store_dwordx4 v1, v[12:15], s[8:9] offset:16
s_endpgm",
    );
    out.finish()
}
