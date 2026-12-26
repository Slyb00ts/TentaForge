// =============================================================================
// File: nano_coarse.rs
// Description: The pick of NemoChonk Nano's own prediction head on gfx1201 without its whole output matrix: a readout's codes, the best row of every 128 by a copy of one sign a weight on the matrix unit, the 512 best of those, their whole scores, and the best of them.
// Example: kernel-forge nano-coarse-ranks backends/amd/asm/nano_coarse_ranks_gfx1201_v1.s
// =============================================================================

//! The copy, the codes and the rule that names the candidates are `tenta_quant::coarse_rows`, and [`codes`], [`ranks`] and
//! [`list`] have its bits. A signed sum over the codes of a row is their total less twice the codes under a negative sign.
//! The matrix unit makes the latter, sixteen readouts by sixteen rows at a time, from the signs as bytes of zero and one.
//!
//! [`rows`] scores a candidate against its stored row in FP32, whose order of sums is its own: the target verifies every
//! token the head proposes. No program reads another readout, so a token does not depend on the rows beside it.

use super::nano_product::ops;
use super::nano_recurrent::over_lanes;
use super::nano_step::Over;
use super::sampling::divide_f32;
use crate::asm::Source;

const WIDTH: usize = 3072;
const VOCABULARY: usize = 262_144;
/// Words of a row's signs.
const WORDS: usize = WIDTH / 32;
/// Readouts of a tile, and its bytes: a step of sixteen codes a lane for every 32 columns, and a word a readout with the
/// total of its codes. Lane `16 h + t` holds the columns `8 h .. 8 h + 8` and `16 + 8 h ..` of readout `t`.
const TILE: usize = 16;
const STEP_BYTES: usize = 512;
const TOTALS: usize = WORDS * STEP_BYTES;
pub const NANO_COARSE_TILE: usize = TOTALS + TILE * 4;
/// Bytes of a band of 32 rows, and the bands and rows that stand against one another.
const BAND_BYTES: usize = 32 * (WORDS + 1) * 4;
const BANDS: usize = 4;
const RANKED: usize = 32 * BANDS;
/// The best rows of a readout, two words each, and how many of them are scored whole.
const RANKS: usize = VOCABULARY / RANKED;
const CANDIDATES: usize = 512;
/// Candidates a wave of [`rows`] scores, and how many of them at once.
const SHARE: usize = 8;
const BATCH: usize = 2;
/// Columns a lane takes in a row, 32 neighbouring ones a turn.
const TURNS: usize = WORDS / 32;

/// Moves the scalar pair `base` on by the scalar `bytes`.
fn on(out: &mut Source, base: u32, bytes: &str) {
    out.line(&format!("s_add_u32 s{base}, s{base}, {bytes}"));
    out.line(&format!("s_addc_u32 s{0}, s{0}, 0", base + 1));
}

/// Folds a register over the lanes of a wave by a commutative instruction of two operands.
fn folded(out: &mut Source, op: &str, value: usize, scratch: usize) {
    for mask in [1, 2, 4, 8] {
        ops(
            out,
            &format!(
                "v_mov_b32_dpp v{scratch}, v{value} row_xmask:{mask} row_mask:0xf bank_mask:0xf
{op} v{value}, v{scratch}, v{value}"
            ),
        );
    }
    ops(
        out,
        &format!(
            "v_permlanex16_b32 v{scratch}, v{value}, s40, s41
{op} v{value}, v{scratch}, v{value}"
        ),
    );
}

const LANES: &str = "v_and_b32 v0, 31, v0
v_lshlrev_b32 v1, 2, v0
s_mov_b32 s40, 0x76543210
s_mov_b32 s41, 0xfedcba98";

/// **A readout in eight bits.** Arguments: `0x00` the readouts, 3,072 words a row, `0x08` their tiles. A wave is a row, and
/// a lane the columns of its number in every 32. Every value becomes its share of 127 of the greatest magnitude, half to
/// even.
pub fn codes() -> String {
    let mut out = Source::new(
        "nano_coarse_codes_gfx1201_v1.s",
        "The eight-bit codes of a readout and their total, for the coarse pick of the Nano head.",
    );
    const X: usize = 8;
    const TO: usize = X + WORDS;
    ops(
        &mut out,
        &format!("s_load_dwordx4 s[4:7], s[0:1], 0x0\n{LANES}"),
    );
    ops(
        &mut out,
        &format!(
            "s_mul_i32 s12, ttmp9, {}
s_lshr_b32 s13, ttmp9, {}
s_mul_i32 s13, s13, {NANO_COARSE_TILE}
s_and_b32 s14, ttmp9, {}
s_waitcnt lgkmcnt(0)",
            WIDTH * 4,
            TILE.trailing_zeros(),
            TILE - 1
        ),
    );
    on(&mut out, 4, "s12");
    on(&mut out, 6, "s13");
    for word in 0..WORDS {
        out.line(&format!(
            "global_load_dword v{}, v1, s[4:5] offset:{}",
            X + word,
            128 * word
        ));
    }
    ops(&mut out, "v_mov_b32 v2, 0\ns_waitcnt vmcnt(0)");
    for word in 0..WORDS {
        out.line(&format!("v_max_num_f32_e64 v2, v2, |v{}|", X + word));
    }
    folded(&mut out, "v_max_num_f32", 2, 3);
    ops(
        &mut out,
        &format!(
            "v_max_num_f32 v2, {:#x}, v2
v_mov_b32 v3, {:#x}",
            1e-20_f32.to_bits(),
            127_f32.to_bits()
        ),
    );
    divide_f32(
        &mut out,
        4,
        3,
        2,
        [TO as u32, TO as u32 + 1, TO as u32 + 2, 5, 6],
    );
    out.comment("v3 the place of the lane's column in a step: its eight, its sixteen, the readout");
    ops(
        &mut out,
        "v_and_b32 v3, 7, v0
v_bfe_u32 v5, v0, 3, 1
v_lshl_or_b32 v3, v5, 8, v3
v_bfe_u32 v5, v0, 4, 1
v_lshl_or_b32 v3, v5, 3, v3
s_lshl_b32 s15, s14, 4
v_or_b32 v3, s15, v3
v_mov_b32 v2, 0",
    );
    for word in 0..WORDS {
        let x = X + word;
        ops(
            &mut out,
            &format!(
                "v_mul_f32 v{x}, v{x}, v4
v_rndne_f32 v{x}, v{x}
v_cvt_i32_f32 v{x}, v{x}
v_add_nc_u32 v2, v2, v{x}
global_store_byte v3, v{x}, s[6:7] offset:{}",
                word * STEP_BYTES
            ),
        );
    }
    folded(&mut out, "v_add_nc_u32", 2, 5);
    ops(
        &mut out,
        &format!(
            "s_lshl_b32 s14, s14, 2
s_mov_b32 exec_lo, 1
v_mov_b32 v3, s14
global_store_dword v3, v2, s[6:7] offset:{TOTALS}
s_endpgm"
        ),
    );
    out.finish()
}

/// **The best of 128 rows for every readout.** Arguments: `0x00` the copy, `0x08` the tiles of [`codes`], `0x10` two words
/// for each 128 rows of a readout, `0x18` how many readouts, at most 32. A wave is 128 rows. The first word is the row's
/// score, as a whole number in the order of `f32::total_cmp`, and the second its number. Of equal rows the lower one stands.
///
/// The rows go through the matrix unit in eight tiles of sixteen, whose signs a wave reads once for all readouts.
pub fn ranks() -> String {
    let mut out = Source::new(
        "nano_coarse_ranks_gfx1201_v1.s",
        "The best of 128 rows of the output matrix's coarse copy for each readout, on the matrix unit.",
    );
    /// Tiles of rows, and of readouts at the most.
    const ROWS: usize = RANKED / TILE;
    const MOST: usize = 2;
    const AHEAD: usize = 4;
    const RING: usize = 8;
    const PLACE: usize = ROWS + 4 * MOST;
    const SUMS: usize = RING + AHEAD * PLACE;
    const SIGNS: usize = SUMS + 8 * ROWS * MOST;
    /// Behind the walk, in the places of its loads.
    const SCALES: usize = RING;
    const TOTAL: usize = SCALES + ROWS;
    const KEY: usize = TOTAL + 8;
    const ROW: usize = KEY + 1;
    const FREE: usize = ROW + 1;
    let sums = |rows: usize, tile: usize| SUMS + 8 * (tile * ROWS + rows);
    // where a tile of rows begins in a word of its band
    let behind = |rows: usize| rows / 2 * BAND_BYTES + rows % 2 * TILE * 4;
    ops(
        &mut out,
        &format!(
            "s_load_dwordx8 s[4:11], s[0:1], 0x0
v_and_b32 v0, 31, v0
v_and_b32 v7, {}, v0
v_lshlrev_b32 v1, 2, v7
v_lshlrev_b32 v2, 4, v0
v_lshrrev_b32 v4, 4, v0
v_lshlrev_b32 v3, 3, v4
v_mov_b32 v5, 0x204081
v_mov_b32 v6, 0x1010101
s_mul_i32 s12, ttmp9, {}
s_lshl_b32 s13, ttmp9, 3
s_lshl_b32 s14, ttmp9, {}
s_waitcnt lgkmcnt(0)",
            TILE - 1,
            BANDS * BAND_BYTES,
            RANKED.trailing_zeros()
        ),
    );
    on(&mut out, 4, "s12");
    on(&mut out, 8, "s13");
    ops(
        &mut out,
        &format!(
            "s_add_u32 s16, s6, {NANO_COARSE_TILE}
s_addc_u32 s17, s7, 0"
        ),
    );
    for v in SUMS..SIGNS {
        out.line(&format!("v_mov_b32 v{v}, 0"));
    }
    let of = |tile: usize| if tile == 0 { "s[6:7]" } else { "s[16:17]" };
    let walk = |out: &mut Source, tiles: usize| {
        let issue = |out: &mut Source, k: u32, turn: u32| {
            let (ring, turn) = (RING + PLACE * k as usize, turn as usize);
            for rows in 0..ROWS {
                out.line(&format!(
                    "global_load_dword v{}, v1, s[4:5] offset:{}",
                    ring + rows,
                    behind(rows) + turn * 128
                ));
            }
            for tile in 0..tiles {
                let v = ring + ROWS + 4 * tile;
                out.line(&format!(
                    "global_load_dwordx4 v[{v}:{}], v2, {} offset:{}",
                    v + 3,
                    of(tile),
                    turn * STEP_BYTES
                ));
            }
        };
        let then = |out: &mut Source, k: u32| {
            let ring = RING + PLACE * k as usize;
            // two tiles of rows at once, so that no product waits for the one before it
            for two in (0..ROWS).step_by(2) {
                let signs = |rows: usize| SIGNS + 4 * (rows - two);
                for rows in two..two + 2 {
                    let word = ring + rows;
                    out.line(&format!("v_lshrrev_b32 v{word}, v3, v{word}"));
                }
                for (at, bit) in [0, 4, 16, 20].into_iter().enumerate() {
                    for rows in two..two + 2 {
                        let v = signs(rows) + at;
                        out.line(&format!("v_bfe_u32 v{v}, v{}, {bit}, 4", ring + rows));
                    }
                }
                // four bits to the lowest one of a byte each
                for v in SIGNS..SIGNS + 8 {
                    out.line(&format!("v_mul_u32_u24 v{v}, v{v}, v5"));
                }
                for v in SIGNS..SIGNS + 8 {
                    out.line(&format!("v_and_b32 v{v}, v{v}, v6"));
                }
                for step in 0..2 {
                    for tile in 0..tiles {
                        for rows in two..two + 2 {
                            let (sum, sign) = (sums(rows, tile), signs(rows) + 2 * step);
                            let code = ring + ROWS + 4 * tile + 2 * step;
                            out.line(&format!(
                                "v_wmma_i32_16x16x16_iu8 v[{sum}:{0}], v[{code}:{1}], v[{sign}:{2}], v[{sum}:{0}] neg_lo:[1,0,0]",
                                sum + 7,
                                code + 1,
                                sign + 1
                            ));
                        }
                    }
                }
            }
        };
        let over = Over {
            turns: WORDS as u32,
            ahead: AHEAD as u32,
            places: &[(1, 128), (2, STEP_BYTES as u32)],
            least: (ROWS + tiles) as u32,
        };
        over.run(out, &format!("over{tiles}"), issue, then);
    };
    ops(
        &mut out,
        &format!("s_cmp_gt_u32 s10, {TILE}\ns_cbranch_scc1 .Lboth"),
    );
    walk(&mut out, 1);
    out.line("s_branch .Lwalked");
    out.label(".Lboth");
    walk(&mut out, 2);
    out.label(".Lwalked");
    out.comment("register i of a tile has readout 8 h + i by the sixteen rows");
    for rows in 0..ROWS {
        out.line(&format!(
            "global_load_dword v{}, v1, s[4:5] offset:{}",
            SCALES + rows,
            behind(rows) + WORDS * 128
        ));
    }
    out.line("v_lshlrev_b32 v2, 5, v4");
    for tile in 0..MOST {
        let past = format!(".Lranked{tile}");
        if tile > 0 {
            out.line(&format!("s_cmp_le_u32 s10, {}", tile * TILE));
            out.line(&format!("s_cbranch_scc1 {past}"));
        }
        for at in 0..8 {
            out.line(&format!(
                "global_load_dword v{}, v2, {} offset:{}",
                TOTAL + at,
                of(tile),
                TOTALS + 4 * at
            ));
        }
        out.line("s_waitcnt vmcnt(0)");
        for at in 0..8 {
            let total = TOTAL + at;
            for rows in 0..ROWS {
                let (key, free) = (sums(rows, tile) + at, FREE + rows % 4);
                ops(
                    &mut out,
                    &format!(
                        "v_lshlrev_b32 v{key}, 1, v{key}
v_sub_nc_u32 v{key}, v{total}, v{key}
v_cvt_f32_i32 v{key}, v{key}
v_mul_f32 v{key}, v{}, v{key}
v_ashrrev_i32 v{free}, 31, v{key}
v_lshrrev_b32 v{free}, 1, v{free}
v_xor_b32 v{key}, v{key}, v{free}",
                        SCALES + rows
                    ),
                );
            }
            out.line(&format!("v_mov_b32 v{KEY}, v{}", sums(0, tile) + at));
            for rows in 1..ROWS {
                out.line(&format!(
                    "v_max_i32 v{KEY}, v{KEY}, v{}",
                    sums(rows, tile) + at
                ));
            }
            halves(&mut out, "v_max_i32", KEY, FREE);
            out.line(&format!("v_mov_b32 v{ROW}, -1"));
            for rows in (0..ROWS).rev() {
                ops(
                    &mut out,
                    &format!(
                        "v_cmp_ne_i32 vcc_lo, v{KEY}, v{}
v_cndmask_b32 v{ROW}, {}, v{ROW}, vcc_lo",
                        sums(rows, tile) + at,
                        rows * TILE
                    ),
                );
            }
            out.line(&format!("v_or_b32 v{ROW}, v{ROW}, v7"));
            halves(&mut out, "v_min_u32", ROW, FREE);
            ops(
                &mut out,
                &format!(
                    "v_add_nc_u32 v{ROW}, s14, v{ROW}
v_lshl_add_u32 v{FREE}, v4, 3, {}
s_mov_b32 exec_lo, 0x10001
v_cmpx_gt_u32 s10, v{FREE}
v_lshlrev_b32 v{FREE}, {}, v{FREE}
global_store_dwordx2 v{FREE}, v[{KEY}:{ROW}], s[8:9]
s_mov_b32 exec_lo, -1",
                    tile * TILE + at,
                    (RANKS * 8).trailing_zeros()
                ),
            );
        }
        if tile > 0 {
            out.label(&past);
        }
    }
    out.line("s_endpgm");
    out.finish()
}

/// Folds a register over each half of a wave's lanes by itself, by a commutative instruction of two operands.
fn halves(out: &mut Source, op: &str, value: usize, scratch: usize) {
    for mask in [1, 2, 4, 8] {
        ops(
            out,
            &format!(
                "v_mov_b32_dpp v{scratch}, v{value} row_xmask:{mask} row_mask:0xf bank_mask:0xf
{op} v{value}, v{scratch}, v{value}"
            ),
        );
    }
}

/// **The candidates of a readout.** Arguments: `0x00` the words of [`ranks`], `0x08` the lists of rows, [`CANDIDATES`] a
/// readout. A wave is a readout. The rows of the greatest scores stand, of equal ones the lower, in ascending order.
pub fn list() -> String {
    let mut out = Source::new(
        "nano_coarse_list_gfx1201_v1.s",
        "The 512 best of the rows that the coarse ranks name for a readout of the Nano head.",
    );
    const FROM: usize = 8;
    const TURNS: usize = RANKS / 32;
    const AT_ONCE: usize = 8;
    let key = |turn: usize| FROM + 2 * turn;
    ops(
        &mut out,
        &format!(
            "s_load_dwordx4 s[4:7], s[0:1], 0x0
v_and_b32 v0, 31, v0
v_lshlrev_b32 v1, 3, v0
s_mul_i32 s12, ttmp9, {}
s_mul_i32 s13, ttmp9, {}
s_waitcnt lgkmcnt(0)",
            RANKS * 8,
            CANDIDATES * 4
        ),
    );
    on(&mut out, 4, "s12");
    on(&mut out, 6, "s13");
    for turn in 0..TURNS {
        let v = key(turn);
        out.line(&format!(
            "global_load_dwordx2 v[{v}:{}], v1, s[4:5] offset:{}",
            v + 1,
            256 * turn
        ));
    }
    // how many keys `op` holds for, seen from s8, into s11
    let count = |out: &mut Source, op: &str, against: &str| {
        out.line("s_mov_b32 s11, 0");
        for some in (0..TURNS).step_by(AT_ONCE) {
            for at in 0..AT_ONCE {
                out.line(&format!(
                    "{op} s{}, {against}, v{}",
                    20 + at,
                    key(some + at)
                ));
            }
            for at in 0..AT_ONCE {
                out.line(&format!("s_bcnt1_i32_b32 s{0}, s{0}", 20 + at));
                out.line(&format!("s_add_u32 s11, s11, s{}", 20 + at));
            }
        }
    };
    out.comment("s8 the greatest number that so many keys reach, a bit at a time");
    ops(
        &mut out,
        "s_mov_b32 s8, 0x80000000
s_mov_b32 s9, 0x80000000
s_waitcnt vmcnt(0)",
    );
    out.label(".Lbit");
    out.line("s_add_u32 s10, s8, s9");
    count(&mut out, "v_cmp_le_i32", "s10");
    ops(
        &mut out,
        &format!(
            "s_cmp_ge_u32 s11, {CANDIDATES}
s_cselect_b32 s8, s10, s8
s_lshr_b32 s9, s9, 1
s_cmp_lg_u32 s9, 0
s_cbranch_scc1 .Lbit"
        ),
    );
    out.comment(
        "s13 how many that are equal to it still have a place, s14 those seen, s15 the rows listed",
    );
    count(&mut out, "v_cmp_lt_i32", "s8");
    ops(
        &mut out,
        &format!(
            "s_sub_u32 s13, {CANDIDATES}, s11
s_mov_b32 s14, 0
s_mov_b32 s15, 0"
        ),
    );
    for turn in 0..TURNS {
        let v = key(turn);
        ops(
            &mut out,
            &format!(
                "v_cmp_lt_i32 s16, s8, v{v}
v_cmp_eq_i32 s17, s8, v{v}
v_mbcnt_lo_u32_b32 v2, s17, 0
v_add_nc_u32 v2, s14, v2
v_cmp_gt_u32 s18, s13, v2
s_and_b32 s18, s18, s17
s_or_b32 s19, s16, s18
v_mbcnt_lo_u32_b32 v3, s19, 0
v_add_nc_u32 v3, s15, v3
v_lshlrev_b32 v3, 2, v3
s_bcnt1_i32_b32 s17, s17
s_add_u32 s14, s14, s17
s_bcnt1_i32_b32 s18, s19
s_add_u32 s15, s15, s18
s_mov_b32 exec_lo, s19
global_store_dword v3, v{}, s[6:7]
s_mov_b32 exec_lo, -1",
                v + 1
            ),
        );
    }
    out.line("s_endpgm");
    out.finish()
}

/// The storages of a candidate's row, by the number [`rows`] is told.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stored {
    Q8,
    Q5K,
    Q6K,
}

impl Stored {
    const ALL: [Self; 3] = [Self::Q8, Self::Q5K, Self::Q6K];
    /// Bytes from one of a lane's 32 columns to the next: 32 groups of them.
    const fn turn(self) -> usize {
        match self {
            Self::Q8 => 32 * 34,
            Self::Q5K => 4 * 176,
            Self::Q6K => 4 * 210,
        }
    }
}

/// Registers of [`rows`]: the readout's columns of a lane, their sums, and what a batch loads.
const COLUMN: usize = 24;
const SUMS: usize = COLUMN + 32 * TURNS;
const LOADED: usize = SUMS + TURNS;
/// Registers one turn of a candidate loads.
const LOADS: usize = 20;
/// What a lane knows of its place in a block: where the block begins, and its codes, bits and scales.
const BLOCK: usize = 2;
const CODES: usize = 3;
const BITS: usize = 4;
const GROUP: usize = 5;
const SHIFT: usize = 6;
const PLACE: usize = 7;
const SCORE: usize = 8;
const FREE: usize = 12;

/// **The whole score of each candidate.** Arguments: `0x00` the lists of [`list`], `0x08` the readouts, 3,072 words a row,
/// `0x10` and `0x18` where the matrix's first and last rows would begin if they all lay there, `0x20` how many the first are,
/// `0x24` the bytes of a row, `0x28` the scores, 512 words a readout, `0x30` the storage (0 `Q8_0`, 1 `Q5_K`, 2 `Q6_K`),
/// `0x34` the first of the last rows, `0x38` as `0x10` for the rows between. A wave takes eight candidates of a readout, a lane three times 32 neighbouring columns.
pub fn rows() -> String {
    let mut out = Source::new(
        "nano_coarse_rows_gfx1201_v1.s",
        "The scores of the Nano head's candidates against their stored rows of the output matrix.",
    );
    ops(
        &mut out,
        &format!(
            "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
s_load_dwordx4 s[28:31], s[0:1], 0x30
{LANES}
v_lshlrev_b32 v1, 7, v0
s_lshr_b32 s17, ttmp9, {}
s_mul_i32 s17, s17, {}
s_lshl_b32 s18, ttmp9, {}
s_waitcnt lgkmcnt(0)",
            (CANDIDATES / SHARE).trailing_zeros(),
            WIDTH * 4,
            (SHARE * 4).trailing_zeros()
        ),
    );
    on(&mut out, 6, "s17");
    on(&mut out, 4, "s18");
    on(&mut out, 14, "s18");
    for turn in 0..TURNS {
        for quad in 0..8 {
            let v = COLUMN + 32 * turn + 4 * quad;
            out.line(&format!(
                "global_load_dwordx4 v[{v}:{}], v1, s[6:7] offset:{}",
                v + 3,
                4096 * turn + 16 * quad
            ));
        }
    }
    out.line("s_waitcnt vmcnt(0)");
    for turn in 0..TURNS {
        let sum = SUMS + turn;
        out.line(&format!("v_mov_b32 v{sum}, 0"));
        for column in 0..32 {
            out.line(&format!(
                "v_add_f32 v{sum}, v{}, v{sum}",
                COLUMN + 32 * turn + column
            ));
        }
    }
    out.line(&format!("s_mov_b32 s19, {}", SHARE / BATCH));
    for (at, _) in Stored::ALL.iter().enumerate().skip(1) {
        out.line(&format!("s_cmp_eq_u32 s28, {at}"));
        out.line(&format!("s_cbranch_scc1 stored_{at}"));
    }
    for (at, stored) in Stored::ALL.into_iter().enumerate() {
        out.label(&format!("stored_{at}"));
        placed(&mut out, stored);
        out.label(&format!("batch_{at}"));
        ops(
            &mut out,
            "s_load_dwordx2 s[20:21], s[4:5], 0x0\ns_waitcnt lgkmcnt(0)",
        );
        for own in 0..BATCH {
            let (row, address) = (20 + own, 24 + 2 * own);
            ops(
                &mut out,
                &format!(
                    "s_cmp_lt_u32 s{row}, s12
s_cselect_b64 s[{address}:{}], s[8:9], s[30:31]
s_cmp_lt_u32 s{row}, s29
s_cselect_b64 s[{address}:{}], s[{address}:{}], s[10:11]
s_mul_hi_u32 s23, s{row}, s13
s_mul_i32 s22, s{row}, s13
s_add_u32 s{address}, s{address}, s22
s_addc_u32 s{}, s{}, s23",
                    address + 1,
                    address + 1,
                    address + 1,
                    address + 1,
                    address + 1
                ),
            );
            for turn in 0..TURNS {
                loaded(
                    &mut out,
                    stored,
                    LOADED + LOADS * (own * TURNS + turn),
                    address,
                    turn,
                );
            }
        }
        out.line("s_waitcnt vmcnt(0)");
        for own in 0..BATCH {
            let score = SCORE + own;
            out.line(&format!("v_mov_b32 v{score}, 0"));
            for turn in 0..TURNS {
                scored(
                    &mut out,
                    stored,
                    LOADED + LOADS * (own * TURNS + turn),
                    turn,
                    score,
                );
            }
            over_lanes(&mut out, score as u32, FREE as u32);
        }
        ops(
            &mut out,
            &format!(
                "v_mov_b32 v{FREE}, 0
s_mov_b32 exec_lo, 1
global_store_dwordx2 v{FREE}, v[{SCORE}:{}], s[14:15]
s_mov_b32 exec_lo, -1",
                SCORE + 1
            ),
        );
        on(&mut out, 4, &(BATCH * 4).to_string());
        on(&mut out, 14, &(BATCH * 4).to_string());
        ops(
            &mut out,
            &format!(
                "s_sub_u32 s19, s19, 1
s_cmp_lg_u32 s19, 0
s_cbranch_scc1 batch_{at}
s_endpgm"
            ),
        );
    }
    out.finish()
}

/// Where the first 32 columns of a lane lie in a stored row.
fn placed(out: &mut Source, stored: Stored) {
    let body = match stored {
        Stored::Q8 => format!("v_mul_u32_u24 v{BLOCK}, 34, v0"),
        // Eight groups of 32 a block. Two of them share a run of codes, the lower and the upper halves of its bytes.
        Stored::Q5K => format!(
            "v_lshrrev_b32 v{BLOCK}, 3, v0
v_mul_u32_u24 v{BLOCK}, 176, v{BLOCK}
v_and_b32 v{GROUP}, 7, v0
v_lshrrev_b32 v{CODES}, 1, v{GROUP}
v_lshl_add_u32 v{CODES}, v{CODES}, 5, v{BLOCK}
v_and_b32 v{SHIFT}, 1, v0
v_lshlrev_b32 v{SHIFT}, 2, v{SHIFT}
v_and_b32 v{PLACE}, 3, v0
v_lshlrev_b32 v{PLACE}, 3, v{PLACE}"
        ),
        // Four groups a half block: two runs of codes, their lower halves first, and two bits more a column.
        Stored::Q6K => format!(
            "v_lshrrev_b32 v{BLOCK}, 3, v0
v_mul_u32_u24 v{BLOCK}, 210, v{BLOCK}
v_and_b32 v{GROUP}, 7, v0
v_lshrrev_b32 v{PLACE}, 2, v{GROUP}
v_lshl_add_u32 v{BITS}, v{PLACE}, 5, v{BLOCK}
v_lshl_add_u32 v{CODES}, v{PLACE}, 6, v{BLOCK}
v_and_b32 v{SHIFT}, 1, v0
v_lshl_add_u32 v{CODES}, v{SHIFT}, 5, v{CODES}
v_and_b32 v{SHIFT}, 2, v0
v_lshlrev_b32 v{SHIFT}, 1, v{SHIFT}
v_and_b32 v{PLACE}, 3, v0
v_lshlrev_b32 v{PLACE}, 1, v{PLACE}
v_lshl_add_u32 v{GROUP}, v{GROUP}, 1, v{BLOCK}"
        ),
    };
    ops(out, &body);
}

/// Issues the loads of 32 columns of a lane, from the row at the scalar pair `address`.
fn loaded(out: &mut Source, stored: Stored, to: usize, address: usize, turn: usize) {
    let own = turn * stored.turn();
    let mut load = |kind: &str, first: usize, words: usize, lane: usize, offset: usize| {
        let to = to + first;
        let to = if words > 1 {
            format!("v[{to}:{}]", to + words - 1)
        } else {
            format!("v{to}")
        };
        out.line(&format!(
            "{kind} {to}, v{lane}, s[{address}:{}] offset:{}",
            address + 1,
            own + offset
        ));
    };
    match stored {
        Stored::Q8 => {
            load("global_load_ushort", 0, 1, BLOCK, 0);
            load("global_load_dwordx4", 1, 4, BLOCK, 2);
            load("global_load_dwordx4", 5, 4, BLOCK, 18);
        }
        Stored::Q5K => {
            load("global_load_dwordx4", 0, 4, BLOCK, 0);
            load("global_load_dwordx4", 4, 4, BLOCK, 16);
            load("global_load_dwordx4", 8, 4, BLOCK, 32);
            load("global_load_dwordx4", 12, 4, CODES, 48);
            load("global_load_dwordx4", 16, 4, CODES, 64);
        }
        Stored::Q6K => {
            load("global_load_ushort", 0, 1, BLOCK, 208);
            load("global_load_ushort", 1, 1, GROUP, 192);
            load("global_load_dwordx4", 4, 4, BITS, 128);
            load("global_load_dwordx4", 8, 4, BITS, 144);
            load("global_load_dwordx4", 12, 4, CODES, 0);
            load("global_load_dwordx4", 16, 4, CODES, 16);
        }
    }
}

/// Adds the products of 32 columns of a lane to its score.
fn scored(out: &mut Source, stored: Stored, from: usize, turn: usize, score: usize) {
    let (sum, half, free) = (FREE, FREE + 1, FREE + 2);
    let x = |column: usize| COLUMN + 32 * turn + column;
    let over = |out: &mut Source, codes: usize, words: std::ops::Range<usize>, sum: usize| {
        out.line(&format!("v_mov_b32 v{sum}, 0"));
        for word in words {
            for byte in 0..4 {
                ops(
                    out,
                    &format!(
                        "v_cvt_f32_ubyte{byte} v{free}, v{}
v_fmac_f32 v{sum}, v{free}, v{}",
                        codes + word,
                        x(4 * word + byte)
                    ),
                );
            }
        }
    };
    match stored {
        Stored::Q8 => {
            out.line(&format!("v_mov_b32 v{sum}, 0"));
            for column in 0..32 {
                ops(
                    out,
                    &format!(
                        "v_bfe_i32 v{free}, v{}, {}, 8
v_cvt_f32_i32 v{free}, v{free}
v_fmac_f32 v{sum}, v{free}, v{}",
                        from + 1 + column / 4,
                        8 * (column % 4),
                        x(column)
                    ),
                );
            }
            ops(
                out,
                &format!(
                    "v_cvt_f32_f16 v{free}, v{from}.l
v_fmac_f32 v{score}, v{free}, v{sum}"
                ),
            );
        }
        Stored::Q5K => {
            let codes = from + 12;
            for word in 0..8 {
                let (own, bits) = (codes + word, from + 4 + word);
                ops(
                    out,
                    &format!(
                        "v_lshrrev_b32 v{own}, v{SHIFT}, v{own}
v_and_b32 v{own}, 0x0f0f0f0f, v{own}
v_lshrrev_b32 v{bits}, v{GROUP}, v{bits}
v_and_b32 v{bits}, 0x01010101, v{bits}
v_lshl_or_b32 v{own}, v{bits}, 4, v{own}"
                    ),
                );
            }
            over(out, codes, 0..8, sum);
            // The scale and the least value of a group are six bits of twelve bytes.
            let [first, second, third] = [1, 2, 3].map(|word| from + word);
            ops(
                out,
                &format!(
                    "v_cmp_gt_u32 vcc_lo, 4, v{GROUP}
v_and_b32 v{free}, 0x0f0f0f0f, v{third}
v_lshrrev_b32 v{half}, 6, v{first}
v_and_b32 v{half}, 0x03030303, v{half}
v_lshl_or_b32 v{free}, v{half}, 4, v{free}
v_and_b32 v{first}, 0x3f3f3f3f, v{first}
v_cndmask_b32 v{first}, v{free}, v{first}, vcc_lo
v_lshrrev_b32 v{free}, 4, v{third}
v_and_b32 v{free}, 0x0f0f0f0f, v{free}
v_lshrrev_b32 v{half}, 6, v{second}
v_and_b32 v{half}, 0x03030303, v{half}
v_lshl_or_b32 v{free}, v{half}, 4, v{free}
v_and_b32 v{second}, 0x3f3f3f3f, v{second}
v_cndmask_b32 v{second}, v{free}, v{second}, vcc_lo
v_lshrrev_b32 v{first}, v{PLACE}, v{first}
v_lshrrev_b32 v{second}, v{PLACE}, v{second}
v_cvt_f32_ubyte0 v{first}, v{first}
v_cvt_f32_ubyte0 v{second}, v{second}
v_cvt_f32_f16 v{free}, v{from}.l
v_cvt_f32_f16 v{half}, v{from}.h
v_mul_f32 v{first}, v{free}, v{first}
v_mul_f32 v{second}, v{half}, v{second}
v_mul_f32 v{sum}, v{first}, v{sum}
v_fma_f32 v{sum}, -v{second}, v{}, v{sum}
v_add_f32 v{score}, v{score}, v{sum}",
                    SUMS + turn
                ),
            );
        }
        Stored::Q6K => {
            let codes = from + 12;
            for word in 0..8 {
                let (own, bits) = (codes + word, from + 4 + word);
                ops(
                    out,
                    &format!(
                        "v_lshrrev_b32 v{own}, v{SHIFT}, v{own}
v_and_b32 v{own}, 0x0f0f0f0f, v{own}
v_lshrrev_b32 v{bits}, v{PLACE}, v{bits}
v_and_b32 v{bits}, 0x03030303, v{bits}
v_lshl_or_b32 v{own}, v{bits}, 4, v{own}"
                    ),
                );
            }
            out.line(&format!("v_cvt_f32_f16 v{from}, v{from}.l"));
            for side in 0..2 {
                out.line(&format!("v_mov_b32 v{sum}, 0"));
                for column in 16 * side..16 * (side + 1) {
                    ops(
                        out,
                        &format!(
                            "v_cvt_f32_ubyte{} v{free}, v{}
v_add_f32 v{free}, {:#x}, v{free}
v_fmac_f32 v{sum}, v{free}, v{}",
                            column % 4,
                            codes + column / 4,
                            (-32_f32).to_bits(),
                            x(column)
                        ),
                    );
                }
                ops(
                    out,
                    &format!(
                        "v_bfe_i32 v{free}, v{}, {}, 8
v_cvt_f32_i32 v{free}, v{free}
v_mul_f32 v{free}, v{from}, v{free}
v_fmac_f32 v{score}, v{free}, v{sum}",
                        from + 1,
                        8 * side
                    ),
                );
            }
        }
    }
}

/// **The best of a readout's candidates.** Arguments: `0x00` the scores of [`rows`], `0x08` the lists of [`list`], `0x10` a
/// record of 16 bytes a readout, `0x18` a word a readout. A wave is a readout. The record is that of a greedy pick, the token,
/// whether any score is above negative infinity, and that score's bits, and in its last word the token's share of the softmax
/// over the candidates (`tenta_quant::coarse_rows::share`), zero without a token. The word is the token again.
pub fn pick() -> String {
    let mut out = Source::new(
        "nano_coarse_pick_gfx1201_v1.s",
        "The best of the scored candidates of the Nano head.",
    );
    const QUADS: usize = CANDIDATES / 128;
    const AT_ONCE: usize = 4;
    const FROM: usize = 16;
    ops(
        &mut out,
        &format!(
            "s_load_dwordx8 s[4:11], s[0:1], 0x0
{LANES}
v_lshlrev_b32 v2, 4, v0
s_mul_i32 s12, ttmp9, {}
s_lshl_b32 s13, ttmp9, 4
s_lshl_b32 s14, ttmp9, 2
v_mov_b32 v3, {:#x}
v_mov_b32 v4, -1
s_waitcnt lgkmcnt(0)",
            CANDIDATES * 4,
            f32::NEG_INFINITY.to_bits()
        ),
    );
    for (base, bytes) in [(4, "s12"), (6, "s12"), (8, "s13"), (10, "s14")] {
        on(&mut out, base, bytes);
    }
    // v5 is the number of a lane's first score of a group of 128.
    out.line("v_mov_b32 v5, v1");
    for part in 0..QUADS / AT_ONCE {
        for quad in 0..AT_ONCE {
            let v = FROM + 4 * quad;
            out.line(&format!(
                "global_load_dwordx4 v[{v}:{}], v2, s[4:5] offset:{}",
                v + 3,
                512 * (part * AT_ONCE + quad)
            ));
        }
        out.line("s_waitcnt vmcnt(0)");
        for quad in 0..AT_ONCE {
            for word in 0..4 {
                let own = FROM + 4 * quad + word;
                ops(
                    &mut out,
                    &format!(
                        "v_cmp_gt_f32 vcc_lo, v{own}, v3
v_cndmask_b32 v3, v3, v{own}, vcc_lo
v_cndmask_b32 v4, v4, v5, vcc_lo
v_add_nc_u32 v5, 1, v5"
                    ),
                );
            }
            out.line("v_add_nc_u32 v5, 124, v5");
        }
    }
    ops(&mut out, "v_mov_b32 v6, v3");
    folded(&mut out, "v_max_num_f32", 6, 7);
    ops(
        &mut out,
        "v_cmp_eq_f32 vcc_lo, v3, v6
v_mov_b32 v7, -1
v_cndmask_b32 v4, v7, v4, vcc_lo",
    );
    folded(&mut out, "v_min_u32", 4, 7);
    out.comment(
        "v13 the sum of the scores' exponentials below the best one, each lane's own first",
    );
    ops(
        &mut out,
        "v_mov_b32 v13, 0
s_mov_b32 s15, 0x3fb8aa3b",
    );
    const { assert!(QUADS == AT_ONCE, "a lane holds all its scores") };
    // A turn of its own for each kind, so that no sum reads an exponential right behind the unit that makes it.
    let scores = FROM..FROM + 4 * QUADS;
    for own in scores.clone() {
        out.line(&format!("v_sub_f32 v{own}, v{own}, v6"));
    }
    for own in scores.clone() {
        out.line(&format!("v_mul_f32 v{own}, s15, v{own}"));
    }
    for own in scores.clone() {
        out.line(&format!("v_exp_f32 v{own}, v{own}"));
    }
    for own in scores {
        out.line(&format!("v_add_f32 v13, v{own}, v13"));
    }
    folded(&mut out, "v_add_f32", 13, 7);
    ops(
        &mut out,
        "v_rcp_f32 v13, v13
v_mov_b32 v8, -1
v_mov_b32 v9, 0
v_mov_b32 v10, v6
v_mov_b32 v11, 0
v_mov_b32 v12, 0
v_cmp_ne_u32 vcc_lo, -1, v4
s_wait_alu 0
s_and_b32 exec_lo, vcc_lo, 1
s_cbranch_execz nothing
v_lshlrev_b32 v4, 2, v4
global_load_dword v8, v4, s[6:7]
v_mov_b32 v9, 1
v_mov_b32 v11, v13
s_waitcnt vmcnt(0)",
    );
    out.label("nothing");
    ops(
        &mut out,
        "s_mov_b32 exec_lo, 1
global_store_dwordx4 v12, v[8:11], s[8:9]
global_store_dword v12, v8, s[10:11]
s_endpgm",
    );
    out.finish()
}
