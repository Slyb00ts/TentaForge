// =============================================================================
// File: nano_coarse.rs
// Description: The pick of NemoChonk Nano's own prediction head on gfx1201 without its whole output matrix: a readout's codes as bit planes, the two best rows of every pool of 64 by a copy of one sign a weight, the whole scores of those, and the best of them.
// Example: kernel-forge nano-coarse-pools backends/amd/asm/nano_coarse_pools_gfx1201_v1.s
// =============================================================================

//! The copy, the codes and the rule that names the candidates are `tenta_quant::coarse_rows`, and [`codes`] and [`pools`]
//! have its bits. A signed sum over the codes of a row is their total less twice the codes under a negative sign, and the
//! latter is a count of bits for each of the eight planes of the codes.
//!
//! [`rows`] scores a candidate against its stored row in FP32, whose order of sums is its own: the target verifies every
//! token the head proposes. No program reads another readout, so a token does not depend on the rows beside it.

use super::nano_product::ops;
use super::nano_recurrent::over_lanes;
use super::sampling::divide_f32;
use crate::asm::Source;

const WIDTH: usize = 3072;
const VOCABULARY: usize = 262_144;
/// Words of a row's signs, and the planes of a code.
const WORDS: usize = WIDTH / 32;
const PLANES: usize = 8;
/// Bytes of a readout's planes: `[96][8]` words, the total of its codes behind them.
pub const NANO_COARSE_PLANES: usize = 4096;
const TOTAL: usize = WORDS * PLANES * 4;
/// Bytes of a band of 32 rows, and the rows and bands of a pool.
const BAND_BYTES: usize = 32 * (WORDS + 1) * 4;
const POOL: usize = 64;
const BANDS: usize = 2;
/// The rows of a pool that are scored whole, and those of a readout.
const KEPT: usize = 2;
const CANDIDATES: usize = VOCABULARY / POOL * KEPT;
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

/// **A readout in eight bits, as planes of bits.** Arguments: `0x00` the readouts, 3,072 words a row, `0x08` the planes. A
/// wave is a row, and a lane the columns of its number in every 32. Every value becomes its share of 127 of the greatest
/// magnitude, half to even. Word `[word][plane]` has a bit for each of 32 columns, and the total of the codes follows.
pub fn codes() -> String {
    let mut out = Source::new(
        "nano_coarse_codes_gfx1201_v1.s",
        "The eight-bit codes of a readout as planes of bits, for the coarse pick of the Nano head.",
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
s_mul_i32 s13, ttmp9, {NANO_COARSE_PLANES}
s_waitcnt lgkmcnt(0)",
            WIDTH * 4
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
    out.line("v_mov_b32 v2, 0");
    for word in 0..WORDS {
        let x = X + word;
        ops(
            &mut out,
            &format!(
                "v_mul_f32 v{x}, v{x}, v4
v_rndne_f32 v{x}, v{x}
v_cvt_i32_f32 v{x}, v{x}
v_add_nc_u32 v2, v2, v{x}"
            ),
        );
    }
    folded(&mut out, "v_add_nc_u32", 2, 3);
    for at in 0..WORDS * PLANES {
        let (word, plane) = (at / PLANES, at % PLANES);
        // turns, so that no scalar is read soon after its last use
        let bits = 44 + at % 32;
        ops(
            &mut out,
            &format!(
                "v_lshlrev_b32 v5, {}, v{}
v_cmp_gt_i32 s{bits}, 0, v5
v_writelane_b32 v{}, s{bits}, {}",
                31 - plane,
                X + word,
                TO + at / 32,
                at % 32
            ),
        );
    }
    for part in 0..WORDS * PLANES / 32 {
        out.line(&format!(
            "global_store_dword v1, v{}, s[6:7] offset:{}",
            TO + part,
            128 * part
        ));
    }
    ops(
        &mut out,
        &format!("global_store_dword v1, v2, s[6:7] offset:{TOTAL}\ns_endpgm"),
    );
    out.finish()
}

/// **The two best rows of a pool for every readout.** Arguments: `0x00` the copy, `0x08` the planes of [`codes`], `0x10` the
/// lists of rows, 8,192 a readout, `0x18` how many readouts. A wave is a pool, a lane one row of each of its two bands. A
/// row's signs are read once. Of equal rows the lower one stands, and a pool's two are in ascending order.
pub fn pools() -> String {
    let mut out = Source::new(
        "nano_coarse_pools_gfx1201_v1.s",
        "The two best of 64 rows of the output matrix's coarse copy, for the Nano head.",
    );
    const SIGNS: usize = 32;
    const COUNTS: usize = 8;
    const HALF: usize = 4;
    let signs = |band: usize, word: usize| SIGNS + band * (WORDS + 1) + word;
    let count = |band: usize, plane: usize| COUNTS + band * PLANES + plane;
    ops(
        &mut out,
        &format!(
            "s_load_dwordx8 s[4:11], s[0:1], 0x0\n{LANES}
s_mul_i32 s12, ttmp9, {}
s_lshl_b32 s13, ttmp9, {}
s_lshl_b32 s14, ttmp9, {}
v_mov_b32 v2, 0
v_mov_b32 v3, 0x80000000
s_waitcnt lgkmcnt(0)",
            BANDS * BAND_BYTES,
            (KEPT * 4).trailing_zeros(),
            POOL.trailing_zeros()
        ),
    );
    on(&mut out, 4, "s12");
    on(&mut out, 8, "s13");
    for band in 0..BANDS {
        for word in 0..=WORDS {
            out.line(&format!(
                "global_load_dword v{}, v1, s[4:5] offset:{}",
                signs(band, word),
                band * BAND_BYTES + word * 128
            ));
        }
    }
    // The planes come in halves, and one arrives while the other is read.
    let half = |out: &mut Source, at: usize| {
        let to = 32 + 32 * (at % 2);
        let from = at * HALF * PLANES * 4;
        for part in 0..2 {
            let to = to + 16 * part;
            out.line(&format!(
                "s_load_dwordx16 s[{to}:{}], s[6:7], {}",
                to + 15,
                from + 64 * part
            ));
        }
    };
    out.label("readout");
    out.line(&format!("s_load_dword s15, s[6:7], {TOTAL}"));
    half(&mut out, 0);
    for band in 0..BANDS {
        for plane in 0..PLANES {
            out.line(&format!("v_mov_b32 v{}, 0", count(band, plane)));
        }
    }
    out.line("s_waitcnt vmcnt(0)");
    for at in 0..WORDS / HALF {
        ops(&mut out, "s_waitcnt lgkmcnt(0)\ns_wait_alu 0");
        if at + 1 < WORDS / HALF {
            half(&mut out, at + 1);
        }
        for word in 0..HALF {
            for plane in 0..PLANES {
                let from = 32 + 32 * (at % 2) + word * PLANES + plane;
                for band in 0..BANDS {
                    let (own, count) = (signs(band, at * HALF + word), count(band, plane));
                    let free = 4 + (plane * BANDS + band) % 4;
                    ops(
                        &mut out,
                        &format!(
                            "v_and_b32 v{free}, s{from}, v{own}
v_bcnt_u32_b32 v{count}, v{free}, v{count}"
                        ),
                    );
                }
            }
        }
    }
    // A band's scores as whole numbers in the order of `f32::total_cmp`.
    for band in 0..BANDS {
        let key = count(band, PLANES - 1);
        out.line(&format!("v_sub_nc_u32 v{key}, 0, v{key}"));
        for plane in (0..PLANES - 1).rev() {
            out.line(&format!(
                "v_lshl_add_u32 v{key}, v{key}, 1, v{}",
                count(band, plane)
            ));
        }
        ops(
            &mut out,
            &format!(
                "v_lshlrev_b32 v{key}, 1, v{key}
v_sub_nc_u32 v{key}, s15, v{key}
v_cvt_f32_i32 v{key}, v{key}
v_mul_f32 v{key}, v{}, v{key}
v_ashrrev_i32 v4, 31, v{key}
v_lshrrev_b32 v4, 1, v4
v_xor_b32 v{key}, v{key}, v4",
                signs(band, WORDS)
            ),
        );
    }
    // The planes lay in the scalars of the lanes' folds.
    ops(
        &mut out,
        "s_wait_alu 0
s_mov_b32 s40, 0x76543210
s_mov_b32 s41, 0xfedcba98
s_wait_alu 0",
    );
    let [first, second] = [0, 1].map(|band| count(band, PLANES - 1));
    for place in 0..KEPT {
        // Its own scalars, for a vector instruction reads the last two.
        let (at, bits) = (16 + place, 20 + 2 * place);
        ops(&mut out, &format!("v_max_i32 v4, v{first}, v{second}"));
        folded(&mut out, "v_max_i32", 4, 5);
        ops(
            &mut out,
            &format!(
                "v_cmp_eq_i32 s24, v{first}, v4
v_cmp_eq_i32 s25, v{second}, v4
s_wait_alu 0
s_ctz_i32_b64 s{at}, s[24:25]
s_lshl_b64 s[{bits}:{}], 1, s{at}
s_wait_alu 0
v_cndmask_b32 v{first}, v{first}, v3, s{bits}
v_cndmask_b32 v{second}, v{second}, v3, s{}",
                bits + 1,
                bits + 1
            ),
        );
    }
    ops(
        &mut out,
        "s_min_u32 s18, s16, s17
s_max_u32 s19, s16, s17
s_add_u32 s18, s18, s14
s_add_u32 s19, s19, s14
s_wait_alu 0
v_mov_b32 v4, s18
v_mov_b32 v5, s19
s_mov_b32 exec_lo, 1
global_store_dwordx2 v2, v[4:5], s[8:9]
s_mov_b32 exec_lo, -1",
    );
    on(&mut out, 6, &NANO_COARSE_PLANES.to_string());
    on(&mut out, 8, &(CANDIDATES * 4).to_string());
    ops(
        &mut out,
        "s_sub_u32 s10, s10, 1
s_cmp_lg_u32 s10, 0
s_cbranch_scc1 readout
s_endpgm",
    );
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

/// **The whole score of each candidate.** Arguments: `0x00` the lists of [`pools`], `0x08` the readouts, 3,072 words a row,
/// `0x10` and `0x18` where the matrix's first and last rows would begin if they all lay there, `0x20` how many the first are,
/// `0x24` the bytes of a row, `0x28` the scores, 8,192 words a readout, `0x30` the storage (0 `Q8_0`, 1 `Q5_K`, 2 `Q6_K`),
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

/// **The best of a readout's candidates.** Arguments: `0x00` the scores of [`rows`], `0x08` the lists of [`pools`], `0x10` a
/// record of 16 bytes a readout, `0x18` a word a readout. A wave is a readout. The record is that of a greedy pick: the
/// token, whether any score is above negative infinity, and that score's bits. The word is the token again.
pub fn pick() -> String {
    let mut out = Source::new(
        "nano_coarse_pick_gfx1201_v1.s",
        "The best of the scored candidates of the Nano head.",
    );
    const QUADS: usize = CANDIDATES / 128;
    const AT_ONCE: usize = 16;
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
    ops(
        &mut out,
        "v_mov_b32 v8, -1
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
