// =============================================================================
// File: nano_head.rs
// Description: The programs only NemoChonk Nano's own prediction head needs on gfx1201: the two normed rows it reads beside each other, and the attention of a row over a ring of key and value halves.
// Example: kernel-forge nano-head-dots backends/amd/asm/nano_head_dots_gfx1201_v1.s
// =============================================================================

//! **The head's attention knows no positions and reads at most [`NANO_CHOSEN_POSITIONS`] of them**, so a seat's cache is a
//! ring of as many entries and no index picks among them. A ring lies whole on one card: its keys, then its values, each
//! [`NANO_HEAD_ENTRY`] bytes an entry, in half precision as the head's cache is stored.
//!
//! Every program finds a row by its entry of [`NANO_HEAD_ROW`] bytes: the address of the normed row before it, the address
//! of its seat's ring and the place in the ring that the row takes. No program reads another row, and no sum depends on how
//! many rows a launch has.

use super::nano_product::ops;
use super::nano_recurrent::over_lanes;
use super::nano_sparse::{NANO_CHOSEN_POSITIONS, NANO_SUM_RUN};
use crate::asm::Source;

/// Bytes of a row's entry: `0x00` the address of the row before, `0x08` the address of the ring, `0x10` the place in it.
pub const NANO_HEAD_ROW: usize = 32;
/// Bytes of a key or of a value of the ring.
pub const NANO_HEAD_ENTRY: usize = 512;
/// Places of a ring behind a row's own that the row does not see, a power of two past the most rows a draft reads ahead:
/// they hold what earlier drafts guessed and the target did not take.
pub const NANO_HEAD_AHEAD: usize = 8;
/// Bytes from a ring's keys to its values.
pub const NANO_HEAD_VALUES: usize = NANO_CHOSEN_POSITIONS * NANO_HEAD_ENTRY;
/// Columns of a residual row.
const WIDTH: usize = 3072;
/// Positions of a ring one wave of [`dots`] takes, two a lane.
const POSITIONS: usize = 64;
const SETS: usize = 2;

/// Moves the scalar pair `base` on by `bytes` for every row before `row`.
fn behind(out: &mut Source, base: u32, row: &str, bytes: usize) {
    out.line(&format!("s_mul_i32 s46, {row}, {bytes}"));
    out.line(&format!("s_add_u32 s{base}, s{base}, s46"));
    out.line(&format!("s_addc_u32 s{0}, s{0}, 0", base + 1));
}

/// The two halves of a word as neighbours.
fn widened(out: &mut Source, to: usize, from: usize) {
    out.line(&format!("v_cvt_f32_f16 v{to}, v{from}.l"));
    out.line(&format!("v_cvt_f32_f16 v{}, v{from}.h", to + 1));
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

/// **A row's key and value into the ring of its seat.** Arguments: `0x00` the keys and `0x08` the values, 256 a row, `0x10`
/// the entries. A wave is a row, a lane eight neighbouring columns of both.
pub fn store() -> String {
    let mut out = Source::new(
        "nano_head_store_gfx1201_v1.s",
        "The halves of one row's key and value in its seat's ring of the Nano head.",
    );
    ops(
        &mut out,
        &format!(
            "s_load_dwordx4 s[4:7], s[0:1], 0x0
s_load_dwordx2 s[8:9], s[0:1], 0x10
v_and_b32 v0, 31, v0
v_lshlrev_b32 v1, 5, v0
v_lshlrev_b32 v2, 4, v0
s_lshl_b32 s14, ttmp9, {}
s_waitcnt lgkmcnt(0)
s_add_u32 s8, s8, s14
s_addc_u32 s9, s9, 0
s_load_dwordx4 s[12:15], s[8:9], 0x8",
            NANO_HEAD_ROW.trailing_zeros()
        ),
    );
    for base in [4, 6] {
        behind(&mut out, base, "ttmp9", 1024);
    }
    for (to, base) in [(8, 4), (16, 6)] {
        for quad in 0..2 {
            let v = to + 4 * quad;
            out.line(&format!(
                "global_load_dwordx4 v[{v}:{}], v1, s[{base}:{}] offset:{}",
                v + 3,
                base + 1,
                16 * quad
            ));
        }
    }
    ops(
        &mut out,
        &format!(
            "s_waitcnt lgkmcnt(0)
s_mul_i32 s14, s14, {NANO_HEAD_ENTRY}
s_add_u32 s12, s12, s14
s_addc_u32 s13, s13, 0
s_waitcnt vmcnt(0)"
        ),
    );
    for word in 0..16 {
        let half = ["l", "h"][word % 2];
        out.line(&format!(
            "v_cvt_f16_f32 v{}.{half}, v{}",
            24 + word / 2,
            8 + word
        ));
    }
    ops(
        &mut out,
        &format!(
            "global_store_dwordx4 v2, v[24:27], s[12:13]
global_store_dwordx4 v2, v[28:31], s[12:13] offset:{NANO_HEAD_VALUES}
s_endpgm"
        ),
    );
    out.finish()
}

/// **The dots of a row's sixteen heads with the keys of its ring.** Arguments: `0x00` turned queries, `[rows][256][16]`,
/// `0x08` the entries, `0x10` how many places of its ring each row sees, `0x18` the dots, `[rows][2048][16]`, `0x20` the
/// binary logarithm of the waves of a row. Workgroup `row * waves + wave` takes 64 places, a lane two of them. A dot is one
/// fused chain in column order over 16. Places behind those a row sees get a dot too, which nothing reads. The
/// [`NANO_HEAD_AHEAD`] places after the row's own, round the ring, get -1e30, which has no weight.
pub fn dots() -> String {
    let mut out = Source::new(
        "nano_head_dots_gfx1201_v1.s",
        "The dots of sixteen query heads of the Nano head with 64 keys of a ring a wave.",
    );
    const SUM: usize = 8;
    const COLUMN: usize = 40;
    const HALVES: usize = 48;
    /// Columns of a load of keys, and of a stage of the queries.
    const TURN: usize = 16;
    const STAGE: usize = 2;
    ops(
        &mut out,
        &format!(
            "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dword s15, s[0:1], 0x20
v_and_b32 v0, 31, v0
s_waitcnt lgkmcnt(0)
s_lshr_b32 s16, ttmp9, s15
s_lshl_b32 s17, s16, 2
s_load_dword s18, s[8:9], s17
s_lshl_b32 s17, s16, {}
s_add_u32 s6, s6, s17
s_addc_u32 s7, s7, 0
s_load_dwordx2 s[12:13], s[6:7], 0x8
s_load_dword s20, s[6:7], 0x10
s_lshl_b32 s17, s16, s15
s_sub_u32 s17, ttmp9, s17
s_lshl_b32 s17, s17, {}
s_waitcnt lgkmcnt(0)
s_cmp_ge_u32 s17, s18
s_cbranch_scc1 .Ldone",
            NANO_HEAD_ROW.trailing_zeros(),
            POSITIONS.trailing_zeros()
        ),
    );
    behind(&mut out, 4, "s16", 256 * 64);
    behind(&mut out, 10, "s16", NANO_CHOSEN_POSITIONS * 64);
    ops(
        &mut out,
        &format!(
            "v_or_b32 v1, s17, v0
v_lshlrev_b32 v2, {}, v1",
            NANO_HEAD_ENTRY.trailing_zeros()
        ),
    );
    // two turns of the keys are under way, and two stages of the queries
    let halves = |set: usize, turn: usize| HALVES + 16 * (turn % 2) + 8 * set;
    let issue_keys = |out: &mut Source, turn: usize| {
        for set in 0..SETS {
            for quad in 0..2 {
                let v = halves(set, turn) + 4 * quad;
                out.line(&format!(
                    "global_load_dwordx4 v[{v}:{}], v2, s[12:13] offset:{}",
                    v + 3,
                    32 * NANO_HEAD_ENTRY * set + 32 * turn + 16 * quad
                ));
            }
        }
    };
    let bank = |stage: usize| 24 + (stage % 2) * 32;
    let issue = |out: &mut Source, stage: usize| {
        for column in 0..STAGE {
            let to = bank(stage) + 16 * column;
            out.line(&format!(
                "s_load_dwordx16 s[{to}:{}], s[4:5], {:#x}",
                to + 15,
                (STAGE * stage + column) * 64
            ));
        }
    };
    for i in 0..SETS * 16 {
        out.line(&format!("v_mov_b32 v{}, 0", SUM + i));
    }
    issue_keys(&mut out, 0);
    issue(&mut out, 0);
    let stages = TURN / STAGE;
    // the registers under way repeat every second turn, and the last two turns load nothing ahead
    let two_turns = |out: &mut Source, last: bool| {
        for turn in 0..2 {
            out.line("s_waitcnt vmcnt(0)");
            if !(last && turn == 1) {
                issue_keys(out, turn + 1);
            }
            for step in 0..stages {
                let stage = stages * turn + step;
                out.line("s_waitcnt lgkmcnt(0)");
                if !(last && stage + 1 == 2 * stages) {
                    issue(out, stage + 1);
                }
                for set in 0..SETS {
                    let (to, from) = (COLUMN + STAGE * set, halves(set, turn) + step);
                    widened(out, to, from);
                }
                for column in 0..STAGE {
                    for pair in 0..8 {
                        for set in 0..SETS {
                            let sum = SUM + 16 * set + 2 * pair;
                            let query = bank(stage) + 16 * column + 2 * pair;
                            let key = COLUMN + STAGE * set + column;
                            out.line(&format!(
                                "v_dual_fmac_f32 v{sum}, s{query}, v{key} :: v_dual_fmac_f32 v{}, s{}, v{key}",
                                sum + 1,
                                query + 1
                            ));
                        }
                    }
                }
            }
        }
    };
    ops(
        &mut out,
        &format!("s_mov_b32 s19, {}", 256 / (2 * TURN) - 1),
    );
    out.label(".Lturns");
    two_turns(&mut out, false);
    ops(
        &mut out,
        &format!(
            "v_add_nc_u32 v2, {}, v2
s_add_u32 s4, s4, {}
s_addc_u32 s5, s5, 0
s_sub_u32 s19, s19, 1
s_cmp_lg_u32 s19, 0
s_cbranch_scc1 .Lturns",
            2 * TURN * 2,
            2 * TURN * 64
        ),
    );
    two_turns(&mut out, true);
    for i in 0..SETS * 16 {
        out.line(&format!("v_mul_f32 v{0}, 0x3d800000, v{0}", SUM + i));
    }
    out.line(&format!("v_mov_b32 v4, {:#x}", (-1e30_f32).to_bits()));
    for set in 0..SETS {
        ops(
            &mut out,
            &format!(
                "s_sub_u32 s21, {}, s20
v_add_nc_u32 v3, s21, v1
v_and_b32 v3, {}, v3
v_cmp_gt_u32 vcc_lo, {NANO_HEAD_AHEAD}, v3",
                NANO_CHOSEN_POSITIONS + 32 * set - 1,
                NANO_CHOSEN_POSITIONS - 1
            ),
        );
        for i in 0..16 {
            out.line(&format!(
                "v_cndmask_b32 v{0}, v{0}, v4, vcc_lo",
                SUM + 16 * set + i
            ));
        }
    }
    out.line("v_lshlrev_b32 v1, 6, v1");
    for set in 0..SETS {
        for quad in 0..4 {
            let v = SUM + 16 * set + 4 * quad;
            out.line(&format!(
                "global_store_dwordx4 v1, v[{v}:{}], s[10:11] offset:{}",
                v + 3,
                2048 * set + 16 * quad
            ));
        }
    }
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// **The weighted sums of the values of a row's ring, a run of places a workgroup.** Arguments: `0x00` the entries, `0x08`
/// how many places each row sees, `0x10` the weights, `[rows][2048][16]`, `0x18` the runs' sums, `[rows][runs][16][256]`,
/// `0x20` the binary logarithm of the runs of a row. Workgroup `(row * runs + run) * 2 + half` is one wave over 128 columns
/// of the sixteen heads, a lane four of them. A run is one fused chain from zero, and a run no place falls into is zero.
pub fn sums() -> String {
    let mut out = Source::new(
        "nano_head_sums_gfx1201_v1.s",
        "The sums of 128 values of a ring of the Nano head by the weights of sixteen heads, 128 columns a wave.",
    );
    const SUM: usize = 64;
    const COLUMN: usize = 4;
    const HALVES: usize = 128;
    const TURN: usize = 16;
    ops(
        &mut out,
        &format!(
            "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dword s15, s[0:1], 0x20
v_and_b32 v0, 31, v0
s_lshr_b32 s16, ttmp9, 1
s_and_b32 s17, ttmp9, 1
s_waitcnt lgkmcnt(0)
s_lshr_b32 s20, s16, s15
s_lshl_b32 s21, s20, s15
s_sub_u32 s21, s16, s21
s_lshl_b32 s21, s21, {}
s_lshl_b32 s19, s20, 2
s_load_dword s18, s[6:7], s19
s_lshl_b32 s19, s20, {}
s_add_u32 s4, s4, s19
s_addc_u32 s5, s5, 0
s_load_dwordx2 s[12:13], s[4:5], 0x8",
            NANO_SUM_RUN.trailing_zeros(),
            NANO_HEAD_ROW.trailing_zeros()
        ),
    );
    behind(&mut out, 8, "s20", NANO_CHOSEN_POSITIONS * 64);
    behind(&mut out, 8, "s21", 64);
    ops(
        &mut out,
        &format!(
            "s_lshl_b32 s19, s17, 8
s_mul_i32 s22, s21, {NANO_HEAD_ENTRY}
s_add_u32 s19, s19, s22
s_add_u32 s19, s19, {NANO_HEAD_VALUES}
v_lshlrev_b32 v1, 3, v0
v_add_nc_u32 v1, s19, v1"
        ),
    );
    for i in 0..64 {
        out.line(&format!("v_mov_b32 v{}, 0", SUM + i));
    }
    // the registers under way repeat every second turn, and the last two turns load nothing ahead
    const PASS: usize = 2 * TURN;
    let weights = |entry: usize| 24 + (entry % 4) * 16;
    let issue_weights = |out: &mut Source, first: usize| {
        for entry in first..first + 2 {
            let to = weights(entry);
            out.line(&format!(
                "s_load_dwordx16 s[{to}:{}], s[8:9], {:#x}",
                to + 15,
                entry * 64
            ));
        }
    };
    let halves = |entry: usize| HALVES + 2 * (entry % PASS);
    let issue_values = |out: &mut Source, turn: usize| {
        for entry in turn * TURN..(turn + 1) * TURN {
            let v = halves(entry);
            out.line(&format!(
                "global_load_dwordx2 v[{v}:{}], v1, s[12:13] offset:{}",
                v + 1,
                NANO_HEAD_ENTRY * entry
            ));
        }
    };
    ops(
        &mut out,
        "s_waitcnt lgkmcnt(0)
s_cmp_le_u32 s18, s21
s_cbranch_scc1 .Lstore
s_sub_u32 s18, s18, s21",
    );
    issue_values(&mut out, 0);
    issue_weights(&mut out, 0);
    let pass = |out: &mut Source, last: bool| {
        for entry in 0..PASS {
            if entry > 0 {
                out.line(&format!("s_cmp_le_u32 s18, {entry}"));
                out.line("s_cbranch_scc1 .Lstore");
            }
            if entry % TURN == 0 {
                out.line("s_waitcnt vmcnt(0)");
                if !last || entry + TURN < PASS {
                    issue_values(out, entry / TURN + 1);
                }
            }
            if entry % 2 == 0 {
                out.line("s_waitcnt lgkmcnt(0)");
                if !last || entry + 2 < PASS {
                    issue_weights(out, entry + 2);
                }
            }
            for half in 0..2 {
                let (to, from) = (COLUMN + 2 * half, halves(entry) + half);
                widened(out, to, from);
            }
            for pair in 0..8 {
                for column in 0..4 {
                    let sum = SUM + 8 * pair + 2 * column;
                    let weight = weights(entry) + 2 * pair;
                    let value = COLUMN + column;
                    out.line(&format!(
                        "v_dual_fmac_f32 v{sum}, s{weight}, v{value} :: v_dual_fmac_f32 v{}, s{}, v{value}",
                        sum + 1,
                        weight + 1
                    ));
                }
            }
        }
    };
    ops(
        &mut out,
        &format!("s_mov_b32 s23, {}", NANO_SUM_RUN / PASS - 1),
    );
    out.label(".Lpasses");
    pass(&mut out, false);
    ops(
        &mut out,
        &format!(
            "s_cmp_le_u32 s18, {PASS}
s_cbranch_scc1 .Lstore
s_sub_u32 s18, s18, {PASS}
v_add_nc_u32 v1, {}, v1
s_add_u32 s8, s8, {}
s_addc_u32 s9, s9, 0
s_sub_u32 s23, s23, 1
s_cmp_lg_u32 s23, 0
s_cbranch_scc1 .Lpasses",
            PASS * NANO_HEAD_ENTRY,
            PASS * 64
        ),
    );
    pass(&mut out, true);
    out.label(".Lstore");
    out.comment("a lane's four columns of a head lie side by side in the row");
    out.line("s_waitcnt vmcnt(0) lgkmcnt(0)");
    behind(&mut out, 10, "s16", 16 * 256 * 4);
    ops(
        &mut out,
        "s_lshl_b32 s22, s17, 9
v_lshlrev_b32 v1, 4, v0
v_add_nc_u32 v1, s22, v1",
    );
    for head in 0..16 {
        for column in 0..4 {
            out.line(&format!(
                "v_mov_b32 v{}, v{}",
                4 + column,
                SUM + 8 * (head / 2) + 2 * column + head % 2
            ));
        }
        out.line(&format!(
            "global_store_dwordx4 v1, v[4:7], s[10:11] offset:{}",
            head * 1024
        ));
    }
    out.line("s_endpgm");
    out.finish()
}
