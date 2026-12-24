// =============================================================================
// File: nano_product_tiles.rs
// Description: One wave for eight rows of an F32 or BF16 matrix over eight or sixteen token rows, each stored word read once.
// Example: kernel-forge nano-product-tiles backends/amd/asm/nano_product_tiles_gfx1201_v1.s
// =============================================================================
//! The multi-row form of `nano_product`. A lane holds one column of every 32, as there, and keeps one
//! sum for each pair of a matrix row and a token row. Each sum adds the products of its own row in
//! block order with one FMA a product, and the five additions of the reduction pair the same lanes in
//! the same order. A result therefore has the bits `nano_product` gives for that row alone, whatever
//! else its tile holds.
//!
//! These types have no matrix unit and four or two bytes an element, so a product is bound by the
//! bytes a wave loads for it. A wave of eight matrix rows and sixteen token rows loads 24 words for
//! 128 products. The four waves of a group take 32 matrix rows over the same token rows at nearly the
//! same time, so three of them find the inputs in the cache beside them.
//!
//! A dispatch covers many tiles. A tile is the 64-byte record of `nano_expert_tiles`: which rows of
//! the matrix buffer, which token rows, where the results go. Workgroup `block * tiles + tile` takes
//! the 32 matrix rows of `block`. The last block may have fewer, any count of whole fours.

use super::nano_product::{activation, load, ops};
use crate::asm::{LoadQueue, Source};

/// Matrix rows of one wave, and of one group.
const MATRIX: usize = 8;
const GROUP: usize = 4 * MATRIX;
/// Columns of one turn of the row loop, in steps of 32, and the steps whose stored words are on their way at once.
const ROW_STEPS: usize = 8;
const STEPS_AHEAD: usize = 4;

/// Scratch and the sums. Two steps of inputs lie behind them, and then the stored words.
const KEEP: usize = 4;
const FREE: usize = 12;
const SUM: usize = 16;

/// The row bases of the inputs and of the matrix, two scalars each, then the lanes of the reduction.
const XS: usize = 36;
const ROWS: usize = 68;
const CROSS: usize = 84;
const MASKS: usize = 86;
/// GGUF type and stored bytes of 256 columns.
const TYPES: [(u32, usize); 2] = [(0, 1024), (30, 512)];

/// A wave over eight or sixteen token rows.
#[derive(Clone, Copy)]
struct Wave {
    tokens: usize,
}

impl Wave {
    const fn sums(self) -> usize {
        MATRIX * self.tokens
    }
    const fn x(self, step: usize, token: usize) -> usize {
        SUM + self.sums() + step % 2 * self.tokens + token
    }
    const fn weight(self, step: usize, row: usize) -> usize {
        SUM + self.sums() + 2 * self.tokens + step % STEPS_AHEAD * MATRIX + row
    }
}

pub fn write() -> String {
    let mut out = Source::new(
        "nano_product_tiles_gfx1201_v1.s",
        "Nano matrix products of eight matrix rows and up to sixteen token rows a wave over F32 and BF16 rows.",
    );
    out.comment("weights, inputs, output, turns of 256 columns, GGUF type, matrix rows");
    out.comment("tile records, tiles, 2^32 / tiles rounded up, bytes between output rows");
    out.comment("a record: weight bytes, output bytes, live token rows, 0, sixteen 16-bit input offsets in KiB");
    out.comment("type bit 31 stores (16 * tanh(max(sum, 0) / 16))^2 instead of the row sum");
    ops(
        &mut out,
        &format!(
            "s_load_dwordx16 s[4:19], s[0:1], 0x0
s_mov_b32 s98, ttmp9
v_lshrrev_b32 v1, 5, v0
v_and_b32 v0, 31, v0
v_readfirstlane_b32 s96, v1
v_lshlrev_b32 v1, 2, v0
s_waitcnt lgkmcnt(0)
s_cmp_eq_u32 s10, 0
s_cbranch_scc1 .Ldone
s_mul_hi_u32 s99, s98, s17
s_cmp_eq_u32 s16, 1
s_cselect_b32 s99, s98, s99
s_mul_i32 s100, s99, s16
s_sub_u32 s98, s98, s100
s_lshl_b32 s98, s98, 6
s_add_u32 s14, s14, s98
s_addc_u32 s15, s15, 0
s_mul_i32 s99, s99, {GROUP}
s_mul_i32 s96, s96, {MATRIX}
s_add_u32 s99, s99, s96
s_cmp_ge_u32 s99, s12
s_cbranch_scc1 .Ldone
s_load_dwordx16 s[20:35], s[14:15], 0x0
s_sub_u32 s97, s12, s99
s_lshr_b32 s101, s11, 31
s_and_b32 s11, s11, 0x7fffffff
s_mov_b32 s{CROSS}, 0x76543210
s_mov_b32 s{}, 0xfedcba98
s_mov_b32 s{MASKS}, 0xffff0000
s_mov_b32 s{}, 0xff00ff00
s_mov_b32 s{}, 0xf0f0f0f0
s_mov_b32 s{}, 0xcccccccc
s_mov_b32 s{}, 0xaaaaaaaa
s_waitcnt lgkmcnt(0)
s_add_u32 s4, s4, s20
s_addc_u32 s5, s5, 0
s_add_u32 s8, s8, s21
s_addc_u32 s9, s9, 0
s_lshl_b32 s98, s99, 2
s_add_u32 s8, s8, s98
s_addc_u32 s9, s9, 0
s_cmp_gt_u32 s22, 8
s_cbranch_scc1 .Lwide",
            CROSS + 1,
            MASKS + 1,
            MASKS + 2,
            MASKS + 3,
            MASKS + 4,
        ),
    );
    for tokens in [8, 16] {
        if tokens == 16 {
            out.label(".Lwide");
        }
        tile(&mut out, Wave { tokens });
    }
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

// The whole of a tile of one width: its input rows, the loop of its type, the reduction and the store.
fn tile(out: &mut Source, wave: Wave) {
    let tokens = wave.tokens;
    for token in 0..tokens {
        let (to, pair) = (XS + 2 * token, 24 + token / 2);
        if token % 2 == 0 {
            out.line(&format!("s_and_b32 s98, s{pair}, 0xffff"));
        } else {
            out.line(&format!("s_lshr_b32 s98, s{pair}, 16"));
        }
        out.line("s_lshl_b32 s98, s98, 10");
        out.line(&format!("s_add_u32 s{to}, s6, s98"));
        out.line(&format!("s_addc_u32 s{}, s7, 0", to + 1));
    }
    for sum in (SUM..SUM + wave.sums()).step_by(2) {
        out.line(&format!(
            "v_dual_mov_b32 v{sum}, 0 :: v_dual_mov_b32 v{}, 0",
            sum + 1
        ));
    }
    for (code, _) in TYPES {
        out.line(&format!("s_cmp_eq_u32 s11, {code}"));
        out.line(&format!("s_cbranch_scc1 .Ltype{code}x{tokens}"));
    }
    out.line("s_branch .Ldone");
    for (code, bytes) in TYPES {
        turns(out, wave, code, bytes);
    }
    out.label(&format!(".Lreduce{tokens}"));
    reduce(out, wave);
    out.line("s_cmp_eq_u32 s101, 0");
    out.line(&format!("s_cbranch_scc1 .Lstore{tokens}"));
    for sum in SUM..SUM + wave.sums() / 32 {
        activation(out, sum, KEEP);
    }
    out.label(&format!(".Lstore{tokens}"));
    store(out, wave);
    out.line("s_branch .Ldone");
}

// The row loop of one type. v1 and v2 are the offsets of this lane's inputs and of its stored words. They move on once a
// turn, when no load is in flight.
fn turns(out: &mut Source, wave: Wave, code: u32, bytes: usize) {
    let tokens = wave.tokens;
    out.label(&format!(".Ltype{code}x{tokens}"));
    // A last wave of four matrix rows reads them twice and stores them once.
    ops(
        out,
        &format!(
            "s_mul_i32 s96, s10, {bytes}
s_mul_i32 s98, s96, s99
s_add_u32 s{ROWS}, s4, s98
s_addc_u32 s{}, s5, 0",
            ROWS + 1
        ),
    );
    for row in 1..MATRIX {
        let (to, from) = (ROWS + 2 * row, ROWS + 2 * (row - 1));
        if row == 4 {
            ops(
                out,
                &format!(
                    "s_lshl_b32 s98, s96, 2
s_cmp_gt_u32 s97, 4
s_cselect_b32 s98, s98, 0
s_add_u32 s{to}, s{ROWS}, s98
s_addc_u32 s{}, s{}, 0",
                    to + 1,
                    ROWS + 1
                ),
            );
            continue;
        }
        out.line(&format!("s_add_u32 s{to}, s{from}, s96"));
        out.line(&format!("s_addc_u32 s{}, s{}, 0", to + 1, from + 1));
    }
    let width = if code == 0 { 2 } else { 1 };
    out.line(&format!("v_lshlrev_b32 v2, {width}, v0"));
    out.label(&format!(".Lturn{code}x{tokens}"));
    turn(out, wave, code);
    ops(
        out,
        &format!(
            "v_add_u32 v1, 1024, v1
v_add_u32 v2, {bytes}, v2
s_sub_u32 s10, s10, 1
s_cmp_lg_u32 s10, 0
s_cbranch_scc1 .Lturn{code}x{tokens}
s_branch .Lreduce{tokens}"
        ),
    );
}

fn row_base(row: usize) -> String {
    format!("s[{}:{}]", ROWS + 2 * row, ROWS + 2 * row + 1)
}

/// The inputs of one step, one register a token row. Two steps are held at a time.
fn inputs(out: &mut Source, queue: &mut LoadQueue, wave: Wave, step: usize) {
    for token in 0..wave.tokens {
        let base = format!("s[{}:{}]", XS + 2 * token, XS + 2 * token + 1);
        load(out, "dword", wave.x(step, token), 1, &base, step * 128);
    }
    queue.issue(&format!("x{step}"), wave.tokens);
}

/// Every weight of a step times every token row's input. Neighbours in both directions share an
/// instruction, which gives its halves different register banks and one even and one odd sum.
fn products(out: &mut Source, wave: Wave, step: usize) {
    let half = |token: usize, row: usize| {
        let sum = SUM + token * MATRIX + row;
        format!(
            "v_dual_fmac_f32 v{sum}, v{}, v{}",
            wave.weight(step, row),
            wave.x(step, token)
        )
    };
    for token in (0..wave.tokens).step_by(2) {
        for row in (0..MATRIX).step_by(2) {
            for other in 0..2 {
                let (one, two) = (half(token + other, row), half(token + 1 - other, row + 1));
                out.line(&format!("{one} :: {two}"));
            }
        }
    }
}

// One turn: its stored words are loaded four steps ahead, and the inputs of the first two steps follow the weights they meet.
fn turn(out: &mut Source, wave: Wave, code: u32) {
    let (kind, block) = if code == 0 {
        ("dword", 128)
    } else {
        ("ushort", 64)
    };
    let mut queue = LoadQueue::default();
    let weights = |out: &mut Source, queue: &mut LoadQueue, step: usize| {
        for row in 0..MATRIX {
            load(
                out,
                kind,
                wave.weight(step, row),
                2,
                &row_base(row),
                step * block,
            );
        }
        queue.issue(&format!("w{step}"), MATRIX);
    };
    for step in 0..STEPS_AHEAD {
        weights(out, &mut queue, step);
        if step < 2 {
            inputs(out, &mut queue, wave, step);
        }
    }
    for step in 0..ROW_STEPS {
        queue.wait(out, &format!("w{step}"));
        if code == 30 {
            for row in 0..MATRIX {
                let word = wave.weight(step, row);
                out.line(&format!("v_lshlrev_b32 v{word}, 16, v{word}"));
            }
        }
        queue.wait(out, &format!("x{step}"));
        products(out, wave, step);
        if step + 2 < ROW_STEPS {
            inputs(out, &mut queue, wave, step + 2);
        }
        if step + STEPS_AHEAD < ROW_STEPS {
            weights(out, &mut queue, step + STEPS_AHEAD);
        }
    }
}

// The five additions of `nano_product`, on all sums. After the addition at a distance both lanes of a
// pair hold the same value, so the lanes with that bit set can carry the sum of another pair of rows.
// The first addition, whose lanes are far apart, moves two sums at once. At the end lane `l` of register
// `r` holds sum `r + l * registers`.
fn reduce(out: &mut Source, wave: Wave) {
    let mut held = wave.sums() / 2;
    for four in (SUM..SUM + held).step_by(4) {
        for i in 0..4 {
            let (one, two, moved) = (four + i, four + held + i, FREE + i);
            ops(
                out,
                &format!(
                    "v_cndmask_b32 v{moved}, v{two}, v{one}, s{MASKS}
v_cndmask_b32 v{one}, v{one}, v{two}, s{MASKS}"
                ),
            );
        }
        for moved in FREE..FREE + 4 {
            out.line(&format!(
                "v_permlanex16_b32 v{moved}, v{moved}, s{CROSS}, s{}",
                CROSS + 1
            ));
        }
        for i in (0..4).step_by(2) {
            let (one, moved) = (four + i, FREE + i);
            out.line(&format!(
                "v_dual_add_f32 v{one}, v{one}, v{moved} :: v_dual_add_f32 v{}, v{}, v{}",
                one + 1,
                one + 1,
                moved + 1
            ));
        }
    }
    for (level, distance) in [(1, 8), (2, 4), (3, 2), (4, 1)] {
        for sum in SUM..SUM + held {
            out.line(&format!(
                "v_add_f32_dpp v{sum}, v{sum}, v{sum} row_xmask:{distance} row_mask:0xf bank_mask:0xf"
            ));
        }
        held /= 2;
        for sum in SUM..SUM + held {
            out.line(&format!(
                "v_cndmask_b32 v{sum}, v{sum}, v{}, s{}",
                sum + held,
                MASKS + level
            ));
        }
    }
    assert_eq!(held, wave.sums() / 32);
}

// Neither a token row past the live ones nor a matrix row past the last is stored.
fn store(out: &mut Source, wave: Wave) {
    // Sum `token * 8 + row` lies in register `sum % registers` of lane `sum / registers`: 16 token rows leave a lane four
    // matrix rows of one of them, and 8 leave it two.
    let registers = wave.sums() / 32;
    let parts = MATRIX / registers;
    ops(
        out,
        &format!(
            "v_and_b32 v4, {}, v0
v_lshlrev_b32 v4, {}, v4
v_lshrrev_b32 v5, {}, v0
v_mul_u32_u24 v6, s18, v5
v_lshl_add_u32 v6, v4, 2, v6
v_cmp_gt_u32 vcc_lo, s22, v5
s_and_saveexec_b32 s98, vcc_lo
v_cmp_gt_u32 vcc_lo, s97, v4
s_and_saveexec_b32 s98, vcc_lo
global_store_dwordx{registers} v6, v[{SUM}:{}], s[8:9]
s_wait_storecnt 0x0",
            parts - 1,
            registers.ilog2(),
            parts.ilog2(),
            SUM + registers - 1
        ),
    );
}
