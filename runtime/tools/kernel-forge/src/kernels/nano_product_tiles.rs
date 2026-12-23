// =============================================================================
// File: nano_product_tiles.rs
// Description: One wave for four rows of an F32 or BF16 matrix over eight token rows, each stored word read once.
// Example: kernel-forge nano-product-tiles backends/amd/asm/nano_product_tiles_gfx1201_v1.s
// =============================================================================
//! The multi-row form of `nano_product`. A lane holds one column of every 32, as there, and keeps one
//! sum for each pair of a matrix row and a token row. Each sum adds the products of its own row in
//! block order with one FMA a product, and the five additions of the reduction pair the same lanes in
//! the same order. A result therefore has the bits `nano_product` gives for that row alone, whatever
//! else its tile holds.
//!
//! A dispatch covers many tiles. A tile is a 64-byte record: which rows of the matrix buffer, which
//! token rows, where the results go. Workgroup `quad * tiles + tile` takes the four matrix rows of
//! `quad`, so the tiles over one matrix read a stored block at nearly the same time.

use super::nano_product::{activation, load, ops};
use crate::asm::{LoadQueue, Source};

/// Matrix rows and token rows of one wave. The product is the lane count, which the reduction and the
/// store rely on.
const MATRIX: usize = 4;
const TOKENS: usize = 8;
/// Columns of one turn of the row loop, in steps of 32.
const ROW_STEPS: usize = 8;

/// Scratch, the sums, two steps of inputs, and the stored words of a turn.
const KEEP: usize = 4;
const FREE: usize = 12;
const SUM: usize = 16;
const INPUT: usize = 48;
const WEIGHT: usize = 64;

/// The row bases of the matrix and of the inputs, two scalars each.
const ROWS: usize = 36;
const XS: usize = 44;
/// GGUF type and stored bytes of 256 columns.
const TYPES: [(u32, usize); 2] = [(0, 1024), (30, 512)];

pub fn write() -> String {
    let mut out = Source::new(
        "nano_product_tiles_gfx1201_v1.s",
        "Nano matrix products of four matrix rows and eight token rows a wave over F32 and BF16 rows.",
    );
    out.comment(
        "weights, inputs, output, turns of 256 columns, GGUF type, a table no type here reads",
    );
    out.comment("tile records, tiles, 2^32 / tiles rounded up, bytes between output rows");
    out.comment("a record: weight bytes, output bytes, live token rows, 0, eight input offsets");
    out.comment("type bit 31 stores (16 * tanh(max(sum, 0) / 16))^2 instead of the row sum");
    ops(
        &mut out,
        "s_load_dwordx16 s[4:19], s[0:1], 0x0
s_mov_b32 s60, ttmp9
v_lshlrev_b32 v1, 2, v0
s_waitcnt lgkmcnt(0)
s_cmp_eq_u32 s10, 0
s_cbranch_scc1 .Ldone
s_mul_hi_u32 s61, s60, s17
s_cmp_eq_u32 s16, 1
s_cselect_b32 s61, s60, s61
s_mul_i32 s62, s61, s16
s_sub_u32 s60, s60, s62
s_lshl_b32 s60, s60, 6
s_add_u32 s14, s14, s60
s_addc_u32 s15, s15, 0
s_load_dwordx16 s[20:35], s[14:15], 0x0
s_lshr_b32 s63, s11, 31
s_and_b32 s11, s11, 0x7fffffff",
    );
    for i in 0..MATRIX * TOKENS {
        out.line(&format!("v_mov_b32 v{}, 0", SUM + i));
    }
    ops(
        &mut out,
        "s_waitcnt lgkmcnt(0)
s_add_u32 s4, s4, s20
s_addc_u32 s5, s5, 0
s_add_u32 s8, s8, s21
s_addc_u32 s9, s9, 0
s_lshl_b32 s60, s61, 4
s_add_u32 s8, s8, s60
s_addc_u32 s9, s9, 0",
    );
    for row in 0..TOKENS {
        let to = XS + 2 * row;
        out.line(&format!("s_add_u32 s{to}, s6, s{}", 24 + row));
        out.line(&format!("s_addc_u32 s{}, s7, 0", to + 1));
    }
    for (code, _) in TYPES {
        out.line(&format!("s_cmp_eq_u32 s11, {code}"));
        out.line(&format!("s_cbranch_scc1 .Ltype{code}"));
    }
    out.line("s_branch .Ldone");
    for (code, bytes) in TYPES {
        turns(&mut out, code, bytes);
    }
    out.label(".Lreduce");
    reduce(&mut out);
    out.line("s_cmp_eq_u32 s63, 0");
    out.line("s_cbranch_scc1 .Lstore");
    activation(&mut out, SUM, KEEP);
    out.label(".Lstore");
    // Lane 4n + m holds matrix row m of token row n. A row past the live ones is not stored.
    ops(
        &mut out,
        "v_and_b32 v4, 3, v0
v_lshlrev_b32 v4, 2, v4
v_lshrrev_b32 v5, 2, v0
v_mul_u32_u24 v6, s18, v5
v_add_u32 v4, v4, v6
v_cmp_gt_u32 vcc_lo, s22, v5
s_and_saveexec_b32 s60, vcc_lo
global_store_dword v4, v16, s[8:9]
s_wait_storecnt 0x0",
    );
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

// The row loop of one type. v1 and v2 are the offsets of this lane's inputs and of its stored words. They move on once a
// turn, when no load is in flight.
fn turns(out: &mut Source, code: u32, bytes: usize) {
    out.label(&format!(".Ltype{code}"));
    ops(
        out,
        &format!(
            "s_mul_i32 s62, s10, {bytes}
s_lshl_b32 s60, s62, 2
s_mul_i32 s60, s60, s61
s_add_u32 s36, s4, s60
s_addc_u32 s37, s5, 0"
        ),
    );
    for row in 1..MATRIX {
        let to = ROWS + 2 * row;
        out.line(&format!("s_add_u32 s{to}, s{}, s62", to - 2));
        out.line(&format!("s_addc_u32 s{}, s{}, 0", to + 1, to - 1));
    }
    let width = if code == 0 { 2 } else { 1 };
    out.line(&format!("v_lshlrev_b32 v2, {width}, v0"));
    out.label(&format!(".Lturn{code}"));
    turn(out, code);
    ops(
        out,
        &format!(
            "v_add_u32 v1, 1024, v1
v_add_u32 v2, {bytes}, v2
s_sub_u32 s10, s10, 1
s_cmp_lg_u32 s10, 0
s_cbranch_scc1 .Lturn{code}
s_branch .Lreduce"
        ),
    );
}

fn row_base(row: usize) -> String {
    format!("s[{}:{}]", ROWS + 2 * row, ROWS + 2 * row + 1)
}

/// The inputs of one step, one register a token row. Two steps are held at a time.
fn inputs(out: &mut Source, queue: &mut LoadQueue, step: usize) {
    for token in 0..TOKENS {
        let base = format!("s[{}:{}]", XS + 2 * token, XS + 2 * token + 1);
        load(out, "dword", x(step, token), 1, &base, step * 128);
    }
    queue.issue(&format!("x{step}"), TOKENS);
}
fn x(step: usize, token: usize) -> usize {
    INPUT + step % 2 * TOKENS + token
}

/// Every weight of a step times every token row's input. Neighbours in both directions share an
/// instruction, which gives its halves different register banks and one even and one odd sum.
fn products(out: &mut Source, step: usize, weights: usize) {
    let half = |token: usize, row: usize| {
        let (sum, weight) = (SUM + token * MATRIX + row, weights + row);
        format!("v_dual_fmac_f32 v{sum}, v{weight}, v{}", x(step, token))
    };
    for token in (0..TOKENS).step_by(2) {
        for row in (0..MATRIX).step_by(2) {
            for other in 0..2 {
                let (one, two) = (half(token + other, row), half(token + 1 - other, row + 1));
                out.line(&format!("{one} :: {two}"));
            }
        }
    }
}

// One turn: its stored words are loaded whole, and the inputs of the first two steps follow the weights they meet.
fn turn(out: &mut Source, code: u32) {
    let (kind, block) = if code == 0 {
        ("dword", 128)
    } else {
        ("ushort", 64)
    };
    let mut queue = LoadQueue::default();
    for step in 0..ROW_STEPS {
        for row in 0..MATRIX {
            let to = WEIGHT + step * MATRIX + row;
            load(out, kind, to, 2, &row_base(row), step * block);
        }
        queue.issue(&format!("w{step}"), MATRIX);
        if step < 2 {
            inputs(out, &mut queue, step);
        }
    }
    for step in 0..ROW_STEPS {
        let from = WEIGHT + step * MATRIX;
        queue.wait(out, &format!("w{step}"));
        if code == 30 {
            for row in from..from + MATRIX {
                out.line(&format!("v_lshlrev_b32 v{row}, 16, v{row}"));
            }
        }
        queue.wait(out, &format!("x{step}"));
        products(out, step, from);
        if step + 2 < ROW_STEPS {
            inputs(out, &mut queue, step + 2);
        }
    }
}

// The five additions of `nano_product`, on all sums. After the addition at a distance both lanes of a
// pair hold the same value, so the lanes with that bit set can carry the sum of another pair of rows.
// After the last one lane i of the first register holds sum i.
fn reduce(out: &mut Source) {
    ops(
        out,
        "s_mov_b32 s72, 0x76543210
s_mov_b32 s73, 0xfedcba98
s_mov_b32 s74, 0xffff0000
s_mov_b32 s75, 0xff00ff00
s_mov_b32 s76, 0xf0f0f0f0
s_mov_b32 s77, 0xcccccccc
s_mov_b32 s78, 0xaaaaaaaa",
    );
    let mut held = MATRIX * TOKENS;
    for (level, distance) in [16, 8, 4, 2, 1].into_iter().enumerate() {
        assert_eq!(held, 2 * distance);
        for sum in SUM..SUM + held {
            if distance == 16 {
                out.line(&format!("v_permlanex16_b32 v{FREE}, v{sum}, s72, s73"));
                out.line(&format!("v_add_f32 v{sum}, v{sum}, v{FREE}"));
            } else {
                out.line(&format!(
                    "v_add_f32_dpp v{sum}, v{sum}, v{sum} row_xmask:{distance} row_mask:0xf bank_mask:0xf"
                ));
            }
        }
        held /= 2;
        for sum in SUM..SUM + held {
            out.line(&format!(
                "v_cndmask_b32 v{sum}, v{sum}, v{}, s{}",
                sum + held,
                74 + level
            ));
        }
    }
}
