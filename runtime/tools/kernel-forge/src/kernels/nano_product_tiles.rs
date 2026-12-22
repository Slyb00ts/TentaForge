// =============================================================================
// File: nano_product_tiles.rs
// Description: One wave for four matrix rows over eight token rows, each stored block read and decoded once.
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

use super::nano_product::{activation, load, ops, widen};
use crate::asm::{LoadQueue, Source};

/// Matrix rows and token rows of one wave. The product is the lane count, which the reduction and the
/// store rely on.
const MATRIX: usize = 4;
const TOKENS: usize = 8;
/// Columns of one turn of the row loop, in steps of 32.
const ROW_STEPS: usize = 8;

/// Constants of a type: v4 to v7. Then the weights of a step, scratch, the sums, two steps of inputs.
const KEEP: usize = 4;
const WEIGHT: usize = 8;
const FREE: usize = 12;
const SUM: usize = 16;
const INPUT: usize = 48;
/// Stored bytes of a turn, and for Q6_K what they decode to.
const RAW: usize = 64;
const DECODED: usize = 108;

/// The row bases of the matrix and of the inputs, two scalars each.
const ROWS: usize = 36;
const XS: usize = 44;
/// Constants vector instructions read. Each is written once, before its first reader: gfx12 has a
/// hazard on a scalar pair that a vector instruction read and a scalar one writes again.
const FIXED: usize = 64;

/// GGUF type and stored bytes of 256 columns.
const TYPES: [(u32, usize); 7] = [
    (14, 210),
    (39, 136),
    (8, 272),
    (0, 1024),
    (30, 512),
    (21, 110),
    (18, 98),
];

pub fn write() -> String {
    let mut out = Source::new(
        "nano_product_tiles_gfx1201_v1.s",
        "Nano matrix products of four matrix rows and eight token rows a wave over unmodified blocks.",
    );
    out.comment("weights, inputs, output, turns of 256 columns, GGUF type, indexed lane table");
    out.comment("tile records, tiles, 2^32 / tiles rounded up, bytes between output rows");
    out.comment("a record: weight bytes, output bytes, live token rows, 0, eight input offsets");
    out.comment("type bit 31 stores (16 * tanh(max(sum, 0) / 16))^2 instead of the row sum");
    ops(
        &mut out,
        "s_load_dwordx16 s[4:19], s[0:1], 0x0
s_mov_b32 s60, ttmp9
v_lshlrev_b32 v1, 2, v0
v_mov_b32 v3, 0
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

// The row loop of one type. v1, v2 and v3 are the offsets of this lane's inputs, of its stored codes
// and of the bytes all lanes share. They move on once a turn, when no load is in flight.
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
    constants(out, code);
    out.label(&format!(".Lturn{code}"));
    match code {
        14 => six_bits(out),
        21 | 18 => grid(out, code),
        _ => plain(out, code),
    }
    ops(
        out,
        &format!(
            "v_add_u32 v1, 1024, v1
v_add_u32 v2, {bytes}, v2
v_add_u32 v3, {bytes}, v3
s_sub_u32 s10, s10, 1
s_cmp_lg_u32 s10, 0
s_cbranch_scc1 .Lturn{code}
s_branch .Lreduce"
        ),
    );
}

fn constants(out: &mut Source, code: u32) {
    ops(
        out,
        match code {
            // v5 and v6 pick the multipliers of this lane's half of a step.
            14 => {
                "v_mov_b32 v2, v0
s_mov_b32 s64, 0x000f000f
s_mov_b32 s65, 0x00f000f0
s_mov_b32 s66, 0xe420e420
s_mov_b32 s67, 0xd600d600
s_mov_b32 s68, 0x00300030
s_mov_b32 s69, 0x03000300
s_mov_b32 s70, 0xe480e480
v_mov_b32 v4, 0x80000000
v_lshrrev_b32 v7, 4, v0
v_mul_u32_u24 v7, 0x00010001, v7
v_add_u32 v5, 0x0c020c00, v7
v_add_u32 v6, 0x0c060c04, v7"
            }
            // v5 is the shift that moves this lane's digit to bit 8.
            39 => {
                "v_and_b32 v2, 15, v0
v_mov_b32 v4, 0x80000000
v_lshrrev_b32 v5, 4, v0
v_lshlrev_b32 v5, 2, v5
v_sub_u32 v5, 8, v5
v_mov_b32 v6, 0x00400000
s_mov_b32 s64, 0x07000700
s_mov_b32 s65, 0x46444240
s_mov_b32 s66, 0x3e3c3800
s_mov_b32 s67, 0x80008000"
            }
            8 => "v_mov_b32 v2, v0",
            0 => "v_lshlrev_b32 v2, 2, v0",
            30 => "v_lshlrev_b32 v2, 1, v0",
            // v2 is the index of this lane's four columns, v4 the column in the literal behind the
            // 4,224 bytes of lanes and signs, v5 and v6 place the sign.
            21 => {
                "v_lshrrev_b32 v2, 2, v0
v_and_b32 v4, 3, v0
v_lshrrev_b32 v5, 2, v0
v_sub_u32 v6, 31, v0
s_mov_b32 s64, 0x7fffffff"
            }
            18 => {
                "v_lshrrev_b32 v2, 2, v0
v_and_b32 v4, 3, v0
v_lshrrev_b32 v5, 3, v0
v_mul_u32_u24 v5, 7, v5
v_and_b32 v6, 7, v0
v_sub_u32 v6, 31, v6
s_mov_b32 s64, 0x7fffffff"
            }
            _ => unreachable!(),
        },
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

/// The steps of a turn or of a part of it. `first` steps of inputs are already on their way.
fn walk(
    out: &mut Source,
    queue: &mut LoadQueue,
    steps: std::ops::Range<usize>,
    mut weights: impl FnMut(&mut Source, &mut LoadQueue, usize) -> usize,
) {
    for step in steps.clone() {
        let from = weights(out, queue, step);
        queue.wait(out, &format!("x{step}"));
        products(out, step, from);
        if step + 2 < steps.end {
            inputs(out, queue, step + 2);
        }
    }
}

// F32, BF16, Q8_0 and MXFP4: blocks of 32. A part of a turn is loaded whole, at most 48 loads, then
// decoded a step at a time.
fn plain(out: &mut Source, code: u32) {
    let (block, part) = match code {
        0 => (128, ROW_STEPS),
        30 => (64, ROW_STEPS),
        8 => (34, ROW_STEPS / 2),
        39 => (17, ROW_STEPS / 2),
        _ => unreachable!(),
    };
    let wide = ROW_STEPS / part;
    let at = |step: usize, row: usize| RAW + (step % part * MATRIX + row) * wide;
    for first in (0..ROW_STEPS).step_by(part) {
        let mut queue = LoadQueue::default();
        for step in first..first + part {
            for row in 0..MATRIX {
                let (base, to, from) = (row_base(row), at(step, row), step * block);
                match code {
                    0 => load(out, "dword", to, 2, &base, from),
                    30 => load(out, "ushort", to, 2, &base, from),
                    8 => {
                        load(out, "ushort", to, 3, &base, from);
                        load(out, "sbyte", to + 1, 2, &base, from + 2);
                    }
                    _ => {
                        load(out, "ubyte", to, 3, &base, from);
                        load(out, "ubyte", to + 1, 2, &base, from + 1);
                    }
                }
            }
            queue.issue(&format!("w{step}"), MATRIX * wide);
            // The inputs of the first two steps follow the weights they meet.
            if step < first + 2 {
                inputs(out, &mut queue, step);
            }
        }
        walk(out, &mut queue, first..first + part, |out, queue, step| {
            queue.wait(out, &format!("w{step}"));
            let from = at(step, 0);
            match code {
                0 => return from,
                30 => {
                    for row in 0..MATRIX {
                        out.line(&format!("v_lshlrev_b32 v{0}, 16, v{0}", from + row));
                    }
                    return from;
                }
                8 => bytes(out, from),
                _ => digits(out, from),
            }
            WEIGHT
        });
    }
}

// Q8_0: the FP16 scale times the signed byte.
fn bytes(out: &mut Source, from: usize) {
    for row in (0..MATRIX).step_by(2) {
        for half in 0..2 {
            let (raw, to) = (from + 2 * (row + half), FREE + 2 * half);
            out.line(&format!("v_cvt_f32_f16 v{to}, v{raw}"));
            out.line(&format!("v_cvt_f32_i32 v{}, v{}", to + 1, raw + 1));
        }
        let product = |half: usize| {
            let (to, from) = (WEIGHT + row + half, FREE + 2 * half);
            format!("v_dual_mul_f32 v{to}, v{from}, v{}", from + 1)
        };
        out.line(&format!("{} :: {}", product(0), product(1)));
    }
}

// MXFP4 as in `nano_product`, with two matrix rows to a decoded pair. The low three bits of a digit
// choose the high byte of an FP16 magnitude. E8M0 bytes 0 and 255 also need the top fraction bit.
fn digits(out: &mut Source, from: usize) {
    let (word, value, top) = (FREE, FREE + 1, FREE + 2);
    for row in (0..MATRIX).step_by(2) {
        let raw = from + 2 * row;
        ops(
            out,
            &format!(
                "v_lshl_or_b32 v{word}, v{}, 16, v{}
v_lshlrev_b32 v{word}, v5, v{word}
v_and_or_b32 v{value}, v{word}, s64, 0x000c000c
v_perm_b32 v{value}, s65, s66, v{value}
v_lshlrev_b32 v{word}, 4, v{word}
v_and_or_b32 v{value}, v{word}, s67, v{value}",
                raw + 3,
                raw + 1
            ),
        );
        for half in 0..2 {
            out.line(&format!("v_lshlrev_b32 v{word}, 23, v{}", raw + 2 * half));
            out.line(&format!("v_cmp_class_f32 vcc_lo, v{word}, 0x240"));
            out.line(&format!("v_cndmask_b32 v{top}, 0, v6, vcc_lo"));
            out.line(&format!("v_or_b32 v{word}, v{word}, v{top}"));
            widen(out, WEIGHT + row + half, value, half, word, 4);
        }
    }
}

// Q6_K: 11 registers a row from the store, 9 decoded ones. The decode is that of `nano_product`.
fn six_bits(out: &mut Source) {
    let mut queue = LoadQueue::default();
    for row in 0..MATRIX {
        let (base, raw) = (row_base(row), RAW + 11 * row);
        for i in 0..6 {
            load(out, "ubyte", raw + i, 2, &base, 32 * i);
        }
        load(out, "dwordx4", raw + 6, 3, &base, 192);
        load(out, "ushort", raw + 10, 3, &base, 208);
    }
    queue.issue("block", 8 * MATRIX);
    inputs(out, &mut queue, 0);
    inputs(out, &mut queue, 1);
    queue.wait(out, "block");
    let (word, upper, term) = (FREE, FREE + 1, FREE + 2);
    for row in 0..MATRIX {
        let (raw, to) = (RAW + 11 * row, DECODED + 9 * row);
        for half in 0..2 {
            let (low, scales) = (raw + 2 * half, raw + 6 + 2 * half);
            out.line(&format!("v_lshl_or_b32 v{word}, v{}, 16, v{low}", low + 1));
            // Copies of the upper bits at bits 4 and 18 serve all four codes.
            out.line(&format!(
                "v_mul_u32_u24 v{upper}, 0x00040010, v{}",
                raw + 4 + half
            ));
            // The low digits sit under the FP16 exponent of 1024, the high ones under that of 64.
            for (high, one) in ["0x64006400", "0x54005400"].into_iter().enumerate() {
                let code = to + 2 * half + high;
                out.line(&format!(
                    "v_and_or_b32 v{term}, v{upper}, s{}, {one}",
                    FIXED + 4 + high
                ));
                out.line(&format!(
                    "v_and_or_b32 v{code}, v{word}, s{}, v{term}",
                    FIXED + high
                ));
                out.line(&format!(
                    "v_pk_add_f16 v{code}, v{code}, s{}",
                    FIXED + 2 + high
                ));
            }
            for (i, pick) in [5, 6].into_iter().enumerate() {
                let factor = to + 4 + 2 * half + i;
                out.line(&format!(
                    "v_perm_b32 v{factor}, v{}, v{scales}, v{pick}",
                    scales + 1
                ));
                out.line(&format!("v_xor_b32 v{factor}, 0x64806480, v{factor}"));
                out.line(&format!("v_pk_add_f16 v{factor}, v{factor}, s70"));
            }
        }
        out.line(&format!("v_cvt_f32_f16 v{}, v{}", to + 8, raw + 10));
    }
    walk(out, &mut queue, 0..ROW_STEPS, |out, _, step| {
        for row in 0..MATRIX {
            // The block scale times the multiplier, then times the code.
            let from = DECODED + 9 * row;
            widen(out, FREE + row, from + 4 + step / 2, step % 2, from + 8, 4);
            widen(out, WEIGHT + row, from + step / 2, step % 2, FREE + row, 4);
        }
        WEIGHT
    });
}

// IQ3_S and IQ3_XXS: an index of eight or nine bits a four columns names a literal of four bytes, a
// step has one multiplier of four bits. Everything but the indices is loaded once for all lanes. An
// index register becomes the literal's address and then the literal.
fn grid(out: &mut Source, code: u32) {
    let mut queue = LoadQueue::default();
    let raw = |row: usize| RAW + 20 * row;
    let index = |row: usize, step: usize| raw(row) + 12 + step;
    for row in 0..MATRIX {
        let (base, raw) = (row_base(row), raw(row));
        load(out, "ushort", raw, 3, &base, 0);
        if code == 21 {
            load(out, "dwordx2", raw + 1, 3, &base, 66);
            load(out, "dwordx4", raw + 3, 3, &base, 74);
            load(out, "dwordx4", raw + 7, 3, &base, 90);
            load(out, "dword", raw + 11, 3, &base, 106);
        } else {
            load(out, "dwordx4", raw + 1, 3, &base, 66);
            load(out, "dwordx4", raw + 5, 3, &base, 82);
        }
        for step in 0..ROW_STEPS {
            load(out, "ubyte", index(row, step), 2, &base, 2 + 8 * step);
        }
    }
    queue.issue("block", if code == 21 { 13 } else { 11 } * MATRIX);
    inputs(out, &mut queue, 0);
    queue.wait(out, "block");
    let (word, more) = (FREE, FREE + 1);
    for row in 0..MATRIX {
        out.line(&format!("v_cvt_f32_f16 v{0}, v{0}", raw(row)));
        if code == 21 {
            for half in 1..3 {
                out.line(&format!("v_lshrrev_b32 v{0}, v5, v{0}", raw(row) + half));
            }
        } else {
            out.line(&format!("v_mul_f32 v{0}, 0x3e800000, v{0}", raw(row)));
        }
    }
    for step in 0..ROW_STEPS {
        for row in 0..MATRIX {
            let at = index(row, step);
            if code == 21 {
                let ninth = raw(row) + 1 + step / 4;
                out.line(&format!("v_bfe_u32 v{word}, v{ninth}, {}, 1", step % 4 * 8));
                out.line(&format!("v_lshl_or_b32 v{at}, v{word}, 8, v{at}"));
            }
            out.line(&format!("v_lshl_add_u32 v{at}, v{at}, 2, v4"));
            load(out, "ubyte", at, at, "s[12:13]", 4224);
        }
        queue.issue(&format!("g{step}"), MATRIX);
    }
    inputs(out, &mut queue, 1);
    walk(out, &mut queue, 0..ROW_STEPS, |out, queue, step| {
        queue.wait(out, &format!("g{step}"));
        for row in 0..MATRIX {
            let (scale, to) = (raw(row), WEIGHT + row);
            if code == 21 {
                out.line(&format!("v_lshlrev_b32 v{word}, v6, v{}", scale + 3 + step));
                out.line(&format!(
                    "v_bfe_u32 v{more}, v{}, {}, 4",
                    scale + 11,
                    4 * step
                ));
            } else {
                // Seven stored signs an eight columns. The last one is their parity.
                let field = scale + 1 + step;
                out.line(&format!("v_bfe_u32 v{word}, v{field}, v5, 7"));
                out.line(&format!("v_bcnt_u32_b32 v{more}, v{word}, 0"));
                out.line(&format!("v_lshl_or_b32 v{word}, v{more}, 7, v{word}"));
                out.line(&format!("v_lshlrev_b32 v{word}, v6, v{word}"));
                out.line(&format!("v_lshrrev_b32 v{more}, 28, v{field}"));
            }
            ops(
                out,
                &format!(
                    "v_cvt_f32_ubyte0 v{to}, v{}
v_bfi_b32 v{to}, s64, v{to}, v{word}
v_lshl_or_b32 v{more}, v{more}, 1, 1
v_cvt_f32_u32 v{more}, v{more}
v_mul_f32 v{more}, v{scale}, v{more}
v_mul_f32 v{to}, v{more}, v{to}",
                    index(row, step)
                ),
            );
        }
        WEIGHT
    });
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
