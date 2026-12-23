// =============================================================================
// File: nano_expert_tiles.rs
// Description: One wave for four rows of a matrix over eight or sixteen token rows, for the types a wide tile pays in.
// Example: kernel-forge nano-expert-tiles backends/amd/asm/nano_expert_tiles_gfx1201_v1.s
// =============================================================================
//! The form of `nano_product_tiles` for the three types the experts are stored in, MXFP4, IQ3_S and
//! IQ3_XXS, and as a second program for the two the large matrices beside them are stored in, Q6_K and
//! Q8_0: all five types do not fit one page of code. A stored block is decoded once for up to sixteen
//! token rows, and the decode itself is shorter. The lanes that need nothing from a load carry another
//! step's codes or another row's scale.
//!
//! The sums are those of `nano_product_tiles`: a lane holds one column of every 32, adds its products
//! in block order with one FMA a product, and the five additions of the reduction pair the same lanes
//! in the same order. A weight is a short integer times a power of two times the block's scale, exact
//! in FP32, so the order of its factors changes no bit. A result therefore has the bits
//! `nano_product` gives for that row alone, whatever else its tile holds and however wide it is.
//!
//! The packet is that of `nano_product_tiles`, but for the record: it names sixteen token rows, as
//! 16-bit counts of 1,024 bytes.

use super::nano_product::{activation, load, ops};
use crate::asm::{LoadQueue, Source};

/// Matrix rows of one wave.
const MATRIX: usize = 4;
/// Steps of 32 columns in one turn of the row loop, and those one register of scales serves.
const ROW_STEPS: usize = 8;
const PART: usize = 4;

/// Constants of a type: v4 to v7. Then the weights of a step, scratch and the sums.
const KEEP: usize = 4;
const WEIGHT: usize = 8;
const FREE: usize = 12;
const SUM: usize = 16;

/// The bases of the inputs and of the matrix rows, two scalars each.
const XS: usize = 36;
const ROWS: usize = 68;
/// Constants vector instructions read: the lanes of the reduction, then those of a type. Each is
/// written once, before its first reader: gfx12 has a hazard on a scalar pair that a vector
/// instruction read and a scalar one writes again.
const CROSS: usize = 76;
const MASKS: usize = 78;
const FIXED: usize = 84;

/// GGUF type and stored bytes of 256 columns: the experts' types, then those of the other matrices.
type Types = &'static [(u32, usize)];
const EXPERTS: Types = &[(39, 136), (21, 110), (18, 98)];
const MATRICES: Types = &[(14, 210), (8, 272)];

/// A wave of one width. Its inputs lie behind its sums, two steps at a time, and the stored codes
/// behind them.
#[derive(Clone, Copy)]
struct Wave {
    tokens: usize,
}

impl Wave {
    fn x(self, step: usize, token: usize) -> usize {
        SUM + (MATRIX + step % 2) * self.tokens + token
    }
    fn raw(self) -> usize {
        SUM + (MATRIX + 2) * self.tokens
    }
}

pub fn write() -> String {
    program(
        "nano_expert_tiles_gfx1201_v1.s",
        "Nano expert products of four matrix rows and up to sixteen token rows a wave over unmodified blocks.",
        EXPERTS,
    )
}

/// The same packet over Q6_K and Q8_0.
pub fn write_wide() -> String {
    program(
        "nano_wide_tiles_gfx1201_v1.s",
        "Nano Q6_K and Q8_0 products of four matrix rows and up to sixteen token rows a wave over unmodified blocks.",
        MATRICES,
    )
}

fn program(file: &str, description: &str, types: Types) -> String {
    let mut out = Source::new(file, description);
    out.comment("weights, inputs, output, turns of 256 columns, GGUF type, indexed lane table");
    out.comment("tile records, tiles, 2^32 / tiles rounded up, bytes between output rows");
    out.comment("a record: weight bytes, output bytes, live token rows, 0, sixteen 16-bit input offsets in KiB");
    out.comment("type bit 31 stores (16 * tanh(max(sum, 0) / 16))^2 instead of the row sum");
    ops(
        &mut out,
        "s_load_dwordx16 s[4:19], s[0:1], 0x0
s_mov_b32 s98, ttmp9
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
s_load_dwordx16 s[20:35], s[14:15], 0x0
s_lshr_b32 s101, s11, 31
s_and_b32 s11, s11, 0x7fffffff
s_mov_b32 s76, 0x76543210
s_mov_b32 s77, 0xfedcba98
s_mov_b32 s78, 0xffff0000
s_mov_b32 s79, 0xff00ff00
s_mov_b32 s80, 0xf0f0f0f0
s_mov_b32 s81, 0xcccccccc
s_mov_b32 s82, 0xaaaaaaaa
s_waitcnt lgkmcnt(0)
s_add_u32 s4, s4, s20
s_addc_u32 s5, s5, 0
s_add_u32 s8, s8, s21
s_addc_u32 s9, s9, 0
s_lshl_b32 s99, s99, 2
s_lshl_b32 s98, s99, 2
s_add_u32 s8, s8, s98
s_addc_u32 s9, s9, 0
s_cmp_gt_u32 s22, 8
s_cbranch_scc1 .Lwide",
    );
    for tokens in [8, 16] {
        if tokens == 16 {
            out.label(".Lwide");
        }
        tile(&mut out, Wave { tokens }, types);
    }
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

// The whole of a tile of one width: its input rows, the loop of its type, the reduction and the store.
fn tile(out: &mut Source, wave: Wave, types: Types) {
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
    for sum in SUM..SUM + MATRIX * tokens {
        out.line(&format!("v_mov_b32 v{sum}, 0"));
    }
    for (code, _) in types {
        out.line(&format!("s_cmp_eq_u32 s11, {code}"));
        out.line(&format!("s_cbranch_scc1 .Ltype{code}x{tokens}"));
    }
    out.line("s_branch .Ldone");
    for &(code, bytes) in types {
        turns(out, wave, code, bytes);
    }
    out.label(&format!(".Lreduce{tokens}"));
    reduce(out, tokens);
    out.line("s_cmp_eq_u32 s101, 0");
    out.line(&format!("s_cbranch_scc1 .Lstore{tokens}"));
    for half in 0..tokens / 8 {
        activation(out, SUM + 32 * half, KEEP);
    }
    out.label(&format!(".Lstore{tokens}"));
    store(out, tokens);
    out.line("s_branch .Ldone");
}

// The row loop of one type. v1 is the offset of this lane's inputs, v2 that of its codes, v3 that of
// the scales it holds. They move on once a turn, when no load is in flight.
fn turns(out: &mut Source, wave: Wave, code: u32, bytes: usize) {
    let tokens = wave.tokens;
    out.label(&format!(".Ltype{code}x{tokens}"));
    ops(
        out,
        &format!(
            "s_mul_i32 s96, s10, {bytes}
s_mul_i32 s98, s96, s99
s_add_u32 s68, s4, s98
s_addc_u32 s69, s5, 0"
        ),
    );
    for row in 1..MATRIX {
        let to = ROWS + 2 * row;
        out.line(&format!("s_add_u32 s{to}, s{}, s96", to - 2));
        out.line(&format!("s_addc_u32 s{}, s{}, 0", to + 1, to - 1));
    }
    constants(out, wave, code);
    out.label(&format!(".Lturn{code}x{tokens}"));
    if code == 39 {
        digits(out, wave);
    } else if code == 14 {
        six_bits(out, wave);
        out.line(&format!("v_add_u32 v5, {bytes}, v5"));
    } else if code == 8 {
        signed_bytes(out, wave);
    } else {
        grid(out, wave, code);
        // The offset all lanes share, and for IQ3_XXS that of its multipliers.
        let shared = wave.raw() + SHARED;
        out.line(&format!("v_add_u32 v{shared}, {bytes}, v{shared}"));
        if code == 18 {
            out.line(&format!("v_add_u32 v5, {bytes}, v5"));
        }
    }
    ops(
        out,
        &format!(
            "v_add_u32 v1, 1024, v1
v_add_u32 v2, {bytes}, v2
v_add_u32 v3, {bytes}, v3
s_sub_u32 s10, s10, 1
s_cmp_lg_u32 s10, 0
s_cbranch_scc1 .Lturn{code}x{tokens}
s_branch .Lreduce{tokens}"
        ),
    );
}

fn constants(out: &mut Source, wave: Wave, code: u32) {
    // Lane 4r + i of every sixteen holds the scale of matrix row r for step i of a part. v3 is the
    // offset of row r, v4 is i.
    if code == 39 {
        ops(
            out,
            "s_mov_b32 s84, 0x07070707
s_mov_b32 s85, 0x80808080
s_mov_b32 s86, 0x3f3f3f00
s_mov_b32 s87, 0x40404040
s_mov_b32 s88, 0xc0800000
s_mov_b32 s89, 0xc0804000
s_mov_b32 s90, 0x04000c0c
s_mov_b32 s91, 0x05010c0c
s_mov_b32 s92, 0x06020c0c
s_mov_b32 s93, 0x07030c0c",
        );
    }
    if code == 21 {
        out.line("s_mov_b32 s84, 0x7fffffff");
    }
    if code == 14 {
        // The low and the high digits of a byte, the biases that leave a signed code, the upper bits.
        ops(
            out,
            "s_mov_b32 s84, 0x000f000f
s_mov_b32 s85, 0x00f000f0
s_mov_b32 s86, 0xe420e420
s_mov_b32 s87, 0xd600d600
s_mov_b32 s88, 0x00300030
s_mov_b32 s89, 0x03000300",
        );
    }
    ops(
        out,
        "v_bfe_u32 v3, v0, 2, 2
v_mul_u32_u24 v3, s96, v3
v_and_b32 v4, 3, v0",
    );
    if code == 39 {
        // The upper lanes of v2 hold the block behind the lower lanes'. v5 and v6 move this lane's
        // digit to the low and to the high half of a byte.
        ops(
            out,
            "v_mul_u32_u24 v4, 17, v4
v_add_u32 v3, v3, v4
v_and_b32 v2, 15, v0
v_lshrrev_b32 v5, 4, v0
v_mul_u32_u24 v4, 17, v5
v_add_u32 v2, v2, v4
v_lshlrev_b32 v5, 2, v5
v_sub_u32 v6, 4, v5
v_mov_b32 v7, 0x00400000",
        );
        return;
    }
    if code == 14 {
        // v2 is the lane's column. v5 is the offset of its multiplier: two a step, the second one for the
        // upper sixteen lanes. v4 is the zero that keeps the sign of a product.
        ops(
            out,
            "v_mov_b32 v2, v0
v_lshrrev_b32 v5, 4, v0
v_lshl_add_u32 v5, v4, 1, v5
v_add_u32 v5, v3, v5
v_mov_b32 v4, 0x80000000",
        );
        return;
    }
    if code == 8 {
        // v2 is the lane's column behind the scale of its block, v3 the offset of the scale the lane holds.
        ops(
            out,
            "v_mul_u32_u24 v4, 34, v4
v_add_u32 v3, v3, v4
v_mov_b32 v2, v0",
        );
        return;
    }
    // Lane i of a quad holds the literals of step i, so v2 is the index of the quad's four columns in
    // that step. v6 and v7 are the byte picks that turn a quad's four literals around.
    ops(
        out,
        &format!(
            "v_lshrrev_b32 v2, 2, v0
v_lshl_or_b32 v2, v4, 3, v2
v_mov_b32 v{}, 0
v_lshlrev_b32 v{}, 2, v4
v_and_b32 v5, 2, v0
v_cmp_eq_u32 vcc_lo, 0, v5
v_mov_b32 v6, 0x03020706
v_mov_b32 v7, 0x05040100
v_cndmask_b32 v6, v6, v7, vcc_lo
v_and_b32 v5, 1, v0
v_cmp_eq_u32 vcc_lo, 0, v5
v_mov_b32 v7, 0x03070105
v_mov_b32 v5, 0x06020400
v_cndmask_b32 v7, v7, v5, vcc_lo",
            wave.raw() + SHARED,
            wave.raw() + NIBBLE,
        ),
    );
    ops(
        out,
        if code == 21 {
            // v4 moves the lane's sign to the top, v5 its ninth index bit to the bottom.
            "v_mov_b32 v5, v2
v_sub_u32 v4, 31, v0"
        } else {
            // v4 are the stored bits whose parity is the lane's sign: its own, or all seven of its
            // eight columns for the last one. v5 is the offset of the lane's multiplier.
            "v_lshlrev_b32 v5, 2, v4
v_add_u32 v5, v3, v5
v_and_b32 v4, 7, v0
v_cmp_eq_u32 vcc_lo, 7, v4
v_lshlrev_b32 v4, v4, 1
v_mov_b32 v12, 127
v_cndmask_b32 v4, v4, v12, vcc_lo
v_lshrrev_b32 v12, 3, v0
v_mul_u32_u24 v12, 7, v12
v_lshlrev_b32 v4, v12, v4"
        },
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

/// Every weight of a step times every token row's input, then the inputs of the step after the next.
/// Neighbours in both directions share an instruction, which gives its halves different register banks
/// and one even and one odd sum.
fn products(out: &mut Source, queue: &mut LoadQueue, wave: Wave, step: usize) {
    queue.wait(out, &format!("x{step}"));
    let half = |token: usize, row: usize| {
        let (sum, weight) = (SUM + token * MATRIX + row, WEIGHT + row);
        format!(
            "v_dual_fmac_f32 v{sum}, v{weight}, v{}",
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
    if step + 2 < ROW_STEPS {
        inputs(out, queue, wave, step + 2);
    }
}

/// The weights of a step: v8 to v11 times the scales the lanes of a row share out.
fn scaled(out: &mut Source, scales: usize, step: usize) {
    for row in 0..MATRIX {
        let (to, lane) = (WEIGHT + row, MATRIX * row + step % PART);
        out.line(&format!(
            "v_mul_f32_dpp v{to}, v{scales}, v{to} row_share:{lane} row_mask:0xf bank_mask:0xf"
        ));
    }
}

// MXFP4. One byte a lane and matrix row holds the digits of two steps: the lower sixteen lanes load the
// first step's block, the upper ones the second's. The bytes of the four rows share a register from
// there on. The low three bits of a digit choose the two high bytes of its FP32 magnitude. E8M0 bytes 0
// and 255 also need the top fraction bit.
fn digits(out: &mut Source, wave: Wave) {
    let raw = wave.raw();
    let scales = |step: usize| raw + 4 * ROW_STEPS / 2 + step / PART;
    let mut queue = LoadQueue::default();
    for step in (0..ROW_STEPS).step_by(PART) {
        load(out, "ubyte", scales(step), 3, &row_base(0), 17 * step);
    }
    queue.issue("scales", ROW_STEPS / PART);
    for step in (0..ROW_STEPS).step_by(2) {
        for row in 0..MATRIX {
            load(
                out,
                "ubyte",
                raw + 2 * step + row,
                2,
                &row_base(row),
                17 * step + 1,
            );
        }
        queue.issue(&format!("w{step}"), MATRIX);
    }
    inputs(out, &mut queue, wave, 0);
    inputs(out, &mut queue, wave, 1);
    let (high, low, other) = (FREE, FREE + 1, FREE + 2);
    for step in 0..ROW_STEPS {
        // The first register of a pair of steps becomes the codes of the first step, the second one
        // those of the second.
        let first = raw + 2 * (step - step % 2);
        let codes = first + step % 2;
        if step == 0 {
            queue.wait(out, "scales");
        }
        if step % PART == 0 {
            let scale = scales(step);
            ops(
                out,
                &format!(
                    "v_lshlrev_b32 v{scale}, 23, v{scale}
v_cmp_class_f32 vcc_lo, v{scale}, 0x240
v_cndmask_b32 v{other}, 0, v7, vcc_lo
v_or_b32 v{scale}, v{scale}, v{other}"
                ),
            );
        }
        if step % 2 == 0 {
            queue.wait(out, &format!("w{step}"));
            ops(
                out,
                &format!(
                    "v_lshl_or_b32 v{low}, v{}, 8, v{first}
v_lshl_or_b32 v{high}, v{}, 8, v{}
v_lshl_or_b32 v{low}, v{high}, 16, v{low}
v_permlanex16_b32 v{high}, v{low}, s{CROSS}, s{}
v_cndmask_b32 v{first}, v{low}, v{high}, s{MASKS}
v_cndmask_b32 v{}, v{high}, v{low}, s{MASKS}",
                    first + 1,
                    first + 3,
                    first + 2,
                    CROSS + 1,
                    first + 1,
                ),
            );
        }
        ops(
            out,
            &format!(
                "v_lshrrev_b32 v{other}, v5, v{codes}
v_lshlrev_b32 v{codes}, v6, v{codes}
v_and_b32 v{other}, s84, v{other}
v_perm_b32 v{high}, s87, s86, v{other}
v_perm_b32 v{low}, s89, s88, v{other}
v_and_or_b32 v{high}, v{codes}, s85, v{high}"
            ),
        );
        for row in 0..MATRIX {
            out.line(&format!(
                "v_perm_b32 v{}, v{high}, v{low}, s{}",
                WEIGHT + row,
                FIXED + 6 + row
            ));
        }
        scaled(out, scales(step), step);
        products(out, &mut queue, wave, step);
    }
}

// Q6_K. The codes are those of `nano_product`: two steps a register as FP16 integers, decoded where their
// bytes were loaded. A lane loads one signed multiplier for each part instead of all sixteen, and that times
// the scale of its matrix row serves the sixteen lanes of its half. A weight is the code times that factor.
// It has at most 23 significant bits, so it is exact, as the product in the other order is.
fn six_bits(out: &mut Source, wave: Wave) {
    let raw = wave.raw();
    let bytes = |row: usize| raw + SIX_BYTES * row;
    let factor = |part: usize| raw + SIX_BYTES * MATRIX + part;
    // The conversion names its FP16 source in seven bits, so the scale lies in a low register.
    let scale = FREE + 3;
    let mut queue = LoadQueue::default();
    for part in 0..ROW_STEPS / PART {
        load(out, "sbyte", factor(part), 5, &row_base(0), 192 + 8 * part);
    }
    load(out, "ushort", scale, 3, &row_base(0), 208);
    queue.issue("scales", ROW_STEPS / PART + 1);
    for row in 0..MATRIX {
        for i in 0..SIX_BYTES {
            load(out, "ubyte", bytes(row) + i, 2, &row_base(row), 32 * i);
        }
        queue.issue(&format!("w{row}"), SIX_BYTES);
    }
    inputs(out, &mut queue, wave, 0);
    inputs(out, &mut queue, wave, 1);
    queue.wait(out, "scales");
    out.line(&format!("v_cvt_f32_f16 v{scale}, v{scale}"));
    for part in 0..ROW_STEPS / PART {
        let to = factor(part);
        out.line(&format!("v_cvt_f32_i32 v{to}, v{to}"));
        out.line(&format!("v_mul_f32 v{to}, v{to}, v{scale}"));
    }
    let (word, upper, term) = (FREE, FREE + 1, FREE + 2);
    for row in 0..MATRIX {
        queue.wait(out, &format!("w{row}"));
        for half in 0..2 {
            let low = bytes(row) + 2 * half;
            out.line(&format!("v_lshl_or_b32 v{word}, v{}, 16, v{low}", low + 1));
            // Copies of the upper bits at bits 4 and 18 serve all four codes.
            out.line(&format!(
                "v_mul_u32_u24 v{upper}, 0x00040010, v{}",
                bytes(row) + 4 + half
            ));
            // The low digits sit under the FP16 exponent of 1024, the high ones under that of 64.
            for (high, one) in ["0x64006400", "0x54005400"].into_iter().enumerate() {
                let code = low + high;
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
        }
    }
    for step in 0..ROW_STEPS {
        for row in 0..MATRIX {
            let (to, from) = (WEIGHT + row, bytes(row) + step / 2);
            out.line(&format!(
                "v_fma_mix_f32_e64_dpp v{to}, v{}, v{from}, v4 op_sel:[0,{},0] op_sel_hi:[0,1,0] row_share:{} row_mask:0xf bank_mask:0xf",
                factor(step / PART),
                step % 2,
                MATRIX * row + step % PART
            ));
        }
        products(out, &mut queue, wave, step);
    }
}

// Q8_0: a signed byte a column behind the FP16 scale of its 32. A lane loads the scale of one matrix row
// and one step of a part. The second half of the codes follows the first inputs, which keeps the loads in
// flight below what their counter holds.
fn signed_bytes(out: &mut Source, wave: Wave) {
    let mut queue = LoadQueue::default();
    let code = |step: usize, row: usize| wave.raw() + MATRIX * step + row;
    let codes = |out: &mut Source, queue: &mut LoadQueue, part: usize| {
        for step in PART * part..PART * (part + 1) {
            for row in 0..MATRIX {
                load(
                    out,
                    "sbyte",
                    code(step, row),
                    2,
                    &row_base(row),
                    34 * step + 2,
                );
            }
            queue.issue(&format!("w{step}"), MATRIX);
        }
    };
    for part in 0..ROW_STEPS / PART {
        load(
            out,
            "ushort",
            FREE + part,
            3,
            &row_base(0),
            34 * PART * part,
        );
    }
    queue.issue("scales", ROW_STEPS / PART);
    codes(out, &mut queue, 0);
    inputs(out, &mut queue, wave, 0);
    inputs(out, &mut queue, wave, 1);
    queue.wait(out, "scales");
    for part in 0..ROW_STEPS / PART {
        out.line(&format!("v_cvt_f32_f16 v{0}, v{0}", FREE + part));
    }
    for step in 0..ROW_STEPS {
        if step == 1 {
            codes(out, &mut queue, 1);
        }
        queue.wait(out, &format!("w{step}"));
        for row in 0..MATRIX {
            out.line(&format!(
                "v_cvt_f32_i32 v{}, v{}",
                WEIGHT + row,
                code(step, row)
            ));
        }
        scaled(out, FREE + step / PART, step);
        products(out, &mut queue, wave, step);
    }
}

/// Registers of a matrix row's stored codes: four of low digits, two of upper bits.
const SIX_BYTES: usize = 6;

/// Registers of the indexed types behind [`Wave::raw`]: four sign words a matrix row, a literal a row
/// for each of the two parts, the ninth index bits, the offset all lanes share, the lane's bit in a
/// word of multipliers and the scales of the two parts.
const LITERAL: usize = 16;
const NINTH: usize = 24;
const SHARED: usize = 28;
const NIBBLE: usize = 29;
const SCALES: usize = 30;

/// The indices of a part, one a lane for the quad's four columns and the step of the lane.
fn indices(out: &mut Source, queue: &mut LoadQueue, wave: Wave, code: u32, part: usize) {
    let raw = wave.raw();
    for row in 0..MATRIX {
        let base = row_base(row);
        load(
            out,
            "ubyte",
            raw + LITERAL + MATRIX * part + row,
            2,
            &base,
            2 + 32 * part,
        );
        if code == 21 {
            load(
                out,
                "dword",
                raw + NINTH + row,
                raw + SHARED,
                &base,
                66 + 4 * part,
            );
        }
    }
    queue.issue(
        &format!("i{part}"),
        if code == 21 { 2 * MATRIX } else { MATRIX },
    );
}

/// The literals of a part. An index register becomes the literal's address and then the literal.
fn literals(out: &mut Source, queue: &mut LoadQueue, wave: Wave, code: u32, part: usize) {
    queue.wait(out, &format!("i{part}"));
    let raw = wave.raw();
    for row in 0..MATRIX {
        let (at, ninth) = (raw + LITERAL + MATRIX * part + row, raw + NINTH + row);
        if code == 21 {
            out.line(&format!("v_bfe_u32 v{ninth}, v{ninth}, v5, 1"));
            out.line(&format!("v_lshl_or_b32 v{at}, v{ninth}, 8, v{at}"));
        }
        out.line(&format!("v_lshlrev_b32 v{at}, 2, v{at}"));
        load(out, "dword", at, at, "s[12:13]", 4224);
    }
    queue.issue(&format!("g{part}"), MATRIX);
}

/// The sign words of a part, one a step and matrix row for all lanes.
fn signs(out: &mut Source, queue: &mut LoadQueue, wave: Wave, code: u32, part: usize) {
    let raw = wave.raw();
    let from = if code == 21 { 74 } else { 66 };
    for row in 0..MATRIX {
        load(
            out,
            "dwordx4",
            raw + 4 * row,
            raw + SHARED,
            &row_base(row),
            from + 16 * part,
        );
    }
    queue.issue(&format!("s{part}"), MATRIX);
}

// IQ3_S and IQ3_XXS: an index of eight or nine bits a four columns names a literal of four bytes, a step
// has one multiplier of four bits. A quad loads the literals of its columns for four steps at once, a
// step a lane, and turns them around: then a lane holds its own column's four magnitudes.
fn grid(out: &mut Source, wave: Wave, code: u32) {
    let raw = wave.raw();
    let (block, word) = (FREE, FREE + 1);
    let mut queue = LoadQueue::default();
    load(out, "ushort", block, 3, &row_base(0), 0);
    if code == 21 {
        load(out, "dword", word, 3, &row_base(0), 106);
    } else {
        load(out, "ubyte", word, 5, &row_base(0), 69);
        load(out, "ubyte", word + 1, 5, &row_base(0), 85);
    }
    queue.issue("scales", if code == 21 { 2 } else { 3 });
    indices(out, &mut queue, wave, code, 0);
    signs(out, &mut queue, wave, code, 0);
    inputs(out, &mut queue, wave, 0);
    queue.wait(out, "scales");
    // The multiplier is 2n + 1. The top four bits of an IQ3_XXS sign word are n.
    out.line(&format!("v_cvt_f32_f16 v{block}, v{block}"));
    if code == 21 {
        out.line(&format!(
            "v_lshrrev_b32 v{word}, v{}, v{word}",
            raw + NIBBLE
        ));
    } else {
        out.line(&format!("v_mul_f32 v{block}, 0x3e800000, v{block}"));
    }
    for part in 0..ROW_STEPS / PART {
        let to = raw + SCALES + part;
        if code == 21 {
            out.line(&format!("v_bfe_u32 v{to}, v{word}, {}, 4", 16 * part));
            out.line(&format!("v_lshl_or_b32 v{to}, v{to}, 1, 1"));
        } else {
            out.line(&format!("v_lshrrev_b32 v{to}, 3, v{}", word + part));
            out.line(&format!("v_or_b32 v{to}, 1, v{to}"));
        }
        out.line(&format!("v_cvt_f32_u32 v{to}, v{to}"));
        out.line(&format!("v_mul_f32 v{to}, v{block}, v{to}"));
    }
    literals(out, &mut queue, wave, code, 0);
    indices(out, &mut queue, wave, code, 1);
    inputs(out, &mut queue, wave, 1);
    for step in 0..ROW_STEPS {
        let (part, own) = (step / PART, step % PART);
        let literal = raw + LITERAL + MATRIX * part;
        if step == 1 {
            literals(out, &mut queue, wave, code, 1);
        }
        if own == 0 {
            queue.wait(out, &format!("s{part}"));
            queue.wait(out, &format!("g{part}"));
            for (distance, pick) in [(2, 6), (1, 7)] {
                for row in 0..MATRIX {
                    out.line(&format!(
                        "v_mov_b32_dpp v{}, v{} row_xmask:{distance} row_mask:0xf bank_mask:0xf",
                        FREE + row,
                        literal + row
                    ));
                }
                for row in 0..MATRIX {
                    let at = literal + row;
                    out.line(&format!(
                        "v_perm_b32 v{at}, v{}, v{at}, v{pick}",
                        FREE + row
                    ));
                }
            }
        }
        for row in 0..MATRIX {
            let (word, stored) = (FREE + row, raw + 4 * row + own);
            if code == 21 {
                out.line(&format!("v_lshlrev_b32 v{word}, v4, v{stored}"));
            } else {
                out.line(&format!("v_and_b32 v{word}, v4, v{stored}"));
            }
        }
        for row in 0..MATRIX {
            let (to, from) = (WEIGHT + row, literal + row);
            out.line(&format!("v_cvt_f32_ubyte{own} v{to}, v{from}"));
        }
        if code == 18 {
            for word in FREE..FREE + MATRIX {
                out.line(&format!("v_bcnt_u32_b32 v{word}, v{word}, 0"));
            }
        }
        for row in 0..MATRIX {
            let (to, word) = (WEIGHT + row, FREE + row);
            if code == 21 {
                out.line(&format!("v_bfi_b32 v{to}, s84, v{to}, v{word}"));
            } else {
                out.line(&format!("v_lshl_or_b32 v{to}, v{word}, 31, v{to}"));
            }
        }
        scaled(out, raw + SCALES + part, step);
        if step == PART - 1 {
            signs(out, &mut queue, wave, code, 1);
        }
        products(out, &mut queue, wave, step);
    }
}

// The five additions of `nano_product`, on all sums. After the addition at a distance both lanes of a
// pair hold the same value, so the lanes with that bit set can carry the sum of another pair of rows.
// The first addition, whose lanes are far apart, moves two sums at once. At the end lane 4n + m of the
// first register holds matrix row m of token row n, and that of the 32nd one token row n + 8.
fn reduce(out: &mut Source, tokens: usize) {
    for first in (SUM..SUM + MATRIX * tokens).step_by(32) {
        for four in (first..first + 16).step_by(4) {
            for i in 0..4 {
                let (one, two, moved) = (four + i, four + 16 + i, FREE + i);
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
            for sum in first..first + 2 * distance {
                out.line(&format!(
                    "v_add_f32_dpp v{sum}, v{sum}, v{sum} row_xmask:{distance} row_mask:0xf bank_mask:0xf"
                ));
            }
            for sum in first..first + distance {
                out.line(&format!(
                    "v_cndmask_b32 v{sum}, v{sum}, v{}, s{}",
                    sum + distance,
                    MASKS + level
                ));
            }
        }
    }
}

// A row past the live ones is not stored. A tile of sixteen rows has more than eight live ones.
fn store(out: &mut Source, tokens: usize) {
    ops(
        out,
        "v_and_b32 v4, 3, v0
v_lshlrev_b32 v4, 2, v4
v_lshrrev_b32 v5, 2, v0
v_mul_u32_u24 v6, s18, v5
v_add_u32 v6, v4, v6",
    );
    let last = SUM + MATRIX * (tokens - 8);
    if tokens == 16 {
        ops(
            out,
            &format!(
                "global_store_dword v6, v{SUM}, s[8:9]
v_add_u32 v5, 8, v5
v_mul_u32_u24 v6, s18, v5
v_add_u32 v6, v4, v6"
            ),
        );
    }
    ops(
        out,
        &format!(
            "v_cmp_gt_u32 vcc_lo, s22, v5
s_and_saveexec_b32 s98, vcc_lo
global_store_dword v6, v{last}, s[8:9]
s_wait_storecnt 0x0"
        ),
    );
}
