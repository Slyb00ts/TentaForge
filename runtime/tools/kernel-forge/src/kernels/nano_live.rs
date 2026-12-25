// =============================================================================
// File: nano_live.rs
// Description: The down products of NemoChonk Nano's MXFP4 experts on gfx1201's integer matrix unit, over matrices that lie by their columns: the product of a step's rows, which reads the columns of the neurons that are not zero, and that of a prompt's, which reads them all.
// Example: kernel-forge nano-int16-mxfp4-live backends/amd/asm/nano_int16_mxfp4_live_gfx1201_v1.s
// =============================================================================

//! An expert's hidden row is `(16 · tanh(max(s, 0) / 16))²`, so a neuron whose sum is not above zero leaves a zero, and what
//! its column of the down matrix holds adds nothing. About four neurons of five are such ones. The definition of a product
//! is that of [`super::nano_int8`], whose bits these programs answer: a dot of codes does not change by the terms that are
//! zero, nor by the order of the others, and a block whose neurons all are zero adds `+0.0` to a sum that never is `-0.0`.
//!
//! **The layout** is what a load makes of the file (`tenta_execution_artifact::turn_mxfp4_tiles`, `LineOrder::Strided`). A matrix of 768 rows by 4,096 columns takes the bytes it has in the file. Its columns lie one behind the
//! other, 384 bytes each, and all scales behind them, 768 bytes for every 32 columns. The card fetches lines of 256, so a lone
//! column costs two of them; columns of 256 rows would cost four thirds of that. The rows are in twelve groups of 64. A column
//! has 32 bytes a group, sixteen halves of a word, and the digit `i` of half `r` is row `64 g + 16 i + r`. The scales lie in
//! the order of the digits: a group's are sixteen words, whose byte `i` has the exponent of that row.
//!
//! **What the up product of a step says of its rows** ([`super::nano_int8::store_tiles`]). It stores the codes of a block's neurons
//! with the live ones in front, in their order, and at [`NANO_LIVE_LIST`] bytes a record which neuron has each place: eight
//! times its number in the byte `1024 (place / 8) + 8 block + place % 8`. A place behind the live ones names the first of
//! them. At [`COUNTS`] is a byte a block, how many eights of places the block has. A block with a scale that is no number has
//! one at least.

use super::nano_int8::{STEP_BYTES, WIDE_STEP_BYTES, dot_step};
use super::nano_int8_codes::NanoStored;
use super::nano_product::ops;
use crate::asm::Source;

/// Blocks of a row, and the rows of a wave.
const BLOCKS: usize = 128;
const GROUP: usize = 64;
const ROWS: usize = 768;
/// Bytes of a column, of a block of them, and of all: the scales begin there.
const COLUMN: usize = ROWS / 2;
const BLOCK: usize = 32 * COLUMN;
pub const NANO_LIVE_SCALES: usize = BLOCKS * BLOCK;
/// Bytes a record's list takes, whose last ones are the counts.
pub const NANO_LIVE_LIST: usize = COUNTS + BLOCKS;
pub(super) const COUNTS: usize = 4096;
/// Local memory of a wave: the places of a record.
pub const NANO_LIVE_SEGMENT: usize = COUNTS;
/// Token rows of a record of a step.
const STEP_ROWS: usize = 4;

/// Registers: the lane, and what it adds to a block's address for its codes, its scales, its tokens' codes and scales, and
/// to the list's for its places.
const AT_CODES: usize = 1;
const AT_SCALES: usize = 2;
const AT_TOKENS: usize = 3;
const AT_FACTORS: usize = 4;
const AT_PLACES: usize = 5;
const PLACE: usize = 6;
const START: usize = 8;
const SUMS: usize = 16;

/// What a slot of the ring is: nothing more, a block's step, its first, its last, or nothing yet.
const BLOCK_STEP: usize = 1;
const FIRST: usize = 2;
const LAST: usize = 4;
const BUBBLE: usize = 8;

/// The scalars of a record's counts, and those behind them: which bytes of two words the first and the second digits of
/// two columns are, and the lanes of the other half.
const COUNTED: usize = 68;
const EVEN: &str = "s100";
const ODD: &str = "s101";
const ACROSS: &str = "s102, s103";

/// An instruction for `count` registers, two at a time.
fn pairs(out: &mut Source, count: usize, line: &dyn Fn(usize) -> String) {
    for at in (0..count).step_by(2) {
        out.line(&format!("{} :: {}", line(at), line(at + 1)));
    }
}

/// The arguments of [`super::nano_int8`]'s products. A record's last two words are the place of its first row in its token
/// tile, and the token tile its list is of. Leaves the addresses of the wave's rows in the matrix, of the first token tile
/// and of its output in `s[4:9]`.
fn opened(out: &mut Source, step: usize) {
    ops(
        out,
        &format!(
            "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx8 s[12:19], s[0:1], 0x20
s_mov_b32 s60, 0x4b400000
v_and_b32 v0, 31, v0
s_waitcnt lgkmcnt(0)
s_mul_hi_u32 s24, ttmp9, s13
s_cmp_eq_u32 s12, 1
s_cselect_b32 s24, ttmp9, s24
s_mul_i32 s25, s24, s12
s_sub_u32 s25, ttmp9, s25
s_cmp_eq_u32 s14, 0
s_cselect_b32 s26, s24, s25
s_cselect_b32 s27, s25, s24
s_lshl_b32 s28, s26, 5
s_add_u32 s10, s10, s28
s_addc_u32 s11, s11, 0
s_load_dwordx8 s[44:51], s[10:11], 0x0
s_waitcnt lgkmcnt(0)
s_cmp_eq_u32 s49, 0
s_cbranch_scc1 .Ldone
s_lshl_b32 s28, s27, 5
s_add_u32 s4, s4, s44
s_addc_u32 s5, s5, s45
s_add_u32 s4, s4, s28
s_addc_u32 s5, s5, 0
s_mul_i32 s30, s15, {step}
s_mul_hi_u32 s31, s48, s30
s_mul_i32 s41, s48, s30
s_add_u32 s6, s6, s41
s_addc_u32 s7, s7, s31
s_lshl_b32 s28, s27, {}
s_add_u32 s8, s8, s46
s_addc_u32 s9, s9, s47
s_add_u32 s8, s8, s28
s_addc_u32 s9, s9, 0",
            (GROUP * 4).trailing_zeros()
        ),
    );
    NanoStored::Mxfp4.constants(out);
    out.line(&format!("s_mov_b32 {EVEN}, 0x06040200"));
    out.line(&format!("s_mov_b32 {ODD}, 0x07050301"));
    for e in 0..8 {
        out.line(&format!("v_mov_b32 v{}, s60", START + e));
    }
}

/// The list of the record, whose address is the last argument, in local memory, and its counts in scalars.
fn listed(out: &mut Source) {
    ops(
        out,
        &format!(
            "s_mul_i32 s28, s51, {NANO_LIVE_LIST}
s_add_u32 s18, s18, s28
s_addc_u32 s19, s19, 0
s_load_dwordx16 s[{COUNTED}:{}], s[18:19], {COUNTS}
s_load_dwordx16 s[{}:{}], s[18:19], {}
v_lshlrev_b32 v{PLACE}, 4, v0",
            COUNTED + 15,
            COUNTED + 16,
            COUNTED + 31,
            COUNTS + 64
        ),
    );
    const HELD: usize = 64;
    for i in 0..COUNTS / 512 {
        let v = HELD + 4 * i;
        out.line(&format!(
            "global_load_dwordx4 v[{v}:{}], v{PLACE}, s[18:19] offset:{}",
            v + 3,
            512 * i
        ));
    }
    out.line("s_waitcnt vmcnt(0) lgkmcnt(0)");
    for i in 0..COUNTS / 512 {
        let v = HELD + 4 * i;
        out.line(&format!(
            "ds_store_b128 v{PLACE}, v[{v}:{}] offset:{}",
            v + 3,
            512 * i
        ));
    }
}

/// Where the lane's codes, scales and places lie behind the start of a block's codes and of its scales. The second half of the
/// lanes has the block that is `apart` behind.
fn placed(out: &mut Source, apart: usize) {
    ops(
        out,
        &format!(
            "v_and_b32 v7, 15, v0
v_lshrrev_b32 v{AT_PLACES}, 4, v0
v_mul_u32_u24 v{AT_CODES}, {}, v{AT_PLACES}
v_lshl_add_u32 v{AT_CODES}, v7, 1, v{AT_CODES}
v_mul_u32_u24 v{AT_SCALES}, {}, v{AT_PLACES}
s_lshl_b32 s28, s27, 5
s_add_u32 s28, s28, {NANO_LIVE_SCALES}
v_lshl_add_u32 v{AT_SCALES}, v7, 2, v{AT_SCALES}
v_add_nc_u32 v{AT_SCALES}, s28, v{AT_SCALES}",
            apart * BLOCK,
            apart * ROWS
        ),
    );
}

/// Asks for eight columns of a block by the two words of places at `list`: the wave's rows of each, two columns a register.
/// `s[30:31]` is where the block starts.
fn ask_columns(out: &mut Source, list: usize, addresses: usize, to: usize) {
    // a place has eight times the number of its column, and 48 times that are the bytes before it
    for j in 0..8 {
        let weight = 48u32 << (8 * (j % 4));
        let weight = if weight < 64 {
            weight.to_string()
        } else {
            format!("{weight:#010x}")
        };
        out.line(&format!(
            "v_dot4_u32_u8 v{}, v{}, {weight}, v{AT_CODES}",
            addresses + j,
            list + j / 4
        ));
    }
    const _: () = assert!(8 * 48 == COLUMN);
    for j in 0..8 {
        out.line(&format!(
            "global_load_d16_{}b16 v{}, v{}, s[30:31]",
            ["", "hi_"][j % 2],
            to + j / 2,
            addresses + j
        ));
    }
}

/// The codes of eight columns by the wave's 64 rows as four row tiles of two words each. `words` are used up, and so are
/// the eight registers at `digits`.
fn decoded(out: &mut Source, words: usize, digits: usize, codes: &dyn Fn(usize) -> usize) {
    let to = |i: usize| codes(i / 2) + i % 2;
    for q in 0..4 {
        out.line(&format!("v_and_b32 v{}, s61, v{}", digits + q, words + q));
    }
    for q in 0..4 {
        out.line(&format!("v_lshrrev_b32 v{0}, 4, v{0}", words + q));
    }
    for q in 0..4 {
        out.line(&format!(
            "v_and_b32 v{}, s61, v{}",
            digits + 4 + q,
            words + q
        ));
    }
    // the values by the two books of `nano_int8_codes`
    for i in 0..8 {
        out.line(&format!("v_perm_b32 v{}, s63, s64, v{}", to(i), digits + i));
    }
    for i in 0..8 {
        out.line(&format!("v_xor_b32 v{0}, s62, v{0}", digits + i));
    }
    for i in 0..8 {
        out.line(&format!("v_perm_b32 v{0}, s65, s66, v{0}", digits + i));
    }
    for i in 0..8 {
        out.line(&format!("v_xor_b32 v{0}, v{0}, v{1}", digits + i, to(i)));
    }
    // the bytes of a word are the digits `i` and `i + 2` of a column, then those of the next one
    for rows in 0..4 {
        for word in 0..2 {
            let from = digits + 4 * (rows % 2) + 2 * word;
            out.line(&format!(
                "v_perm_b32 v{}, v{}, v{from}, {}",
                codes(rows) + word,
                from + 1,
                [EVEN, ODD][rows / 2]
            ));
        }
    }
}

/// The scales of the four row tiles out of the word at `from`, half of what the file means: its codes stand for twice a digit.
fn scaled(out: &mut Source, from: usize, to: usize) {
    out.line(&format!("v_xor_b32 v{from}, 0x80808080, v{from}"));
    for rows in 0..4 {
        out.line(&format!(
            "v_bfe_i32 v{}, v{from}, {}, 8",
            to + rows,
            8 * rows
        ));
    }
    for rows in 0..4 {
        out.line(&format!("v_ldexp_f32 v{0}, 1.0, v{0}", to + rows));
    }
}

/// The byte of the counts at the scalar `at`, in `s22`.
fn counted(out: &mut Source, at: &str) {
    ops(
        out,
        &format!(
            "s_lshr_b32 m0, {at}, 2
s_lshl_b32 s36, {at}, 3
s_movrels_b32 s22, s{COUNTED}
s_lshr_b32 s22, s22, s36"
        ),
    );
}

/// The registers of a step's program.
mod step {
    /// Four row tiles of four sums, and of eight dots.
    pub const DOTS: usize = 32;
    pub const CODES: usize = 64;
    pub const SPARE: usize = 72;
    pub const SCALES: usize = 80;
    pub const OTHERS: usize = 84;
    /// The ring's slots: the scales of four tokens, eight columns, the tokens' codes, the scales of the rows.
    pub const RING: usize = 88;
    pub const SLOT: usize = 12;
    pub const SLOTS: usize = 6;
    pub const COLUMNS: usize = 4;
    pub const TOKENS: usize = 8;
    pub const EXPONENTS: usize = 10;
    pub const LIST: usize = RING + SLOT * SLOTS;
    /// Loads of a slot, and how many of the slots behind it may be under way when it is read: with its own next ones they
    /// are no more than the card counts.
    pub const LOADS: usize = 11;
    pub const BEHIND: usize = {
        let (rest, room) = (LOADS * (SLOTS - 1), 63 - LOADS);
        if rest < room { rest } else { room }
    };
    /// The scalars that say what a slot is.
    pub const KINDS: usize = 52;
}

/// **The product of a step's rows.** A record has up to four, whose codes have two bytes. A matrix step takes eight columns
/// of each of two blocks that lie side by side: of its sixteen token rows the first eight are the four rows over the first
/// block, upper bytes and then lower ones, with zeros in the columns of the second, and the last eight are the same over
/// the second block. So a turn of the loop is one matrix step a row tile, and a pair of blocks takes as many as the fuller
/// of the two has eights of live neurons.
fn stepped() -> String {
    use step::{
        BEHIND, CODES, COLUMNS, DOTS, EXPONENTS, KINDS, LIST, OTHERS, RING, SCALES, SLOT, SLOTS,
        SPARE, TOKENS,
    };
    let mut out = Source::new(
        "nano_int16_mxfp4_live_gfx1201_v1.s",
        "MXFP4 rows by the live columns of up to four Q16B32 token rows on the integer matrix unit, stored as FP32 rows.",
    );
    opened(&mut out, WIDE_STEP_BYTES);
    listed(&mut out);
    placed(&mut out, 1);
    ops(
        &mut out,
        &format!(
            "s_mov_b32 s58, 0x43800000
s_mov_b32 s102, 0x76543210
s_mov_b32 s103, 0xfedcba98
v_mul_u32_u24 v7, {WIDE_STEP_BYTES}, v{AT_PLACES}
s_lshl_b32 s28, s50, 2
v_add_nc_u32 v{AT_FACTORS}, s28, v7
s_lshl_b32 s28, s50, 4
v_and_b32 v{AT_TOKENS}, 3, v0
v_lshl_add_u32 v7, v{AT_TOKENS}, 4, v7
v_bfe_u32 v{AT_TOKENS}, v0, 2, 1
v_lshl_add_u32 v{AT_TOKENS}, v{AT_TOKENS}, 9, v7
v_add_nc_u32 v{AT_TOKENS}, s28, v{AT_TOKENS}
v_add_nc_u32 v{AT_TOKENS}, 64, v{AT_TOKENS}
v_lshlrev_b32 v{AT_PLACES}, 3, v{AT_PLACES}"
        ),
    );
    for v in (0..16).step_by(2) {
        out.line(&format!(
            "v_dual_mov_b32 v{}, 0 :: v_dual_mov_b32 v{}, 0",
            SUMS + v,
            SUMS + v + 1
        ));
    }
    out.comment("the lanes without a token of their block hold zeros");
    for slot in 0..SLOTS {
        let tokens = RING + SLOT * slot + TOKENS;
        out.line(&format!(
            "v_dual_mov_b32 v{tokens}, 0 :: v_dual_mov_b32 v{}, 0",
            tokens + 1
        ));
        out.line(&format!("s_mov_b32 s{}, {BUBBLE}", KINDS + slot));
    }
    out.comment(
        "s20 the pair of blocks, s21 its step and s22 its steps, of what is asked for next",
    );
    ops(
        &mut out,
        "s_mov_b32 s20, -1
s_mov_b32 s21, 0
s_mov_b32 s22, 0
s_wait_dscnt 0",
    );
    out.label(".Lturn");
    for slot in 0..SLOTS {
        let (ring, kind) = (RING + SLOT * slot, format!("s{}", KINDS + slot));
        ops(
            &mut out,
            &format!(
                "s_add_u32 s21, s21, 1
s_cmp_lt_u32 s21, s22
s_cbranch_scc1 .Lfound{slot}"
            ),
        );
        out.label(&format!(".Lseek{slot}"));
        ops(
            &mut out,
            &format!(
                "s_add_u32 s20, s20, 1
s_cmp_ge_u32 s20, {}
s_cbranch_scc1 .Lover{slot}
s_lshl_b32 s38, s20, 1",
                BLOCKS / 2
            ),
        );
        counted(&mut out, "s38");
        ops(
            &mut out,
            &format!(
                "s_bfe_u32 s36, s22, 0x80008
s_and_b32 s22, s22, 0xff
s_max_u32 s22, s22, s36
s_cmp_eq_u32 s22, 0
s_cbranch_scc1 .Lseek{slot}
s_mov_b32 s21, 0"
            ),
        );
        out.label(&format!(".Lfound{slot}"));
        ops(
            &mut out,
            &format!(
                "s_cmp_eq_u32 s21, 0
s_cselect_b32 s59, {}, {BLOCK_STEP}
s_add_u32 s36, s21, 1
s_cmp_eq_u32 s36, s22
s_cselect_b32 s36, {LAST}, 0
s_or_b32 s59, s59, s36
s_mov_b32 s37, -1
s_branch .Lasked{slot}",
                BLOCK_STEP | FIRST
            ),
        );
        out.label(&format!(".Lover{slot}"));
        ops(
            &mut out,
            "s_mov_b32 s59, 0
s_mov_b32 s37, 0
s_mov_b32 s21, 0
s_mov_b32 s22, 0",
        );
        out.label(&format!(".Lasked{slot}"));
        ops(
            &mut out,
            &format!(
                "s_lshl_b32 s36, s20, 4
s_lshl_b32 s38, s21, 10
s_add_u32 s36, s36, s38
v_add_nc_u32 v{PLACE}, s36, v{AT_PLACES}
ds_load_b64 v[{LIST}:{}], v{PLACE}
s_cmp_eq_u32 {kind}, 0
s_cbranch_scc1 .Lstore
s_bitcmp1_b32 {kind}, {}
s_cbranch_scc1 .Lask{slot}
s_waitcnt vmcnt({})",
                LIST + 1,
                BUBBLE.trailing_zeros(),
                BEHIND
            ),
        );
        let codes = |rows: usize| CODES + 2 * rows;
        decoded(&mut out, ring + COLUMNS, SPARE, &codes);
        out.line(&format!("s_bitcmp1_b32 {kind}, {}", FIRST.trailing_zeros()));
        out.line(&format!("s_cbranch_scc0 .Lmore{slot}"));
        let dots = |rows: usize| DOTS + 8 * rows;
        let products = |out: &mut Source, first: bool| {
            for rows in 0..4 {
                let start = if first { START } else { dots(rows) };
                out.line(&dot_step(
                    dots(rows) as u32,
                    (ring + TOKENS) as u32,
                    codes(rows) as u32,
                    start as u32,
                ));
            }
        };
        products(&mut out, true);
        out.line(&format!("s_branch .Ldots{slot}"));
        out.label(&format!(".Lmore{slot}"));
        products(&mut out, false);
        out.label(&format!(".Ldots{slot}"));
        out.line(&format!("s_bitcmp1_b32 {kind}, {}", LAST.trailing_zeros()));
        out.line(&format!("s_cbranch_scc0 .Lask{slot}"));
        scaled(&mut out, ring + EXPONENTS, SCALES);
        for rows in 0..4 {
            out.line(&format!(
                "v_permlanex16_b32 v{}, v{}, {ACROSS}",
                OTHERS + rows,
                SCALES + rows
            ));
        }
        out.line("s_cmp_gt_u32 s49, 2");
        out.line(&format!("s_cbranch_scc1 .Lfour{slot}"));
        for tokens in [2, STEP_ROWS] {
            if tokens == STEP_ROWS {
                out.label(&format!(".Lfour{slot}"));
            }
            added(&mut out, tokens, ring, &dots);
            if tokens < STEP_ROWS {
                out.line(&format!("s_branch .Lask{slot}"));
            }
        }
        out.label(&format!(".Lask{slot}"));
        ops(
            &mut out,
            &format!(
                "s_mov_b32 {kind}, s59
s_mul_i32 s36, s20, {}
s_add_u32 s30, s4, s36
s_addc_u32 s31, s5, 0
s_mul_i32 s36, s20, {}
s_add_u32 s32, s6, s36
s_addc_u32 s33, s7, 0
s_and_b32 s36, s21, 1
s_lshl_b32 s36, s36, 8
s_lshr_b32 s38, s21, 1
s_lshl_b32 s38, s38, 3
s_add_u32 s36, s36, s38
s_add_u32 s34, s32, s36
s_addc_u32 s35, s33, 0
s_wait_dscnt 0
s_mov_b32 exec_lo, s37",
                2 * BLOCK,
                2 * WIDE_STEP_BYTES
            ),
        );
        ask_columns(&mut out, LIST, SPARE, ring + COLUMNS);
        ops(
            &mut out,
            &format!(
                "s_mul_i32 s36, s20, {}
v_add_nc_u32 v{SPARE}, s36, v{AT_SCALES}
global_load_dwordx4 v[{ring}:{}], v{AT_FACTORS}, s[32:33]
global_load_dword v{}, v{SPARE}, s[4:5]
s_and_b32 exec_lo, s37, 0xff0000ff
global_load_dwordx2 v[{}:{}], v{AT_TOKENS}, s[34:35]
s_mov_b32 exec_lo, -1",
                2 * ROWS,
                ring + 3,
                ring + EXPONENTS,
                ring + TOKENS,
                ring + TOKENS + 1
            ),
        );
    }
    out.line("s_branch .Lturn");
    out.label(".Lstore");
    ops(
        &mut out,
        "s_waitcnt vmcnt(0)
s_wait_dscnt 0
s_mov_b32 exec_lo, 0xffff
v_lshlrev_b32 v7, 2, v0",
    );
    for token in 0..STEP_ROWS {
        if token > 0 {
            out.line(&format!("s_cmp_le_u32 s49, {token}"));
            out.line("s_cbranch_scc1 .Ldone");
            out.line("v_add_nc_u32 v7, s17, v7");
        }
        for rows in 0..4 {
            out.line(&format!(
                "global_store_dword v7, v{}, s[8:9] offset:{}",
                SUMS + 4 * rows + token,
                64 * rows
            ));
        }
    }
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// What the dots of a pair of blocks add to the sums of `tokens` token rows. The first half of the lanes has the first
/// block's dots and the second half the second one's. The sums lie in the first half, which takes its own block before the
/// other one's.
fn added(out: &mut Source, tokens: usize, factors: usize, dots: &dyn Fn(usize) -> usize) {
    let upper = |rows: usize, token: usize| dots(rows) + token;
    let lower = |rows: usize, token: usize| dots(rows) + 4 + token;
    let sum = |rows: usize, token: usize| SUMS + 4 * rows + token;
    let all = |out: &mut Source, line: &dyn Fn(usize, usize) -> String| {
        for rows in 0..4 {
            pairs(out, tokens, &|token| line(rows, token));
        }
    };
    all(out, &|rows, token| {
        format!("v_dual_subrev_f32 v{0}, s60, v{0}", upper(rows, token))
    });
    all(out, &|rows, token| {
        format!("v_dual_subrev_f32 v{0}, s60, v{0}", lower(rows, token))
    });
    all(out, &|rows, token| {
        format!(
            "v_dual_fmac_f32 v{}, s58, v{}",
            lower(rows, token),
            upper(rows, token)
        )
    });
    all(out, &|rows, token| {
        format!(
            "v_dual_mul_f32 v{0}, v{1}, v{0}",
            lower(rows, token),
            factors + token
        )
    });
    for rows in 0..4 {
        for token in 0..tokens {
            out.line(&format!(
                "v_permlanex16_b32 v{}, v{}, {ACROSS}",
                upper(rows, token),
                lower(rows, token)
            ));
        }
    }
    for (from, scales) in [
        (&lower as &dyn Fn(usize, usize) -> usize, step::SCALES),
        (&upper, step::OTHERS),
    ] {
        all(out, &|rows, token| {
            format!(
                "v_dual_fmac_f32 v{}, v{}, v{}",
                sum(rows, token),
                from(rows, token),
                scales + rows
            )
        });
    }
}

/// The registers of a prompt's program.
mod prompt {
    /// Behind the sums of four row tiles by four token tiles.
    pub const DOTS: usize = 144;
    pub const FACTORS: usize = 152;
    /// Four words of each row tile.
    pub const CODES: usize = 160;
    pub const SCALES: usize = 176;
    /// The ring's slots: sixteen columns twice, the scales of the rows, then of each token tile the codes and the scales.
    pub const RING: usize = 180;
    pub const SLOT: usize = 29;
    pub const SLOTS: usize = 2;
    pub const EXPONENTS: usize = 8;
    pub const TOKENS: usize = 9;
    pub const TILE: usize = 5;
    pub const MOVED: usize = RING + SLOT * SLOTS;
    pub const LOADS: usize = 25;
    pub const TOKEN_TILES: usize = 4;
    /// The scalars that say which token tiles there are, and where they lie.
    pub const THERE: usize = 54;
    pub const BASES: usize = 40;
}

/// **The product of a prompt's rows.** A record has up to 64, whose codes have a byte. Of so many rows of one text four
/// neurons in five are live in one or another, so every column is read, in order: a block takes two matrix steps of sixteen
/// columns a row tile, and there is no list.
fn prompted() -> String {
    use prompt::{
        BASES, CODES, DOTS, EXPONENTS, FACTORS, LOADS, MOVED, RING, SCALES, SLOT, SLOTS, THERE,
        TILE, TOKEN_TILES, TOKENS,
    };
    let mut out = Source::new(
        "nano_int8_mxfp4_turned_gfx1201_v1.s",
        "MXFP4 rows that lie by their columns by up to 64 Q8B32 token rows on the integer matrix unit, stored as FP32 rows.",
    );
    opened(&mut out, STEP_BYTES);
    placed(&mut out, 0);
    ops(
        &mut out,
        &format!(
            "v_and_b32 v7, 7, v0
v_lshlrev_b32 v{AT_FACTORS}, 3, v{AT_PLACES}
v_add_nc_u32 v7, v{AT_FACTORS}, v7
v_lshlrev_b32 v{AT_FACTORS}, 2, v7
v_lshlrev_b32 v{AT_TOKENS}, 4, v0
v_mul_u32_u24 v{AT_PLACES}, {}, v{AT_PLACES}
v_add_nc_u32 v{AT_CODES}, v{AT_CODES}, v{AT_PLACES}
s_mov_b32 s{BASES}, s6
s_mov_b32 s{}, s7
s_mov_b32 s{THERE}, -1",
            8 * COLUMN,
            BASES + 1
        ),
    );
    out.comment("the token tiles: their addresses, and which of them the record has");
    for tile in 1..TOKEN_TILES {
        let to = BASES + 2 * tile;
        ops(
            &mut out,
            &format!(
                "s_add_u32 s{to}, s{}, s30
s_addc_u32 s{}, s{}, 0
s_cmp_gt_u32 s49, {}
s_cselect_b32 s{}, -1, 0",
                to - 2,
                to + 1,
                to - 1,
                16 * tile,
                THERE + tile
            ),
        );
    }
    for v in (0..32 * TOKEN_TILES).step_by(2) {
        out.line(&format!(
            "v_dual_mov_b32 v{}, 0 :: v_dual_mov_b32 v{}, 0",
            SUMS + v,
            SUMS + v + 1
        ));
    }
    let sums = |rows: usize, tile: usize| SUMS + 8 * (rows * TOKEN_TILES + tile);
    let codes = |rows: usize, step: usize| CODES + 4 * rows + 2 * step;
    // The loads behind the last block have no lanes. They count all the same, so a wait means one slot everywhere.
    let ask = |out: &mut Source, slot: usize| {
        let ring = RING + SLOT * slot;
        ops(
            out,
            &format!(
                "s_add_u32 s20, s20, 1
s_cmp_lt_u32 s20, {BLOCKS}
s_cselect_b32 s37, -1, 0
s_mul_i32 s36, s20, {ROWS}
v_add_nc_u32 v{MOVED}, s36, v{AT_SCALES}
s_mov_b32 exec_lo, s37
global_load_dword v{}, v{MOVED}, s[4:5]
s_mov_b32 exec_lo, -1
s_mul_i32 s36, s20, {BLOCK}
s_add_u32 s30, s4, s36
s_addc_u32 s31, s5, 0
s_mul_i32 s36, s20, {STEP_BYTES}
v_add_nc_u32 v{MOVED}, s36, v{AT_TOKENS}
v_add_nc_u32 v{}, s36, v{AT_FACTORS}
s_mov_b32 exec_lo, s37",
                ring + EXPONENTS,
                MOVED + 1
            ),
        );
        for step in 0..2 {
            for j in 0..8 {
                out.line(&format!(
                    "global_load_d16_{}b16 v{}, v{AT_CODES}, s[30:31] offset:{}",
                    ["", "hi_"][j % 2],
                    ring + 4 * step + j / 2,
                    COLUMN * (16 * step + j)
                ));
            }
        }
        for tile in 0..TOKEN_TILES {
            let (to, base) = (ring + TOKENS + TILE * tile, BASES + 2 * tile);
            ops(
                out,
                &format!(
                    "s_and_b32 exec_lo, s37, s{}
global_load_dwordx4 v[{to}:{}], v{MOVED}, s[{base}:{}] offset:64
global_load_dword v{}, v{}, s[{base}:{}]",
                    THERE + tile,
                    to + 3,
                    base + 1,
                    to + 4,
                    MOVED + 1,
                    base + 1
                ),
            );
        }
        out.line("s_mov_b32 exec_lo, -1");
    };
    out.comment("s20 the block that was asked for last");
    out.line("s_mov_b32 s20, -1");
    for slot in 0..SLOTS {
        ask(&mut out, slot);
    }
    out.label(".Lturn");
    for slot in 0..SLOTS {
        let ring = RING + SLOT * slot;
        out.line(&format!("s_waitcnt vmcnt({})", LOADS * (SLOTS - 1)));
        for step in 0..2 {
            decoded(&mut out, ring + 4 * step, DOTS, &|rows| codes(rows, step));
        }
        scaled(&mut out, ring + EXPONENTS, SCALES);
        for tile in 0..TOKEN_TILES {
            if tile > 0 {
                out.line(&format!("s_cmp_le_u32 s49, {}", 16 * tile));
                out.line(&format!("s_cbranch_scc1 .Lask{slot}"));
            }
            let tokens = ring + TOKENS + TILE * tile;
            for e in 0..8 {
                out.line(&format!(
                    "v_mov_b32_dpp v{}, v{} dpp8:[{}]",
                    FACTORS + e,
                    tokens + 4,
                    vec![e.to_string(); 8].join(",")
                ));
            }
            for rows in 0..4 {
                for step in 0..2 {
                    out.line(&dot_step(
                        DOTS as u32,
                        (tokens + 2 * step) as u32,
                        codes(rows, step) as u32,
                        if step == 0 { START } else { DOTS } as u32,
                    ));
                }
                pairs(&mut out, 8, &|e| {
                    format!("v_dual_subrev_f32 v{0}, s60, v{0}", DOTS + e)
                });
                pairs(&mut out, 8, &|e| {
                    format!("v_dual_mul_f32 v{0}, v{1}, v{0}", DOTS + e, FACTORS + e)
                });
                pairs(&mut out, 8, &|e| {
                    format!(
                        "v_dual_fmac_f32 v{}, v{}, v{}",
                        sums(rows, tile) + e,
                        DOTS + e,
                        SCALES + rows
                    )
                });
            }
        }
        out.label(&format!(".Lask{slot}"));
        ask(&mut out, slot);
    }
    out.line(&format!("s_cmp_lt_u32 s20, {}", BLOCKS + SLOTS - 1));
    out.line("s_cbranch_scc1 .Lturn");
    ops(
        &mut out,
        "s_waitcnt vmcnt(0)
v_and_b32 v5, 15, v0
v_lshlrev_b32 v5, 2, v5
v_lshrrev_b32 v6, 4, v0
v_lshlrev_b32 v6, 3, v6
v_mul_u32_u24 v7, s17, v6
v_add_nc_u32 v5, v5, v7",
    );
    out.comment("v5 the lane's place in its token's row, v6 the token");
    for tile in 0..TOKEN_TILES {
        if tile > 0 {
            ops(
                &mut out,
                &format!(
                    "s_cmp_le_u32 s49, {}
s_cbranch_scc1 .Ldone
v_add_nc_u32 v6, 9, v6
s_mul_i32 s28, s17, 9
v_add_nc_u32 v5, s28, v5",
                    16 * tile
                ),
            );
        }
        for e in 0..8 {
            if e > 0 {
                out.line("v_add_nc_u32 v6, 1, v6");
                out.line("v_add_nc_u32 v5, s17, v5");
            }
            out.line("v_cmpx_gt_u32 s49, v6");
            for rows in 0..4 {
                out.line(&format!(
                    "global_store_dword v5, v{}, s[8:9] offset:{}",
                    sums(rows, tile) + e,
                    64 * rows
                ));
            }
            out.line("s_mov_b32 exec_lo, -1");
        }
    }
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// The source of the program of that name, and its file.
pub fn source(name: &str) -> Option<(String, &'static str)> {
    match name {
        "nano-int16-mxfp4-live" => Some((stepped(), "nano_int16_mxfp4_live_gfx1201_v1.s")),
        "nano-int8-mxfp4-turned" => Some((prompted(), "nano_int8_mxfp4_turned_gfx1201_v1.s")),
        _ => None,
    }
}
