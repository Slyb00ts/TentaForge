// =============================================================================
// File: nano_int8.rs
// Description: NemoChonk Nano's prompt products on gfx1201's integer matrix unit: the quantizer of FP32 rows to blocks of 32 signed codes, and the products of the rows of twelve stored types by those codes, thirty-two matrix rows and up to sixty-four token rows a wave, either stored as FP32 rows or activated and quantized again in the wave for the product behind them.
// Example: kernel-forge nano-int8-q8 backends/amd/asm/nano_int8_q8_gfx1201_v1.s
// =============================================================================

//! **The definition.** A row of activations is `Q8B32` (`tenta_w4a8::quantize_row`): a block of 32 values has the scale
//! `d = m / 127` and the codes `rne(x · (127 / m))`, `m = max |x|`. A product of a matrix row and a token row starts at
//! `+0.0` and takes the blocks in ascending order: `acc = fma(f32(I) · d, w, acc)`, where `I` is an exact integer and `w`
//! the FP32 scale that goes with it. No value reads another row or token, so the bits of a result do not depend on the
//! tile, the block or the wave it was computed in. By stored type:
//!
//! | type | `I` | `w` |
//! |---|---|---|
//! | `Q8_0` | the dot of the codes | the block's scale |
//! | MXFP4 | the dot of twice the values | half the block's scale |
//! | `Q6_K` | the dots of the block's two groups of sixteen columns, each times its group's integer scale, added up | the scale of the 256 columns |
//! | `IQ3_S` | the dot of the signed grid values | that scale times `2 s + 1`, `s` the block's four bits |
//! | `IQ3_XXS` | the dot of the signed grid values | that scale times `s / 2 + 1/4` |
//! | `IQ2_XXS` | the dot of the signed grid values | that scale times `(2 s + 1) / 8` |
//! | `IQ1_S` | the dot of eight times the grid's values, each one more or less by the block's shift bit | that scale times `(2 s + 1) / 8` |
//! | `IQ2_S`, `IQ2_XS` | the dots of the block's two groups of sixteen columns, each times its `2 s + 1`, added up | that scale over 8 |
//! | `IQ4_XS` | the dot of the book's values | that scale times the block's six bits less 32 |
//! | `Q5_K`, `Q4_K` | the dot of the codes | that scale times the block's six bits |
//!
//! `Q5_K` and `Q4_K` also store a minimum. With `S` the sum of the block's token codes and `m` the minimum, a step is
//! `acc = fma(fma(f32(S), -m, f32(I) · w), d, acc)`.
//!
//! **The layout.** Token rows lie in tiles of sixteen. A tile holds a step of [`STEP_BYTES`] a block: sixteen FP32
//! scales, then sixteen bytes for each of the 32 lanes. Lane `16 h + t` holds token `t`: the columns `8 h .. 8 h + 8` of
//! the block in its first eight bytes, which enter the first matrix step, and `16 + 8 h .. 24 + 8 h` in its last eight,
//! which enter the second. So a matrix step takes sixteen columns that lie together, which is a group of `Q6_K`, and one
//! row of codes serves matrices of every type.
//!
//! **The integer is read as a float by its accumulator's start.** The first matrix step starts from the bits of
//! `1.5 · 2^23`, so behind it the accumulator holds the float `1.5 · 2^23 + I` (`|I| < 2^22`), and one subtraction
//! leaves `f32(I)`.

use super::nano_int8_codes::{NanoStored, table};
use super::nano_product::ops;
use super::sampling::divide_f32;
use crate::asm::{LoadQueue, Source};

/// Bytes of one block of a token tile: sixteen scales and 32 lanes of sixteen codes.
pub const STEP_BYTES: usize = 64 + 512;
/// Blocks one wave of the quantizer answers.
pub const QUANTIZE_BLOCKS: usize = 8;

/// The scalar that holds the bits of `1.5 · 2^23`.
const MAGIC_SGPR: &str = "s60";

/// What a product reads and what it leaves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shape {
    pub weights: NanoStored,
    /// Whether it stores the activation of every sum as token tiles, or the sums as FP32 rows.
    pub activated: bool,
}

/// **The quantizer.** Arguments: `0x00` FP32 rows, `0x08` token tiles, `0x10` a list of source rows or zero, `0x18`
/// blocks a row, `0x1c` slots, `0x20` groups of [`QUANTIZE_BLOCKS`] a row, `0x24` `2^32` over them rounded up, `0x28`
/// bytes from one source row to the next. Slot `i` is source row `list[i]`, or `i`
/// without a list. A slot past the last one, and one that names row `2^32 - 1`, holds zeros. A tile whose slots name row
/// `2^32 - 2` is not written: a list may be shorter than the packet that was made for it.
pub fn quantize() -> String {
    let mut out = Source::new(
        "nano_int8_quantize_gfx1201_v1.s",
        "Q8B32 token tiles of sixteen rows from FP32 rows, eight blocks a wave.",
    );
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
s_mov_b32 s60, 0x4b400000
s_mov_b32 s76, 0x76543210
s_mov_b32 s77, 0xfedcba98
v_and_b32 v0, 31, v0
s_waitcnt lgkmcnt(0)
s_mul_hi_u32 s16, ttmp9, s13
s_cmp_eq_u32 s12, 1
s_cselect_b32 s16, ttmp9, s16
s_mul_i32 s17, s16, s12
s_sub_u32 s17, ttmp9, s17",
    );
    out.comment("v1 the slot, v2 the source row, v3 the lane's half");
    ops(
        &mut out,
        "v_and_b32 v1, 15, v0
s_lshl_b32 s18, s16, 4
v_or_b32 v1, s18, v1
v_lshrrev_b32 v3, 4, v0
v_mov_b32 v2, v1
v_cmp_gt_u32 vcc_lo, s11, v1
s_mov_b32 s20, vcc_lo
s_cmp_eq_u64 s[8:9], 0
s_cbranch_scc1 .Lplain
v_cndmask_b32 v4, 0, v1, vcc_lo
v_lshlrev_b32 v4, 2, v4
global_load_dword v2, v4, s[8:9]
s_waitcnt vmcnt(0)
v_cmp_eq_u32 vcc_lo, -2, v2
s_cbranch_vccnz .Ldone
v_cmp_ne_u32 vcc_lo, -1, v2
s_and_b32 s20, s20, vcc_lo",
    );
    out.label(".Lplain");
    out.comment("v4 and v5 the lane's two runs of eight values, v6 its codes, v7 its scale");
    ops(
        &mut out,
        "v_cndmask_b32_e64 v2, 0, v2, s20
v_mul_lo_u32 v2, v2, s14
s_lshl_b32 s18, s17, 10
v_add_nc_u32 v2, s18, v2
v_lshl_add_u32 v4, v3, 5, v2
v_add_nc_u32 v5, 64, v4
s_mul_i32 s18, s16, s10
s_lshl_b32 s19, s17, 3
s_add_u32 s18, s18, s19
s_mul_hi_u32 s19, s18, 576
s_mul_i32 s18, s18, 576
s_add_u32 s6, s6, s18
s_addc_u32 s7, s7, s19
v_lshlrev_b32 v6, 4, v0
v_lshlrev_b32 v7, 2, v0
v_mov_b32 v60, 0x42fe0000
v_mov_b32 v61, 0",
    );
    for block in 0..QUANTIZE_BLOCKS {
        for (run, address) in [(0, 4), (1, 5)] {
            for half in 0..2 {
                let first = 64 + 16 * block + 8 * run + 4 * half;
                out.line(&format!(
                    "global_load_dwordx4 v[{first}:{}], v{address}, s[4:5] offset:{}",
                    first + 3,
                    128 * block + 16 * half
                ));
            }
        }
    }
    let mut left = 4 * QUANTIZE_BLOCKS;
    for block in 0..QUANTIZE_BLOCKS {
        left -= 4;
        out.line(&format!("s_waitcnt vmcnt({left})"));
        let x = 64 + 16 * block;
        out.line(&format!(
            "v_maximum3_f32 v8, |v{x}|, |v{}|, |v{}|",
            x + 1,
            x + 2
        ));
        for pair in 0..6 {
            out.line(&format!(
                "v_maximum3_f32 v8, v8, |v{}|, |v{}|",
                x + 3 + 2 * pair,
                x + 4 + 2 * pair
            ));
        }
        out.line(&format!("v_maximum_f32 v8, v8, |v{}|", x + 15));
        ops(
            &mut out,
            "v_permlanex16_b32 v9, v8, s76, s77
v_maximum_f32 v8, v8, v9
v_cndmask_b32_e64 v8, 0, v8, s20",
        );
        divide_f32(&mut out, 10, 8, 60, [11, 12, 13, 14, 15]);
        divide_f32(&mut out, 16, 60, 8, [11, 12, 13, 14, 15]);
        ops(
            &mut out,
            "v_cmp_class_f32 s21, v8, 0x203
v_cmp_gt_f32 s22, 0x0d800000, v8
s_or_b32 vcc_lo, s21, s22
v_cndmask_b32_e64 v10, v10, 0, s22
v_cndmask_b32_e64 v10, v10, 0x7fc00000, s21
v_mov_b32 v17, v16",
        );
        for i in (0..16).step_by(2) {
            let (a, b) = (x + i, x + i + 1);
            // the two sources of a pair must lie in different banks, so one reads a copy of the reciprocal
            out.line(&format!(
                "v_dual_mul_f32 v{a}, v{a}, v16 :: v_dual_mul_f32 v{b}, v{b}, v17"
            ));
        }
        for i in (0..16).step_by(2) {
            let (a, b) = (x + i, x + i + 1);
            out.line(&format!(
                "v_dual_add_f32 v{a}, s60, v{a} :: v_dual_add_f32 v{b}, s60, v{b}"
            ));
        }
        for quad in 0..4 {
            let q = x + 4 * quad;
            out.line(&format!("v_perm_b32 v{q}, v{}, v{q}, 0x0c0c0400", q + 1));
            out.line(&format!(
                "v_perm_b32 v{}, v{}, v{}, 0x04000c0c",
                q + 2,
                q + 3,
                q + 2
            ));
            out.line(&format!("v_or_b32 v{}, v{q}, v{}", 20 + quad, q + 2));
            out.line(&format!("v_cndmask_b32 v{0}, v{0}, v61, vcc_lo", 20 + quad));
        }
        let at = STEP_BYTES * block;
        out.line(&format!(
            "global_store_dwordx4 v6, v[20:23], s[6:7] offset:{}",
            at + 64
        ));
        out.line("s_mov_b32 exec_lo, 0xffff");
        out.line(&format!("global_store_dword v7, v10, s[6:7] offset:{at}"));
        out.line("s_mov_b32 exec_lo, -1");
    }
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// Registers of a product's wave.
pub(super) const LANE: u32 = 0;
/// Offsets of the lane's weight codes and of its row's scales, and of its token codes and scales.
pub(super) const AT_CODES: u32 = 1;
pub(super) const AT_SCALE: u32 = 2;
const AT_TOKENS: u32 = 3;
const AT_SCALES: u32 = 4;
/// The scale of the block at hand, or of its two groups.
pub(super) const GROUPS: [u32; 2] = [5, 6];
const START: u32 = 8;
const SUMS: u32 = 16;
pub(super) const DOTS: u32 = 80;
pub(super) const RING: u32 = 96;

/// The first register of the sums of row tile `rt` and token tile `tt`.
const fn sums(rt: u32, tt: u32) -> u32 {
    SUMS + 8 * (rt * 4 + tt)
}

pub(super) struct BlockWalk {
    pub(super) weights: NanoStored,
    tiles: u32,
    pub(super) queue: LoadQueue,
}

impl BlockWalk {
    /// A token tile's scales, then its codes.
    fn tokens(&self, set: usize, tt: u32) -> u32 {
        self.weights.tokens() + (set as u32 * 4 + tt) * 12
    }
    fn issue_tokens(&mut self, out: &mut Source, set: usize, block: usize) {
        let at = block * STEP_BYTES;
        for tt in 0..self.tiles {
            let x = self.tokens(set, tt);
            let base = 32 + 2 * tt;
            let base = format!("s[{base}:{}]", base + 1);
            for half in 0..2 {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{AT_SCALES}, {base} offset:{}",
                    x + 4 * half,
                    x + 4 * half + 3,
                    at + 16 * half as usize
                ));
            }
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{AT_TOKENS}, {base} offset:{}",
                x + 8,
                x + 11,
                at + 64
            ));
        }
        self.queue
            .issue(&format!("x{set}"), 3 * self.tiles as usize);
    }

    fn multiply(&self, out: &mut Source, block: usize, set: usize) {
        let (chunk, _) = self.weights.strides();
        let (slot, at) = (block / chunk, block % chunk);
        if at == 0 {
            self.open(out, slot);
        }
        if self.weights.indexed() {
            self.look_up(out, slot, at as u32);
        }
        let pairs = |line: &dyn Fn(u32) -> String, out: &mut Source| {
            for e in (0..8).step_by(2) {
                out.line(&format!("{} :: {}", line(e), line(e + 1)));
            }
        };
        for rt in 0..2 {
            let (codes, scale) = self.decode(out, slot, rt, at as u32);
            for tt in 0..self.tiles {
                if self.weights.passes_over() && matches!(tt, 1 | 2) {
                    let branch = ["scc0", "vccz"][tt as usize - 1];
                    out.line(&format!("s_cbranch_{branch} .Lpast{block}x{rt}"));
                }
                let x = self.tokens(set, tt);
                let sum = sums(rt, tt);
                // a group of sixteen columns has a scale of its own, so each step leaves its own dots
                let grouped = self.weights.grouped();
                let above_minimum = self.weights.above_minimum();
                if above_minimum && rt == 0 {
                    self.count(out, tt, x + 8);
                }
                let last = if grouped { DOTS } else { DOTS + 8 * (tt % 2) };
                let steps = if grouped {
                    [(0, DOTS, START), (2, DOTS + 8, START)]
                } else {
                    [(0, last, START), (2, last, last)]
                };
                for (step, dots, start) in steps {
                    out.line(&format!(
                        "v_wmma_i32_16x16x16_iu8 v[{dots}:{}], v[{}:{}], v[{}:{}], v[{start}:{}] neg_lo:[1,1,0]",
                        dots + 7,
                        x + 8 + step,
                        x + 9 + step,
                        codes + step,
                        codes + 1 + step,
                        start + 7
                    ));
                }
                let whole = |of: u32| {
                    move |e| format!("v_dual_subrev_f32 v{0}, {MAGIC_SGPR}, v{0}", of + e)
                };
                pairs(&whole(last), out);
                if grouped {
                    pairs(&whole(DOTS + 8), out);
                    pairs(
                        &|e| format!("v_dual_mul_f32 v{0}, v{0}, v{1}", last + e, GROUPS[0]),
                        out,
                    );
                    pairs(
                        &|e| {
                            format!(
                                "v_dual_fmac_f32 v{}, v{}, v{}",
                                last + e,
                                last + 8 + e,
                                GROUPS[1]
                            )
                        },
                        out,
                    );
                }
                if above_minimum {
                    pairs(
                        &|e| format!("v_dual_mul_f32 v{0}, v{0}, v{scale}", last + e),
                        out,
                    );
                    for e in 0..8 {
                        out.line(&format!(
                            "v_fmac_f32_dpp v{}, v{}, v{} row_share:{e} row_mask:0xf bank_mask:0xf",
                            last + e,
                            self.counted(tt),
                            GROUPS[1]
                        ));
                    }
                    pairs(
                        &|e| format!("v_dual_fmac_f32 v{}, v{}, v{}", sum + e, last + e, x + e),
                        out,
                    );
                    continue;
                }
                pairs(
                    &|e| format!("v_dual_mul_f32 v{0}, v{1}, v{0}", last + e, x + e),
                    out,
                );
                pairs(
                    &|e| format!("v_dual_fmac_f32 v{}, v{}, v{scale}", sum + e, last + e),
                    out,
                );
            }
            if self.weights.passes_over() {
                out.label(&format!(".Lpast{block}x{rt}"));
            }
        }
    }

    /// Every block of the row, a few a turn, the weights of a turn ahead and the tokens one block.
    fn run(&mut self, out: &mut Source) {
        let tiles = self.tiles;
        let (bytes, stored) = self.weights.stored();
        let (chunk, turn) = self.weights.strides();
        let slots = turn / chunk;
        for tt in 0..tiles {
            for rt in 0..2 {
                for e in (0..8).step_by(2) {
                    let s = sums(rt, tt) + e;
                    out.line(&format!(
                        "v_dual_mov_b32 v{s}, 0 :: v_dual_mov_b32 v{}, 0",
                        s + 1
                    ));
                }
            }
        }
        // the loads in flight at a turn's start, in the order a turn leaves them
        for slot in 0..slots - 1 {
            self.issue_weights(out, slot);
        }
        self.issue_tokens(out, 0, 0);
        self.issue_weights(out, slots - 1);
        out.line(&format!("s_lshr_b32 s40, s15, {}", turn.ilog2()));
        out.comment("what is ahead of the last turn is the row's start again, read and not used");
        let advance = |out: &mut Source, registers: &[u32], bytes: usize, row: &str| {
            out.line(&format!("s_sub_u32 s42, {bytes}, {row}"));
            out.line("s_cmp_eq_u32 s40, 1");
            out.line(&format!("s_cselect_b32 s42, s42, {bytes}"));
            for register in registers {
                out.line(&format!("v_add_nc_u32 v{register}, s42, v{register}"));
            }
        };
        let own = self.weights.offsets();
        let weights = turn / stored * bytes;
        out.line(&format!("s_mul_i32 s43, s15, {STEP_BYTES}"));
        advance(out, own, weights, "s16");
        out.label(&format!(".Lturn{tiles}"));
        // vcc says whether the record has more than two token tiles, and scc whether it has more than one
        let more = |out: &mut Source| out.line("s_cmp_gt_u32 s49, 16");
        if self.weights.passes_over() {
            out.line("s_cmp_gt_u32 s49, 32");
            out.line("s_cselect_b32 vcc_lo, -1, 0");
            more(out);
        }
        for block in 0..turn {
            if block + 1 == turn {
                advance(out, &[AT_TOKENS, AT_SCALES], turn * STEP_BYTES, "s43");
                if self.weights.passes_over() {
                    more(out);
                }
            }
            self.issue_tokens(out, (block + 1) % 2, (block + 1) % turn);
            let slot = block / chunk;
            if block % chunk == 0 {
                self.queue.wait(out, &format!("w{slot}"));
            }
            self.queue.wait(out, &format!("x{}", block % 2));
            self.multiply(out, block, block % 2);
            if (block + 1) % chunk == 0 {
                self.issue_weights(out, slot);
            }
        }
        out.line("s_sub_u32 s40, s40, 1");
        advance(out, own, weights, "s16");
        out.line("s_cmp_eq_u32 s40, 0");
        out.line(&format!("s_cbranch_scc0 .Lturn{tiles}"));
    }
}

/// **A product.** Arguments: `0x00` weights, `0x08` token tiles, `0x10` output, `0x18` records, `0x20` the count of the
/// inner index, `0x24` `2^32` over it rounded up, `0x28` one where the inner index is the record and zero where it is
/// the group of rows, `0x2c` blocks a matrix row (a multiple of four, or of eight for a type of 256 columns), `0x30`
/// bytes a matrix row, `0x34` bytes from a token's row to the next one's (an activated product: bytes of a token tile of
/// its output), `0x38` the table of an indexed type ([`super::nano_int8_codes::NANO_INT8_TABLE_BYTES`]). A record of 32 bytes: the weights' distance, the
/// output's distance (both 64 bits), the first token tile, the live token rows, two zeros. A record without live rows
/// does nothing.
fn product(file: &str, shape: Shape) -> String {
    let Shape { weights, activated } = shape;
    let mut out = Source::new(
        file,
        &format!(
            "{} rows by Q8B32 token tiles on the integer matrix unit, {}.",
            weights.name(),
            if activated {
                "activated and stored as Q8B32 token tiles"
            } else {
                "stored as FP32 rows"
            }
        ),
    );
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx8 s[12:19], s[0:1], 0x20
s_mov_b32 s60, 0x4b400000
v_and_b32 v0, 31, v0
s_waitcnt lgkmcnt(0)
s_mul_hi_u32 s24, ttmp9, s13
s_cmp_eq_u32 s12, 1
s_cselect_b32 s24, ttmp9, s24
s_mul_i32 s25, s24, s12
s_sub_u32 s25, ttmp9, s25",
    );
    out.comment("s26 the record, s27 the group of rows");
    ops(
        &mut out,
        "s_cmp_eq_u32 s14, 0
s_cselect_b32 s26, s24, s25
s_cselect_b32 s27, s25, s24
s_lshl_b32 s28, s26, 5
s_add_u32 s10, s10, s28
s_addc_u32 s11, s11, 0
s_load_dwordx8 s[44:51], s[10:11], 0x0
s_mul_i32 s28, s27, s16
s_lshl_b32 s28, s28, 5
s_waitcnt lgkmcnt(0)
s_cmp_eq_u32 s49, 0
s_cbranch_scc1 .Ldone
s_add_u32 s4, s4, s44
s_addc_u32 s5, s5, s45
s_add_u32 s4, s4, s28
s_addc_u32 s5, s5, 0
s_lshl_b32 s29, s16, 4
s_add_u32 s28, s4, s29
s_addc_u32 s29, s5, 0
s_add_u32 s8, s8, s46
s_addc_u32 s9, s9, s47
s_mul_i32 s30, s15, 576
s_mul_hi_u32 s31, s48, s30
s_mul_i32 s41, s48, s30
s_add_u32 s32, s6, s41
s_addc_u32 s33, s7, s31",
    );
    for tt in 1..4 {
        let at = 32 + 2 * tt;
        if weights.loops().len() < 4 {
            out.line(&format!("s_cmp_gt_u32 s49, {}", 16 * tt));
            out.line("s_cselect_b32 s30, s30, 0");
        }
        out.line(&format!("s_add_u32 s{at}, s{}, s30", at - 2));
        out.line(&format!("s_addc_u32 s{}, s{}, 0", at + 1, at - 1));
    }
    if weights.indexed() {
        table(&mut out);
    }
    weights.constants(&mut out);
    out.comment("the lane's row of a row tile, its half's codes, its token and its half's scales");
    let half = if weights.indexed() { 2 } else { 8 };
    ops(
        &mut out,
        &format!(
            "v_and_b32 v5, 15, v0
v_lshrrev_b32 v6, 4, v0
v_mul_u32_u24 v{AT_SCALE}, s16, v5
v_mul_u32_u24 v7, {half}, v6
v_add_nc_u32 v{AT_CODES}, v{AT_SCALE}, v7
v_lshlrev_b32 v{AT_TOKENS}, 4, v{LANE}
v_lshlrev_b32 v{AT_SCALES}, 5, v6"
        ),
    );
    weights.places(&mut out);
    for e in 0..8 {
        out.line(&format!("v_mov_b32 v{}, {MAGIC_SGPR}", START + e));
    }
    for tiles in weights.loops().iter().rev().filter(|&&tiles| tiles < 4) {
        out.line(&format!("s_cmp_le_u32 s49, {}", 16 * tiles));
        out.line(&format!("s_cbranch_scc1 .Ltiles{tiles}"));
    }
    for &tiles in weights.loops() {
        out.label(&format!(".Ltiles{tiles}"));
        let mut walk = BlockWalk {
            weights,
            tiles,
            queue: LoadQueue::default(),
        };
        walk.run(&mut out);
        if Some(&tiles) != weights.loops().last() {
            out.line("s_branch .Lstore");
        }
    }
    out.label(".Lstore");
    out.comment("the last turn's loads land in registers the stores use");
    out.line("s_waitcnt vmcnt(0)");
    if weights.takes_lane() {
        out.line(&format!("v_mbcnt_lo_u32_b32 v{LANE}, -1, 0"));
    }
    if activated {
        store_tiles(&mut out);
    } else {
        store_rows(&mut out);
    }
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// The sums of the live tokens as FP32 rows.
fn store_rows(out: &mut Source) {
    ops(
        out,
        "s_lshl_b32 s28, s27, 7
s_add_u32 s8, s8, s28
s_addc_u32 s9, s9, 0
v_and_b32 v5, 15, v0
v_lshlrev_b32 v5, 2, v5
v_lshrrev_b32 v6, 4, v0
v_lshlrev_b32 v6, 3, v6
v_mul_u32_u24 v7, s17, v6
v_add_nc_u32 v5, v5, v7",
    );
    out.comment("v5 the lane's place in its token's row, v6 the token");
    for tt in 0..4 {
        for e in 0..8 {
            out.line("v_cmpx_gt_u32 s49, v6");
            for rt in 0..2 {
                out.line(&format!(
                    "global_store_dword v5, v{}, s[8:9] offset:{}",
                    sums(rt, tt) + e,
                    64 * rt
                ));
            }
            out.line("s_mov_b32 exec_lo, -1");
            if e == 7 {
                if tt == 3 {
                    return;
                }
                out.line(&format!("s_cmp_le_u32 s49, {}", 16 * (tt + 1)));
                out.line("s_cbranch_scc1 .Ldone");
                out.line("v_add_nc_u32 v6, 9, v6");
                out.line("s_mul_i32 s28, s17, 9");
                out.line("v_add_nc_u32 v5, s28, v5");
            } else {
                out.line("v_add_nc_u32 v6, 1, v6");
                out.line("v_add_nc_u32 v5, s17, v5");
            }
        }
    }
}

/// `(16 · tanh(max(s, 0) / 16))²` of the sixteen sums of one token tile, the operations of `nano_product`.
fn activate(out: &mut Source, tt: u32) {
    // free after the walk: the ring, the token sets and the dots
    let [power, square, series, above, below] = [96, 112, 128, 144, 160];
    let values: Vec<u32> = (0..2)
        .flat_map(|rt| (0..8).map(move |e| sums(rt, tt) + e))
        .collect();
    let pairs = |out: &mut Source, line: &dyn Fn(u32, u32) -> String| {
        for i in (0..16).step_by(2) {
            out.line(&format!(
                "{} :: {}",
                line(i, values[i as usize]),
                line(i + 1, values[i as usize + 1])
            ));
        }
    };
    for v in &values {
        out.line(&format!("v_maximum_f32 v{v}, v{v}, 0"));
    }
    pairs(out, &|_, v| {
        format!("v_dual_mul_f32 v{v}, 0x3d800000, v{v}")
    });
    pairs(out, &|i, v| {
        format!("v_dual_mul_f32 v{}, 0xc038aa3b, v{v}", power + i)
    });
    for i in 0..16 {
        out.line(&format!("v_exp_f32 v{0}, v{0}", power + i));
    }
    pairs(out, &|i, v| {
        format!("v_dual_mul_f32 v{}, v{v}, v{v}", square + i)
    });
    for i in 0..16 {
        out.line(&format!("v_mov_b32 v{}, 0x3cb327a4", series + i));
    }
    pairs(out, &|i, _| {
        format!("v_dual_sub_f32 v{}, 1.0, v{}", above + i, power + i)
    });
    pairs(out, &|i, _| {
        format!("v_dual_add_f32 v{}, 1.0, v{}", below + i, power + i)
    });
    for i in 0..16 {
        out.line(&format!("v_rcp_f32 v{0}, v{0}", below + i));
    }
    for constant in ["0xbd5d0dd1", "0x3e088889", "0xbeaaaaab"] {
        pairs(out, &|i, _| {
            format!(
                "v_dual_fmaak_f32 v{0}, v{0}, v{1}, {constant}",
                series + i,
                square + i
            )
        });
    }
    for i in 0..16 {
        out.line(&format!(
            "v_fma_f32 v{0}, v{0}, v{1}, 1.0",
            series + i,
            square + i
        ));
    }
    pairs(out, &|i, v| {
        format!("v_dual_mul_f32 v{0}, v{0}, v{v}", series + i)
    });
    pairs(out, &|i, _| {
        format!(
            "v_dual_mul_f32 v{}, v{}, v{}",
            above + i,
            above + i,
            below + i
        )
    });
    for (i, v) in values.iter().enumerate() {
        out.line(&format!("v_cmp_gt_f32 vcc_lo, 0x3e800000, v{v}"));
        out.line(&format!(
            "v_cndmask_b32 v{v}, v{}, v{}, vcc_lo",
            above + i as u32,
            series + i as u32
        ));
    }
    pairs(out, &|_, v| {
        format!("v_dual_mul_f32 v{v}, 0x41800000, v{v}")
    });
    pairs(out, &|_, v| format!("v_dual_mul_f32 v{v}, v{v}, v{v}"));
}

/// The activated sums as one block of the output's token tiles. The 32 rows of the wave are the block's columns.
fn store_tiles(out: &mut Source) {
    // v5 the byte of the lane's column behind its token's lane in the first row tile, v6 its token's scale
    ops(
        out,
        "s_mul_i32 s28, s27, 576
s_add_u32 s8, s8, s28
s_addc_u32 s9, s9, 0
v_mov_b32 v95, 0x42fe0000
v_mov_b32 v94, 0
v_and_b32 v7, 15, v0
v_lshrrev_b32 v10, 4, v0
v_lshrrev_b32 v8, 3, v7
v_and_b32 v9, 7, v0
v_lshlrev_b32 v5, 7, v10
v_lshl_add_u32 v6, v10, 3, v9
v_lshlrev_b32 v6, 2, v6
v_lshl_add_u32 v5, v8, 8, v5
v_add_nc_u32 v5, v5, v9",
    );
    for tt in 0..4 {
        activate(out, tt);
        out.comment(
            "each token's largest value, over both row tiles and the sixteen lanes of its half",
        );
        let largest = 16 * 6;
        for e in 0..8 {
            out.line(&format!(
                "v_maximum_f32 v{}, v{}, v{}",
                largest + e,
                sums(0, tt) + e,
                sums(1, tt) + e
            ));
        }
        for turn in [8, 4, 2, 1] {
            for e in 0..8 {
                out.line(&format!(
                    "v_maximum_f32_e64_dpp v{0}, v{0}, v{0} row_ror:{turn} row_mask:0xf bank_mask:0xf",
                    largest + e
                ));
            }
        }
        out.comment("lane 16 h + e of v88 takes token 8 h + e, and past the live tokens zero");
        for e in 0..8 {
            out.line(&format!("s_mov_b32 exec_lo, {:#x}", 0x0101_0101_u32 << e));
            out.line(&format!("v_mov_b32 v88, v{}", largest + e));
        }
        ops(
            out,
            &format!(
                "s_mov_b32 exec_lo, -1
v_lshl_add_u32 v89, v10, 3, v9
v_add_nc_u32 v89, {}, v89
v_cmp_gt_u32 vcc_lo, s49, v89
v_cndmask_b32 v88, 0, v88, vcc_lo",
                16 * tt
            ),
        );
        divide_f32(out, 90, 88, 95, [104, 105, 106, 107, 108]);
        divide_f32(out, 91, 95, 88, [104, 105, 106, 107, 108]);
        ops(
            out,
            "v_cmp_class_f32 s21, v88, 0x203
v_cmp_gt_f32 s22, 0x0d800000, v88
s_or_b32 vcc_lo, s21, s22
v_cndmask_b32_e64 v90, v90, 0, s22
v_cndmask_b32_e64 v90, v90, 0x7fc00000, s21
v_cndmask_b32 v91, v91, v94, vcc_lo
s_mov_b32 exec_lo, 0x00ff00ff
global_store_dword v6, v90, s[8:9]
s_mov_b32 exec_lo, -1",
        );
        for e in 0..8 {
            let lanes = format!("dpp8:[{}]", vec![e.to_string(); 8].join(","));
            for rt in 0..2 {
                let v = sums(rt, tt) + e;
                out.line(&format!("v_mul_f32_dpp v{v}, v91, v{v} {lanes}"));
            }
            for rt in 0..2 {
                let v = sums(rt, tt) + e;
                out.line(&format!("v_add_f32 v{v}, s60, v{v}"));
                out.line(&format!(
                    "global_store_byte v5, v{v}, s[8:9] offset:{}",
                    64 + 16 * e + 8 * rt
                ));
            }
        }
        if tt < 3 {
            out.line(&format!("s_cmp_le_u32 s49, {}", 16 * (tt + 1)));
            out.line("s_cbranch_scc1 .Ldone");
            out.line("s_add_u32 s8, s8, s17");
            out.line("s_addc_u32 s9, s9, 0");
        }
    }
}

/// The products by their names: what they read, and whether they activate their sums and store them as codes.
const PRODUCTS: [(&str, NanoStored, bool); 20] = [
    ("nano-int8-q8", NanoStored::Q8, false),
    ("nano-int8-q8-up", NanoStored::Q8, true),
    ("nano-int8-mxfp4", NanoStored::Mxfp4, false),
    ("nano-int8-mxfp4-up", NanoStored::Mxfp4, true),
    ("nano-int8-q6k", NanoStored::Q6K, false),
    ("nano-int8-q6k-up", NanoStored::Q6K, true),
    ("nano-int8-q5k", NanoStored::Q5K, false),
    ("nano-int8-q5k-up", NanoStored::Q5K, true),
    ("nano-int8-q4k", NanoStored::Q4K, false),
    ("nano-int8-q4k-up", NanoStored::Q4K, true),
    ("nano-int8-iq4xs", NanoStored::Iq4Xs, false),
    ("nano-int8-iq4xs-up", NanoStored::Iq4Xs, true),
    ("nano-int8-iq3s", NanoStored::Iq3S, false),
    ("nano-int8-iq3xxs", NanoStored::Iq3Xxs, false),
    ("nano-int8-iq2s", NanoStored::Iq2S, false),
    ("nano-int8-iq2xs", NanoStored::Iq2Xs, false),
    ("nano-int8-iq2xs-up", NanoStored::Iq2Xs, true),
    ("nano-int8-iq2xxs", NanoStored::Iq2Xxs, false),
    ("nano-int8-iq2xxs-up", NanoStored::Iq2Xxs, true),
    ("nano-int8-iq1s", NanoStored::Iq1S, false),
];

/// The source of the product of that name, and its file.
pub fn source(name: &str) -> Option<(String, &'static str)> {
    let (name, weights, activated) = PRODUCTS.into_iter().find(|(of, ..)| *of == name)?;
    let file = format!("{}_gfx1201_v1.s", name.replace('-', "_"));
    let source = product(&file, Shape { weights, activated });
    Some((source, Box::leak(file.into_boxed_str())))
}
