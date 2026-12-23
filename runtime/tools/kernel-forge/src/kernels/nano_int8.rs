// =============================================================================
// File: nano_int8.rs
// Description: NemoChonk Nano's prompt products on gfx1201's integer matrix unit: the quantizer of FP32 rows to blocks of 32 signed codes, and the products of Q8_0 and MXFP4 rows by those codes, thirty-two matrix rows and up to sixty-four token rows a wave, either stored as FP32 rows or activated and quantized again in the wave for the product behind them.
// Example: kernel-forge nano-int8-q8 backends/amd/asm/nano_int8_q8_gfx1201_v1.s
// =============================================================================

//! **The definition.** A row of activations is `Q8B32` (`tenta_w4a8::quantize_row`): a block of 32 values has the scale
//! `d = m / 127` and the codes `rne(x · (127 / m))`, `m = max |x|`. A product of a matrix row and a token row starts at
//! `+0.0` and takes the blocks in ascending order: `acc = fma(f32(I) · d, w, acc)`, where `I` is the exact integer dot
//! of the block's codes and `w` the scale of the row's block (for MXFP4 half its E8M0 scale, whose codes are doubled to
//! integers). No value reads another row or token, so the bits of a result do not depend on the tile, the block or the
//! wave it was computed in.
//!
//! **The layout.** Token rows lie in tiles of sixteen. A tile holds a step of [`STEP_BYTES`] a block: sixteen FP32
//! scales, then sixteen bytes for each of the 32 lanes. Lane `16 h + t` holds token `t`; its first eight bytes enter
//! the first matrix step and its last eight the second. An integer sum takes its columns in any order, so the order is
//! the matrix's: [`Order::Halves`] (`Q8_0`) gives lane half `h` the columns `16 h ..`, and [`Order::Nibbles`] (MXFP4,
//! whose byte `j` holds the columns `j` and `16 + j`) the columns `8 h .. 8 h + 8` and `16 + 8 h .. 24 + 8 h`.
//!
//! **The integer is read as a float by its accumulator's start.** The first matrix step starts from the bits of
//! `1.5 · 2^23`, so after both steps the accumulator holds the float `1.5 · 2^23 + I` (`|I| <= 32 · 128 · 127`), and one
//! subtraction leaves `f32(I)`.

use super::nano_product::ops;
use super::sampling::divide_f32;
use crate::asm::{LoadQueue, Source};

/// Bytes of one block of a token tile: sixteen scales and 32 lanes of sixteen codes.
pub const STEP_BYTES: usize = 64 + 512;
/// Blocks one wave of the quantizer answers.
pub const QUANTIZE_BLOCKS: usize = 8;

/// The scalar that holds the bits of `1.5 · 2^23`.
const MAGIC_SGPR: &str = "s60";

/// The columns a lane of a token tile holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    Halves,
    Nibbles,
}

/// What a product reads and what it leaves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    /// The order of the matrix's blocks: `Q8_0` or MXFP4.
    pub weights: Order,
    /// `None` stores FP32 rows. `Some(order)` stores the activation of every sum as a token tile in that order.
    pub activated: Option<Order>,
}

impl Shape {
    const fn block_bytes(self) -> usize {
        match self.weights {
            Order::Halves => 34,
            Order::Nibbles => 17,
        }
    }
}

/// **The quantizer.** Arguments: `0x00` FP32 rows, `0x08` token tiles, `0x10` a list of source rows or zero, `0x18`
/// blocks a row, `0x1c` slots, `0x20` groups of [`QUANTIZE_BLOCKS`] a row, `0x24` `2^32` over them rounded up, `0x28`
/// one for [`Order::Nibbles`], `0x2c` bytes from one source row to the next. Slot `i` is source row `list[i]`, or `i`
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
v_mul_lo_u32 v2, v2, s15
s_lshl_b32 s18, s17, 10
v_add_nc_u32 v2, s18, v2
s_cmp_eq_u32 s14, 0
s_cselect_b32 s18, 6, 5
s_cselect_b32 s19, 32, 64
v_lshl_add_u32 v4, v3, s18, v2
v_add_nc_u32 v5, s19, v4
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
const LANE: u32 = 0;
/// Offsets of the lane's weight codes and scale, and of its token codes and scales.
const AT_CODES: u32 = 1;
const AT_SCALE: u32 = 2;
const AT_TOKENS: u32 = 3;
const AT_SCALES: u32 = 4;
const START: u32 = 8;
const SUMS: u32 = 16;
const DOTS: u32 = 80;
const RING: u32 = 96;
/// Blocks of weights and of tokens in flight.
const WEIGHTS_AHEAD: usize = 4;
const TOKENS: u32 = 136;
/// Decoded codes of the two row tiles (MXFP4), behind the ring its smaller blocks leave.
const DECODED: u32 = 120;

/// The first register of the sums of row tile `rt` and token tile `tt`.
const fn sums(rt: u32, tt: u32) -> u32 {
    SUMS + 8 * (rt * 4 + tt)
}

struct Walk {
    shape: Shape,
    tiles: u32,
    queue: LoadQueue,
}

impl Walk {
    /// Registers one row tile's block takes in the ring: its codes, then its scale.
    fn weight_words(&self) -> u32 {
        match self.shape.weights {
            Order::Halves => 5,
            Order::Nibbles => 3,
        }
    }
    fn weights(&self, slot: usize, rt: u32) -> u32 {
        RING + (slot as u32 * 2 + rt) * self.weight_words()
    }
    /// A token tile's scales, then its codes.
    fn tokens(&self, set: usize, tt: u32) -> u32 {
        TOKENS + (set as u32 * 4 + tt) * 12
    }

    fn issue_weights(&mut self, out: &mut Source, slot: usize, block: usize) {
        let at = block * self.shape.block_bytes();
        for rt in 0..2 {
            let w = self.weights(slot, rt);
            let base = 4 + 24 * rt;
            let base = format!("s[{base}:{}]", base + 1);
            match self.shape.weights {
                Order::Halves => {
                    out.line(&format!(
                        "global_load_dwordx4 v[{w}:{}], v{AT_CODES}, {base} offset:{}",
                        w + 3,
                        at + 2
                    ));
                    out.line(&format!(
                        "global_load_u16 v{}, v{AT_SCALE}, {base} offset:{at}",
                        w + 4
                    ));
                }
                Order::Nibbles => {
                    out.line(&format!(
                        "global_load_dwordx2 v[{w}:{}], v{AT_CODES}, {base} offset:{}",
                        w + 1,
                        at + 1
                    ));
                    out.line(&format!(
                        "global_load_u8 v{}, v{AT_SCALE}, {base} offset:{at}",
                        w + 2
                    ));
                }
            }
        }
        self.queue.issue(&format!("w{slot}"), 4);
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

    /// The four dwords of codes the matrix unit reads for one row tile, and its scale in `scale`.
    fn decode(&self, out: &mut Source, slot: usize, rt: u32) -> (u32, u32) {
        let w = self.weights(slot, rt);
        match self.shape.weights {
            Order::Halves => {
                out.line(&format!("v_cvt_f32_f16 v{0}, v{0}.l", w + 4));
                (w, w + 4)
            }
            Order::Nibbles => {
                let d = DECODED + 6 * rt;
                out.line(&format!("v_subrev_nc_u32 v{0}, 128, v{0}", w + 2));
                for half in 0..2 {
                    out.line(&format!("v_and_b32 v{}, s61, v{}", d + half, w + half));
                    out.line(&format!("v_lshrrev_b32 v{0}, 4, v{0}", w + half));
                    out.line(&format!("v_and_b32 v{}, s61, v{}", d + 2 + half, w + half));
                }
                out.line(&format!("v_ldexp_f32 v{0}, 1.0, v{0}", w + 2));
                for dword in 0..4 {
                    let (n, t) = (d + dword, d + 4);
                    out.line(&format!("v_perm_b32 v{t}, s63, s64, v{n}"));
                    out.line(&format!("v_xor_b32 v{n}, s62, v{n}"));
                    out.line(&format!("v_perm_b32 v{n}, s65, s66, v{n}"));
                    out.line(&format!("v_xor_b32 v{n}, v{n}, v{t}"));
                }
                (d, w + 2)
            }
        }
    }

    fn multiply(&self, out: &mut Source, slot: usize, set: usize) {
        for rt in 0..2 {
            let (codes, scale) = self.decode(out, slot, rt);
            for tt in 0..self.tiles {
                let dots = DOTS + 8 * (tt % 2);
                let x = self.tokens(set, tt);
                let d = format!("v[{dots}:{}]", dots + 7);
                for (step, start) in [(0, START), (2, dots)] {
                    out.line(&format!(
                        "v_wmma_i32_16x16x16_iu8 {d}, v[{}:{}], v[{}:{}], v[{start}:{}] neg_lo:[1,1,0]",
                        x + 8 + step,
                        x + 9 + step,
                        codes + step,
                        codes + 1 + step,
                        start + 7
                    ));
                }
                let pairs = |line: &dyn Fn(u32) -> String, out: &mut Source| {
                    for e in (0..8).step_by(2) {
                        out.line(&format!("{} :: {}", line(e), line(e + 1)));
                    }
                };
                pairs(
                    &|e| format!("v_dual_subrev_f32 v{0}, {MAGIC_SGPR}, v{0}", dots + e),
                    out,
                );
                pairs(
                    &|e| format!("v_dual_mul_f32 v{0}, v{1}, v{0}", dots + e, x + e),
                    out,
                );
                let sum = sums(rt, tt);
                pairs(
                    &|e| format!("v_dual_fmac_f32 v{}, v{}, v{scale}", sum + e, dots + e),
                    out,
                );
            }
        }
    }

    /// Every block of the row, four a turn, weights four blocks ahead and tokens one.
    fn run(&mut self, out: &mut Source) {
        let tiles = self.tiles;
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
        for slot in 0..3 {
            self.issue_weights(out, slot, slot);
        }
        self.issue_tokens(out, 0, 0);
        self.issue_weights(out, 3, 3);
        let weights = WEIGHTS_AHEAD * self.shape.block_bytes();
        let tokens = WEIGHTS_AHEAD * STEP_BYTES;
        out.line("s_lshr_b32 s40, s15, 2");
        out.comment("what is ahead of the last turn is the row's start again, read and not used");
        let advance = |out: &mut Source, registers: [u32; 2], bytes: usize| {
            out.line(&format!("s_sub_u32 s42, {bytes}, s43"));
            out.line("s_cmp_eq_u32 s40, 1");
            out.line(&format!("s_cselect_b32 s42, s42, {bytes}"));
            for register in registers {
                out.line(&format!("v_add_nc_u32 v{register}, s42, v{register}"));
            }
        };
        out.line(&format!("s_mul_i32 s43, s15, {}", self.shape.block_bytes()));
        advance(out, [AT_CODES, AT_SCALE], weights);
        out.label(&format!(".Lturn{tiles}"));
        for block in 0..WEIGHTS_AHEAD {
            if block + 1 == WEIGHTS_AHEAD {
                out.line(&format!("s_mul_i32 s43, s15, {STEP_BYTES}"));
                advance(out, [AT_TOKENS, AT_SCALES], tokens);
            }
            self.issue_tokens(out, (block + 1) % 2, (block + 1) % WEIGHTS_AHEAD);
            self.queue.wait(out, &format!("w{block}"));
            self.queue.wait(out, &format!("x{}", block % 2));
            self.multiply(out, block, block % 2);
            self.issue_weights(out, block, block);
        }
        out.line("s_sub_u32 s40, s40, 1");
        out.line(&format!("s_mul_i32 s43, s15, {}", self.shape.block_bytes()));
        advance(out, [AT_CODES, AT_SCALE], weights);
        out.line("s_cmp_eq_u32 s40, 0");
        out.line(&format!("s_cbranch_scc0 .Lturn{tiles}"));
    }
}

/// **A product.** Arguments: `0x00` weights, `0x08` token tiles, `0x10` output, `0x18` records, `0x20` the count of the
/// inner index, `0x24` `2^32` over it rounded up, `0x28` one where the inner index is the record and zero where it is
/// the group of rows, `0x2c` blocks a matrix row (a multiple of four), `0x30` bytes a matrix row, `0x34` bytes from a
/// token's row to the next one's (an activated product: bytes of a token tile of its output). A record of 32 bytes: the
/// weights' distance, the output's distance (both 64 bits), the first token tile, the live token rows, two zeros. A
/// record without live rows does nothing.
fn product(file: &str, shape: Shape) -> String {
    let mut out = Source::new(
        file,
        match (shape.weights, shape.activated) {
            (Order::Halves, None) => {
                "Q8_0 rows by Q8B32 token tiles on the integer matrix unit, stored as FP32 rows."
            }
            (Order::Halves, Some(_)) => {
                "Q8_0 rows by Q8B32 token tiles on the integer matrix unit, activated and stored as Q8B32 token tiles."
            }
            (Order::Nibbles, None) => {
                "MXFP4 rows by Q8B32 token tiles on the integer matrix unit, stored as FP32 rows."
            }
            (Order::Nibbles, Some(_)) => {
                "MXFP4 rows by Q8B32 token tiles on the integer matrix unit, activated and stored as Q8B32 token tiles."
            }
        },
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
        out.line(&format!("s_add_u32 s{at}, s{}, s30", at - 2));
        out.line(&format!("s_addc_u32 s{}, s{}, 0", at + 1, at - 1));
    }
    if shape.weights == Order::Nibbles {
        // doubled codes of the nibbles 0..7 and 8..15, each xored with what the other permute adds
        ops(
            &mut out,
            "s_mov_b32 s61, 0x0f0f0f0f
s_mov_b32 s62, 0x08080808
s_mov_b32 s64, 0x030201ff
s_mov_b32 s63, 0xf3f7f904
s_mov_b32 s66, 0x0201ff00
s_mov_b32 s65, 0x0b0705fc",
        );
    }
    let half = match shape.weights {
        Order::Halves => 16,
        Order::Nibbles => 8,
    };
    out.comment("the lane's row of a row tile, its half's codes, its token and its half's scales");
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
    for e in 0..8 {
        out.line(&format!("v_mov_b32 v{}, {MAGIC_SGPR}", START + e));
    }
    for tiles in 1..4 {
        out.line(&format!("s_cmp_le_u32 s49, {}", 16 * tiles));
        out.line(&format!("s_cbranch_scc1 .Ltiles{tiles}"));
    }
    for tiles in (1..=4).rev() {
        out.label(&format!(".Ltiles{tiles}"));
        let mut walk = Walk {
            shape,
            tiles,
            queue: LoadQueue::default(),
        };
        walk.run(&mut out);
        if tiles > 1 {
            out.line("s_branch .Lstore");
        }
    }
    out.label(".Lstore");
    out.comment("the last turn's loads land in registers the stores use");
    out.line("s_waitcnt vmcnt(0)");
    match shape.activated {
        None => store_rows(&mut out),
        Some(order) => store_tiles(&mut out, order),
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
fn store_tiles(out: &mut Source, order: Order) {
    // v5 the byte of the lane's column behind its token's lane in the first row tile, v6 its token's scale
    let (half, column) = match order {
        Order::Halves => ("0", "v7"),
        Order::Nibbles => ("v8", "v9"),
    };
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
v_lshlrev_b32 v6, 2, v6",
    );
    // the halves of a tile lie 256 bytes apart
    if order == Order::Nibbles {
        out.line(&format!("v_lshl_add_u32 v5, {half}, 8, v5"));
    }
    out.line(&format!("v_add_nc_u32 v5, v5, {column}"));
    let second = match order {
        Order::Halves => 256,
        Order::Nibbles => 8,
    };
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
                    64 + 16 * e + second * rt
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

/// The `Q8_0` product that stores FP32 rows.
pub fn q8() -> String {
    let weights = Order::Halves;
    let shape = Shape {
        weights,
        activated: None,
    };
    product("nano_int8_q8_gfx1201_v1.s", shape)
}

/// The `Q8_0` product that activates its sums and stores them as codes.
pub fn q8_up() -> String {
    let weights = Order::Halves;
    let shape = Shape {
        weights,
        activated: Some(weights),
    };
    product("nano_int8_q8_up_gfx1201_v1.s", shape)
}

/// The MXFP4 product that stores FP32 rows.
pub fn mxfp4() -> String {
    let weights = Order::Nibbles;
    let shape = Shape {
        weights,
        activated: None,
    };
    product("nano_int8_mxfp4_gfx1201_v1.s", shape)
}

/// The MXFP4 product that activates its sums and stores them as codes.
pub fn mxfp4_up() -> String {
    let weights = Order::Nibbles;
    let shape = Shape {
        weights,
        activated: Some(weights),
    };
    product("nano_int8_mxfp4_up_gfx1201_v1.s", shape)
}
