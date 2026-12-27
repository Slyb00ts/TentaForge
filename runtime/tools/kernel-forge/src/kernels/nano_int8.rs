// =============================================================================
// File: nano_int8.rs
// Description: NemoChonk Nano's prompt products on gfx1201's integer matrix unit: the quantizer of FP32 rows to blocks of 32 signed codes, and the products of the rows of twelve stored types by those codes, thirty-two matrix rows and up to sixty-four token rows a wave, either stored as FP32 rows or activated and quantized again in the wave for the product behind them.
// Example: kernel-forge nano-int8-q8 backends/amd/asm/nano_int8_q8_gfx1201_v1.s
// =============================================================================

//! **The definition.** Of a row of activations 128 columns have the scale `d = m / 127` and the codes `rne(x · (127 / m))`,
//! `m = max |x|`, and each of their four blocks of 32 columns is stored with it. A product of a matrix row and a token row
//! starts at `+0.0` and takes the blocks in ascending order: `acc = fma(f32(I) · d, w, acc)`, where `I` is an exact integer
//! and `w` the FP32 scale that goes with it. `Q8_0` and MXFP4 have orders of
//! their own ([`super::nano_staged`]), of which this one keeps the codes of two bytes. No value reads
//! another row or token, so the bits of a result do not depend on the tile, the block or the wave it was computed in. By
//! stored type:
//!
//! | type | `I` | `w` |
//! |---|---|---|
//! | `Q8_0`, codes of two bytes | the dot of the codes | the block's scale |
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

use super::nano_int8_codes::{NANO_INT8_TABLE_BYTES, NanoStored, table};
use super::nano_live::{COUNTS, NANO_LIVE_LIST};
use super::nano_product::ops;
use super::nano_staged;
use super::sampling::divide_f32;
use crate::asm::{LoadQueue, Source};

/// Bytes of one block of a token tile: sixteen scales and 32 lanes of sixteen codes.
pub const STEP_BYTES: usize = 64 + 512;
/// The same with two bytes a code: the scales, the lanes of the upper bytes, then those of the lower ones.
pub const WIDE_STEP_BYTES: usize = STEP_BYTES + 512;
/// Blocks one wave of the quantizer answers.
pub const QUANTIZE_BLOCKS: usize = 8;

/// The scalar that holds the bits of `1.5 · 2^23`.
const MAGIC_SGPR: &str = "s60";
/// Of a wide product: what an upper byte counts, and the bits of `1.5 · 2^23 + 128`.
const UPPER_SGPR: &str = "s58";
const ROUND_SGPR: &str = "s59";

/// What a product reads and what it leaves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shape {
    pub weights: NanoStored,
    /// Whether it stores the activation of every sum as token tiles, or the sums as FP32 rows.
    pub activated: bool,
    /// Whether a code of a token has two bytes.
    pub wide: bool,
}

/// Bytes of a block of a token tile.
const fn step_bytes(wide: bool) -> usize {
    if wide { WIDE_STEP_BYTES } else { STEP_BYTES }
}

/// The bits of the largest code as a float: 127, or `127 · 257`.
const fn largest_code(wide: bool) -> &'static str {
    if wide { "0x46fefe00" } else { "0x42fe0000" }
}

/// **The quantizer.** Arguments: `0x00` FP32 rows, `0x08` token tiles, `0x10` a list of source rows or zero, `0x18`
/// blocks a row, `0x1c` slots, `0x20` groups of [`QUANTIZE_BLOCKS`] a row, `0x24` `2^32` over them rounded up, `0x28`
/// bytes from one source row to the next. Slot `i` is source row `list[i]`, or `i`
/// without a list. A slot past the last one, and one that names row `2^32 - 1`, holds zeros. A tile whose slots name row
/// `2^32 - 2` is not written: a list may be shorter than the packet that was made for it.
pub fn quantize(wide: bool) -> String {
    let (file, codes) = if wide {
        ("nano_int16_quantize_gfx1201_v1.s", "Q16B32")
    } else {
        ("nano_int8_quantize_gfx1201_v1.s", "Q8B32")
    };
    let mut out = Source::new(
        file,
        &format!("{codes} token tiles of sixteen rows from FP32 rows, eight blocks a wave."),
    );
    // a wide code is rounded 128 higher: its second byte is then the upper one, and its first the lower one plus 128
    let round = if wide { "0x4b400080" } else { "0x4b400000" };
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20",
    );
    out.line(&format!("s_mov_b32 s60, {round}"));
    ops(
        &mut out,
        "s_mov_b32 s76, 0x76543210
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
    let step = step_bytes(wide);
    ops(
        &mut out,
        &format!(
            "v_cndmask_b32_e64 v2, 0, v2, s20
v_mul_lo_u32 v2, v2, s14
s_lshl_b32 s18, s17, 10
v_add_nc_u32 v2, s18, v2
v_lshl_add_u32 v4, v3, 5, v2
v_add_nc_u32 v5, 64, v4
s_mul_i32 s18, s16, s10
s_lshl_b32 s19, s17, 3
s_add_u32 s18, s18, s19
s_mul_hi_u32 s19, s18, {step}
s_mul_i32 s18, s18, {step}
s_add_u32 s6, s6, s18
s_addc_u32 s7, s7, s19
v_lshlrev_b32 v6, 4, v0
v_lshlrev_b32 v7, 2, v0
v_mov_b32 v60, {}
v_mov_b32 v61, 0",
            largest_code(wide)
        ),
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
    // the blocks that have one scale
    let span = if wide {
        1
    } else {
        nano_staged::SCALE_COLUMNS / 32
    };
    for block in 0..QUANTIZE_BLOCKS {
        let x = 64 + 16 * block;
        if block % span == 0 {
            let left = 4 * (QUANTIZE_BLOCKS - block - span);
            out.line(&format!("s_waitcnt vmcnt({left})"));
            out.line(&format!(
                "v_maximum3_f32 v8, |v{x}|, |v{}|, |v{}|",
                x + 1,
                x + 2
            ));
            for pair in 0..8 * span - 2 {
                out.line(&format!(
                    "v_maximum3_f32 v8, v8, |v{}|, |v{}|",
                    x + 3 + 2 * pair,
                    x + 4 + 2 * pair
                ));
            }
            out.line(&format!("v_maximum_f32 v8, v8, |v{}|", x + 16 * span - 1));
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
        }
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
            if !wide {
                break;
            }
            let (q, upper) = (x + 4 * quad, 24 + quad);
            out.line(&format!("v_perm_b32 v28, v{}, v{q}, 0x0c0c0501", q + 1));
            out.line(&format!(
                "v_perm_b32 v29, v{}, v{}, 0x05010c0c",
                q + 3,
                q + 2
            ));
            out.line(&format!("v_or_b32 v{upper}, v28, v29"));
            out.line(&format!("v_cndmask_b32 v{upper}, v{upper}, v61, vcc_lo"));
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
            if wide {
                out.line(&format!("v_xor_b32 v{0}, 0x80808080, v{0}", 20 + quad));
            }
            out.line(&format!("v_cndmask_b32 v{0}, v{0}, v61, vcc_lo", 20 + quad));
        }
        let at = step * block;
        if wide {
            out.line(&format!(
                "global_store_dwordx4 v6, v[24:27], s[6:7] offset:{}",
                at + 64
            ));
        }
        out.line(&format!(
            "global_store_dwordx4 v6, v[20:23], s[6:7] offset:{}",
            at + step - 512
        ));
        out.line("s_mov_b32 exec_lo, 0xffff");
        out.line(&format!("global_store_dword v7, v10, s[6:7] offset:{at}"));
        out.line("s_mov_b32 exec_lo, -1");
    }
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// **A row's columns as the `Q16B32` codes of its place in a token tile, in the program that made them**, bit for bit what
/// [`quantize`] makes of the row. A wave has whole blocks of 32 columns, each lane 2, 4 or 8 that lie together, in the
/// order of the lanes.
#[derive(Clone, Copy)]
pub(super) struct CodedColumns {
    /// The first of a lane's values. They are used up.
    pub values: u32,
    /// The values of a lane.
    pub count: u32,
    /// Fourteen registers. The last two hold the places of a lane's codes and of its block's scale.
    pub scratch: u32,
    /// Two scalars.
    pub scalars: [u32; 2],
}

impl CodedColumns {
    const SCALE: u32 = 0;
    const UPPER: u32 = 8;
    const LOWER: u32 = 10;
    const PLACE: u32 = 12;

    /// The lane's places behind the address of its wave's first block in the tile of its row. `v[first]` is the lane's first
    /// column behind that block, `s[row]` the row.
    pub(super) fn placed(&self, out: &mut Source, first: u32, row: &str) {
        let (codes, scale) = (self.scratch + Self::PLACE, self.scratch + Self::PLACE + 1);
        let (at, [token, bytes]) = (self.scratch, self.scalars);
        ops(
            out,
            &format!(
                "s_and_b32 s{token}, {row}, 15
v_lshrrev_b32 v{at}, 5, v{first}
v_mul_u32_u24 v{scale}, {WIDE_STEP_BYTES}, v{at}
v_and_b32 v{at}, 7, v{first}
v_add_nc_u32 v{codes}, v{scale}, v{at}
v_bfe_u32 v{at}, v{first}, 4, 1
v_lshl_add_u32 v{codes}, v{at}, 3, v{codes}
v_bfe_u32 v{at}, v{first}, 3, 1
v_lshl_add_u32 v{codes}, v{at}, 8, v{codes}
s_lshl_b32 s{bytes}, s{token}, 4
v_add_nc_u32 v{codes}, s{bytes}, v{codes}
s_lshl_b32 s{bytes}, s{token}, 2
v_add_nc_u32 v{scale}, s{bytes}, v{scale}"
            ),
        );
    }

    /// Moves the places on by so many blocks.
    pub(super) fn moved(&self, out: &mut Source, blocks: usize) {
        for place in [Self::PLACE, Self::PLACE + 1].map(|at| self.scratch + at) {
            let bytes = blocks * WIDE_STEP_BYTES;
            out.line(&format!("v_add_nc_u32 v{place}, {bytes}, v{place}"));
        }
    }

    /// Makes the codes.
    pub(super) fn code(&self, out: &mut Source) {
        let x = self.values;
        let at = |i: u32| self.scratch + i;
        let (scale, back, largest, most) = (at(Self::SCALE), at(1), at(2), at(3));
        let division = [4, 5, 6, 7, 8].map(at);
        let [unfit, small] = self.scalars;
        out.line(&format!("v_maximum_f32 v{largest}, |v{x}|, |v{}|", x + 1));
        for i in (2..self.count).step_by(2) {
            out.line(&format!(
                "v_maximum3_f32 v{largest}, v{largest}, |v{}|, |v{}|",
                x + i,
                x + i + 1
            ));
        }
        let mut step = INT16_LANES / self.count;
        while step > 1 {
            step /= 2;
            out.line(&format!(
                "v_maximum_f32_e64_dpp v{largest}, v{largest}, v{largest} row_xmask:{step} row_mask:0xf bank_mask:0xf"
            ));
        }
        out.line(&format!("v_mov_b32 v{most}, {}", largest_code(true)));
        divide_f32(out, scale, largest, most, division);
        divide_f32(out, back, most, largest, division);
        ops(
            out,
            &format!(
                "v_cmp_class_f32 s{unfit}, v{largest}, 0x203
v_cmp_gt_f32 s{small}, 0x0d800000, v{largest}
s_or_b32 vcc_lo, s{unfit}, s{small}
v_cndmask_b32_e64 v{scale}, v{scale}, 0, s{small}
v_cndmask_b32_e64 v{scale}, v{scale}, 0x7fc00000, s{unfit}"
            ),
        );
        for v in x..x + self.count {
            out.line(&format!("v_mul_f32 v{v}, v{v}, v{back}"));
        }
        // rounded 128 higher, as the quantizer does
        for v in x..x + self.count {
            out.line(&format!("v_add_f32 v{v}, 0x4b400080, v{v}"));
        }
        for word in 0..self.count.div_ceil(4) {
            let v = x + 4 * word;
            for (to, low, high) in [
                (Self::UPPER, "0x0c0c0501", "0x05010c0c"),
                (Self::LOWER, "0x0c0c0400", "0x04000c0c"),
            ] {
                let to = at(to + word);
                out.line(&format!("v_perm_b32 v{to}, v{}, v{v}, {low}", v + 1));
                if self.count > 2 {
                    let half = at(4);
                    out.line(&format!(
                        "v_perm_b32 v{half}, v{}, v{}, {high}",
                        v + 3,
                        v + 2
                    ));
                    out.line(&format!("v_or_b32 v{to}, v{to}, v{half}"));
                }
            }
            let lower = at(Self::LOWER + word);
            out.line(&format!("v_xor_b32 v{lower}, 0x80808080, v{lower}"));
        }
        out.line(&format!("v_mov_b32 v{most}, 0"));
        for word in 0..self.count.div_ceil(4) {
            for to in [Self::UPPER, Self::LOWER].map(|to| at(to + word)) {
                out.line(&format!("v_cndmask_b32 v{to}, v{to}, v{most}, vcc_lo"));
            }
        }
    }

    /// Stores them behind `s[base]`, the wave's first block in the tile of the row.
    pub(super) fn stored(&self, out: &mut Source, base: u32) {
        let at = |i: u32| self.scratch + i;
        let base = format!("s[{base}:{}]", base + 1);
        for (run, first) in [Self::UPPER, Self::LOWER].map(at).into_iter().enumerate() {
            let (store, of) = match self.count {
                2 => ("short", format!("v{first}")),
                4 => ("dword", format!("v{first}")),
                _ => ("dwordx2", format!("v[{first}:{}]", first + 1)),
            };
            out.line(&format!(
                "global_store_{store} v{}, {of}, {base} offset:{}",
                at(Self::PLACE),
                64 + 512 * run
            ));
        }
        let first = match self.count {
            2 => "0x00010001",
            4 => "0x01010101",
            _ => "0x11111111",
        };
        out.line(&format!("s_mov_b32 exec_lo, {first}"));
        out.line(&format!(
            "global_store_dword v{}, v{}, {base}",
            at(Self::PLACE + 1),
            at(Self::SCALE)
        ));
        out.line("s_mov_b32 exec_lo, -1");
    }
}

/// Columns under one scale, which are its lanes where a lane has one.
const INT16_LANES: u32 = 32;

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
/// Sixteen registers of sums that a wide product, which takes half the token tiles, has none in.
const SPARE: u32 = 32;
pub(super) const RING: u32 = 96;

/// The first register of the sums of row tile `rt` and token tile `tt`.
pub(super) const fn sums(rt: u32, tt: u32) -> u32 {
    SUMS + 8 * (rt * 4 + tt)
}

/// The blocks a turn of the lone loop takes: a token row has a whole number of turns there.
const LONE_BLOCKS: usize = 8;
/// The codes of the token row's blocks at hand, the upper bytes first, and their scales; those of the next turn.
const LONE_TOKENS: u32 = 176;
const LONE_SCALES: u32 = LONE_TOKENS + 8;
const LONE_NEXT: u32 = LONE_TOKENS + 9;
/// Of each row tile, the dots of the upper and of the lower bytes, each of a block's two groups. An instruction for both
/// row tiles writes an even register of the one and an odd one of the other.
const LONE_DOTS: [[[u32; 2]; 2]; 2] = [
    [[DOTS, DOTS + 8], [SPARE, SPARE + 8]],
    [[219, 227], [235, 243]],
];
/// The sums of each row tile.
const LONE_SUMS: [u32; 2] = [sums(0, 0), sums(1, 0) + 1];

/// Sixteen columns of sixteen rows by those of sixteen tokens, on top of what `v[start]` and the seven behind it hold.
pub(super) fn dot_step(dots: u32, token: u32, codes: u32, start: u32) -> String {
    format!(
        "v_wmma_i32_16x16x16_iu8 v[{dots}:{}], v[{token}:{}], v[{codes}:{}], v[{start}:{}] neg_lo:[1,1,0]",
        dots + 7,
        token + 1,
        codes + 1,
        start + 7
    )
}

pub(super) struct BlockWalk {
    pub(super) weights: NanoStored,
    tiles: u32,
    wide: bool,
    /// Whether it is the loop of a record of one token row, [`Self::run_lone`].
    pub(super) lone: bool,
    /// Whether the loop passes over the token tiles a record has not.
    passes_over: bool,
    pub(super) queue: LoadQueue,
}

impl BlockWalk {
    /// Registers of one block of a token tile: its scales, then its codes, the upper bytes first.
    const fn token_words(&self) -> u32 {
        if self.wide { 16 } else { 12 }
    }
    fn tokens(&self, set: usize, tt: u32) -> u32 {
        self.weights.tokens() + (set as u32 * self.tiles + tt) * self.token_words()
    }
    /// The blocks of token codes a wave holds, the one at hand among them. Loads land in the order they were issued, so a
    /// wait for a block of tokens waits for every weight asked for before it: with two of them the weights are never more
    /// than a block and a half ahead. Four fit where the record has few tiles.
    fn sets(&self) -> usize {
        let loads = 4 * self.tiles * (3 + u32::from(self.wide));
        let fits = self.weights.tokens() + 4 * self.tiles * self.token_words() <= 256;
        if fits && loads <= 24 { 4 } else { 2 }
    }
    fn issue_tokens(&mut self, out: &mut Source, set: usize, block: usize) {
        let at = block * step_bytes(self.wide);
        let halves = 1 + u32::from(self.wide);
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
            for half in 0..halves {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{AT_TOKENS}, {base} offset:{}",
                    x + 8 + 4 * half,
                    x + 11 + 4 * half,
                    at + 64 + 512 * half as usize
                ));
            }
        }
        self.queue
            .issue(&format!("x{set}"), ((2 + halves) * self.tiles) as usize);
    }

    /// The dots of one block of a lone token row, and what they add to the row's sums. Every value comes of the operations
    /// of [`Self::multiply`], in their order. The two row tiles go side by side: what one waits for, the other fills.
    fn multiply_lone(&self, out: &mut Source, block: usize) {
        let (chunk, _) = self.weights.strides();
        let (slot, at) = (block / chunk, block % chunk);
        if at == 0 {
            self.open(out, slot);
        }
        if self.weights.indexed() {
            self.look_up(out, slot, at as u32);
        }
        let (grouped, above_minimum) = (self.weights.grouped(), self.weights.above_minimum());
        let read = [0, 1].map(|rt| self.decode(out, slot, rt, at as u32));
        for step in 0..2 {
            for (places, (codes, _)) in LONE_DOTS.into_iter().zip(read) {
                for (of, half) in places.into_iter().zip(0..) {
                    let token = LONE_TOKENS + 4 * half + 2 * step;
                    let (dots, start) = match (step, grouped) {
                        (0, _) => (of[0], START),
                        // a group of sixteen columns has a scale of its own, so each step leaves its own dots
                        (_, true) => (of[1], START),
                        (_, false) => (of[0], of[0]),
                    };
                    out.line(&dot_step(dots, token, codes + 2 * step, start));
                }
            }
        }
        // the block is a row of the tile, whose dots with sixteen matrix rows lie in one register
        let e = block as u32;
        let both = |out: &mut Source, line: &dyn Fn(usize) -> String| {
            out.line(&format!("{} :: {}", line(0), line(1)));
        };
        for half in 0..2 {
            for group in 0..1 + usize::from(grouped) {
                let of = LONE_DOTS.map(|tile| tile[half][group] + e);
                both(out, &|rt| {
                    format!("v_dual_subrev_f32 v{0}, {MAGIC_SGPR}, v{0}", of[rt])
                });
            }
        }
        let groups = [0, 1].map(|rt| self.groups(rt));
        if grouped {
            let dots = [0, 1].map(|half| LONE_DOTS.map(|tile| tile[half].map(|v| v + e)));
            for of in dots {
                both(out, &|rt| {
                    format!("v_dual_mul_f32 v{0}, v{0}, v{1}", of[rt][0], groups[rt][0])
                });
            }
            for of in dots {
                both(out, &|rt| {
                    let [of, second] = of[rt];
                    format!("v_dual_fmac_f32 v{of}, v{second}, v{}", groups[rt][1])
                });
            }
        }
        let lower = LONE_DOTS.map(|[_, lower]| lower[0] + e);
        both(out, &|rt| {
            let upper = LONE_DOTS[rt][0][0] + e;
            format!("v_dual_fmac_f32 v{}, {UPPER_SGPR}, v{upper}", lower[rt])
        });
        let shared = format!("row_share:{e} row_mask:0xf bank_mask:0xf");
        let scales = read.map(|(_, scale)| scale);
        if above_minimum {
            both(out, &|rt| {
                format!("v_dual_mul_f32 v{0}, v{0}, v{1}", lower[rt], scales[rt])
            });
            for rt in 0..2 {
                out.line(&format!(
                    "v_fmac_f32_dpp v{}, v{}, v{} {shared}",
                    lower[rt],
                    self.counted(1),
                    groups[rt][1]
                ));
            }
            for rt in 0..2 {
                out.line(&format!(
                    "v_fmac_f32_dpp v{}, v{LONE_SCALES}, v{} {shared}",
                    LONE_SUMS[rt], lower[rt]
                ));
            }
            return;
        }
        for of in lower {
            out.line(&format!(
                "v_mul_f32_dpp v{of}, v{LONE_SCALES}, v{of} {shared}"
            ));
        }
        both(out, &|rt| {
            format!(
                "v_dual_fmac_f32 v{}, v{}, v{}",
                LONE_SUMS[rt], lower[rt], scales[rt]
            )
        });
    }

    /// Eight blocks of the one token row from the block at hand on, each as a row of a token tile: its codes in the lanes of
    /// that row, its scale in the lane of its number.
    fn issue_lone_tokens(&mut self, out: &mut Source, to: u32) {
        let half = (WIDE_STEP_BYTES - 64) / 2;
        for (kind, words, from, at) in [
            ("dwordx4", to..to + 4, AT_TOKENS, 64),
            ("dwordx4", to + 4..to + 8, AT_TOKENS, 64 + half),
            ("dword", to + 8..to + 9, AT_SCALES, 0),
        ] {
            out.line(&format!(
                "global_load_{kind} v[{}:{}], v{from}, s[32:33] offset:{at}",
                words.start,
                words.end - 1
            ));
        }
        self.queue.issue("tokens", 3);
    }

    /// **The walk of a record of one token row.** A token tile has sixteen rows, and here they are not sixteen tokens but
    /// eight blocks of the one there is, so a load of tokens serves eight blocks and leaves its registers to the weights:
    /// a turn of weights is in flight while the one before it is used.
    fn run_lone(&mut self, out: &mut Source) {
        let (bytes, stored) = self.weights.stored();
        let (chunk, _) = self.weights.strides();
        for e in (0..8).step_by(2) {
            for of in [sums(0, 0), sums(1, 0)] {
                let of = of + e;
                out.line(&format!(
                    "v_dual_mov_b32 v{of}, 0 :: v_dual_mov_b32 v{}, 0",
                    of + 1
                ));
            }
        }
        out.comment("the lane's block of eight and its half");
        let block = SPARE;
        ops(
            out,
            &format!(
                "v_and_b32 v{block}, 7, v{LANE}
v_mul_u32_u24 v{AT_SCALES}, {WIDE_STEP_BYTES}, v{block}
v_and_b32 v{block}, 16, v{LANE}
v_lshl_add_u32 v{AT_TOKENS}, v{block}, 4, v{AT_SCALES}
s_lshr_b32 s40, s15, 3"
            ),
        );
        let advance = |out: &mut Source, registers: &[u32], bytes: usize| {
            for register in registers {
                out.line(&format!("v_add_nc_u32 v{register}, {bytes}, v{register}"));
            }
        };
        let own = self.weights.offsets();
        let (weights, tokens) = (LONE_BLOCKS / stored * bytes, LONE_BLOCKS * WIDE_STEP_BYTES);
        self.issue_lone_tokens(out, LONE_TOKENS);
        for slot in 0..LONE_BLOCKS / chunk {
            self.issue_weights(out, slot);
        }
        advance(out, own, weights);
        self.queue.wait(out, "tokens");
        let found = self.queue.clone();
        out.label(".Lturn0");
        out.comment("the last turn loads nothing for the next one");
        out.line("s_cmp_eq_u32 s40, 1");
        out.line("s_cselect_b32 s42, 0, -1");
        advance(out, &[AT_TOKENS, AT_SCALES], tokens);
        out.line("s_mov_b32 exec_lo, s42");
        self.issue_lone_tokens(out, LONE_NEXT);
        out.line("s_mov_b32 exec_lo, -1");
        if self.weights.above_minimum() {
            for half in 0..2 {
                self.count(out, half, LONE_TOKENS + 4 * half);
            }
            out.line(&format!(
                "v_fmac_f32 v{}, {UPPER_SGPR}, v{}",
                self.counted(1),
                self.counted(0)
            ));
        }
        for block in 0..LONE_BLOCKS {
            let slot = block / chunk;
            if block % chunk == 0 {
                self.queue.wait(out, &format!("w{slot}"));
            }
            self.multiply_lone(out, block);
            if (block + 1) % chunk == 0 {
                out.line("s_mov_b32 exec_lo, s42");
                self.issue_weights(out, slot);
                out.line("s_mov_b32 exec_lo, -1");
            }
        }
        advance(out, own, weights);
        self.queue.wait(out, "tokens");
        for i in (0..8).step_by(2) {
            let (to, from) = (LONE_TOKENS + i, LONE_NEXT + i);
            out.line(&format!(
                "v_dual_mov_b32 v{to}, v{from} :: v_dual_mov_b32 v{}, v{}",
                to + 1,
                from + 1
            ));
        }
        out.line(&format!("v_mov_b32 v{LONE_SCALES}, v{}", LONE_NEXT + 8));
        out.line("s_sub_u32 s40, s40, 1");
        out.line("s_cmp_eq_u32 s40, 0");
        out.line("s_cbranch_scc0 .Lturn0");
        assert!(
            self.queue.ends(&found),
            "a turn leaves other loads in flight than it found"
        );
        out.comment("the sums lie in the lower lanes, those of a token there is none of are zero");
        out.line(&format!("v_mov_b32 v{}, v{}", sums(1, 0), LONE_SUMS[1]));
        out.line(&format!("v_mov_b32 v{}, 0", LONE_SUMS[1]));
        out.line("s_mov_b32 exec_lo, 0xffff0000");
        out.line(&format!("v_mov_b32 v{}, 0", sums(0, 0)));
        out.line(&format!("v_mov_b32 v{}, 0", sums(1, 0)));
        out.line("s_mov_b32 exec_lo, -1");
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
                if self.passes_over && matches!(tt, 1 | 2) {
                    let branch = ["scc0", "vccz"][tt as usize - 1];
                    out.line(&format!("s_cbranch_{branch} .Lpast{block}x{rt}"));
                }
                let x = self.tokens(set, tt);
                let sum = sums(rt, tt);
                // a group of sixteen columns has a scale of its own, so each step leaves its own dots
                let grouped = self.weights.grouped();
                let above_minimum = self.weights.above_minimum();
                let halves = 1 + u32::from(self.wide);
                if above_minimum && rt == 0 {
                    for half in 0..halves {
                        self.count(out, tt * halves + half, x + 8 + 4 * half);
                    }
                    if self.wide {
                        out.line(&format!(
                            "v_fmac_f32 v{}, {UPPER_SGPR}, v{}",
                            self.counted(2 * tt + 1),
                            self.counted(2 * tt)
                        ));
                    }
                }
                // the dots of an upper and a lower byte, or of the one byte
                let places = match (self.wide, grouped, tt % 2) {
                    (true, true, _) | (true, false, 0) => [DOTS, SPARE],
                    (true, false, _) => [DOTS + 8, SPARE + 8],
                    (false, true, _) | (false, false, 0) => [DOTS; 2],
                    (false, false, _) => [DOTS + 8; 2],
                };
                let last = places[1];
                for (half, &last) in (0..halves).zip(&places) {
                    let steps = if grouped {
                        [(0, last, START), (2, last + 8, START)]
                    } else {
                        [(0, last, START), (2, last, last)]
                    };
                    for (step, dots, start) in steps {
                        let token = x + 8 + 4 * half + step;
                        out.line(&dot_step(dots, token, codes + step, start));
                    }
                }
                let whole = |of: u32| {
                    move |e| format!("v_dual_subrev_f32 v{0}, {MAGIC_SGPR}, v{0}", of + e)
                };
                for &last in &places[..halves as usize] {
                    pairs(&whole(last), out);
                    if !grouped {
                        continue;
                    }
                    pairs(&whole(last + 8), out);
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
                if self.wide {
                    let upper = places[0];
                    pairs(
                        &|e| {
                            format!(
                                "v_dual_fmac_f32 v{}, {UPPER_SGPR}, v{}",
                                last + e,
                                upper + e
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
                            self.counted(tt * halves + halves - 1),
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
            if self.passes_over {
                out.label(&format!(".Lpast{block}x{rt}"));
            }
        }
    }

    /// Every block of the row, a few a turn, the weights of a turn ahead and the tokens of [`Self::sets`] blocks.
    fn run(&mut self, out: &mut Source) {
        let tiles = self.tiles;
        let (bytes, stored) = self.weights.stored();
        let (chunk, turn) = self.weights.strides();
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
        let sets = self.sets();
        for block in 0..turn {
            if block + sets > turn {
                let ahead = block + sets - 1 - turn;
                self.issue_tokens(out, ahead % sets, ahead);
            }
            if (block + 1) % chunk == 0 {
                self.issue_weights(out, block / chunk);
            }
        }
        out.line(&format!("s_lshr_b32 s40, s15, {}", turn.ilog2()));
        out.comment("what is ahead of the last turn is the row's start again, read and not used");
        out.comment("s44 the bytes of the columns walked, which are fewer than a stored row's where they are some of them");
        out.line(&format!("s_lshr_b32 s44, s15, {}", stored.ilog2()));
        out.line(&format!("s_mul_i32 s44, s44, {bytes}"));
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
        let step = step_bytes(self.wide);
        out.line(&format!("s_mul_i32 s43, s15, {step}"));
        advance(out, own, weights, "s44");
        let found = self.queue.clone();
        out.label(&format!(".Lturn{tiles}"));
        // vcc says whether the record has more than two token tiles, and scc whether it has more than one
        let more = |out: &mut Source| out.line("s_cmp_gt_u32 s49, 16");
        if self.passes_over {
            out.line("s_cmp_gt_u32 s49, 32");
            out.line("s_cselect_b32 vcc_lo, -1, 0");
            more(out);
        }
        for block in 0..turn {
            let ahead = block + sets - 1;
            if ahead == turn {
                advance(out, &[AT_TOKENS, AT_SCALES], turn * step, "s43");
                if self.passes_over {
                    more(out);
                }
            }
            self.issue_tokens(out, ahead % sets, ahead % turn);
            assert!(
                self.queue.count() < 64,
                "more loads in flight than a wait can count"
            );
            let slot = block / chunk;
            if block % chunk == 0 {
                self.queue.wait(out, &format!("w{slot}"));
            }
            self.queue.wait(out, &format!("x{}", block % sets));
            self.multiply(out, block, block % sets);
            if (block + 1) % chunk == 0 {
                self.issue_weights(out, slot);
            }
        }
        out.line("s_sub_u32 s40, s40, 1");
        advance(out, own, weights, "s44");
        out.line("s_cmp_eq_u32 s40, 0");
        out.line(&format!("s_cbranch_scc0 .Lturn{tiles}"));
        assert!(
            self.queue.ends(&found),
            "a turn leaves other loads in flight than it found"
        );
    }
}

/// Whether a wide product has a loop for a record of one token row. With it the code of two of them would pass what a
/// program may take.
fn has_lone_loop(weights: NanoStored, activated: bool) -> bool {
    match weights {
        NanoStored::Q6K => !activated,
        NanoStored::Iq2S => false,
        _ => true,
    }
}

/// **A product.** Arguments: `0x00` weights, `0x08` token tiles, `0x10` output, `0x18` records, `0x20` the count of the
/// inner index, `0x24` `2^32` over it rounded up, `0x28` one where the inner index is the record and zero where it is
/// the group of rows, `0x2c` blocks a matrix row (a multiple of four, or of eight for a type of 256 columns), `0x30`
/// bytes from a stored row to the next one, which may be more than those blocks take, `0x34` bytes from a token's row to the next one's (an activated product: bytes of a token tile of
/// its output), `0x38` the table of an indexed type ([`super::nano_int8_codes::NANO_INT8_TABLE_BYTES`]). A record of 32 bytes: the weights' distance, the
/// output's distance (both 64 bits), the first token tile, the live token rows, two zeros. A record without live rows
/// does nothing.
fn product(file: &str, shape: Shape) -> String {
    let Shape {
        weights,
        activated,
        wide,
    } = shape;
    let (kind, step) = (if wide { "Q16B32" } else { "Q8B32" }, step_bytes(wide));
    let mut out = Source::new(
        file,
        &format!(
            "{} rows by {kind} token tiles on the integer matrix unit, {}.",
            weights.name(),
            if activated {
                format!("activated and stored as {kind} token tiles")
            } else {
                "stored as FP32 rows".into()
            }
        ),
    );
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx8 s[12:19], s[0:1], 0x20
s_mov_b32 s60, 0x4b400000",
    );
    // the waves of a workgroup have one scale a token
    let together = activated && !wide;
    if together {
        ops(
            &mut out,
            "v_and_b32 v0, 0x3ff, v0
v_lshrrev_b32 v1, 5, v0
v_readfirstlane_b32 s43, v1",
        );
    }
    ops(
        &mut out,
        "v_and_b32 v0, 31, v0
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
s_cselect_b32 s27, s25, s24",
    );
    if together {
        ops(
            &mut out,
            &format!(
                "s_lshl_b32 s27, s27, {}\ns_add_u32 s27, s27, s43",
                nano_staged::WAVES.trailing_zeros()
            ),
        );
    }
    ops(
        &mut out,
        "s_lshl_b32 s28, s26, 5
s_add_u32 s10, s10, s28
s_addc_u32 s11, s11, 0
s_load_dwordx8 s[44:51], s[10:11], 0x0
s_mul_i32 s28, s27, s16
s_lshl_b32 s28, s28, 5
s_waitcnt lgkmcnt(0)",
    );
    if together {
        out.line("s_mov_b32 s50, s43");
    }
    ops(
        &mut out,
        "s_cmp_eq_u32 s49, 0
s_cbranch_scc1 .Ldone
s_add_u32 s4, s4, s44
s_addc_u32 s5, s5, s45
s_add_u32 s4, s4, s28
s_addc_u32 s5, s5, 0
s_lshl_b32 s29, s16, 4
s_add_u32 s28, s4, s29
s_addc_u32 s29, s5, 0
s_add_u32 s8, s8, s46
s_addc_u32 s9, s9, s47",
    );
    ops(
        &mut out,
        &format!(
            "s_mul_i32 s30, s15, {step}
s_mul_hi_u32 s31, s48, s30
s_mul_i32 s41, s48, s30
s_add_u32 s32, s6, s41
s_addc_u32 s33, s7, s31"
        ),
    );
    if wide {
        out.line(&format!("s_mov_b32 {UPPER_SGPR}, 0x43800000"));
        out.line(&format!("s_mov_b32 {ROUND_SGPR}, 0x4b400080"));
    }
    let loops = weights.loops(wide, activated);
    for tt in 1..loops[0] {
        let at = 32 + 2 * tt;
        if loops.len() < loops[0] as usize {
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
    let lone = wide && has_lone_loop(weights, activated);
    if lone {
        out.comment("one token row of whole turns");
        ops(
            &mut out,
            &format!(
                "s_and_b32 s42, s15, {}
s_xor_b32 s43, s49, 1
s_or_b32 s42, s42, s43
s_cbranch_scc0 .Ltiles0",
                LONE_BLOCKS - 1
            ),
        );
    }
    for tiles in loops.iter().rev().filter(|&&tiles| tiles < loops[0]) {
        out.line(&format!("s_cmp_le_u32 s49, {}", 16 * tiles));
        out.line(&format!("s_cbranch_scc1 .Ltiles{tiles}"));
    }
    let walk = |tiles, lone| BlockWalk {
        weights,
        tiles,
        wide,
        lone,
        passes_over: weights.passes_over() && loops.len() == 1,
        queue: LoadQueue::default(),
    };
    for &tiles in loops {
        out.label(&format!(".Ltiles{tiles}"));
        walk(tiles, false).run(&mut out);
        if lone || Some(&tiles) != loops.last() {
            out.line("s_branch .Lstore");
        }
    }
    if lone {
        out.label(".Ltiles0");
        walk(1, true).run_lone(&mut out);
    }
    out.label(".Lstore");
    out.comment("the last turn's loads land in registers the stores use");
    out.line("s_waitcnt vmcnt(0)");
    if weights.takes_lane() {
        out.line(&format!("v_mbcnt_lo_u32_b32 v{LANE}, -1, 0"));
    }
    if activated {
        let local = if weights.indexed() {
            NANO_INT8_TABLE_BYTES
        } else {
            0
        };
        let lists = wide && weights == NanoStored::Mxfp4;
        let order = if lists {
            TileOrder::Listed
        } else {
            TileOrder::Plain
        };
        store_tiles(&mut out, loops[0], wide, together.then_some(local), order);
    } else {
        store_rows(&mut out, loops[0]);
    }
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// The sums of the live tokens as FP32 rows.
pub(super) fn store_rows(out: &mut Source, tiles: u32) {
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
    for tt in 0..tiles {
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
                if tt + 1 == tiles {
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

/// How an activated product leaves its rows for the down product.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TileOrder {
    Plain,
    Listed,
    Picked,
}

/// The activated sums as one block of the output's token tiles. The 32 rows of the wave are the block's columns. A token's
/// scale is one for the blocks of all waves of a workgroup, which tell each other their largest values at `shared` in local
/// memory. `s50` is the wave's number. A program with lists can store the codes of a block as [`live_places`] says.
pub(super) fn store_tiles(
    out: &mut Source,
    tiles: u32,
    wide: bool,
    shared: Option<usize>,
    order: TileOrder,
) {
    let lists = order != TileOrder::Plain;
    // v5 the byte of the lane's column behind its token's lane in the first row tile, v6 its token's scale
    ops(
        out,
        &format!(
            "s_mul_i32 s28, s27, {}
s_add_u32 s8, s8, s28
s_addc_u32 s9, s9, 0
v_mov_b32 v95, {}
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
            step_bytes(wide),
            largest_code(wide)
        ),
    );
    if lists {
        ops(
            out,
            &format!(
                "s_mov_b32 s32, s8
s_mov_b32 s33, s9
s_mov_b32 s42, 0
v_mov_b32 v{}, 0
v_mov_b32 v{}, 0",
                SEEN[0], SEEN[1]
            ),
        );
    }
    for tt in 0..tiles {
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
        if let Some(local) = shared {
            let waves = nano_staged::WAVES;
            let at = local + 128 * waves * tt as usize;
            ops(
                out,
                &format!(
                    "v_lshlrev_b32 v110, 2, v{LANE}
s_lshl_b32 s28, s50, 7
v_add_nc_u32 v111, s28, v110
ds_store_b32 v111, v88 offset:{at}
s_wait_dscnt 0
s_barrier_signal -1
s_barrier_wait -1"
                ),
            );
            for wave in 0..waves {
                let of = at + 128 * wave;
                out.line(&format!("ds_load_b32 v{}, v110 offset:{of}", 112 + wave));
            }
            out.line("s_wait_dscnt 0");
            for wave in 0..waves {
                out.line(&format!("v_maximum_f32 v88, v88, v{}", 112 + wave));
            }
        }
        divide_f32(out, 90, 88, 95, [104, 105, 106, 107, 108]);
        divide_f32(out, 91, 95, 88, [104, 105, 106, 107, 108]);
        ops(
            out,
            "v_cmp_class_f32 s21, v88, 0x203
v_cmp_gt_f32 s22, 0x0d800000, v88
s_or_b32 vcc_lo, s21, s22
v_cndmask_b32_e64 v90, v90, 0, s22
v_cndmask_b32_e64 v90, v90, 0x7fc00000, s21
v_cndmask_b32 v91, v91, v94, vcc_lo",
        );
        if order == TileOrder::Picked {
            super::nano_picked::scale_lanes(out, tt);
        } else {
            out.line("s_mov_b32 exec_lo, 0x00ff00ff");
        }
        out.line("global_store_dword v6, v90, s[8:9]");
        out.line("s_mov_b32 exec_lo, -1");
        if lists {
            out.line("s_or_b32 s42, s42, s21");
        }
        for e in 0..8 {
            let lanes = format!("dpp8:[{}]", vec![e.to_string(); 8].join(","));
            for rt in 0..2 {
                let v = sums(rt, tt) + e;
                // a token with no number has the factor zero, and the codes that are looked for live ones are zeros then
                let by = if lists {
                    "v_mul_dx9_zero_f32"
                } else {
                    "v_mul_f32"
                };
                out.line(&format!("{by}_dpp v{v}, v91, v{v} {lanes}"));
            }
            for rt in 0..2 {
                let v = sums(rt, tt) + e;
                let at = 64 + 16 * e + 8 * rt;
                if lists {
                    let seen = SEEN[rt as usize];
                    if wide {
                        out.line(&format!("v_add_f32 v{v}, {ROUND_SGPR}, v{v}"));
                        out.line(&format!("v_xor_b32 v{v}, 0x80, v{v}"));
                    } else {
                        out.line(&format!("v_add_f32 v{v}, s60, v{v}"));
                    }
                    out.line(&format!("v_or_b32 v{seen}, v{seen}, v{v}"));
                    continue;
                }
                if wide {
                    // the second byte is the upper one, and the first the lower one plus 128
                    out.line(&format!("v_add_f32 v{v}, {ROUND_SGPR}, v{v}"));
                    out.line(&format!("v_lshrrev_b32 v92, 8, v{v}"));
                    out.line(&format!("global_store_byte v5, v92, s[8:9] offset:{at}"));
                    out.line(&format!("v_xor_b32 v{v}, 0x80, v{v}"));
                    out.line(&format!(
                        "global_store_byte v5, v{v}, s[8:9] offset:{}",
                        at + 512
                    ));
                    continue;
                }
                out.line(&format!("v_add_f32 v{v}, s60, v{v}"));
                out.line(&format!("global_store_byte v5, v{v}, s[8:9] offset:{at}"));
            }
        }
        if tt + 1 < tiles {
            let end = if lists { ".Lcoded" } else { ".Ldone" };
            out.line(&format!("s_cmp_le_u32 s49, {}", 16 * (tt + 1)));
            out.line(&format!("s_cbranch_scc1 {end}"));
            out.line("s_add_u32 s8, s8, s17");
            out.line("s_addc_u32 s9, s9, 0");
        }
    }
    if !lists {
        return;
    }
    out.label(".Lcoded");
    live_places(out, wide);
    if order == TileOrder::Picked {
        super::nano_picked::store_codes(out);
        return;
    }
    for tt in 0..tiles {
        for e in 0..8 {
            for (rt, place) in (0..2).zip([5, 13]) {
                let (v, at) = (sums(rt, tt) + e, 64 + 16 * e);
                if wide {
                    out.line(&format!("v_lshrrev_b32 v92, 8, v{v}"));
                    out.line(&format!(
                        "global_store_byte v{place}, v92, s[32:33] offset:{at}"
                    ));
                }
                out.line(&format!(
                    "global_store_byte v{place}, v{v}, s[32:33] offset:{}",
                    at + if wide { 512 } else { 0 }
                ));
            }
        }
        if tt + 1 < tiles {
            out.line(&format!("s_cmp_le_u32 s49, {}", 16 * (tt + 1)));
            out.line("s_cbranch_scc1 .Ldone");
            out.line("s_add_u32 s32, s32, s17");
            out.line("s_addc_u32 s33, s33, 0");
        }
    }
}

/// What the codes of the wave's rows have in common, a register a row tile: a bit that any of them has.
const SEEN: [u32; 2] = [11, 12];

/// **The live neurons of a block in front.** A neuron is live if one of its codes in the record is other than zero. With an
/// address at `0x38` the live ones take the first places of the block in their order and the others the ones behind, and
/// the list there says so ([`super::nano_live`]). Without one each neuron has its own place. Leaves in `v5` and `v13` the
/// byte of the neuron of each row tile behind its token's lane. `s42` has a lane for each scale that is no number.
fn live_places(out: &mut Source, wide: bool) {
    let codes = if wide { "0xffff" } else { "0xff" };
    let [first, second] = SEEN;
    ops(
        out,
        &format!(
            "v_and_b32 v{first}, {codes}, v{first}
v_and_b32 v{second}, {codes}, v{second}
v_cmp_ne_u32 s36, 0, v{first}
v_cmp_ne_u32 s37, 0, v{second}
s_lshr_b32 s38, s36, 16
s_or_b32 s36, s36, s38
s_lshr_b32 s38, s37, 16
s_or_b32 s37, s37, s38
s_pack_ll_b32_b16 s38, s36, s37
s_cmp_eq_u64 s[18:19], 0
s_cselect_b32 s38, -1, s38
s_cselect_b32 s41, 0, -1
s_pack_ll_b32_b16 s36, s38, s38
s_pack_hh_b32_b16 s37, s38, s38
s_bcnt1_i32_b32 s39, s38
s_ctz_i32_b32 s40, s38
s_max_i32 s40, s40, 0
s_lshl_b32 s40, s40, 3
s_mul_i32 s28, s48, {NANO_LIVE_LIST}
s_add_u32 s34, s18, s28
s_addc_u32 s35, s19, 0
s_lshl_b32 s28, s27, 3
s_add_u32 s34, s34, s28
s_addc_u32 s35, s35, 0"
        ),
    );
    for (rt, place) in [5, 13].into_iter().enumerate() {
        out.comment("v15 the neuron's place, v14 what the list says of it");
        ops(
            out,
            &format!(
                "v_add_nc_u32 v14, {}, v7
v_bfm_b32 v15, v14, 0
v_and_b32 v15, s38, v15
v_bcnt_u32_b32 v15, v15, 0
v_sub_nc_u32 v8, v14, v15
v_add_nc_u32 v8, s39, v8
v_cndmask_b32_e64 v15, v8, v15, s{mask}
v_lshlrev_b32 v14, 3, v14
v_cndmask_b32_e64 v14, s40, v14, s{mask}
v_lshrrev_b32 v8, 3, v15
v_and_b32 v9, 7, v15
v_lshl_add_u32 v8, v8, 10, v9
s_and_b32 exec_lo, s41, 0xffff
global_store_byte v8, v14, s[34:35]
s_mov_b32 exec_lo, -1
v_bfe_u32 v8, v15, 3, 1
v_lshl_add_u32 v9, v8, 8, v9
v_lshrrev_b32 v8, 4, v15
v_lshl_add_u32 v9, v8, 3, v9
v_lshl_add_u32 v{place}, v10, 7, v9",
                16 * rt,
                mask = 36 + rt
            ),
        );
    }
    out.comment("the eights of places the block has");
    ops(
        out,
        &format!(
            "s_add_u32 s39, s39, 7
s_lshr_b32 s39, s39, 3
s_cmp_lg_u32 s42, 0
s_cselect_b32 s28, 1, 0
s_max_u32 s39, s39, s28
s_mul_i32 s28, s27, 7
s_sub_u32 s28, {COUNTS}, s28
v_mov_b32 v8, s28
v_mov_b32 v9, s39
s_and_b32 exec_lo, s41, 1
global_store_byte v8, v9, s[34:35]
s_mov_b32 exec_lo, -1"
        ),
    );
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
    let wide = name.starts_with("nano-int16-");
    let (_, weights, activated) = PRODUCTS
        .into_iter()
        .find(|(of, ..)| *of == name.replace("nano-int16-", "nano-int8-"))?;
    let file = format!("{}_gfx1201_v1.s", name.replace('-', "_"));
    let shape = Shape {
        weights,
        activated,
        wide,
    };
    let source = if matches!(weights, NanoStored::Q8 | NanoStored::Mxfp4) && !wide {
        nano_staged::product(&file, (weights, nano_staged::StoredLines::Rows), activated)
    } else {
        product(&file, shape)
    };
    Some((source, Box::leak(file.into_boxed_str())))
}
