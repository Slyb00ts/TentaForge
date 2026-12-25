// =============================================================================
// File: nano_int8_codes.rs
// Description: The stored matrix rows of nano_int8: where a wave keeps the blocks of each type, and how it makes signed bytes of their codes and a factor of their scales.
// Example: self.open(out, slot); let (codes, scale) = self.decode(out, slot, rt, at);
// =============================================================================

//! A lane holds sixteen columns of its matrix row a block: in the first matrix step the columns `8 h .. 8 h + 8` and in
//! the second `16 + 8 h ..`, `h` the lane's half. A decoder leaves them as four words of signed bytes.
//!
//! **The literals of eight columns.** `IQ2_XS`, `IQ2_S` and `IQ1_S` have too many of them to keep a byte a column in the
//! [`NANO_INT8_TABLE_BYTES`] of a wave. Their literals take two bits a column: a word holds in byte `j` the codes of the
//! columns `j` and `4 + j` of one literal, and in its upper half those of the literal half a grid behind. A byte permute
//! turns the codes into magnitudes. `IQ2_XXS` has few enough to keep them as magnitudes.

use super::nano_int8::{AT_CODES, AT_SCALE, BlockWalk, DOTS, GROUPS, LANE, RING};
use super::nano_product::ops;
use crate::asm::Source;

/// How the rows of a matrix are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NanoStored {
    Q8,
    Mxfp4,
    Q6K,
    Q5K,
    Q4K,
    Iq4Xs,
    Iq3S,
    Iq3Xxs,
    Iq2S,
    Iq2Xs,
    Iq2Xxs,
    Iq1S,
}

impl NanoStored {
    /// Bytes of a stored block, and its blocks of 32 columns.
    pub(super) const fn stored(self) -> (usize, usize) {
        match self {
            Self::Q8 => (34, 1),
            Self::Mxfp4 => (17, 1),
            Self::Q6K => (210, 8),
            Self::Q5K => (176, 8),
            Self::Q4K => (144, 8),
            Self::Iq4Xs => (136, 8),
            Self::Iq3S => (110, 8),
            Self::Iq3Xxs => (98, 8),
            Self::Iq2S => (82, 8),
            Self::Iq2Xs => (74, 8),
            Self::Iq2Xxs => (66, 8),
            Self::Iq1S => (50, 8),
        }
    }
    /// Blocks of 32 columns of one slot of the ring, and of one turn of the row loop.
    pub(super) const fn strides(self) -> (usize, usize) {
        if self.stored().1 == 1 { (1, 4) } else { (4, 8) }
    }
    /// Registers one row tile takes in a slot.
    const fn slot(self) -> u32 {
        match self {
            Self::Q8 => 5,
            Self::Mxfp4 => 3,
            Self::Q6K | Self::Iq3S | Self::Iq3Xxs => 14,
            Self::Q5K | Self::Q4K | Self::Iq4Xs => 8,
            Self::Iq2S => 11,
            Self::Iq2Xs => 10,
            Self::Iq2Xxs => 9,
            Self::Iq1S => 7,
        }
    }
    /// The first register of the token codes, behind the ring and the decoded codes.
    pub(super) const fn tokens(self) -> u32 {
        if self.stored().1 == 1 { 136 } else { 160 }
    }
    /// The first register of the decoded codes of a row tile.
    const fn decoded(self, rt: u32) -> u32 {
        match self {
            // behind the ring that its smaller blocks leave
            Self::Mxfp4 => 120 + 6 * rt,
            Self::Q8 | Self::Q6K => 156,
            Self::Q5K | Self::Q4K => 154,
            Self::Iq4Xs => 136,
            _ => 152 + 4 * rt,
        }
    }
    /// The counts of token tiles that have a loop of their own, the largest first. A record of another count takes the
    /// next larger one, which reads its last tile again: the longer decoders have no room for four loops in a module.
    pub(super) const fn loops(self, wide: bool, activated: bool) -> &'static [u32] {
        if wide {
            let long = activated && matches!(self, Self::Iq2Xs);
            return if long { &[2] } else { &[2, 1] };
        }
        match self {
            Self::Q8 | Self::Mxfp4 => &[4, 3, 2, 1],
            // their matrices are whole ones over all rows of a block
            Self::Q6K | Self::Q5K | Self::Q4K | Self::Iq4Xs => &[4],
            Self::Iq3S | Self::Iq3Xxs => &[4, 2, 1],
            // these pass over the tiles a record has not
            _ => &[4],
        }
    }
    /// Whether its one loop passes over the token tiles behind the record's first, or its first two: a decoder this long
    /// has room for one loop in a module, and a record of an expert often has a tile or two.
    pub(super) const fn passes_over(self) -> bool {
        self.octets()
    }
    /// Whether its columns are looked up in a table, which a wave keeps in local memory.
    pub(super) const fn indexed(self) -> bool {
        self.octets() || matches!(self, Self::Iq3S | Self::Iq3Xxs)
    }
    /// Whether an index names eight columns.
    const fn octets(self) -> bool {
        matches!(self, Self::Iq2S | Self::Iq2Xs | Self::Iq2Xxs | Self::Iq1S)
    }
    /// Whether every sixteen columns have an integer scale of their own.
    pub(super) const fn grouped(self) -> bool {
        matches!(self, Self::Q6K | Self::Iq2S | Self::Iq2Xs)
    }
    /// Whether a block stores a minimum, which all of its codes lie above.
    pub(super) const fn above_minimum(self) -> bool {
        matches!(self, Self::Q5K | Self::Q4K)
    }
    /// Whether the walk keeps something else in the register of the lane's number.
    pub(super) const fn takes_lane(self) -> bool {
        !matches!(self, Self::Q8 | Self::Mxfp4 | Self::Q6K)
    }
    /// Whether [`AT_CODES`] is a shift by the lane's half and both halves load the same words.
    const fn shifted(self) -> bool {
        self.octets()
    }
    /// The offsets that move on with a turn.
    pub(super) const fn offsets(self) -> &'static [u32] {
        match self {
            Self::Iq3S => &[AT_CODES, AT_SCALE, SIGN],
            _ if self.shifted() => &[AT_SCALE],
            _ => &[AT_CODES, AT_SCALE],
        }
    }
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Q8 => "Q8_0",
            Self::Mxfp4 => "MXFP4",
            Self::Q6K => "Q6_K",
            Self::Q5K => "Q5_K",
            Self::Q4K => "Q4_K",
            Self::Iq4Xs => "IQ4_XS",
            Self::Iq3S => "IQ3_S",
            Self::Iq3Xxs => "IQ3_XXS",
            Self::Iq2S => "IQ2_S",
            Self::Iq2Xs => "IQ2_XS",
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Iq1S => "IQ1_S",
        }
    }
    /// The scalars its decoder reads.
    pub(super) fn constants(self, out: &mut Source) {
        match self {
            Self::Q8 => {}
            // doubled codes of the nibbles 0..7 and 8..15, each xored with what the other permute adds
            Self::Mxfp4 => ops(
                out,
                "s_mov_b32 s61, 0x0f0f0f0f
s_mov_b32 s62, 0x08080808
s_mov_b32 s64, 0x030201ff
s_mov_b32 s63, 0xf3f7f904
s_mov_b32 s66, 0x0201ff00
s_mov_b32 s65, 0x0b0705fc",
            ),
            Self::Iq4Xs => {
                ops(
                    out,
                    "s_mov_b32 s61, 0x0f0f0f0f
s_mov_b32 s62, 0x08080808",
                );
                for (register, word) in [64, 63, 66, 65].into_iter().zip(split_book(IQ4_BOOK)) {
                    out.line(&format!("s_mov_b32 s{register}, {word:#010x}"));
                }
            }
            Self::Q6K => ops(
                out,
                "s_mov_b32 s61, 0x3c3c3c3c
s_mov_b32 s62, 0xc0c0c0c0
s_mov_b32 s63, 0x80808080",
            ),
            // a digit, the fifth bit of a code, a one a byte, the lower half of the wave, six bits and their upper two
            Self::Q5K | Self::Q4K => ops(
                out,
                "s_mov_b32 s61, 0x0f0f0f0f
s_mov_b32 s62, 0x10101010
s_mov_b32 s63, 0x01010101
s_mov_b32 s64, 0x0000ffff
s_mov_b32 s65, 0x3f3f3f3f
s_mov_b32 s66, 0x30303030
s_mov_b32 s76, 0x76543210
s_mov_b32 s77, 0xfedcba98",
            ),
            // a byte and the ninth bit of an index of four bytes, a place in the masks of eight bytes, a one in each byte
            Self::Iq3S => ops(
                out,
                "s_mov_b32 s61, 0x3fc
s_mov_b32 s62, 0x400
s_mov_b32 s63, 0x7f8
s_mov_b32 s64, 0x01010101",
            ),
            Self::Iq3Xxs => ops(
                out,
                "s_mov_b32 s61, 0x3fc
s_mov_b32 s63, 0x3f8
s_mov_b32 s64, 0x01010101",
            ),
            // the same of literals of eight bytes
            Self::Iq2Xxs => ops(
                out,
                "s_mov_b32 s61, 0x7f8
s_mov_b32 s63, 0x3f8
s_mov_b32 s64, 0x01010101",
            ),
            // and of literals of a word: a code of two bits in each byte, and the magnitudes 8, 25 and 43
            Self::Iq2Xs => ops(
                out,
                "s_mov_b32 s61, 0x7fc
s_mov_b32 s63, 0x3f8
s_mov_b32 s64, 0x01010101
s_mov_b32 s65, 0x03030303
s_mov_b32 s66, 0x002b1908",
            ),
            Self::Iq2S => ops(
                out,
                "s_mov_b32 s61, 0x3fc
s_mov_b32 s62, 0x400
s_mov_b32 s63, 0x7f8
s_mov_b32 s64, 0x01010101
s_mov_b32 s65, 0x03030303
s_mov_b32 s66, 0x002b1908",
            ),
            // eight times the values -1, 0 and 1, one above and one below
            Self::Iq1S => ops(
                out,
                "s_mov_b32 s61, 0x3fc
s_mov_b32 s62, 0xc00
s_mov_b32 s65, 0x03030303
s_mov_b32 s66, 0x000901f9
s_mov_b32 s67, 0x0007fff7",
            ),
        }
    }
    /// What a lane adds to the start of its matrix row, in [`AT_SCALE`] before, for its codes and signs. `v6` is its half.
    pub(super) fn places(self, out: &mut Source) {
        match self {
            Self::Iq3S => out.line(&format!("v_add_nc_u32 v{SIGN}, v{AT_SCALE}, v6")),
            Self::Iq3Xxs => out.line(&format!("v_mul_u32_u24 v{SIGN}, 7, v6")),
            Self::Iq2Xs => out.line(&format!("v_lshlrev_b32 v{AT_CODES}, 4, v6")),
            _ if self.octets() => {
                out.line(&format!("v_lshlrev_b32 v{AT_CODES}, 3, v6"));
                match self {
                    Self::Iq2Xxs => out.line(&format!("v_mul_u32_u24 v{SIGN}, 7, v6")),
                    Self::Iq1S => out.line(&format!("v_mul_u32_u24 v{SIGN}, 3, v6")),
                    _ => {}
                }
            }
            _ => {}
        }
    }
}

/// The values of the sixteen codes of `IQ4_XS`.
pub(super) const IQ4_BOOK: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// What `v_perm_b32` answers to the selector `8 + n` over eight bytes: signs, zeros and ones.
fn beyond(bytes: &[u8; 8], n: usize) -> u8 {
    let sign = |at: usize| if bytes[at] >> 7 == 1 { u8::MAX } else { 0 };
    match n {
        0..4 => sign(2 * n + 1),
        4 => 0,
        _ => u8::MAX,
    }
}

/// Two books of eight bytes for a code of four bits: the permute of the first by the code, xored with the permute of the
/// second by the code with its top bit turned, is the code's value. The words of the first book, then of the second.
pub(super) fn split_book(values: [i8; 16]) -> [u32; 4] {
    let mut books = [[0_u8; 8]; 2];
    loop {
        let before = books;
        for (half, n) in (0..2).flat_map(|half| (0..8).map(move |n| (half, n))) {
            books[half][n] = values[8 * half + n] as u8 ^ beyond(&books[1 - half], n);
        }
        if books == before {
            break;
        }
    }
    let word = |of: usize, at: usize| {
        u32::from_le_bytes(std::array::from_fn(|byte| books[of][4 * at + byte]))
    };
    [word(0, 0), word(0, 1), word(1, 0), word(1, 1)]
}

/// Twice the values of MXFP4's codes without a sign.
const TWICE: [i8; 8] = [0, 1, 2, 3, 4, 6, 8, 12];

fn mxfp4_book(value: impl Fn(i8) -> i8) -> [u32; 4] {
    split_book(std::array::from_fn(|n| {
        let size = value(TWICE[n % 8]);
        if n < 8 { size } else { -size }
    }))
}

/// The books of twice MXFP4's values times `2^s`: for `s` of 0 to 3 word `i` is `(first[i][0] << s) + first[i][1]`, and for
/// `s = -1 - k` they are `second[k]`, whose values are rounded, a half up in size. The last ones, which are all zeros, are
/// those of every `s` further down.
pub(super) fn shifted_books() -> ([[u32; 2]; 4], [[u32; 4]; 5]) {
    let up = [0, 1, 2, 3].map(|s| mxfp4_book(|v| v << s));
    let affine = std::array::from_fn(|i| {
        let times = up[1][i].wrapping_sub(up[0][i]);
        let plus = up[0][i].wrapping_sub(times);
        for (s, words) in up.iter().enumerate() {
            assert_eq!((times << s).wrapping_add(plus), words[i]);
        }
        [times, plus]
    });
    let down = std::array::from_fn(|k| mxfp4_book(|v| (v + (1 << k)) >> (k + 1)));
    assert_eq!(down[4], split_book([0; 16]));
    (affine, down)
}

/// `IQ3_S`: the offset of the lane's signs. `IQ3_XXS` and `IQ2_XXS`: where its signs begin in a word. `IQ1_S`: where the
/// upper bits of its indices do.
const SIGN: u32 = 6;
/// `Q6_K`: the loaded scales of 256 columns.
const LOADED: u32 = 152;
/// `Q5_K` and `Q4_K`: the registers a lane counts the codes of a token tile in.
const COUNTED: [u32; 4] = [LANE, 7, 158, 159];

/// Bytes of the table of an indexed type: the grid's magnitudes, four a word, then at [`SIGNS`] a mask of eight bytes for
/// each run of eight signs.
pub const NANO_INT8_TABLE_BYTES: usize = 4096;
const SIGNS: usize = 2048;

/// Where the lone loop keeps a row tile's codes and four spare registers, and the scales of the second one.
const LONE_CODES: u32 = 200;
const LONE_GROUPS: [u32; 2] = [216, 217];

/// Chains of instructions, each of which waits for the one before it: one behind the other, or the first of each, the
/// second of each and so on, so that none waits long.
fn chains(out: &mut Source, staged: bool, chains: &[Vec<String>]) {
    if staged {
        for stage in 0..chains.iter().map(Vec::len).max().unwrap_or(0) {
            for line in chains.iter().filter_map(|chain| chain.get(stage)) {
                out.line(line);
            }
        }
    } else {
        for line in chains.iter().flatten() {
            out.line(line);
        }
    }
}

impl BlockWalk {
    /// The registers of a row tile's codes.
    fn decoded(&self, rt: u32) -> u32 {
        if self.lone && !self.weights.indexed() {
            LONE_CODES + 8 * rt
        } else {
            self.weights.decoded(rt)
        }
    }
    /// Four registers a decoder may use.
    fn spares(&self, rt: u32) -> u32 {
        if self.lone {
            LONE_CODES + 8 * rt + 4
        } else {
            DOTS
        }
    }
    /// The scales of a block's two groups.
    pub(super) fn groups(&self, rt: u32) -> [u32; 2] {
        if self.lone && rt == 1 {
            LONE_GROUPS
        } else {
            GROUPS
        }
    }
    fn slot(&self, slot: usize, rt: u32) -> u32 {
        RING + (slot as u32 * 2 + rt) * self.weights.slot()
    }
    /// `Q5_K`, `Q4_K` and `IQ4_XS`: what lies before the codes of 256 columns, as it is loaded.
    fn head(&self, rt: u32) -> u32 {
        RING + 4 * self.weights.slot() + self.loaded() * rt
    }
    /// What the second half of the 256 columns needs of it, when the first slot is loaded again.
    fn kept(&self, rt: u32) -> u32 {
        let words = if self.weights == NanoStored::Iq4Xs {
            2
        } else {
            5
        };
        self.head(0) + 2 * self.loaded() + words * rt
    }
    const fn loaded(&self) -> u32 {
        match self.weights {
            NanoStored::Iq4Xs => 2,
            _ => 8,
        }
    }
    /// The scale of 256 columns of a row tile.
    const fn scale(&self, rt: u32) -> u32 {
        match self.weights {
            NanoStored::Q6K => LOADED + 2 + rt,
            // a lane's number is not read again before the stores, which count it anew
            _ => [LANE, 7][rt as usize],
        }
    }

    pub(super) fn issue_weights(&mut self, out: &mut Source, slot: usize) {
        let mut loads = 0;
        for rt in 0..2 {
            let w = self.slot(slot, rt);
            let base = 4 + 24 * rt;
            let mut load = |kind: &str, to: u32, words: u32, from: u32, offset: usize| {
                loads += 1;
                let to = if words == 1 {
                    format!("v{to}")
                } else {
                    format!("v[{to}:{}]", to + words - 1)
                };
                out.line(&format!(
                    "global_load_{kind} {to}, v{from}, s[{base}:{}] offset:{offset}",
                    base + 1
                ));
            };
            let pair = "dwordx2";
            match self.weights {
                NanoStored::Q8 => {
                    let at = slot * 34;
                    load(pair, w, 2, AT_CODES, at + 2);
                    load(pair, w + 2, 2, AT_CODES, at + 18);
                    load("u16", w + 4, 1, AT_SCALE, at);
                }
                NanoStored::Mxfp4 => {
                    let at = slot * 17;
                    load(pair, w, 2, AT_CODES, at + 1);
                    load("u8", w + 2, 1, AT_SCALE, at);
                }
                // four runs of low bits, two of high ones, the scales of eight groups
                NanoStored::Q6K => {
                    for run in 0..4 {
                        load(
                            pair,
                            w + 2 * run,
                            2,
                            AT_CODES,
                            64 * slot + 16 * run as usize,
                        );
                    }
                    for run in 0..2 {
                        let at = 128 + 32 * slot + 16 * run as usize;
                        load(pair, w + 8 + 2 * run, 2, AT_CODES, at);
                    }
                    load(pair, w + 12, 2, AT_SCALE, 192 + 8 * slot);
                }
                // the low bytes of the indices, the signs, the ninth bits, the scales
                NanoStored::Iq3S => {
                    for run in 0..2 {
                        let at = 2 + 32 * slot + 16 * run as usize;
                        load("dwordx4", w + 4 * run, 4, AT_CODES, at);
                    }
                    load("dwordx4", w + 8, 4, SIGN, 74 + 16 * slot);
                    load("dword", w + 12, 1, AT_SCALE, 66 + 4 * slot);
                    load("d16_b16", w + 13, 1, AT_SCALE, 106 + 2 * slot);
                }
                // four runs of codes, and before them the scales of 256 columns
                NanoStored::Q5K | NanoStored::Q4K | NanoStored::Iq4Xs => {
                    let from = match self.weights {
                        NanoStored::Q5K => 48,
                        NanoStored::Q4K => 16,
                        _ => 8,
                    };
                    for run in 0..4 {
                        let at = from + 64 * slot + 16 * run as usize;
                        load(pair, w + 2 * run, 2, AT_CODES, at);
                    }
                }
                // a block's four indices, then its signs, upper bits and scales
                NanoStored::Iq2S => {
                    load("dwordx4", w, 4, AT_SCALE, 2 + 16 * slot);
                    load("dwordx4", w + 4, 4, AT_SCALE, 34 + 16 * slot);
                    load("dword", w + 8, 1, AT_SCALE, 66 + 4 * slot);
                    load("dword", w + 9, 1, AT_SCALE, 74 + 4 * slot);
                }
                NanoStored::Iq1S => {
                    load("dwordx4", w, 4, AT_SCALE, 2 + 16 * slot);
                    load(pair, w + 4, 2, AT_SCALE, 34 + 8 * slot);
                }
                // eight bytes a block: the indices with the signs
                NanoStored::Iq2Xs | NanoStored::Iq2Xxs => {
                    for run in 0..2 {
                        let at = 2 + 32 * slot + 16 * run as usize;
                        load("dwordx4", w + 4 * run, 4, AT_SCALE, at);
                    }
                    if self.weights == NanoStored::Iq2Xs {
                        load("dword", w + 8, 1, AT_SCALE, 66 + 4 * slot);
                    }
                }
                // the indices, then the signs with the scales in one word a block
                NanoStored::Iq3Xxs => {
                    for run in 0..2 {
                        let at = 2 + 32 * slot + 16 * run as usize;
                        load("dwordx4", w + 4 * run, 4, AT_CODES, at);
                    }
                    load("dwordx4", w + 8, 4, AT_SCALE, 66 + 16 * slot);
                }
            }
            if slot == 0 {
                match self.weights {
                    NanoStored::Q6K => load("u16", LOADED + rt, 1, AT_SCALE, 208),
                    NanoStored::Iq3S | NanoStored::Iq3Xxs => {
                        load("d16_hi_b16", w + 13, 1, AT_SCALE, 0);
                    }
                    NanoStored::Q5K | NanoStored::Q4K => {
                        let head = self.head(rt);
                        load("dwordx4", head, 4, AT_SCALE, 0);
                        if self.weights == NanoStored::Q5K {
                            load(pair, head + 4, 2, AT_CODES, 16);
                            load(pair, head + 6, 2, AT_CODES, 32);
                        }
                    }
                    NanoStored::Iq4Xs => load(pair, self.head(rt), 2, AT_SCALE, 0),
                    _ if self.weights.octets() => {
                        load("u16", w + self.weights.slot() - 1, 1, AT_SCALE, 0);
                    }
                    _ => {}
                }
            }
        }
        self.queue.issue(&format!("w{slot}"), loads);
    }

    /// What the scales of a slot's rows need once, at the slot's first block.
    pub(super) fn open(&self, out: &mut Source, slot: usize) {
        for rt in 0..2 {
            let w = self.slot(slot, rt);
            let scale = self.scale(rt);
            match self.weights {
                NanoStored::Q6K if slot == 0 => {
                    // its codes are read times four
                    out.line(&format!("v_cvt_f32_f16 v{scale}, v{}.l", LOADED + rt));
                    out.line(&format!("v_mul_f32 v{scale}, 0.25, v{scale}"));
                }
                NanoStored::Iq3S | NanoStored::Iq3Xxs if slot == 0 => {
                    out.line(&format!("v_cvt_f32_f16 v{scale}, v{}.h", w + 13));
                    if self.weights == NanoStored::Iq3Xxs {
                        out.line(&format!("v_mul_f32 v{scale}, 0.5, v{scale}"));
                    }
                }
                NanoStored::Iq4Xs if slot == 0 => {
                    let (head, kept) = (self.head(rt), self.kept(rt));
                    out.line(&format!("v_mov_b32 v{kept}, v{head}"));
                    out.line(&format!("v_mov_b32 v{}, v{}", kept + 1, head + 1));
                    out.line(&format!("v_cvt_f32_f16 v{scale}, v{head}.l"));
                }
                NanoStored::Q5K | NanoStored::Q4K if slot == 0 => self.multipliers(out, rt),
                // the grid's values are counted in eighths, and a scale is `2 s + 1`, or `s + 1/2`
                _ if self.weights.octets() && slot == 0 => {
                    let from = w + self.weights.slot() - 1;
                    let eighth = if self.weights.grouped() { 0.125 } else { 0.25 };
                    out.line(&format!("v_cvt_f32_f16 v{scale}, v{from}.l"));
                    out.line(&format!("v_mul_f32 v{scale}, {eighth}, v{scale}"));
                }
                _ => {}
            }
            if self.weights == NanoStored::Iq3S {
                // the ninth bits from the lane's first one on
                out.line(&format!("v_sub_nc_u32 v{DOTS}, v{AT_CODES}, v{AT_SCALE}"));
                out.line(&format!("v_lshrrev_b32 v{0}, v{DOTS}, v{0}", w + 12));
            }
            if self.weights == NanoStored::Iq2S {
                // the upper bits from the lane's first index on, two an index
                out.line(&format!("v_lshrrev_b32 v{DOTS}, 2, v{AT_CODES}"));
                out.line(&format!("v_lshrrev_b32 v{0}, v{DOTS}, v{0}", w + 8));
            }
        }
    }

    /// The codes of block `at` of a slot, looked up for both row tiles.
    pub(super) fn look_up(&self, out: &mut Source, slot: usize, at: u32) {
        if self.weights.octets() {
            self.look_up_octets(out, slot, at);
            return;
        }
        // a place of the table a register, from here on
        let places = DOTS;
        for rt in 0..2 {
            let w = self.slot(slot, rt);
            for step in 0..2 {
                let index = w + 2 * at + step;
                for pick in 0..2 {
                    let t = places + 6 * rt + 2 * step + pick;
                    out.line(&moved(if pick == 0 { 2 } else { -6 }, index, t));
                    out.line(&format!("v_and_b32 v{t}, s61, v{t}"));
                    if self.weights == NanoStored::Iq3S {
                        let bit = 8 * at + 4 * step + pick;
                        let spare = places + 12;
                        out.line(&moved(10 - bit as i32, w + 12, spare));
                        out.line(&format!("v_and_or_b32 v{t}, v{spare}, s62, v{t}"));
                    }
                }
                let t = places + 6 * rt + 4 + step;
                let signs = w + 8 + at;
                match (self.weights, step) {
                    (NanoStored::Iq3S, 0) => out.line(&moved(3, signs, t)),
                    (NanoStored::Iq3S, _) => out.line(&moved(-13, signs, t)),
                    (_, 0) => {
                        out.line(&format!(
                            "v_lshrrev_b32 v{}, v{SIGN}, v{signs}",
                            places + 13
                        ));
                        out.line(&moved(3, places + 13, t));
                    }
                    (_, _) => out.line(&moved(-11, places + 13, t)),
                }
                out.line(&format!("v_and_b32 v{t}, s63, v{t}"));
            }
        }
        for rt in 0..2 {
            let codes = self.weights.decoded(rt);
            for step in 0..2 {
                for pick in 0..2 {
                    let from = places + 6 * rt + 2 * step + pick;
                    out.line(&format!(
                        "ds_load_b32 v{}, v{from}",
                        codes + 2 * step + pick
                    ));
                }
            }
        }
        // the masks take the places of the indices, once those are read
        for rt in 0..2 {
            for step in 0..2 {
                let from = places + 6 * rt + 4 + step;
                let to = places + 6 * rt + 2 * step;
                out.line(&format!(
                    "ds_load_b64 v[{to}:{}], v{from} offset:{SIGNS}",
                    to + 1
                ));
            }
        }
        out.line("s_wait_dscnt 0");
        for rt in 0..2 {
            let codes = self.weights.decoded(rt);
            for i in 0..4 {
                negate(out, codes + i, places + 6 * rt + i, places + 12);
            }
        }
    }

    /// The four words of codes the matrix unit reads for one row tile, and its scales in [`GROUPS`] or in a register of
    /// its own, which the last value names.
    pub(super) fn decode(&self, out: &mut Source, slot: usize, rt: u32, at: u32) -> (u32, u32) {
        let w = self.slot(slot, rt);
        let d = self.decoded(rt);
        let spare = self.spares(rt);
        match self.weights {
            NanoStored::Q8 => {
                out.line(&format!("v_cvt_f32_f16 v{0}, v{0}.l", w + 4));
                (w, w + 4)
            }
            NanoStored::Mxfp4 => {
                out.line(&format!("v_subrev_nc_u32 v{0}, 128, v{0}", w + 2));
                nibbles(out, w, d, self.lone);
                out.line(&format!("v_ldexp_f32 v{0}, 1.0, v{0}", w + 2));
                values(out, d, self.lone.then_some(spare));
                (d, w + 2)
            }
            // the codes as MXFP4's, and a scale of six bits a block, less 32
            NanoStored::Iq4Xs => {
                let ([own, upper], kept) = (self.groups(rt), self.kept(rt));
                nibbles(out, w + 2 * at, d, self.lone);
                values(out, d, self.lone.then_some(spare));
                let block = 4 * slot as u32 + at;
                out.line(&format!(
                    "v_bfe_u32 v{own}, v{}, {}, 4",
                    kept + 1,
                    4 * block
                ));
                out.line(&format!(
                    "v_bfe_u32 v{upper}, v{kept}, {}, 2",
                    16 + 2 * block
                ));
                out.line(&format!("v_lshl_or_b32 v{own}, v{upper}, 4, v{own}"));
                out.line(&format!("v_subrev_nc_u32 v{own}, 32, v{own}"));
                out.line(&format!("v_cvt_f32_i32 v{own}, v{own}"));
                out.line(&format!("v_mul_f32 v{own}, v{own}, v{}", self.scale(rt)));
                (d, own)
            }
            NanoStored::Q5K | NanoStored::Q4K => {
                self.digits(out, (slot, rt, at), d);
                (d, self.groups(rt)[0])
            }
            // four times the code less 32: the low bits at two, the high ones at six, the top one turned
            NanoStored::Q6K => {
                let codes: [Vec<String>; 4] = std::array::from_fn(|i| {
                    let i = i as u32;
                    let low = w + 4 * (at % 2) + i;
                    let high = w + 8 + i;
                    let (code, t) = (d + i, spare + i);
                    let mut chain = vec![
                        if at < 2 {
                            format!("v_lshlrev_b32 v{code}, 2, v{low}")
                        } else {
                            format!("v_lshrrev_b32 v{code}, 2, v{low}")
                        },
                        format!("v_and_b32 v{code}, s61, v{code}"),
                    ];
                    let from = if at == 3 {
                        high
                    } else {
                        chain.push(format!("v_lshlrev_b32 v{t}, {}, v{high}", 6 - 2 * at));
                        t
                    };
                    chain.push(format!("v_and_b32 v{t}, s62, v{from}"));
                    chain.push(format!("v_xor3_b32 v{code}, v{code}, v{t}, s63"));
                    chain
                });
                chains(out, self.lone, &codes);
                for (step, group) in self.groups(rt).into_iter().enumerate() {
                    let byte = 2 * at + step as u32;
                    let from = w + 12 + byte / 4;
                    out.line(&if byte % 4 == 3 {
                        format!("v_ashrrev_i32 v{group}, 24, v{from}")
                    } else {
                        format!("v_bfe_i32 v{group}, v{from}, {}, 8", 8 * (byte % 4))
                    });
                    out.line(&format!("v_cvt_f32_i32 v{group}, v{group}"));
                }
                (d, self.scale(rt))
            }
            NanoStored::Iq2S | NanoStored::Iq2Xs => {
                let scales = if self.weights == NanoStored::Iq2S {
                    9
                } else {
                    8
                };
                for (step, group) in self.groups(rt).into_iter().enumerate() {
                    let nibble = 4 * (2 * at + step as u32);
                    out.line(&format!("v_bfe_u32 v{group}, v{}, {nibble}, 4", w + scales));
                    out.line(&format!("v_cvt_f32_u32 v{group}, v{group}"));
                    out.line(&format!("v_fma_f32 v{group}, v{group}, 2.0, 1.0"));
                }
                (d, self.scale(rt))
            }
            NanoStored::Iq2Xxs | NanoStored::Iq1S => {
                let own = self.groups(rt)[0];
                out.line(&if self.weights == NanoStored::Iq2Xxs {
                    format!("v_lshrrev_b32 v{own}, 28, v{}", w + 2 * at + 1)
                } else {
                    let from = 12 + 16 * (at % 2);
                    format!("v_bfe_u32 v{own}, v{}, {from}, 3", w + 4 + at / 2)
                });
                out.line(&format!("v_cvt_f32_u32 v{own}, v{own}"));
                out.line(&format!("v_add_f32 v{own}, 0.5, v{own}"));
                out.line(&format!("v_mul_f32 v{own}, v{own}, v{}", self.scale(rt)));
                (d, own)
            }
            NanoStored::Iq3S | NanoStored::Iq3Xxs => {
                let own = self.groups(rt)[0];
                out.line(&if self.weights == NanoStored::Iq3S {
                    format!("v_bfe_u32 v{own}, v{}, {}, 4", w + 13, 4 * at)
                } else {
                    format!("v_lshrrev_b32 v{own}, 28, v{}", w + 8 + at)
                });
                out.line(&format!("v_cvt_f32_u32 v{own}, v{own}"));
                // the scale of 256 columns by 2 s + 1, or its half by s + 1/2
                if self.weights == NanoStored::Iq3S {
                    out.line(&format!("v_fma_f32 v{own}, v{own}, 2.0, 1.0"));
                } else {
                    out.line(&format!("v_add_f32 v{own}, 0.5, v{own}"));
                }
                out.line(&format!("v_mul_f32 v{own}, v{own}, v{}", self.scale(rt)));
                (d, own)
            }
        }
    }

    /// `Q5_K` and `Q4_K`: the multipliers of a slot's four blocks as a byte each, those of the scales and of the minimums.
    /// The first slot keeps them where they were loaded, and brings what the second one reads out of the way of its next
    /// load.
    fn multipliers(&self, out: &mut Source, rt: u32) {
        let (head, kept) = (self.head(rt), self.kept(rt));
        out.line(&format!("v_mov_b32 v{kept}, v{head}"));
        for list in 0..2 {
            let (from, to, digits) = (head + 1 + list, kept + 1 + list, head + 3);
            out.line(&format!("v_lshrrev_b32 v{to}, 2, v{from}"));
            out.line(&format!("v_and_b32 v{to}, s66, v{to}"));
            out.line(&format!("v_and_or_b32 v{to}, v{digits}, s61, v{to}"));
            out.line(&format!("v_and_b32 v{from}, s65, v{from}"));
            if list == 0 {
                out.line(&format!("v_lshrrev_b32 v{digits}, 4, v{digits}"));
            }
        }
        if self.weights == NanoStored::Q5K {
            for word in 0..2 {
                let (from, to) = (head + 4 + word, kept + 3 + word);
                out.line(&format!("v_lshrrev_b32 v{to}, 4, v{from}"));
                out.line(&format!("v_bfi_b32 v{to}, s61, v{to}, v{}", from + 2));
            }
        }
    }

    /// `Q5_K` and `Q4_K`: the codes of a block, and in [`GROUPS`] its scale and its minimum below zero.
    fn digits(&self, out: &mut Source, (slot, rt, at): (usize, u32, u32), codes: u32) {
        let (w, head, kept) = (self.slot(slot, rt), self.head(rt), self.kept(rt));
        for (list, group) in self.groups(rt).into_iter().enumerate() {
            let bytes = if slot == 0 { head } else { kept } + 1 + list as u32;
            let sign = ["", "-"][list];
            out.line(&format!("v_cvt_f32_ubyte{at} v{group}, v{bytes}"));
            out.line(&format!(
                "v_fma_mix_f32 v{group}, {sign}v{kept}, v{group}, 0 op_sel:[{list},0,0] op_sel_hi:[1,0,0]"
            ));
        }
        for i in 0..4 {
            let (code, low) = (codes + i, w + 4 * (at / 2) + i);
            if at % 2 == 1 {
                out.line(&format!("v_lshrrev_b32 v{code}, 4, v{low}"));
            }
            let from = if at % 2 == 1 { code } else { low };
            out.line(&format!("v_and_b32 v{code}, s61, v{from}"));
            if self.weights == NanoStored::Q5K {
                // the fifth bit of the code, one a block in the bytes of its column
                let (high, bit) = if slot == 0 {
                    (head + 4 + i, at)
                } else {
                    (kept + 3 + i % 2, at + 4 * (i / 2))
                };
                let mut from = high;
                if bit != 4 {
                    out.line(&moved(4 - bit as i32, high, self.spares(rt)));
                    from = self.spares(rt);
                }
                out.line(&format!("v_and_or_b32 v{code}, v{from}, s62, v{code}"));
            }
        }
    }

    /// `Q5_K` and `Q4_K`: the sum of the 32 codes of each token of a tile, as a float. A lane holds sixteen codes of token
    /// `lane mod 16`, and the other half of the wave the other sixteen. Lane `e` of a row of sixteen lanes gets the token
    /// whose results that row keeps in its register `e`.
    pub(super) fn count(&self, out: &mut Source, tt: u32, codes: u32) -> u32 {
        let (to, sum) = (COUNTED[tt as usize], DOTS + 8 * (tt % 2));
        for word in 0..4 {
            let start = if word == 0 {
                "0".into()
            } else {
                format!("v{sum}")
            };
            out.line(&format!(
                "v_dot4_i32_iu8 v{sum}, v{}, s63, {start} neg_lo:[1,1,0]",
                codes + word
            ));
        }
        ops(
            out,
            &format!(
                "v_permlanex16_b32 v{to}, v{sum}, s76, s77
v_add_nc_u32 v{sum}, v{sum}, v{to}
v_cndmask_b32_e64_dpp v{to}, v{sum}, v{sum}, s64 row_ror:8 row_mask:0xf bank_mask:0xf
v_cvt_f32_i32 v{to}, v{to}"
            ),
        );
        to
    }
    pub(super) const fn counted(&self, tt: u32) -> u32 {
        COUNTED[tt as usize]
    }

    /// The codes of block `at` of a slot for both row tiles, two literals of eight columns a lane.
    fn look_up_octets(&self, out: &mut Source, slot: usize, at: u32) {
        let kind = self.weights;
        // of a row tile: the places of two literals, two spare, the places of two masks, the shifts within a word
        let place = |rt: u32, i: u32| DOTS + 8 * rt + i;
        let spare = GROUPS[0];
        let taken = |out: &mut Source, by: i32, of: u32, mask: &str, to: u32| {
            out.line(&moved(by, of, to));
            out.line(&format!("v_and_b32 v{to}, {mask}, v{to}"));
        };
        for rt in 0..2 {
            let w = self.slot(slot, rt);
            let [first, second, own, _, signs, more, shift, _] =
                std::array::from_fn(|i| place(rt, i as u32));
            match kind {
                NanoStored::Iq2Xs => {
                    for step in 0..2 {
                        let (word, literal, sign) = (w + 2 * at + step, first + step, signs + step);
                        out.line(&format!("v_lshrrev_b32 v{literal}, v{AT_CODES}, v{word}"));
                        taken(out, -6, literal, "s63", sign);
                        taken(out, 2, literal, "s61", literal);
                    }
                }
                NanoStored::Iq2Xxs => {
                    let word = w + 2 * at;
                    out.line(&format!("v_lshrrev_b32 v{first}, v{AT_CODES}, v{word}"));
                    taken(out, -13, first, "s61", second);
                    taken(out, 3, first, "s61", first);
                    out.line(&format!("v_lshrrev_b32 v{signs}, v{SIGN}, v{}", word + 1));
                    taken(out, -11, signs, "s63", more);
                    taken(out, 3, signs, "s63", signs);
                }
                _ => {
                    // the low bytes of two indices, then the bits above them: one or two more of the place, and the one
                    // that chooses the literal of a word
                    out.line(&format!("v_lshrrev_b32 v{first}, v{AT_CODES}, v{}", w + at));
                    taken(out, -14, first, "s61", second);
                    taken(out, 2, first, "s61", first);
                    let (above, from, apart, top) = if kind == NanoStored::Iq2S {
                        (w + 8, 8 * at, 4, 1)
                    } else {
                        out.line(&format!(
                            "v_lshrrev_b32 v{own}, v{SIGN}, v{}",
                            w + 4 + at / 2
                        ));
                        (own, 16 * (at % 2), 6, 2)
                    };
                    for step in 0..2 {
                        let bit = (from + apart * step) as i32;
                        out.line(&moved(10 - bit, above, spare));
                        out.line(&format!(
                            "v_and_or_b32 v{0}, v{spare}, s62, v{0}",
                            first + step
                        ));
                        taken(out, 2 - bit - top, above, "4", shift + step);
                    }
                    if kind == NanoStored::Iq2S {
                        out.line(&format!(
                            "v_lshrrev_b32 v{signs}, v{AT_CODES}, v{}",
                            w + 4 + at
                        ));
                        taken(out, -13, signs, "s63", more);
                        taken(out, 3, signs, "s63", signs);
                    } else {
                        // the magnitudes one eighth above or below, by the block's top bit
                        let word = w + 4 + at / 2;
                        out.line(&format!(
                            "v_bfe_i32 v{signs}, v{word}, {}, 1",
                            15 + 16 * (at % 2)
                        ));
                        out.line(&format!("v_bfi_b32 v{signs}, v{signs}, s67, s66"));
                    }
                }
            }
        }
        let signed = kind != NanoStored::Iq1S;
        for rt in 0..2 {
            for step in 0..2 {
                let (to, from) = (kind.decoded(rt) + 2 * step, place(rt, step));
                out.line(&if kind == NanoStored::Iq2Xxs {
                    format!("ds_load_b64 v[{to}:{}], v{from}", to + 1)
                } else {
                    format!("ds_load_b32 v{to}, v{from}")
                });
            }
        }
        // the masks take the places of the literals, once those are read
        for (rt, step) in (0..2).flat_map(|rt| (0..2).map(move |step| (rt, step))) {
            if signed {
                let (to, from) = (place(rt, 2 * step), place(rt, 4 + step));
                out.line(&format!(
                    "ds_load_b64 v[{to}:{}], v{from} offset:{SIGNS}",
                    to + 1
                ));
            }
        }
        out.line("s_wait_dscnt 0");
        for rt in 0..2 {
            let codes = kind.decoded(rt);
            if kind != NanoStored::Iq2Xxs {
                let book = if signed {
                    "s66".into()
                } else {
                    format!("v{}", place(rt, 4))
                };
                for step in 0..2 {
                    let [low, high] = [codes + 2 * step, codes + 2 * step + 1];
                    if kind != NanoStored::Iq2Xs {
                        out.line(&format!(
                            "v_lshrrev_b32 v{low}, v{}, v{low}",
                            place(rt, 6 + step)
                        ));
                    }
                    taken(out, -2, low, "s65", high);
                    out.line(&format!("v_and_b32 v{low}, s65, v{low}"));
                    for word in [low, high] {
                        out.line(&format!("v_perm_b32 v{word}, {book}, {book}, v{word}"));
                    }
                }
            }
            if signed {
                for i in 0..4 {
                    negate(out, codes + i, place(rt, i), spare);
                }
            }
        }
    }
}

/// One word shifted, up or down.
fn moved(by: i32, of: u32, to: u32) -> String {
    match by {
        0 => format!("v_mov_b32 v{to}, v{of}"),
        1.. => format!("v_lshlrev_b32 v{to}, {by}, v{of}"),
        _ => format!("v_lshrrev_b32 v{to}, {}, v{of}", -by),
    }
}

/// Turns the sign of the bytes of `word` that `mask` has all bits of. None of them is zero.
fn negate(out: &mut Source, word: u32, mask: u32, one: u32) {
    out.line(&format!("v_and_b32 v{one}, s64, v{mask}"));
    out.line(&format!("v_xad_u32 v{word}, v{word}, v{mask}, v{one}"));
}

/// The four bits of sixteen columns out of two words, whose bytes hold a column of each half of a block.
pub(super) fn nibbles(out: &mut Source, words: u32, codes: u32, staged: bool) {
    let halves = [0, 1].map(|half| {
        let (from, to) = (words + half, codes + half);
        vec![
            format!("v_and_b32 v{to}, s61, v{from}"),
            format!("v_lshrrev_b32 v{from}, 4, v{from}"),
            format!("v_and_b32 v{}, s61, v{from}", to + 2),
        ]
    });
    chains(out, staged, &halves);
}

/// The values of four words of such codes by the two books of [`split_book`], through the register behind them, or in
/// stages through four spare ones.
fn values(out: &mut Source, codes: u32, spares: Option<u32>) {
    let words: [Vec<String>; 4] = std::array::from_fn(|i| {
        let n = codes + i as u32;
        let t = spares.map_or(codes + 4, |spare| spare + i as u32);
        vec![
            format!("v_perm_b32 v{t}, s63, s64, v{n}"),
            format!("v_xor_b32 v{n}, s62, v{n}"),
            format!("v_perm_b32 v{n}, s65, s66, v{n}"),
            format!("v_xor_b32 v{n}, v{n}, v{t}"),
        ]
    });
    chains(out, spares.is_some(), &words);
}

/// The table of an indexed type from memory to local memory, sixteen bytes a lane and load.
pub(super) fn table(out: &mut Source) {
    let loads = NANO_INT8_TABLE_BYTES / 512;
    out.line("v_lshlrev_b32 v7, 4, v0");
    for i in 0..loads as u32 {
        let to = DOTS + 4 * i;
        out.line(&format!(
            "global_load_dwordx4 v[{to}:{}], v7, s[18:19] offset:{}",
            to + 3,
            512 * i
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    for i in 0..loads as u32 {
        let from = DOTS + 4 * i;
        out.line(&format!(
            "ds_store_b128 v7, v[{from}:{}] offset:{}",
            from + 3,
            512 * i
        ));
    }
    out.line("s_wait_dscnt 0");
}
