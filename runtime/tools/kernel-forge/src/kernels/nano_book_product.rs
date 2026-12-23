// =============================================================================
// File: nano_book_product.rs
// Description: The products of nano_product over blocks whose codes name values of a book: IQ2_S, IQ2_XS, IQ2_XXS and IQ1_S, whose indices name eight columns, and IQ4_XS, whose codes name one.
// Example: kernel-forge nano-book-product backends/amd/asm/nano_book_product_gfx1201_v1.s
// =============================================================================
//! The definition, the packet and the ring are those of [`super::nano_product`]. All eight lanes of a run of eight
//! columns need one index of each of the four matrix rows. Lane `8 q + 4 h + i` looks up the index of the run `q` in
//! matrix row `i`, takes the columns `4 h .. 4 h + 4` of its literal and exchanges them within its quad, so a lane then
//! holds its own column in all four rows.
//!
//! A type has three magnitudes, or three values and one eighth above or below them. So a column is a number below eight
//! with its sign, and two byte permutes give the FP16 value. The table a wave keeps has two bits a column.

use super::nano_grid_product::NANO_GRID_TABLE_BYTES;
use super::nano_int8_codes::{IQ4_BOOK, split_book};
use super::nano_product::{
    FREE, RingStored, SHIFT, ZERO, both_halves, exchange, halves, load, ops, products, program,
    stored, weights,
};
use crate::asm::{LoadQueue, Source};

/// Bytes a turn, slots of the ring and registers of a slot.
const TYPES: [RingStored; 5] = [
    stored(16, 66, 8, 3, 28),
    stored(17, 74, 8, 3, 20),
    stored(22, 82, 8, 3, 32),
    stored(19, 50, 8, 3, 24),
    stored(23, 136, 8, 3, 20),
];

pub fn write() -> String {
    program(
        "nano_book_product_gfx1201_v1.s",
        "Nano matrix products of four matrix rows a wave over one token row and unmodified IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S and IQ4_XS blocks.",
        &TYPES,
    )
}

/// A wave's constants, one a register behind the ring.
#[derive(Clone, Copy)]
enum Kept {
    /// The offset of the scales of matrix row `r` and step `i` for lane `4 r + i`.
    Scales,
    /// The shifts of the lane's signs, of the four of eight, and of its half of a literal. `IQ4_XS` has the one of the
    /// upper two bits of a scale in the last.
    Signs,
    Quad,
    Half,
    /// The shifts of the upper bits of an index, in both halves of a word.
    Upper,
    UpperNext,
    /// The shift of a scale of sixteen columns.
    Group,
    /// Two pairs, each a word that was looked up, and the shift of the lane's columns in it or its place.
    Found,
}

impl RingStored {
    fn kept(self, what: Kept) -> usize {
        self.behind() + what as usize
    }
    fn found(self, step: usize) -> [usize; 2] {
        let first = self.kept(Kept::Found) + 2 * (step % 2);
        [first, first + 1]
    }
    /// The scale of 256 columns, which becomes that of the first four steps, and the register of the others.
    fn book_scale(self, slot: usize) -> usize {
        self.more(slot)
            + match self.code {
                16 => 8,
                22 => 10,
                19 => 4,
                _ => 0,
            }
    }
    /// The words of a step of `IQ2_XXS`: its indices, then its signs.
    fn run(self, slot: usize, step: usize) -> usize {
        if step < 4 {
            self.word(slot, 2 * step)
        } else {
            self.more(slot) + 2 * (step - 4)
        }
    }

    /// `v2` is the offset of matrix row `i` for lane `4 n + i`, `v3` that of matrix row `r` for lane `4 r + i`.
    pub(super) fn book_constants(self, out: &mut Source) {
        let kept = |what| self.kept(what);
        ops(
            out,
            "v_and_b32 v10, 3, v0
v_mul_u32_u24 v2, s15, v10
v_bfe_u32 v3, v0, 2, 2
v_mul_u32_u24 v3, s15, v3
v_lshrrev_b32 v11, 3, v0
v_and_b32 v14, 4, v0",
        );
        if self.code == 23 {
            // The lower half of the wave loads the first of two blocks, the upper half the second.
            ops(
                out,
                &format!(
                    "v_and_b32 v11, 12, v0
v_and_b32 v15, 16, v0
v_add3_u32 v2, v2, v11, v15
v_lshrrev_b32 v{SHIFT}, 2, v15
v_lshlrev_b32 v{}, 2, v10
v_lshlrev_b32 v{}, 1, v10
s_mov_b32 s84, 0x0f0f0f0f
s_mov_b32 s85, 0x64646464
s_mov_b32 s86, 0x04010400
s_mov_b32 s87, 0x04030402
s_mov_b32 s88, 0xe480e480
s_mov_b32 s89, 0x08080808",
                    kept(Kept::Group),
                    kept(Kept::Half),
                ),
            );
            // The bytes that `halves` reads are 128 above the values.
            let book = split_book(IQ4_BOOK.map(|value| value ^ i8::MIN));
            for (register, word) in (90..).zip(book) {
                out.line(&format!("s_mov_b32 s{register}, {word:#010x}"));
            }
            return;
        }
        ops(
            out,
            &format!(
                "v_lshlrev_b32 v{SHIFT}, 3, v11
v_lshrrev_b32 v{}, 1, v14
s_mov_b32 s84, 0x810204
s_mov_b32 s85, 0x04040404
s_mov_b32 s86, 0x03030303
s_mov_b32 s88, 0x05010400
s_mov_b32 s89, 0x07030602",
                kept(Kept::Half),
            ),
        );
        let (scales, signs, upper) = (kept(Kept::Scales), kept(Kept::Signs), kept(Kept::Upper));
        match self.code {
            16 => ops(
                out,
                &format!(
                    "v_lshl_add_u32 v{scales}, v10, 3, v3
v_mul_u32_u24 v{signs}, 7, v11
v_mov_b32 v{}, v14",
                    kept(Kept::Quad)
                ),
            ),
            // The scales of sixteen columns, the second one for the upper lanes.
            17 | 22 => {
                ops(
                    out,
                    &format!(
                        "v_lshrrev_b32 v15, 4, v0
v_lshl_add_u32 v15, v10, 1, v15
v_lshlrev_b32 v{}, 2, v15",
                        kept(Kept::Group)
                    ),
                );
                ops(
                    out,
                    &if self.code == 17 {
                        format!(
                            "v_lshl_add_u32 v2, v11, 1, v2
v_mov_b32 v{}, v14
s_mov_b32 s90, 0x7fc",
                            kept(Kept::Quad)
                        )
                    } else {
                        format!(
                            "v_or_b32 v{signs}, v{SHIFT}, v14
v_lshlrev_b32 v{upper}, 1, v11"
                        )
                    },
                );
            }
            _ => ops(
                out,
                &format!(
                    "v_lshl_add_u32 v{scales}, v10, 1, v3
v_mul_u32_u24 v{upper}, 3, v11
v_add_u32 v{}, 16, v{upper}
s_mov_b32 s90, 0xffc",
                    kept(Kept::UpperNext)
                ),
            ),
        }
        // The high bytes of the values of a column's number, those without a sign first, then the low bytes: 1, 3.125 and
        // 5.375, or -1, 0 and 1 with one eighth above and below.
        let book = if self.code == 19 {
            [0x003b_b0bc_u32, 0x003c_30bb, 0x0000_0080, 0x0080_0000]
        } else {
            [0x00c5_c2bc, 0x0045_423c, 0x0060_4000, 0x0060_4000]
        };
        for (register, word) in (91..).zip(book) {
            out.line(&format!("s_mov_b32 s{register}, {word:#010x}"));
        }
        // the ring is empty, and so are its registers
        let first = self.word(0, 0);
        let bytes = match self.code {
            16 => 1024,
            19 => NANO_GRID_TABLE_BYTES,
            _ => 2048,
        };
        out.line("v_lshlrev_b32 v10, 4, v0");
        for part in 0..bytes / 512 {
            load(out, "dwordx4", first + 4 * part, 10, "s[28:29]", 512 * part);
        }
        out.line("s_waitcnt vmcnt(0)");
        for part in 0..bytes / 512 {
            let from = first + 4 * part;
            out.line(&format!(
                "ds_store_b128 v10, v[{from}:{}] offset:{}",
                from + 3,
                512 * part
            ));
        }
    }

    pub(super) fn book_fetch(
        self,
        out: &mut Source,
        queue: &mut LoadQueue,
        slot: usize,
        ahead: usize,
    ) {
        let (skip, base) = (ahead * self.bytes, "s[4:5]");
        let (more, scale) = (self.more(slot), self.book_scale(slot));
        let scales = self.kept(Kept::Scales);
        let mut load = |kind: &str, to: usize, lane: usize, at: usize| {
            load(out, kind, to, lane, base, skip + at);
        };
        let mut loads = 3;
        match self.code {
            16 => {
                load("ushort", scale, 3, 0);
                load("ubyte", scale + 1, scales, 9);
                load("ubyte", scale + 2, scales, 41);
            }
            17 => {
                load("ushort", scale, 3, 0);
                load("dwordx2", scale + 1, 3, 66);
                loads = 2;
            }
            22 => {
                load("ushort", scale, 3, 0);
                load("dwordx2", scale + 1, 3, 74);
                load("dwordx2", more + 8, 2, 66);
                load("dwordx4", more, 2, 34);
                load("dwordx4", more + 4, 2, 50);
                loads = 5;
            }
            19 => {
                load("ushort", scale, 3, 0);
                load("ushort", scale + 1, scales, 34);
                load("ushort", scale + 2, scales, 42);
                load("dwordx4", more, 2, 34);
                loads = 4;
            }
            _ => {
                load("dwordx2", scale, 3, 0);
                loads = 1;
            }
        }
        queue.issue("scales", loads);
        for step in 0..8 {
            let word = self.word(slot, step);
            let one = match self.code {
                16 => Some(("dwordx2", self.run(slot, step), 2 + 8 * step)),
                17 => Some(("ushort", word, 2 + 8 * step)),
                _ if step % 2 == 1 => None,
                23 => Some(("dword", self.word(slot, step / 2), 8 + 16 * step)),
                _ => Some(("dwordx2", word, 2 + 4 * step)),
            };
            if let Some((kind, to, at)) = one {
                self::load(out, kind, to, 2, base, skip + at);
                queue.issue(&format!("w{step}"), 1);
            }
            self::load(
                out,
                "dword",
                self.input(slot, step),
                1,
                "s[6:7]",
                (8 * ahead + step) * 128,
            );
            queue.issue(&format!("x{step}"), 1);
        }
    }

    pub(super) fn book_sum(self, out: &mut Source, queue: &mut LoadQueue, slot: usize) {
        queue.wait(out, "scales");
        self.book_scales(out, slot);
        if self.code == 23 {
            self.nibbles(out, queue, slot);
            return;
        }
        // The look-ups run two steps ahead of the sums.
        self.look(out, queue, slot, 0);
        self.look(out, queue, slot, 1);
        for step in 0..8 {
            let ([word, own], [sign, low, ..]) = (self.found(step), FREE);
            // a word of two literals has a shift of its own
            let shift = if matches!(self.code, 19 | 22) {
                own
            } else {
                self.kept(Kept::Half)
            };
            self.third_bits(out, slot, step, sign);
            ops(
                out,
                &format!(
                    "s_wait_dscnt {:#x}
v_lshrrev_b32 v{word}, v{shift}, v{word}
v_and_or_b32 v{word}, v{word}, s86, v{sign}",
                    usize::from(step < 7)
                ),
            );
            exchange(out, word);
            ops(
                out,
                &format!(
                    "v_perm_b32 v{sign}, s91, s92, v{word}
v_perm_b32 v{low}, s93, s94, v{word}
v_perm_b32 v{}, v{sign}, v{low}, s88
v_perm_b32 v{}, v{sign}, v{low}, s89",
                    FREE[2], FREE[3]
                ),
            );
            if step + 2 < 8 {
                self.look(out, queue, slot, step + 2);
            }
            weights(out, self.book_scale(slot) + step / 4, false, step, false);
            products(out, queue, self.input(slot, step), step);
        }
    }

    /// Brings the word of a step's literal from local memory, and of two literals the shift of the lane's columns.
    fn look(self, out: &mut Source, queue: &mut LoadQueue, slot: usize, step: usize) {
        let ([to, own], above) = (self.found(step), FREE[0]);
        let half = self.kept(Kept::Half);
        let word = self.word(slot, step);
        queue.wait(
            out,
            &format!(
                "w{}",
                if matches!(self.code, 19 | 22) {
                    step / 2 * 2
                } else {
                    step
                }
            ),
        );
        let index = match self.code {
            16 => {
                let index = self.run(slot, step);
                ops(
                    out,
                    &format!(
                        "v_bfe_u32 v{index}, v{index}, v{SHIFT}, 8
v_lshlrev_b32 v{index}, 2, v{index}"
                    ),
                );
                index
            }
            // The seven signs above the index are read later.
            17 => {
                ops(
                    out,
                    &format!(
                        "v_lshlrev_b32 v{own}, 2, v{word}
v_and_b32 v{own}, s90, v{own}"
                    ),
                );
                own
            }
            22 => {
                let upper = self.more(slot) + 8 + step / 4;
                if step.is_multiple_of(4) {
                    out.line(&format!(
                        "v_lshrrev_b32 v{upper}, v{}, v{upper}",
                        self.kept(Kept::Upper)
                    ));
                }
                let bit = 8 * (step % 4);
                ops(
                    out,
                    &format!(
                        "v_bfe_u32 v{word}, v{word}, v{SHIFT}, 8
v_bfe_u32 v{above}, v{upper}, {bit}, 1
v_lshl_or_b32 v{word}, v{above}, 8, v{word}
v_bfe_u32 v{own}, v{upper}, {}, 1
v_lshl_add_u32 v{own}, v{own}, 2, v{half}
v_lshlrev_b32 v{word}, 2, v{word}",
                        bit + 1
                    ),
                );
                word
            }
            _ => {
                let by = self.kept([Kept::Upper, Kept::UpperNext][step % 2]);
                ops(
                    out,
                    &format!(
                        "v_bfe_u32 v{word}, v{word}, v{SHIFT}, 8
v_bfe_u32 v{above}, v{}, v{by}, 3
v_lshl_or_b32 v{word}, v{above}, 8, v{word}
v_and_b32 v{above}, 4, v{above}
v_add_u32 v{own}, v{above}, v{half}
v_lshlrev_b32 v{word}, 2, v{word}
v_and_b32 v{word}, s90, v{word}",
                        self.more(slot) + step / 2
                    ),
                );
                word
            }
        };
        out.line(&format!("ds_load_b32 v{to}, v{index}"));
    }

    /// Four signs, or what stands for them, each in the third bit of the byte of its column.
    fn third_bits(self, out: &mut Source, slot: usize, step: usize, sign: usize) {
        let (signs, bits) = (self.kept(Kept::Signs), FREE[1]);
        match self.code {
            // Seven stored signs an eight columns. The last one is their parity.
            16 | 17 => {
                if self.code == 16 {
                    out.line(&format!(
                        "v_bfe_u32 v{sign}, v{}, v{signs}, 7",
                        self.run(slot, step) + 1
                    ));
                } else {
                    out.line(&format!(
                        "v_lshrrev_b32 v{sign}, 9, v{}",
                        self.word(slot, step)
                    ));
                }
                ops(
                    out,
                    &format!(
                        "v_bcnt_u32_b32 v{bits}, v{sign}, 0
v_lshl_or_b32 v{sign}, v{bits}, 7, v{sign}
v_bfe_u32 v{sign}, v{sign}, v{}, 4",
                        self.kept(Kept::Quad)
                    ),
                );
            }
            22 => out.line(&format!(
                "v_bfe_u32 v{sign}, v{}, v{signs}, 4",
                self.more(slot) + step
            )),
            _ => {
                ops(
                    out,
                    &format!(
                        "v_bfe_i32 v{sign}, v{}, {}, 1
v_and_b32 v{sign}, s85, v{sign}",
                        self.more(slot) + step / 2,
                        15 + 16 * (step % 2)
                    ),
                );
                return;
            }
        }
        ops(
            out,
            &format!(
                "v_mul_u32_u24 v{sign}, s84, v{sign}
v_and_b32 v{sign}, s85, v{sign}"
            ),
        );
    }

    /// The scales of the lane's two steps: that of the 256 columns times an odd integer, or for `IQ4_XS` one of six bits
    /// less 32.
    fn book_scales(self, out: &mut Source, slot: usize) {
        let (scale, one, group) = (self.book_scale(slot), FREE[0], self.kept(Kept::Group));
        let next = scale + 1;
        match self.code {
            16 => {
                // the four bits lie above four signs
                for (to, from) in [(one, next), (next, scale + 2)] {
                    out.line(&format!("v_lshrrev_b32 v{to}, 3, v{from}"));
                    out.line(&format!("v_or_b32 v{to}, 1, v{to}"));
                }
            }
            17 | 22 => {
                for (to, from) in [(one, next), (next, scale + 2)] {
                    out.line(&format!("v_bfe_u32 v{to}, v{from}, v{group}, 4"));
                    out.line(&format!("v_lshl_or_b32 v{to}, v{to}, 1, 1"));
                }
            }
            19 => {
                for (to, from) in [(one, next), (next, scale + 2)] {
                    out.line(&format!("v_bfe_u32 v{to}, v{from}, 12, 3"));
                    out.line(&format!("v_lshl_or_b32 v{to}, v{to}, 1, 1"));
                }
            }
            _ => {
                let [_, low, first, second] = FREE;
                ops(
                    out,
                    &format!(
                        "v_lshrrev_b32 v{low}, v{group}, v{next}
v_lshrrev_b32 v{one}, v{}, v{scale}
v_bfe_u32 v{first}, v{one}, 16, 2
v_bfe_u32 v{second}, v{one}, 24, 2
v_and_b32 v{one}, 15, v{low}
v_bfe_u32 v{next}, v{low}, 16, 4
v_lshl_or_b32 v{one}, v{first}, 4, v{one}
v_lshl_or_b32 v{next}, v{second}, 4, v{next}
v_subrev_u32 v{one}, 32, v{one}
v_subrev_u32 v{next}, 32, v{next}",
                        self.kept(Kept::Half)
                    ),
                );
            }
        }
        for from in [next, one] {
            out.line(&format!("v_cvt_f32_i32 v{from}, v{from}"));
        }
        // The second one first: the first one takes the register of the scale.
        for (to, from) in [(next, next), (scale, one)] {
            out.line(&format!(
                "v_fma_mix_f32 v{to}, v{scale}, v{from}, v{ZERO} op_sel_hi:[1,0,0]"
            ));
        }
    }

    // IQ4_XS. A word holds the codes of two steps, as those of MXFP4 do. Two byte permutes over half the book each, the
    // second one by the code with its top bit turned, answer a code together.
    fn nibbles(self, out: &mut Source, queue: &mut LoadQueue, slot: usize) {
        let [other, first, ..] = FREE;
        let [spare, value] = self.found(0);
        for step in 0..8 {
            let word = self.word(slot, step / 2);
            if step % 2 == 0 {
                queue.wait(out, &format!("w{step}"));
                exchange(out, word);
                both_halves(out, word, first, other);
            }
            let codes = [first, word][step % 2];
            ops(
                out,
                &format!(
                    "v_lshrrev_b32 v{value}, v{SHIFT}, v{codes}
v_and_b32 v{value}, s84, v{value}
v_perm_b32 v{spare}, s91, s90, v{value}
v_xor_b32 v{value}, s89, v{value}
v_perm_b32 v{value}, s93, s92, v{value}
v_xor_b32 v{value}, v{value}, v{spare}"
                ),
            );
            halves(out, value);
            weights(out, self.book_scale(slot) + step / 4, false, step, false);
            products(out, queue, self.input(slot, step), step);
        }
    }
}
