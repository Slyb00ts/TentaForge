// =============================================================================
// File: nano_grid_product.rs
// Description: The products of nano_product over IQ3_S and IQ3_XXS blocks, whose columns are looked up four at a time in a table each wave keeps in local memory.
// Example: kernel-forge nano-grid-product backends/amd/asm/nano_grid_product_gfx1201_v1.s
// =============================================================================
//! The definition, the packet and the ring are those of [`super::nano_product`]. An index of eight or nine bits names
//! four magnitudes. Lane `4 q + i` looks up the quad `q` of matrix row `i`, puts the signs of its four columns on the
//! bytes it found and exchanges them within the quad, so a lane then holds its own column's weight in all four rows.
//!
//! The table a wave keeps holds the FP16 numbers of the magnitudes, not the magnitudes: the high bytes of all of them,
//! then their low bytes.

use super::nano_product::{
    FREE, RingStored, SHIFT, ZERO, exchange, load, ops, products, program, stored, weights,
};
use crate::asm::{LoadQueue, Source};

/// Local memory of a wave.
pub const NANO_GRID_TABLE_BYTES: usize = 4096;

const TYPES: [RingStored; 2] = [stored(21, 110, 8, 2, 28), stored(18, 98, 8, 2, 28)];

/// Where the table of an indexed type keeps its literals, four magnitudes a word.
const LITERALS: usize = 4224;

pub fn write() -> String {
    program(
        "nano_grid_product_gfx1201_v1.s",
        "Nano matrix products of four matrix rows a wave over one token row and unmodified IQ3_S and IQ3_XXS blocks.",
        &TYPES,
    )
}

impl RingStored {
    /// The registers of a slot behind its indices and inputs: eight words of signs, then the scale of 256 columns, the
    /// multipliers and the ninth bits of the indices.
    fn signs(self, slot: usize) -> usize {
        self.more(slot)
    }
    fn scale(self, slot: usize) -> usize {
        self.more(slot) + 8
    }

    /// `v2` is the offset of the lane's index, `v3` that of matrix row `r` for lane `4 r + i`. Behind the ring lie the
    /// offset of matrix row `i`, for `IQ3_XXS` that of the multiplier, and then the shifts of a lane.
    pub(super) fn indexed_constants(self, out: &mut Source) {
        let behind = self.behind();
        ops(
            out,
            &format!(
                "v_and_b32 v10, 3, v0
v_mul_u32_u24 v{behind}, s15, v10
v_lshrrev_b32 v11, 2, v0
v_add_u32 v2, v{behind}, v11
v_bfe_u32 v3, v0, 2, 2
v_mul_u32_u24 v3, s15, v3
s_mov_b32 s84, 0x204081
s_mov_b32 s85, 0x01010101
s_mov_b32 s86, 0x4745423c
s_mov_b32 s87, 0x4b4a4948
s_mov_b32 s88, 0x05010400
s_mov_b32 s89, 0x07030602
s_mov_b32 s90, 0x07070707"
            ),
        );
        let [first, second, third] = [behind + 1, behind + 2, behind + 3];
        if self.code == 21 {
            // The shifts of a quad's signs, of its ninth index bit and of the lane's multiplier.
            ops(
                out,
                &format!(
                    "v_and_b32 v{SHIFT}, 28, v0
v_mov_b32 v{first}, v11
v_lshlrev_b32 v{second}, 2, v10
s_mov_b32 s91, 0x80808080"
                ),
            );
        } else {
            // The shifts of the seven signs of eight columns, and of the quad's four of the eight.
            ops(
                out,
                &format!(
                    "v_lshl_add_u32 v{first}, v10, 2, v3
v_lshrrev_b32 v{second}, 3, v0
v_mul_u32_u24 v{second}, 7, v{second}
v_and_b32 v{third}, 4, v0
s_mov_b32 s91, 0xc0808080"
                ),
            );
        }
        self.table(out);
    }

    /// Bytes of the table's literals.
    const fn literals(self) -> usize {
        if self.code == 21 { 2048 } else { 1024 }
    }

    /// Brings the literals to local memory as FP16 numbers.
    fn table(self, out: &mut Source) {
        // the ring is empty, and so are its registers
        let first = self.word(0, 0);
        let parts = self.literals() / 512;
        out.line("v_lshlrev_b32 v10, 4, v0");
        for part in 0..parts {
            let to = first + 4 * part;
            load(out, "dwordx4", to, 10, "s[28:29]", LITERALS + 512 * part);
        }
        out.line("s_waitcnt vmcnt(0)");
        // IQ3_S has the magnitudes 1, 3, ..., 15. IQ3_XXS has 4, 12, ..., 52 and 62, here 1, 3, ..., 13 and 15.5. The bits
        // above the lowest one or three count them.
        let counted = if self.code == 21 { 1 } else { 3 };
        for part in 0..parts {
            let high = first + 4 * part;
            let low = first + 16;
            for (word, low) in (high..high + 4).zip(low..) {
                ops(
                    out,
                    &format!(
                        "v_lshrrev_b32 v{word}, {counted}, v{word}
v_and_b32 v{word}, s90, v{word}
v_perm_b32 v{low}, s91, 0, v{word}
v_perm_b32 v{word}, s87, s86, v{word}"
                    ),
                );
            }
            for (from, at) in [(high, 0), (low, self.literals())] {
                out.line(&format!(
                    "ds_store_b128 v10, v[{from}:{}] offset:{}",
                    from + 3,
                    at + 512 * part
                ));
            }
        }
    }

    pub(super) fn indexed_fetch(
        self,
        out: &mut Source,
        queue: &mut LoadQueue,
        slot: usize,
        ahead: usize,
    ) {
        let (skip, behind) = (ahead * self.bytes, self.behind());
        let (scale, signs) = (self.scale(slot), self.signs(slot));
        let base = "s[4:5]";
        load(out, "ushort", scale, 3, base, skip);
        if self.code == 21 {
            load(out, "dword", scale + 1, 3, base, skip + 106);
            load(out, "dwordx2", scale + 2, behind, base, skip + 66);
        } else {
            load(out, "ubyte", scale + 1, behind + 1, base, skip + 69);
            load(out, "ubyte", scale + 2, behind + 1, base, skip + 85);
        }
        queue.issue("scales", 3);
        for step in 0..8 {
            if step % 4 == 0 {
                let from = if self.code == 21 { 74 } else { 66 };
                load(
                    out,
                    "dwordx4",
                    signs + step,
                    behind,
                    base,
                    skip + from + 4 * step,
                );
                queue.issue(&format!("s{}", step / 4), 1);
            }
            load(
                out,
                "ubyte",
                self.word(slot, step),
                2,
                base,
                skip + 2 + 8 * step,
            );
            queue.issue(&format!("w{step}"), 1);
            load(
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

    pub(super) fn indexed_sum(self, out: &mut Source, queue: &mut LoadQueue, slot: usize) {
        self.multipliers(out, queue, slot);
        let behind = self.behind();
        let pair = |step: usize| behind + 4 + 2 * (step % 2);
        // The look-ups run two steps ahead of the sums.
        let look = |out: &mut Source, queue: &mut LoadQueue, step: usize| {
            let index = self.word(slot, step);
            queue.wait(out, &format!("w{step}"));
            if self.code == 21 {
                let ninth = self.scale(slot) + 2 + step / 4;
                out.line(&format!(
                    "v_bfe_u32 v{}, v{ninth}, {}, 1",
                    FREE[0],
                    8 * (step % 4)
                ));
                out.line(&format!(
                    "v_lshl_or_b32 v{index}, v{}, 8, v{index}",
                    FREE[0]
                ));
            }
            out.line(&format!("v_lshlrev_b32 v{index}, 2, v{index}"));
            let to = pair(step);
            out.line(&format!(
                "ds_load_2addr_stride64_b32 v[{to}:{}], v{index} offset1:{}",
                to + 1,
                self.literals() / 256
            ));
        };
        look(out, queue, 0);
        look(out, queue, 1);
        for step in 0..8 {
            if step % 4 == 0 {
                queue.wait(out, &format!("s{}", step / 4));
            }
            let (word, sign, bits) = (self.signs(slot) + step, FREE[0], FREE[1]);
            if self.code == 21 {
                out.line(&format!("v_bfe_u32 v{sign}, v{word}, v{SHIFT}, 4"));
            } else {
                // Seven stored signs an eight columns. The last one is their parity.
                ops(
                    out,
                    &format!(
                        "v_bfe_u32 v{sign}, v{word}, v{}, 7
v_bcnt_u32_b32 v{bits}, v{sign}, 0
v_lshl_or_b32 v{sign}, v{bits}, 7, v{sign}
v_bfe_u32 v{sign}, v{sign}, v{}, 4",
                        behind + 2,
                        behind + 3
                    ),
                );
            }
            // Bit j of the four becomes the lowest one of byte j, then its sign.
            let high = pair(step);
            ops(
                out,
                &format!(
                    "v_mul_u32_u24 v{sign}, s84, v{sign}
v_and_b32 v{sign}, s85, v{sign}
s_wait_dscnt {:#x}
v_lshl_or_b32 v{high}, v{sign}, 7, v{high}",
                    usize::from(step < 7)
                ),
            );
            exchange(out, high);
            exchange(out, high + 1);
            for (to, pick) in [(FREE[2], 88), (FREE[3], 89)] {
                out.line(&format!(
                    "v_perm_b32 v{to}, v{high}, v{}, s{pick}",
                    high + 1
                ));
            }
            if step + 2 < 8 {
                look(out, queue, step + 2);
            }
            weights(out, self.scale(slot) + step / 4, false, step, false);
            products(out, queue, self.input(slot, step), step);
        }
    }

    /// The scale of a step is that of the 256 columns times `2 n + 1`, `n` its four bits.
    fn multipliers(self, out: &mut Source, queue: &mut LoadQueue, slot: usize) {
        queue.wait(out, "scales");
        let (behind, scale, one) = (self.behind(), self.scale(slot), FREE[0]);
        if self.code == 21 {
            for ninth in [scale + 2, scale + 3] {
                out.line(&format!(
                    "v_lshrrev_b32 v{ninth}, v{}, v{ninth}",
                    behind + 1
                ));
            }
            ops(
                out,
                &format!(
                    "v_lshrrev_b32 v{one}, v{}, v{}
v_bfe_u32 v{}, v{one}, 16, 4
v_and_b32 v{one}, 15, v{one}
v_lshl_or_b32 v{}, v{}, 1, 1
v_lshl_or_b32 v{one}, v{one}, 1, 1",
                    behind + 2,
                    scale + 1,
                    scale + 1,
                    scale + 1,
                    scale + 1
                ),
            );
        } else {
            ops(
                out,
                &format!(
                    "v_lshrrev_b32 v{one}, 3, v{}
v_lshrrev_b32 v{}, 3, v{}
v_or_b32 v{one}, 1, v{one}
v_or_b32 v{}, 1, v{}",
                    scale + 1,
                    scale + 1,
                    scale + 2,
                    scale + 1,
                    scale + 1
                ),
            );
        }
        for from in [scale + 1, one] {
            out.line(&format!("v_cvt_f32_u32 v{from}, v{from}"));
        }
        // The second one first: the first one takes the register of the scale.
        for (to, from) in [(scale + 1, scale + 1), (scale, one)] {
            out.line(&format!(
                "v_fma_mix_f32 v{to}, v{scale}, v{from}, v{ZERO} op_sel_hi:[1,0,0]"
            ));
        }
    }
}
