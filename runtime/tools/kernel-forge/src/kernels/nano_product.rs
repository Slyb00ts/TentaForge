// =============================================================================
// File: nano_product.rs
// Description: NemoChonk Nano's matrix products over one token row on gfx1201: four matrix rows a wave over unmodified F32, BF16, Q8_0, MXFP4 and K blocks.
// Example: kernel-forge nano-product backends/amd/asm/nano_product_gfx1201_v1.s
// =============================================================================
//! **The definition.** A result is 32 sums and their reduction. Sum `l` starts at `+0.0` and takes the products of the
//! columns `l`, `l + 32`, ... in that order, each with one FMA. The reduction adds the sums that lie sixteen, eight,
//! four, two and one apart. A weight is the exact FP32 value of its stored code; that of a K block with a minimum is
//! rounded once, `fma(code, scale * multiplier, -(minimum * its multiplier))`. The sign of a zero weight changes no bit,
//! because a sum is never `-0.0`.
//!
//! **One token row leaves a wave short of work, not of registers.** What bounds it is how long a load takes, so a wave
//! keeps two to four turns of 256 columns on their way: a ring of slots, each loaded again as soon as it is summed. Where
//! the row ends the wave waits for all that is in flight, and from there on every other wait is met.
//!
//! **Four matrix rows share a register.** The four lanes of a quad each load four bytes of one matrix row and exchange
//! them, so a lane then holds the bytes of its own column in all four rows. The same decode serves four weights.

use super::nano_lone::NANO_LISTED_MATRIX;
use crate::asm::{LoadQueue, Source};

/// Matrix rows of one wave, and columns of one step.
const ROWS: usize = 4;
const STEP_COLUMNS: usize = 32;

/// A register of `-0.0`, the shifts and byte picks of a lane, the weights of a step, scratch, the sums and the ring.
pub(super) const ZERO: usize = 4;
pub(super) const SHIFT: usize = 5;
const PICKS: [usize; 2] = [6, 7];
/// No weight shares a register bank with an input, so two rows are summed in one instruction.
const WEIGHT: [usize; ROWS] = [8, 9, 12, 13];
pub(super) const FREE: [usize; 4] = [10, 11, 14, 15];
const SUM: usize = 16;
const RING: usize = 20;

/// Scalars vector instructions read, each written once, before its first reader: gfx12 has a hazard on a scalar that a
/// vector instruction read and a scalar one writes again.
const CROSS: usize = 76;
const UPPER: usize = 78;

/// How a type lies in the ring.
#[derive(Clone, Copy)]
pub(super) struct RingStored {
    pub(super) code: u32,
    /// Bytes of one matrix row in a turn, and the steps of 32 columns in it.
    pub(super) bytes: usize,
    steps: usize,
    /// Slots of the ring, and the registers of one.
    ring: usize,
    slot: usize,
}

pub(super) const fn stored(
    code: u32,
    bytes: usize,
    steps: usize,
    ring: usize,
    slot: usize,
) -> RingStored {
    RingStored {
        code,
        bytes,
        steps,
        ring,
        slot,
    }
}

const TYPES: [RingStored; 7] = [
    stored(39, 136, 8, 4, 16),
    stored(8, 272, 8, 3, 20),
    stored(14, 210, 8, 3, 20),
    stored(13, 176, 8, 3, 20),
    stored(12, 144, 8, 3, 20),
    stored(30, 256, 4, 3, 24),
    stored(0, 512, 4, 3, 24),
];

pub fn write() -> String {
    program(
        "nano_product_gfx1201_v1.s",
        "Nano matrix products of four matrix rows a wave over one token row and unmodified F32, BF16, Q8_0, MXFP4 and K blocks.",
        &TYPES,
    )
}

/// The packet and the wave over the types of one module.
pub(super) fn program(file: &str, description: &str, types: &[RingStored]) -> String {
    let mut out = Source::new(file, description);
    out.comment(
        "weights, input, output, turns of 256 columns, GGUF type, table of an indexed type",
    );
    out.comment("bytes between two runs of matrix rows, waves of a run or zero: the results lie side by side");
    out.comment("-1 for those bytes: the weights are a list of matrices of one run each, the address of its weights, or zero for none, and of its input");
    out.comment("type bit 31 stores (16 * tanh(max(sum, 0) / 16))^2 instead of the row sum");
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[28:31], s[0:1], 0x20
s_mov_b32 s12, ttmp9
s_mov_b32 s76, 0x76543210
s_mov_b32 s77, 0xfedcba98
s_mov_b32 s78, 0xffff0000
s_mov_b32 s79, 0xcccccccc
s_mov_b32 s80, 0xaaaaaaaa
s_mov_b32 s81, 0xff00ff00
v_lshlrev_b32 v1, 2, v0
v_mov_b32 v4, 0x80000000
v_mov_b32 v6, 0x05040100
v_mov_b32 v7, 0x06020400
v_cndmask_b32 v6, v6, 0x03020706, s79
v_cndmask_b32 v7, v7, 0x03070105, s80",
    );
    for sum in (SUM..SUM + ROWS).step_by(2) {
        out.line(&format!(
            "v_dual_mov_b32 v{sum}, 0 :: v_dual_mov_b32 v{}, 0",
            sum + 1
        ));
    }
    ops(
        &mut out,
        "s_waitcnt lgkmcnt(0)
s_cmp_eq_u32 s10, 0
s_cbranch_scc1 .Ldone
s_lshr_b32 s24, s11, 31
s_and_b32 s11, s11, 0x7fffffff
s_lshl_b32 s14, s12, 4
s_add_u32 s8, s8, s14
s_addc_u32 s9, s9, 0
s_cmp_eq_u32 s31, 0
s_cbranch_scc1 .Lplaced
s_mov_b32 s13, 0
s_cmp_eq_u32 s30, -1
s_cbranch_scc1 .Lpart
s_mov_b32 s13, s12",
    );
    out.label(".Lrun");
    ops(
        &mut out,
        "s_cmp_lt_u32 s13, s31
s_cbranch_scc1 .Lplaced
s_sub_u32 s13, s13, s31
s_add_u32 s4, s4, s30
s_addc_u32 s5, s5, 0
s_branch .Lrun",
    );
    out.label(".Lnext");
    out.line(&format!("s_add_u32 s13, s13, {NANO_LISTED_MATRIX}"));
    out.line("s_sub_u32 s12, s12, s31");
    out.label(".Lpart");
    ops(
        &mut out,
        "s_cmp_ge_u32 s12, s31
s_cbranch_scc1 .Lnext
s_load_dwordx4 s[4:7], s[4:5], s13
s_waitcnt lgkmcnt(0)
s_cmp_eq_u64 s[4:5], 0
s_cbranch_scc1 .Ldone",
    );
    out.label(".Lplaced");
    for kind in types {
        out.line(&format!("s_cmp_eq_u32 s11, {}", kind.code));
        out.line(&format!("s_cbranch_scc1 .Ltype{}", kind.code));
    }
    out.line("s_branch .Ldone");
    for &kind in types {
        turns(&mut out, kind);
    }
    out.label(".Lreduce");
    reduce(&mut out);
    out.line("s_cmp_eq_u32 s24, 0");
    out.line("s_cbranch_scc1 .Lstore");
    activation(&mut out, SUM, 4);
    out.label(".Lstore");
    // Lane 8 r holds the sum of matrix row r.
    ops(
        &mut out,
        "v_lshrrev_b32 v1, 1, v0
s_mov_b32 exec_lo, 0x01010101
global_store_dword v1, v16, s[8:9]
s_wait_storecnt 0x0",
    );
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

impl RingStored {
    /// Whether its indices name four columns, as [`super::nano_grid_product`] reads them.
    const fn indexed(self) -> bool {
        matches!(self.code, 18 | 21)
    }
    /// Whether its codes name values of a book, as [`super::nano_book_product`] reads them.
    const fn booked(self) -> bool {
        matches!(self.code, 16 | 17 | 19 | 22 | 23)
    }
    fn base(self, slot: usize) -> usize {
        RING + slot * self.slot
    }
    /// The input of a step. Every group of four registers of a slot keeps its upper two for inputs.
    pub(super) fn input(self, slot: usize, step: usize) -> usize {
        self.base(slot) + 4 * (step / 2) + 2 + step % 2
    }
    /// The register of a slot's code word, beside the inputs.
    pub(super) fn word(self, slot: usize, word: usize) -> usize {
        self.base(slot) + 4 * (word / 2) + word % 2
    }
    /// The registers behind the words and the inputs.
    pub(super) fn more(self, slot: usize) -> usize {
        self.base(slot) + 2 * self.steps
    }
    /// The register behind the ring.
    pub(super) fn behind(self) -> usize {
        self.base(self.ring)
    }

    /// Issues the loads of a slot, `ahead` turns behind the offsets.
    fn fetch(self, out: &mut Source, queue: &mut LoadQueue, slot: usize, ahead: usize) {
        let skip = ahead * self.bytes;
        if self.indexed() {
            self.indexed_fetch(out, queue, slot, ahead);
            return;
        }
        if self.booked() {
            self.book_fetch(out, queue, slot, ahead);
            return;
        }
        let x = |out: &mut Source, queue: &mut LoadQueue, step: usize| {
            let at = ahead * self.steps * 4 * STEP_COLUMNS + step * 4 * STEP_COLUMNS;
            load(out, "dword", self.input(slot, step), 1, "s[6:7]", at);
            queue.issue(&format!("x{step}"), 1);
        };
        let word = |out: &mut Source, queue: &mut LoadQueue, word: usize, at: usize| {
            load(out, "dword", self.word(slot, word), 2, "s[4:5]", skip + at);
            queue.issue(&format!("w{word}"), 1);
        };
        match self.code {
            39 => {
                for part in 0..2 {
                    let to = self.word(slot, 4 + part);
                    load(out, "ubyte", to, 3, "s[4:5]", skip + 68 * part);
                }
                queue.issue("scales", 2);
                for pair in 0..4 {
                    word(out, queue, pair, 34 * pair);
                    x(out, queue, 2 * pair);
                    x(out, queue, 2 * pair + 1);
                }
            }
            8 => {
                for part in 0..2 {
                    let to = self.more(slot) + part;
                    load(out, "ushort", to, 3, "s[4:5]", skip + 136 * part);
                }
                queue.issue("scales", 2);
                for step in 0..8 {
                    word(out, queue, step, 2 + 34 * step);
                    x(out, queue, step);
                }
            }
            14 => {
                for part in 0..2 {
                    let to = self.word(slot, 6 + part);
                    load(out, "sbyte", to, 3, "s[4:5]", skip + 192 + 8 * part);
                }
                let behind = self.behind();
                load(out, "ushort", self.more(slot), behind, "s[4:5]", skip + 208);
                queue.issue("scales", 3);
                for half in 0..2 {
                    word(out, queue, 4 + half, 128 + 32 * half);
                    for run in 2 * half..2 * half + 2 {
                        word(out, queue, run, 32 * run);
                    }
                    for step in 4 * half..4 * half + 4 {
                        x(out, queue, step);
                    }
                }
            }
            12 | 13 => {
                load(out, "dwordx4", self.more(slot), 3, "s[4:5]", skip);
                queue.issue("scales", 1);
                let codes = if self.code == 13 {
                    word(out, queue, 4, 16);
                    48
                } else {
                    16
                };
                for run in 0..4 {
                    word(out, queue, run, codes + 32 * run);
                    x(out, queue, 2 * run);
                    x(out, queue, 2 * run + 1);
                }
            }
            _ => {
                let (kind, step) = if self.code == 30 {
                    ("ushort", 64)
                } else {
                    ("dword", 128)
                };
                for at in 0..self.steps {
                    for row in 0..ROWS {
                        let base = format!("s[{0}:{1}]", 68 + 2 * row, 69 + 2 * row);
                        load(
                            out,
                            kind,
                            self.plain(slot, at, row),
                            2,
                            &base,
                            skip + at * step,
                        );
                    }
                    queue.issue(&format!("w{at}"), ROWS);
                    x(out, queue, at);
                }
            }
        }
    }
    /// The register of a 16-bit or a full weight, behind four inputs.
    fn plain(self, slot: usize, step: usize, row: usize) -> usize {
        self.more(slot) + ROWS * step + row
    }
}

/// The row loop of one type. `s10` counts the turns left. The offsets are those of the ring's first slot and move on
/// once around.
fn turns(out: &mut Source, kind: RingStored) {
    let RingStored {
        code, bytes, ring, ..
    } = kind;
    out.label(&format!(".Ltype{code}"));
    if kind.steps == 4 {
        out.line("s_lshl_b32 s10, s10, 1");
    }
    ops(
        out,
        &format!(
            "s_mul_i32 s15, s10, {bytes}
s_mul_i32 s14, s15, s12
s_lshl_b32 s14, s14, 2
s_add_u32 s4, s4, s14
s_addc_u32 s5, s5, 0"
        ),
    );
    constants(out, kind);
    for slot in 0..ring {
        kind.fetch(out, &mut LoadQueue::default(), slot, slot);
        if slot + 1 < ring {
            out.line(&format!("s_cmp_eq_u32 s10, {}", slot + 1));
            out.line(&format!("s_cbranch_scc1 .Lshort{code}"));
        }
    }
    for slot in 0..ring {
        out.label(&format!(".Lslot{code}x{slot}"));
        // This slot's loads are the oldest in flight, and those of all others follow them.
        let mut queue = LoadQueue::default();
        let mut own = LoadQueue::default();
        kind.fetch(&mut Source::deferred(), &mut queue, slot, 0);
        kind.fetch(&mut Source::deferred(), &mut own, slot, 0);
        for _ in 1..ring {
            queue.issue("later", own.count());
        }
        assert!(queue.count() < 64, "more loads than their counter holds");
        kind.sum(out, &mut queue, slot);
        ops(
            out,
            &format!(
                "s_sub_u32 s10, s10, 1
s_cmp_eq_u32 s10, 0
s_cbranch_scc1 .Lreduce
s_cmp_lt_u32 s10, {ring}
s_cbranch_scc1 .Lend{code}x{slot}"
            ),
        );
        kind.fetch(out, &mut own, slot, slot + ring);
        if slot + 1 == ring {
            out.line(&format!(
                "v_add_u32 v1, {}, v1",
                ring * kind.steps * 4 * STEP_COLUMNS
            ));
            let behind = kind.behind();
            let offsets: &[usize] = match code {
                14 | 16 | 19 | 21 => &[2, 3, behind],
                18 => &[2, 3, behind, behind + 1],
                0 | 30 => &[2],
                _ => &[2, 3],
            };
            for offset in offsets {
                out.line(&format!("v_add_u32 v{offset}, {}, v{offset}", ring * bytes));
            }
            out.line(&format!("s_branch .Lslot{code}x0"));
        }
    }
    for slot in 0..ring {
        out.label(&format!(".Lend{code}x{slot}"));
        if slot + 1 == ring {
            out.label(&format!(".Lshort{code}"));
        }
        out.line("s_waitcnt vmcnt(0)");
        out.line(&format!("s_branch .Lslot{code}x{}", (slot + 1) % ring));
    }
}

/// The offsets and constants of a type. Lane `4 q + i` of `v2` loads the bytes of quad `q` in matrix row `i`. Lane
/// `4 r + i` of `v3` loads what belongs to matrix row `r` and step `i` of four, in both halves of the wave.
fn constants(out: &mut Source, kind: RingStored) {
    let behind = kind.behind();
    if kind.indexed() {
        kind.indexed_constants(out);
        return;
    }
    if kind.booked() {
        kind.book_constants(out);
        return;
    }
    if matches!(kind.code, 0 | 30) {
        // Every lane loads its own column of all four rows.
        ops(out, "s_mov_b32 s68, s4\ns_mov_b32 s69, s5");
        for row in 1..ROWS {
            let to = 68 + 2 * row;
            out.line(&format!("s_add_u32 s{to}, s{}, s15", to - 2));
            out.line(&format!("s_addc_u32 s{}, s{}, 0", to + 1, to - 1));
        }
        let size = if kind.code == 30 { 1 } else { 2 };
        out.line(&format!("v_lshlrev_b32 v2, {size}, v0"));
        return;
    }
    ops(
        out,
        "v_and_b32 v10, 3, v0
v_mul_u32_u24 v2, s15, v10
v_bfe_u32 v3, v0, 2, 2
v_mul_u32_u24 v3, s15, v3",
    );
    match kind.code {
        // The lower half of the wave loads the first of two blocks, the upper half the second. SHIFT brings the lane's
        // digit down, the register behind the ring its sign up.
        39 => ops(
            out,
            &format!(
                "v_mul_u32_u24 v11, 17, v10
v_add_u32 v3, v3, v11
v_and_b32 v11, 12, v0
v_lshrrev_b32 v14, 4, v0
v_mul_u32_u24 v15, 17, v14
v_add3_u32 v2, v2, v11, v15
v_add_u32 v2, 1, v2
v_lshlrev_b32 v5, 2, v14
v_sub_u32 v{behind}, 4, v5
s_mov_b32 s84, 0x07070707
s_mov_b32 s85, 0x46444240
s_mov_b32 s86, 0x3e3c3800
s_mov_b32 s87, 0x80808080
s_mov_b32 s88, 0x010c000c
s_mov_b32 s89, 0x030c020c
s_mov_b32 s90, 0x00400000"
            ),
        ),
        8 => ops(
            out,
            "v_mul_u32_u24 v11, 34, v10
v_add_u32 v3, v3, v11
v_and_b32 v11, 28, v0
v_add_u32 v2, v2, v11
s_mov_b32 s84, 0x80808080
s_mov_b32 s85, 0x64646464
s_mov_b32 s86, 0x04010400
s_mov_b32 s87, 0x04030402
s_mov_b32 s88, 0xe480e480",
        ),
        // Two multipliers a step, the second one for the upper sixteen lanes.
        14 => ops(
            out,
            &format!(
                "v_mov_b32 v{behind}, v3
v_lshrrev_b32 v11, 4, v0
v_lshl_add_u32 v11, v10, 1, v11
v_add_u32 v3, v3, v11
v_and_b32 v11, 28, v0
v_add_u32 v2, v2, v11
s_mov_b32 s84, 0x0f0f0f0f
s_mov_b32 s85, 0x64646464
s_mov_b32 s86, 0x04010400
s_mov_b32 s87, 0x04030402
s_mov_b32 s88, 0xe420e420
s_mov_b32 s89, 0x3f3f3f3f"
            ),
        ),
        // SHIFT brings the byte of the lane's step down.
        _ => ops(
            out,
            "v_lshlrev_b32 v5, 3, v10
v_and_b32 v11, 28, v0
v_add_u32 v2, v2, v11
s_mov_b32 s84, 0x0f0f0f0f
s_mov_b32 s85, 0x64646464
s_mov_b32 s86, 0x04010400
s_mov_b32 s87, 0x04030402
s_mov_b32 s88, 0xe400e400
s_mov_b32 s89, 0x3f3f3f3f
s_mov_b32 s90, 0x30303030
s_mov_b32 s91, 0x1f1f1f1f",
        ),
    }
}

/// Turns a quad's four words around: byte `r` of a lane's word becomes the byte of its own column in matrix row `r`.
pub(super) fn exchange(out: &mut Source, word: usize) {
    for (distance, pick) in [(2, PICKS[0]), (1, PICKS[1])] {
        out.line(&format!(
            "v_perm_b32_e64_dpp v{word}, v{word}, v{word}, v{pick} row_xmask:{distance} row_mask:0xf bank_mask:0xf"
        ));
    }
}

/// A word whose lower sixteen lanes have the first of two blocks and the upper ones the second: the first block in all
/// lanes of `first`, and the second in all lanes of `word`.
pub(super) fn both_halves(out: &mut Source, word: usize, first: usize, other: usize) {
    ops(
        out,
        &format!(
            "v_permlanex16_b32 v{other}, v{word}, s{CROSS}, s{}
v_cndmask_b32 v{first}, v{word}, v{other}, s{UPPER}
v_cndmask_b32 v{word}, v{other}, v{word}, s{UPPER}",
            CROSS + 1
        ),
    );
}

/// Four unsigned bytes of a word as two pairs of FP16 integers under the exponent of 1,024, less the bias in `s88`.
pub(super) fn halves(out: &mut Source, word: usize) {
    for (to, pick) in [(FREE[2], 86), (FREE[3], 87)] {
        out.line(&format!("v_perm_b32 v{to}, s85, v{word}, s{pick}"));
        out.line(&format!("v_pk_add_f16 v{to}, v{to}, s88"));
    }
}

/// The weights of a step: the FP16 pairs times the scale that lane `4 r + i` of `scales` holds for matrix row `r`. The
/// term is `-0.0`, or what the weight's register holds.
pub(super) fn weights(out: &mut Source, scales: usize, half: bool, step: usize, minimum: bool) {
    for (row, to) in WEIGHT.into_iter().enumerate() {
        let (pair, upper) = (FREE[2 + row / 2], row % 2);
        let term = if minimum { to } else { ZERO };
        out.line(&format!(
            "v_fma_mix_f32_e64_dpp v{to}, v{scales}, v{pair}, v{term} op_sel:[0,{upper},0] op_sel_hi:[{},1,0] row_share:{} row_mask:0xf bank_mask:0xf",
            u8::from(half),
            4 * row + step % 4
        ));
    }
}

/// Every weight of a step times the token's input. Two rows share an instruction, whose halves name the input in
/// different places: it reads a register bank once.
pub(super) fn products(out: &mut Source, queue: &mut LoadQueue, x: usize, step: usize) {
    queue.wait(out, &format!("x{step}"));
    for row in (0..ROWS).step_by(2) {
        out.line(&format!(
            "v_dual_fmac_f32 v{}, v{}, v{x} :: v_dual_fmac_f32 v{}, v{x}, v{}",
            SUM + row,
            WEIGHT[row],
            SUM + row + 1,
            WEIGHT[row + 1]
        ));
    }
}

impl RingStored {
    /// Adds the products of a slot in the order of its steps.
    fn sum(self, out: &mut Source, queue: &mut LoadQueue, slot: usize) {
        match self.code {
            18 | 21 => self.indexed_sum(out, queue, slot),
            16 | 17 | 19 | 22 | 23 => self.book_sum(out, queue, slot),
            39 => self.digits(out, queue, slot),
            8 => self.bytes(out, queue, slot),
            14 => self.six_bits(out, queue, slot),
            12 | 13 => self.above_minimum(out, queue, slot),
            _ => {
                for step in 0..self.steps {
                    queue.wait(out, &format!("w{step}"));
                    queue.wait(out, &format!("x{step}"));
                    for row in 0..ROWS {
                        let weight = self.plain(slot, step, row);
                        if self.code == 30 {
                            out.line(&format!("v_lshlrev_b32 v{weight}, 16, v{weight}"));
                        }
                        out.line(&format!(
                            "v_fmac_f32 v{}, v{weight}, v{}",
                            SUM + row,
                            self.input(slot, step)
                        ));
                    }
                }
            }
        }
    }

    // MXFP4. A word holds the digits of two steps: the lower sixteen lanes have the first step's block, the upper ones
    // the second's. The low three bits of a digit choose the high byte of an FP16 magnitude, whose low byte is zero.
    // E8M0 bytes 0 and 255 also need the top fraction bit.
    fn digits(self, out: &mut Source, queue: &mut LoadQueue, slot: usize) {
        let [other, first, value, _] = FREE;
        let sign = self.behind();
        for step in 0..8 {
            let scale = self.word(slot, 4 + step / 4);
            if step == 0 {
                queue.wait(out, "scales");
            }
            if step % 4 == 0 {
                ops(
                    out,
                    &format!(
                        "v_lshlrev_b32 v{scale}, 23, v{scale}
v_cmp_class_f32 vcc_lo, v{scale}, 0x240
v_cndmask_b32 v{other}, 0, s90, vcc_lo
v_or_b32 v{scale}, v{scale}, v{other}"
                    ),
                );
            }
            let word = self.word(slot, step / 2);
            if step % 2 == 0 {
                queue.wait(out, &format!("w{}", step / 2));
                exchange(out, word);
                both_halves(out, word, first, other);
            }
            let codes = [first, word][step % 2];
            ops(
                out,
                &format!(
                    "v_lshrrev_b32 v{value}, v{SHIFT}, v{codes}
v_lshlrev_b32 v{codes}, v{sign}, v{codes}
v_and_b32 v{value}, s84, v{value}
v_perm_b32 v{value}, s85, s86, v{value}
v_and_or_b32 v{value}, v{codes}, s87, v{value}
v_perm_b32 v{}, v{value}, v{value}, s89
v_perm_b32 v{value}, v{value}, v{value}, s88",
                    FREE[3]
                ),
            );
            weights(out, scale, false, step, false);
            products(out, queue, self.input(slot, step), step);
        }
    }

    // Q8_0: a signed byte times the FP16 scale of its 32 columns.
    fn bytes(self, out: &mut Source, queue: &mut LoadQueue, slot: usize) {
        queue.wait(out, "scales");
        for step in 0..8 {
            let word = self.word(slot, step);
            queue.wait(out, &format!("w{step}"));
            out.line(&format!("v_xor_b32 v{word}, s84, v{word}"));
            exchange(out, word);
            halves(out, word);
            weights(out, self.more(slot) + step / 4, true, step, false);
            products(out, queue, self.input(slot, step), step);
        }
    }

    // Q6_K: four low bits and two upper ones, times a signed multiplier of sixteen columns and the scale of 256.
    fn six_bits(self, out: &mut Source, queue: &mut LoadQueue, slot: usize) {
        queue.wait(out, "scales");
        let scale = self.more(slot);
        for part in 0..2 {
            let to = self.word(slot, 6 + part);
            out.line(&format!("v_cvt_f32_i32 v{to}, v{to}"));
            out.line(&format!(
                "v_fma_mix_f32 v{to}, v{scale}, v{to}, v{ZERO} op_sel_hi:[1,0,0]"
            ));
        }
        for step in 0..8 {
            let (half, own) = (step / 4, step % 4);
            let (low, upper) = (
                self.word(slot, 2 * half + own % 2),
                self.word(slot, 4 + half),
            );
            if own == 0 {
                for word in [4 + half, 2 * half, 2 * half + 1] {
                    queue.wait(out, &format!("w{word}"));
                    exchange(out, self.word(slot, word));
                }
            }
            self.code_of(out, low, own / 2, upper, 4 - 2 * own as i32);
            out.line(&format!("v_and_b32 v{0}, s89, v{0}", FREE[0]));
            halves(out, FREE[0]);
            weights(out, self.word(slot, 6 + half), false, step, false);
            products(out, queue, self.input(slot, step), step);
        }
    }

    /// The low or the high digits of `low` under the bits of `upper`, moved left by `by`. What lies above the code stays.
    fn code_of(self, out: &mut Source, low: usize, high: usize, upper: usize, by: i32) {
        let [to, digits, ..] = FREE;
        let mut from = [low, upper];
        if high == 1 {
            out.line(&format!("v_lshrrev_b32 v{digits}, 4, v{low}"));
            from[0] = digits;
        }
        if by != 0 {
            let (name, by) = if by > 0 {
                ("v_lshlrev_b32", by)
            } else {
                ("v_lshrrev_b32", -by)
            };
            out.line(&format!("{name} v{to}, {by}, v{upper}"));
            from[1] = to;
        }
        out.line(&format!("v_bfi_b32 v{to}, s84, v{}, v{}", from[0], from[1]));
    }

    // Q5_K and Q4_K: a code times its scale, less a minimum, rounded once. A lane computes both for one matrix row and one
    // step of each half.
    fn above_minimum(self, out: &mut Source, queue: &mut LoadQueue, slot: usize) {
        queue.wait(out, "scales");
        let [one, two, ..] = FREE;
        let head = self.more(slot);
        // The registers of the scales of the two halves, then those of the minimums.
        let [scales, minimums] = [[head + 1, head + 3], [head + 2, self.behind()]];
        ops(
            out,
            &format!(
                "v_lshrrev_b32 v{one}, 2, v{0}
v_lshrrev_b32 v{two}, 2, v{1}
v_and_b32 v{one}, s90, v{one}
v_and_b32 v{two}, s90, v{two}
v_lshrrev_b32 v{3}, 4, v{2}
v_and_or_b32 v{2}, v{2}, s84, v{one}
v_and_or_b32 v{3}, v{3}, s84, v{two}
v_and_b32 v{0}, s89, v{0}
v_and_b32 v{1}, s89, v{1}",
                scales[0], minimums[0], scales[1], minimums[1]
            ),
        );
        for (list, upper, sign) in [(scales, 0, ""), (minimums, 1, "-")] {
            for to in list {
                out.line(&format!("v_lshrrev_b32 v{to}, v{SHIFT}, v{to}"));
                out.line(&format!("v_cvt_f32_ubyte0 v{to}, v{to}"));
                out.line(&format!(
                    "v_fma_mix_f32 v{to}, {sign}v{head}, v{to}, v{ZERO} op_sel:[{upper},0,0] op_sel_hi:[1,0,0]"
                ));
            }
        }
        if self.code == 13 {
            queue.wait(out, "w4");
            exchange(out, self.word(slot, 4));
        }
        for step in 0..8 {
            let low = self.word(slot, step / 2);
            if step % 2 == 0 {
                queue.wait(out, &format!("w{}", step / 2));
                exchange(out, low);
            }
            if self.code == 13 {
                self.code_of(out, low, step % 2, self.word(slot, 4), 4 - step as i32);
                out.line(&format!("v_and_b32 v{one}, s91, v{one}"));
            } else if step % 2 == 0 {
                out.line(&format!("v_and_b32 v{one}, s84, v{low}"));
            } else {
                out.line(&format!("v_lshrrev_b32 v{one}, 4, v{low}"));
                out.line(&format!("v_and_b32 v{one}, s84, v{one}"));
            }
            halves(out, one);
            for (row, to) in WEIGHT.into_iter().enumerate() {
                out.line(&format!(
                    "v_mov_b32_dpp v{to}, v{} row_share:{} row_mask:0xf bank_mask:0xf",
                    minimums[step / 4],
                    4 * row + step % 4
                ));
            }
            weights(out, scales[step / 4], false, step, true);
            products(out, queue, self.input(slot, step), step);
        }
    }
}

// The five additions of the definition. After the addition at a distance both lanes of a pair hold the same value, so
// the lanes with that bit set can carry the sum of another row. At the end lane 8 r holds the sum of matrix row r.
fn reduce(out: &mut Source) {
    for row in 0..ROWS {
        out.line(&format!(
            "v_permlanex16_b32 v{}, v{}, s{CROSS}, s{}",
            8 + row,
            SUM + row,
            CROSS + 1
        ));
    }
    for row in (0..ROWS).step_by(2) {
        out.line(&format!(
            "v_dual_add_f32 v{0}, v{0}, v{1} :: v_dual_add_f32 v{2}, v{2}, v{3}",
            SUM + row,
            8 + row,
            SUM + row + 1,
            9 + row
        ));
    }
    let add = |out: &mut Source, sum: usize, distance: usize| {
        out.line(&format!(
            "v_add_f32_dpp v{sum}, v{sum}, v{sum} row_xmask:{distance} row_mask:0xf bank_mask:0xf"
        ));
    };
    for sum in [SUM, SUM + 1] {
        out.line(&format!(
            "v_cndmask_b32 v{sum}, v{sum}, v{}, s{UPPER}",
            sum + 2
        ));
        add(out, sum, 8);
    }
    out.line(&format!("v_cndmask_b32 v{SUM}, v{SUM}, v{}, s81", SUM + 1));
    for distance in [4, 2, 1] {
        add(out, SUM, distance);
    }
}

pub(super) fn load(out: &mut Source, kind: &str, to: usize, lane: usize, base: &str, at: usize) {
    let to = match kind {
        "dwordx4" => format!("v[{to}:{}]", to + 3),
        "dwordx2" => format!("v[{to}:{}]", to + 1),
        _ => format!("v{to}"),
    };
    let offset = if at == 0 {
        String::new()
    } else {
        format!(" offset:{at}")
    };
    out.line(&format!("global_load_{kind} {to}, v{lane}, {base}{offset}"));
}

// The feed-forward activation of the row sums in v{sum}, a sum in each active lane. The series
// serves tanh below 0.25 and the exponential the rest. A NaN stays a NaN. v{free} to v{free + 7}
// are overwritten.
pub(super) fn activation(out: &mut Source, sum: usize, free: usize) {
    let [zero, x, square, series, power, above, below, ratio] =
        std::array::from_fn(|i| format!("v{}", free + i));
    ops(
        out,
        &format!(
            "v_mov_b32 {zero}, 0
v_maximum_f32 v{sum}, v{sum}, {zero}
v_mul_f32 {x}, 0x3d800000, v{sum}
v_mul_f32 {power}, 0xc038aa3b, {x}
v_exp_f32 {power}, {power}
v_mul_f32 {square}, {x}, {x}
v_mov_b32 {series}, 0x3cb327a4
v_fma_f32 {series}, {series}, {square}, 0xbd5d0dd1
v_sub_f32 {above}, 1.0, {power}
v_add_f32 {below}, 1.0, {power}
v_rcp_f32 {below}, {below}
v_fma_f32 {series}, {series}, {square}, 0x3e088889
v_fma_f32 {series}, {series}, {square}, 0xbeaaaaab
v_fma_f32 {series}, {series}, {square}, 1.0
v_mul_f32 {series}, {series}, {x}
v_mul_f32 {ratio}, {above}, {below}
v_cmp_gt_f32 vcc_lo, 0x3e800000, {x}
v_cndmask_b32 v{sum}, {ratio}, {series}, vcc_lo
v_mul_f32 v{sum}, 0x41800000, v{sum}
v_mul_f32 v{sum}, v{sum}, v{sum}"
        ),
    );
}

pub(super) fn ops(out: &mut Source, body: &str) {
    for op in body.lines() {
        out.line(op);
    }
}
