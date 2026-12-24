// =============================================================================
// File: ends.rs
// Description: What a product over 16-bit codes makes of its sums while its lanes hold them: the attention's turned
//              planes, the gated branch's rows, or the residual stream and the codes of its next norm.
// Example: let kernel = pair_product(Target::Sm86, tile, 2048, PairEnd::Planes)?;
// =============================================================================

//! **Why here.** Between two products a row is turned, gated or normalised, and as a launch of its own each of these read
//! and wrote every sum in the card's memory. A warp holds blocks of 32 columns of its patches, which is all that a scale,
//! a pair of the rotary or a gate needs.
//!
//! **What a lane holds.** Of patch `4 j + t` the columns `16 h + 8 r + g` of its warp, with `t = lane % 4` and
//! `g = lane / 4`. Two lanes that share an even and an odd column trade one value: the even one then has both columns of
//! `r = 0`, the odd one those of `r = 1`, and either writes words.
//!
//! **The norm** divides a row by its root mean square, which no warp can know. The codes do not depend on it: they are
//! those of `x * gain`, scaled by their own largest value, and [`pair_scales`] takes the root into the scales behind the
//! launch, from the sums of squares that the blocks leave.

use std::f32::consts::LOG2_E;

use super::{PANEL_CODES, PANEL_PATCHES, PairTile, STAGE, VALUES_STAGE};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// The largest code, `127 * 256 + 127`: both of its signs cut into two signed bytes.
const MOST_CODE: f32 = 32_639.0;
/// Columns of one of the three planes, and of the residual stream.
pub const PLANE: u32 = 2048;
/// Pairs of a head that turn by the patch's line, as many as by its column.
const SECTION: u32 = 32;

/// What a product makes of its sums.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PairEnd {
    /// The sums, FP32, a line a patch.
    Sums,
    /// Of query, key and value one behind another: FP16 planes, the first two turned.
    Planes,
    /// Of the branch's two sides one behind another: `up * silu(gate)` as the next product's panels.
    Gate,
    /// Of the residual stream's update: the stream with it, and the panels of `stream * gain` for [`pair_scales`].
    Stream,
}

impl PairEnd {
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Sums => "sums",
            Self::Planes => "planes",
            Self::Gate => "gate",
            Self::Stream => "stream",
        }
    }

    /// Whether the lanes of a block of `tile` hold what this end needs: codes, whole blocks of 32 columns a warp; and the
    /// gate, both sides of its columns and room to trade them.
    pub(super) const fn suits(self, tile: PairTile) -> bool {
        let traded = 32 * tile.high * tile.warps * tile.wide * PANEL_PATCHES;
        match self {
            Self::Sums | Self::Planes => true,
            Self::Gate => {
                tile.high.is_multiple_of(2)
                    && tile.warps.is_multiple_of(2)
                    && tile.panels().is_multiple_of(2)
                    && traded <= tile.shared()
            }
            Self::Stream => tile.high.is_multiple_of(2),
        }
    }

    /// The pointers behind `weights` and `input`, and the words behind `rows` and `patches`.
    pub(super) const fn binds(self) -> [&'static [&'static str]; 2] {
        match self {
            Self::Sums | Self::Gate => [&["out"], &[]],
            Self::Planes => [&["out", "turns"], &["first", "across", "side", "apart"]],
            Self::Stream => [&["out", "stream", "gain", "squares"], &[]],
        }
    }
}

/// The lanes at the end of the loop.
pub(super) struct Held<'a> {
    pub sums: &'a [Vec<[Reg; 2]>],
    pub lane: Reg,
    pub warp: Reg,
    /// `lane % 4` and `lane / 4`.
    pub t: Reg,
    pub g: Reg,
    /// Sixteens of columns a warp, warps a block and panels of patches.
    pub high: u32,
    pub warps: u32,
    pub wide: u32,
    pub rows: Reg,
    pub patches: Reg,
    pub pointers: &'a [Reg],
    pub words: &'a [Reg],
}

fn word(k: &mut KernelBuilder) -> Reg {
    k.reg(RegClass::B32)
}

fn float(k: &mut KernelBuilder) -> Reg {
    k.reg(RegClass::F32)
}

fn wide(k: &mut KernelBuilder) -> Reg {
    k.reg(RegClass::B64)
}

/// `value` of the lane `over` away.
fn theirs(k: &mut KernelBuilder, value: Reg, over: u32) -> Reg {
    let [bits, other] = [0; 2].map(|_| word(k));
    let own = float(k);
    k.line(format!("mov.b32 {bits}, {value};"));
    k.line(format!(
        "shfl.sync.bfly.b32 {other}, {bits}, {over}, 0x1f, 0xffffffff;"
    ));
    k.line(format!("mov.b32 {own}, {other};"));
    own
}

/// The scale of a block whose largest magnitude is `most`, and what its values are multiplied by: a block below 2^-100 is
/// zeros, one without a finite magnitude has no number for a scale.
pub(crate) fn block_scales(k: &mut KernelBuilder, most: Reg) -> [Reg; 2] {
    let [scale, by] = [0; 2].map(|_| float(k));
    let p = k.reg(RegClass::Pred);
    let full = MOST_CODE.to_bits();
    k.line(format!("div.rn.f32 {scale}, {most}, 0f{full:08x};"));
    k.line(format!("div.rn.f32 {by}, 0f{full:08x}, {most};"));
    k.line(format!("setp.lt.f32 {p}, {most}, 0f0d800000;"));
    for reg in [scale, by] {
        k.line(format!("@{p} mov.b32 {reg}, 0f00000000;"));
    }
    k.line(format!("setp.geu.f32 {p}, {most}, 0f7f800000;"));
    k.line(format!("@{p} mov.b32 {scale}, 0f7fc00000;"));
    [scale, by]
}

/// The code of `value` in the low sixteen bits of the first word, its low byte there, and its high byte in the second
/// byte of the other: the last bits of the sum with `3 * 2^22` are the code, and 128 more round its high byte.
pub(crate) fn block_code(k: &mut KernelBuilder, value: Reg, by: Reg) -> [Reg; 2] {
    let near = float(k);
    let [code, rounded] = [0; 2].map(|_| word(k));
    k.line(format!("mul.rn.f32 {near}, {value}, {by};"));
    k.line(format!("add.rn.f32 {near}, {near}, 0f4b400000;"));
    k.line(format!("mov.b32 {code}, {near};"));
    k.line(format!("add.u32 {rounded}, {code}, 128;"));
    [code, rounded]
}

impl Held<'_> {
    /// The first patch of the block's rows, of this lane.
    fn first_patch(&self, k: &mut KernelBuilder) -> Reg {
        let own = word(k);
        k.line(format!("mov.u32 {own}, %ctaid.y;"));
        k.line(format!(
            "mad.lo.u32 {own}, {own}, {}, {};",
            self.wide * PANEL_PATCHES,
            self.t
        ));
        own
    }

    /// The first column of the warp's, `warps` of a block side by side and this one the `warp`-th of them.
    fn first_column(&self, k: &mut KernelBuilder, warp: Reg, warps: u32) -> Reg {
        let own = word(k);
        k.line(format!("mov.u32 {own}, %ctaid.x;"));
        k.line(format!("mad.lo.u32 {own}, {own}, {warps}, {warp};"));
        k.line(format!("mul.lo.u32 {own}, {own}, {};", 16 * self.high));
        own
    }

    /// The patch of group `j`, and whether there is one.
    fn patch(&self, k: &mut KernelBuilder, first: Reg, j: usize) -> (Reg, Reg) {
        let (own, has) = (word(k), k.reg(RegClass::Pred));
        k.line(format!("add.u32 {own}, {first}, {};", 4 * j));
        k.line(format!("setp.lt.u32 {has}, {own}, {};", self.patches));
        (own, has)
    }

    pub(super) fn end(&self, k: &mut KernelBuilder, end: PairEnd) -> Result<(), EmitError> {
        match end {
            PairEnd::Sums => self.lines(k),
            PairEnd::Planes => self.planes(k)?,
            PairEnd::Gate => self.gate(k),
            PairEnd::Stream => self.stream(k),
        }
        Ok(())
    }

    fn lines(&self, k: &mut KernelBuilder) {
        let (first, column) = (
            self.first_patch(k),
            self.first_column(k, self.warp, self.warps),
        );
        let bytes = word(k);
        k.line(format!("add.u32 {column}, {column}, {};", self.g));
        k.line(format!("mul.lo.u32 {bytes}, {}, 4;", self.rows));
        for (j, sums) in self.sums.iter().enumerate() {
            let (patch, has) = self.patch(k, first, j);
            let line = wide(k);
            k.line(format!(
                "mad.wide.u32 {line}, {patch}, {bytes}, {};",
                self.pointers[0]
            ));
            k.line(format!("mad.wide.u32 {line}, {column}, 4, {line};"));
            for (at, sum) in sums.iter().flatten().enumerate() {
                k.line(format!("@{has} st.global.f32 [{line}+{}], {sum};", 32 * at));
            }
        }
    }

    /// The two columns of a pair for this lane out of the values of `r = 0` and `r = 1`: the even one, then the odd one.
    fn pair(&self, k: &mut KernelBuilder, odd: Reg, [first, second]: [Reg; 2]) -> [Reg; 2] {
        let class = first.class();
        let [send, keep, even, other] = [0; 4].map(|_| k.reg(class));
        let name = if class == RegClass::F32 { "f32" } else { "b32" };
        k.line(format!("selp.{name} {send}, {first}, {second}, {odd};"));
        k.line(format!("selp.{name} {keep}, {second}, {first}, {odd};"));
        let got = if class == RegClass::F32 {
            theirs(k, send, 4)
        } else {
            let got = word(k);
            k.line(format!(
                "shfl.sync.bfly.b32 {got}, {send}, 4, 0x1f, 0xffffffff;"
            ));
            got
        };
        k.line(format!("selp.{name} {even}, {got}, {keep}, {odd};"));
        k.line(format!("selp.{name} {other}, {keep}, {got}, {odd};"));
        [even, other]
    }

    /// Whether the lane's columns are the odd ones, and `8 r + (g & 6)` of the pair it takes.
    fn parity(&self, k: &mut KernelBuilder) -> (Reg, Reg) {
        let (odd, one, pair) = (k.reg(RegClass::Pred), word(k), word(k));
        k.line(format!("and.b32 {one}, {}, 1;", self.g));
        k.line(format!("setp.ne.u32 {odd}, {one}, 0;"));
        k.line(format!("sub.u32 {pair}, {}, {one};", self.g));
        k.line(format!("mad.lo.u32 {pair}, {one}, 8, {pair};"));
        (odd, pair)
    }

    /// Bind `out` at the slice's line of the first plane, `turns` as a table of (cos, sin), the pairs of a head's first
    /// half for every line of patches, then its second half's for every column of them; the slice's first patch, the
    /// patches across (two or more), the sides of the table and `apart`, the lines from a plane to the next.
    fn planes(&self, k: &mut KernelBuilder) -> Result<(), EmitError> {
        let (&[out, table], &[slice, across, side, apart]) = (self.pointers, self.words) else {
            return Err(EmitError::BadOperand("pair product end"));
        };
        let (first, column) = (
            self.first_patch(k),
            self.first_column(k, self.warp, self.warps),
        );
        let (odd, pair) = self.parity(k);
        let [plane, inside, own, tmp] = [0; 4].map(|_| word(k));
        k.line(format!("shr.u32 {plane}, {column}, {};", PLANE.ilog2()));
        k.line(format!("and.b32 {inside}, {column}, {};", PLANE - 1));
        k.line(format!("add.u32 {inside}, {inside}, {pair};"));
        // the slice's line in the lane's plane, at the lane's pair
        k.line(format!("mul.lo.u32 {tmp}, {plane}, {apart};"));
        let to = wide(k);
        k.line(format!("mad.wide.u32 {to}, {tmp}, {}, {out};", 2 * PLANE));
        k.line(format!("mad.wide.u32 {to}, {inside}, 2, {to};"));
        // where the pair's angles begin: those of a line of patches, or of a column of them behind all the lines'
        let [by_column, straight] = [0; 2].map(|_| k.reg(RegClass::Pred));
        k.line(format!("bfe.u32 {tmp}, {inside}, 6, 1;"));
        k.line(format!("setp.ne.u32 {by_column}, {tmp}, 0;"));
        k.line(format!("mul.lo.u32 {tmp}, {tmp}, {side};"));
        k.line(format!("bfe.u32 {own}, {inside}, 1, 5;"));
        k.line(format!("mad.lo.u32 {own}, {tmp}, {SECTION}, {own};"));
        let angles = wide(k);
        k.line(format!("mad.wide.u32 {angles}, {own}, 8, {table};"));
        k.line(format!("setp.eq.u32 {straight}, {plane}, 2;"));
        // with `m` the least whole number above `2^32 / across`, or that itself, `n / across = n * m >> 32` below 2^16
        let share = word(k);
        k.line(format!("div.u32 {share}, 0xffffffff, {across};"));
        k.line(format!("add.u32 {share}, {share}, 1;"));
        for turned in [true, false] {
            if turned {
                k.line(format!("@{straight} bra.uni straight;"));
            } else {
                k.line("bra.uni done;");
                k.label("straight")?;
            }
            for (j, sums) in self.sums.iter().enumerate() {
                let (patch, has) = self.patch(k, first, j);
                let line = wide(k);
                k.line(format!(
                    "mad.wide.u32 {line}, {patch}, {}, {to};",
                    2 * PLANE
                ));
                let mut angle = None;
                if turned {
                    let [at, line, along] = [0; 3].map(|_| word(k));
                    let from = wide(k);
                    k.line(format!("add.u32 {at}, {patch}, {slice};"));
                    k.line(format!("mul.hi.u32 {line}, {at}, {share};"));
                    k.line(format!("mul.lo.u32 {along}, {line}, {across};"));
                    k.line(format!("sub.u32 {along}, {at}, {along};"));
                    k.line(format!("selp.b32 {at}, {along}, {line}, {by_column};"));
                    k.line(format!(
                        "mad.wide.u32 {from}, {at}, {}, {angles};",
                        8 * SECTION
                    ));
                    angle = Some(from);
                }
                for (h, &two) in sums.iter().enumerate() {
                    let mut two = self.pair(k, odd, two);
                    if let Some(from) = angle {
                        let [cos, sin] = [0; 2].map(|_| float(k));
                        // sixteen columns on are eight pairs
                        k.line(format!(
                            "@{has} ld.global.v2.f32 {{{cos}, {sin}}}, [{from}+{}];",
                            64 * h
                        ));
                        let [left, right, part] = [0; 3].map(|_| float(k));
                        k.line(format!("mul.rn.f32 {part}, {}, {sin};", two[1]));
                        k.line(format!("neg.f32 {part}, {part};"));
                        k.line(format!("fma.rn.f32 {left}, {}, {cos}, {part};", two[0]));
                        k.line(format!("mul.rn.f32 {part}, {}, {sin};", two[0]));
                        k.line(format!("fma.rn.f32 {right}, {}, {cos}, {part};", two[1]));
                        two = [left, right];
                    }
                    let both = word(k);
                    k.line(format!("cvt.rn.f16x2.f32 {both}, {}, {};", two[1], two[0]));
                    k.line(format!("@{has} st.global.b32 [{line}+{}], {both};", 32 * h));
                }
            }
        }
        k.label("done")?;
        Ok(())
    }

    /// The largest magnitude of a block's four values here and of those of the lanes that share the patch.
    fn most(k: &mut KernelBuilder, values: [Reg; 4]) -> Reg {
        let [most, other] = [0; 2].map(|_| float(k));
        k.line(format!("abs.f32 {most}, {};", values[0]));
        for value in &values[1..] {
            k.line(format!("abs.f32 {other}, {value};"));
            k.line(format!("max.NaN.f32 {most}, {most}, {other};"));
        }
        for over in [4, 8, 16] {
            let other = theirs(k, most, over);
            k.line(format!("max.NaN.f32 {most}, {most}, {other};"));
        }
        most
    }

    /// A block's codes and scale into a panel: `values` its columns `16 h + 8 r + g`, `h` first.
    fn codes(
        &self,
        k: &mut KernelBuilder,
        places: &Places,
        block: &Place,
        i: u32,
        values: [Reg; 4],
    ) {
        let most = Self::most(k, values);
        let [scale, by] = block_scales(k, most);
        let codes = values.map(|value| block_code(k, value, by));
        // for either `r` the high bytes of both sixteens of columns, then their low bytes
        let packed = [0, 1].map(|r: usize| {
            let [near, far] = [codes[r], codes[2 + r]];
            let [high, low, both] = [0; 3].map(|_| word(k));
            k.line(format!("prmt.b32 {high}, {}, {}, 0x51;", near[1], far[1]));
            k.line(format!("prmt.b32 {low}, {}, {}, 0x40;", near[0], far[0]));
            k.line(format!("prmt.b32 {both}, {high}, {low}, 0x5410;"));
            both
        });
        let [even, odd] = self.pair(k, places.odd, packed);
        for (part, pick) in [(0, "0x5410"), (STAGE, "0x7632")] {
            let own = word(k);
            k.line(format!("prmt.b32 {own}, {even}, {odd}, {pick};"));
            k.line(format!(
                "st.global.b32 [{}+{}], {own};",
                block.codes,
                8 * STAGE * i + part
            ));
        }
        k.line(format!(
            "@{} st.global.f32 [{}+{}], {scale};",
            places.first,
            block.scale,
            32 * i
        ));
    }

    /// Where the panels `panels` of patches behind the block's `panel`-th hold the lane's codes, `stages` of them a panel,
    /// the lane's columns from `column` on and `down` groups of patches into the first.
    fn places(
        &self,
        k: &mut KernelBuilder,
        out: Reg,
        [panel, stages, column, down]: [Reg; 4],
        panels: u32,
    ) -> Places {
        let (odd, _) = self.parity(k);
        let first = k.reg(RegClass::Pred);
        k.line(format!("setp.eq.u32 {first}, {}, 0;", self.g));
        let [within, tmp, two] = [0; 3].map(|_| word(k));
        // `128 t`, and the word of a piece: `2 r + g / 4`
        k.line(format!("shr.u32 {within}, {}, 2;", self.g));
        k.line(format!("and.b32 {tmp}, {}, 1;", self.g));
        k.line(format!("mad.lo.u32 {within}, {tmp}, 2, {within};"));
        k.line(format!("mul.lo.u32 {within}, {within}, 4;"));
        k.line(format!(
            "mad.lo.u32 {within}, {}, {}, {within};",
            self.t,
            2 * STAGE
        ));
        k.line(format!(
            "mad.lo.u32 {within}, {down}, {}, {within};",
            8 * STAGE
        ));
        k.line(format!("bfe.u32 {two}, {}, 1, 1;", self.g));
        let at = (0..panels)
            .map(|p| {
                (0..self.high / 2)
                    .map(|b| {
                        let [stage, block, piece] = [0; 3].map(|_| word(k));
                        let [codes, scale] = [0; 2].map(|_| wide(k));
                        k.line(format!("add.u32 {block}, {column}, {};", 32 * b));
                        k.line(format!("shr.u32 {stage}, {block}, {};", STAGE.ilog2()));
                        k.line(format!("bfe.u32 {block}, {block}, 5, 1;"));
                        k.line(format!("add.u32 {tmp}, {panel}, {p};"));
                        k.line(format!("mad.lo.u32 {stage}, {tmp}, {stages}, {stage};"));
                        k.line(format!(
                            "mad.wide.u32 {scale}, {stage}, {VALUES_STAGE}, {out};"
                        ));
                        k.line(format!("mad.lo.u32 {piece}, {block}, 2, {two};"));
                        k.line(format!("xor.b32 {piece}, {piece}, {};", self.t));
                        k.line(format!("mad.lo.u32 {piece}, {piece}, 16, {within};"));
                        k.line(format!("mad.wide.u32 {codes}, {piece}, 1, {scale};"));
                        k.line(format!("mul.lo.u32 {block}, {block}, 4;"));
                        k.line(format!("mad.lo.u32 {block}, {}, 8, {block};", self.t));
                        k.line(format!("mad.lo.u32 {block}, {down}, 32, {block};"));
                        k.line(format!("add.u32 {block}, {block}, {PANEL_CODES};"));
                        k.line(format!("mad.wide.u32 {scale}, {block}, 1, {scale};"));
                        Place { codes, scale }
                    })
                    .collect()
            })
            .collect();
        Places { odd, first, at }
    }

    /// Half the block's warps hold `up` and half `gate` of the same columns. A warp and its other half trade half of their
    /// patches through shared memory, so both have work.
    fn gate(&self, k: &mut KernelBuilder) {
        let half = self.warps / 2;
        let groups = self.sums.len() / 2;
        let each = groups * self.sums[0].len() / 2;
        let is_up = k.reg(RegClass::Pred);
        let [slot, panel, stages, down, tmp] = [0; 5].map(|_| word(k));
        k.line(format!("setp.lt.u32 {is_up}, {}, {half};", self.warp));
        k.line(format!("and.b32 {slot}, {}, {};", self.warp, half - 1));
        // where a warp's own patches begin: with the block's first group or with its middle one
        let (whole, rest) = (groups as u32 / 16, groups as u32 % 16);
        k.line(format!("mov.u32 {panel}, %ctaid.y;"));
        k.line(format!("mul.lo.u32 {panel}, {panel}, {};", self.wide));
        k.line(format!("@!{is_up} add.u32 {panel}, {panel}, {whole};"));
        k.line(format!("selp.b32 {down}, 0, {rest}, {is_up};"));
        k.line(format!(
            "shr.u32 {stages}, {}, {};",
            self.rows,
            STAGE.ilog2() + 1
        ));
        let column = self.first_column(k, slot, half);
        let places = self.places(
            k,
            self.pointers[0],
            [panel, stages, column, down],
            groups.div_ceil(16) as u32,
        );
        // sixteen bytes a lane, a group of patches and sixteen columns times two behind one another
        let region = (each * 32 * 16) as u32;
        let [own, other] = [0; 2].map(|_| word(k));
        k.line(format!("mov.u32 {tmp}, smem;"));
        k.line(format!("mad.lo.u32 {tmp}, {}, 16, {tmp};", self.lane));
        k.line(format!("mad.lo.u32 {own}, {}, {region}, {tmp};", self.warp));
        k.line(format!("xor.b32 {other}, {}, {half};", self.warp));
        k.line(format!("mad.lo.u32 {other}, {other}, {region}, {tmp};"));
        k.line("bar.sync 0;");
        let fours: Vec<[Reg; 4]> = self
            .sums
            .iter()
            .flat_map(|sums| {
                sums.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|two| [two[0][0], two[0][1], two[1][0], two[1][1]])
            })
            .collect();
        for i in 0..each {
            let send = [0, 1, 2, 3].map(|n: usize| {
                let own = float(k);
                k.line(format!(
                    "selp.f32 {own}, {}, {}, {is_up};",
                    fours[each + i][n],
                    fours[i][n]
                ));
                own
            });
            k.line(format!(
                "st.shared.v4.f32 [{own}+{}], {{{}, {}, {}, {}}};",
                512 * i,
                send[0],
                send[1],
                send[2],
                send[3]
            ));
        }
        k.line("bar.sync 0;");
        let blocks = self.sums[0].len() / 2;
        for i in 0..each {
            let got = [0; 4].map(|_| float(k));
            k.line(format!(
                "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{other}+{}];",
                got[0],
                got[1],
                got[2],
                got[3],
                512 * i
            ));
            let values = [0, 1, 2, 3].map(|n: usize| {
                let [kept, up, gate, below] = [0; 4].map(|_| float(k));
                k.line(format!(
                    "selp.f32 {kept}, {}, {}, {is_up};",
                    fours[i][n],
                    fours[each + i][n]
                ));
                k.line(format!("selp.f32 {up}, {kept}, {}, {is_up};", got[n]));
                k.line(format!("selp.f32 {gate}, {}, {kept}, {is_up};", got[n]));
                k.line(format!(
                    "mul.rn.f32 {below}, {gate}, 0f{:08x};",
                    (-LOG2_E).to_bits()
                ));
                k.line(format!("ex2.approx.ftz.f32 {below}, {below};"));
                k.line(format!("add.rn.f32 {below}, {below}, 0f3f800000;"));
                k.line(format!("rcp.rn.f32 {below}, {below};"));
                k.line(format!("mul.rn.f32 {up}, {up}, {gate};"));
                k.line(format!("mul.rn.f32 {up}, {up}, {below};"));
                up
            });
            let (group, block) = (i / blocks, i % blocks);
            self.codes(
                k,
                &places,
                &places.at[group / 16][block],
                group as u32 % 16,
                values,
            );
        }
    }

    /// Bind `out`, `stream` at the slice's line, `gain` and `squares`, a line of a value a block of columns for each patch.
    fn stream(&self, k: &mut KernelBuilder) {
        let &[out, stream, gain, squares] = self.pointers else {
            return;
        };
        let (first, column) = (
            self.first_patch(k),
            self.first_column(k, self.warp, self.warps),
        );
        let [panel, stages, none, bytes, own] = [0; 5].map(|_| word(k));
        k.line(format!("mov.u32 {panel}, %ctaid.y;"));
        k.line(format!("mul.lo.u32 {panel}, {panel}, {};", self.wide));
        k.line(format!(
            "shr.u32 {stages}, {}, {};",
            self.rows,
            STAGE.ilog2()
        ));
        k.line(format!("mov.u32 {none}, 0;"));
        let places = self.places(k, out, [panel, stages, column, none], self.wide);
        let [lines, gains, sides] = [0; 3].map(|_| wide(k));
        k.line(format!("shr.u32 {own}, {column}, 5;"));
        k.line(format!("mad.wide.u32 {sides}, {own}, 4, {squares};"));
        k.line(format!("add.u32 {own}, {column}, {};", self.g));
        k.line(format!("mad.wide.u32 {lines}, {own}, 4, {stream};"));
        k.line(format!("mad.wide.u32 {gains}, {own}, 4, {gain};"));
        k.line(format!("mul.lo.u32 {bytes}, {}, 4;", self.rows));
        let gains: Vec<Reg> = (0..2 * self.high)
            .map(|at| {
                let own = float(k);
                k.line(format!("ld.global.f32 {own}, [{gains}+{}];", 32 * at));
                own
            })
            .collect();
        for (j, sums) in self.sums.iter().enumerate() {
            let (patch, has) = self.patch(k, first, j);
            let [line, side] = [0; 2].map(|_| wide(k));
            k.line(format!("mad.wide.u32 {line}, {patch}, {bytes}, {lines};"));
            k.line(format!("shr.u32 {own}, {bytes}, 5;"));
            k.line(format!("mad.wide.u32 {side}, {patch}, {own}, {sides};"));
            let both = k.reg(RegClass::Pred);
            k.line(format!("and.pred {both}, {has}, {};", places.first));
            for (b, two) in sums.as_chunks::<2>().0.iter().enumerate() {
                let values = [two[0][0], two[0][1], two[1][0], two[1][1]];
                let total = float(k);
                for (n, value) in values.iter().enumerate() {
                    let before = float(k);
                    let at = 32 * (4 * b + n);
                    k.line(format!("mov.b32 {before}, 0f00000000;"));
                    k.line(format!("@{has} ld.global.f32 {before}, [{line}+{at}];"));
                    k.line(format!("add.rn.f32 {value}, {before}, {value};"));
                    k.line(format!("@{has} st.global.f32 [{line}+{at}], {value};"));
                    if n == 0 {
                        k.line(format!("mul.rn.f32 {total}, {value}, {value};"));
                    } else {
                        k.line(format!("fma.rn.f32 {total}, {value}, {value}, {total};"));
                    }
                    k.line(format!(
                        "mul.rn.f32 {value}, {value}, {};",
                        gains[4 * b + n]
                    ));
                }
                for over in [4, 8, 16] {
                    let other = theirs(k, total, over);
                    k.line(format!("add.rn.f32 {total}, {total}, {other};"));
                }
                k.line(format!(
                    "@{both} st.global.f32 [{side}+{}], {total};",
                    4 * b
                ));
                self.codes(k, &places, &places.at[j / 16][b], j as u32 % 16, values);
            }
        }
    }
}

/// Where a lane's codes and its patches' scale of a block of columns lie for the first group of a panel.
struct Place {
    codes: Reg,
    scale: Reg,
}

struct Places {
    odd: Reg,
    /// The lane that writes the scale of a patch.
    first: Reg,
    /// By panel and block.
    at: Vec<Vec<Place>>,
}

/// The launch of [`pair_scales`] over `patches`.
#[must_use]
pub fn scales_grid(patches: u32) -> Option<LaunchConfig> {
    (patches > 0).then_some(LaunchConfig {
        grid: [patches.div_ceil(PANEL_PATCHES), 1, 1],
        block: [32, PANEL_PATCHES / 32, 1],
        dynamic_shared_bytes: 0,
    })
}

/// **The root mean square of every row into the scales of its codes**, behind a product with [`PairEnd::Stream`] over
/// [`PLANE`] columns: `scale / sqrt(mean(x * x) + epsilon)`, a row's squares summed four blocks at a time in order. Bind
/// `squares`, `panels`, the patches and the epsilon's bits.
/// # Errors
/// Invalid PTX.
pub fn pair_scales(target: Target) -> Result<PtxKernel, EmitError> {
    let mut builder = KernelBuilder::new(target, "nano_pair_scales")?;
    let k = &mut builder;
    k.exact_block([32, PANEL_PATCHES / 32, 1])?;
    k.param("squares", ArgKind::Ptr)?;
    k.param("panels", ArgKind::Ptr)?;
    k.param("patches", ArgKind::U32)?;
    k.param("epsilon", ArgKind::U32)?;
    let [squares, panels] = [k.ld_param("squares")?, k.ld_param("panels")?];
    let [patches, epsilon] = [k.ld_param("patches")?, k.ld_param("epsilon")?];
    let [thread, panel, patch] = [0; 3].map(|_| word(k));
    let has = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {patch}, %tid.x;"));
    k.line(format!("mov.u32 {thread}, %tid.y;"));
    k.line(format!("mad.lo.u32 {thread}, {thread}, 32, {patch};"));
    k.line(format!("mov.u32 {panel}, %ctaid.x;"));
    k.line(format!(
        "mad.lo.u32 {patch}, {panel}, {PANEL_PATCHES}, {thread};"
    ));
    k.line(format!("setp.lt.u32 {has}, {patch}, {patches};"));
    let [from, to] = [0; 2].map(|_| wide(k));
    let blocks = PLANE / 32;
    k.line(format!(
        "mad.wide.u32 {from}, {patch}, {}, {squares};",
        4 * blocks
    ));
    let totals = [0; 4].map(|_| float(k));
    for at in 0..blocks / 4 {
        let four = if at == 0 {
            totals
        } else {
            [0; 4].map(|_| float(k))
        };
        k.line(format!(
            "@{has} ld.global.v4.f32 {{{}, {}, {}, {}}}, [{from}+{}];",
            four[0],
            four[1],
            four[2],
            four[3],
            16 * at
        ));
        if at > 0 {
            for (total, own) in totals.iter().zip(four) {
                k.line(format!("add.rn.f32 {total}, {total}, {own};"));
            }
        }
    }
    let [a, b, c, d] = totals;
    k.line(format!("add.rn.f32 {a}, {a}, {b};"));
    k.line(format!("add.rn.f32 {c}, {c}, {d};"));
    k.line(format!("add.rn.f32 {a}, {a}, {c};"));
    let [least, inverse] = [0; 2].map(|_| float(k));
    k.line(format!("mov.b32 {least}, {epsilon};"));
    // the columns are a power of two, so their inverse is exact
    let mean = (1.0 / PLANE as f32).to_bits();
    k.line(format!("fma.rn.f32 {inverse}, {a}, 0f{mean:08x}, {least};"));
    k.line(format!("sqrt.rn.f32 {inverse}, {inverse};"));
    k.line(format!("div.rn.f32 {inverse}, 0f3f800000, {inverse};"));
    let stages = PLANE / STAGE;
    k.line(format!(
        "mad.wide.u32 {to}, {panel}, {}, {panels};",
        stages * VALUES_STAGE
    ));
    k.line(format!("mad.wide.u32 {to}, {thread}, 8, {to};"));
    for stage in 0..stages {
        let two = [0; 2].map(|_| float(k));
        let at = stage * VALUES_STAGE + PANEL_CODES;
        k.line(format!(
            "@{has} ld.global.v2.f32 {{{}, {}}}, [{to}+{at}];",
            two[0], two[1]
        ));
        for own in two {
            k.line(format!("mul.rn.f32 {own}, {own}, {inverse};"));
        }
        k.line(format!(
            "@{has} st.global.v2.f32 [{to}+{at}], {{{}, {}}};",
            two[0], two[1]
        ));
    }
    k.line("ret;");
    builder.finish()
}
