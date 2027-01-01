// =============================================================================
// File: numbers.rs
// Description: The job of a Nano chain that multiplies 32 rows of a `BF16` or `MXFP4` matrix by a pass's rows as they are, without codes.
// Example: numbers::product(k, &frame, TileKind::Bf16)?;
// =============================================================================

//! **What the sum of a product is.** Every weight of `BF16` and of `MXFP4` is an `f32` without a loss, and so is every value of the
//! rows. The columns of a matrix row go to four chains by turns of four: column `c` to chain `c / 4 % 4`. A chain starts at
//! `+0.0` and takes its columns in ascending order, `acc = fma(w, x, acc)`, rounded once a column to the nearest even. The sum is
//! `(q0 + q1) + (q2 + q3)`. No step depends on the rows beside one, on how many there are or on where the job reads them, so a
//! row has the same bits in every pass.
//!
//! A lane has a chain of two matrix rows, for all rows of the pass: the columns of a tile lie by lanes as the matrix unit takes
//! them ([`super::arrange`]), and one layout of `MXFP4` serves both forms of the rows.

use super::product::{Begun, TILE_FP4, leave};
use super::*;

/// The tiles that a warp asks for at once: two such spans are on their way.
const SPAN: usize = 2;
/// The columns of a tile that a lane has.
const OWN: usize = 8;
/// The bytes of a lane in a tile.
pub(super) const LANE_BF16: usize = 32;
const LANE_FP4: usize = 8;
/// The rows of the pass that are read together. A pass ends in front of the first group that it does not reach.
const TAKEN: [(usize, usize); 12] = [
    (0, 1),
    (1, 1),
    (2, 1),
    (3, 1),
    (4, 2),
    (6, 2),
    (8, 4),
    (12, 4),
    (16, 4),
    (20, 4),
    (24, 4),
    (28, 4),
];
const _: () = {
    let (mut next, mut i) = (0, 0);
    while i < TAKEN.len() {
        assert!(TAKEN[i].0 == next && next / GROUP == (next + TAKEN[i].1 - 1) / GROUP);
        next += TAKEN[i].1;
        i += 1;
    }
    assert!(next == MOST_ROWS);
};

/// What a lane holds of a tile: its weights as they lie on the card, the exponents of its two rows' scales, and the first row's
/// values.
struct Held {
    words: Vec<Reg>,
    scales: Vec<Reg>,
    first: [Reg; OWN],
}

impl Held {
    fn new(k: &mut KernelBuilder, kind: TileKind) -> Self {
        let fp4 = kind == TileKind::Fp4;
        let mut words = |count: usize| (0..count).map(|_| k.reg(RegClass::B32)).collect();
        Self {
            words: words(if fp4 { 2 } else { 8 }),
            scales: words(if fp4 { 2 } else { 0 }),
            first: regs(k, RegClass::F32),
        }
    }

    fn take(&self, k: &mut KernelBuilder, next: &Self) {
        let words = self.words.iter().zip(&next.words);
        for (to, from) in words.chain(self.scales.iter().zip(&next.scales)) {
            put!(k, "mov.b32 {to}, {from};");
        }
        for (to, from) in self.first.iter().zip(&next.first) {
            put!(k, "mov.f32 {to}, {from};");
        }
    }

    /// The weights of the lane's two matrix rows, by column.
    fn weights(&self, k: &mut KernelBuilder) -> [[Reg; OWN]; 2] {
        let to: [[Reg; OWN]; 2] = std::array::from_fn(|_| regs(k, RegClass::F32));
        if self.scales.is_empty() {
            for (half, own) in to.iter().enumerate() {
                for (i, to) in own.iter().enumerate() {
                    // four numbers of a row, four of the other, then the same of the tile's second half
                    let word = self.words[i / 4 * 4 + 2 * half + i % 4 / 2];
                    let bits = k.reg(RegClass::B32);
                    if i % 2 == 0 {
                        put!(k, "shl.b32 {bits}, {word}, 16;");
                    } else {
                        put!(k, "and.b32 {bits}, {word}, 0xffff0000;");
                    }
                    put!(k, "mov.b32 {to}, {bits};");
                }
            }
            return to;
        }
        for (half, (own, &scale)) in to.iter().zip(&self.scales).enumerate() {
            // two to the power of the block's exponent less 127, which is below the normal numbers where the exponent is zero
            let by = k.reg(RegClass::F32);
            let [bits, least] = regs(k, RegClass::B32);
            let zero = k.reg(RegClass::Pred);
            put!(k, "shl.b32 {bits}, {scale}, 23;");
            put!(k, "setp.eq.u32 {zero}, {scale}, 0;");
            put!(k, "mov.u32 {least}, 0x00400000;");
            put!(k, "selp.b32 {bits}, {least}, {bits}, {zero};");
            put!(k, "mov.b32 {by}, {bits};");
            for (i, to) in own.iter().enumerate() {
                // The three low bits of a code are an exponent of two bits and one of the fraction. In front of an `f32`'s fraction
                // they are the value times 2^-126, and that of an exponent of zero too.
                let at = 4 * (4 * half + i % 4);
                let word = self.words[i / 4];
                let [size, sign] = regs(k, RegClass::B32);
                if at <= 22 {
                    put!(k, "shl.b32 {size}, {word}, {};", 22 - at);
                } else {
                    put!(k, "shr.u32 {size}, {word}, {};", at - 22);
                }
                put!(k, "and.b32 {size}, {size}, 0x01c00000;");
                put!(k, "shl.b32 {sign}, {word}, {};", 28 - at);
                put!(k, "and.b32 {sign}, {sign}, 0x80000000;");
                put!(k, "or.b32 {size}, {size}, {sign};");
                put!(k, "mov.b32 {to}, {size};");
                put!(k, "mul.rn.f32 {to}, {to}, 0f7E800000;");
                put!(k, "mul.rn.f32 {to}, {to}, {by};");
            }
        }
        to
    }
}

/// Ask for a lane's values of a row in a tile: four neighbours of each of its halves.
fn values(k: &mut KernelBuilder, to: &[Reg; OWN], from: Reg, far: usize) {
    for (half, four) in to.as_chunks::<4>().0.iter().enumerate() {
        let [a, b, c, d] = four;
        put!(
            k,
            "ld.global.v4.f32 {{{a}, {b}, {c}, {d}}}, [{from}+{}];",
            far + 64 * half
        );
    }
}

pub(super) fn product(k: &mut KernelBuilder, at: &Frame, kind: TileKind) -> Result<(), EmitError> {
    let fp4 = kind == TileKind::Fp4;
    let form = RowForm::Numbers;
    let begun = Begun::of(k, at, kind)?;
    let Begun {
        name,
        weights,
        unit,
        codes,
        codes_step,
        spans,
        side,
        quarter,
        rows,
        ..
    } = begun;
    let tile = step(k, weights, at.warp, unit);
    let own = place(k, tile, at.lane, if fp4 { LANE_FP4 } else { LANE_BF16 });
    let exponents = place(k, tile, side, 1);
    let read = place(k, codes, quarter, 16);
    let groups: [Reg; MOST_ROWS / GROUP] = std::array::from_fn(|group| {
        let far = k.reg(RegClass::B64);
        put!(k, "mul.wide.u32 {far}, {codes_step}, {group};");
        far
    });
    let sums: [[Reg; MOST_ROWS]; 2] = std::array::from_fn(|_| regs(k, RegClass::F32));
    for sum in sums.iter().flatten() {
        put!(k, "mov.f32 {sum}, 0f00000000;");
    }
    let [now, next]: [Vec<Held>; 2] =
        std::array::from_fn(|_| (0..SPAN).map(|_| Held::new(k, kind)).collect());
    let ask = |k: &mut KernelBuilder| {
        for (i, held) in next.iter().enumerate() {
            for (part, words) in held.words.chunks(4).enumerate() {
                let list = words.iter().map(Reg::to_string).collect::<Vec<_>>();
                put!(
                    k,
                    "ld.global.v{}.b32 {{{}}}, [{own}+{}];",
                    list.len(),
                    list.join(", "),
                    i * kind.bytes() + 16 * part
                );
            }
            for (half, scale) in held.scales.iter().enumerate() {
                // the scales of a tile stand behind its codes
                let far = i * TILE_FP4 + 16 * TILE / 2 + 8 * half;
                put!(k, "ld.global.u8 {scale}, [{exponents}+{far}];");
            }
            values(k, &held.first, read, i * form.tile());
        }
        for (pointer, by) in [
            (own, SPAN * kind.bytes()),
            (exponents, SPAN * kind.bytes()),
            (read, SPAN * form.tile()),
        ] {
            put!(k, "add.u64 {pointer}, {pointer}, {by};");
        }
    };
    let left = k.reg(RegClass::B32);
    let test = k.reg(RegClass::Pred);
    // where the span lies that is multiplied: the pointers are one or two further on
    let start = k.reg(RegClass::B64);
    put!(k, "mul.lo.u32 {left}, {spans}, {};", 4 / SPAN);
    put!(k, "mov.b64 {start}, {read};");
    ask(k);
    k.label(&format!("spans_{name}"))?;
    for (now, next) in now.iter().zip(&next) {
        now.take(k, next);
    }
    put!(k, "setp.le.u32 {test}, {left}, 1;");
    put!(k, "@{test} bra.uni asked_{name};");
    ask(k);
    k.label(&format!("asked_{name}"))?;
    for (i, held) in now.iter().enumerate() {
        let weights = held.weights(k);
        for (first, count) in TAKEN {
            let values: Vec<[Reg; OWN]> = if first == 0 {
                vec![held.first]
            } else {
                put!(k, "setp.le.u32 {test}, {rows}, {first};");
                put!(k, "@{test} bra.uni taken_{name}_{i};");
                let from = k.reg(RegClass::B64);
                put!(k, "add.u64 {from}, {start}, {};", groups[first / GROUP]);
                (first..first + count)
                    .map(|row| {
                        let own = regs(k, RegClass::F32);
                        values(k, &own, from, i * form.tile() + row % GROUP * form.cell());
                        own
                    })
                    .collect()
            };
            for (row, values) in (first..).zip(&values) {
                for (weights, sums) in weights.iter().zip(&sums) {
                    let sum = sums[row];
                    for (weight, value) in weights.iter().zip(values) {
                        put!(k, "fma.rn.f32 {sum}, {weight}, {value}, {sum};");
                    }
                }
            }
        }
        k.label(&format!("taken_{name}_{i}"))?;
    }
    put!(k, "add.u64 {start}, {start}, {};", SPAN * form.tile());
    put!(k, "sub.u32 {left}, {left}, 1;");
    put!(k, "setp.ne.u32 {test}, {left}, 0;");
    put!(k, "@{test} bra.uni spans_{name};");

    // the four chains of a row, then to every lane the two input rows of its quarter
    let out: Vec<[Reg; 4]> = (0..MOST_ROWS / GROUP)
        .map(|_| regs(k, RegClass::F32))
        .collect();
    for to in out.iter().flatten() {
        put!(k, "mov.f32 {to}, 0f00000000;");
    }
    let of_quarter: [Reg; 3] = regs(k, RegClass::Pred);
    for (i, is) in of_quarter.iter().enumerate() {
        put!(k, "setp.eq.u32 {is}, {quarter}, {i};");
    }
    let other = k.reg(RegClass::F32);
    for (group, out) in out.iter().enumerate() {
        if group > 0 {
            put!(k, "setp.le.u32 {test}, {rows}, {};", group * GROUP);
            put!(k, "@{test} bra.uni joined_{name};");
        }
        for (half, sums) in sums.iter().enumerate() {
            let sums = &sums[group * GROUP..][..GROUP];
            for sum in sums {
                for distance in [1, 2] {
                    put!(
                        k,
                        "shfl.sync.bfly.b32 {other}, {sum}, {distance}, 0x1f, 0xffffffff;"
                    );
                    put!(k, "add.rn.f32 {sum}, {sum}, {other};");
                }
            }
            for second in 0..2 {
                let to = out[2 * half + second];
                put!(k, "mov.f32 {to}, {};", sums[6 + second]);
                for (i, is) in of_quarter.iter().enumerate() {
                    put!(k, "selp.f32 {to}, {}, {to}, {is};", sums[2 * i + second]);
                }
            }
        }
    }
    k.label(&format!("joined_{name}"))?;
    leave(k, at, kind, &begun, &out, false)
}
