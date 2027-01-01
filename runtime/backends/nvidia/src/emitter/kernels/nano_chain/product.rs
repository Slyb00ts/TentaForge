// =============================================================================
// File: product.rs
// Description: The job of a Nano chain that multiplies 32 rows of a matrix by a pass's rows, and the one that finds a row's best word.
// Example: product(k, &frame, true)?;
// =============================================================================

//! A warp has sixteen rows and reads their tiles one behind another. It asks for a span of four tiles while it multiplies the
//! one before, so two spans are on their way. The rows of the pass come in groups of eight, and all groups multiply a tile
//! that was read once.

use super::super::elementwise::emit_exp_of_number;
use super::super::mxfp4_gemm_s8::{decode_paired, int8_tables, mask_sources};
use super::*;

/// The tiles that a warp asks for at once.
const SPAN: usize = 4;
/// The bytes of a tile and its rows' scales, by encoding. Those of a span of `Q8_0` lie behind its codes
/// ([`super::super::nemochonk::int8::int8_threads`] lays it).
const TILE_Q8: usize = CODES_Q8 + 32;
const CODES_Q8: usize = 512;
pub(super) const TILE_FP4: usize = 256 + 16;
const TILE_BF16: usize = 2 * 16 * TILE;

/// What the tiles of a matrix hold, 16 rows of 32 columns each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TileKind {
    Q8,
    Fp4,
    Bf16,
}

impl TileKind {
    /// The bytes of a tile with its rows' scales.
    #[must_use]
    pub const fn bytes(self) -> usize {
        match self {
            Self::Q8 => TILE_Q8,
            Self::Fp4 => TILE_FP4,
            Self::Bf16 => TILE_BF16,
        }
    }

    /// The job that multiplies such a matrix.
    #[cfg(any(test, target_os = "linux", target_os = "windows"))]
    pub(super) const fn op(self) -> Op {
        match self {
            Self::Q8 => Op::ProductQ8,
            Self::Fp4 => Op::ProductFp4,
            Self::Bf16 => Op::ProductBf16,
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Q8 => "q8",
            Self::Fp4 => "fp4",
            Self::Bf16 => "bf16",
        }
    }
}
/// The number whose last bits are a sum's: a whole number added to its bits is added to its value.
const ADDEND: u32 = 0x4b40_0000;

/// What a warp holds of a tile until it is multiplied.
struct Tile {
    /// The weights as they lie on the card, four words or two.
    words: Vec<Reg>,
    /// The scales of row `g` and `g + 8` as they lie there: halves of one word, or two exponents.
    rows: Vec<Reg>,
    /// The first group's codes and scales.
    codes: [Reg; 4],
    scales: [Reg; 2],
}

/// What every product begins with.
pub(super) struct Begun {
    pub name: &'static str,
    /// The matrix at the job's first tile, behind the expert that a pick names, and the bytes between two warps' tiles.
    pub weights: Reg,
    pub unit: Reg,
    /// The rows of the pass at their first tile, with their scales, and the bytes from one group of them to the next.
    pub codes: Reg,
    pub scales: Reg,
    pub codes_step: Reg,
    scales_step: Reg,
    /// How many times four tiles there are.
    pub spans: Reg,
    /// The lane's row of the matrix among eight, and its quarter of a tile's half.
    pub side: Reg,
    pub quarter: Reg,
    /// The rows that the job multiplies.
    pub rows: Reg,
    tmp: Reg,
    test: Reg,
    slot_pred: Reg,
}

impl Begun {
    pub fn of(k: &mut KernelBuilder, at: &Frame, kind: TileKind) -> Result<Self, EmitError> {
        let name = kind.name();
        let [weights, codes, scales, pick] = [0, 1, 2, 4].map(|i| at.address(k, field::A[i]));
        let [unit, spans, codes_step, scales_step, expert, sole] =
            [0, 1, 2, 3, 6, 7].map(|i| at.number(k, field::N[i]));
        let [test, slot_pred] = regs(k, RegClass::Pred);
        let [side, quarter, id, tmp, rows] = regs(k, RegClass::B32);
        // all rows of the pass, or the one that the job is for
        put!(k, "mov.u32 {rows}, {};", at.rows);
        put!(k, "setp.eq.u32 {test}, {sole}, 0;");
        put!(k, "@{test} bra.uni rows_{name};");
        put!(k, "setp.gt.u32 {test}, {sole}, {rows};");
        put!(k, "@{test} bra.uni over;");
        put!(k, "mov.u32 {rows}, 1;");
        k.label(&format!("rows_{name}"))?;
        put!(k, "shr.u32 {side}, {}, 2;", at.lane);
        put!(k, "and.b32 {quarter}, {}, 3;", at.lane);

        // the rows of the expert that a pick names
        put!(k, "setp.eq.u64 {test}, {pick}, 0;");
        put!(k, "@{test} bra.uni placed_{name};");
        let of = k.reg(RegClass::B64);
        put!(k, "ld.global.u32 {id}, [{pick}];");
        put!(k, "mul.wide.u32 {of}, {id}, {expert};");
        put!(k, "add.u64 {weights}, {weights}, {of};");
        k.label(&format!("placed_{name}"))?;
        Ok(Self {
            name,
            weights,
            unit,
            codes,
            scales,
            codes_step,
            scales_step,
            spans,
            side,
            quarter,
            rows,
            tmp,
            test,
            slot_pred,
        })
    }
}

pub(super) fn product(
    k: &mut KernelBuilder,
    at: &Frame,
    kind: TileKind,
    few: bool,
) -> Result<(), EmitError> {
    let fp4 = kind == TileKind::Fp4;
    let tile_bytes = kind.bytes();
    let (tile_codes, tile_scales) = (RowForm::Codes.tile(), RowForm::Codes.scales());
    let begun = Begun::of(k, at, kind)?;
    let Begun {
        name,
        weights,
        unit,
        codes,
        scales,
        codes_step,
        scales_step,
        spans,
        side,
        quarter,
        rows,
        tmp,
        ..
    } = begun;
    let tile = step(k, weights, at.warp, unit);
    let own = place(k, tile, at.lane, if fp4 { 8 } else { 16 });
    let row_scales = place(k, tile, side, if fp4 { 1 } else { 16 });
    // With at most four input rows, the two byte planes fill adjacent columns in the
    // same matrix product. A lane then owns both integer sums for its row.
    let pair_row = k.reg(RegClass::B32);
    let scale_live = k.reg(RegClass::Pred);
    let (first_codes, first_scales, second_of) = if few {
        let low = k.reg(RegClass::B32);
        put!(k, "shr.u32 {pair_row}, {side}, 1;");
        put!(k, "and.b32 {low}, {side}, 1;");
        put!(k, "setp.lt.u32 {scale_live}, {quarter}, {rows};");
        let row = place(k, codes, pair_row, RowForm::Codes.cell());
        let half = place(k, row, low, 8);
        (
            place(k, half, quarter, 16),
            place(k, scales, quarter, 4),
            None,
        )
    } else {
        let first_codes = {
            let row = place(k, codes, side, RowForm::Codes.cell());
            place(k, row, quarter, 16)
        };
        // a pair of scales is read from where the pair lies: the one row of a job may be its second
        let second_of = k.reg(RegClass::Pred);
        put!(k, "cvt.u32.u64 {tmp}, {scales};");
        put!(k, "and.b32 {tmp}, {tmp}, 4;");
        put!(k, "setp.ne.u32 {second_of}, {tmp}, 0;");
        put!(k, "and.b64 {scales}, {scales}, -8;");
        let first_scales = place(k, scales, quarter, 8);

        (first_codes, first_scales, Some(second_of))
    };
    let groups = if few { 1 } else { MOST_ROWS / GROUP };
    // whether the pass has a group, and the lane's row of it
    let has: Vec<[Reg; 2]> = (0..groups)
        .map(|group| {
            let [any, own] = regs(k, RegClass::Pred);
            put!(k, "setp.gt.u32 {any}, {rows}, {};", group * GROUP);
            let column = if few { pair_row } else { side };
            put!(k, "add.u32 {tmp}, {column}, {};", group * GROUP);
            put!(k, "setp.lt.u32 {own}, {tmp}, {rows};");
            [any, own]
        })
        .collect();
    let sums: Vec<[Reg; 4]> = (0..groups).map(|_| regs(k, RegClass::F32)).collect();
    for sum in sums.iter().flatten() {
        put!(k, "mov.f32 {sum}, 0f00000000;");
    }
    let addend = k.reg(RegClass::B32);
    put!(k, "mov.b32 {addend}, {ADDEND};");
    let tables = int8_tables(k);
    let masks = mask_sources(k);

    let sets: [Vec<Tile>; 2] = std::array::from_fn(|_| {
        let tile = |_| Tile {
            words: (0..if fp4 { 2 } else { 4 })
                .map(|_| k.reg(RegClass::B32))
                .collect(),
            rows: (0..if fp4 { 2 } else { 1 })
                .map(|_| k.reg(RegClass::B32))
                .collect(),
            codes: regs(k, RegClass::B32),
            scales: regs(k, RegClass::F32),
        };
        (0..SPAN).map(tile).collect()
    });
    for word in sets.iter().flatten().flat_map(|tile| tile.codes) {
        put!(k, "mov.b32 {word}, 0;");
    }
    // Ask for the next span and move on to the one behind it.
    let ask = |k: &mut KernelBuilder, set: &[Tile]| {
        for (i, tile) in set.iter().enumerate() {
            let to = i * if fp4 { TILE_FP4 } else { CODES_Q8 };
            let list = tile.words.iter().map(Reg::to_string).collect::<Vec<_>>();
            put!(
                k,
                "ld.global.v{}.b32 {{{}}}, [{own}+{to}];",
                list.len(),
                list.join(", ")
            );
            if few {
                let [a, b, _, _] = tile.codes;
                let scale = tile.scales[0];
                put!(
                    k,
                    "@{} ld.global.v2.b32 {{{a}, {b}}}, [{first_codes}+{}];",
                    has[0][1],
                    i * tile_codes
                );
                put!(k, "mov.f32 {scale}, 0f00000000;");
                put!(
                    k,
                    "@{scale_live} ld.global.f32 {scale}, [{first_scales}+{}];",
                    i * tile_scales
                );
            } else {
                let [a, b, c, d] = tile.codes;
                put!(
                    k,
                    "@{} ld.global.v4.b32 {{{a}, {b}, {c}, {d}}}, [{first_codes}+{}];",
                    has[0][1],
                    i * tile_codes
                );
                let [a, b] = tile.scales;
                put!(
                    k,
                    "ld.global.v2.f32 {{{a}, {b}}}, [{first_scales}+{}];",
                    i * tile_scales
                );
            }
        }
        if fp4 {
            for (i, tile) in set.iter().enumerate() {
                for (j, row) in tile.rows.iter().enumerate() {
                    let to = i * tile_bytes + 256 + 8 * j;
                    put!(k, "ld.global.u8 {row}, [{row_scales}+{to}];");
                }
            }
        } else {
            let list: Vec<_> = set.iter().map(|tile| tile.rows[0].to_string()).collect();
            put!(
                k,
                "ld.global.v4.b32 {{{}}}, [{row_scales}+{}];",
                list.join(", "),
                SPAN * CODES_Q8
            );
        }
        for (pointer, by) in [
            (own, SPAN * tile_bytes),
            (row_scales, SPAN * tile_bytes),
            (first_codes, SPAN * tile_codes),
            (first_scales, SPAN * tile_scales),
        ] {
            put!(k, "add.u64 {pointer}, {pointer}, {by};");
        }
    };
    // `behind` is how far the pointers have moved past the span.
    let multiply =
        |k: &mut KernelBuilder, set: &[Tile], behind: Reg, label: &str| -> Result<(), EmitError> {
            let decoded: Vec<[Reg; 4]> = set
                .iter()
                .map(|tile| {
                    if fp4 {
                        let (a, b) = decode_paired(k, tile.words[0], &tables, masks);
                        let (c, d) = decode_paired(k, tile.words[1], &tables, masks);
                        [a, b, c, d]
                    } else {
                        // a lane has its columns by turns from either half of the tile
                        let [a, b, c, d] = [0, 1, 2, 3].map(|i| tile.words[i]);
                        [
                            (a, c, 0x6420),
                            (b, d, 0x6420),
                            (a, c, 0x7531),
                            (b, d, 0x7531),
                        ]
                        .map(|(low, high, of)| {
                            let word = k.reg(RegClass::B32);
                            put!(k, "prmt.b32 {word}, {low}, {high}, {of:#x};");
                            word
                        })
                    }
                })
                .collect();
            // the numbers are made here, so that no warp waits for a span that it has just asked for
            let factors: Vec<[Reg; 2]> = set
                .iter()
                .map(|tile| {
                    [0, 1].map(|j| {
                        let (bits, row) = (k.reg(RegClass::B32), k.reg(RegClass::F32));
                        if fp4 {
                            // the codes are twice the values, so the exponent is one less
                            put!(k, "sub.u32 {bits}, {}, 1;", tile.rows[j]);
                            put!(k, "shl.b32 {bits}, {bits}, 23;");
                            put!(k, "mov.b32 {row}, {bits};");
                        } else {
                            let half = k.reg(RegClass::B16);
                            put!(k, "shr.u32 {bits}, {}, {};", tile.rows[0], 16 * j);
                            put!(k, "cvt.u16.u32 {half}, {bits};");
                            put!(k, "cvt.f32.f16 {row}, {half};");
                        }
                        row
                    })
                })
                .collect();
            for (group, sums) in sums.iter().enumerate() {
                let own: Vec<([Reg; 4], [Reg; 2])> = if group == 0 {
                    let of_row = |tile: &Tile| {
                        let [a, b] = tile.scales;
                        if let Some(second) = second_of {
                            put!(k, "selp.f32 {a}, {b}, {a}, {second};");
                        }
                        (tile.codes, tile.scales)
                    };
                    set.iter().map(of_row).collect()
                } else {
                    put!(k, "@!{} bra.uni {label}_{group};", has[group][0]);
                    let from = k.reg(RegClass::B64);
                    put!(k, "mul.wide.u32 {from}, {codes_step}, {group};");
                    put!(k, "add.u64 {from}, {from}, {first_codes};");
                    put!(k, "sub.u64 {from}, {from}, {behind};");
                    let factors = k.reg(RegClass::B64);
                    put!(k, "mul.wide.u32 {factors}, {scales_step}, {group};");
                    put!(k, "add.u64 {factors}, {factors}, {first_scales};");
                    let back = k.reg(RegClass::B64);
                    put!(k, "shr.u64 {back}, {behind}, 4;");
                    put!(k, "sub.u64 {factors}, {factors}, {back};");
                    (0..set.len())
                        .map(|i| {
                            let words: [Reg; 4] = regs(k, RegClass::B32);
                            let [a, b, c, d] = words;
                            for word in words {
                                put!(k, "mov.b32 {word}, 0;");
                            }
                            put!(
                                k,
                                "@{} ld.global.v4.b32 {{{a}, {b}, {c}, {d}}}, [{from}+{}];",
                                has[group][1],
                                i * tile_codes
                            );
                            let two: [Reg; 2] = regs(k, RegClass::F32);
                            put!(
                                k,
                                "ld.global.v2.f32 {{{}, {}}}, [{factors}+{}];",
                                two[0],
                                two[1],
                                i * tile_scales
                            );
                            (words, two)
                        })
                        .collect()
                };
                for ((rows, a), (codes, scales)) in factors.iter().zip(&decoded).zip(own) {
                    if few {
                        let pair: [Reg; 4] = regs(k, RegClass::B32);
                        k.mma_s8_m16n8k32_to(pair, *a, [codes[0], codes[1]], [addend; 4])?;
                        for i in [0, 2] {
                            let [whole, rest, by] = regs(k, RegClass::F32);
                            let sum = sums[i];
                            put!(k, "mov.b32 {whole}, {};", pair[i]);
                            put!(k, "mov.b32 {rest}, {};", pair[i + 1]);
                            put!(k, "sub.rn.f32 {whole}, {whole}, 0f{ADDEND:08X};");
                            put!(k, "sub.rn.f32 {rest}, {rest}, 0f{ADDEND:08X};");
                            put!(k, "fma.rn.f32 {whole}, {whole}, 0f43800000, {rest};");
                            put!(k, "mul.rn.f32 {by}, {}, {};", rows[i / 2], scales[0]);
                            put!(k, "fma.rn.f32 {sum}, {whole}, {by}, {sum};");
                        }
                    } else {
                        let [high, low]: [[Reg; 4]; 2] =
                            [regs(k, RegClass::B32), regs(k, RegClass::B32)];
                        k.mma_s8_m16n8k32_to(high, *a, [codes[0], codes[1]], [addend; 4])?;
                        k.mma_s8_m16n8k32_to(low, *a, [codes[2], codes[3]], [addend; 4])?;
                        for (i, sum) in sums.iter().enumerate() {
                            let [whole, rest, by] = regs(k, RegClass::F32);
                            put!(k, "mov.b32 {whole}, {};", high[i]);
                            put!(k, "mov.b32 {rest}, {};", low[i]);
                            put!(k, "sub.rn.f32 {whole}, {whole}, 0f{ADDEND:08X};");
                            put!(k, "sub.rn.f32 {rest}, {rest}, 0f{ADDEND:08X};");
                            put!(k, "fma.rn.f32 {whole}, {whole}, 0f43800000, {rest};");
                            put!(k, "mul.rn.f32 {by}, {}, {};", rows[i / 2], scales[i % 2]);
                            put!(k, "fma.rn.f32 {sum}, {whole}, {by}, {sum};");
                        }
                    }
                }
                if group > 0 {
                    k.label(&format!("{label}_{group}"))?;
                }
            }
            Ok(())
        };
    let left = k.reg(RegClass::B32);
    let last = k.reg(RegClass::Pred);
    let behind = k.reg(RegClass::B64);
    put!(k, "mov.u32 {left}, {spans};");
    ask(k, &sets[0]);
    k.label(&format!("spans_{name}"))?;
    for (i, set) in sets.iter().enumerate() {
        put!(k, "setp.le.u32 {last}, {left}, 1;");
        put!(k, "mov.u64 {behind}, {};", SPAN * tile_codes);
        put!(k, "@{last} bra.uni asked_{name}_{i};");
        ask(k, &sets[1 - i]);
        put!(k, "mov.u64 {behind}, {};", 2 * SPAN * tile_codes);
        k.label(&format!("asked_{name}_{i}"))?;
        multiply(k, set, behind, &format!("group_{name}_{i}"))?;
        put!(k, "sub.u32 {left}, {left}, 1;");
        put!(k, "@{last} bra.uni summed_{name};");
    }
    put!(k, "bra.uni spans_{name};");
    k.label(&format!("summed_{name}"))?;
    leave(k, at, kind, &begun, &sums, few)
}

/// Leave the sums of a product as its job says. For each group of rows a lane has those of its matrix row and of the eighth one
/// behind it: of one input row where the pass has `few`, else of two neighbours.
pub(super) fn leave(
    k: &mut KernelBuilder,
    at: &Frame,
    kind: TileKind,
    begun: &Begun,
    sums: &[[Reg; 4]],
    few: bool,
) -> Result<(), EmitError> {
    let &Begun {
        name,
        side,
        quarter,
        rows,
        test,
        slot_pred,
        ..
    } = begun;
    // Read only here: the loop needs the registers.
    let [out, second] = [3, 5].map(|i| at.address(k, field::A[i]));
    let [mode, row_step, base] = [4, 5, 8].map(|i| at.number(k, field::N[i]));
    // the row of the matrix, for every way to leave: it stands before the branches to them
    let line = k.reg(RegClass::B32);
    put!(k, "mad.lo.u32 {line}, {}, 16, {side};", at.warp);

    for how in [leave::SENT, leave::CODES] {
        put!(k, "setp.eq.u32 {test}, {mode}, {how};");
        put!(k, "@{test} bra.uni leave_{name}_{how};");
    }
    // A lane owns one or two consecutive input rows and two output channels.
    let active = if few { 1 } else { 2 };
    let store = |k: &mut KernelBuilder, out: Reg| {
        let from = place(k, out, line, 4);
        for (group, sums) in sums.iter().enumerate() {
            for (i, side) in (0..active).enumerate() {
                let index = k.reg(RegClass::B32);
                let own = k.reg(RegClass::Pred);
                put!(
                    k,
                    "mad.lo.u32 {index}, {quarter}, {active}, {};",
                    group * GROUP + side
                );
                put!(k, "setp.lt.u32 {own}, {index}, {rows};");
                let to = step(k, from, index, row_step);
                put!(k, "@{own} st.global.f32 [{to}], {};", sums[i]);
                put!(k, "@{own} st.global.f32 [{to}+32], {};", sums[i + 2]);
            }
        }
    };
    store(k, out);
    put!(k, "setp.ne.u32 {test}, {mode}, {};", leave::BEST);
    put!(k, "@{test} bra.uni left_{name};");
    if kind != TileKind::Fp4 {
        // the best of the warp's sixteen words for every row, the first of equals
        let word = k.reg(RegClass::B32);
        put!(k, "add.u32 {word}, {base}, {line};");
        for (group, sums) in sums.iter().enumerate() {
            for side in 0..active {
                let [value, other] = regs(k, RegClass::F32);
                let [own, theirs] = regs(k, RegClass::B32);
                let [above, equal] = regs(k, RegClass::Pred);
                put!(k, "add.u32 {own}, {word}, 8;");
                put!(
                    k,
                    "setp.gt.f32 {above}, {}, {};",
                    sums[side + 2],
                    sums[side]
                );
                put!(
                    k,
                    "selp.f32 {value}, {}, {}, {above};",
                    sums[side + 2],
                    sums[side]
                );
                put!(k, "selp.b32 {own}, {own}, {word}, {above};");
                for distance in [4, 8, 16] {
                    for (to, from) in [(other, value), (theirs, own)] {
                        put!(
                            k,
                            "shfl.sync.bfly.b32 {to}, {from}, {distance}, 0x1f, 0xffffffff;"
                        );
                    }
                    put!(k, "setp.lt.u32 {equal}, {theirs}, {own};");
                    put!(k, "setp.eq.and.f32 {equal}, {other}, {value}, {equal};");
                    put!(k, "setp.gt.or.f32 {above}, {other}, {value}, {equal};");
                    put!(k, "selp.f32 {value}, {other}, {value}, {above};");
                    put!(k, "selp.b32 {own}, {theirs}, {own}, {above};");
                }
                let index = k.reg(RegClass::B32);
                put!(
                    k,
                    "mad.lo.u32 {index}, {quarter}, {active}, {};",
                    group * GROUP + side
                );
                put!(k, "setp.lt.u32 {slot_pred}, {index}, {rows};");
                put!(
                    k,
                    "setp.lt.and.u32 {slot_pred}, {}, 4, {slot_pred};",
                    at.lane
                );
                let step_bytes = at.number(k, field::N[9]);
                let row = step(k, second, index, step_bytes);
                let to = place(k, row, at.warp, 8);
                put!(k, "@{slot_pred} st.global.f32 [{to}], {value};");
                put!(k, "@{slot_pred} st.global.u32 [{to}+4], {own};");
            }
        }
    }
    put!(k, "bra.uni left_{name};");

    k.label(&format!("leave_{name}_{}", leave::SENT))?;
    {
        // `out` and `second` say where the job's rows and the part lie in a card's work
        let own = k.reg(RegClass::B64);
        put!(k, "add.u64 {own}, {}, {out};", at.area);
        store(k, own);
        let jobs = at.number(k, field::N[9]);
        send(k, at, second, WIDTH as usize * 4 / LINE, [base, jobs], name)?;
    }
    put!(k, "bra.uni left_{name};");

    k.label(&format!("leave_{name}_{}", leave::CODES))?;
    {
        // One row of the pass: the lanes of its column have two of the 32 values each.
        let most = k.reg(RegClass::F32);
        let owns = k.reg(RegClass::Pred);
        put!(k, "setp.eq.u32 {owns}, {quarter}, 0;");
        let values = [sums[0][0], sums[0][2]];
        for value in values {
            put!(k, "selp.f32 {value}, {value}, 0f00000000, {owns};");
            activated(k, value);
        }
        let leaving = if at.form == RowForm::Codes {
            put!(k, "max.NaN.f32 {most}, {}, {};", values[0], values[1]);
            warp_most(k, most);
            let other = other_warp(k, at, &[most]);
            put!(k, "max.NaN.f32 {most}, {most}, {};", other[0]);
            Leaving::Codes(Rounding::of(k, most))
        } else {
            Leaving::Numbers
        };
        for (i, value) in values.into_iter().enumerate() {
            let column = k.reg(RegClass::B32);
            put!(k, "add.u32 {column}, {line}, {};", 8 * i);
            let to = cell(k, at, out, column);
            leaving.value(k, &format!("@{owns} "), value, to, None);
        }
        put!(k, "setp.eq.u32 {test}, {}, 0;", at.thread);
        leaving.scale(k, test, second, None);
    }
    k.label(&format!("left_{name}"))?;
    Ok(())
}

/// The candidates that a thread takes at a time.
const TAKEN: usize = 8;

/// The best of the candidates that the output matrix's jobs left for a row: `A[0]` the candidates, `N[0]` how many, `A[1]` the
/// row's energies, `A[2]` its sums, `N[2]` the word of the first of them, `A[3]` where the answer goes: the score, its word, the
/// factor that makes scores of the row's sums and the sum of the candidates' exponentials beside the best one's. A row without a
/// number names no word: the streams are in every sum.
///
/// **The word is the first of the greatest scores, as whoever reads the row finds it.** The factor may round two sums to one score.
/// It turns no two around, so the greatest sum has the greatest score, and the first candidate with that score stands for the
/// sixteen words that have the first such word among them.
pub(super) fn best(k: &mut KernelBuilder, at: &Frame) -> Result<(), EmitError> {
    let [from, energies, sums, to] = [0, 1, 2, 3].map(|i| at.address(k, field::A[i]));
    let [count, row, first] = [0, 1, 2].map(|i| at.number(k, field::N[i]));
    let test = k.reg(RegClass::Pred);
    put!(k, "setp.ge.u32 {test}, {row}, {};", at.rows);
    put!(k, "@{test} bra.uni over;");
    let energies = super::energies(k, at, energies);
    let [value, other] = regs(k, RegClass::F32);
    let [word, theirs, turns, left] = regs(k, RegClass::B32);
    let [above, equal, more] = regs(k, RegClass::Pred);
    let own = k.reg(RegClass::B64);
    // each step takes a block's candidates, whose number a rank's words divide by
    let step = TAKEN * THREADS as usize;
    put!(k, "shr.u32 {turns}, {count}, {};", step.trailing_zeros());
    let from = place(k, from, at.thread, 8 * TAKEN);
    let next = |k: &mut KernelBuilder, label: &str| {
        put!(k, "add.u64 {own}, {own}, {};", 8 * step);
        put!(k, "sub.u32 {left}, {left}, 1;");
        put!(k, "setp.ne.u32 {more}, {left}, 0;");
        put!(k, "@{more} bra.uni {label};");
    };
    let read = |k: &mut KernelBuilder| -> [[Reg; 2]; TAKEN] {
        let held: [[Reg; 2]; TAKEN] = std::array::from_fn(|_| regs(k, RegClass::B32));
        for (i, [a, b]) in held.as_chunks::<2>().0.iter().enumerate() {
            put!(
                k,
                "ld.global.v4.b32 {{{}, {}, {}, {}}}, [{own}+{}];",
                a[0],
                a[1],
                b[0],
                b[1],
                16 * i
            );
        }
        held
    };
    let take = |k: &mut KernelBuilder| {
        put!(k, "setp.lt.u32 {equal}, {theirs}, {word};");
        put!(k, "setp.eq.and.f32 {equal}, {other}, {value}, {equal};");
        put!(k, "setp.gt.or.f32 {above}, {other}, {value}, {equal};");
        put!(k, "selp.f32 {value}, {other}, {value}, {above};");
        put!(k, "selp.b32 {word}, {theirs}, {word}, {above};");
    };
    put!(k, "mov.f32 {value}, 0fff800000;");
    put!(k, "mov.u32 {word}, 0xffffffff;");
    put!(k, "mov.b64 {own}, {from};");
    put!(k, "mov.u32 {left}, {turns};");
    k.label("best_next")?;
    for [score, name] in read(k) {
        put!(k, "mov.b32 {other}, {score};");
        put!(k, "mov.u32 {theirs}, {name};");
        take(k);
    }
    next(k, "best_next");
    for distance in [1, 2, 4, 8, 16] {
        for (to, from) in [(other, value), (theirs, word)] {
            put!(
                k,
                "shfl.sync.bfly.b32 {to}, {from}, {distance}, 0x1f, 0xffffffff;"
            );
        }
        take(k);
    }
    let bits = k.reg(RegClass::F32);
    put!(k, "mov.b32 {bits}, {word};");
    let others = other_warp(k, at, &[value, bits]);
    put!(k, "mov.f32 {other}, {};", others[0]);
    put!(k, "mov.b32 {theirs}, {};", others[1]);
    take(k);
    let turn = factor(k, energies);
    let [mass, score_of] = regs(k, RegClass::F32);
    put!(k, "mov.f32 {mass}, 0f00000000;");
    put!(k, "mul.rn.f32 {score_of}, {value}, {turn};");
    put!(k, "mov.b64 {own}, {from};");
    put!(k, "mov.u32 {left}, {turns};");
    // the lowest of `word` and the names whose sums have the best score
    let equals = |k: &mut KernelBuilder, sum: Reg, name: Reg| {
        let scaled = k.reg(RegClass::F32);
        put!(k, "mul.rn.f32 {scaled}, {sum}, {turn};");
        put!(k, "setp.eq.f32 {equal}, {scaled}, {score_of};");
        put!(k, "setp.lt.and.u32 {equal}, {name}, {word}, {equal};");
        put!(k, "selp.b32 {word}, {name}, {word}, {equal};");
    };
    let lowest = |k: &mut KernelBuilder| {
        for distance in [1, 2, 4, 8, 16] {
            put!(
                k,
                "shfl.sync.bfly.b32 {theirs}, {word}, {distance}, 0x1f, 0xffffffff;"
            );
            put!(k, "min.u32 {word}, {word}, {theirs};");
        }
    };
    k.label("best_mass")?;
    for [score, name] in read(k) {
        put!(k, "mov.b32 {other}, {score};");
        equals(k, other, name);
        put!(k, "sub.rn.f32 {other}, {other}, {value};");
        put!(k, "mul.rn.f32 {other}, {other}, {turn};");
        let power = emit_exp_of_number(k, other);
        put!(k, "add.rn.f32 {mass}, {mass}, {power};");
    }
    next(k, "best_mass");
    warp_sum(k, mass);
    lowest(k);
    put!(k, "mov.b32 {bits}, {word};");
    let others = other_warp(k, at, &[mass, bits]);
    put!(k, "add.rn.f32 {mass}, {mass}, {};", others[0]);
    put!(k, "mov.b32 {theirs}, {};", others[1]);
    put!(k, "min.u32 {word}, {word}, {theirs};");
    put!(k, "setp.eq.u32 {more}, {word}, 0xffffffff;");
    put!(k, "@{more} bra.uni best_named;");
    {
        // the sixteen words that the candidate is one of, twice over the lanes
        let [group, name] = regs(k, RegClass::B32);
        put!(k, "sub.u32 {group}, {word}, {first};");
        put!(k, "and.b32 {group}, {group}, -16;");
        put!(k, "and.b32 {name}, {}, 15;", at.lane);
        put!(k, "add.u32 {group}, {group}, {name};");
        let from = place(k, sums, group, 4);
        put!(k, "ld.global.f32 {other}, [{from}];");
        put!(k, "add.u32 {name}, {group}, {first};");
        equals(k, other, name);
        lowest(k);
    }
    k.label("best_named")?;
    put!(k, "setp.eq.u32 {more}, {}, 0;", at.thread);
    put!(k, "@{more} st.global.f32 [{to}], {score_of};");
    put!(k, "@{more} st.global.u32 [{to}+4], {word};");
    put!(k, "@{more} st.global.f32 [{to}+8], {turn};");
    put!(k, "@{more} st.global.f32 [{to}+12], {mass};");
    Ok(())
}
