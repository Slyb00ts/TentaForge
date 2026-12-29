// =============================================================================
// File: boxes.rs
// Description: The dense INT8 product of a long prompt block, whose stages the card's copy engine brings as boxes of tensor maps.
// Example: let kernel = boxes::program(target, matrix, 3072, Int8Out::Activated)?;
// =============================================================================

//! The tile of [`Int8Weights::Spans`] over 128 rows by 192 tokens spends its lanes' time on what they load and store to fill
//! its two stages. `cp.async.bulk.tensor` (sm_90 and later) takes a box of a pitched matrix with one instruction of one lane
//! and tells a barrier when it is there, so every lane multiplies.
//!
//! **What it reads.** The same bytes as the other tiles: the copy's rows with their scales between the codes, and the tokens'
//! rows of codes with their scales behind them. A stage is three boxes of 128 columns: the tokens' codes, the rows' codes and
//! the tokens' scales, which are 16 bytes a span. The rows' scales, eight bytes a unit, a lane loads itself.
//!
//! **Numerics.** Those of the copy's other tiles, bit for bit: a span is one integer that enters the sum under its two scales,
//! in the order of the spans.
//!
//! **The maps** are launch arguments ([`ArgKind::Map`]), so no pass writes one and no fence of the map's proxy is needed.
//! **The ring.** A lane that has read a stage fences its reads against the copies, and behind the barrier of the next stage no
//! lane reads the one before, so its room takes the stage after.

use super::{
    Int8Codes, Int8Form, Int8Matrix, Int8Out, Int8Weights, Lane, MMA_TOKENS, ROWS, SPAN,
    dense_tokens, number, spans::UNIT, store, store_coded,
};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, Target};

/// Eights of tokens of a tile.
pub(super) const TILES: u32 = 24;
const TOKENS: u32 = MMA_TOKENS * TILES;
const STAGES: u32 = 2;
/// Bytes of the boxes of a stage: the tokens' codes, the rows' and the tokens' scales.
const CODES: u32 = TOKENS * SPAN;
const WEIGHTS: u32 = SPAN * SPAN;
const SCALE: u32 = 16;
const SCALES: u32 = TOKENS * SCALE;
/// Where the stages' scales and their barriers lie, behind the codes of both.
const SCALES_AT: u32 = STAGES * (CODES + WEIGHTS);
const BARRIERS_AT: u32 = SCALES_AT + STAGES * SCALES;

/// The card and the weights whose long blocks the boxes are the faster tile for, by kernel time and served alike
/// (`evidence/TF-P02-142/nvidia-nano-dense-boxes-20261227.md`).
const BOXED: [(Target, Int8Weights); 1] = [(Target::Sm121a, Int8Weights::Spans)];

/// Whether a dense tile of so many eights of tokens over `weights` takes its stages as boxes.
#[must_use]
pub const fn int8_boxed(target: Target, weights: Int8Weights, tiles: u32) -> bool {
    let mut i = 0;
    while i < BOXED.len() {
        let (on, of) = BOXED[i];
        if on as u32 == target as u32 && of as u32 == weights as u32 && tiles == TILES {
            return true;
        }
        i += 1;
    }
    false
}

/// A box that a tensor map cuts: the bytes of a row that it may reach, the bytes from row to row, and the box's own bytes of
/// a row, its rows and its swizzle as the driver numbers it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Int8Box {
    pub inner: u32,
    pub stride: u32,
    pub width: u32,
    pub rows: u32,
    pub swizzle: u32,
}

/// The 128-byte swizzle.
const SWIZZLED: u32 = 3;

/// The boxes of the maps `weight_map`, `code_map` and `scale_map` of a matrix of `columns`. The first is over the copy, the second
/// over the tokens' rows of codes, the third over the same rows from their scales on.
#[must_use]
pub fn int8_boxes(columns: u32) -> [Int8Box; 3] {
    let row = super::int8_row_bytes(columns as usize) as u32;
    let line = columns / super::CODED * UNIT;
    let of = |inner, stride, width, rows, swizzle| Int8Box {
        inner,
        stride,
        width,
        rows,
        swizzle,
    };
    [
        of(line, line, SPAN, SPAN, SWIZZLED),
        of(columns, row, SPAN, TOKENS, SWIZZLED),
        of(columns / 8, row, SCALE, TOKENS, 0),
    ]
}

/// Bind the copy, the tokens' rows of codes, `out`, the matrix's rows, at least 128 of them, and the tokens, then the maps of
/// [`int8_boxes`].
pub(super) fn program(
    target: Target,
    matrix: Int8Matrix,
    columns: u32,
    out: Int8Out,
) -> Result<PtxKernel, EmitError> {
    const HALF: usize = TILES as usize / 2;
    const ROW_OFFSET: u32 = SPAN / 2;

    let Int8Matrix {
        weights,
        form,
        codes,
    } = matrix;
    let stride = weights
        .stride(columns)
        .ok_or(EmitError::BadOperand("Nano integer product columns"))?;
    if !matches!(form, Int8Form::Boxes)
        || codes != Int8Codes::Eight
        || !int8_boxed(target, weights, TILES)
    {
        return Err(EmitError::BadOperand(
            "a Nano product whose stages are boxes",
        ));
    }
    let [_, _, size, depth] = matrix.ring();
    if BARRIERS_AT + 8 * STAGES > size * depth {
        return Err(EmitError::BadOperand("the ring of a product of boxes"));
    }
    let name = format!(
        "nano_int8_{}_boxes{}_{columns}",
        weights.name(),
        out.suffix()
    );
    let mut builder = KernelBuilder::new(target, &name)?;
    let k = &mut builder;
    k.exact_block([32, matrix.warps(), 1])?;
    k.min_ctas(1);
    let [fixed, asked] = matrix.shared(columns, out);
    k.shared(fixed, asked).shared_align(SPAN);
    for name in ["weights", "input", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["rows", "tokens"] {
        k.param(name, ArgKind::U32)?;
    }
    for name in ["weight_map", "code_map", "scale_map"] {
        k.param(name, ArgKind::Map)?;
    }
    let turns = columns / SPAN;
    let p = k.reg(RegClass::Pred);
    let place = place(k, matrix)?;
    let [warp, base, line, first, tmp] = words(k);
    k.line(format!("mov.u32 {warp}, %tid.y;"));
    k.line(format!("mov.u32 {base}, smem;"));
    k.line(format!("mov.u32 {line}, %ctaid.x;"));
    k.line(format!("mul.lo.u32 {line}, {line}, {TOKENS};"));
    // the box's first row
    k.line(format!("mul.lo.u32 {tmp}, {warp}, {ROWS};"));
    k.line(format!("sub.u32 {first}, {}, {tmp};", place.first));

    // one lane issues
    let issues = k.reg(RegClass::Pred);
    k.line(format!("mad.lo.u32 {tmp}, {warp}, 32, {};", place.lane));
    k.line(format!("setp.eq.u32 {issues}, {tmp}, 0;"));
    for stage in 0..STAGES {
        k.line(format!(
            "@{issues} mbarrier.init.shared::cta.b64 [{base}+{}], 1;",
            BARRIERS_AT + 8 * stage
        ));
    }
    k.line("fence.proxy.async.shared::cta;");
    k.line("bar.sync 0;");
    let boxes = Issue {
        maps: [
            k.ld_param("weight_map")?,
            k.ld_param("code_map")?,
            k.ld_param("scale_map")?,
        ],
        at: [first, line],
        base,
    };
    let zero = k.reg(RegClass::B32);
    k.line(format!("mov.u32 {zero}, 0;"));
    for stage in 0..STAGES {
        boxes.queue(k, (zero, stage), issues);
    }

    // where the lane reads a stage: the codes of its rows `g` and `g + 8` in the box's swizzle, then its tokens'
    // Warps zero through three work on the first 96 tokens, four through seven on the rest.
    // The two groups each read rows 0..15 and 64..79, then 16..31 and 80..95, etc.
    let [row_group, token_group, first_row, first_token] = words(k);
    k.line(format!("and.b32 {row_group}, {warp}, 3;"));
    k.line(format!("shr.u32 {token_group}, {warp}, 2;"));
    k.line(format!(
        "mad.lo.u32 {first_row}, {row_group}, {ROWS}, {first};"
    ));
    k.line(format!(
        "mul.lo.u32 {first_token}, {token_group}, {};",
        TOKENS / 2
    ));
    let [row, chunk, seven, at_row, piece] = words(k);
    k.line(format!("and.b32 {seven}, {}, 7;", place.lane));
    k.line(format!("bfe.u32 {row}, {}, 3, 1;", place.lane));
    k.line(format!("mad.lo.u32 {row}, {row}, 8, {seven};"));
    k.line(format!("mad.lo.u32 {row}, {row_group}, {ROWS}, {row};"));
    k.line(format!("mad.lo.u32 {at_row}, {row}, {SPAN}, {CODES};"));
    let rows_at = [0, 1, 2, 3].map(|block| {
        let at = k.reg(RegClass::B32);
        k.line(format!("shr.u32 {chunk}, {}, 4;", place.lane));
        k.line(format!("add.u32 {chunk}, {chunk}, {};", 2 * block));
        k.line(format!("xor.b32 {chunk}, {chunk}, {seven};"));
        k.line(format!("mad.lo.u32 {at}, {chunk}, 16, {at_row};"));
        at
    });
    k.line(format!("shr.u32 {piece}, {}, 3;", place.lane));
    k.line(format!("xor.b32 {piece}, {piece}, {seven};"));
    let [token_bytes] = words(k);
    k.line(format!("mul.lo.u32 {token_bytes}, {first_token}, {SPAN};"));
    let codes_at = [0; 2].map(|_| {
        let at = k.reg(RegClass::B32);
        k.line(format!("shl.b32 {at}, {seven}, 7;"));
        k.line(format!("mad.lo.u32 {at}, {piece}, 16, {at};"));
        k.line(format!("add.u32 {at}, {at}, {token_bytes};"));
        k.line(format!("xor.b32 {piece}, {piece}, 4;"));
        at
    });
    // and the scales of those rows, two spans' beside each other in a unit
    let by_from = k.ld_param("weights")?;
    k.line(format!("add.u32 {tmp}, {}, {};", first_row, place.g));
    k.line(format!(
        "mad.wide.u32 {by_from}, {tmp}, {stride}, {by_from};"
    ));
    k.line(format!("add.u64 {by_from}, {by_from}, {};", super::CODED));
    let sums: Vec<Vec<Reg>> = (0..TILES)
        .map(|_| (0..4).map(|_| k.reg(RegClass::F32)).collect())
        .collect();
    for sum in sums.iter().flatten() {
        k.line(format!("mov.b32 {sum}, 0f00000000;"));
    }
    let bits = [0; 4].map(|_| k.reg(RegClass::B32));
    for reg in bits {
        k.line(format!("mov.b32 {reg}, 0x4b400000;"));
    }
    let [turn, slot, phase, step, at, steps, never] = words(k);
    for reg in [turn, slot, phase] {
        k.line(format!("mov.u32 {reg}, 0;"));
    }
    k.line(format!("mov.u32 {step}, 4;"));
    k.line(format!("mov.u32 {never}, %ctaid.z;"));
    let more = k.reg(RegClass::Pred);
    k.label("stage")?;
    let by = [
        0,
        ROWS / 2 * stride,
        ROW_OFFSET * stride,
        (ROW_OFFSET + ROWS / 2) * stride,
    ]
    .map(|down| {
        let by = k.reg(RegClass::F32);
        k.line(format!("ld.global.f32 {by}, [{by_from}+{down}];"));
        by
    });
    k.line(format!("mad.wide.u32 {by_from}, {step}, 1, {by_from};"));
    k.line(format!("sub.u32 {step}, {UNIT}, {step};"));
    k.line(format!("mad.lo.u32 {at}, {slot}, 8, {base};"));
    k.label("arrives")?;
    k.line(format!(
        "mbarrier.try_wait.parity.shared::cta.b64 {p}, [{at}+{BARRIERS_AT}], {phase};"
    ));
    k.line(format!("@!{p} bra arrives;"));
    // no lane reads the stage before any more, and its room takes the one behind this
    k.line("bar.sync 0;");
    k.line(format!("setp.gt.u32 {more}, {turn}, 0;"));
    k.line(format!(
        "setp.lt.and.u32 {more}, {turn}, {}, {more};",
        turns - 1
    ));
    k.line(format!("and.pred {more}, {more}, {issues};"));
    // Only the issuing lane needs the next box's addresses. All lanes meet at the fragment loads.
    k.line(format!("@!{more} bra queued;"));
    boxes.queue(k, (turn, 1), more);
    k.label("queued")?;
    k.line(format!(
        "mad.lo.u32 {at}, {slot}, {}, {base};",
        CODES + WEIGHTS
    ));
    let own = [0, ROW_OFFSET * SPAN].map(|offset| {
        rows_at.map(|own| {
            let four = [0; 4].map(|_| k.reg(RegClass::B32));
            let from = k.reg(RegClass::B32);
            k.line(format!("add.u32 {from}, {at}, {own};"));
            fragments(k, four, from, offset);
            four
        })
    });
    let x = codes_at.map(|own| {
        let x = k.reg(RegClass::B32);
        k.line(format!("add.u32 {x}, {at}, {own};"));
        x
    });
    k.line(format!("mad.lo.u32 {steps}, {slot}, {SCALES}, {base};"));
    k.line(format!(
        "mad.lo.u32 {steps}, {}, {}, {steps};",
        place.t,
        2 * SCALE
    ));
    k.line(format!(
        "mad.lo.u32 {steps}, {first_token}, {SCALE}, {steps};"
    ));
    // One 128-column input fragment serves two independent sixteen-row products.
    // The integer dots reset every span, whose two scales enter the running sums in order.
    for j in 0..HALF {
        // Keep the following three inputs out of the assembler's current register window.
        if j > 0 && j.is_multiple_of(3) {
            k.line(format!("setp.eq.u32 {p}, {never}, {j};"));
            k.line(format!("@{p} bra never;"));
        }
        let two = [0, 1].map(|token| {
            let by = k.reg(RegClass::F32);
            let from = SCALES_AT + SCALE * (MMA_TOKENS * j as u32 + token);
            k.line(format!("ld.shared.f32 {by}, [{steps}+{from}];"));
            by
        });
        let mut dots = [bits; 2];
        for (pair, from) in x.into_iter().enumerate() {
            let input = [0; 4].map(|_| k.reg(RegClass::B32));
            fragments(k, input, from, j as u32 * MMA_TOKENS * SPAN);
            for (half, codes) in input.as_chunks::<2>().0.iter().enumerate() {
                for (dot, rows) in dots.iter_mut().zip(own) {
                    let next = [0; 4].map(|_| k.reg(RegClass::B32));
                    k.mma_s8_m16n8k32_to(next, rows[2 * pair + half], *codes, *dot)?;
                    *dot = next;
                }
            }
        }
        for (r, products) in dots.into_iter().enumerate() {
            let totals = &sums[j + HALF * r];
            for (i, (dot, total)) in products.into_iter().zip(totals).enumerate() {
                let value = number(k, dot);
                k.line(format!(
                    "mul.rn.f32 {value}, {value}, {};",
                    by[2 * r + i / 2]
                ));
                k.line(format!(
                    "fma.rn.f32 {total}, {value}, {}, {total};",
                    two[i % 2]
                ));
            }
        }
    }
    // the lane's reads of the stage lie before the copies that take its room
    k.line("fence.proxy.async.shared::cta;");
    k.line(format!("add.u32 {slot}, {slot}, 1;"));
    k.line(format!("setp.eq.u32 {p}, {slot}, {STAGES};"));
    k.line(format!("@{p} mov.u32 {slot}, 0;"));
    k.line(format!("@{p} xor.b32 {phase}, {phase}, 1;"));
    k.line(format!("add.u32 {turn}, {turn}, 1;"));
    k.line(format!("setp.lt.u32 {more}, {turn}, {turns};"));
    k.line(format!("@{more} bra stage;"));

    let own = self::place(k, matrix)?;
    let to = k.ld_param("out")?;
    let tokens = dense_tokens(k, TOKENS)?;
    match out {
        Int8Out::Plain | Int8Out::Halves => {
            let halved = out == Int8Out::Halves;
            let [left, origin] = words(k);
            k.line(format!("sub.s32 {left}, {}, {first_token};", tokens[0]));
            k.line(format!("max.s32 {left}, {left}, 0;"));
            k.line(format!("add.u32 {origin}, {}, {first_token};", tokens[1]));
            for (group, values) in sums.as_chunks::<HALF>().0.iter().enumerate() {
                k.line(format!(
                    "add.u32 {}, {first_row}, {};",
                    own.first,
                    group as u32 * ROW_OFFSET
                ));
                k.line(format!("mov.u32 {tmp}, %ctaid.y;"));
                k.line(format!("mul.lo.u32 {tmp}, {tmp}, {SPAN};"));
                k.line(format!("max.u32 {}, {}, {tmp};", own.own, own.first));
                store(k, (codes, to, halved), values, &own, [left, origin]);
            }
        }
        Int8Out::Activated => {
            // Exchange only the off-diagonal quadrants in the retired copy ring. The activation
            // and its scale reduction see exactly their original warp, lane and token ordering.
            const {
                assert!(HALF * 4 * 256 * 4 < BARRIERS_AT as usize);
            }
            let [put, get] = words(k);
            k.line("bar.sync 0;");
            k.line(format!("setp.eq.u32 {p}, {token_group}, 0;"));
            k.line(format!("mad.lo.u32 {put}, {warp}, 32, {};", place.lane));
            k.line(format!("xor.b32 {get}, {put}, 128;"));
            for index in [put, get] {
                k.line(format!("mad.lo.u32 {index}, {index}, 16, {base};"));
            }
            for j in 0..HALF {
                for (pred, bank) in [("", 1), ("!", 0)] {
                    let v = &sums[j + HALF * bank];
                    k.line(format!(
                        "@{pred}{p} st.shared.v4.f32 [{put}+{}], {{{}, {}, {}, {}}};",
                        j * 4096,
                        v[0],
                        v[1],
                        v[2],
                        v[3]
                    ));
                }
            }
            k.line("bar.sync 0;");
            for j in 0..HALF {
                for (pred, bank) in [("", 1), ("!", 0)] {
                    let v = &sums[j + HALF * bank];
                    k.line(format!(
                        "@{pred}{p} ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{get}+{}];",
                        v[0],
                        v[1],
                        v[2],
                        v[3],
                        j * 4096
                    ));
                }
            }
            k.line("bar.sync 0;");
            store_coded(k, (matrix, columns), [to, base], &sums, &own, tokens);
        }
    }
    k.label("never")?;
    k.line("ret;");
    builder.finish()
}

fn words<const N: usize>(k: &mut KernelBuilder) -> [Reg; N] {
    [0; N].map(|_| k.reg(RegClass::B32))
}

/// Four fragments of a stage for the lane.
fn fragments(k: &mut KernelBuilder, to: [Reg; 4], from: Reg, behind: u32) {
    let [a, b, c, d] = to;
    k.line(format!(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{a}, {b}, {c}, {d}}}, [{from}+{behind}];"
    ));
}

/// The place of a lane whose block's rows are one box. The last box of a matrix that is no whole number of them begins
/// earlier, and a warp stores none of the rows that the block before has.
fn place(k: &mut KernelBuilder, matrix: Int8Matrix) -> Result<Lane, EmitError> {
    let lane = Lane::read(k, matrix.form, matrix.warps())?;
    let [start, warp, last] = words(k);
    k.line(format!("mov.u32 {start}, %ctaid.y;"));
    k.line(format!("mul.lo.u32 {start}, {start}, {SPAN};"));
    k.line(format!("sub.u32 {last}, {}, {SPAN};", lane.rows));
    k.line(format!("min.u32 {last}, {last}, {start};"));
    k.line(format!("mov.u32 {warp}, %tid.y;"));
    k.line(format!(
        "mad.lo.u32 {}, {warp}, {ROWS}, {last};",
        lane.first
    ));
    k.line(format!("max.u32 {}, {}, {start};", lane.own, lane.first));
    Ok(lane)
}

/// What the lane that issues needs for a stage's boxes.
struct Issue {
    maps: [Reg; 3],
    /// The first row and the first token.
    at: [Reg; 2],
    base: Reg,
}

impl Issue {
    /// Queue the stage `behind` stages after the one in `turn`, if `asks` holds.
    fn queue(&self, k: &mut KernelBuilder, (turn, behind): (Reg, u32), asks: Reg) {
        let [stage, slot, to, x, unit, bar] = words(k);
        let ([weights, codes, scales], [first, line], base) = (self.maps, self.at, self.base);
        const { assert!(STAGES.is_power_of_two()) };
        k.line(format!("add.u32 {stage}, {turn}, {behind};"));
        k.line(format!("and.b32 {slot}, {stage}, {};", STAGES - 1));
        k.line(format!("mad.lo.u32 {bar}, {slot}, 8, {base};"));
        k.line(format!("add.u32 {bar}, {bar}, {BARRIERS_AT};"));
        k.line(format!(
            "@{asks} mbarrier.arrive.expect_tx.shared::cta.b64 _, [{bar}], {};",
            CODES + WEIGHTS + SCALES
        ));
        let copy = |k: &mut KernelBuilder, to: Reg, map: Reg, x: Reg, y: Reg| {
            k.line(format!(
                "@{asks} cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes \
                 [{to}], [{map}, {{{x}, {y}}}], [{bar}];"
            ));
        };
        k.line(format!(
            "mad.lo.u32 {to}, {slot}, {}, {base};",
            CODES + WEIGHTS
        ));
        k.line(format!("shl.b32 {x}, {stage}, {};", SPAN.ilog2()));
        copy(k, to, codes, x, line);
        k.line(format!("shr.u32 {unit}, {stage}, 1;"));
        k.line(format!("and.b32 {x}, {stage}, 1;"));
        k.line(format!("shl.b32 {x}, {x}, {};", SPAN.ilog2()));
        k.line(format!("mad.lo.u32 {x}, {unit}, {UNIT}, {x};"));
        k.line(format!("add.u32 {to}, {to}, {CODES};"));
        copy(k, to, weights, x, first);
        k.line(format!("mad.lo.u32 {to}, {slot}, {SCALES}, {base};"));
        k.line(format!("add.u32 {to}, {to}, {SCALES_AT};"));
        k.line(format!("mul.lo.u32 {x}, {stage}, {SCALE};"));
        copy(k, to, scales, x, line);
    }
}
