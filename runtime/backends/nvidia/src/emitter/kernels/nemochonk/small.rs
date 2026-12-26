// =============================================================================
// File: small.rs
// Description: The small `Q8_0` matrices of a Nano prompt block over its FP32 rows, on the FP16 matrix units.
// Example: let kernel = nano_small_rows(target, SmallRows::Rates)?;
// =============================================================================

//! The rates of a GDP layer and the index matrices of a sparse one, under the plan's coded prompt activations. Their rows
//! are read in more bits than a code has. A decode row and the exact plan keep the exact product.
//!
//! **Definition.** The row is rounded to FP16. A code is an FP16 value as it is. The unit sums a weight block of 32 columns
//! in FP32, sixteen at a time, and the sum times the block's scale is added to the output, block after block, one FP32 FMA
//! each. An output needs no other row, so it is its own in every pass. A value that FP16 cannot hold leaves outputs that are
//! no numbers.
//!
//! **Work.** A block has the tokens of [`block_of`] and all rows of the two rate matrices, or [`PRODUCT_ROWS`] rows of another
//! one. It holds two stages of [`STAGE`] columns: one is multiplied while the other fills. Every warp multiplies
//! [`OWN_TOKENS`] tokens of its own.

use super::router::regs;
use super::*;

/// Tokens of a warp. A lane of twice as many would hold twice the sums and the columns on their way, more than it has
/// registers for.
const OWN_TOKENS: u32 = 16;
/// Tokens and warps of a block. A discrete card's block has 48 KB of shared memory ([`Target::most_shared`]), which holds
/// half as many tokens beside the weight rows. An output is its own in either.
const fn block_of(target: Target) -> [u32; 2] {
    let warps = match target {
        Target::Sm86 | Target::Sm89 => 4,
        Target::Sm121a => 8,
    };
    [warps * OWN_TOKENS, warps]
}
/// Weight rows of a block over one matrix.
const PRODUCT_ROWS: u32 = 64;
/// The rows of the widest of them, the index queries.
const MOST_ROWS: u32 = 512;
/// The rows of the beta and the alpha rates, which one block has together.
pub const RATE_ROWS: [u32; 2] = [72, 24];
/// Columns of a stage: two blocks of `Q8_0`.
const STAGE: u32 = 64;
const COLUMNS: u32 = residual::HIDDEN;
const TURNS: u32 = COLUMNS / STAGE / 2;
/// Bytes of a block of the file's weights, of a row of them and of a row of tokens.
const PACKED: u32 = 34;
const PACKED_ROW: u32 = COLUMNS / 32 * PACKED;
const TOKEN_ROW: u32 = 4 * COLUMNS;
/// Shared bytes of a stage's line: its columns, and sixteen bytes that keep eight lines out of each other's banks. A weight
/// row has its two scales there.
const LINE: u32 = 2 * STAGE + 16;
const SCALES: u32 = 2 * STAGE;

/// The matrices that a launch reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SmallRows {
    /// Those of [`RATE_ROWS`]. Bind the second one's weights and output behind the counts, then its rows and any word.
    Rates,
    /// One, whose rows are a multiple of 64.
    One,
}

impl SmallRows {
    /// How a matrix of this encoding, as ggml numbers it, these columns and rows is read, if it is one of them.
    #[must_use]
    pub fn of([code, columns, rows]: [u32; 3]) -> Option<Self> {
        const Q8_0: u32 = 8;
        if (code, columns) != (Q8_0, COLUMNS) {
            return None;
        }
        if RATE_ROWS.contains(&rows) {
            return Some(Self::Rates);
        }
        ((1..=MOST_ROWS).contains(&rows) && rows.is_multiple_of(PRODUCT_ROWS)).then_some(Self::One)
    }

    const fn rows(self) -> u32 {
        match self {
            Self::Rates => RATE_ROWS[0] + RATE_ROWS[1],
            Self::One => PRODUCT_ROWS,
        }
    }
}

/// The launch over a matrix of `rows` rows, the first of the rates under [`SmallRows::Rates`], and `tokens` tokens. Pass the
/// byte lengths of its weights, the FP32 rows and the output.
#[must_use]
pub fn nano_small_rows_grid(
    target: Target,
    of: SmallRows,
    [rows, tokens]: [u32; 2],
    buffers: [usize; 3],
) -> Option<LaunchConfig> {
    let across = match of {
        SmallRows::Rates => (rows == RATE_ROWS[0]).then_some(1)?,
        SmallRows::One => {
            (rows > 0 && rows.is_multiple_of(PRODUCT_ROWS)).then_some(rows / PRODUCT_ROWS)?
        }
    };
    let needs = [
        rows * PACKED_ROW,
        tokens.checked_mul(TOKEN_ROW)?,
        4 * rows * tokens,
    ];
    let fits = buffers
        .into_iter()
        .zip(needs)
        .all(|(has, needs)| has == needs as usize);
    let [own, warps] = block_of(target);
    (fits && tokens > 0).then_some(LaunchConfig {
        grid: [across, tokens.div_ceil(own), 1],
        block: [32, warps, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Multiply the rows. Bind the `Q8_0` weights `[rows,3072]`, the FP32 rows `[tokens,3072]` and the FP32 output
/// `[tokens,rows]`, then `rows` and `tokens`.
/// # Errors
/// Invalid PTX program.
pub fn nano_small_rows(target: Target, of: SmallRows) -> Result<PtxKernel, EmitError> {
    let pair = of == SmallRows::Rates;
    let ([block_tokens, warps], own_tokens) = (block_of(target), OWN_TOKENS);
    let rows_here = of.rows();
    let held = (rows_here + block_tokens) * LINE;
    let mut k = KernelBuilder::new(
        target,
        if pair {
            "nano_small_rates"
        } else {
            "nano_small_rows"
        },
    )?;
    k.exact_block([32, warps, 1])?;
    k.shared(2 * held, 0);
    for name in ["weights", "input", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["rows", "tokens"] {
        k.param(name, ArgKind::U32)?;
    }
    if pair {
        for name in ["others", "behind"] {
            k.param(name, ArgKind::Ptr)?;
        }
        for name in ["other_rows", "unread"] {
            k.param(name, ArgKind::U32)?;
        }
    }
    let [weights, input, out] = ["weights", "input", "out"].map(|name| k.ld_param(name));
    let [weights, input, out] = [weights?, input?, out?];
    let [rows, tokens] = ["rows", "tokens"].map(|name| k.ld_param(name));
    let [rows, tokens] = [rows?, tokens?];
    let [lane, warp, first, token, smem, tmp] = regs(&mut k, RegClass::B32);
    let [line, column] = regs(&mut k, RegClass::B32);
    let zero = k.reg(RegClass::F32);
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {warp}, %tid.y;"));
    k.line(format!("mov.u32 {smem}, smem;"));
    k.line(format!("mov.u32 {first}, %ctaid.x;"));
    k.line(format!("mul.lo.u32 {first}, {first}, {PRODUCT_ROWS};"));
    k.line(format!("mov.u32 {token}, %ctaid.y;"));
    k.line(format!("mul.lo.u32 {token}, {token}, {block_tokens};"));
    k.line(format!(
        "mad.lo.u32 {token}, {warp}, {own_tokens}, {token};"
    ));
    k.line(format!("mov.f32 {zero}, 0f00000000;"));
    k.line(format!("shr.u32 {line}, {lane}, 2;"));
    k.line(format!("and.b32 {column}, {lane}, 3;"));

    // Where the warp's share of the weight rows lies in the file. The last warps of a launch over the rates have the second
    // matrix, and the others the first.
    let share = rows_here / warps;
    let from = weights;
    if pair {
        let first_warps = RATE_ROWS[0] / share;
        debug_assert!(RATE_ROWS.iter().all(|rows| rows.is_multiple_of(share)));
        let others = k.ld_param("others")?;
        let last = k.reg(RegClass::Pred);
        k.line(format!("setp.ge.u32 {last}, {warp}, {first_warps};"));
        k.line(format!("mov.u32 {tmp}, {warp};"));
        k.line(format!("@{last} sub.u32 {tmp}, {warp}, {first_warps};"));
        k.line(format!("@{last} mov.u64 {from}, {others};"));
        k.line(format!(
            "mad.wide.u32 {from}, {tmp}, {}, {from};",
            share * PACKED_ROW
        ));
    } else {
        k.line(format!("mad.lo.u32 {tmp}, {warp}, {share}, {first};"));
        k.line(format!("mad.wide.u32 {from}, {tmp}, {PACKED_ROW}, {from};"));
    }
    // A lane brings eight codes of every fourth row of the share, and some of its scales.
    let [four, eight, block, bits, to] = regs(&mut k, RegClass::B32);
    let scales = k.reg(RegClass::B64);
    k.line(format!("mov.u64 {scales}, {from};"));
    k.line(format!("shr.u32 {four}, {lane}, 3;"));
    k.line(format!("and.b32 {eight}, {lane}, 7;"));
    k.line(format!(
        "mad.wide.u32 {from}, {four}, {PACKED_ROW}, {from};"
    ));
    // The codes of the first block begin behind two bytes of its scale, and those of the second at a word.
    k.line(format!("shr.u32 {block}, {eight}, 2;"));
    k.line(format!("mad.wide.u32 {from}, {eight}, 8, {from};"));
    k.line(format!("mad.wide.u32 {from}, {block}, 4, {from};"));
    k.line(format!("sub.u32 {bits}, 1, {block};"));
    let ahead = k.reg(RegClass::B64);
    k.line(format!("mad.wide.u32 {ahead}, {bits}, 4, {from};"));
    k.line(format!("mul.lo.u32 {bits}, {bits}, 16;"));
    k.line(format!(
        "mad.lo.u32 {to}, {warp}, {}, {smem};",
        share * LINE
    ));
    let scale_to = k.reg(RegClass::B32);
    k.line(format!("shr.u32 {tmp}, {lane}, 1;"));
    k.line(format!("mad.lo.u32 {scale_to}, {tmp}, {LINE}, {to};"));
    k.line(format!(
        "mad.wide.u32 {scales}, {tmp}, {PACKED_ROW}, {scales};"
    ));
    k.line(format!("and.b32 {tmp}, {lane}, 1;"));
    k.line(format!("mad.lo.u32 {scale_to}, {tmp}, 4, {scale_to};"));
    k.line(format!("mad.wide.u32 {scales}, {tmp}, {PACKED}, {scales};"));
    k.line(format!("mad.lo.u32 {to}, {four}, {LINE}, {to};"));
    k.line(format!("mad.lo.u32 {to}, {eight}, 16, {to};"));
    // Sixteen rows of the share have their scales in one load, and the rest in another.
    let turns_of_scales = share.div_ceil(16);
    let scaled: Vec<Option<Reg>> = (0..turns_of_scales)
        .map(|i| {
            let left = 2 * share.saturating_sub(16 * i);
            (left < 32).then(|| {
                let has = k.reg(RegClass::Pred);
                k.line(format!("setp.lt.u32 {has}, {lane}, {left};"));
                has
            })
        })
        .collect();
    // It brings four columns of each of its warp's tokens, and past the last token of the pass zeros.
    let taken = k.reg(RegClass::B32);
    k.line(format!(
        "mad.wide.u32 {input}, {token}, {TOKEN_ROW}, {input};"
    ));
    k.line(format!("and.b32 {tmp}, {lane}, 15;"));
    k.line(format!("mad.wide.u32 {input}, {tmp}, 16, {input};"));
    k.line(format!(
        "mad.lo.u32 {taken}, {warp}, {}, {smem};",
        own_tokens * LINE
    ));
    k.line(format!("mad.lo.u32 {taken}, {tmp}, 8, {taken};"));
    k.line(format!("shr.u32 {tmp}, {lane}, 4;"));
    k.line(format!(
        "mad.wide.u32 {input}, {tmp}, {TOKEN_ROW}, {input};"
    ));
    k.line(format!("mad.lo.u32 {taken}, {tmp}, {LINE}, {taken};"));
    let real = (0..own_tokens / 2).map(|i| {
        let real = k.reg(RegClass::Pred);
        let at = k.reg(RegClass::B32);
        k.line(format!("add.u32 {at}, {token}, {tmp};"));
        k.line(format!("add.u32 {at}, {at}, {};", 2 * i));
        k.line(format!("setp.lt.u32 {real}, {at}, {tokens};"));
        real
    });
    let real: Vec<Reg> = real.collect();

    // What a lane has asked for: words of the weights, scales, and columns of the tokens.
    let words: Vec<[Reg; 3]> = (0..share / 4)
        .map(|_| regs(&mut k, RegClass::B32))
        .collect();
    let halves: Vec<Reg> = scaled.iter().map(|_| k.reg(RegClass::B16)).collect();
    let columns: Vec<[Reg; 4]> = real.iter().map(|_| regs(&mut k, RegClass::F32)).collect();
    let guard = |has: Option<Reg>| has.map(|has| format!("@{has} ")).unwrap_or_default();
    let ask = |k: &mut KernelBuilder, stages: u32| {
        for (i, [a, b, c]) in (0..).zip(&words) {
            let at = 4 * i * PACKED_ROW + stages * 2 * PACKED;
            for (word, from, at) in [(a, from, at), (b, from, at + 4), (c, ahead, at + 4)] {
                k.line(format!("ld.global.u32 {word}, [{from}+{at}];"));
            }
        }
        for (i, (half, has)) in (0..).zip(halves.iter().zip(&scaled)) {
            let at = 16 * i * PACKED_ROW + stages * 2 * PACKED;
            let guard = guard(*has);
            k.line(format!("{guard}ld.global.b16 {half}, [{scales}+{at}];"));
        }
        for (i, (columns, real)) in (0..).zip(columns.iter().zip(&real)) {
            let [a, b, c, d] = columns;
            for v in columns {
                k.line(format!("mov.f32 {v}, {zero};"));
            }
            k.line(format!(
                "@{real} ld.global.v4.f32 {{{a}, {b}, {c}, {d}}}, [{input}+{}];",
                2 * i * TOKEN_ROW + stages * 4 * STAGE
            ));
        }
    };
    let store = |k: &mut KernelBuilder, stage: u32| {
        for (i, [a, b, c]) in (0..).zip(&words) {
            let mut pairs = Vec::with_capacity(4);
            for [low, high] in [[a, b], [b, c]] {
                let codes = k.reg(RegClass::B32);
                k.line(format!("shf.r.wrap.b32 {codes}, {low}, {high}, {bits};"));
                pairs.extend(whole_halves(k, codes));
            }
            let at = stage * held + 4 * i * LINE;
            k.line(format!(
                "st.shared.v4.b32 [{to}+{at}], {{{}, {}, {}, {}}};",
                pairs[0], pairs[1], pairs[2], pairs[3]
            ));
        }
        for (i, (half, has)) in (0..).zip(halves.iter().zip(&scaled)) {
            let scale = k.reg(RegClass::F32);
            let at = stage * held + 16 * i * LINE + SCALES;
            let guard = guard(*has);
            k.line(format!("cvt.f32.f16 {scale}, {half};"));
            k.line(format!("{guard}st.shared.f32 [{scale_to}+{at}], {scale};"));
        }
        for (i, columns) in (0..).zip(&columns) {
            let [a, b, c, d]: [Reg; 4] = columns.map(|v| {
                let half = k.reg(RegClass::B16);
                k.line(format!("cvt.rn.f16.f32 {half}, {v};"));
                half
            });
            let at = stage * held + (rows_here + 2 * i) * LINE;
            k.line(format!(
                "st.shared.v4.b16 [{taken}+{at}], {{{a}, {b}, {c}, {d}}};"
            ));
        }
    };

    // A lane reads line `line` of eight, eight bytes of sixteen columns.
    let [a_at, b_at, scale_at] = regs(&mut k, RegClass::B32);
    k.line(format!("mad.lo.u32 {b_at}, {line}, {LINE}, {smem};"));
    k.line(format!("mad.lo.u32 {b_at}, {column}, 8, {b_at};"));
    k.line(format!(
        "mad.lo.u32 {a_at}, {warp}, {}, {b_at};",
        own_tokens * LINE
    ));
    k.line(format!(
        "mad.lo.u32 {scale_at}, {column}, {}, {smem};",
        2 * LINE
    ));
    let eights = rows_here as usize / 8;
    let sixteens = own_tokens / 16;
    let sums: Vec<Vec<[Reg; 4]>> = (0..eights)
        .map(|_| (0..sixteens).map(|_| regs(&mut k, RegClass::F32)).collect())
        .collect();
    for sum in sums.iter().flatten().flatten() {
        k.line(format!("mov.f32 {sum}, {zero};"));
    }
    let turn = k.reg(RegClass::B32);
    let more = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {turn}, 1;"));
    ask(&mut k, 0);
    store(&mut k, 0);
    ask(&mut k, 1);
    k.line(".pragma \"nounroll\";");
    k.label("next_turn")?;
    k.line(format!("setp.lt.u32 {more}, {turn}, {TURNS};"));
    for stage in 0..2 {
        k.line("bar.sync 0;");
        if stage == 0 {
            store(&mut k, 1);
            k.line(format!("@!{more} bra last_asked;"));
            ask(&mut k, 2);
            k.label("last_asked")?;
        } else {
            k.line(format!("@!{more} bra last_stored;"));
            store(&mut k, 0);
            ask(&mut k, 3);
            k.label("last_stored")?;
        }
        for packed in 0..2 {
            let mut tokens = Vec::with_capacity(2);
            for step in 0..2 {
                let at = stage * held + rows_here * LINE + (2 * packed + step) * 32;
                let tiles = (0..sixteens).map(|sixteen| {
                    let [low, high] =
                        [0, 8].map(|below| two(&mut k, a_at, at + (16 * sixteen + below) * LINE));
                    [low[0], high[0], low[1], high[1]]
                });
                tokens.push(tiles.collect::<Vec<[Reg; 4]>>());
            }
            for (eight, sums) in (0..).zip(&sums) {
                let at = stage * held + 8 * eight * LINE;
                let scale: [Reg; 2] = std::array::from_fn(|side| {
                    let scale = k.reg(RegClass::F32);
                    let at = at + SCALES + 4 * packed + side as u32 * LINE;
                    k.line(format!("ld.shared.f32 {scale}, [{scale_at}+{at}];"));
                    scale
                });
                let mut parts = vec![[zero; 4]; sixteens as usize];
                for (step, tokens) in (0..).zip(&tokens) {
                    let b = two(&mut k, b_at, at + (2 * packed + step) * 32);
                    for (a, part) in tokens.iter().zip(&mut parts) {
                        let next = regs(&mut k, RegClass::F32);
                        k.mma_f16_m16n8k16_to(next, *a, b, *part)?;
                        *part = next;
                    }
                }
                for (sums, parts) in sums.iter().zip(parts) {
                    for (i, (sum, part)) in sums.iter().zip(parts).enumerate() {
                        k.line(format!(
                            "fma.rn.f32 {sum}, {part}, {}, {sum};",
                            scale[i % 2]
                        ));
                    }
                }
            }
        }
    }
    for (at, stride) in [
        (from, 4 * PACKED),
        (ahead, 4 * PACKED),
        (scales, 4 * PACKED),
        (input, 8 * STAGE),
    ] {
        k.line(format!("add.u64 {at}, {at}, {stride};"));
    }
    k.line(format!("add.u32 {turn}, {turn}, 1;"));
    k.line(format!("@{more} bra next_turn;"));

    // An output line has the rows of its matrix side by side.
    k.line(format!("add.u32 {token}, {token}, {line};"));
    k.line(format!("mad.wide.u32 {out}, {first}, 4, {out};"));
    let own = lines(&mut k, [out, rows, token, column]);
    let behind = if pair {
        let [out, rows] = [k.ld_param("behind")?, k.ld_param("other_rows")?];
        Some(lines(&mut k, [out, rows, token, column]))
    } else {
        None
    };
    for eight in 0..own_tokens as usize / 8 {
        let test = k.reg(RegClass::Pred);
        k.line(format!("add.u32 {tmp}, {token}, {};", 8 * eight));
        k.line(format!("setp.lt.u32 {test}, {tmp}, {tokens};"));
        for (group, sums) in sums.iter().enumerate() {
            let row = 8 * group as u32;
            let (at, row) = match &behind {
                Some(behind) if row >= RATE_ROWS[0] => (behind[eight], row - RATE_ROWS[0]),
                _ => (own[eight], row),
            };
            let [a, b, c, d] = sums[eight / 2];
            let [low, high] = [[a, b], [c, d]][eight % 2];
            k.line(format!(
                "@{test} st.global.v2.f32 [{at}+{}], {{{low}, {high}}};",
                4 * row
            ));
        }
    }
    k.line("ret;");
    k.finish()
}

/// Where a lane's outputs of its first token begin in an output of `rows` values a token, and of the tokens eight, sixteen and
/// twenty-four behind it.
fn lines(k: &mut KernelBuilder, [out, rows, token, column]: [Reg; 4]) -> [Reg; 4] {
    let wide = k.reg(RegClass::B64);
    k.line(format!("mul.wide.u32 {wide}, {token}, {rows};"));
    k.line(format!("shl.b64 {wide}, {wide}, 2;"));
    k.line(format!("add.u64 {wide}, {wide}, {out};"));
    k.line(format!("mad.wide.u32 {wide}, {column}, 8, {wide};"));
    std::array::from_fn(|eight| {
        let at = k.reg(RegClass::B64);
        k.line(format!("mul.wide.u32 {at}, {rows}, {};", 32 * eight));
        k.line(format!("add.u64 {at}, {at}, {wide};"));
        at
    })
}

/// Eight shared bytes: the FP16 values of four columns.
fn two(k: &mut KernelBuilder, from: Reg, at: u32) -> [Reg; 2] {
    let two: [Reg; 2] = regs(k, RegClass::B32);
    k.line(format!(
        "ld.shared.v2.b32 {{{}, {}}}, [{from}+{at}];",
        two[0], two[1]
    ));
    two
}

/// Four signed codes as FP16 values, exact: a code and 128 is the low byte of 1,536 and what lies above it.
fn whole_halves(k: &mut KernelBuilder, codes: Reg) -> [Reg; 2] {
    let [up, less] = regs(k, RegClass::B32);
    k.line(format!("xor.b32 {up}, {codes}, 0x80808080;"));
    k.line(format!("mov.u32 {less}, 0xe680e680;"));
    [0x4140, 0x4342].map(|pick| {
        let two = k.reg(RegClass::B32);
        k.line(format!("prmt.b32 {two}, {up}, 0, {pick};"));
        k.line(format!("or.b32 {two}, {two}, 0x66006600;"));
        k.line(format!("add.rn.f16x2 {two}, {two}, {less};"));
        two
    })
}

#[cfg(test)]
mod tests;
