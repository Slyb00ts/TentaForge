// =============================================================================
// File: bf16.rs
// Description: The products of the release's BF16 matrices over the rows of a Nano prompt pass, on the BF16 matrix units.
// Example: let kernel = nano_bf16_product(target, Stored::Sums, Lift::Exponents)?; let grid = nano_bf16_grid(shape, 2048, bytes, stored)?;
// =============================================================================

//! The release stores its dense matrices in BF16. The exact plan multiplies them in FP32. Here the row alone is rounded, once, to BF16
//! (to nearest, ties to even), and the matrix stays as the file has it: every bit, in the order of the file.
//!
//! **Definition.** With `x'` the rounded row, an output is the sum of `w * x'` over the columns. The unit sums sixteen columns at a time
//! in FP32, in the order of the columns. It cuts off what lies below the last place of the largest magnitude that it meets, its own sum
//! among them, so a long chain behind one large product would lose a little of every small one. The columns are therefore cut into
//! equal parts, as long as the width of the matrix alone says ([`MatrixShare::part`]). Each part starts from zero, and their sums are
//! added in order. So a row's bits depend on the row and the matrix: not on the pass, its place in it, the rows beside it or a share
//! of the matrix's rows.
//!
//! **Domain.** Every weight is a number below `2^6` in magnitude, which a load checks. Every `|x|` is below `2^64`. A row with another
//! value, infinity or no number raises its word in [`nano_bf16_rows`], before any product reads it. Nothing is clipped or zeroed.
//! Inside the domain a sum of 12,288 columns stays below `2^84`.
//!
//! **Subnormal values.** PTX leaves their handling by the BF16 unit open, and the release has 150,445 such weights. [`Lift::Exponents`]
//! moves the weights by `2^24` and the rows by `2^7` as a lane holds them, which is exact and leaves no operand subnormal, and the
//! finished sum by `2^-31`. It also keeps products near the least FP32 value, of which the unit cuts off a part of each. The form
//! without it loses them. Only the tests have it, to show what a unit does.
//!
//! **Work.** A block has [`ROWS_A_BLOCK`] weight rows and [`TOKENS_A_BLOCK`] tokens and holds two stages of [`STAGE`] columns: one is multiplied while
//! the other fills. The blocks that read the same weights follow each other, and a stripe of tokens is short enough for the second
//! cache to hold it until the last weights have met it.

use super::router::regs;
use super::*;
use crate::emitter::kernels::nano_prefill::activated;

#[cfg(test)]
pub(crate) mod columns;
pub mod experts;
#[cfg(test)]
pub(crate) mod tiles;

/// Weight rows and tokens of a block, and columns that it holds of them at a time.
const ROWS_A_BLOCK: u32 = 64;
const TOKENS_A_BLOCK: u32 = 128;
const STAGE: u32 = 64;
/// Bytes of a line of a stage, of its weights, and of a whole stage.
const LINE: u32 = 2 * STAGE;
const WEIGHTS: u32 = ROWS_A_BLOCK * LINE;
const HELD: u32 = WEIGHTS + TOKENS_A_BLOCK * LINE;
/// Bytes of the rounded rows that the blocks of a stripe read.
const STRIPE: u32 = 12 << 20;
/// The narrowest and the widest matrix of the model.
const NARROWEST: u32 = 768;
const WIDEST: u32 = 12_288;
/// The fewest parts of a sum.
const PARTS: u32 = 24;
/// Values that a block of the rounding reads.
const ROUNDED: u32 = 1024;
/// Every value of a row lies below this magnitude, or the row's word is raised.
pub const ROW_LIMIT: f32 = 18_446_744_073_709_551_616.0;
/// Every weight lies below this magnitude.
pub const WEIGHT_LIMIT: f32 = 64.0;

/// Whether the bytes of a BF16 matrix are weights of the domain. What is no number or infinite is not.
#[must_use]
pub fn bf16_weights_fit(bytes: &[u8]) -> bool {
    let limit = (WEIGHT_LIMIT.to_bits() >> 16) as u16;
    let (words, rest) = bytes.as_chunks::<2>();
    rest.is_empty()
        && words
            .iter()
            .all(|word| u16::from_le_bytes(*word) & 0x7fff < limit)
}

/// What a product stores.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stored {
    /// The sums in FP32.
    Sums,
    /// The model's function of each sum, rounded to BF16: the row that the matrix behind it reads.
    Activated,
}

impl Stored {
    const fn bytes(self) -> usize {
        match self {
            Self::Sums => 4,
            Self::Activated => 2,
        }
    }
}

/// Whether the operands are moved away from the subnormal values for the product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lift {
    /// Near the least FP32 value the unit cuts off a part of each of many products, which no cut of the sum mends. So the form exists in
    /// tests alone.
    #[cfg(test)]
    None,
    /// The sums keep both lifts, and the rows of the operands lie at strides of their own: a quarter of a matrix ([`columns`]).
    #[cfg(test)]
    Kept,
    Exponents,
}

/// How the weights lie.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bank {
    /// In the order of the file.
    File,
    /// In the tiles of the decode rows ([`tiles`]).
    #[cfg(test)]
    Tiles,
}

/// A copy of each thread into every stage.
struct Piece {
    from: Reg,
    to: Reg,
    /// Its bytes in the shared memory of a stage.
    at: u32,
    /// Bytes in card memory from `from` to those of the first stage.
    far: u32,
    /// Bytes in card memory from a stage to the next.
    stage: u32,
    copy: &'static str,
    bytes: u32,
}

/// A matrix, or a share of its rows, as a launch sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MatrixShare {
    pub rows: u32,
    pub columns: u32,
}

impl MatrixShare {
    /// Columns of a part: the largest power of two in a [`PARTS`]th of the columns, and no more than a turn.
    fn part(self) -> Option<u32> {
        let whole = self.rows > 0
            && self.rows.is_multiple_of(ROWS_A_BLOCK)
            && (NARROWEST..=WIDEST).contains(&self.columns)
            && self.columns.is_multiple_of(2 * STAGE);
        whole.then(|| (1 << (self.columns / PARTS).ilog2()).min(2 * STAGE))
    }
}

/// The tokens that a product can be launched over.
fn launched(tokens: u32) -> Option<u32> {
    (1..=i32::MAX as u32).contains(&tokens).then_some(tokens)
}

/// The launch of [`nano_bf16_rows`] over so many tokens of a width. Pass the byte lengths of the FP32 rows, the BF16 rows and the words.
#[must_use]
pub fn nano_bf16_rows_grid(
    tokens: usize,
    columns: usize,
    buffers: [usize; 3],
) -> Option<LaunchConfig> {
    let [count, width] = [tokens, columns].map(|n| u32::try_from(n).ok().filter(|&n| n > 0));
    let (count, width) = (count?, width?);
    let values = tokens.checked_mul(columns)?;
    let needs = [values.checked_mul(4)?, 2 * values, 4 * tokens];
    let fits = buffers
        .into_iter()
        .zip(needs)
        .all(|(has, need)| has >= need);
    (fits && width <= WIDEST && width.is_multiple_of(4) && count <= u32::from(u16::MAX)).then_some(
        LaunchConfig {
            grid: [width.div_ceil(ROUNDED), count, 1],
            block: [ROUNDED / 4, 1, 1],
            dynamic_shared_bytes: 0,
        },
    )
}

/// Round rows to BF16. Bind the FP32 rows `[tokens,columns]`, the BF16 rows and a word a token, then the columns. The lowest
/// bit of a word is set where its row leaves the domain. Its other bits stay, and so does the word of any other row.
/// # Errors
/// Invalid PTX program.
pub fn nano_bf16_rows(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_bf16_rows")?;
    k.exact_block([ROUNDED / 4, 1, 1])?;
    for name in ["input", "out", "words"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("columns", ArgKind::U32)?;
    let [input, out, words] = ["input", "out", "words"].map(|name| k.ld_param(name));
    let [input, out, words] = [input?, out?, words?];
    let columns = k.ld_param("columns")?;
    let [column, block, token] = [(); 3].map(|()| k.reg(RegClass::B32));
    let at = k.reg(RegClass::B64);
    let [past, bad, any] = [(); 3].map(|()| k.reg(RegClass::Pred));
    k.line(format!("mov.u32 {column}, %tid.x;"));
    k.line(format!("mov.u32 {block}, %ctaid.x;"));
    k.line(format!(
        "mad.lo.u32 {column}, {block}, {}, {column};",
        ROUNDED / 4
    ));
    k.line(format!("shl.b32 {column}, {column}, 2;"));
    k.line(format!("setp.ge.u32 {past}, {column}, {columns};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mov.u32 {token}, %ctaid.y;"));
    k.line(format!("mad.wide.u32 {words}, {token}, 4, {words};"));
    k.line(format!("mul.wide.u32 {at}, {token}, {columns};"));
    let wide = k.reg(RegClass::B64);
    k.line(format!("cvt.u64.u32 {wide}, {column};"));
    k.line(format!("add.u64 {at}, {at}, {wide};"));
    for (pointer, shift) in [(input, 2), (out, 1)] {
        let by = k.reg(RegClass::B64);
        k.line(format!("shl.b64 {by}, {at}, {shift};"));
        k.line(format!("add.u64 {pointer}, {pointer}, {by};"));
    }
    let values: [Reg; 4] = regs(&mut k, RegClass::F32);
    let [a, b, c, d] = values;
    k.line(format!(
        "ld.global.v4.f32 {{{a}, {b}, {c}, {d}}}, [{input}];"
    ));
    k.line(format!("setp.ne.u32 {any}, 0, 0;"));
    let size = k.reg(RegClass::F32);
    for value in values {
        // also true for what is no number
        k.line(format!("abs.f32 {size}, {value};"));
        k.line(format!(
            "setp.geu.f32 {bad}, {size}, 0f{:08X};",
            ROW_LIMIT.to_bits()
        ));
        k.line(format!("or.pred {any}, {any}, {bad};"));
    }
    let [low, high] = [[b, a], [d, c]].map(|[upper, lower]| {
        let two = k.reg(RegClass::B32);
        k.line(format!("cvt.rn.bf16x2.f32 {two}, {upper}, {lower};"));
        two
    });
    k.line(format!("st.global.v2.b32 [{out}], {{{low}, {high}}};"));
    let one = k.reg(RegClass::B32);
    k.line(format!("mov.b32 {one}, 1;"));
    // several lanes and blocks may find a value of the same row
    k.line(format!("@{any} red.global.or.b32 [{words}], {one};"));
    k.line("ret;");
    k.finish()
}

/// The launch of [`nano_bf16_product`] over so many tokens. Pass the byte lengths of the matrix, the BF16 rows and the outputs.
#[must_use]
pub fn nano_bf16_grid(
    matrix: MatrixShare,
    tokens: usize,
    buffers: [usize; 3],
    stored: Stored,
) -> Option<LaunchConfig> {
    matrix.part()?;
    let count = launched(u32::try_from(tokens).ok()?)?;
    let [rows, columns] = [matrix.rows, matrix.columns].map(|n| n as usize);
    let needs = [
        rows.checked_mul(2 * columns)?,
        tokens.checked_mul(2 * columns)?,
        tokens.checked_mul(rows * stored.bytes())?,
    ];
    let fits = buffers
        .into_iter()
        .zip(needs)
        .all(|(has, need)| has >= need);
    let blocks = count.div_ceil(TOKENS_A_BLOCK);
    let stripe = (STRIPE / (TOKENS_A_BLOCK * 2 * matrix.columns)).clamp(1, blocks);
    let grid = [stripe, matrix.rows / ROWS_A_BLOCK, blocks.div_ceil(stripe)];
    let held = grid[1..].iter().all(|&n| n <= u32::from(u16::MAX));
    (fits && held).then_some(LaunchConfig {
        grid,
        block: [32, 4, 1],
        dynamic_shared_bytes: 0,
    })
}

/// What a launch binds behind the three views: the rows of the matrix, its columns, the tokens and the columns of a part.
#[must_use]
pub fn nano_bf16_words(matrix: MatrixShare, tokens: u32) -> Option<[u32; 4]> {
    let part = matrix.part()?;
    Some([matrix.rows, matrix.columns, launched(tokens)?, part])
}

/// Multiply a BF16 matrix by rounded rows. Bind the matrix `[rows,columns]` as the file has it, the BF16 rows `[tokens,columns]` and
/// the outputs `[tokens,rows]`, then the words of [`nano_bf16_words`].
/// # Errors
/// Invalid PTX program.
pub fn nano_bf16_product(
    target: Target,
    stored: Stored,
    lift: Lift,
) -> Result<PtxKernel, EmitError> {
    product(target, stored, lift, Bank::File)
}

fn product(target: Target, stored: Stored, lift: Lift, bank: Bank) -> Result<PtxKernel, EmitError> {
    let (name, divided) = match (stored, lift) {
        #[cfg(test)]
        (Stored::Sums, Lift::None) => ("nano_bf16_product", false),
        #[cfg(test)]
        (Stored::Activated, Lift::None) => ("nano_bf16_product_up", false),
        #[cfg(test)]
        (Stored::Sums, Lift::Kept) => ("nano_bf16_quarter", true),
        #[cfg(test)]
        (Stored::Activated, Lift::Kept) => {
            return Err(EmitError::BadOperand("a lifted sum under the function"));
        }
        (Stored::Sums, Lift::Exponents) => ("nano_bf16_product_lifted", false),
        (Stored::Activated, Lift::Exponents) => ("nano_bf16_product_lifted_up", false),
    };
    let name = match bank {
        Bank::File => name,
        #[cfg(test)]
        Bank::Tiles => tiles::name(stored, lift)?,
    };
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([32, 4, 1])?;
    k.shared(2 * HELD, 0);
    for name in ["weights", "input", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["rows", "columns", "tokens", "part"] {
        k.param(name, ArgKind::U32)?;
    }
    // the rows of which operand lie at a stride of their own
    let strides: &[(usize, &str)] = match bank {
        Bank::File if divided => &[(0, "weight_stride"), (1, "input_stride")],
        Bank::File => &[],
        #[cfg(test)]
        Bank::Tiles => {
            k.param(tiles::UNIT, ArgKind::U32)?;
            &[(1, "input_stride")]
        }
    };
    for (_, name) in strides {
        k.param(name, ArgKind::U32)?;
    }
    let [weights, input, out] = ["weights", "input", "out"].map(|name| k.ld_param(name));
    let [weights, input, out] = [weights?, input?, out?];
    let [rows, columns, tokens, part] =
        ["rows", "columns", "tokens", "part"].map(|name| k.ld_param(name));
    let [rows, columns, tokens, part] = [rows?, columns?, tokens?, part?];
    let [lane, warp, thread, row, token, tmp, held] = [(); 7].map(|()| k.reg(RegClass::B32));
    let [test, more] = [(); 2].map(|()| k.reg(RegClass::Pred));
    k.line(format!("mov.u32 {token}, %ctaid.z;"));
    k.line(format!("mov.u32 {tmp}, %nctaid.x;"));
    k.line(format!("mul.lo.u32 {token}, {token}, {tmp};"));
    k.line(format!("mov.u32 {tmp}, %ctaid.x;"));
    k.line(format!("add.u32 {token}, {token}, {tmp};"));
    k.line(format!("mul.lo.u32 {token}, {token}, {TOKENS_A_BLOCK};"));
    // the last stripe may have fewer blocks
    k.line(format!("setp.ge.u32 {test}, {token}, {tokens};"));
    k.line(format!("@{test} ret;"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    k.line(format!("mul.lo.u32 {row}, {row}, {ROWS_A_BLOCK};"));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {warp}, %tid.y;"));
    k.line(format!("mad.lo.u32 {thread}, {warp}, 32, {lane};"));
    k.line(format!("mov.u32 {held}, smem;"));

    // A thread copies one eight of every sixteenth line. The eights of a line lie at the exclusive or of their place and the line, so
    // that the loads of a product meet in no bank. A line past the last token is the last one again, and its outputs go nowhere.
    let [line, eight, to, last] = [(); 4].map(|()| k.reg(RegClass::B32));
    let pitch = k.reg(RegClass::B64);
    k.line(format!("shr.u32 {line}, {thread}, 3;"));
    k.line(format!("and.b32 {eight}, {thread}, 7;"));
    k.line(format!("mad.lo.u32 {to}, {line}, {LINE}, {held};"));
    k.line(format!("xor.b32 {tmp}, {eight}, {line};"));
    k.line(format!("and.b32 {tmp}, {tmp}, 7;"));
    k.line(format!("mad.lo.u32 {to}, {tmp}, 16, {to};"));
    k.line(format!("sub.u32 {last}, {tokens}, 1;"));
    k.line(format!("mul.wide.u32 {pitch}, {columns}, 2;"));
    let mut pitches = [pitch; 2];
    for &(which, name) in strides {
        let stride = k.ld_param(name)?;
        let pitch = k.reg(RegClass::B64);
        pitches[which] = pitch;
        k.line(format!("mul.wide.u32 {pitch}, {stride}, 2;"));
    }
    let (mut pieces, lines) = match bank {
        Bank::File => (Vec::new(), 0),
        #[cfg(test)]
        Bank::Tiles => {
            let pieces = tiles::pieces(&mut k, [row, thread, held], weights)?;
            (pieces, ROWS_A_BLOCK / 16)
        }
    };
    for i in lines..(ROWS_A_BLOCK + TOKENS_A_BLOCK) / 16 {
        let from = k.reg(RegClass::B64);
        let token_line = i.checked_sub(ROWS_A_BLOCK / 16);
        let (base, first, own, pitch) = match token_line {
            None => (weights, row, i, pitches[0]),
            Some(own) => (input, token, own, pitches[1]),
        };
        k.line(format!("add.u32 {tmp}, {first}, {line};"));
        k.line(format!("add.u32 {tmp}, {tmp}, {};", 16 * own));
        if token_line.is_some() {
            k.line(format!("min.u32 {tmp}, {tmp}, {last};"));
        }
        k.line(format!("cvt.u64.u32 {from}, {tmp};"));
        k.line(format!("mad.lo.u64 {from}, {from}, {pitch}, {base};"));
        k.line(format!("mad.wide.u32 {from}, {eight}, 16, {from};"));
        pieces.push(Piece {
            from,
            to,
            at: 16 * i * LINE,
            far: 0,
            stage: LINE,
            copy: "cp.async.cg.shared.global",
            bytes: 16,
        });
    }
    let bring = |k: &mut KernelBuilder, stage: u32, ahead: u32| {
        for piece in &pieces {
            k.line(format!(
                "{} [{}+{}], [{}+{}], {};",
                piece.copy,
                piece.to,
                stage * HELD + piece.at,
                piece.from,
                piece.far + ahead * piece.stage,
                piece.bytes
            ));
        }
        k.line("cp.async.commit_group;");
    };

    // Two warps share the weights and two the tokens. A lane loads line `place` of four eights.
    let [place, side, quarter] = [(); 3].map(|()| k.reg(RegClass::B32));
    k.line(format!("and.b32 {place}, {lane}, 7;"));
    k.line(format!("bfe.u32 {side}, {lane}, 3, 1;"));
    k.line(format!("shr.u32 {quarter}, {lane}, 4;"));
    let [first, second, half] = [(); 3].map(|()| k.reg(RegClass::B32));
    k.line(format!("and.b32 {half}, {warp}, 1;"));
    k.line(format!("mad.lo.u32 {first}, {half}, 32, {place};"));
    k.line(format!("mad.lo.u32 {first}, {side}, 8, {first};"));
    k.line(format!("mad.lo.u32 {first}, {first}, {LINE}, {held};"));
    k.line(format!("shr.u32 {warp}, {warp}, 1;"));
    k.line(format!("mad.lo.u32 {second}, {warp}, 64, {place};"));
    k.line(format!("mad.lo.u32 {second}, {quarter}, 8, {second};"));
    k.line(format!("mad.lo.u32 {second}, {second}, {LINE}, {held};"));
    let places = |k: &mut KernelBuilder, line: Reg, low: Reg| -> [Reg; 4] {
        std::array::from_fn(|i| {
            let at = k.reg(RegClass::B32);
            k.line(format!("xor.b32 {at}, {low}, {place};"));
            k.line(format!("xor.b32 {at}, {at}, {};", 2 * i));
            k.line(format!("mad.lo.u32 {at}, {at}, 16, {line};"));
            at
        })
    };
    let a_at = places(&mut k, first, quarter);
    let b_at = places(&mut k, second, side);

    let sums: [[[Reg; 4]; 8]; 2] =
        std::array::from_fn(|_| std::array::from_fn(|_| regs(&mut k, RegClass::F32)));
    let totals: [[[Reg; 4]; 8]; 2] =
        std::array::from_fn(|_| std::array::from_fn(|_| regs(&mut k, RegClass::F32)));
    let all = |of: &[[[Reg; 4]; 8]; 2]| of.as_flattened().as_flattened().to_vec();
    for (sum, total) in all(&sums).into_iter().zip(all(&totals)) {
        k.line(format!("mov.b32 {sum}, 0f00000000;"));
        // the addition of the first part gives its bits
        k.line(format!("mov.b32 {total}, 0f80000000;"));
    }
    // two BF16 values: 2^24, 2^7 and the zero whose addition changes nothing
    let lifts = (divided || lift == Lift::Exponents).then(|| {
        [0x4b80_4b80_u32, 0x4300_4300, 0x8000_8000].map(|bits| {
            let word = k.reg(RegClass::B32);
            k.line(format!("mov.b32 {word}, 0x{bits:08x};"));
            word
        })
    });
    let four = |k: &mut KernelBuilder, at: Reg, bytes: u32, which: usize| -> [Reg; 4] {
        let words: [Reg; 4] = regs(k, RegClass::B32);
        let [a, b, c, d] = words;
        k.line(format!(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{a}, {b}, {c}, {d}}}, [{at}+{bytes}];"
        ));
        if let Some(lifts) = lifts {
            let [by, zero] = [lifts[which], lifts[2]];
            for word in words {
                k.line(format!("fma.rn.bf16x2 {word}, {word}, {by}, {zero};"));
            }
        }
        words
    };

    let add_part = |k: &mut KernelBuilder| {
        for (sum, total) in all(&sums).into_iter().zip(all(&totals)) {
            k.line(format!("add.rn.f32 {total}, {total}, {sum};"));
            k.line(format!("mov.b32 {sum}, 0f00000000;"));
        }
    };
    let turns = k.reg(RegClass::B32);
    let [quarters, halves] = [(); 2].map(|()| k.reg(RegClass::Pred));
    k.line(format!("shr.u32 {turns}, {columns}, 7;"));
    k.line(format!("setp.le.u32 {quarters}, {part}, {};", STAGE / 2));
    k.line(format!("setp.le.u32 {halves}, {part}, {STAGE};"));
    bring(&mut k, 0, 0);
    k.line(".pragma \"nounroll\";");
    k.label("next_turn")?;
    k.line(format!("sub.u32 {turns}, {turns}, 1;"));
    k.line(format!("setp.ne.u32 {more}, {turns}, 0;"));
    for stage in 0..2 {
        k.line("cp.async.wait_group 0;");
        k.line("bar.sync 0;");
        if stage == 0 {
            bring(&mut k, 1, 1);
        } else {
            k.line(format!("@!{more} bra last_brought;"));
            bring(&mut k, 0, 2);
            k.label("last_brought")?;
        }
        for (step, (a_at, b_at)) in a_at.into_iter().zip(b_at).enumerate() {
            let a = [0, 1].map(|half| four(&mut k, a_at, stage * HELD + half * 16 * LINE, 0));
            for pair in 0..4 {
                let at = stage * HELD + WEIGHTS + pair as u32 * 16 * LINE;
                let [b, c, d, e] = four(&mut k, b_at, at, 1);
                for (a, sums) in a.iter().zip(&sums) {
                    k.mma_bf16_m16n8k16(sums[2 * pair], *a, [b, c])?;
                    k.mma_bf16_m16n8k16(sums[2 * pair + 1], *a, [d, e])?;
                }
            }
            let ends = match (stage, step) {
                (_, 1) => quarters,
                (0, 3) => halves,
                _ => continue,
            };
            k.line(format!("@!{ends} bra part_goes_on_{stage}_{step};"));
            add_part(&mut k);
            k.label(&format!("part_goes_on_{stage}_{step}"))?;
        }
    }
    // pieces that lie at one address have it together
    for Piece { from, stage, .. } in pieces.iter().filter(|piece| piece.far == 0) {
        k.line(format!("add.u64 {from}, {from}, {};", 2 * stage));
    }
    // a turn always ends a part
    add_part(&mut k);
    k.line(format!("@{more} bra next_turn;"));

    // The outputs of a token lie side by side.
    let [group, column] = [(); 2].map(|()| k.reg(RegClass::B32));
    let (wide, next) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let bytes = stored.bytes() as u32;
    k.line(format!("shr.u32 {group}, {lane}, 2;"));
    k.line(format!("and.b32 {column}, {lane}, 3;"));
    k.line(format!("mad.lo.u32 {token}, {warp}, 64, {token};"));
    k.line(format!("mad.lo.u32 {token}, {column}, 2, {token};"));
    k.line(format!("mad.lo.u32 {row}, {half}, 32, {row};"));
    k.line(format!("add.u32 {row}, {row}, {group};"));
    k.line(format!("mul.wide.u32 {wide}, {token}, {rows};"));
    k.line(format!("mad.lo.u64 {out}, {wide}, {bytes}, {out};"));
    k.line(format!("mad.wide.u32 {out}, {row}, {bytes}, {out};"));
    k.line(format!("mul.wide.u32 {next}, {rows}, {bytes};"));
    let short = k.reg(RegClass::B16);
    for eight in 0..8 {
        for side in 0..2 {
            k.line(format!("setp.lt.u32 {test}, {token}, {tokens};"));
            for (half, totals) in totals.iter().enumerate() {
                for low in 0..2 {
                    let sum = totals[eight][2 * low + side];
                    let at = bytes as usize * (16 * half + 8 * low);
                    if lift == Lift::Exponents {
                        k.line(format!("mul.rn.f32 {sum}, {sum}, 0f30000000;"));
                    }
                    if stored == Stored::Activated {
                        activated(&mut k, sum);
                        k.line(format!("cvt.rn.bf16.f32 {short}, {sum};"));
                        k.line(format!("@{test} st.global.b16 [{out}+{at}], {short};"));
                    } else {
                        k.line(format!("@{test} st.global.f32 [{out}+{at}], {sum};"));
                    }
                }
            }
            // the next token of the lane, or the first of its next eight
            let step = if side == 0 { 1 } else { 7 };
            k.line(format!("add.u32 {token}, {token}, {step};"));
            k.line(format!("mad.lo.u64 {out}, {next}, {step}, {out};"));
        }
    }
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
mod tests;
