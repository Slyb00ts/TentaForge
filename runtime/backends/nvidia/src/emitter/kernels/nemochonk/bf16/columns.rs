// =============================================================================
// File: columns.rs
// Description: Four quarters of a BF16 sum over the cards of a tensor group: where a card reads its own, and their sum on the row owner.
// Example: let launch = quarter.launch(2048, [weights, rows], bytes)?; let kernel = nano_bf16_quarters(target)?;
// =============================================================================

//! A group divides the columns of three matrices. Every quarter runs in [`nano_bf16_product`] with [`Lift::Kept`]: from zero, in the parts of
//! the whole matrix, and its sums cross with the `2^31` of the lifted operands. The owner of a row adds them as `((q0 + q1) + q2) + q3` and takes the
//! scale off once. Two cards hand over two quarters each, unadded, so their rows have the bits of four.
//!
//! The decision is `decisions/ADR-0050-amendment-2027-01-01-nano-release-nvidia-bf16-columns.md`. Tests alone use this.

use super::*;

/// Quarters of a sum, on any number of cards.
pub const QUARTERS: u32 = 4;
/// Bytes at which the program reads.
pub(super) const READ: usize = 16;

/// Rows in a buffer: the byte of the first one, and the columns from one to the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lines {
    pub at: usize,
    pub stride: usize,
}

/// A quarter of a matrix on one card of a group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Quarter {
    pub whole: MatrixShare,
    pub cards: u32,
    /// Its first column in the whole matrix.
    pub from: u32,
}

/// What a quarter binds: the first byte and the length of the matrix and of the rows, then the words behind the three views.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuarterLaunch {
    pub views: [[usize; 2]; 2],
    pub words: [u32; 6],
    pub grid: LaunchConfig,
}

impl Quarter {
    /// The launch over so many tokens. A card stores its own columns of the matrix and of the rows, one quarter behind another, and may
    /// leave room behind them. Pass where both lie and the byte lengths of their buffers and of the outputs. `None` for everything that the
    /// decision refuses.
    #[must_use]
    pub fn launch(
        self,
        tokens: usize,
        lines: [Lines; 2],
        buffers: [usize; 3],
    ) -> Option<QuarterLaunch> {
        let part = self.whole.part()?;
        let count = launched(u32::try_from(tokens).ok()?)?;
        let MatrixShare { rows, columns } = self.whole;
        let width = columns / QUARTERS;
        let divided = columns.is_multiple_of(QUARTERS)
            && width.is_multiple_of(2 * STAGE)
            && width.is_multiple_of(part);
        let placed = self.from < columns && self.from.is_multiple_of(width);
        if !divided || !placed || ![2, 4].contains(&self.cards) {
            return None;
        }
        let held = (columns / self.cards) as usize;
        let before = 2 * (self.from as usize % held);
        let line = 2 * width as usize;
        let view = |own: Lines, count: usize, has: usize| {
            let pitch = own.stride.checked_mul(2)?;
            let aligned = pitch.is_multiple_of(READ) && own.at.is_multiple_of(READ);
            let from = own.at.checked_add(before)?;
            let bytes = (count - 1).checked_mul(pitch)?.checked_add(line)?;
            let fits = from.checked_add(bytes)? <= has;
            (aligned && own.stride >= held && fits).then_some([from, bytes])
        };
        let [weights, input] = lines;
        let views = [
            view(weights, rows as usize, buffers[0])?,
            view(input, tokens, buffers[1])?,
        ];
        if tokens.checked_mul(4 * rows as usize)? > buffers[2] {
            return None;
        }
        let [weights, input] = lines.map(|own| u32::try_from(own.stride).ok());
        Some(QuarterLaunch {
            views,
            words: [rows, width, count, part, weights?, input?],
            grid: spread([rows, width], count)?,
        })
    }
}

/// The blocks of a launch over some columns of a matrix, in the stripes of [`nano_bf16_grid`].
pub(super) fn spread([rows, width]: [u32; 2], count: u32) -> Option<LaunchConfig> {
    let blocks = count.div_ceil(TOKENS_A_BLOCK);
    let stripe = (STRIPE / (TOKENS_A_BLOCK * 2 * width)).clamp(1, blocks);
    let grid = [stripe, rows / ROWS_A_BLOCK, blocks.div_ceil(stripe)];
    let held = grid[1..].iter().all(|&n| n <= u32::from(u16::MAX));
    held.then_some(LaunchConfig {
        grid,
        block: [32, 4, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The launch of [`nano_bf16_quarters`] over so many sums. Pass the first byte of each quarter with the length of its buffer, and the
/// length of the outputs.
#[must_use]
pub fn nano_bf16_quarters_grid(
    sums: usize,
    quarters: [[usize; 2]; QUARTERS as usize],
    out: usize,
) -> Option<LaunchConfig> {
    let count = u32::try_from(sums).ok().and_then(launched)?;
    let bytes = sums.checked_mul(4)?;
    let fits = quarters.iter().all(|&[at, has]| {
        at.is_multiple_of(READ) && at.checked_add(bytes).is_some_and(|end| end <= has)
    });
    (fits && bytes <= out && count.is_multiple_of(4)).then_some(LaunchConfig {
        grid: [count.div_ceil(ROUNDED), 1, 1],
        block: [ROUNDED / 4, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Add four lifted quarters of every sum in order and take their scale off. Bind the quarters, the FP32 outputs and the number of sums.
/// # Errors
/// Invalid PTX program.
pub fn nano_bf16_quarters(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_bf16_quarters")?;
    k.exact_block([ROUNDED / 4, 1, 1])?;
    let lifted = ["lifted_0", "lifted_1", "lifted_2", "lifted_3"];
    for name in lifted.iter().chain(&["out"]) {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("sums", ArgKind::U32)?;
    let count = k.ld_param("sums")?;
    let [value, block] = [(); 2].map(|()| k.reg(RegClass::B32));
    let past = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {value}, %tid.x;"));
    k.line(format!("mov.u32 {block}, %ctaid.x;"));
    k.line(format!(
        "mad.lo.u32 {value}, {block}, {}, {value};",
        ROUNDED / 4
    ));
    k.line(format!("shl.b32 {value}, {value}, 2;"));
    k.line(format!("setp.ge.u32 {past}, {value}, {count};"));
    k.line(format!("@{past} ret;"));
    let totals: [Reg; 4] = regs(&mut k, RegClass::F32);
    for (quarter, name) in lifted.into_iter().enumerate() {
        let from = k.ld_param(name)?;
        let own: [Reg; 4] = if quarter == 0 {
            totals
        } else {
            regs(&mut k, RegClass::F32)
        };
        let [a, b, c, d] = own;
        k.line(format!("mad.wide.u32 {from}, {value}, 4, {from};"));
        k.line(format!(
            "ld.global.v4.f32 {{{a}, {b}, {c}, {d}}}, [{from}];"
        ));
        for (total, own) in totals.into_iter().zip(own).filter(|_| quarter > 0) {
            k.line(format!("add.rn.f32 {total}, {total}, {own};"));
        }
    }
    for total in totals {
        k.line(format!("mul.rn.f32 {total}, {total}, 0f30000000;"));
    }
    let out = k.ld_param("out")?;
    let [a, b, c, d] = totals;
    k.line(format!("mad.wide.u32 {out}, {value}, 4, {out};"));
    k.line(format!("st.global.v4.f32 [{out}], {{{a}, {b}, {c}, {d}}};"));
    k.line("ret;");
    k.finish()
}
