// =============================================================================
// File: heads.rs
// Description: The recurrence of a prompt pass whose heads are divided over the cards of a group: planes, states, answers.
// Example: let launch = nano_recurrence_heads_grid(4096, 6, [35_004_416, 68_928, 16, 6_291_456])?;
// =============================================================================

//! A row belongs to one card, which makes its codes, its rates and its gate, and a head to one card, which holds the states
//! and the rows of the matrices that make its queries, keys and values. So the owner of a row sends every card the codes and
//! the rates, and the card multiplies them for its own heads: planes in FP16, `[rows, heads * 128]` of the queries, behind them
//! three bands of all its heads in the keys' `[rows, 3 * heads * 128]` and in the values' `[rows, 3 * heads * 64]`. The card
//! runs its heads over the rows of all owners in their order and sends each owner the 64 answers of a row and head back,
//! `[rows, heads, 64]` in FP32.
//!
//! The constants and the records are those of the group's chain (`nano_chain::heads`), which reads the same states a row at
//! a time.

use super::*;
use crate::emitter::kernels::nano_chain as chain;

/// The mixed inputs of a head: its query, three keys and three values.
pub const INPUTS: u32 = 704;
/// Bytes of a row of the planes for one head.
pub const PLANE_ROW: usize = 2 * INPUTS as usize;
/// Bytes of a row's rates, those of all heads: the decays, then the three betas.
pub const RATES: usize = RATE_ROW;
/// Bytes of a row's answer for one head.
pub const ANSWER: u32 = 256;
/// Bytes of a head's constants and of its record in a seat, and where the last inputs lie in the record.
pub const CONSTANTS: u32 = chain::CONSTANTS as u32;
pub const RECORD: u32 = chain::HEAD as u32;
pub const PAST: u32 = chain::STATE as u32;

/// Warps that move the last inputs of a head on.
const PAST_WARPS: u32 = INPUTS / 32;

fn some_heads(heads: usize) -> Option<u32> {
    (1..=HEADS as usize)
        .contains(&heads)
        .then_some(heads as u32)
}

/// Exact byte views of the planes, the constants of the card's heads, the pass's runs, the rates from the first head's on and
/// the answers.
pub fn nano_recurrence_heads_grid(
    tokens: usize,
    heads: usize,
    bytes: [usize; 5],
) -> Option<LaunchConfig> {
    let runs = bytes[2] / RUN;
    // the heads in front of the first one
    let ahead = (tokens * RATES).checked_sub(bytes[3])? / 4;
    let own = some_heads(heads)?;
    let mut shape = pass(tokens, [2 * own, table_rows(tokens, runs)?])?;
    shape.block[1] = STEP_WARPS + PLANE_WARPS;
    let needs = [
        tokens * heads * PLANE_ROW,
        heads * CONSTANTS as usize,
        RUN * runs,
        tokens * RATES - 4 * ahead,
        tokens * heads * ANSWER as usize,
    ];
    (bytes == needs && ahead + heads <= HEADS as usize).then_some(shape)
}

/// A launch over the rows of a pass, which may be those of several cards.
fn pass(tokens: usize, grid: [u32; 2]) -> Option<LaunchConfig> {
    (1..=MOST_ROWS).contains(&tokens).then_some(LaunchConfig {
        grid: [grid[0], grid[1], 1],
        block: [32, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Most rows of a pass of a group: a block of rows for each of so many cards.
pub const MOST_ROWS: usize = 8 * MOST_TOKENS;

/// [`nano_recurrence_halves`] over the planes of some heads. Bind the planes, the constants of the heads, the pass's runs, whose
/// records are those of a chain, the rates of all heads from the first of these on, and the answers `[tokens, heads, 64]`, then
/// the token count and where the first head's state and its last inputs lie in a record. [`nano_history_heads`] moves the last
/// inputs on behind it.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_recurrence_heads(target: Target) -> Result<PtxKernel, EmitError> {
    recurrence(target, Planes::Heads)
}

/// Exact byte views of the planes of some heads and the pass's runs.
pub fn nano_history_heads_grid(
    tokens: usize,
    heads: usize,
    bytes: [usize; 2],
) -> Option<LaunchConfig> {
    let runs = bytes[1] / RUN;
    let grid = [PAST_WARPS * some_heads(heads)?, table_rows(tokens, runs)?];
    let shape = pass(tokens, grid)?;
    (bytes == [tokens * heads * PLANE_ROW, RUN * runs]).then_some(shape)
}

/// Leave the inputs of the last three rows of every run in the records of its seat, the last first. Bind the planes and the
/// runs of [`nano_recurrence_heads`], the token count, then where the first head's last inputs lie in a record.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_history_heads(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_history_heads")?;
    k.exact_block([32, 1, 1])?;
    for name in ["planes", "runs"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("tokens", ArgKind::U32)?;
    k.param("history", ArgKind::U64)?;
    let x = k.ld_param("planes")?;
    let all = k.ld_param("tokens")?;
    let ([before, n], [h]) = run_of(&mut k, ["history"])?;
    let [test, inside] = std::array::from_fn(|_| k.reg(RegClass::Pred));
    k.line(format!("setp.eq.u32 {test}, {n}, 0;"));
    k.line(format!("@{test} ret;"));
    let [head, heads, input, line, row, back] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("mov.u32 {heads}, %nctaid.x;"));
    k.line(format!("div.u32 {heads}, {heads}, {PAST_WARPS};"));
    k.line(format!("mov.u32 {input}, %ctaid.x;"));
    k.line(format!("div.u32 {head}, {input}, {PAST_WARPS};"));
    k.line(format!("rem.u32 {input}, {input}, {PAST_WARPS};"));
    k.line(format!("mov.u32 {row}, %tid.x;"));
    k.line(format!("mad.lo.u32 {input}, {input}, 32, {row};"));
    // Of the warp's plane: the columns of a head in front of it, those of one of its bands, and its bands. A band has the
    // heads behind one another.
    let [front, width, bands] = std::array::from_fn(|_| k.reg(RegClass::B32));
    for (i, (least, own)) in [(0, [0, 128, 1]), (128, [128, 128, 3]), (512, [512, 64, 3])]
        .into_iter()
        .enumerate()
    {
        let mut guard = String::new();
        if i > 0 {
            k.line(format!("setp.ge.u32 {test}, {input}, {least};"));
            guard = format!("@{test} ");
        }
        for (to, own) in [front, width, bands].into_iter().zip(own) {
            k.line(format!("{guard}mov.u32 {to}, {own};"));
        }
    }
    let [band, column, start] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("sub.u32 {column}, {input}, {front};"));
    k.line(format!("div.u32 {band}, {column}, {width};"));
    k.line(format!("rem.u32 {column}, {column}, {width};"));
    k.line(format!("mad.lo.u32 {band}, {band}, {heads}, {head};"));
    k.line(format!("mad.lo.u32 {column}, {band}, {width}, {column};"));
    k.line(format!("mul.lo.u32 {start}, {heads}, {front};"));
    k.line(format!("mad.lo.u32 {column}, {start}, {all}, {column};"));
    k.line(format!("mul.lo.u32 {line}, {heads}, {width};"));
    k.line(format!("mul.lo.u32 {line}, {line}, {bands};"));
    k.line(format!("mul.lo.u32 {line}, {line}, 2;"));
    k.line(format!("mad.wide.u32 {x}, {column}, 2, {x};"));
    k.line(format!("mad.wide.u32 {x}, {before}, {line}, {x};"));
    k.line(format!("mad.wide.u32 {h}, {head}, {RECORD}, {h};"));
    k.line(format!("mad.wide.u32 {h}, {input}, 4, {h};"));
    // A run of one or two rows keeps some old inputs, so every read comes before the first store.
    let kept: [Reg; LAGS] = std::array::from_fn(|i| {
        let value = k.reg(RegClass::F32);
        let from = k.reg(RegClass::B64);
        k.line(format!("sub.u32 {row}, {n}, {};", i + 1));
        k.line(format!("setp.lt.u32 {inside}, {row}, {n};"));
        k.line(format!("not.b32 {back}, {row};"));
        k.line(format!("mad.wide.u32 {from}, {row}, {line}, {x};"));
        load_plane(
            &mut k,
            true,
            &format!("@{inside} "),
            value,
            &from.to_string(),
        );
        k.line(format!(
            "@!{inside} mad.wide.u32 {from}, {back}, {}, {h};",
            4 * INPUTS
        ));
        load_plane(
            &mut k,
            false,
            &format!("@!{inside} "),
            value,
            &from.to_string(),
        );
        value
    });
    for (i, value) in (0..).zip(kept) {
        k.line(format!("st.global.f32 [{h}+{}], {value};", 4 * INPUTS * i));
    }
    k.line("ret;");
    k.finish()
}

/// The first head of the card that has `head` and how many heads that card has, where `shares` are those of the cards.
fn share_of(k: &mut KernelBuilder, head: Reg, shares: &[usize]) -> [Reg; 2] {
    let [first, heads] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let mut start = 0;
    for &own in shares {
        let mut guard = String::new();
        if start > 0 {
            let behind = k.reg(RegClass::Pred);
            k.line(format!("setp.ge.u32 {behind}, {head}, {start};"));
            guard = format!("@{behind} ");
        }
        k.line(format!("{guard}mov.u32 {first}, {start};"));
        k.line(format!("{guard}mov.u32 {heads}, {own};"));
        start += own;
    }
    [first, heads]
}

/// A program's name for these heads a card, which are all of them.
fn name_of(name: &str, shares: &[usize]) -> Result<String, EmitError> {
    if shares.contains(&0) || shares.iter().sum::<usize>() != HEADS as usize {
        return Err(EmitError::BadName(format!("{name} of heads {shares:?}")));
    }
    let own = shares.iter().map(|own| format!("_{own}"));
    Ok(format!("{name}{}", own.collect::<String>()))
}

/// Exact byte views of the answers of all heads, as the cards leave them and as the rows have them.
pub fn nano_heads_unpack_grid(tokens: usize, bytes: [usize; 2]) -> Option<LaunchConfig> {
    let shape = launch(tokens, [HEADS, (tokens as u32).div_ceil(TILE)])?;
    (bytes == [(HEADS * ANSWER) as usize * tokens; 2]).then_some(shape)
}

/// Put the answers of every card's heads, `[tokens, heads, 64]` of one card behind those of another, to `[tokens, 24, 64]`, where
/// `shares` are the heads of each. Bind both, then the token count.
/// # Errors
/// Invalid PTX, unsupported target or shares that are not all heads.
pub fn nano_heads_unpack(target: Target, shares: &[usize]) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, &name_of("nano_heads_unpack", shares)?)?;
    k.exact_block([32, 1, 1])?;
    for name in ["answers", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("tokens", ArgKind::U32)?;
    let [x, y] = [k.ld_param("answers")?, k.ld_param("out")?];
    let n = k.ld_param("tokens")?;
    let [lane, own, line, head, row, end] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {head}, %ctaid.x;"));
    let [before, heads] = share_of(&mut k, head, shares);
    k.line(format!("sub.u32 {own}, {head}, {before};"));
    k.line(format!("mul.lo.u32 {line}, {heads}, {ANSWER};"));
    k.line(format!("mul.lo.u32 {before}, {before}, {ANSWER};"));
    k.line(format!("mad.wide.u32 {x}, {before}, {n}, {x};"));
    // A lane has eight bytes of each row.
    for (from, head) in [(x, own), (y, head)] {
        k.line(format!("mad.wide.u32 {from}, {head}, {ANSWER}, {from};"));
        k.line(format!("mad.wide.u32 {from}, {lane}, 8, {from};"));
    }
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    k.line(format!("mul.lo.u32 {row}, {row}, {TILE};"));
    k.line(format!("sub.u32 {end}, {n}, 1;"));
    let rows: [(Reg, Reg); TILE as usize] = std::array::from_fn(|i| {
        let own = k.reg(RegClass::B32);
        let [at, two] = std::array::from_fn(|_| k.reg(RegClass::B64));
        k.line(format!("add.u32 {own}, {row}, {i};"));
        k.line(format!("min.u32 {own}, {own}, {end};"));
        k.line(format!("mad.wide.u32 {at}, {own}, {line}, {x};"));
        k.line(format!("ld.global.b64 {two}, [{at}];"));
        (own, two)
    });
    for (own, two) in rows {
        let at = k.reg(RegClass::B64);
        k.line(format!(
            "mad.wide.u32 {at}, {own}, {}, {y};",
            HEADS * ANSWER
        ));
        k.line(format!("st.global.b64 [{at}], {two};"));
    }
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
mod tests;
