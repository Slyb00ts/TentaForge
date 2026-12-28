// =============================================================================
// File: heads.rs
// Description: The recurrence of a prompt pass whose heads are divided over the cards of a group: packets, states, answers.
// Example: let launch = nano_recurrence_heads_grid(4096, 6, [35_004_416, 68_928, 16, 6_291_456])?;
// =============================================================================

//! A row belongs to one card, which makes its queries, keys, values and rates, and a head to one card, which holds the
//! states. So the owner of a row packs what a head needs of it, [`PACKET`] bytes, and sends every card the packets of its
//! heads: `[rows, heads, PACKET]`. The card runs its heads over the rows of all owners in their order and sends each owner
//! the 64 answers of a row and head back, `[rows, heads, 64]` in FP32.
//!
//! The constants and the records are those of the group's chain (`nano_chain::heads`), which reads the same states a row at
//! a time.

use super::*;
use crate::emitter::kernels::nano_chain as chain;

/// The mixed inputs of a head: its query, three keys and three values.
pub const INPUTS: u32 = 704;
/// Bytes of a row for one head: the inputs in FP16, then the decay and the three betas in FP32.
pub const PACKET: u32 = RATES + 16;
/// Where the rates lie in a packet.
pub const RATES: u32 = 2 * INPUTS;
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

/// Exact byte views of the packets, the constants of the card's heads, the pass's runs and the answers.
pub fn nano_recurrence_heads_grid(
    tokens: usize,
    heads: usize,
    bytes: [usize; 4],
) -> Option<LaunchConfig> {
    let runs = bytes[2] / RUN;
    let own = some_heads(heads)?;
    let mut shape = pass(tokens, [2 * own, table_rows(tokens, runs)?])?;
    shape.block[1] = STEP_WARPS + PLANE_WARPS;
    let needs = [
        tokens * heads * PACKET as usize,
        heads * CONSTANTS as usize,
        RUN * runs,
        tokens * heads * ANSWER as usize,
    ];
    (bytes == needs).then_some(shape)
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

/// [`nano_recurrence_halves`] over the packets of some heads. Bind the packets `[tokens, heads, PACKET]`, the constants of the
/// heads, the pass's runs, whose records are those of a chain, and the answers `[tokens, heads, 64]`, then the token count and
/// where the first head's state and its last inputs lie in a record. [`nano_history_heads`] moves the last inputs on behind it.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_recurrence_heads(target: Target) -> Result<PtxKernel, EmitError> {
    recurrence(target, Planes::Heads)
}

/// Exact byte views of the packets and the pass's runs.
pub fn nano_history_heads_grid(
    tokens: usize,
    heads: usize,
    bytes: [usize; 2],
) -> Option<LaunchConfig> {
    let runs = bytes[1] / RUN;
    let grid = [PAST_WARPS * some_heads(heads)?, table_rows(tokens, runs)?];
    let shape = pass(tokens, grid)?;
    (bytes == [tokens * heads * PACKET as usize, RUN * runs]).then_some(shape)
}

/// Leave the inputs of the last three rows of every run in the records of its seat, the last first. Bind the packets and the
/// runs of [`nano_recurrence_heads`], then where the first head's last inputs lie in a record.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_history_heads(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_history_heads")?;
    k.exact_block([32, 1, 1])?;
    for name in ["packets", "runs"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("history", ArgKind::U64)?;
    let x = k.ld_param("packets")?;
    let ([before, n], [h]) = run_of(&mut k, ["history"])?;
    let [test, inside] = std::array::from_fn(|_| k.reg(RegClass::Pred));
    k.line(format!("setp.eq.u32 {test}, {n}, 0;"));
    k.line(format!("@{test} ret;"));
    let [head, input, line, row, back] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("mov.u32 {input}, %ctaid.x;"));
    k.line(format!("div.u32 {head}, {input}, {PAST_WARPS};"));
    k.line(format!("rem.u32 {input}, {input}, {PAST_WARPS};"));
    k.line(format!("mov.u32 {row}, %tid.x;"));
    k.line(format!("mad.lo.u32 {input}, {input}, 32, {row};"));
    k.line(format!("mov.u32 {line}, %nctaid.x;"));
    k.line(format!("div.u32 {line}, {line}, {PAST_WARPS};"));
    k.line(format!("mul.lo.u32 {line}, {line}, {PACKET};"));
    k.line(format!("mad.wide.u32 {x}, {before}, {line}, {x};"));
    for (from, own, bytes) in [(x, PACKET, 2), (h, RECORD, 4)] {
        k.line(format!("mad.wide.u32 {from}, {head}, {own}, {from};"));
        k.line(format!("mad.wide.u32 {from}, {input}, {bytes}, {from};"));
    }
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

/// Exact byte views of the planes in FP16, the rates and the packets of `heads` heads.
pub fn nano_heads_pack_grid(
    tokens: usize,
    heads: usize,
    bytes: [usize; 3],
) -> Option<LaunchConfig> {
    let shape = launch(tokens, [some_heads(heads)?, (tokens as u32).div_ceil(TILE)])?;
    let needs = [
        tokens * MIXED as usize / 2,
        tokens * RATE_ROW,
        tokens * heads * PACKET as usize,
    ];
    (bytes == needs).then_some(shape)
}

/// Pack what some heads need of the rows of a card. Bind the planes and the rates of [`nano_recurrence_halves`] and the
/// packets `[tokens, heads, PACKET]`, then the token count and the first of the heads.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_heads_pack(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_heads_pack")?;
    k.exact_block([32, 1, 1])?;
    for name in ["planes", "rates", "packets"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["tokens", "first"] {
        k.param(name, ArgKind::U32)?;
    }
    let [x, r, to] = ["planes", "rates", "packets"].map(|name| k.ld_param(name));
    let [x, r, to] = [x?, r?, to?];
    let [n, head] = [k.ld_param("tokens")?, k.ld_param("first")?];
    let [lane, own, line, tmp, part] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [upper, valued, rated] = std::array::from_fn(|_| k.reg(RegClass::Pred));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {own}, %ctaid.x;"));
    k.line(format!("mov.u32 {line}, %nctaid.x;"));
    k.line(format!("mul.lo.u32 {line}, {line}, {PACKET};"));
    k.line(format!("add.u32 {head}, {head}, {own};"));
    k.line(format!("mad.wide.u32 {to}, {own}, {PACKET}, {to};"));
    k.line(format!("mad.wide.u32 {to}, {lane}, 16, {to};"));
    k.line(format!("setp.ge.u32 {upper}, {lane}, 16;"));
    k.line(format!("setp.lt.u32 {valued}, {lane}, 24;"));
    k.line(format!("setp.lt.u32 {rated}, {lane}, 28;"));
    k.line(format!("setp.ge.and.u32 {rated}, {lane}, 24, {rated};"));
    // A lane has a piece of 16 bytes of the query or the first key, of one of the other keys, and of a value: where they start
    // in the first row, and how far the next one is.
    let place = |k: &mut KernelBuilder, plane: Reg, at: Reg| {
        let from = k.reg(RegClass::B64);
        k.line(format!("mad.wide.u32 {from}, {plane}, {n}, {x};"));
        k.line(format!("mad.wide.u32 {from}, {at}, 1, {from};"));
        from
    };
    let [plane, step] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("and.b32 {part}, {lane}, 15;"));
    k.line(format!("mul.lo.u32 {part}, {part}, 16;"));
    k.line(format!("mad.lo.u32 {part}, {head}, 256, {part};"));
    k.line(format!("selp.b32 {plane}, {}, 0, {upper};", 2 * PLANES[0]));
    k.line(format!(
        "selp.b32 {step}, {}, {}, {upper};",
        2 * PLANES[1],
        2 * PLANES[0]
    ));
    let first = place(&mut k, plane, part);
    k.line(format!("mov.u32 {plane}, {};", 2 * PLANES[0]));
    k.line(format!("shr.u32 {tmp}, {lane}, 4;"));
    k.line(format!("add.u32 {tmp}, {tmp}, 1;"));
    k.line(format!(
        "mad.lo.u32 {part}, {tmp}, {}, {part};",
        2 * PLANES[0]
    ));
    let keys = place(&mut k, plane, part);
    k.line(format!("mov.u32 {plane}, {};", 2 * (PLANES[0] + PLANES[1])));
    k.line(format!("and.b32 {part}, {lane}, 7;"));
    k.line(format!("mul.lo.u32 {part}, {part}, 16;"));
    k.line(format!("mad.lo.u32 {part}, {head}, 128, {part};"));
    k.line(format!("shr.u32 {tmp}, {lane}, 3;"));
    k.line(format!(
        "mad.lo.u32 {part}, {tmp}, {}, {part};",
        2 * PLANES[2] / 3
    ));
    let values = place(&mut k, plane, part);
    k.line(format!("sub.u32 {tmp}, {lane}, 24;"));
    k.line(format!("mad.lo.u32 {part}, {tmp}, {HEADS}, {head};"));
    k.line(format!("mad.wide.u32 {r}, {part}, 4, {r};"));
    // The rates of a lane lie four bytes apart, its pieces sixteen.
    let rate_to = k.reg(RegClass::B64);
    k.line(format!("mul.lo.u32 {tmp}, {tmp}, 12;"));
    k.line(format!("cvt.u64.u32 {rate_to}, {tmp};"));
    k.line(format!("sub.u64 {rate_to}, {to}, {rate_to};"));
    let [row, end] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    k.line(format!("mul.lo.u32 {row}, {row}, {TILE};"));
    k.line(format!("sub.u32 {end}, {n}, 1;"));
    let rows: [(Reg, [[Reg; 4]; 3], Reg); TILE as usize] = std::array::from_fn(|i| {
        let own = k.reg(RegClass::B32);
        k.line(format!("add.u32 {own}, {row}, {i};"));
        k.line(format!("min.u32 {own}, {own}, {end};"));
        let pieces = [
            (first, step.to_string(), String::new()),
            (keys, (2 * PLANES[1]).to_string(), String::new()),
            (values, (2 * PLANES[2]).to_string(), format!("@{valued} ")),
        ]
        .map(|(from, step, guard)| {
            let at = k.reg(RegClass::B64);
            let [a, b, c, d] = std::array::from_fn(|_| k.reg(RegClass::B32));
            k.line(format!("mad.wide.u32 {at}, {own}, {step}, {from};"));
            k.line(format!(
                "{guard}ld.global.v4.b32 {{{a}, {b}, {c}, {d}}}, [{at}];"
            ));
            [a, b, c, d]
        });
        let rate = k.reg(RegClass::B32);
        let at = k.reg(RegClass::B64);
        k.line(format!("mad.wide.u32 {at}, {own}, {RATE_ROW}, {r};"));
        k.line(format!("@{rated} ld.global.b32 {rate}, [{at}];"));
        (own, pieces, rate)
    });
    for (own, pieces, rate) in rows {
        let [at, rates] = [to, rate_to].map(|from| {
            let at = k.reg(RegClass::B64);
            k.line(format!("mad.wide.u32 {at}, {own}, {line}, {from};"));
            at
        });
        for (i, [a, b, c, d]) in pieces.into_iter().enumerate() {
            let guard = if i == 2 {
                format!("@{valued} ")
            } else {
                String::new()
            };
            k.line(format!(
                "{guard}st.global.v4.b32 [{at}+{}], {{{a}, {b}, {c}, {d}}};",
                512 * i
            ));
        }
        k.line(format!("@{rated} st.global.b32 [{rates}+1024], {rate};"));
    }
    k.line("ret;");
    k.finish()
}

/// Exact byte views of the answers of `heads` heads and those of all heads.
pub fn nano_heads_unpack_grid(
    tokens: usize,
    heads: usize,
    bytes: [usize; 2],
) -> Option<LaunchConfig> {
    let shape = launch(tokens, [some_heads(heads)?, (tokens as u32).div_ceil(TILE)])?;
    let row = ANSWER as usize * tokens;
    (bytes == [heads * row, HEADS as usize * row]).then_some(shape)
}

/// Put the answers of some heads, `[tokens, heads, 64]`, to those of all, `[tokens, 24, 64]`. Bind both, then the token count
/// and the first of the heads.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_heads_unpack(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_heads_unpack")?;
    k.exact_block([32, 1, 1])?;
    for name in ["answers", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["tokens", "first"] {
        k.param(name, ArgKind::U32)?;
    }
    let [x, y] = [k.ld_param("answers")?, k.ld_param("out")?];
    let [n, head] = [k.ld_param("tokens")?, k.ld_param("first")?];
    let [lane, own, line, row, end] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {own}, %ctaid.x;"));
    k.line(format!("mov.u32 {line}, %nctaid.x;"));
    k.line(format!("mul.lo.u32 {line}, {line}, {ANSWER};"));
    k.line(format!("add.u32 {head}, {head}, {own};"));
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
