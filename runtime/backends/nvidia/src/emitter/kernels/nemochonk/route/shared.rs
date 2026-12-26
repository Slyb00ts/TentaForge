// =============================================================================
// File: shared.rs
// Description: Cut the picks of a pass's rows into tiles on the card, so that an expert is read once for its rows.
// Example: let kernel = nano_expert_tiles(target, None)?;
// =============================================================================

//! Behind [`nano_route`](super::nano_route) under [`Jobs::Shared`](super::Jobs), which leaves the ten experts of every
//! row in the heads of the reduction. The experts come in the order of their numbers and the rows of an expert in
//! theirs, a tile for every [`SHARE`] of them, so the launches read the banks from the front to the back and an expert
//! once. Which rows share a tile changes no bit of a row: `expert_tiles` gives each the sums of a tile of its own.
//!
//! **Packet of a pass.** The up tiles, the latent row of every pass row, the down tiles and the activated lines, which the
//! up products write in the order of the down products' input. The launches have a tile for every pick of the pass,
//! and those behind the last one have no tokens.
//!
//! Banks that read codes take the same tiles in the same places. Their latent rows and their activated lines are rows of
//! codes, which are shorter.

use super::{EXPERTS, INNER, LATENT, PICKS, ROUTE_GATES};
use crate::emitter::kernels::nano_prefill::experts::{
    Matrices, TILE, TILE_TOKENS, tile_grid, turned_grid,
};
use crate::emitter::kernels::nemochonk::int8::{
    Int8Codes, Int8Form, Int8Matrix, Int8Out, Int8Weights, int8_picks_grid,
};
use crate::emitter::kernels::nemochonk::residual::NANO_LOCAL_ROW;
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Most rows of a pass, a bit each.
pub const SHARED_ROWS: usize = 32;
/// Rows of an expert that a tile takes.
const SHARE: u32 = TILE_TOKENS as u32;
/// Where the latent rows of a pass start in its packet, for each row of it.
pub(super) const LATENT_AT: u32 = PICKS * TILE as u32;
const DOWN_AT: u32 = LATENT_AT + 4 * LATENT;
/// Bytes of the packet for each row of the pass, behind which the activated lines follow.
pub const SHARED_PACKET: usize = DOWN_AT as usize + PICKS as usize * TILE;
/// Where the down tiles start in the packet of `rows`.
#[must_use]
pub const fn shared_down(rows: usize) -> usize {
    rows * DOWN_AT as usize
}

/// Shared bytes: the rows of every expert as bits, the first output line of each, and what each warp counted.
const LINES_AT: u32 = 4 * EXPERTS;
const COUNTED_AT: u32 = 2 * LINES_AT;
const WARPS: u32 = EXPERTS / 32;
const SHARED: u32 = COUNTED_AT + 4 * WARPS;
const _: () = assert!(PICKS * SHARED_ROWS as u32 <= EXPERTS && SHARED_ROWS == 32);

/// One block cuts a pass of any size.
#[must_use]
pub const fn shared_grid() -> LaunchConfig {
    LaunchConfig {
        grid: [1, 1, 1],
        block: [EXPERTS, 1, 1],
        dynamic_shared_bytes: 0,
    }
}

/// The bytes of one expert in the banks of the up and the down projections, and the launches of the tiles of a pass of
/// `rows`. The banks come as their encoding and their bytes, and the down bank may be `turned` by columns.
#[must_use]
pub fn nano_shared_launches(
    [up, down]: [(u32, u64); 2],
    turned: bool,
    rows: usize,
) -> Option<([u64; 2], [LaunchConfig; 2])> {
    let bank = |(ggml, bytes): (u32, u64), [columns, rows]: [u32; 2]| Matrices {
        ggml,
        columns,
        rows,
        bytes,
    };
    let tiles = (1..=SHARED_ROWS)
        .contains(&rows)
        .then_some(rows * PICKS as usize)?;
    let below = bank(down, [INNER, LATENT]);
    let launches = [
        tile_grid(bank(up, [LATENT, INNER]), tiles)?,
        if turned {
            turned_grid(below, tiles)?
        } else {
            tile_grid(below, tiles)?
        },
    ];
    let whole = [up, down].map(|(_, bytes)| bytes / u64::from(EXPERTS));
    [up, down]
        .iter()
        .all(|(_, bytes)| bytes.is_multiple_of(u64::from(EXPERTS)))
        .then_some((whole, launches))
}

/// [`nano_shared_launches`] of the programs over rows of `codes`. The banks come as their weights and their bytes.
#[must_use]
pub fn nano_coded_launches(
    codes: Int8Codes,
    [up, down]: [(Int8Weights, u64); 2],
    rows: usize,
) -> Option<([u64; 2], [LaunchConfig; 2])> {
    let bank = |(weights, bytes): (Int8Weights, u64), shape: [u32; 2], out| {
        let matrix = Int8Matrix {
            weights,
            form: Int8Form::Routed { tiles: 1 },
            codes,
        };
        let one = bytes / u64::from(EXPERTS);
        let stated = weights.stride(shape[0])? as u64 * u64::from(shape[1]);
        let grid = int8_picks_grid(matrix, shape, out, rows * PICKS as usize)?;
        (one == stated && one * u64::from(EXPERTS) == bytes && u32::try_from(bytes).is_ok())
            .then_some((one, grid))
    };
    let (up, first) = bank(up, [LATENT, INNER], Int8Out::Activated)?;
    let (down, second) = bank(down, [INNER, LATENT], Int8Out::Plain)?;
    (rows <= SHARED_ROWS).then_some(([up, down], [first, second]))
}

/// The bytes of one latent row and of one activated line in the packet.
fn lines(codes: Option<Int8Codes>) -> [u32; 2] {
    [LATENT, INNER].map(|n| codes.map_or(4 * n, |codes| codes.row_bytes(n as usize) as u32))
}

/// The two tiles of a lane's pick on its own, `job` of all `rows`' picks: `expert` over the coded row that lies `latent`
/// bytes behind the packet, and over the activated line of the pick. `packet`, `up` and `down` are 64 bits wide.
pub(super) fn own_tiles(
    k: &mut KernelBuilder,
    codes: Int8Codes,
    [packet, up, down]: [Reg; 3],
    [rows, job, expert, latent]: [Reg; 4],
) {
    let [_, line] = lines(Some(codes));
    let [matrix, one, zero, activated] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("mov.u32 {one}, 1;"));
    k.line(format!("mov.u32 {zero}, 0;"));
    k.line(format!(
        "mul.lo.u32 {activated}, {rows}, {};",
        PICKS * TILE as u32
    ));
    k.line(format!(
        "mad.lo.u32 {activated}, {job}, {line}, {activated};"
    ));
    let to = k.reg(RegClass::B64);
    k.line(format!("mad.wide.u32 {to}, {job}, {TILE}, {packet};"));
    for (bytes, row) in [(up, latent), (down, activated)] {
        k.line(format!("cvt.u32.u64 {matrix}, {bytes};"));
        k.line(format!("mul.lo.u32 {matrix}, {expert}, {matrix};"));
        k.line(format!(
            "st.global.v4.u32 [{to}], {{{matrix}, {one}, {job}, {zero}}};"
        ));
        k.line(format!(
            "st.global.v4.u32 [{to}+16], {{{row}, {row}, {row}, {row}}};"
        ));
        k.line(format!("mad.wide.u32 {to}, {rows}, {DOWN_AT}, {to};"));
    }
}

/// Cut the picks of a pass into the tiles of both banks. Bind the packet, the heads of the reduction, whose places name
/// experts and get the places of the expert rows, the bytes of one expert in either bank and the rows of the pass.
/// Where the banks read `codes`, so do the lines that the tiles name.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_expert_tiles(target: Target, codes: Option<Int8Codes>) -> Result<PtxKernel, EmitError> {
    let name = if codes.is_some() {
        "nano_expert_tiles_coded"
    } else {
        "nano_expert_tiles"
    };
    let [latent_row, line_row] = lines(codes);
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block(shared_grid().block)?;
    k.shared(SHARED, 0);
    for name in ["packet", "gates"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["up", "down", "rows"] {
        k.param(name, ArgKind::U32)?;
    }
    let [packet, gates, up, down, rows] = {
        let mut of = |name: &str| k.ld_param(name);
        [
            of("packet")?,
            of("gates")?,
            of("up")?,
            of("down")?,
            of("rows")?,
        ]
    };
    let [lane, base, own, jobs, row, expert, bits, mask] =
        std::array::from_fn(|_| k.reg(RegClass::B32));
    let [idle, valid, p] = std::array::from_fn(|_| k.reg(RegClass::Pred));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {base}, smem;"));
    k.line(format!("mad.lo.u32 {own}, {lane}, 4, {base};"));
    k.line(format!("mul.lo.u32 {jobs}, {rows}, {PICKS};"));
    k.line(format!("setp.ge.u32 {idle}, {lane}, {jobs};"));
    k.line(format!("mov.u32 {bits}, 0;"));
    k.line(format!("st.shared.u32 [{own}], {bits};"));
    k.line("bar.sync 0;");

    // A lane a pick names its row to the pick's expert.
    k.line(format!("@{idle} bra named;"));
    let at = k.reg(RegClass::B32);
    k.line(format!("div.u32 {row}, {lane}, {PICKS};"));
    k.line(format!("mul.lo.u32 {at}, {row}, {PICKS};"));
    k.line(format!("sub.u32 {at}, {lane}, {at};"));
    k.line(format!(
        "mad.wide.u32 {gates}, {row}, {ROUTE_GATES}, {gates};"
    ));
    k.line(format!("mad.wide.u32 {gates}, {at}, 4, {gates};"));
    k.line(format!("ld.global.u32 {expert}, [{gates}+{}];", 4 * PICKS));
    k.line(format!("mad.lo.u32 {expert}, {expert}, 4, {base};"));
    k.line(format!("mov.u32 {bits}, 1;"));
    k.line(format!("shl.b32 {bits}, {bits}, {row};"));
    k.line(format!("atom.shared.or.b32 {at}, [{expert}], {bits};"));
    k.label("named")?;
    k.line("bar.sync 0;");

    // A lane an expert counts its rows in the low half and its tiles in the high one, and sums those of the lanes before.
    let [count, counted, sum, before, warp] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("ld.shared.u32 {mask}, [{own}];"));
    k.line(format!("popc.b32 {count}, {mask};"));
    k.line(format!("add.u32 {counted}, {count}, {};", SHARE - 1));
    k.line(format!("shr.u32 {counted}, {counted}, {};", SHARE.ilog2()));
    k.line(format!("shl.b32 {counted}, {counted}, 16;"));
    k.line(format!("or.b32 {counted}, {counted}, {count};"));
    k.line(format!("mov.b32 {sum}, {counted};"));
    for distance in [1, 2, 4, 8, 16] {
        k.line(format!(
            "shfl.sync.up.b32 {before}|{valid}, {sum}, {distance}, 0, 0xffffffff;"
        ));
        k.line(format!("@{valid} add.u32 {sum}, {sum}, {before};"));
    }
    k.line(format!("shr.u32 {warp}, {lane}, 5;"));
    k.line(format!("and.b32 {at}, {lane}, 31;"));
    k.line(format!("setp.eq.u32 {p}, {at}, 31;"));
    k.line(format!("mad.lo.u32 {at}, {warp}, 4, {base};"));
    k.line(format!("@{p} st.shared.u32 [{at}+{COUNTED_AT}], {sum};"));
    k.line("bar.sync 0;");
    k.line(format!("sub.u32 {sum}, {sum}, {counted};"));
    let whole = k.reg(RegClass::B32);
    k.line(format!("mov.u32 {whole}, 0;"));
    for other in 0..WARPS {
        k.line(format!(
            "ld.shared.u32 {before}, [{base}+{}];",
            COUNTED_AT + 4 * other
        ));
        k.line(format!("setp.lt.u32 {p}, {other}, {warp};"));
        k.line(format!("@{p} add.u32 {sum}, {sum}, {before};"));
        k.line(format!("add.u32 {whole}, {whole}, {before};"));
    }
    let [line, tile, end] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("and.b32 {line}, {sum}, 0xffff;"));
    k.line(format!("shr.u32 {tile}, {sum}, 16;"));
    k.line(format!("shr.u32 {end}, {whole}, 16;"));
    k.line(format!("st.shared.u32 [{own}+{LINES_AT}], {line};"));
    k.line("bar.sync 0;");

    // A lane a pick learns where the line of its row lies, and one behind the last tile empties a launch's.
    let [below, first] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let latents = k.reg(RegClass::B32);
    k.line(format!("mul.lo.u32 {latents}, {rows}, {LATENT_AT};"));
    let deeper = k.reg(RegClass::B64);
    k.line(format!(
        "mad.wide.u32 {deeper}, {rows}, {DOWN_AT}, {packet};"
    ));
    k.line(format!("@{idle} bra placed;"));
    k.line(format!("ld.shared.u32 {below}, [{expert}];"));
    k.line(format!("ld.shared.u32 {first}, [{expert}+{LINES_AT}];"));
    k.line(format!("sub.u32 {bits}, {bits}, 1;"));
    k.line(format!("and.b32 {below}, {below}, {bits};"));
    k.line(format!("popc.b32 {below}, {below};"));
    k.line(format!("add.u32 {first}, {first}, {below};"));
    k.line(format!("add.u32 {first}, {first}, {NANO_LOCAL_ROW};"));
    k.line(format!("st.global.u32 [{gates}+{}], {first};", 4 * PICKS));
    k.line(format!("setp.lt.u32 {p}, {lane}, {end};"));
    k.line(format!("@{p} bra placed;"));
    k.line(format!("mov.u32 {below}, 0;"));
    for bank in [packet, deeper] {
        let to = k.reg(RegClass::B64);
        k.line(format!("mad.wide.u32 {to}, {lane}, {TILE}, {bank};"));
        k.line(format!(
            "st.global.v4.u32 [{to}], {{{below}, {below}, {below}, {below}}};"
        ));
    }
    k.label("placed")?;

    // The tiles of the lane's expert.
    k.line(format!("setp.eq.u32 {p}, {count}, 0;"));
    k.line(format!("@{p} bra done;"));
    k.line(format!("mul.lo.u32 {up}, {lane}, {up};"));
    k.line(format!("mul.lo.u32 {down}, {lane}, {down};"));
    k.line(format!("mad.wide.u32 {packet}, {tile}, {TILE}, {packet};"));
    k.line(format!("mad.wide.u32 {deeper}, {tile}, {TILE}, {deeper};"));
    // The activated lines follow the down tiles of the whole pass.
    let activated = k.reg(RegClass::B32);
    k.line(format!(
        "mul.lo.u32 {activated}, {rows}, {};",
        PICKS * TILE as u32
    ));
    let [tokens, none] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("mov.u32 {none}, 0;"));
    let [read, lit]: [Vec<Reg>; 2] =
        std::array::from_fn(|_| (0..SHARE).map(|_| k.reg(RegClass::B32)).collect());
    k.label("tile")?;
    k.line(format!("min.u32 {tokens}, {count}, {SHARE};"));
    let next = k.reg(RegClass::B32);
    for token in 0..SHARE as usize {
        // The next row of the expert, or the last one again.
        if token > 0 {
            k.line(format!("setp.ne.u32 {p}, {mask}, 0;"));
            k.line(format!("mov.b32 {}, {};", read[token], read[token - 1]));
            k.line(format!("mov.b32 {}, {};", lit[token], lit[token - 1]));
        }
        let guard = if token > 0 {
            format!("@{p} ")
        } else {
            String::new()
        };
        k.line(format!("brev.b32 {next}, {mask};"));
        k.line(format!("clz.b32 {next}, {next};"));
        k.line(format!(
            "{guard}mad.lo.u32 {}, {next}, {latent_row}, {latents};",
            read[token]
        ));
        k.line(format!("add.u32 {next}, {line}, {token};"));
        k.line(format!(
            "{guard}mad.lo.u32 {}, {next}, {line_row}, {activated};",
            lit[token]
        ));
        k.line(format!("sub.u32 {next}, {mask}, 1;"));
        k.line(format!("{guard}and.b32 {mask}, {mask}, {next};"));
    }
    for (bank, matrix, inputs) in [(packet, up, &read), (deeper, down, &lit)] {
        k.line(format!(
            "st.global.v4.u32 [{bank}], {{{matrix}, {tokens}, {line}, {none}}};"
        ));
        k.line(format!(
            "st.global.v4.u32 [{bank}+16], {{{}, {}, {}, {}}};",
            inputs[0], inputs[1], inputs[2], inputs[3]
        ));
        k.line(format!("add.u64 {bank}, {bank}, {TILE};"));
    }
    k.line(format!("add.u32 {line}, {line}, {tokens};"));
    k.line(format!("sub.u32 {count}, {count}, {tokens};"));
    k.line(format!("setp.ne.u32 {p}, {count}, 0;"));
    k.line(format!("@{p} bra tile;"));
    k.label("done")?;
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
#[path = "shared/tests.rs"]
mod tests;
