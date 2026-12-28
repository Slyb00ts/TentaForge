// =============================================================================
// File: route.rs
// Description: Pick and weigh the ten experts of every Nano decode row of a pass on the card that holds them.
// Example: let kernel = nano_route(Target::Sm86, Jobs::Own, None)?;
// =============================================================================

use super::int8::{CODED, Int8Codes, code_lane};
use super::residual::{EXPERT_WIDTH, NANO_LOCAL_ROW};
use super::sparse::power;
use crate::emitter::kernels::nano_prefill::experts::{Matrices, TILE, turned_grid};
use crate::emitter::kernels::nano_product::block_descriptors;
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};
use tenta_execution_artifact::{NEMOCHONK_EXPERT_SCALE, NEMOCHONK_EXPERTS};

pub mod shared;

const EXPERTS: u32 = NEMOCHONK_EXPERTS as u32;
const LATENT: u32 = EXPERT_WIDTH as u32;
const PICKS: u32 = tenta_schedule::nemochonk::PICKS as u32;
/// Values of one activated expert row.
const INNER: u32 = 4096;
const DESCRIPTOR: u32 = 16;
/// Where the latent rows and the descriptors of the down products lie in the packet of a pass, for each row of it.
const LATENT_AT: u32 = PICKS * DESCRIPTOR;
const DOWN_AT: u32 = LATENT_AT + 4 * LATENT;
/// Bytes that this kernel writes for a row into the packet, behind which the activations of the up products follow, and
/// those of its down descriptors, which end it. Over a turned bank these are tiles of one token.
#[must_use]
pub const fn route_packet(turned: bool) -> [usize; 2] {
    let down = PICKS * if turned { TILE as u32 } else { DESCRIPTOR };
    [(DOWN_AT + down) as usize, down as usize]
}
/// Bytes of the router's planes for a row: a score for each expert, then the latent row.
pub const ROUTE_SCORES: usize = 4 * (EXPERTS + LATENT) as usize;
/// Bytes of a row's gate weights and places of expert rows, which head the packet of the reduction.
pub const ROUTE_GATES: usize = 2 * 4 * PICKS as usize;
/// Bytes of the correction bias of one layer.
pub const ROUTE_BIAS: usize = 4 * EXPERTS as usize;

/// Shared bytes: the key of every expert, the best ten keys of each warp, then the winners' identities and
/// probabilities in order.
const WARPS: u32 = EXPERTS / 32;
const BEST_AT: u32 = 4 * EXPERTS;
const WON_AT: u32 = BEST_AT + 4 * WARPS * PICKS;
const SHARED: u32 = WON_AT + 8 * PICKS;
const _: () = assert!(EXPERTS.is_multiple_of(32) && LATENT > EXPERTS && LATENT <= 2 * EXPERTS);

/// `1 / ln 2`.
const PER_LN2: f64 = std::f64::consts::LOG2_E;
/// The largest exponent that the exponential is taken at. It is infinite there.
const MOST: f32 = 89.;

/// What the launches behind a choice read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Jobs {
    /// The choice's own descriptors, a job a pick.
    Own,
    /// The same over down banks that are turned by columns.
    OwnTurned,
    /// Tiles that the rows of a pass share, which `shared` cuts from the picks.
    Shared,
    /// Lists of a wide pass, which `lists` makes on every card from the heads alone. The latent rows stay where they are.
    Picks,
}

/// One block for every decode row of a pass.
#[must_use]
pub const fn route_grid(rows: u32) -> LaunchConfig {
    LaunchConfig {
        grid: [rows, 1, 1],
        block: [EXPERTS, 1, 1],
        dynamic_shared_bytes: 0,
    }
}

/// The bytes of one expert in the banks of the up and the down projections, which hold every expert of a layer, and the
/// launches of ten picks for each of `tokens` rows. The banks come as their target, their encoding and their bytes, and
/// the down bank may be `turned` by columns.
#[must_use]
pub fn nano_expert_launches(
    banks: [((Target, u32), u64); 2],
    turned: bool,
    tokens: usize,
) -> Option<([u64; 2], [LaunchConfig; 2])> {
    // A launch depends on how many jobs it takes, not on which.
    let picks = tokens * PICKS as usize;
    let latents: Vec<_> = (0..picks).map(|job| (0, job / PICKS as usize)).collect();
    let lines: Vec<_> = (0..picks).map(|job| (0, job)).collect();
    let mut descriptors = vec![0; picks * DESCRIPTOR as usize];
    let latent = 4 * LATENT as usize;
    let activated = 4 * INNER as usize;
    let [(up, up_bytes), (down, down_bytes)] = banks;
    let up = block_descriptors(
        up,
        (LATENT, INNER),
        up_bytes,
        &latents,
        tokens * latent,
        picks * activated,
        &mut descriptors,
    )?;
    let down = if turned {
        let from = Matrices {
            ggml: down.1,
            columns: INNER,
            rows: LATENT,
            bytes: down_bytes,
        };
        turned_grid(from, picks)?
    } else {
        block_descriptors(
            down,
            (INNER, LATENT),
            down_bytes,
            &lines,
            picks * activated,
            picks * latent,
            &mut descriptors,
        )?
    };
    let whole = |bytes: &u64| bytes.is_multiple_of(u64::from(EXPERTS));
    let strides = [up_bytes, down_bytes].map(|bytes| bytes / u64::from(EXPERTS));
    [up_bytes, down_bytes]
        .iter()
        .all(whole)
        .then_some((strides, [up, down]))
}

/// The probability of a router's score, `1 / (1 + exp(-x))` in binary32 with the exponential of the C library, as
/// `expert_route` has it.
fn emit_sigmoid(k: &mut KernelBuilder, x: Reg) -> Reg {
    let [exponent, p] = std::array::from_fn(|_| k.reg(RegClass::F32));
    k.line(format!("neg.f32 {exponent}, {x};"));
    k.line(format!(
        "min.f32 {exponent}, {exponent}, 0f{:08X};",
        MOST.to_bits()
    ));
    let e = power(k, exponent, PER_LN2);
    k.line(format!("add.rn.f32 {e}, {e}, 0f3f800000;"));
    k.line(format!("rcp.rn.f32 {p}, {e};"));
    p
}

/// Add to `rank` the shared keys that rank above `key`: of the `count` keys behind `from`, a larger one, or an equal one
/// in front of the lane's own place.
fn emit_rank(k: &mut KernelBuilder, from: Reg, count: u32, [key, own, rank]: [Reg; 3]) {
    let loaded: [Reg; 4] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let [above, equal, front] = std::array::from_fn(|_| k.reg(RegClass::Pred));
    for quad in 0..count / 4 {
        let [a, b, c, d] = loaded;
        k.line(format!(
            "ld.shared.v4.u32 {{{a}, {b}, {c}, {d}}}, [{from}+{}];",
            16 * quad
        ));
        for (i, other) in loaded.iter().enumerate() {
            let place = 4 * quad + i as u32;
            k.line(format!("setp.gt.u32 {above}, {other}, {key};"));
            k.line(format!("setp.eq.u32 {equal}, {other}, {key};"));
            k.line(format!("setp.gt.u32 {front}, {own}, {place};"));
            k.line(format!("and.pred {equal}, {equal}, {front};"));
            k.line(format!("or.pred {above}, {above}, {equal};"));
            k.line(format!("@{above} add.u32 {rank}, {rank}, 1;"));
        }
    }
}

/// `tenta_schedule::nemochonk::expert_route` for every row of a pass on the card, bit for bit, and what the launches behind
/// it read: the descriptors and the latent rows that `block_descriptors` writes for ten experts of one bank a row, and the
/// gate weights with the places of the expert rows that the reduction takes, all in row and gate order.
///
/// `scores` holds the plane of the router's scores and behind it that of the latent rows, `bias` the layer's correction,
/// and `up` and `down` are the bytes of one expert in either bank. The packet is the up descriptors of all rows, their
/// latent rows and their down descriptors, and `gates` has the head of every row. A row with a value that is no number, which
/// the host refuses, gets gate weights that are none, so its reduction and every score behind it are none either.
///
/// Under [`Jobs::Shared`] it writes no descriptor. The latent rows lie where `shared` has them, and the places of a row's
/// head name its experts.
///
/// Where the banks read `codes`, it leaves the latent rows in them, where `shared` has them, and its own descriptors are
/// `shared`'s tiles, one for each pick. Under [`Jobs::OwnTurned`] the exact down descriptors are such tiles too.
///
/// Under [`Jobs::Picks`] it writes the heads alone, with the experts' names for places, and binds `scores`, `bias` and `gates`.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_route(
    target: Target,
    jobs: Jobs,
    codes: Option<Int8Codes>,
) -> Result<PtxKernel, EmitError> {
    if jobs == Jobs::Picks && codes.is_some() {
        return Err(EmitError::BadOperand("Nano picks with latent rows"));
    }
    let name = match jobs {
        Jobs::Own => "nano_route",
        Jobs::OwnTurned => "nano_route_turned",
        Jobs::Shared => "nano_route_shared",
        Jobs::Picks => "nano_route_picks",
    };
    let latent_at = match (jobs, codes) {
        (Jobs::Own | Jobs::OwnTurned, None) => LATENT_AT,
        _ => shared::LATENT_AT,
    };
    let latent_row = codes.map_or(4 * LATENT, |codes| codes.row_bytes(EXPERT_WIDTH) as u32);
    let bits = codes.map_or("", |codes| match codes {
        Int8Codes::Eight => "_int8",
        Int8Codes::Sixteen => "_int16",
    });
    let mut k = KernelBuilder::new(target, &format!("{name}{bits}"))?;
    k.exact_block(route_grid(1).block)?;
    k.shared(SHARED, 0);
    let heads_alone = jobs == Jobs::Picks;
    let absent = |name: &str| heads_alone && matches!(name, "packet" | "up" | "down");
    for (name, kind) in [
        ("scores", ArgKind::Ptr),
        ("bias", ArgKind::Ptr),
        ("packet", ArgKind::Ptr),
        ("gates", ArgKind::Ptr),
        ("up", ArgKind::U64),
        ("down", ArgKind::U64),
    ] {
        if !absent(name) {
            k.param(name, kind)?;
        }
    }
    let [scores, bias, packet, gates, up, down] = {
        let mut of = |name: &str| match absent(name) {
            true => Ok(k.reg(RegClass::B64)),
            false => k.ld_param(name),
        };
        [
            of("scores")?,
            of("bias")?,
            of("packet")?,
            of("gates")?,
            of("up")?,
            of("down")?,
        ]
    };
    let [lane, warp, local, base, own, key, sign, rank] =
        std::array::from_fn(|_| k.reg(RegClass::B32));
    let [x, correction, value] = std::array::from_fn(|_| k.reg(RegClass::F32));
    let [good, finite, second, out, lower] = std::array::from_fn(|_| k.reg(RegClass::Pred));
    let [from, to, at] = std::array::from_fn(|_| k.reg(RegClass::B64));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("shr.u32 {warp}, {lane}, 5;"));
    k.line(format!("and.b32 {local}, {lane}, 31;"));

    // The latent row goes into the packet, and a value of it that is no number counts as a bad score does.
    let [row, rows, latent, below] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let plane = k.reg(RegClass::B64);
    k.line(format!("mov.u32 {row}, %ctaid.x;"));
    k.line(format!("mov.u32 {rows}, %nctaid.x;"));
    k.line(format!("mul.lo.u32 {below}, {row}, {};", 4 * LATENT));
    k.line(format!(
        "mad.lo.u32 {below}, {rows}, {}, {below};",
        4 * EXPERTS
    ));
    k.line(format!("mul.lo.u32 {latent}, {row}, {latent_row};"));
    k.line(format!(
        "mad.lo.u32 {latent}, {rows}, {latent_at}, {latent};"
    ));
    if let Some(codes) = codes {
        let [columns, first] = std::array::from_fn(|_| k.reg(RegClass::B32));
        k.line(format!("mul.lo.u32 {first}, {warp}, {CODED};"));
        k.line(format!("setp.ge.u32 {out}, {first}, {LATENT};"));
        k.line(format!("@{out} bra coded;"));
        k.line(format!("mov.u32 {columns}, {LATENT};"));
        k.line(format!("mad.wide.u32 {from}, {below}, 1, {scores};"));
        k.line(format!("mad.wide.u32 {to}, {latent}, 1, {packet};"));
        code_lane(&mut k, codes, [columns, first, local], [from, to]);
        k.label("coded")?;
    }
    k.line(format!("mad.wide.u32 {plane}, {lane}, 4, {scores};"));
    k.line(format!(
        "mad.wide.u32 {from}, {row}, {}, {plane};",
        4 * EXPERTS
    ));
    k.line(format!("mad.wide.u32 {plane}, {below}, 1, {plane};"));
    k.line(format!("ld.global.f32 {value}, [{plane}];"));
    k.line(format!("testp.finite.f32 {good}, {value};"));
    let copied = codes.is_none() && !heads_alone;
    if copied {
        k.line(format!("mad.wide.u32 {to}, {lane}, 4, {packet};"));
        k.line(format!("mad.wide.u32 {to}, {latent}, 1, {to};"));
        k.line(format!("st.global.f32 [{to}], {value};"));
    }
    k.line(format!(
        "setp.lt.u32 {second}, {lane}, {};",
        LATENT - EXPERTS
    ));
    k.line(format!("@!{second} bra scored;"));
    k.line(format!("ld.global.f32 {value}, [{plane}+{}];", 4 * EXPERTS));
    k.line(format!("testp.finite.f32 {finite}, {value};"));
    k.line(format!("and.pred {good}, {good}, {finite};"));
    if copied {
        k.line(format!("st.global.f32 [{to}+{}], {value};", 4 * EXPERTS));
    }
    k.label("scored")?;

    // The sigmoid of the score, and the corrected one as a key whose unsigned order is that of the numbers.
    k.line(format!("mad.wide.u32 {bias}, {lane}, 4, {bias};"));
    k.line(format!("ld.global.f32 {x}, [{from}];"));
    k.line(format!("ld.global.f32 {correction}, [{bias}];"));
    for loaded in [x, correction] {
        k.line(format!("testp.finite.f32 {finite}, {loaded};"));
        k.line(format!("and.pred {good}, {good}, {finite};"));
    }
    let p = emit_sigmoid(&mut k, x);
    k.line(format!("add.rn.f32 {value}, {p}, {correction};"));
    // Minus zero equals zero.
    k.line(format!("add.rn.f32 {value}, {value}, 0f00000000;"));
    k.line(format!("mov.b32 {key}, {value};"));
    k.line(format!("shr.s32 {sign}, {key}, 31;"));
    k.line(format!("or.b32 {sign}, {sign}, 0x80000000;"));
    k.line(format!("xor.b32 {key}, {key}, {sign};"));

    // Ten of a warp's keys at most are among the ten of the row, and only those meet the other warps'.
    k.line(format!("mov.u32 {base}, smem;"));
    k.line(format!("mad.lo.u32 {own}, {lane}, 4, {base};"));
    k.line(format!("st.shared.u32 [{own}], {key};"));
    k.line("bar.sync 0;");
    k.line(format!("mad.lo.u32 {own}, {warp}, 128, {base};"));
    k.line(format!("mov.u32 {rank}, 0;"));
    emit_rank(&mut k, own, 32, [key, local, rank]);
    k.line(format!("setp.ge.u32 {out}, {rank}, {PICKS};"));
    k.line(format!("mad.lo.u32 {local}, {warp}, {PICKS}, {rank};"));
    k.line(format!("mad.lo.u32 {own}, {local}, 4, {base};"));
    k.line(format!("@!{out} st.shared.u32 [{own}+{BEST_AT}], {key};"));
    k.line("bar.sync 0;");
    k.line(format!("@{out} bra met;"));
    k.line(format!("mov.u32 {rank}, 0;"));
    k.line(format!("add.u32 {own}, {base}, {BEST_AT};"));
    emit_rank(&mut k, own, WARPS * PICKS, [key, local, rank]);
    k.line(format!("setp.ge.u32 {out}, {rank}, {PICKS};"));
    k.line(format!("@{out} bra met;"));
    k.line(format!("mad.lo.u32 {own}, {rank}, 8, {base};"));
    k.line(format!("st.shared.u32 [{own}+{WON_AT}], {lane};"));
    k.line(format!("st.shared.f32 [{own}+{}], {p};", WON_AT + 4));
    k.label("met")?;
    let every = k.reg(RegClass::Pred);
    k.line(format!("bar.red.and.pred {every}, 0, {good};"));

    // The lanes of the ten gates weigh them over their sum in gate order.
    k.line(format!("setp.ge.u32 {out}, {lane}, {PICKS};"));
    k.line(format!("@{out} bra done;"));
    let mass = k.reg(RegClass::F32);
    k.line(format!("ld.shared.f32 {mass}, [{base}+{}];", WON_AT + 4));
    for gate in 1..PICKS {
        k.line(format!(
            "ld.shared.f32 {value}, [{base}+{}];",
            WON_AT + 8 * gate + 4
        ));
        k.line(format!("add.rn.f32 {mass}, {mass}, {value};"));
    }
    k.line(format!("setp.lt.f32 {lower}, {mass}, 0f38800000;"));
    k.line(format!("@{lower} mov.f32 {mass}, 0f38800000;"));
    let expert = k.reg(RegClass::B32);
    k.line(format!("mad.lo.u32 {own}, {lane}, 8, {base};"));
    k.line(format!("ld.shared.u32 {expert}, [{own}+{WON_AT}];"));
    k.line(format!("ld.shared.f32 {p}, [{own}+{}];", WON_AT + 4));
    k.line(format!(
        "mul.rn.f32 {p}, {p}, 0f{:08x};",
        NEMOCHONK_EXPERT_SCALE.to_bits()
    ));
    k.line(format!("div.rn.f32 {p}, {p}, {mass};"));
    k.line(format!("@!{every} mov.f32 {p}, 0f7fc00000;"));
    let [job, place] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("mad.lo.u32 {job}, {row}, {PICKS}, {lane};"));
    match jobs {
        Jobs::Own | Jobs::OwnTurned => k.line(format!("add.u32 {place}, {job}, {NANO_LOCAL_ROW};")),
        Jobs::Shared | Jobs::Picks => k.line(format!("mov.b32 {place}, {expert};")),
    };
    k.line(format!(
        "mad.wide.u32 {gates}, {row}, {ROUTE_GATES}, {gates};"
    ));
    k.line(format!("mad.wide.u32 {gates}, {lane}, 4, {gates};"));
    k.line(format!("st.global.f32 [{gates}], {p};"));
    k.line(format!("st.global.u32 [{gates}+{}], {place};", 4 * PICKS));

    if matches!(jobs, Jobs::Shared | Jobs::Picks) {
        k.label("done")?;
        k.line("ret;");
        return k.finish();
    }

    if let Some(codes) = codes {
        shared::own_tiles(
            &mut k,
            codes,
            [packet, up, down],
            [rows, job, expert, latent],
        );
        k.label("done")?;
        k.line("ret;");
        return k.finish();
    }

    // Where a product's matrix, its input behind the descriptors and its output lie.
    let [wide, below] = std::array::from_fn(|_| k.reg(RegClass::B64));
    let [whole, tiles] = route_packet(jobs == Jobs::OwnTurned);
    k.line(format!("cvt.u64.u32 {wide}, {expert};"));
    k.line(format!(
        "mad.wide.u32 {below}, {rows}, {}, {packet};",
        whole - tiles
    ));
    k.line(format!(
        "mad.wide.u32 {packet}, {job}, {DESCRIPTOR}, {packet};"
    ));
    let [activated, line] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("mul.lo.u32 {activated}, {job}, {};", 4 * INNER));
    k.line(format!("mul.lo.u32 {line}, {job}, {};", 4 * LATENT));
    let header = k.reg(RegClass::B32);
    k.line(format!("mul.lo.u64 {at}, {wide}, {up};"));
    k.line(format!("st.global.u64 [{packet}], {at};"));
    k.line(format!("st.global.u32 [{packet}+8], {latent};"));
    k.line(format!("st.global.u32 [{packet}+12], {activated};"));
    // The down products read from their own descriptors on, and the activations follow those of all rows.
    k.line(format!("mul.lo.u64 {at}, {wide}, {down};"));
    k.line(format!(
        "mad.lo.u32 {header}, {rows}, {tiles}, {activated};"
    ));
    if jobs == Jobs::OwnTurned {
        let [matrix, one, zero] = std::array::from_fn(|_| k.reg(RegClass::B32));
        k.line(format!("mad.wide.u32 {below}, {job}, {TILE}, {below};"));
        k.line(format!("cvt.u32.u64 {matrix}, {at};"));
        k.line(format!("mov.u32 {one}, 1;"));
        k.line(format!("mov.u32 {zero}, 0;"));
        k.line(format!(
            "st.global.v4.u32 [{below}], {{{matrix}, {one}, {job}, {zero}}};"
        ));
        k.line(format!(
            "st.global.v4.u32 [{below}+16], {{{header}, {header}, {header}, {header}}};"
        ));
    } else {
        k.line(format!(
            "mad.wide.u32 {below}, {job}, {DESCRIPTOR}, {below};"
        ));
        k.line(format!("st.global.u64 [{below}], {at};"));
        k.line(format!("st.global.u32 [{below}+8], {header};"));
        k.line(format!("st.global.u32 [{below}+12], {line};"));
    }
    k.label("done")?;
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
#[path = "route/tests.rs"]
mod tests;
