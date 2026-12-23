// =============================================================================
// File: route.rs
// Description: Pick and weigh the ten experts of a Nano decode row on the card that holds them.
// Example: let kernel = nano_route(Target::Sm86)?;
// =============================================================================

use super::residual::{EXPERT_WIDTH, NANO_LOCAL_ROW};
use super::sparse::power;
use crate::emitter::kernels::nano_product::{down_descriptors, pack_experts};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};
use tenta_execution_artifact::{NEMOCHONK_EXPERT_SCALE, NEMOCHONK_EXPERTS};

const EXPERTS: u32 = NEMOCHONK_EXPERTS as u32;
const LATENT: u32 = EXPERT_WIDTH as u32;
const PICKS: u32 = tenta_schedule::nemochonk::PICKS as u32;
/// Values of one activated expert row.
const INNER: u32 = 4096;
const DESCRIPTOR: u32 = 16;
/// Where the latent row and the descriptors of the down products lie in the packet of a decode row's experts.
const LATENT_AT: u32 = PICKS * DESCRIPTOR;
const DOWN_AT: u32 = LATENT_AT + 4 * LATENT;
/// Bytes of the packet that this kernel writes, behind which the activations of the up products follow.
pub const ROUTE_PACKET: usize = (DOWN_AT + PICKS * DESCRIPTOR) as usize;
/// Bytes of the router's rows: a score for each expert, then the latent row.
pub const ROUTE_SCORES: usize = 4 * (EXPERTS + LATENT) as usize;
/// Bytes of the gate weights and the places of the expert rows, which head the packet of the reduction.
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

/// One block for one decode row.
pub const ROUTE_GRID: LaunchConfig = LaunchConfig {
    grid: [1, 1, 1],
    block: [EXPERTS, 1, 1],
    dynamic_shared_bytes: 0,
};

/// The bytes of one expert in the banks of the up and the down projections, which hold every expert of a layer, and the
/// launches of ten picks. The banks come as their target, their encoding and their bytes.
#[must_use]
pub fn nano_expert_launches(
    banks: [((Target, u32), u64); 2],
) -> Option<([u64; 2], [LaunchConfig; 2])> {
    // A launch depends on how many experts it takes, not on which.
    let any: [usize; PICKS as usize] = std::array::from_fn(|i| i);
    let latent = [0.; LATENT as usize];
    let mut packet = [0; ROUTE_PACKET];
    let (above, below) = packet.split_at_mut(DOWN_AT as usize);
    let activations = (PICKS * 4 * INNER) as usize;
    let rows = (PICKS * 4 * LATENT) as usize;
    let [(up, up_bytes), (down, down_bytes)] = banks;
    let up = pack_experts(up, LATENT, up_bytes, &any, &latent, activations, above)?;
    let down = down_descriptors(down, down_bytes, &any, activations, rows, below)?;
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

/// `tenta_schedule::nemochonk::expert_route` for one row on the card, bit for bit, and what the launches behind it read:
/// the descriptors and the latent row that `pack_experts` and `down_descriptors` write for ten experts of one bank each,
/// and the gate weights with the places of the expert rows that the reduction takes, all in gate order.
///
/// `scores` holds the router's scores and the latent row, `bias` the layer's correction, and `up` and `down` are the bytes
/// of one expert in either bank. A row with a value that is no number, which the host refuses, gets gate weights that are
/// none, so its reduction and every score behind it are none either.
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_route(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_route")?;
    k.exact_block(ROUTE_GRID.block)?;
    k.shared(SHARED, 0);
    for name in ["scores", "bias", "packet", "gates"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["up", "down"] {
        k.param(name, ArgKind::U64)?;
    }
    let [scores, bias, packet, gates, up, down] = {
        let mut of = |name: &str| k.ld_param(name);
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
    k.line(format!("mad.wide.u32 {from}, {lane}, 4, {scores};"));
    k.line(format!("mad.wide.u32 {to}, {lane}, 4, {packet};"));
    k.line(format!("ld.global.f32 {value}, [{from}+{}];", 4 * EXPERTS));
    k.line(format!("testp.finite.f32 {good}, {value};"));
    k.line(format!("st.global.f32 [{to}+{LATENT_AT}], {value};"));
    k.line(format!(
        "setp.lt.u32 {second}, {lane}, {};",
        LATENT - EXPERTS
    ));
    k.line(format!("@!{second} bra scored;"));
    k.line(format!("ld.global.f32 {value}, [{from}+{}];", 8 * EXPERTS));
    k.line(format!("testp.finite.f32 {finite}, {value};"));
    k.line(format!("and.pred {good}, {good}, {finite};"));
    k.line(format!(
        "st.global.f32 [{to}+{}], {value};",
        LATENT_AT + 4 * EXPERTS
    ));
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
    let place = k.reg(RegClass::B32);
    k.line(format!("add.u32 {place}, {lane}, {NANO_LOCAL_ROW};"));
    k.line(format!("mad.wide.u32 {gates}, {lane}, 4, {gates};"));
    k.line(format!("st.global.f32 [{gates}], {p};"));
    k.line(format!("st.global.u32 [{gates}+{}], {place};", 4 * PICKS));

    // Where a product's matrix, its input behind the descriptors and its output lie.
    let wide = k.reg(RegClass::B64);
    k.line(format!("cvt.u64.u32 {wide}, {expert};"));
    k.line(format!(
        "mad.wide.u32 {packet}, {lane}, {DESCRIPTOR}, {packet};"
    ));
    let [activated, line] = std::array::from_fn(|_| k.reg(RegClass::B32));
    k.line(format!("mul.lo.u32 {activated}, {lane}, {};", 4 * INNER));
    k.line(format!("mul.lo.u32 {line}, {lane}, {};", 4 * LATENT));
    let header = k.reg(RegClass::B32);
    k.line(format!("mov.u32 {header}, {LATENT_AT};"));
    k.line(format!("mul.lo.u64 {at}, {wide}, {up};"));
    k.line(format!("st.global.u64 [{packet}], {at};"));
    k.line(format!("st.global.u32 [{packet}+8], {header};"));
    k.line(format!("st.global.u32 [{packet}+12], {activated};"));
    k.line(format!("mul.lo.u64 {at}, {wide}, {down};"));
    k.line(format!("st.global.u64 [{packet}+{DOWN_AT}], {at};"));
    k.line(format!("add.u32 {header}, {activated}, {LATENT_AT};"));
    k.line(format!(
        "st.global.u32 [{packet}+{}], {header};",
        DOWN_AT + 8
    ));
    k.line(format!(
        "st.global.u32 [{packet}+{}], {line};",
        DOWN_AT + 12
    ));
    k.label("done")?;
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
#[path = "route/tests.rs"]
mod tests;
