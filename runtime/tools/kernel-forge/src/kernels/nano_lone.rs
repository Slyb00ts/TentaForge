// =============================================================================
// File: nano_lone.rs
// Description: What a NemoChonk Nano decode step computes on the card between its products: the choice of a row's ten experts, the exponents of its decays, the cache row of its position, the visit of its residual streams and the sum of its experts.
// Example: kernel-forge nano-lone-route backends/amd/asm/nano_lone_route_gfx1201_v1.s
// =============================================================================

//! **The bits are the host's.** The route is `tenta_schedule::nemochonk::expert_route`, the exponents are
//! `Decays::exponents` and the cache row is `IndexNorm::stored_row` of the engine, step for step. So a step whose packets
//! were built at the load picks, decays and stores as a prompt block does, for which the host computes the same three.
//!
//! A value that is no number leaves a one in the fault word. The packets behind it still run to their end, over lists
//! that name stored matrices.

use super::graph_transcend::{SOFTPLUS_IN, SOFTPLUS_OUT, TranscendConstants, divide_f64, softplus};
use super::nano_product::ops;
use super::nano_rows::{exp2_constants, powered, split_exponent, sqrt_f32};
use super::sampling::divide_f32;
use crate::asm::Source;

/// Lanes of a wave, the scores of a row, and the experts it runs.
const WAVE_LANES: u32 = 32;
const SCORES: u32 = 512;
const PICKS: u32 = 10;
/// Columns of a residual row.
const WIDTH: u32 = 3072;
/// Bytes of an expert's entry in the table of its layer: on each card the address of its up and of its down projection,
/// or zeros on the card that does not have it.
pub const NANO_EXPERT_ENTRY: usize = 32;
/// Bytes from one matrix of a product's list to the next, and from the ups of a list to the downs.
pub const NANO_LISTED_MATRIX: usize = 16;

fn pair(v: u32) -> String {
    format!("v[{v}:{}]", v + 1)
}

/// A one in the fault word at `s[word]` where a lane's `value` is no number.
fn fault(out: &mut Source, value: u32, scratch: u32, word: u32) {
    ops(
        out,
        &format!(
            "s_mov_b32 s46, exec_lo
v_cmpx_class_f32 v{value}, 0x207
v_mov_b32 v{scratch}, 0
v_mov_b32 v{0}, 1
global_store_dword v{scratch}, v{0}, s[{word}:{1}]
s_mov_b32 exec_lo, s46",
            scratch + 1,
            word + 1
        ),
    );
}

/// The largest or the smallest of the lanes' values of `v`, in every lane. `op` is a commutative binary instruction.
fn reduced(out: &mut Source, op: &str, v: u32, scratch: u32) {
    out.line(&format!("v_permlanex16_b32 v{scratch}, v{v}, s24, s25"));
    out.line(&format!("{op} v{v}, v{scratch}, v{v}"));
    for step in [8, 4, 2, 1] {
        out.line(&format!(
            "{op}_dpp v{v}, v{v}, v{v} row_xmask:{step} row_mask:0xf bank_mask:0xf"
        ));
    }
}

/// **The ten experts of a row.** Arguments: `0x00` 512 scores, `0x08` their corrections, `0x10` the layer's table of
/// [`NANO_EXPERT_ENTRY`] bytes an expert, `0x18` and `0x20` the first and the second card's list of matrices (ten ups, ten
/// downs, [`NANO_LISTED_MATRIX`] bytes each, of which this writes the address, zero for a gate whose expert the other card
/// has) or zero, `0x28` the ten weights, `0x30` the fault word, `0x38` the table of 32 powers, `0x40` the scale of a
/// weight. One wave. A lane has the scores 32 apart.
pub fn route() -> String {
    let mut out = Source::new(
        "nano_lone_route_gfx1201_v1.s",
        "The ten experts of one Nano token row, their weights, and where each card finds their matrices.",
    );
    const OWN: u32 = SCORES / WAVE_LANES;
    const PROBABILITY: u32 = 16;
    const CORRECTED: u32 = 32;
    const REST: u32 = 48;
    const POWER: u32 = 80;
    const EXPONENT: u32 = 112;
    /// The picks of the lanes: lane `g` keeps gate `g`.
    const PICKED: u32 = 128;
    const SHARE: u32 = 129;
    const MASS: u32 = 130;
    const NONE: u32 = 131;
    ops(
        &mut out,
        "s_load_dwordx16 s[4:19], s[0:1], 0x0
s_load_dword s20, s[0:1], 0x40
s_mov_b32 s24, 0x76543210
s_mov_b32 s25, 0xfedcba98
v_and_b32 v0, 31, v0
v_lshlrev_b32 v1, 2, v0",
    );
    exp2_constants(&mut out);
    let inverse = std::f64::consts::LOG2_E.to_bits();
    out.line(&format!("s_mov_b32 s26, {:#x}", inverse as u32));
    out.line(&format!("s_mov_b32 s27, {:#x}", inverse >> 32));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_mov_b64 s[68:69], s[18:19]");
    for (to, base) in [(PROBABILITY, 4), (CORRECTED, 6)] {
        for i in 0..OWN {
            out.line(&format!(
                "global_load_dword v{}, v1, s[{base}:{}] offset:{}",
                to + i,
                base + 1,
                i * WAVE_LANES * 4
            ));
        }
    }
    out.line("v_mov_b32 v2, 0");
    out.line("s_waitcnt vmcnt(0)");
    // no number times zero is none
    for i in 0..2 * OWN {
        out.line(&format!("v_fma_f32 v2, 0, v{}, v2", PROBABILITY + i));
    }
    fault(&mut out, 2, 4, 16);
    out.comment("p = 1 / (1 + exp(-x)), with the C library's expf");
    for i in 0..OWN {
        let (x, rest) = (PROBABILITY + i, REST + 2 * i);
        ops(
            &mut out,
            &format!(
                "v_max_num_f32 v2, 0xc2dc0000, -v{x}
v_min_num_f32 v2, 0x43000000, v2
v_cvt_f64_f32 {0}, v2
v_mul_f64 {0}, {0}, s[26:27]",
                pair(rest)
            ),
        );
        split_exponent(&mut out, (rest, rest), (POWER + 2 * i, EXPONENT + i), 4);
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_mov_b32 v3, 1.0");
    for i in 0..OWN {
        let p = PROBABILITY + i;
        let power = (POWER + 2 * i, EXPONENT + i);
        powered(&mut out, 2, (REST + 2 * i, 4), power, [6, 8]);
        out.line("v_add_f32 v2, 1.0, v2");
        divide_f32(&mut out, p, 3, 2, [4, 5, 6, 7, 8]);
        out.line(&format!("v_add_f32 v{0}, v{p}, v{0}", CORRECTED + i));
    }
    ops(
        &mut out,
        &format!(
            "v_mov_b32 v{NONE}, 0xff800000
v_mov_b32 v{MASS}, 0
v_mov_b32 v{PICKED}, 0
v_mov_b32 v{SHARE}, 0"
        ),
    );
    for gate in 0..PICKS {
        out.comment(&format!(
            "gate {gate}: the highest corrected score that is left, of equal ones the lowest expert"
        ));
        out.line(&format!(
            "v_max_num_f32 v2, v{CORRECTED}, v{}",
            CORRECTED + 1
        ));
        for i in 2..OWN {
            out.line(&format!("v_max_num_f32 v2, v2, v{}", CORRECTED + i));
        }
        reduced(&mut out, "v_max_num_f32", 2, 3);
        out.line("v_mov_b32 v4, -1");
        for i in (0..OWN).rev() {
            out.line(&format!("v_cmp_eq_f32 vcc_lo, v2, v{}", CORRECTED + i));
            out.line(&format!("v_mov_b32 v5, {}", i * WAVE_LANES));
            out.line("v_cndmask_b32 v4, v4, v5, vcc_lo");
        }
        // -1 keeps all its bits
        out.line("v_or_b32 v4, v4, v0");
        reduced(&mut out, "v_min_u32", 4, 3);
        out.line("v_mov_b32 v6, 0");
        for i in 0..OWN {
            let (p, c) = (PROBABILITY + i, CORRECTED + i);
            ops(
                &mut out,
                &format!(
                    "v_or_b32 v5, {}, v0
v_cmp_eq_u32 vcc_lo, v4, v5
v_cndmask_b32 v6, v6, v{p}, vcc_lo
v_cndmask_b32 v{c}, v{c}, v{NONE}, vcc_lo",
                    i * WAVE_LANES
                ),
            );
        }
        reduced(&mut out, "v_max_num_f32", 6, 3);
        ops(
            &mut out,
            &format!(
                "v_add_f32 v{MASS}, v{MASS}, v6
v_cmp_eq_u32 vcc_lo, {gate}, v0
v_cndmask_b32 v{PICKED}, v{PICKED}, v4, vcc_lo
v_cndmask_b32 v{SHARE}, v{SHARE}, v6, vcc_lo"
            ),
        );
    }
    out.comment("p * scale / max(mass, 2^-14)");
    ops(
        &mut out,
        &format!(
            "s_mov_b32 exec_lo, {:#x}
v_max_num_f32 v{MASS}, 0x38800000, v{MASS}
v_mul_f32 v{SHARE}, s20, v{SHARE}",
            (1 << PICKS) - 1
        ),
    );
    divide_f32(&mut out, 2, SHARE, MASS, [4, 5, 6, 7, 8]);
    ops(
        &mut out,
        &format!(
            "global_store_dword v1, v2, s[14:15]
v_and_b32 v{PICKED}, {}, v{PICKED}
v_lshlrev_b32 v3, {}, v{PICKED}
v_lshlrev_b32 v1, {}, v0
global_load_dwordx4 v[8:11], v3, s[8:9]
global_load_dwordx4 v[12:15], v3, s[8:9] offset:16
s_waitcnt vmcnt(0)
global_store_dwordx2 v1, v[8:9], s[10:11]
global_store_dwordx2 v1, v[10:11], s[10:11] offset:{downs}
s_cmp_eq_u64 s[12:13], 0
s_cbranch_scc1 .Ldone
global_store_dwordx2 v1, v[12:13], s[12:13]
global_store_dwordx2 v1, v[14:15], s[12:13] offset:{downs}",
            SCORES - 1,
            NANO_EXPERT_ENTRY.trailing_zeros(),
            NANO_LISTED_MATRIX.trailing_zeros(),
            downs = PICKS as usize * NANO_LISTED_MATRIX,
        ),
    );
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// **The exponents of the decays**, `decay · softplus(alpha · x + bias)`. Arguments: `0x00` the row, `0x08` the weights of
/// the card's heads, 3,072 each, `0x10` their biases, `0x18` their decays, `0x20` the exponents. A wave has four heads. A
/// dot is eight binary64 chains, eight columns apart, added up in order.
pub fn rates() -> String {
    let mut out = Source::new(
        "nano_lone_rates_gfx1201_v1.s",
        "The exponents of four Nano recurrent heads from one residual row, in binary64.",
    );
    // the softplus takes v4 to v61
    const SUM: u32 = 62;
    const BIAS: u32 = 64;
    const DECAY: u32 = 65;
    const RING: u32 = 66;
    const TURN: u32 = 16;
    const CHAINS: u32 = 8;
    let turns = WIDTH / CHAINS / TURN;
    ops(
        &mut out,
        &format!(
            "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx2 s[12:13], s[0:1], 0x20
v_and_b32 v0, 31, v0
s_lshl_b32 s14, ttmp9, 2
v_lshrrev_b32 v1, 3, v0
v_or_b32 v1, s14, v1
v_lshlrev_b32 v3, 2, v1
v_and_b32 v0, 7, v0
v_lshlrev_b32 v0, 2, v0
v_mul_u32_u24 v1, {}, v1
v_add_nc_u32 v1, v1, v0
v_mov_b32 v{SUM}, 0
v_mov_b32 v{}, 0
s_waitcnt lgkmcnt(0)
global_load_dword v{BIAS}, v3, s[8:9]
global_load_dword v{DECAY}, v3, s[10:11]",
            WIDTH * 4,
            SUM + 1
        ),
    );
    let slot = |of: u32| RING + 2 * TURN * of;
    let bytes = TURN * CHAINS * 4;
    let issue = |out: &mut Source, of: u32, ahead: u32| {
        for i in 0..TURN {
            let offset = ahead * bytes + i * CHAINS * 4;
            out.line(&format!(
                "global_load_dword v{}, v0, s[4:5] offset:{offset}",
                slot(of) + i
            ));
            out.line(&format!(
                "global_load_dword v{}, v1, s[6:7] offset:{offset}",
                slot(of) + TURN + i
            ));
        }
    };
    issue(&mut out, 0, 0);
    issue(&mut out, 1, 1);
    out.line(&format!("s_mov_b32 s15, {}", turns / 2));
    out.label(".Lturn");
    for of in 0..2 {
        out.line(&format!("s_waitcnt vmcnt({})", 2 * TURN));
        for i in 0..TURN {
            let x = slot(of) + i;
            // the product of two binary32 numbers is exact, so one rounding is the sum's
            ops(
                &mut out,
                &format!(
                    "v_cvt_f64_f32 v[4:5], v{x}
v_cvt_f64_f32 v[6:7], v{}
v_fma_f64 {sum}, v[4:5], v[6:7], {sum}",
                    x + TURN,
                    sum = pair(SUM)
                ),
            );
        }
        // The two turns behind the last one are read and not used.
        issue(&mut out, of, 2 + of);
    }
    ops(
        &mut out,
        &format!(
            "v_add_nc_u32 v0, {0}, v0
v_add_nc_u32 v1, {0}, v1
s_sub_u32 s15, s15, 1
s_cmp_lg_u32 s15, 0
s_cbranch_scc1 .Lturn
s_waitcnt vmcnt(0)",
            2 * bytes
        ),
    );
    out.comment("the chains of a head in order");
    let chain = |out: &mut Source, to: u32, chain: u32| {
        let lanes = vec![chain.to_string(); CHAINS as usize].join(",");
        for half in 0..2 {
            out.line(&format!(
                "v_mov_b32_dpp v{}, v{} dpp8:[{lanes}]",
                to + half,
                SUM + half
            ));
        }
    };
    chain(&mut out, 4, 0);
    for of in 1..CHAINS {
        chain(&mut out, 6, of);
        out.line("v_add_f64 v[4:5], v[4:5], v[6:7]");
    }
    out.line(&format!("v_cvt_f64_f32 v[6:7], v{BIAS}"));
    out.line(&format!("v_add_f64 {}, v[4:5], v[6:7]", pair(SOFTPLUS_IN)));
    softplus(&mut out, &mut TranscendConstants::default());
    ops(
        &mut out,
        &format!(
            "v_cvt_f64_f32 v[8:9], v{DECAY}
v_mul_f64 v[8:9], v[8:9], {}
v_cvt_f32_f64 v2, v[8:9]
s_mov_b32 exec_lo, 0x01010101
global_store_dword v3, v2, s[12:13]
s_endpgm",
            pair(SOFTPLUS_OUT)
        ),
    );
    out.finish()
}

/// The square root of a binary64 number between `2^-500` and `2^500`, to nearest: an estimate and three steps, the last two
/// of which add what the square leaves. It takes four scratch pairs.
fn sqrt_f64(out: &mut Source, result: u32, x: u32, scratch: u32) {
    let [half, error] = [scratch, scratch + 2].map(pair);
    let (root, x) = (pair(result), pair(x));
    ops(
        out,
        &format!(
            "v_rsq_f64 {half}, {x}
v_mul_f64 {root}, {x}, {half}
v_mul_f64 {half}, 0.5, {half}
v_fma_f64 {error}, -{half}, {root}, 0.5
v_fma_f64 {root}, {root}, {error}, {root}
v_fma_f64 {half}, {half}, {error}, {half}
v_fma_f64 {error}, -{root}, {root}, {x}
v_fma_f64 {root}, {error}, {half}, {root}
v_fma_f64 {error}, -{root}, {root}, {x}
v_fma_f64 {root}, {error}, {half}, {root}"
        ),
    );
}

/// The E4M3 code of the finite FP32 number `v`, to nearest even and no larger than 448, in its place. Three scratch
/// registers.
fn coded(out: &mut Source, v: u32, scratch: u32) {
    let [size, code, small] = [0, 1, 2].map(|at| scratch + at);
    ops(
        out,
        &format!(
            "v_and_b32 v{size}, 0x7fffffff, v{v}
v_min_num_f32 v{size}, 0x43e00000, v{size}
v_mul_f32 v{small}, 0x44000000, v{size}
v_rndne_f32 v{small}, v{small}
v_cvt_u32_f32 v{small}, v{small}
v_cmp_gt_f32 vcc_lo, 0x3c800000, v{size}
v_subrev_nc_u32 v{size}, 0x3c000000, v{size}
v_bfe_u32 v{code}, v{size}, 20, 1
v_add3_u32 v{code}, v{code}, v{size}, 0x7ffff
v_lshrrev_b32 v{code}, 20, v{code}
v_cndmask_b32 v{code}, v{code}, v{small}, vcc_lo
v_lshrrev_b32 v{v}, 24, v{v}
v_and_b32 v{v}, 0x80, v{v}
v_or_b32 v{v}, v{v}, v{code}"
        ),
    );
}

/// **The cache row of a position.** Arguments: `0x00` a key and `0x08` a value of 256, `0x10` the index row of 128, `0x18`
/// and `0x20` the gain and the bias of its norm, `0x28`, `0x30` and `0x38` where the E4M3 codes of the three go, `0x40` the
/// fault word. One wave. The norm is computed in binary64, its two sums in column order.
pub fn store() -> String {
    let mut out = Source::new(
        "nano_lone_store_gfx1201_v1.s",
        "The E4M3 codes of one Nano position: its key, its value and its normalized index row.",
    );
    const INDEX: u32 = 128;
    /// The whole index row, then what a lane codes: eight words of the key, eight of the value and four of the index.
    const ROW: u32 = 64;
    const OWN: u32 = 192;
    const GAIN: u32 = 32;
    const BIAS: u32 = 36;
    const MEAN: u32 = 2;
    const SPREAD: u32 = 4;
    let floor = 1e-6_f64.to_bits();
    ops(
        &mut out,
        &format!(
            "s_load_dwordx16 s[4:19], s[0:1], 0x0
s_load_dwordx2 s[20:21], s[0:1], 0x40
s_mov_b32 s22, {:#x}
s_mov_b32 s23, {:#x}
v_and_b32 v0, 31, v0
v_lshlrev_b32 v1, 4, v0
v_mov_b32 v6, 0
s_waitcnt lgkmcnt(0)",
            floor as u32,
            floor >> 32
        ),
    );
    for quad in 0..INDEX / 4 {
        let v = ROW + 4 * quad;
        out.line(&format!(
            "global_load_dwordx4 v[{v}:{}], v6, s[8:9] offset:{}",
            v + 3,
            quad * 16
        ));
    }
    out.line("v_lshlrev_b32 v7, 5, v0");
    for (at, base) in [(0, 4), (8, 6)] {
        for quad in 0..2 {
            let v = OWN + at + 4 * quad;
            out.line(&format!(
                "global_load_dwordx4 v[{v}:{}], v7, s[{base}:{}] offset:{}",
                v + 3,
                base + 1,
                quad * 16
            ));
        }
    }
    for (v, base) in [(OWN + 16, 8), (GAIN, 10), (BIAS, 12)] {
        out.line(&format!(
            "global_load_dwordx4 v[{v}:{}], v1, s[{base}:{}]",
            v + 3,
            base + 1
        ));
    }
    let (mean, spread) = (pair(MEAN), pair(SPREAD));
    for v in MEAN..SPREAD + 2 {
        out.line(&format!("v_mov_b32 v{v}, 0"));
    }
    out.line("s_waitcnt vmcnt(0)");
    for i in 0..INDEX {
        out.line(&format!("v_cvt_f64_f32 v[8:9], v{}", ROW + i));
        out.line(&format!("v_add_f64 {mean}, {mean}, v[8:9]"));
    }
    let logarithm = INDEX.trailing_zeros();
    out.line(&format!("v_ldexp_f64 {mean}, {mean}, -{logarithm}"));
    for i in 0..INDEX {
        ops(
            &mut out,
            &format!(
                "v_cvt_f64_f32 v[8:9], v{}
v_add_f64 v[8:9], v[8:9], -{mean}
v_mul_f64 v[8:9], v[8:9], v[8:9]
v_add_f64 {spread}, {spread}, v[8:9]",
                ROW + i
            ),
        );
    }
    ops(
        &mut out,
        &format!(
            "v_ldexp_f64 {spread}, {spread}, -{logarithm}
v_add_f64 {spread}, {spread}, s[22:23]"
        ),
    );
    sqrt_f64(&mut out, 10, SPREAD, 12);
    for i in 0..4 {
        let own = OWN + 16 + i;
        ops(
            &mut out,
            &format!(
                "v_cvt_f64_f32 v[8:9], v{own}
v_add_f64 v[8:9], v[8:9], -{mean}"
            ),
        );
        divide_f64(&mut out, 8, 8, 10);
        ops(
            &mut out,
            &format!(
                "v_cvt_f64_f32 v[12:13], v{}
v_mul_f64 v[8:9], v[8:9], v[12:13]
v_cvt_f64_f32 v[12:13], v{}
v_add_f64 v[8:9], v[8:9], v[12:13]
v_cvt_f32_f64 v{own}, v[8:9]",
                GAIN + i,
                BIAS + i
            ),
        );
    }
    out.line("v_mov_b32 v2, 0");
    for i in 0..20 {
        out.line(&format!("v_fma_f32 v2, 0, v{}, v2", OWN + i));
    }
    fault(&mut out, 2, 3, 20);
    for word in 0..5 {
        let first = OWN + 4 * word;
        for i in 0..4 {
            coded(&mut out, first + i, 8);
        }
        for i in 1..4 {
            out.line(&format!(
                "v_lshl_or_b32 v{first}, v{}, {}, v{first}",
                first + i,
                8 * i
            ));
        }
        out.line(&format!("v_mov_b32 v{}, v{first}", 20 + word));
    }
    ops(
        &mut out,
        "v_lshlrev_b32 v1, 3, v0
v_lshlrev_b32 v2, 2, v0
global_store_dwordx2 v1, v[20:21], s[14:15]
global_store_dwordx2 v1, v[22:23], s[16:17]
global_store_dword v2, v24, s[18:19]
s_endpgm",
    );
    out.finish()
}

/// Rounds that move every start by all the misses before it, before each start becomes the end it has to meet.
const LEAPS: u32 = 8;
/// Where a visit's and a reduction's waves leave the scales of their rows, behind the squares of two residual rows.
const SCALES: u32 = 2 * WIDTH * 4;
/// Local memory of the two, and the threads of each: four columns a lane.
pub const NANO_LONE_NORM_SEGMENT: usize = SCALES as usize + 16;
pub const NANO_LONE_VISIT_THREADS: usize = WIDTH as usize / 4;
pub const NANO_LONE_COMBINE_THREADS: usize = LATENT as usize / 4;
/// Words of an expert's row.
const LATENT: u32 = 768;

fn barrier(out: &mut Source) {
    ops(
        out,
        "s_wait_dscnt 0x0\ns_barrier_signal -1\ns_barrier_wait 0xffff",
    );
}

/// The sum of the lanes' values of `v` up to each lane. It names no rounding: it only guesses.
fn running(out: &mut Source, v: u32, scratch: u32) {
    for step in [1, 2, 4, 8] {
        out.line(&format!(
            "v_add_f32 v{v}, v{v}, v{v} row_shr:{step} bound_ctrl:0"
        ));
    }
    ops(
        out,
        &format!(
            "v_permlanex16_b32 v{scratch}, v{v}, -1, -1
s_mov_b32 exec_lo, 0xffff0000
v_add_f32 v{v}, v{v}, v{scratch}
s_mov_b32 exec_lo, -1"
        ),
    );
}

/// The value of the lane before in each lane, and zero in the first.
fn before(out: &mut Source, to: u32, from: u32) {
    ops(
        out,
        &format!(
            "v_permlanex16_b32 v{to}, v{from}, -1, -1
v_mov_b32 v{to}, v{from} row_shr:1
s_mov_b32 exec_lo, 1
v_mov_b32 v{to}, 0
s_mov_b32 exec_lo, -1"
        ),
    );
}

/// **The strict sum of a wave's values, `count` a lane, in the order of the lanes**, as the last lane's `end`. Each lane
/// adds its own from a start it guesses, and the wave ends when every start is, bit for bit, the end of the lane before:
/// then the lanes' sums are one chain, whatever the guesses were. A start that missed moves by its own miss and by those
/// before it, which hits unless a tie or a power of two lies between. Behind [`LEAPS`] of them a start becomes the end
/// before it, so each round settles one lane more, and the wave ends for any values.
fn strict_sum(
    out: &mut Source,
    (values, count): (u32, u32),
    [end, start, miss, scratch]: [u32; 4],
) {
    let chain = |out: &mut Source, from: Option<u32>| {
        match from {
            Some(from) => out.line(&format!("v_add_f32 v{end}, v{from}, v{values}")),
            None => out.line(&format!("v_mov_b32 v{end}, v{values}")),
        }
        for i in 1..count {
            out.line(&format!("v_add_f32 v{end}, v{end}, v{}", values + i));
        }
    };
    chain(out, None);
    running(out, end, scratch);
    before(out, start, end);
    out.line("s_mov_b32 s43, 0");
    out.label(".Lround");
    chain(out, Some(start));
    before(out, miss, end);
    ops(
        out,
        &format!(
            "v_cmp_ne_u32 vcc_lo, v{miss}, v{start}
s_cmp_eq_u32 vcc_lo, 0
s_cbranch_scc1 .Lsettled
s_add_u32 s43, s43, 1
s_cmp_gt_u32 s43, {LEAPS}
s_cbranch_scc1 .Lstep
v_sub_f32 v{miss}, v{miss}, v{start}"
        ),
    );
    running(out, miss, scratch);
    out.line(&format!("v_add_f32 v{start}, v{start}, v{miss}"));
    out.line("s_branch .Lround");
    out.label(".Lstep");
    out.line(&format!("v_mov_b32 v{start}, v{miss}"));
    out.line("s_branch .Lround");
    out.label(".Lsettled");
}

/// The scale of the row whose squares lie at byte `s45` of the local memory, into word `s44` of [`SCALES`]:
/// `1 / sqrt(energy / width + 1e-5)`. A one in the fault word at `s[word]` where the energy is no number.
fn scale_of(out: &mut Source, width: u32, word: u32) {
    const VALUES: u32 = 80;
    let count = width / WAVE_LANES;
    ops(
        out,
        &format!(
            "v_and_b32 v3, 31, v0
v_mul_u32_u24 v3, {}, v3
v_add_nc_u32 v3, s45, v3",
            count * 4
        ),
    );
    for quad in 0..count / 4 {
        let v = VALUES + 4 * quad;
        out.line(&format!(
            "ds_load_b128 v[{v}:{}], v3 offset:{}",
            v + 3,
            16 * quad
        ));
    }
    out.line("s_wait_dscnt 0x0");
    strict_sum(out, (VALUES, count), [4, 5, 6, 7]);
    out.line("v_readlane_b32 s47, v4, 31");
    out.line("v_mov_b32 v4, s47");
    fault(out, 4, 6, word);
    out.line(&format!("v_mov_b32 v5, {:#x}", (width as f32).to_bits()));
    divide_f32(out, 6, 4, 5, [7, 8, 9, 10, 11]);
    out.line("v_add_f32 v6, 0x3727c5ac, v6");
    sqrt_f32(out, 7, 6, 8);
    out.line("v_mov_b32 v6, 1.0");
    divide_f32(out, 5, 6, 7, [8, 9, 10, 11, 12]);
    ops(
        out,
        &format!(
            "s_mov_b32 exec_lo, 1
v_mov_b32 v3, s44
v_lshlrev_b32 v3, 2, v3
ds_store_b32 v3, v5 offset:{SCALES}
s_mov_b32 exec_lo, -1"
        ),
    );
}

/// Four columns a lane at `v[to]`: a coefficient of each of three rows, `s[first]` on, times its columns, added in order.
fn weighed(out: &mut Source, to: u32, first: u32, rows: u32, term: u32) {
    for row in 0..3 {
        let into = if row == 0 { to } else { term };
        for c in 0..4 {
            out.line(&format!(
                "v_mul_f32 v{}, s{}, v{}",
                into + c,
                first + row,
                rows + 4 * row + c
            ));
        }
        for c in (0..4).filter(|_| row > 0) {
            out.line(&format!("v_add_f32 v{0}, v{0}, v{1}", to + c, term + c));
        }
    }
}

/// `x · scale · gain` of four columns a lane, to byte `v2` of the row at `s[plane]`.
fn scaled(out: &mut Source, row: u32, scale: u32, gain: u32, plane: u32) {
    for c in 0..4 {
        out.line(&format!("v_mul_f32 v{0}, v{0}, v{scale}", row + c));
    }
    for c in 0..4 {
        out.line(&format!("v_mul_f32 v{0}, v{0}, v{1}", row + c, gain + c));
    }
    out.line(&format!(
        "global_store_dwordx4 v2, v[{row}:{}], s[{plane}:{}]",
        row + 3,
        plane + 1
    ));
}

/// **The visit of the residual streams of one row**, with the arguments and the bits of `nano_rows::visit`. One
/// workgroup, 24 waves with four columns a lane. Mix, update and reads need a column's own values only. A wave a read
/// then sums the squares of all columns in their order ([`strict_sum`]), and every wave scales its own columns.
pub fn visit() -> String {
    let mut out = Source::new(
        "nano_lone_visit_gfx1201_v1.s",
        "The update of Nano's three residual streams and one or two normalized reads of one row, in one workgroup.",
    );
    const STREAMS: u32 = 16;
    const UPDATE: u32 = 28;
    const SECOND: u32 = 32;
    const GAINS: [u32; 2] = [36, 40];
    const NEW: u32 = 48;
    const TERM: u32 = 60;
    const READS: [u32; 2] = [64, 68];
    const SQUARES: u32 = 72;
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx8 s[12:19], s[0:1], 0x20
s_load_dwordx4 s[20:23], s[0:1], 0x40
v_and_b32 v0, 0x3ff, v0
v_lshrrev_b32 v1, 5, v0
v_readfirstlane_b32 s44, v1
v_lshrrev_b32 v1, 2, v0
v_mul_u32_u24 v1, 192, v1
v_and_b32 v2, 3, v0
v_lshlrev_b32 v2, 4, v2
v_add_nc_u32 v1, v1, v2
v_lshlrev_b32 v2, 4, v0
s_waitcnt lgkmcnt(0)
s_load_dwordx16 s[24:39], s[14:15], 0x0
s_load_dwordx2 s[40:41], s[14:15], 0x40",
    );
    for stream in 0..3 {
        let v = STREAMS + 4 * stream;
        out.line(&format!(
            "global_load_dwordx4 v[{v}:{}], v1, s[4:5] offset:{}",
            v + 3,
            64 * stream
        ));
    }
    let loaded = |out: &mut Source, to: u32, plane: u32| {
        out.line(&format!(
            "global_load_dwordx4 v[{to}:{}], v2, s[{plane}:{}]",
            to + 3,
            plane + 1
        ));
    };
    loaded(&mut out, UPDATE, 6);
    loaded(&mut out, GAINS[0], 16);
    out.line("s_cmp_eq_u64 s[8:9], 0");
    out.line("s_cbranch_scc1 .Lone");
    loaded(&mut out, SECOND, 8);
    out.line("s_waitcnt vmcnt(0)");
    for c in 0..4 {
        out.line(&format!(
            "v_add_f32 v{0}, v{0}, v{1}",
            UPDATE + c,
            SECOND + c
        ));
    }
    out.label(".Lone");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_cmp_eq_u32 s23, 0");
    out.line("s_cbranch_scc1 .Lmix");
    for c in 0..12 {
        out.line(&format!("v_mov_b32 v{}, v{}", NEW + c, UPDATE + c % 4));
    }
    out.line("s_branch .Lmixed");
    out.label(".Lmix");
    for stream in 0..3 {
        let new = NEW + 4 * stream;
        weighed(&mut out, new, 24 + 3 * stream, STREAMS, TERM);
        for c in 0..4 {
            out.line(&format!(
                "v_mul_f32 v{}, s{}, v{}",
                TERM + c,
                33 + stream,
                UPDATE + c
            ));
        }
        for c in 0..4 {
            out.line(&format!("v_add_f32 v{0}, v{0}, v{1}", new + c, TERM + c));
        }
    }
    out.label(".Lmixed");
    for stream in 0..3 {
        let v = NEW + 4 * stream;
        out.line(&format!(
            "global_store_dwordx4 v1, v[{v}:{}], s[4:5] offset:{}",
            v + 3,
            64 * stream
        ));
    }
    let squared = |out: &mut Source, read: usize| {
        weighed(out, READS[read], 36 + 3 * read as u32, NEW, TERM);
        for c in 0..4 {
            out.line(&format!(
                "v_mul_f32 v{}, v{1}, v{1}",
                SQUARES + c,
                READS[read] + c
            ));
        }
        out.line(&format!(
            "ds_store_b128 v2, v[{SQUARES}:{}] offset:{}",
            SQUARES + 3,
            read as u32 * WIDTH * 4
        ));
    };
    squared(&mut out, 0);
    out.line("s_mov_b32 s42, 1");
    out.line("s_cmp_eq_u64 s[12:13], 0");
    out.line("s_cbranch_scc1 .Lread");
    loaded(&mut out, GAINS[1], 18);
    squared(&mut out, 1);
    out.line("s_mov_b32 s42, 2");
    out.label(".Lread");
    barrier(&mut out);
    out.comment("s42 the reads, and the first wave of each sums its squares");
    out.line("s_cmp_ge_u32 s44, s42");
    out.line("s_cbranch_scc1 .Lsummed");
    out.line(&format!("s_mul_i32 s45, s44, {}", WIDTH * 4));
    scale_of(&mut out, WIDTH, 20);
    out.label(".Lsummed");
    barrier(&mut out);
    out.line("v_mov_b32 v3, 0");
    out.line(&format!("ds_load_b64 v[14:15], v3 offset:{SCALES}"));
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_wait_dscnt 0x0");
    scaled(&mut out, READS[0], 14, GAINS[0], 10);
    out.line("s_cmp_eq_u32 s42, 1");
    out.line("s_cbranch_scc1 .Ldone");
    scaled(&mut out, READS[1], 15, GAINS[1], 12);
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// **The weighted sum of one row's experts**, with the arguments and the bits of `nano_rows::combine`: one workgroup, six
/// waves with four columns a lane, summed and scaled as [`visit`] does.
pub fn combine() -> String {
    let mut out = Source::new(
        "nano_lone_combine_gfx1201_v1.s",
        "The weighted and normalized sum of the ten expert rows of one token, in one workgroup.",
    );
    const PLACES: u32 = 16;
    const WEIGHTS: u32 = 28;
    const GAIN: u32 = 40;
    const ROWS: u32 = 104;
    const SUM: u32 = 48;
    const SQUARES: u32 = 52;
    ops(
        &mut out,
        &format!(
            "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
v_and_b32 v0, 0x3ff, v0
v_lshrrev_b32 v1, 5, v0
v_readfirstlane_b32 s44, v1
v_lshlrev_b32 v2, 4, v0
v_mov_b32 v1, 0
s_waitcnt lgkmcnt(0)
global_load_dwordx4 v[{}:{}], v1, s[6:7]
global_load_dwordx4 v[{}:{}], v1, s[6:7] offset:16
global_load_dwordx2 v[{}:{}], v1, s[6:7] offset:32
global_load_dwordx4 v[{}:{}], v1, s[8:9]
global_load_dwordx4 v[{}:{}], v1, s[8:9] offset:16
global_load_dwordx2 v[{}:{}], v1, s[8:9] offset:32
global_load_dwordx4 v[{GAIN}:{}], v2, s[12:13]
s_waitcnt vmcnt(0)",
            PLACES,
            PLACES + 3,
            PLACES + 4,
            PLACES + 7,
            PLACES + 8,
            PLACES + 9,
            WEIGHTS,
            WEIGHTS + 3,
            WEIGHTS + 4,
            WEIGHTS + 7,
            WEIGHTS + 8,
            WEIGHTS + 9,
            GAIN + 3
        ),
    );
    for pick in 0..PICKS {
        let (place, v) = (PLACES + pick, ROWS + 4 * pick);
        ops(
            &mut out,
            &format!(
                "v_mul_u32_u24 v{place}, {}, v{place}
v_add_nc_u32 v{place}, v{place}, v2
global_load_dwordx4 v[{v}:{}], v{place}, s[4:5]",
                LATENT * 4,
                v + 3
            ),
        );
    }
    out.line("s_waitcnt vmcnt(0)");
    for c in 0..4 {
        out.line(&format!("v_mov_b32 v{}, 0", SUM + c));
    }
    for pick in 0..PICKS {
        let v = ROWS + 4 * pick;
        for c in v..v + 4 {
            out.line(&format!("v_mul_f32 v{c}, v{c}, v{}", WEIGHTS + pick));
        }
        for c in 0..4 {
            out.line(&format!("v_add_f32 v{0}, v{0}, v{1}", SUM + c, v + c));
        }
    }
    for c in 0..4 {
        out.line(&format!("v_mul_f32 v{}, v{1}, v{1}", SQUARES + c, SUM + c));
    }
    out.line(&format!("ds_store_b128 v2, v[{SQUARES}:{}]", SQUARES + 3));
    barrier(&mut out);
    out.line("s_cmp_eq_u32 s44, 0");
    out.line("s_cbranch_scc0 .Lsummed");
    out.line("s_mov_b32 s45, 0");
    scale_of(&mut out, LATENT, 14);
    out.label(".Lsummed");
    barrier(&mut out);
    out.line("v_mov_b32 v3, 0");
    out.line(&format!("ds_load_b32 v14, v3 offset:{SCALES}"));
    out.line("s_wait_dscnt 0x0");
    scaled(&mut out, SUM, 14, GAIN, 10);
    out.line("s_endpgm");
    out.finish()
}
