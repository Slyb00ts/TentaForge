// =============================================================================
// File: nano_step.rs
// Description: What a NemoChonk Nano decode pass computes on the card between its products, a row for each seat: the choice and the grouping of the rows' experts, the exponents of the decays, the convolution and the delta rule of a seat's next token, the cache row of its position, the visit of the residual streams, the sum of the experts, the positions a short seat attends to, and the embedding of a token.
// Example: kernel-forge nano-step-route backends/amd/asm/nano_step_route_gfx1201_v1.s
// =============================================================================

//! **A row is a seat.** A pass takes one token of each of up to [`NANO_STEP_ROWS`] seats. Where a program reads or writes
//! what a seat keeps, it finds the place in the pass's entries, [`NANO_ENTRY`] bytes a row: the address of the seat's
//! recurrent record, that of its list of cache blocks, and where the codes and the index row of the new position go. So a
//! packet does not depend on the seats it is run for. No program reads another row, and none works otherwise for more of
//! them: a row has the bits it has alone.
//!
//! **The bits are the host's.** The route is `tenta_schedule::nemochonk::expert_route`, the exponents are
//! `Decays::exponents` and the cache row is `IndexNorm::stored_row` of the engine, step for step. The convolution and the
//! delta rule are those of a prompt block of one row ([`super::nano_recurrent`]).
//!
//! A value that is no number leaves a one in the row's fault word. The packets behind it still run to their end, over
//! lists that name stored matrices.

use super::graph_transcend::{SOFTPLUS_IN, SOFTPLUS_OUT, TranscendConstants, divide_f64, softplus};
use super::nano_int8::{CodedColumns, WIDE_STEP_BYTES};
use super::nano_product::ops;
use super::nano_recurrent::over_lanes;
use super::nano_rows::{exp2_constants, powered, split_exponent, sqrt_f32};
use super::nano_sparse::lanes;
use super::sampling::divide_f32;
use crate::asm::Source;

/// Lanes of a wave, the scores of a row, and the experts it runs.
const WAVE_LANES: u32 = 32;
const SCORES: u32 = 512;
const PICKS: u32 = 10;
/// Columns of a residual row.
const WIDTH: u32 = 3072;
/// The most rows of a pass, and the bytes of a row's entry.
pub const NANO_STEP_ROWS: usize = 128;
pub const NANO_ENTRY: usize = 32;
/// Where an entry has the addresses of the seat's record and of its list of blocks, and those of the new position.
const ENTRY_RECORD: usize = 0;
const ENTRY_BLOCKS: usize = 8;
const ENTRY_PLACES: usize = 16;
/// Bytes of an expert's entry in the table of its layer: on each card the address of its up and of its down projection,
/// or zeros on the card that does not have it.
pub const NANO_EXPERT_ENTRY: usize = 32;
/// Bytes from one matrix of a product's list to the next, and from the ups of a list to the downs.
pub const NANO_LISTED_MATRIX: usize = 16;

fn pair(v: u32) -> String {
    format!("v[{v}:{}]", v + 1)
}

/// Moves the scalar pair `base` on by `bytes` for every row before the one in `s[row]`, or `ttmp9`. A pair of zero stays
/// where `kept` says so.
pub(super) fn row_of(
    out: &mut Source,
    base: u32,
    row: &str,
    bytes: impl std::fmt::Display,
    kept: bool,
) {
    out.line(&format!("s_mul_i32 s46, {row}, {bytes}"));
    if kept {
        out.line(&format!("s_cmp_eq_u64 s[{base}:{}], 0", base + 1));
        out.line("s_cselect_b32 s46, 0, s46");
    }
    out.line(&format!("s_add_u32 s{base}, s{base}, s46"));
    out.line(&format!("s_addc_u32 s{0}, s{0}, 0", base + 1));
}

/// The row and the unit of a workgroup `row * units + unit`: `s[row]` and `s[unit]`, with the units and their magic number
/// in two scalars.
pub(super) fn row_and_unit(out: &mut Source, row: u32, unit: u32, units: u32, magic: u32) {
    ops(
        out,
        &format!(
            "s_mul_hi_u32 s{row}, ttmp9, s{magic}
s_cmp_eq_u32 s{units}, 1
s_cselect_b32 s{row}, ttmp9, s{row}
s_mul_i32 s{unit}, s{row}, s{units}
s_sub_u32 s{unit}, ttmp9, s{unit}"
        ),
    );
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

/// **The ten experts of a row.** Arguments: `0x00` 512 scores a row, `0x08` their corrections, `0x10` the layer's table of
/// [`NANO_EXPERT_ENTRY`] bytes an expert or zero, `0x18` and `0x20` the first and the second card's list of matrices (ten
/// ups, ten downs, [`NANO_LISTED_MATRIX`] bytes each, of which this writes the address, zero for a gate whose expert the
/// other card has) or zero, `0x28` ten weights a row, `0x30` the fault words, `0x38` the table of 32 powers, `0x40` the
/// scale of a weight, `0x48` the numbers of the ten experts a row. A wave is a row, and a lane has the scores 32 apart.
/// Only a pass of one row names the lists.
pub fn route() -> String {
    let mut out = Source::new(
        "nano_step_route_gfx1201_v1.s",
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
s_load_dwordx4 s[20:23], s[0:1], 0x40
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
    for (base, bytes) in [(4, SCORES * 4), (14, PICKS * 4), (16, 4), (22, PICKS * 4)] {
        row_of(&mut out, base, "ttmp9", bytes, false);
    }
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
global_store_dword v1, v{PICKED}, s[22:23]
s_cmp_eq_u64 s[8:9], 0
s_cbranch_scc1 .Ldone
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

/// **The exponents of the decays**, `decay · softplus(alpha · x + bias)`. Arguments: `0x00` the rows, `0x08` the weights of
/// the card's heads, 3,072 each, `0x10` their biases, `0x18` their decays, `0x20` the exponents, `0x28` the fours of heads
/// and their magic number, `0x30` the bytes from one row's exponents to the next. Workgroup `row * fours + four` is one
/// wave. A dot is eight binary64 chains, eight columns apart, added up in order.
pub fn rates() -> String {
    let mut out = Source::new(
        "nano_step_rates_gfx1201_v1.s",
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
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
s_load_dword s18, s[0:1], 0x30
v_and_b32 v0, 31, v0
s_waitcnt lgkmcnt(0)",
    );
    row_and_unit(&mut out, 16, 17, 14, 15);
    row_of(&mut out, 4, "s16", WIDTH * 4, false);
    ops(
        &mut out,
        &format!(
            "s_mul_i32 s18, s16, s18
s_lshl_b32 s14, s17, 2
v_lshrrev_b32 v1, 3, v0
v_or_b32 v1, s14, v1
v_lshlrev_b32 v3, 2, v1
v_and_b32 v0, 7, v0
v_lshlrev_b32 v0, 2, v0
v_mul_u32_u24 v1, {}, v1
v_add_nc_u32 v1, v1, v0
v_mov_b32 v{SUM}, 0
v_mov_b32 v{}, 0
global_load_dword v{BIAS}, v3, s[8:9]
global_load_dword v{DECAY}, v3, s[10:11]
v_add_nc_u32 v3, s18, v3",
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
        out.line(&format!("s_wait_loadcnt {}", 2 * TURN));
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

/// **The cache row of a position.** Arguments: `0x00` a key and `0x08` a value of 256 a row, `0x10` the index row of 128,
/// `0x18` and `0x20` the gain and the bias of its norm, `0x28` the entries, `0x30` how far behind the place of the entry the
/// layer's key and its value go, `0x38` the same of its index row, `0x40` the fault words. A wave is a row. The norm is
/// computed in binary64, its two sums in column order.
pub fn store() -> String {
    let mut out = Source::new(
        "nano_step_store_gfx1201_v1.s",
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
    for (base, bytes) in [
        (4, 1024),
        (6, 1024),
        (8, INDEX * 4),
        (20, 4),
        (14, NANO_ENTRY as u32),
    ] {
        row_of(&mut out, base, "ttmp9", bytes, false);
    }
    out.line(&format!(
        "s_load_dwordx4 s[24:27], s[14:15], {ENTRY_PLACES:#x}"
    ));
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
s_waitcnt lgkmcnt(0)
s_add_u32 s28, s24, s16
s_addc_u32 s29, s25, 0
s_add_u32 s30, s24, s17
s_addc_u32 s31, s25, 0
s_add_u32 s32, s26, s18
s_addc_u32 s33, s27, 0
global_store_dwordx2 v1, v[20:21], s[28:29]
global_store_dwordx2 v1, v[22:23], s[30:31]
global_store_dword v2, v24, s[32:33]
s_endpgm",
    );
    out.finish()
}

/// Rounds that move every start by all the misses before it, before each start becomes the end it has to meet.
const LEAPS: u32 = 8;
/// Local memory of a visit, its two reads, and of a reduction, the sum.
pub const NANO_STEP_VISIT_SEGMENT: usize = 2 * WIDTH as usize * 4;
pub const NANO_STEP_COMBINE_SEGMENT: usize = LATENT as usize * 4;
/// Those of [`lone_visit`] and of [`lone_combine`], which tell all waves a row's scale behind its values, and the threads of
/// a row: four columns a lane.
pub const NANO_LONE_VISIT_SEGMENT: usize = NANO_STEP_VISIT_SEGMENT + 16;
pub const NANO_LONE_COMBINE_SEGMENT: usize = NANO_STEP_COMBINE_SEGMENT + 16;
pub const NANO_LONE_VISIT_THREADS: usize = WIDTH as usize / 4;
pub const NANO_LONE_COMBINE_THREADS: usize = LATENT as usize / 4;
/// Words of an expert's row.
const LATENT: u32 = 768;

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

/// The scale of the row whose values lie at byte `s45` of the local memory, `1 / sqrt(energy / width + 1e-5)`, as
/// `v5` of every lane. A one in the fault word at `s[word]` where the energy is no number.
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
    for v in VALUES..VALUES + count {
        out.line(&format!("v_mul_f32 v{v}, v{v}, v{v}"));
    }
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
}

/// The scale of [`scale_of`] to the waves of the workgroup, into word `s44` behind the values.
fn scale_told(out: &mut Source, behind: u32) {
    ops(
        out,
        &format!(
            "s_mov_b32 exec_lo, 1
v_mov_b32 v3, s44
v_lshlrev_b32 v3, 2, v3
ds_store_b32 v3, v5 offset:{behind}
s_mov_b32 exec_lo, -1"
        ),
    );
}

fn barrier(out: &mut Source) {
    ops(
        out,
        "s_wait_dscnt 0x0\ns_barrier_signal -1\ns_barrier_wait 0xffff",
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

/// `x · scale · gain` of four columns a lane, to byte `v2 + offset` of the row at `s[plane]`.
fn scaled(out: &mut Source, row: u32, scale: u32, gain: u32, plane: u32, offset: u32) {
    for c in 0..4 {
        out.line(&format!("v_mul_f32 v{0}, v{0}, v{scale}", row + c));
    }
    for c in 0..4 {
        out.line(&format!("v_mul_f32 v{0}, v{0}, v{1}", row + c, gain + c));
    }
    out.line(&format!(
        "global_store_dwordx4 v2, v[{row}:{}], s[{plane}:{}] offset:{offset}",
        row + 3,
        plane + 1
    ));
}

/// Bytes of a token tile of rows so wide.
const fn tile_bytes(width: u32) -> u32 {
    width / 32 * WIDE_STEP_BYTES as u32
}

/// `s[base]`, token tiles or zero, moved on to the tile of the workgroup's row.
fn tile_of(out: &mut Source, base: u32, width: u32) {
    out.line("s_lshr_b32 s45, ttmp9, 4");
    row_of(out, base, "s45", tile_bytes(width), true);
}

/// Bytes of a turn's columns in a row, where a wave goes over it with four columns a lane.
const ROW_TURN: u32 = 4 * WAVE_LANES * 4;

/// **How one wave goes over the columns of its row**: in `turns`, of which `ahead` have their loads under way together.
/// `places` are registers that hold a place in the memory, and the bytes they move on by a turn. `s[58]` counts the rounds.
pub(super) struct Over<'a> {
    pub(super) turns: u32,
    pub(super) ahead: u32,
    pub(super) places: &'a [(u32, u32)],
    /// The loads of the memory that the issue of a turn has at least. Of the local memory it has as many or none.
    pub(super) least: u32,
}

impl Over<'_> {
    /// `issue(k, turn)` starts the loads of the turn `turn` behind the places, into the registers of `k`, and `then(k)` has
    /// them. Behind it the places are where they were.
    pub(super) fn run(
        &self,
        out: &mut Source,
        name: &str,
        issue: impl Fn(&mut Source, u32, u32),
        then: impl Fn(&mut Source, u32),
    ) {
        let rounds = self.turns / self.ahead;
        out.line("s_mov_b32 s58, 0");
        for k in 0..self.ahead {
            issue(out, k, k);
        }
        out.label(&format!(".L{name}"));
        for k in 0..self.ahead {
            // loads come back in their order: with a round behind it a turn has the loads of all others after its own
            ops(
                out,
                &format!(
                    "s_cmp_eq_u32 s58, {1}
s_cbranch_scc1 .L{name}_last{k}
s_wait_loadcnt {0}
s_wait_dscnt {0}
s_branch .L{name}_there{k}",
                    self.least * (self.ahead - 1),
                    rounds - 1,
                ),
            );
            out.label(&format!(".L{name}_last{k}"));
            out.line("s_wait_loadcnt 0");
            out.line("s_wait_dscnt 0");
            out.label(&format!(".L{name}_there{k}"));
            then(out, k);
            out.line(&format!("s_cmp_eq_u32 s58, {}", rounds - 1));
            out.line(&format!("s_cbranch_scc1 .L{name}_past{k}"));
            issue(out, k, k + self.ahead);
            out.label(&format!(".L{name}_past{k}"));
        }
        for (place, bytes) in self.places {
            let bytes = self.ahead * bytes;
            out.line(&format!("v_add_nc_u32 v{place}, {bytes}, v{place}"));
        }
        ops(
            out,
            &format!(
                "s_add_u32 s58, s58, 1
s_cmp_lt_u32 s58, {rounds}
s_cbranch_scc1 .L{name}"
            ),
        );
        for (place, bytes) in self.places {
            let bytes = self.turns * bytes;
            out.line(&format!("v_subrev_nc_u32 v{place}, {bytes}, v{place}"));
        }
    }
}

/// **The visit of the residual streams of a row**, with the arguments and the bits of `nano_rows::visit`, and a fault word
/// a row. Behind them `0x50` and `0x58` are token tiles of the first read or zero, the second ones another card's, `0x60`
/// those of the second read, `0x68` a third addend of the update or zero, and `0x70` the first read once more, on another
/// card, or zero.
///
/// **A row is one wave**, which goes over its columns twice ([`Over`]): the mix, the update and the reads, which wait in
/// local memory, and then their scales, copies and codes. Between the two it sums the squares of each read in the order of
/// the columns ([`strict_sum`]). A workgroup of many waves would be faster by itself. But beside a queue whose
/// workgroups are one wave each it does not start: they take every place that comes free before there is room for all of
/// its waves together.
pub fn visit() -> String {
    let mut out = Source::new(
        "nano_step_visit_gfx1201_v1.s",
        "The update of Nano's three residual streams and one or two normalized reads of one row, in one wave.",
    );
    /// A turn's loads: three streams, the update, and two more addends.
    const LOADS: u32 = 16;
    const PLACE: u32 = 24;
    const UPDATE: u32 = 12;
    const SECOND: u32 = 16;
    const THIRD: u32 = 20;
    const AHEAD: u32 = 4;
    const NEW: u32 = LOADS + PLACE * AHEAD;
    const TERM: u32 = NEW + 12;
    const READ: u32 = TERM + 4;
    /// The second pass: the gains of the two reads, in the places of the loads, and the reads.
    const GAINS: u32 = 8;
    const SCALE: u32 = 14;
    const VALUES: u32 = LOADS + GAINS * AHEAD;
    /// The places of a lane's codes in the tiles of the first read and of the second.
    const CODED: u32 = 128;
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx8 s[12:19], s[0:1], 0x20
s_load_dwordx4 s[20:23], s[0:1], 0x40
s_load_dwordx4 s[48:51], s[0:1], 0x50
s_load_dwordx4 s[52:55], s[0:1], 0x60
s_load_dwordx2 s[56:57], s[0:1], 0x70
v_and_b32 v0, 31, v0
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
    row_of(&mut out, 4, "ttmp9", 3 * WIDTH * 4, false);
    row_of(&mut out, 20, "ttmp9", 4, false);
    for (base, kept) in [
        (6, false),
        (8, true),
        (10, false),
        (12, true),
        (54, true),
        (56, true),
    ] {
        row_of(&mut out, base, "ttmp9", WIDTH * 4, kept);
    }
    out.line("s_waitcnt lgkmcnt(0)");
    let skipped = |out: &mut Source, pair: u32, label: &str| {
        out.line(&format!("s_cmp_eq_u64 s[{pair}:{}], 0", pair + 1));
        out.line(&format!("s_cbranch_scc1 .L{label}"));
    };
    let issue = |out: &mut Source, k: u32, turn: u32| {
        let to = LOADS + PLACE * k;
        for stream in 0..3 {
            let v = to + 4 * stream;
            out.line(&format!(
                "global_load_dwordx4 v[{v}:{}], v1, s[4:5] offset:{}",
                v + 3,
                3 * ROW_TURN * turn + 64 * stream
            ));
        }
        for (place, plane) in [(UPDATE, 6), (SECOND, 8), (THIRD, 54)] {
            let past = format!("unasked{plane}_{turn}");
            if plane != 6 {
                skipped(out, plane, &past);
            }
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v2, s[{plane}:{}] offset:{}",
                to + place,
                to + place + 3,
                plane + 1,
                ROW_TURN * turn
            ));
            if plane != 6 {
                out.label(&format!(".L{past}"));
            }
        }
    };
    let mixed = |out: &mut Source, k: u32| {
        let at = LOADS + PLACE * k;
        for (place, plane) in [(SECOND, 8), (THIRD, 54)] {
            let past = format!("alone{plane}_{k}");
            skipped(out, plane, &past);
            for c in 0..4 {
                out.line(&format!(
                    "v_add_f32 v{0}, v{0}, v{1}",
                    at + UPDATE + c,
                    at + place + c
                ));
            }
            out.label(&format!(".L{past}"));
        }
        out.line("s_cmp_eq_u32 s23, 0");
        out.line(&format!("s_cbranch_scc1 .Lmix{k}"));
        for c in 0..12 {
            out.line(&format!("v_mov_b32 v{}, v{}", NEW + c, at + UPDATE + c % 4));
        }
        out.line(&format!("s_branch .Lmixed{k}"));
        out.label(&format!(".Lmix{k}"));
        for stream in 0..3 {
            let new = NEW + 4 * stream;
            weighed(out, new, 24 + 3 * stream, at, TERM);
            for c in 0..4 {
                out.line(&format!(
                    "v_mul_f32 v{}, s{}, v{}",
                    TERM + c,
                    33 + stream,
                    at + UPDATE + c
                ));
            }
            for c in 0..4 {
                out.line(&format!("v_add_f32 v{0}, v{0}, v{1}", new + c, TERM + c));
            }
        }
        out.label(&format!(".Lmixed{k}"));
        for stream in 0..3 {
            let v = NEW + 4 * stream;
            out.line(&format!(
                "global_store_dwordx4 v1, v[{v}:{}], s[4:5] offset:{}",
                v + 3,
                3 * ROW_TURN * k + 64 * stream
            ));
        }
        for read in 0..2 {
            if read == 1 {
                skipped(out, 12, &format!("read{k}"));
            }
            weighed(out, READ, 36 + 3 * read, NEW, TERM);
            out.line(&format!(
                "ds_store_b128 v2, v[{READ}:{}] offset:{}",
                READ + 3,
                read * WIDTH * 4 + ROW_TURN * k
            ));
        }
        out.label(&format!(".Lread{k}"));
    };
    let over = |least: u32| Over {
        turns: WIDTH / (4 * WAVE_LANES),
        ahead: AHEAD,
        places: &[(1, 3 * ROW_TURN), (2, ROW_TURN)],
        least,
    };
    over(4).run(&mut out, "mixing", issue, mixed);
    out.comment("v14 and v15 the scales of the reads");
    out.line("s_mov_b32 s45, 0");
    out.label(".Lscale");
    out.line(&format!("v_mov_b32 v{SCALE}, v{}", SCALE + 1));
    scale_of(&mut out, WIDTH, 20);
    out.line(&format!("v_mov_b32 v{}, v5", SCALE + 1));
    skipped(&mut out, 12, "alone");
    ops(
        &mut out,
        &format!(
            "s_cmp_lg_u32 s45, 0
s_cbranch_scc1 .Lsummed
s_mov_b32 s45, {}
s_branch .Lscale",
            WIDTH * 4
        ),
    );
    out.label(".Lalone");
    out.line(&format!("v_mov_b32 v{SCALE}, v{}", SCALE + 1));
    out.label(".Lsummed");
    let coded = |read: u32, values: u32| CodedColumns {
        values,
        count: 4,
        scratch: CODED + 16 * read,
        scalars: [46, 47],
    };
    out.line("v_lshlrev_b32 v3, 2, v0");
    for read in 0..2 {
        coded(read, VALUES).placed(&mut out, 3, "ttmp9");
    }
    for tiles in [48, 50, 52] {
        tile_of(&mut out, tiles, WIDTH);
    }
    out.comment("s[60:61] is zero where no tile takes the codes of the first read");
    out.line("s_or_b64 s[60:61], s[48:49], s[50:51]");
    let issue = |out: &mut Source, k: u32, turn: u32| {
        for read in 0..2 {
            let past = format!("gain{read}_{turn}");
            if read == 1 {
                skipped(out, 12, &past);
            }
            let v = LOADS + GAINS * k + 4 * read;
            let own = VALUES + GAINS * k + 4 * read;
            out.line(&format!(
                "ds_load_b128 v[{own}:{}], v2 offset:{}",
                own + 3,
                read * WIDTH * 4 + ROW_TURN * turn
            ));
            out.line(&format!(
                "global_load_dwordx4 v[{v}:{}], v2, s[{}:{}] offset:{}",
                v + 3,
                16 + 2 * read,
                17 + 2 * read,
                ROW_TURN * turn
            ));
            if read == 1 {
                out.label(&format!(".L{past}"));
            }
        }
    };
    let left = |out: &mut Source, k: u32| {
        for read in 0..2 {
            let own = VALUES + GAINS * k + 4 * read;
            let (row, tiles): (u32, &[u32]) = if read == 0 {
                (10, &[48, 50])
            } else {
                skipped(out, 12, &format!("left{k}"));
                (12, &[52])
            };
            let gain = LOADS + GAINS * k + 4 * read;
            scaled(out, own, SCALE + read, gain, row, ROW_TURN * k);
            if read == 0 {
                skipped(out, 56, &format!("here{k}"));
                out.line(&format!(
                    "global_store_dwordx4 v2, v[{own}:{}], s[56:57] offset:{}",
                    own + 3,
                    ROW_TURN * k
                ));
                out.label(&format!(".Lhere{k}"));
            }
            let codes = coded(read, own);
            skipped(
                out,
                if read == 0 { 60 } else { 52 },
                &format!("plain{read}_{k}"),
            );
            codes.code(out);
            for &tiles in tiles {
                if read == 0 {
                    skipped(out, tiles, &format!("past{tiles}_{k}"));
                }
                codes.stored(out, tiles);
                if read == 0 {
                    out.label(&format!(".Lpast{tiles}_{k}"));
                }
            }
            codes.moved(out, 4);
            out.label(&format!(".Lplain{read}_{k}"));
        }
        out.label(&format!(".Lleft{k}"));
    };
    over(1).run(&mut out, "leaving", issue, left);
    out.line("s_endpgm");
    out.finish()
}

/// **The weighted sum of a row's experts**, with the arguments and the bits of `nano_rows::combine`, and a fault word a row.
/// Behind them `0x38` is the token tiles of the sums or zero.
/// A row is one wave, as in [`visit`]: the sums, which wait in local memory, and then their scale, gain and codes.
pub fn combine() -> String {
    let mut out = Source::new(
        "nano_step_combine_gfx1201_v1.s",
        "The weighted and normalized sum of the ten expert rows of one token, in one wave.",
    );
    const PLACES: u32 = 16;
    const WEIGHTS: u32 = 28;
    const SUM: u32 = 48;
    const SCALE: u32 = 14;
    /// The gains and the sums of the second pass.
    const GAINS: u32 = 52;
    /// The expert rows of the first.
    const ROWS: u32 = 104;
    const AHEAD: u32 = 2;
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
s_load_dwordx2 s[48:49], s[0:1], 0x38
v_and_b32 v0, 31, v0
v_lshlrev_b32 v2, 4, v0
v_mov_b32 v1, 0
s_waitcnt lgkmcnt(0)",
    );
    for (base, bytes) in [(6, PICKS * 4), (8, PICKS * 4), (10, LATENT * 4), (14, 4)] {
        row_of(&mut out, base, "ttmp9", bytes, false);
    }
    for (to, base) in [(PLACES, 6), (WEIGHTS, 8)] {
        for (at, words) in [(0, 4), (4, 4), (8, 2)] {
            out.line(&format!(
                "global_load_dwordx{words} v[{}:{}], v1, s[{base}:{}] offset:{}",
                to + at,
                to + at + words - 1,
                base + 1,
                4 * at
            ));
        }
    }
    out.line("s_waitcnt vmcnt(0)");
    for place in PLACES..PLACES + PICKS {
        ops(
            &mut out,
            &format!(
                "v_mul_u32_u24 v{place}, {}, v{place}
v_add_nc_u32 v{place}, v{place}, v2",
                LATENT * 4
            ),
        );
    }
    let mut places: Vec<_> = (PLACES..PLACES + PICKS).map(|v| (v, ROW_TURN)).collect();
    places.push((2, ROW_TURN));
    let over = |least: u32| Over {
        turns: LATENT / (4 * WAVE_LANES),
        ahead: AHEAD,
        places: &places,
        least,
    };
    let row = |k: u32, pick: u32| ROWS + 4 * (PICKS * k + pick);
    let issue = |out: &mut Source, k: u32, turn: u32| {
        for pick in 0..PICKS {
            let v = row(k, pick);
            out.line(&format!(
                "global_load_dwordx4 v[{v}:{}], v{}, s[4:5] offset:{}",
                v + 3,
                PLACES + pick,
                ROW_TURN * turn
            ));
        }
    };
    let summed = |out: &mut Source, k: u32| {
        for c in 0..4 {
            out.line(&format!("v_mov_b32 v{}, 0", SUM + c));
        }
        for pick in 0..PICKS {
            let v = row(k, pick);
            for c in v..v + 4 {
                out.line(&format!("v_mul_f32 v{c}, v{c}, v{}", WEIGHTS + pick));
            }
            for c in 0..4 {
                out.line(&format!("v_add_f32 v{0}, v{0}, v{1}", SUM + c, v + c));
            }
        }
        out.line(&format!(
            "ds_store_b128 v2, v[{SUM}:{}] offset:{}",
            SUM + 3,
            ROW_TURN * k
        ));
    };
    over(PICKS).run(&mut out, "summing", issue, summed);
    out.line("s_mov_b32 s45, 0");
    scale_of(&mut out, LATENT, 14);
    out.line(&format!("v_mov_b32 v{SCALE}, v5"));
    let coded = |values: u32| CodedColumns {
        values,
        count: 4,
        scratch: 80,
        scalars: [46, 47],
    };
    out.line("v_lshlrev_b32 v3, 2, v0");
    coded(SUM).placed(&mut out, 3, "ttmp9");
    tile_of(&mut out, 48, LATENT);
    let issue = |out: &mut Source, k: u32, turn: u32| {
        let gain = GAINS + 8 * k;
        ops(
            out,
            &format!(
                "global_load_dwordx4 v[{gain}:{}], v2, s[12:13] offset:{at}
ds_load_b128 v[{}:{}], v2 offset:{at}",
                gain + 3,
                gain + 4,
                gain + 7,
                at = ROW_TURN * turn
            ),
        );
    };
    let left = |out: &mut Source, k: u32| {
        let gain = GAINS + 8 * k;
        let codes = coded(gain + 4);
        scaled(out, gain + 4, SCALE, gain, 10, ROW_TURN * k);
        out.line("s_cmp_eq_u64 s[48:49], 0");
        out.line(&format!("s_cbranch_scc1 .Lplain{k}"));
        codes.code(out);
        codes.stored(out, 48);
        codes.moved(out, 4);
        out.label(&format!(".Lplain{k}"));
    };
    over(1).run(&mut out, "leaving", issue, left);
    out.line("s_endpgm");
    out.finish()
}

/// **[`visit`] with 24 waves a row**, four columns a lane, with its arguments and its bits: the one of a step of few rows,
/// which leave the card room for such a workgroup. A wave a read sums the squares of all columns, and every wave scales and
/// codes its own.
pub fn lone_visit() -> String {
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
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx8 s[12:19], s[0:1], 0x20
s_load_dwordx4 s[20:23], s[0:1], 0x40
s_load_dwordx4 s[48:51], s[0:1], 0x50
s_load_dwordx4 s[52:55], s[0:1], 0x60
s_load_dwordx2 s[56:57], s[0:1], 0x70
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
    row_of(&mut out, 4, "ttmp9", 3 * WIDTH * 4, false);
    row_of(&mut out, 20, "ttmp9", 4, false);
    for (base, kept) in [
        (6, false),
        (8, true),
        (10, false),
        (12, true),
        (54, true),
        (56, true),
    ] {
        row_of(&mut out, base, "ttmp9", WIDTH * 4, kept);
    }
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
    for (addend, past) in [(8, ".Lone"), (54, ".Ltwo")] {
        out.line(&format!("s_cmp_eq_u64 s[{addend}:{}], 0", addend + 1));
        out.line(&format!("s_cbranch_scc1 {past}"));
        loaded(&mut out, SECOND, addend);
        out.line("s_waitcnt vmcnt(0)");
        for c in 0..4 {
            out.line(&format!(
                "v_add_f32 v{0}, v{0}, v{1}",
                UPDATE + c,
                SECOND + c
            ));
        }
        out.label(past);
    }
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
    let told = |out: &mut Source, read: usize| {
        weighed(out, READS[read], 36 + 3 * read as u32, NEW, TERM);
        out.line(&format!(
            "ds_store_b128 v2, v[{}:{}] offset:{}",
            READS[read],
            READS[read] + 3,
            read as u32 * WIDTH * 4
        ));
    };
    told(&mut out, 0);
    out.line("s_mov_b32 s42, 1");
    out.line("s_cmp_eq_u64 s[12:13], 0");
    out.line("s_cbranch_scc1 .Lread");
    loaded(&mut out, GAINS[1], 18);
    told(&mut out, 1);
    out.line("s_mov_b32 s42, 2");
    out.label(".Lread");
    barrier(&mut out);
    out.comment("s42 the reads, and the first wave of each sums its squares");
    out.line("s_cmp_ge_u32 s44, s42");
    out.line("s_cbranch_scc1 .Lsummed");
    out.line(&format!("s_mul_i32 s45, s44, {}", WIDTH * 4));
    scale_of(&mut out, WIDTH, 20);
    scale_told(&mut out, 2 * WIDTH * 4);
    out.label(".Lsummed");
    barrier(&mut out);
    out.line("v_mov_b32 v3, 0");
    out.line(&format!(
        "ds_load_b64 v[14:15], v3 offset:{}",
        2 * WIDTH * 4
    ));
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_wait_dscnt 0x0");
    let coded = |read: usize| CodedColumns {
        values: READS[read],
        count: 4,
        scratch: 80,
        scalars: [46, 47],
    };
    scaled(&mut out, READS[0], 14, GAINS[0], 10, 0);
    out.line("s_cmp_eq_u64 s[56:57], 0");
    out.line("s_cbranch_scc1 .Lhere");
    out.line(&format!(
        "global_store_dwordx4 v2, v[{}:{}], s[56:57]",
        READS[0],
        READS[0] + 3
    ));
    out.label(".Lhere");
    out.comment("the codes of the first read, for this card and for another one");
    out.line("s_or_b64 s[54:55], s[48:49], s[50:51]");
    out.line("s_or_b64 s[54:55], s[54:55], s[52:53]");
    out.line("s_cmp_eq_u64 s[54:55], 0");
    out.line("s_cbranch_scc1 .Lrows");
    out.line("v_lshlrev_b32 v3, 2, v0");
    coded(0).placed(&mut out, 3, "ttmp9");
    for tiles in [48, 50, 52] {
        tile_of(&mut out, tiles, WIDTH);
    }
    coded(0).code(&mut out);
    for tiles in [48, 50] {
        out.line(&format!("s_cmp_eq_u64 s[{tiles}:{}], 0", tiles + 1));
        out.line(&format!("s_cbranch_scc1 .Lpast{tiles}"));
        coded(0).stored(&mut out, tiles);
        out.label(&format!(".Lpast{tiles}"));
    }
    out.label(".Lrows");
    out.line("s_cmp_eq_u32 s42, 1");
    out.line("s_cbranch_scc1 .Ldone");
    scaled(&mut out, READS[1], 15, GAINS[1], 12, 0);
    out.line("s_cmp_eq_u64 s[52:53], 0");
    out.line("s_cbranch_scc1 .Ldone");
    coded(1).code(&mut out);
    coded(1).stored(&mut out, 52);
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// **[`combine`] with six waves a row**, four columns a lane, with its arguments and its bits, as [`lone_visit`] is to the
/// visit.
pub fn lone_combine() -> String {
    let mut out = Source::new(
        "nano_lone_combine_gfx1201_v1.s",
        "The weighted and normalized sum of the ten expert rows of one token, in one workgroup.",
    );
    const PLACES: u32 = 16;
    const WEIGHTS: u32 = 28;
    const GAIN: u32 = 40;
    const ROWS: u32 = 104;
    const SUM: u32 = 48;
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
s_load_dwordx2 s[48:49], s[0:1], 0x38
v_and_b32 v0, 0x3ff, v0
v_lshrrev_b32 v1, 5, v0
v_readfirstlane_b32 s44, v1
v_lshlrev_b32 v2, 4, v0
v_mov_b32 v1, 0
s_waitcnt lgkmcnt(0)",
    );
    for (base, bytes) in [(6, PICKS * 4), (8, PICKS * 4), (10, LATENT * 4), (14, 4)] {
        row_of(&mut out, base, "ttmp9", bytes, false);
    }
    ops(
        &mut out,
        &format!(
            "global_load_dwordx4 v[{}:{}], v1, s[6:7]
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
    out.line(&format!("ds_store_b128 v2, v[{SUM}:{}]", SUM + 3));
    barrier(&mut out);
    out.line("s_cmp_eq_u32 s44, 0");
    out.line("s_cbranch_scc0 .Lsummed");
    out.line("s_mov_b32 s45, 0");
    scale_of(&mut out, LATENT, 14);
    scale_told(&mut out, LATENT * 4);
    out.label(".Lsummed");
    barrier(&mut out);
    out.line("v_mov_b32 v3, 0");
    out.line(&format!("ds_load_b32 v14, v3 offset:{}", LATENT * 4));
    out.line("s_wait_dscnt 0x0");
    scaled(&mut out, SUM, 14, GAIN, 10, 0);
    out.line("s_cmp_eq_u64 s[48:49], 0");
    out.line("s_cbranch_scc1 .Ldone");
    let coded = CodedColumns {
        values: SUM,
        count: 4,
        scratch: 80,
        scalars: [46, 47],
    };
    out.line("v_lshlrev_b32 v3, 2, v0");
    coded.placed(&mut out, 3, "ttmp9");
    tile_of(&mut out, 48, LATENT);
    coded.code(&mut out);
    coded.stored(&mut out, 48);
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// Channels of a wave of [`mix`], of which a query and a key have one each.
const CHANNELS: u32 = 128;

/// **The causal convolution of a seat's next row** with its SiLU, and the unit norm of a query or a key. Arguments: `0x00`
/// the mixed and `0x08` the projected rows, `0x10` the entries, `0x18` the taps, `0x20` the vectors of 128 channels a row
/// and their magic number, `0x28` how many of them, from the first, are normalized, `0x2c` where the layer's history begins
/// in a record. Workgroup `row * vectors + vector` is one wave. The three rows before this one are the history, which ends
/// with this one behind it.
pub fn mix() -> String {
    let mut out = Source::new(
        "nano_step_mix_gfx1201_v1.s",
        "Nano's causal convolution of one row a seat over 128 channels a wave, and the unit norm of a query or a key.",
    );
    const TAPS: u32 = 16;
    const WINDOW: u32 = 32;
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
v_and_b32 v0, 31, v0
s_waitcnt lgkmcnt(0)",
    );
    row_and_unit(&mut out, 16, 17, 12, 13);
    row_of(&mut out, 8, "s16", NANO_ENTRY, false);
    out.line(&format!(
        "s_load_dwordx2 s[20:21], s[8:9], {ENTRY_RECORD:#x}"
    ));
    out.line(&format!("s_mul_i32 s19, s12, {}", CHANNELS * 4));
    row_of(&mut out, 4, "s16", "s19", false);
    row_of(&mut out, 6, "s16", "s19", false);
    ops(
        &mut out,
        &format!(
            "s_mul_i32 s18, s17, {}
v_lshlrev_b32 v1, 4, v0
v_add_nc_u32 v1, s18, v1
v_lshlrev_b32 v2, 2, v1
global_load_dwordx4 v[{}:{}], v1, s[6:7]",
            CHANNELS * 4,
            WINDOW + 12,
            WINDOW + 15
        ),
    );
    for channel in 0..4 {
        let v = TAPS + 4 * channel;
        out.line(&format!(
            "global_load_dwordx4 v[{v}:{}], v2, s[10:11] offset:{}",
            v + 3,
            16 * channel
        ));
    }
    ops(
        &mut out,
        "s_waitcnt lgkmcnt(0)
s_add_u32 s20, s20, s15
s_addc_u32 s21, s21, 0
s_add_u32 s22, s20, s19
s_addc_u32 s23, s21, 0
s_add_u32 s24, s22, s19
s_addc_u32 s25, s23, 0",
    );
    lanes(&mut out, 40);
    for lag in 0..3 {
        let (v, base) = (WINDOW + 4 * lag, 20 + 2 * lag);
        out.line(&format!(
            "global_load_dwordx4 v[{v}:{}], v1, s[{base}:{}]",
            v + 3,
            base + 1
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    out.comment("the history moves by one row");
    for lag in 0..3 {
        let (v, base) = (WINDOW + 4 * (lag + 1), 20 + 2 * lag);
        out.line(&format!(
            "global_store_dwordx4 v1, v[{v}:{}], s[{base}:{}]",
            v + 3,
            base + 1
        ));
    }
    for c in 0..4 {
        let (tap, y) = (TAPS + 4 * c, 3 + c);
        out.line(&format!("v_mul_f32 v{y}, v{}, v{tap}", WINDOW + c));
        for lag in 1..4 {
            out.line(&format!(
                "v_fma_f32 v{y}, v{}, v{}, v{y}",
                WINDOW + 4 * lag + c,
                tap + lag
            ));
        }
    }
    for (op, from) in [
        ("v_mul_f32 v{to}, 0xbfb8aa3b, v{from}", 3),
        ("v_exp_f32 v{to}, v{from}", 7),
        ("v_add_f32 v{to}, 1.0, v{from}", 7),
        ("v_rcp_f32 v{to}, v{from}", 7),
    ] {
        for c in 0..4 {
            out.line(
                &op.replace("{to}", &(7 + c).to_string())
                    .replace("{from}", &(from + c).to_string()),
            );
        }
    }
    for c in 0..4 {
        out.line(&format!("v_mul_f32 v{0}, v{0}, v{1}", 3 + c, 7 + c));
    }
    out.line("s_cmp_ge_u32 s17, s14");
    out.line("s_cbranch_scc1 .Lplain");
    out.line("v_mul_f32 v11, v3, v3");
    for c in 1..4 {
        out.line(&format!("v_fma_f32 v11, v{0}, v{0}, v11", 3 + c));
    }
    over_lanes(&mut out, 11, 12);
    ops(
        &mut out,
        "v_add_f32 v11, 0x358637bd, v11
v_sqrt_f32 v11, v11
v_rcp_f32 v11, v11",
    );
    for c in 0..4 {
        out.line(&format!("v_mul_f32 v{0}, v11, v{0}", 3 + c));
    }
    out.label(".Lplain");
    out.line("global_store_dwordx4 v1, v[3:6], s[4:5]");
    out.line("s_endpgm");
    out.finish()
}

/// Values of one head a wave of [`delta`] steps, and the waves of a head.
const STEPPED: u32 = 4;
pub const NANO_STEP_HEAD_WAVES: usize = 16;

/// **The delta rule of a seat's next token.** Arguments: `0x00` the mixed rows, `0x08` the rates, `0x10` the entries, `0x18`
/// the answers, `0x20` the card's heads, `0x24` the waves of a row and their magic number, `0x2c` where the layer's state
/// begins in a record. Workgroup `row * waves + wave` steps four values of one head, a lane four keys of each.
pub fn delta() -> String {
    let mut out = Source::new(
        "nano_step_delta_gfx1201_v1.s",
        "Nano GDP for one token a seat: four values of one head a wave.",
    );
    const KEYS: u32 = 48;
    const QUERY: u32 = 60;
    const DOT: u32 = 20;
    // three values of four words, then the decay and three strengths
    const VALUES: u32 = 48;
    const RATES: u32 = 60;
    let state = |value: u32| 32 + 4 * value;
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
v_and_b32 v0, 31, v0
s_waitcnt lgkmcnt(0)",
    );
    row_and_unit(&mut out, 16, 17, 13, 14);
    row_of(&mut out, 8, "s16", NANO_ENTRY, false);
    out.line(&format!(
        "s_load_dwordx2 s[20:21], s[8:9], {ENTRY_RECORD:#x}"
    ));
    out.comment("bytes of a row of mixed words, of rates and of answers");
    for (base, bytes) in [(4, 2816), (6, 16), (10, 256)] {
        out.line(&format!("s_mul_i32 s22, s12, {bytes}"));
        row_of(&mut out, base, "s16", "s22", false);
    }
    ops(
        &mut out,
        "s_lshr_b32 s18, s17, 4
s_lshl_b32 s23, s17, 4
s_lshl_b32 s26, s18, 2
s_lshl_b32 s27, s12, 2",
    );
    out.comment("the values behind four bands of keys, and the rates");
    out.line("s_lshl_b32 s28, s12, 11");
    out.line("s_add_u32 s28, s28, s23");
    out.line("s_lshl_b32 s29, s12, 8");
    for i in 0..3 {
        let v = VALUES + 4 * i;
        out.line(&format!("s_load_dwordx4 s[{v}:{}], s[4:5], s28", v + 3));
        out.line("s_add_u32 s28, s28, s29");
    }
    for i in 0..4 {
        out.line(&format!("s_load_dword s{}, s[6:7], s26", RATES + i));
        out.line("s_add_u32 s26, s26, s27");
    }
    ops(
        &mut out,
        "v_lshlrev_b32 v1, 4, v0
s_lshl_b32 s22, s18, 9
v_add_nc_u32 v2, s22, v1
s_lshl_b32 s22, s12, 9",
    );
    out.line(&format!(
        "global_load_dwordx4 v[{QUERY}:{}], v2, s[4:5]",
        QUERY + 3
    ));
    for i in 0..3 {
        let v = KEYS + 4 * i;
        out.line("v_add_nc_u32 v2, s22, v2");
        out.line(&format!("global_load_dwordx4 v[{v}:{}], v2, s[4:5]", v + 3));
    }
    ops(
        &mut out,
        "s_lshl_b32 s22, s17, 11
v_add_nc_u32 v5, s22, v1
s_waitcnt lgkmcnt(0)
s_add_u32 s20, s20, s15
s_addc_u32 s21, s21, 0",
    );
    for value in 0..STEPPED {
        let v = state(value);
        out.line(&format!(
            "global_load_dwordx4 v[{v}:{}], v5, s[20:21] offset:{}",
            v + 3,
            512 * value
        ));
    }
    lanes(&mut out, 24);
    ops(
        &mut out,
        &format!(
            "v_mov_b32 v17, s{RATES}
v_mul_f32 v17, 0x3fb8aa3b, v17
v_exp_f32 v17, v17
s_waitcnt vmcnt(0)"
        ),
    );
    for v in state(0)..state(STEPPED) {
        out.line(&format!("v_mul_f32 v{v}, v17, v{v}"));
    }
    let dots = |out: &mut Source, key: u32| {
        for value in 0..STEPPED {
            out.line(&format!(
                "v_mul_f32 v{}, v{}, v{key}",
                DOT + value,
                state(value)
            ));
        }
        for i in 1..4 {
            for value in 0..STEPPED {
                out.line(&format!(
                    "v_fma_f32 v{0}, v{1}, v{2}, v{0}",
                    DOT + value,
                    state(value) + i,
                    key + i
                ));
            }
        }
        for mask in [8, 4, 2, 1] {
            for v in DOT..DOT + STEPPED {
                out.line(&format!(
                    "v_add_f32_dpp v{v}, v{v}, v{v} row_xmask:{mask} row_mask:0xf bank_mask:0xf"
                ));
            }
        }
        for v in DOT..DOT + STEPPED {
            out.line(&format!(
                "v_permlanex16_b32 v{}, v{v}, s24, s25",
                v + STEPPED
            ));
        }
        for v in DOT..DOT + STEPPED {
            out.line(&format!("v_add_f32 v{v}, v{}, v{v}", v + STEPPED));
        }
    };
    for i in 0..3 {
        let key = KEYS + 4 * i;
        dots(&mut out, key);
        for value in 0..STEPPED {
            let v = DOT + value;
            out.line(&format!(
                "v_sub_f32 v{v}, s{}, v{v}",
                VALUES + 4 * i + value
            ));
        }
        for v in DOT..DOT + STEPPED {
            out.line(&format!("v_mul_f32 v{v}, s{}, v{v}", RATES + 1 + i));
        }
        for value in 0..STEPPED {
            for j in 0..4 {
                out.line(&format!(
                    "v_fma_f32 v{0}, v{1}, v{2}, v{0}",
                    state(value) + j,
                    DOT + value,
                    key + j
                ));
            }
        }
    }
    dots(&mut out, QUERY);
    for v in DOT..DOT + STEPPED {
        out.line(&format!("v_mul_f32 v{v}, 0x3db504f3, v{v}"));
    }
    for value in 0..STEPPED {
        let v = state(value);
        out.line(&format!(
            "global_store_dwordx4 v5, v[{v}:{}], s[20:21] offset:{}",
            v + 3,
            512 * value
        ));
    }
    ops(
        &mut out,
        &format!(
            "v_mov_b32 v6, s23
s_mov_b32 exec_lo, 1
global_store_dwordx4 v6, v[{DOT}:{}], s[10:11]
s_endpgm",
            DOT + 3
        ),
    );
    out.finish()
}

/// **The gate of what the delta rule answered, and the norm behind it**, with the bits of the elementwise gate and of the
/// grouped norm that a prompt block runs. Arguments: `0x00` the answers and `0x08` their gates (rows of the card's heads,
/// 64 words each), `0x10` the gains, `0x18` the normed rows, `0x20` bytes from one of them to the next, `0x24` the card's
/// heads and `0x28` their magic number, `0x2c` the number of its first head, `0x30` the token tiles of the normed rows of
/// all heads or zero, `0x38` bytes of such a tile. Workgroup `row * heads + head` is one wave with two columns a lane.
pub fn norm() -> String {
    let mut out = Source::new(
        "nano_step_norm_gfx1201_v1.s",
        "The gate and the norm of one head of a Nano recurrent row, as FP32 words and as codes.",
    );
    const VALUES: u32 = 8;
    const GATES: u32 = 10;
    const GAINS: u32 = 12;
    const ENERGY: u32 = 14;
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx8 s[12:19], s[0:1], 0x20
v_and_b32 v0, 31, v0
s_waitcnt lgkmcnt(0)",
    );
    row_and_unit(&mut out, 20, 21, 13, 14);
    ops(
        &mut out,
        "s_lshl_b32 s22, ttmp9, 8
s_lshl_b32 s23, s21, 8
v_lshlrev_b32 v1, 3, v0
v_add_nc_u32 v2, s22, v1
v_add_nc_u32 v3, s23, v1",
    );
    for (to, place, base) in [(VALUES, 2, 4), (GATES, 2, 6), (GAINS, 3, 8)] {
        out.line(&format!(
            "global_load_dwordx2 v[{to}:{}], v{place}, s[{base}:{}]",
            to + 1,
            base + 1
        ));
    }
    out.line("s_cmp_eq_u64 s[10:11], 0");
    out.line("s_cselect_b32 s26, 0, -1");
    row_of(&mut out, 10, "s20", "s12", false);
    out.line("s_waitcnt vmcnt(0)");
    out.comment("the gate flushes numbers below the normal ones, and the norm keeps them");
    out.line("s_denorm_mode 12");
    for i in 0..2 {
        let (v, gate, t) = (VALUES + i, GATES + i, 4 + i);
        ops(
            &mut out,
            &format!(
                "v_mul_f32 v{t}, 0x3fb8aa3b, v{gate}
v_xor_b32 v{t}, 0x80000000, v{t}
v_exp_f32 v{t}, v{t}
v_add_f32 v{t}, 1.0, v{t}
v_rcp_f32 v{t}, v{t}
v_mul_f32 v{t}, v{gate}, v{t}
v_mul_f32 v{v}, v{v}, v{t}"
            ),
        );
    }
    out.line("s_denorm_mode 15");
    out.comment("each sixteen lanes sum the squares of 32 columns in their order, and then the two sums are added");
    for i in 0..2 {
        out.line(&format!("v_mul_f32 v{}, v{1}, v{1}", 4 + i, VALUES + i));
    }
    out.line(&format!("v_mov_b32 v{ENERGY}, 0"));
    for _ in 0..16 {
        out.line(&format!(
            "v_add_f32_dpp v{ENERGY}, v{ENERGY}, v4 row_ror:1 row_mask:0xf bank_mask:0xf"
        ));
        out.line(&format!("v_add_f32 v{ENERGY}, v{ENERGY}, v5"));
    }
    ops(
        &mut out,
        &format!(
            "v_readlane_b32 s24, v{ENERGY}, 15
v_readlane_b32 s25, v{ENERGY}, 31
v_mov_b32 v{ENERGY}, s24
v_add_f32 v{ENERGY}, s25, v{ENERGY}
v_mul_f32 v{ENERGY}, 0x3c800000, v{ENERGY}
v_add_f32 v{ENERGY}, 0x3727c5ac, v{ENERGY}
v_sqrt_f32 v{ENERGY}, v{ENERGY}
v_rcp_f32 v{ENERGY}, v{ENERGY}"
        ),
    );
    for i in 0..2 {
        out.line(&format!("v_mul_f32 v{0}, v{0}, v{ENERGY}", VALUES + i));
        out.line(&format!(
            "v_mul_f32 v{0}, v{0}, v{1}",
            VALUES + i,
            GAINS + i
        ));
    }
    out.line("s_cmp_eq_u32 s26, 0");
    out.line("s_cbranch_scc1 .Lstored");
    out.line(&format!(
        "global_store_dwordx2 v3, v[{VALUES}:{}], s[10:11]",
        VALUES + 1
    ));
    out.label(".Lstored");
    out.line("s_cmp_eq_u64 s[16:17], 0");
    out.line("s_cbranch_scc1 .Ldone");
    let coded = CodedColumns {
        values: VALUES,
        count: 2,
        scratch: 16,
        scalars: [24, 25],
    };
    out.line("v_lshlrev_b32 v3, 1, v0");
    coded.placed(&mut out, 3, "s20");
    out.comment("the tile of the row, and the head's two blocks in it");
    ops(
        &mut out,
        &format!(
            "s_lshr_b32 s24, s20, 4
s_mul_i32 s24, s24, s18
s_add_u32 s25, s15, s21
s_mul_i32 s25, s25, {}
s_add_u32 s24, s24, s25
s_add_u32 s16, s16, s24
s_addc_u32 s17, s17, 0",
            2 * WIDE_STEP_BYTES
        ),
    );
    coded.code(&mut out);
    coded.stored(&mut out, 16);
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// Threads of [`order`], each of which names two places of a list.
pub const NANO_STEP_ORDER_THREADS: usize = 1024;

/// **The positions of a seat in their order**, as the list of a row that attends to all it sees. Arguments: `0x00` the
/// entries, `0x08` the lists, 2,048 words a row, `0x10` the binary logarithm of the positions a block has on this card, and
/// the distance of two blocks in positions. A workgroup is a row. A seat's list of blocks has a word for every place
/// this names, and what it names behind the row's own positions nobody reads.
pub fn order() -> String {
    let mut out = Source::new(
        "nano_step_order_gfx1201_v1.s",
        "The stored positions of a short Nano seat in their order, from its list of cache blocks.",
    );
    ops(
        &mut out,
        "s_load_dwordx4 s[4:7], s[0:1], 0x0
s_load_dwordx2 s[8:9], s[0:1], 0x10
v_and_b32 v0, 0x3ff, v0
s_waitcnt lgkmcnt(0)",
    );
    row_of(&mut out, 4, "ttmp9", NANO_ENTRY, false);
    row_of(&mut out, 6, "ttmp9", 8192, false);
    ops(
        &mut out,
        &format!(
            "s_load_dwordx2 s[10:11], s[4:5], {ENTRY_BLOCKS:#x}
s_bfm_b32 s12, s8, 0
s_waitcnt lgkmcnt(0)"
        ),
    );
    for half in 0..2 {
        let place = 1 + half;
        ops(
            &mut out,
            &format!(
                "v_add_nc_u32 v{place}, {}, v0
v_lshrrev_b32 v3, s8, v{place}
v_lshlrev_b32 v3, 2, v3
global_load_dword v{}, v3, s[10:11]",
                half * NANO_STEP_ORDER_THREADS as u32,
                4 + half
            ),
        );
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_lshlrev_b32 v0, 2, v0");
    for half in 0..2 {
        ops(
            &mut out,
            &format!(
                "v_mul_lo_u32 v{block}, s9, v{block}
v_and_b32 v{place}, s12, v{place}
v_add_nc_u32 v{block}, v{block}, v{place}
global_store_dword v0, v{block}, s[6:7] offset:{}",
                half * 4 * NANO_STEP_ORDER_THREADS as u32,
                block = 4 + half,
                place = 1 + half
            ),
        );
    }
    out.line("s_endpgm");
    out.finish()
}

/// Local memory of [`gather`]: a bit for each row an expert has, where the picks and the token slots of each begin, and a
/// byte a token slot.
const MASK_WORDS: u32 = NANO_STEP_ROWS as u32 / 32;
const BEGINS: u32 = SCORES * MASK_WORDS * 4;
const FIRSTS: u32 = BEGINS + SCORES * 4;
const HELD: u32 = FIRSTS + SCORES * 4;
pub const NANO_STEP_GATHER_SEGMENT: usize = (HELD + SCORES * TILE) as usize;
/// Rows of a token tile, and of a record.
const TILE: u32 = 16;
const RECORD_ROWS: u32 = 2 * TILE;
/// Bytes of an own expert's entry: how far behind the lowest one its up and its down projection lie.
pub const NANO_OWN_EXPERT: usize = 16;

/// The sum of the lanes' words of `v` up to and with each lane.
fn counted(out: &mut Source, v: u32, scratch: u32) {
    for step in [1, 2, 4, 8] {
        out.line(&format!(
            "v_add_nc_u32_dpp v{v}, v{v}, v{v} row_shr:{step} bound_ctrl:0"
        ));
    }
    ops(
        out,
        &format!(
            "v_permlanex16_b32 v{scratch}, v{v}, -1, -1
s_mov_b32 exec_lo, 0xffff0000
v_add_nc_u32 v{v}, v{v}, v{scratch}
s_mov_b32 exec_lo, -1"
        ),
    );
}

/// Runs `body` for the items `s[33]` to `s[count]`, a lane each: `v[item]` is the item, and `m0` moves on by `step` a turn.
fn in_turns(out: &mut Source, name: &str, count: u32, item: u32, step: u32, body: &str) {
    ops(
        out,
        &format!(
            "s_cmp_ge_u32 s33, s{count}
s_cbranch_scc1 {name}_done"
        ),
    );
    out.label(name);
    ops(
        out,
        &format!(
            "v_add_nc_u32 v{item}, s33, v0
v_cmpx_gt_u32 s{count}, v{item}
{body}
s_mov_b32 exec_lo, -1
s_add_u32 m0, m0, {step}
s_add_u32 s33, s33, {WAVE_LANES}
s_cmp_lt_u32 s33, s{count}
s_cbranch_scc1 {name}"
        ),
    );
    out.label(&format!("{name}_done"));
}

/// **The rows of each expert.** An expert is read once however many rows picked it. Arguments: `0x00` the ten experts of
/// each row, `0x08` the table of the card's own experts, [`NANO_OWN_EXPERT`] bytes each, `0x10` and `0x18` the records of
/// their ups and downs, `0x20` the slots of the token tiles, `0x28` the places of the picks or zero, `0x30` the rows and
/// the first own expert, `0x38` the own experts and the records of the ups, `0x40` the token tiles, and the bytes of a tile
/// of activations, `0x48` the binary logarithm of the most rows in a record of a down, 5 or 2, and those records.
///
/// The picks of a pass lie by expert and then by row, the experts of both cards in one count: that is the place an expert's
/// down leaves a row at, and where the sum of the row finds it. The rows of an own expert fill as many tiles as hold them,
/// behind those of the own experts before it. It has a record of its up for every two of its tiles, and as many of its down
/// as its rows fill. A down's record also has the place of its first row in its token tile, and the first tile of the up's
/// record that has the row. The records behind the last one have no rows, and the slots behind the last tile name no tile.
///
/// **One wave**, which goes over the picks and the experts 32 at a time. One workgroup of sixteen took 15 us on a free card
/// and 120 to 130 beside products that filled it, since it waits until sixteen waves have room at once.
pub fn gather() -> String {
    let mut out = Source::new(
        "nano_step_gather_gfx1201_v1.s",
        "The rows of each Nano expert of a pass, as the records and the token slots of its two products.",
    );
    const OWN: &str = "s30";
    const COUNT: u32 = 8;
    const FIRST: u32 = 12;
    const BEGIN: u32 = 13;
    const RECORD: u32 = 14;
    const DOWNED: u32 = 16;
    const MASKS: u32 = 24;
    /// The picks of all rows, and the entries of all experts.
    const PICKED: u32 = 32;
    const PICK_TURNS: u32 = NANO_STEP_ROWS as u32 * PICKS / WAVE_LANES;
    const ENTRIES: u32 = PICKED + PICK_TURNS;
    const EXPERT_TURNS: u32 = SCORES / WAVE_LANES;
    const UP: u32 = ENTRIES + 4 * EXPERT_TURNS;
    const DOWN: u32 = UP + 8;
    ops(
        &mut out,
        "s_load_dwordx16 s[4:19], s[0:1], 0x0
s_load_dwordx2 s[20:21], s[0:1], 0x40
s_load_dwordx2 s[24:25], s[0:1], 0x48
v_and_b32 v0, 31, v0
v_lshlrev_b32 v2, 2, v0
v_lshlrev_b32 v3, 4, v0",
    );
    for v in 0..4 {
        out.line(&format!("v_mov_b32 v{}, 0", 4 + v));
        out.line(&format!("v_mov_b32 v{}, -1", 8 + v));
    }
    for turn in 0..EXPERT_TURNS {
        let at = turn * WAVE_LANES * 16;
        out.line(&format!("ds_store_b128 v3, v[4:7] offset:{at}"));
        out.line(&format!("ds_store_b128 v3, v[8:11] offset:{}", HELD + at));
    }
    out.line("s_waitcnt lgkmcnt(0)");
    out.line(&format!("s_mul_i32 s23, s16, {PICKS}"));
    out.line("s_lshl_b32 s31, 1, s24");
    out.comment(&format!(
        "the picks and the own experts' entries: m0 reaches v[{PICKED}:{}]",
        UP - 1
    ));
    for turn in 0..PICK_TURNS {
        out.line(&format!(
            "global_load_dword v{}, v2, s[4:5] offset:{}",
            PICKED + turn,
            turn * WAVE_LANES * 4
        ));
        out.line(&format!("s_cmp_le_u32 s23, {}", (turn + 1) * WAVE_LANES));
        out.line("s_cbranch_scc1 .Lasked");
    }
    out.label(".Lasked");
    for turn in 0..EXPERT_TURNS {
        let v = ENTRIES + 4 * turn;
        ops(
            &mut out,
            &format!(
                "v_add_nc_u32 v5, {}, v0
v_subrev_nc_u32 v5, s17, v5
v_cmpx_gt_u32 s18, v5
v_lshlrev_b32 v5, {}, v5
global_load_dwordx4 v[{v}:{}], v5, s[6:7]
s_mov_b32 exec_lo, -1",
                turn * WAVE_LANES,
                NANO_OWN_EXPERT.trailing_zeros(),
                v + 3
            ),
        );
    }
    out.line("s_waitcnt vmcnt(0)");
    out.comment("a lane is a pick: its row is a bit of its expert's");
    out.line("s_mov_b32 s33, 0");
    out.line("s_mov_b32 m0, 0");
    in_turns(
        &mut out,
        ".Lpicked",
        23,
        6,
        1,
        &format!(
            "v_movrels_b32 v4, v{PICKED}
v_mul_hi_u32 v5, 0x1999999a, v6
v_and_b32 v9, 31, v5
v_lshlrev_b32_e64 v9, v9, 1
v_lshrrev_b32 v10, 5, v5
v_lshlrev_b32 v4, 4, v4
v_lshl_add_u32 v4, v10, 2, v4
ds_or_b32 v4, v9"
        ),
    );
    out.comment(
        "a lane is an expert: how many rows it has, and for an own one its records and tiles",
    );
    out.comment("s26, s28, s27 and s29: the picks, the ups' and downs' records and the tiles of the turns before");
    for s in [26, 27, 28, 29, 33] {
        out.line(&format!("s_mov_b32 s{s}, 0"));
    }
    out.line("s_mov_b32 m0, 0");
    out.label(".Lexperts");
    ops(
        &mut out,
        &format!(
            "v_add_nc_u32 v6, s33, v0
v_lshlrev_b32 v3, 4, v6
ds_load_b128 v[{MASKS}:{}], v3
v_subrev_nc_u32 v9, s17, v6
v_cmp_gt_u32 {OWN}, s18, v9
v_mov_b32 v{COUNT}, 0
s_wait_dscnt 0x0",
            MASKS + 3
        ),
    );
    for word in 0..MASK_WORDS {
        out.line(&format!(
            "v_bcnt_u32_b32 v{COUNT}, v{}, v{COUNT}",
            MASKS + word
        ));
    }
    ops(
        &mut out,
        &format!(
            "v_cmp_ne_u32 vcc_lo, 0, v{COUNT}
s_and_b32 {OWN}, {OWN}, vcc_lo
v_mov_b32 v{BEGIN}, v{COUNT}
v_add_nc_u32 v10, {}, v{COUNT}
v_lshrrev_b32 v10, {}, v10
v_add_nc_u32 v11, {}, v{COUNT}
v_lshrrev_b32 v11, {}, v11
v_lshl_or_b32 v11, v11, 20, v10
v_add_nc_u32 v10, s31, v{COUNT}
v_add_nc_u32 v10, -1, v10
v_lshrrev_b32 v10, s24, v10
v_lshl_or_b32 v11, v10, 10, v11
v_cndmask_b32_e64 v11, 0, v11, {OWN}
v_mov_b32 v{RECORD}, v11",
            RECORD_ROWS - 1,
            RECORD_ROWS.trailing_zeros(),
            TILE - 1,
            TILE.trailing_zeros(),
        ),
    );
    counted(&mut out, BEGIN, 3);
    counted(&mut out, RECORD, 3);
    ops(
        &mut out,
        &format!(
            "v_readlane_b32 s34, v{BEGIN}, 31
v_readlane_b32 s35, v{RECORD}, 31
v_sub_nc_u32 v{BEGIN}, v{BEGIN}, v{COUNT}
v_add_nc_u32 v{BEGIN}, s26, v{BEGIN}
v_sub_nc_u32 v{RECORD}, v{RECORD}, v11
v_lshrrev_b32 v{FIRST}, 20, v{RECORD}
v_add_nc_u32 v{FIRST}, s29, v{FIRST}
v_bfe_u32 v{DOWNED}, v{RECORD}, 10, 10
v_add_nc_u32 v{DOWNED}, s27, v{DOWNED}
v_and_b32 v{RECORD}, 0x3ff, v{RECORD}
v_add_nc_u32 v{RECORD}, s28, v{RECORD}
s_add_u32 s26, s26, s34
s_lshr_b32 s34, s35, 20
s_add_u32 s29, s29, s34
s_bfe_u32 s34, s35, 0xa000a
s_add_u32 s27, s27, s34
s_and_b32 s35, s35, 0x3ff
s_add_u32 s28, s28, s35
v_lshlrev_b32 v2, 2, v6
v_lshlrev_b32 v3, {}, v{FIRST}
v_cndmask_b32_e64 v3, -1, v3, {OWN}
ds_store_b32 v2, v{BEGIN} offset:{BEGINS}
ds_store_b32 v2, v3 offset:{FIRSTS}
s_mov_b32 exec_lo, {OWN}
s_cbranch_execz .Lnone",
            TILE.trailing_zeros()
        ),
    );
    out.comment("the records of the own experts: v17 the rows that have one");
    for (word, v) in [UP, UP + 1, DOWN, DOWN + 1].into_iter().enumerate() {
        out.line(&format!("v_movrels_b32 v{v}, v{}", ENTRIES + word as u32));
    }
    for v in [DOWN + 3, UP + 6, 17] {
        out.line(&format!("v_mov_b32 v{v}, 0"));
    }
    let stored = |out: &mut Source, quads: [u32; 2], base: u32| {
        for (half, v) in quads.into_iter().enumerate() {
            out.line(&format!(
                "global_store_dwordx4 v15, v[{v}:{}], s[{base}:{}] offset:{}",
                v + 3,
                base + 1,
                16 * half
            ));
        }
    };
    out.label(".Ldowned");
    ops(
        &mut out,
        &format!(
            "v_lshlrev_b32 v15, 5, v{DOWNED}
v_add_nc_u32 v18, v{BEGIN}, v17
v_mul_u32_u24 v{}, {}, v18
v_lshrrev_b32 v18, {}, v17
v_add_nc_u32 v{}, v{FIRST}, v18
v_sub_nc_u32 v18, v{COUNT}, v17
v_min_u32 v{}, s31, v18
v_and_b32 v{}, {}, v17
v_lshrrev_b32 v18, {}, v17
v_lshl_add_u32 v{}, v18, 1, v{FIRST}",
            DOWN + 2,
            LATENT * 4,
            TILE.trailing_zeros(),
            DOWN + 4,
            DOWN + 5,
            DOWN + 6,
            TILE - 1,
            RECORD_ROWS.trailing_zeros(),
            DOWN + 7,
        ),
    );
    stored(&mut out, [DOWN, DOWN + 4], 10);
    ops(
        &mut out,
        &format!(
            "v_add_nc_u32 v{DOWNED}, 1, v{DOWNED}
v_add_nc_u32 v17, s31, v17
v_cmpx_lt_u32 v17, v{COUNT}
s_cbranch_execnz .Ldowned
s_mov_b32 exec_lo, {OWN}"
        ),
    );
    out.label(".Lrecorded");
    ops(
        &mut out,
        &format!(
            "v_lshlrev_b32 v15, 5, v{RECORD}
v_mul_lo_u32 v{}, s21, v{FIRST}
v_mul_hi_u32 v{}, s21, v{FIRST}
v_mov_b32 v{}, v{FIRST}
v_min_u32 v{}, {RECORD_ROWS}, v{COUNT}
v_mov_b32 v{}, v{FIRST}",
            UP + 2,
            UP + 3,
            UP + 4,
            UP + 5,
            UP + 7
        ),
    );
    stored(&mut out, [UP, UP + 4], 8);
    ops(
        &mut out,
        &format!(
            "v_add_nc_u32 v{RECORD}, 1, v{RECORD}
v_add_nc_u32 v{FIRST}, 2, v{FIRST}
v_cmpx_lt_u32 {RECORD_ROWS}, v{COUNT}
v_subrev_nc_u32 v{COUNT}, {RECORD_ROWS}, v{COUNT}
s_cbranch_execnz .Lrecorded"
        ),
    );
    out.label(".Lnone");
    ops(
        &mut out,
        &format!(
            "s_mov_b32 exec_lo, -1
s_add_u32 m0, m0, 4
s_add_u32 s33, s33, {WAVE_LANES}
s_cmp_lt_u32 s33, {SCORES}
s_cbranch_scc1 .Lexperts"
        ),
    );
    out.comment("a lane is a record behind them: no rows");
    out.line("v_mov_b32 v4, 0");
    for (name, first, count, base) in [(".Lempty", 28, 19, 8), (".Lunfed", 27, 25, 10)] {
        out.line(&format!("s_mov_b32 s33, s{first}"));
        let body = format!(
            "v_lshlrev_b32 v7, 5, v6
global_store_dword v7, v4, s[{base}:{}] offset:20",
            base + 1
        );
        in_turns(&mut out, name, count, 6, 0, &body);
    }
    out.comment("a lane is a pick again: it lies behind the rows of its expert before its own");
    let mut behind = format!(
        "v_movrels_b32 v4, v{PICKED}
v_lshlrev_b32 v7, 2, v6
v_mul_hi_u32 v5, 0x1999999a, v6
v_and_b32 v9, 31, v5
v_bfm_b32 v9, v9, 0
v_lshrrev_b32 v10, 5, v5
v_lshlrev_b32 v11, 4, v4
v_lshlrev_b32 v4, 2, v4
ds_load_b128 v[{MASKS}:{}], v11
ds_load_b32 v20, v4 offset:{BEGINS}
ds_load_b32 v21, v4 offset:{FIRSTS}
v_mov_b32 v22, 0
s_wait_dscnt 0x0",
        MASKS + 3
    );
    for word in 0..MASK_WORDS {
        behind.push_str(&format!(
            "\nv_cmp_lt_u32 vcc_lo, {word}, v10
v_cndmask_b32 v23, 0, -1, vcc_lo
v_cmp_eq_u32 vcc_lo, {word}, v10
v_cndmask_b32 v23, v23, v9, vcc_lo
v_and_b32 v23, v23, v{}
v_bcnt_u32_b32 v22, v23, v22",
            MASKS + word
        ));
    }
    behind.push_str(&format!(
        "\nv_add_nc_u32 v20, v20, v22
v_add_nc_u32 v22, v21, v22
s_mov_b32 s35, exec_lo
v_cmpx_ne_u32 -1, v21
ds_store_b8 v22, v5 offset:{HELD}
s_mov_b32 exec_lo, s35
s_cmp_eq_u64 s[14:15], 0
s_cselect_b32 exec_lo, 0, exec_lo
global_store_dword v7, v20, s[14:15]"
    ));
    out.line("s_mov_b32 s33, 0");
    out.line("s_mov_b32 m0, 0");
    in_turns(&mut out, ".Lplaced", 23, 6, 1, &behind);
    out.comment("a lane is a tile: its slots have a row each, none, or no tile");
    let mut slots = format!(
        "v_lshlrev_b32 v7, 4, v6
ds_load_b128 v[{MASKS}:{}], v7 offset:{HELD}
v_cmp_gt_u32 vcc_lo, s29, v6
v_lshlrev_b32 v7, 6, v6
s_wait_dscnt 0x0",
        MASKS + 3
    );
    for four in 0..TILE / 4 {
        for slot in 0..4 {
            slots.push_str(&format!(
                "\nv_bfe_i32 v{0}, v{1}, {2}, 8
v_cndmask_b32 v{0}, -2, v{0}, vcc_lo",
                8 + slot,
                MASKS + four,
                8 * slot
            ));
        }
        slots.push_str(&format!(
            "\nglobal_store_dwordx4 v7, v[8:11], s[12:13] offset:{}",
            16 * four
        ));
    }
    out.line("s_mov_b32 s33, 0");
    in_turns(&mut out, ".Lslotted", 20, 6, 0, &slots);
    out.line("s_endpgm");
    out.finish()
}

/// Columns of one workgroup of [`embed`], a thread each.
pub const NANO_STEP_EMBED_THREADS: usize = 256;

/// How the token embeddings are stored, as the file has them: rows one behind the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NanoEmbedded {
    Q8,
    Q4K,
    Q5K,
    Q6K,
    Bf16,
}

/// **The embedding of a row's token.** Arguments: `0x00` a token number a row, `0x08` the table, `0x10` the rows of 3,072,
/// `0x18` the bytes of a stored row. Workgroup `row * 12 + part` is 256 columns, a thread each. A value is computed as the
/// registry's scalar definition computes it, `(scale * code)`, or `(scale * code) - (minimum * step)`, each product
/// rounded once. A BF16 value is its stored bits above sixteen zeros.
pub(crate) fn embed(stored: NanoEmbedded) -> String {
    let (name, bytes) = match stored {
        NanoEmbedded::Q8 => ("q8", 8 * 34),
        NanoEmbedded::Q4K => ("q4k", 144),
        NanoEmbedded::Q5K => ("q5k", 176),
        NanoEmbedded::Q6K => ("q6k", 210),
        NanoEmbedded::Bf16 => ("bf16", 512),
    };
    let mut out = Source::new(
        &format!("nano_step_embed_{name}_gfx1201_v1.s"),
        "Nano token embeddings from the file's own rows, 256 columns a workgroup.",
    );
    let parts = WIDTH / 256;
    ops(
        &mut out,
        &format!(
            "s_load_dwordx8 s[4:11], s[0:1], 0x0
v_and_b32 v0, 0xff, v0
s_mul_hi_u32 s12, ttmp9, {:#x}
s_mul_i32 s13, s12, {parts}
s_sub_u32 s13, ttmp9, s13
s_lshl_b32 s14, s12, 2
s_waitcnt lgkmcnt(0)
s_load_dword s15, s[4:5], s14
s_mul_i32 s16, s12, {}
s_lshl_b32 s17, s13, 10
s_add_u32 s16, s16, s17
v_lshlrev_b32 v1, 2, v0
v_add_nc_u32 v1, s16, v1
s_mul_i32 s17, s13, {bytes}
s_waitcnt lgkmcnt(0)
s_mul_hi_u32 s18, s15, s10
s_mul_i32 s19, s15, s10
s_add_u32 s19, s19, s17
s_addc_u32 s18, s18, 0
s_add_u32 s6, s6, s19
s_addc_u32 s7, s7, s18",
            (1_u64 << 32).div_ceil(u64::from(parts)),
            WIDTH * 4
        ),
    );
    if stored != NanoEmbedded::Bf16 {
        ops(
            &mut out,
            "v_and_b32 v2, 31, v0
v_lshrrev_b32 v3, 5, v0",
        );
        out.comment("v2 the column in its 32, v3 the 32 columns it is in");
    }
    match stored {
        NanoEmbedded::Bf16 => ops(
            &mut out,
            "v_lshlrev_b32 v4, 1, v0
global_load_u16 v6, v4, s[6:7]
s_waitcnt vmcnt(0)
v_lshlrev_b32 v6, 16, v6",
        ),
        NanoEmbedded::Q8 => ops(
            &mut out,
            "v_mul_u32_u24 v4, 34, v3
v_add_nc_u32 v5, v4, v2
global_load_u16 v6, v4, s[6:7]
global_load_sbyte v7, v5, s[6:7] offset:2
s_waitcnt vmcnt(0)
v_cvt_f32_f16 v6, v6.l
v_cvt_f32_i32 v7, v7
v_mul_f32 v6, v6, v7",
        ),
        NanoEmbedded::Q6K => ops(
            &mut out,
            "v_lshrrev_b32 v4, 2, v3
v_and_b32 v5, 1, v3
v_lshlrev_b32 v5, 5, v5
v_lshl_add_u32 v5, v4, 6, v5
v_add_nc_u32 v5, v5, v2
global_load_ubyte v6, v5, s[6:7]
v_lshl_add_u32 v7, v4, 5, v2
global_load_ubyte v7, v7, s[6:7] offset:128
v_lshrrev_b32 v8, 4, v0
global_load_sbyte v8, v8, s[6:7] offset:192
v_mov_b32 v9, 0
global_load_u16 v9, v9, s[6:7] offset:208
v_bfe_u32 v10, v3, 1, 1
v_lshlrev_b32 v10, 2, v10
v_and_b32 v11, 3, v3
v_lshlrev_b32 v11, 1, v11
s_waitcnt vmcnt(0)
v_lshrrev_b32 v6, v10, v6
v_and_b32 v6, 15, v6
v_lshrrev_b32 v7, v11, v7
v_and_b32 v7, 3, v7
v_lshl_or_b32 v6, v7, 4, v6
v_subrev_nc_u32 v6, 32, v6
v_cvt_f32_i32 v6, v6
v_cvt_f32_i32 v8, v8
v_cvt_f32_f16 v9, v9.l
v_mul_f32 v9, v9, v8
v_mul_f32 v6, v9, v6",
        ),
        NanoEmbedded::Q4K | NanoEmbedded::Q5K => {
            let codes = if stored == NanoEmbedded::Q5K { 48 } else { 16 };
            ops(
                &mut out,
                &format!(
                    "v_lshrrev_b32 v4, 1, v3
v_lshl_add_u32 v4, v4, 5, v2
global_load_ubyte v6, v4, s[6:7] offset:{codes}
v_and_b32 v5, 1, v3
v_lshlrev_b32 v5, 2, v5
v_and_b32 v12, 3, v3
v_mov_b32 v13, 0
global_load_ubyte v14, v12, s[6:7] offset:4
global_load_dword v13, v13, s[6:7]"
                ),
            );
            // bytes j, j + 4 and j + 8 of the packed scales behind the two of the block, j the sub-block modulo four
            out.line("global_load_ubyte v15, v12, s[6:7] offset:8");
            out.line("global_load_ubyte v16, v12, s[6:7] offset:12");
            if stored == NanoEmbedded::Q5K {
                out.line("global_load_ubyte v17, v2, s[6:7] offset:16");
            }
            ops(
                &mut out,
                "s_waitcnt vmcnt(0)
v_lshrrev_b32 v6, v5, v6
v_and_b32 v6, 15, v6",
            );
            if stored == NanoEmbedded::Q5K {
                ops(
                    &mut out,
                    "v_lshrrev_b32 v17, v3, v17
v_and_b32 v17, 1, v17
v_lshl_or_b32 v6, v17, 4, v6",
                );
            }
            out.comment("scale and minimum of a sub-block below four, then of one from four on");
            ops(
                &mut out,
                "v_and_b32 v18, 63, v14
v_and_b32 v19, 63, v15
v_and_b32 v20, 15, v16
v_lshrrev_b32 v14, 6, v14
v_lshl_or_b32 v20, v14, 4, v20
v_lshrrev_b32 v21, 4, v16
v_lshrrev_b32 v15, 6, v15
v_lshl_or_b32 v21, v15, 4, v21
v_cmp_gt_u32 vcc_lo, 4, v3
v_cndmask_b32 v18, v20, v18, vcc_lo
v_cndmask_b32 v19, v21, v19, vcc_lo
v_cvt_f32_u32 v18, v18
v_cvt_f32_u32 v19, v19
v_cvt_f32_u32 v6, v6
v_cvt_f32_f16 v8, v13.l
v_cvt_f32_f16 v9, v13.h
v_mul_f32 v8, v8, v18
v_mul_f32 v8, v8, v6
v_mul_f32 v9, v9, v19
v_sub_f32 v6, v8, v9",
            );
        }
    }
    out.line("global_store_dword v1, v6, s[8:9]");
    out.line("s_endpgm");
    out.finish()
}
