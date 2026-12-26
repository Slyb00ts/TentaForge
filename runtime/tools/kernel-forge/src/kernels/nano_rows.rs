// =============================================================================
// File: nano_rows.rs
// Description: NemoChonk Nano's prompt rows between two products on gfx1201: the residual streams' update and normalized reads, the weighted sum of a row's experts, and the fold of an attended row over the cards.
// Example: kernel-forge nano-rows-visit backends/amd/asm/nano_rows_visit_gfx1201_v1.s
// =============================================================================

//! **The bits are the host's.** Every program walks a row in the order `tenta_schedule::nemochonk` and the engine's host
//! rows walk it, with the same rounded steps: a row's energy is one sum in column order, and an attended row folds its cards in ascending order, each weighed by the
//! C library's `exp2f`. No program reads another row, so a row's bits do not depend on its block.
//!
//! A row that is no number leaves a one in its own fault word, which the host reads before it answers anything of its seat.

use super::nano_int8::{CodedColumns, STEP_BYTES, WIDE_STEP_BYTES};
use super::nano_product::ops;
use super::sampling::divide_f32;
use crate::asm::Source;

/// Words of a residual row and of an expert's row.
const WIDTH: usize = 3072;
const LATENT: usize = 768;
/// Columns the four lanes of a row take side by side, and the bytes of them in one row and in the three streams.
const GROUP: usize = 16;
const GROUP_BYTES: usize = GROUP * 4;
/// Groups of one turn of a walk.
const TURN: usize = 4;
/// Experts of a row.
const PICKS: u32 = 10;
pub(super) const LOG2_E: &str = "0x3fb8aa3b";

/// The correctly rounded square root of a value of at least `2^-96`. The scratch registers are three.
pub(super) fn sqrt_f32(out: &mut Source, result: u32, x: u32, scratch: u32) {
    let (down, up, error) = (scratch, scratch + 1, scratch + 2);
    ops(
        out,
        &format!(
            "v_sqrt_f32 v{result}, v{x}
v_add_nc_u32 v{down}, -1, v{result}
v_add_nc_u32 v{up}, 1, v{result}
v_fma_f32 v{error}, -v{down}, v{result}, v{x}
v_cmp_ge_f32 vcc_lo, 0, v{error}
v_fma_f32 v{error}, -v{up}, v{result}, v{x}
v_cndmask_b32 v{result}, v{result}, v{down}, vcc_lo
v_cmp_lt_f32 vcc_lo, 0, v{error}
v_cndmask_b32 v{result}, v{result}, v{up}, vcc_lo"
        ),
    );
}

/// Registers of [`normalize`]: the scale, and what it computes it with.
const SCALE: u32 = 5;
const SCRATCH: u32 = 6;
/// Sets of a row's values and its gains in flight.
const RING: u32 = 80;
const SETS: usize = 4;

/// Adds the squares of a group to the energy in column order. A lane holds four of them. The sum goes round the four
/// lanes of the row, and the last one holds it at the end, where the next group finds it.
fn chain(out: &mut Source, energy: u32, squares: u32) {
    for _ in 0..4 {
        out.line(&format!(
            "v_add_f32_dpp v{energy}, v{energy}, v{squares} quad_perm:[3,0,1,2] row_mask:0xf bank_mask:0xf"
        ));
        for c in 1..4 {
            out.line(&format!("v_add_f32 v{energy}, v{energy}, v{}", squares + c));
        }
    }
}

/// Gives all four lanes of a row what [`chain`] left in the last one.
fn chained(out: &mut Source, energy: u32) {
    out.line(&format!(
        "v_mov_b32_dpp v{energy}, v{energy} quad_perm:[3,3,3,3] row_mask:0xf bank_mask:0xf"
    ));
}

/// The second walk of a row that holds its plain values: `x · scale · gain`, `scale = 1 / sqrt(energy / width + 1e-5)`.
/// `plane` and `gain` are scalar pairs it advances, `row` the lane's offset in the plane, `v3` its offset in a row.
fn normalize(
    out: &mut Source,
    label: &str,
    width: usize,
    energy: u32,
    (plane, gain): (u32, u32),
    row: u32,
) {
    out.line(&format!(
        "v_mov_b32 v{SCRATCH}, {:#x}",
        (width as f32).to_bits()
    ));
    divide_f32(out, 7, energy, SCRATCH, [8, 9, 10, 11, 12]);
    out.line("v_add_f32 v7, 0x3727c5ac, v7");
    sqrt_f32(out, 8, 7, 9);
    out.line("v_mov_b32 v7, 1.0");
    divide_f32(out, SCALE, 7, 8, [9, 10, 11, 12, 13]);
    let (p, g) = (
        format!("s[{plane}:{}]", plane + 1),
        format!("s[{gain}:{}]", gain + 1),
    );
    let issue = |out: &mut Source, set: usize, turn: usize| {
        let at = RING + 32 * set as u32;
        for quad in 0..4 {
            let v = at + 4 * quad;
            let offset = (turn * TURN + quad as usize) * GROUP_BYTES;
            out.line(&format!(
                "global_load_dwordx4 v[{v}:{}], v{row}, {p} offset:{offset}",
                v + 3
            ));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v3, {g} offset:{offset}",
                v + 16,
                v + 19
            ));
        }
    };
    for set in 0..SETS {
        issue(out, set, set);
    }
    out.line(&format!("s_mov_b32 s47, {}", width / GROUP / TURN / SETS));
    out.label(label);
    for set in 0..SETS {
        let at = RING + 32 * set as u32;
        out.line(&format!("s_waitcnt vmcnt({})", 8 * (SETS - 1)));
        for c in 0..16 {
            out.line(&format!("v_mul_f32 v{0}, v{0}, v{SCALE}", at + c));
        }
        for c in 0..16 {
            out.line(&format!("v_mul_f32 v{0}, v{0}, v{1}", at + c, at + 16 + c));
        }
        for quad in 0..4 {
            let v = at + 4 * quad;
            out.line(&format!(
                "global_store_dwordx4 v{row}, v[{v}:{}], {p} offset:{}",
                v + 3,
                (set * TURN + quad as usize) * GROUP_BYTES
            ));
        }
        issue(out, set, SETS + set);
    }
    let bytes = SETS * TURN * GROUP_BYTES;
    ops(
        out,
        &format!(
            "s_add_u32 s{plane}, s{plane}, {bytes}
s_addc_u32 s{0}, s{0}, 0
s_add_u32 s{gain}, s{gain}, {bytes}
s_addc_u32 s{1}, s{1}, 0
s_sub_u32 s47, s47, 1
s_cmp_lg_u32 s47, 0
s_cbranch_scc1 {label}
s_waitcnt vmcnt(0)",
            plane + 1,
            gain + 1
        ),
    );
}

/// A one in the row's fault word, whose offset `v4` holds, where an energy is no number.
fn fault(out: &mut Source, energy: u32, word: u32) {
    ops(
        out,
        &format!(
            "s_mov_b32 s46, exec_lo
v_cmpx_class_f32 v{energy}, 0x207
v_mov_b32 v7, 1
global_store_dword v4, v7, s[{word}:{}]
s_mov_b32 exec_lo, s46",
            word + 1
        ),
    );
}

/// The bytes of a stored row of the three streams, of an FP32 row, and of a row's part of a token tile.
const STREAMS_BYTES: usize = 3 * WIDTH * 2;
const ROW_BYTES: usize = WIDTH * 4;
const TILE_BYTES: usize = WIDTH / 32 * STEP_BYTES;
/// Columns that all lanes of a wave take side by side, and the turns in which it walks its half of a row.
const SWEEP: usize = 256;
const SWEEPS: usize = WIDTH / 2 / SWEEP;
/// Threads of a workgroup of [`visit`]: eight rows of two waves. Its local memory: two energies a wave.
pub const NANO_ROWS_VISIT_THREADS: usize = 512;
pub const NANO_ROWS_VISIT_SEGMENT: usize = 16 * 8;

/// Registers of [`visit`]: the old streams of a sweep and the new ones, its two reads, and two sets of loads.
const OLD: u32 = 16;
const NEW: u32 = 40;
const READS: [u32; 2] = [64, 112];
const LOADED: [u32; 2] = [160, 188];
/// Each lane's sums of squares of the two reads.
const ENERGY: u32 = 14;

/// `v = v op (v of another lane)` over the lanes of a wave in one fixed tree: neighbours, pairs, then runs of eight and of four
/// of a half. Both sides of a step have the same bits. `whole` joins the halves too.
fn over_lanes(out: &mut Source, op: &str, v: u32, scratch: u32, whole: bool) {
    for lanes in [
        "quad_perm:[1,0,3,2]",
        "quad_perm:[2,3,0,1]",
        "row_ror:8",
        "row_ror:4",
    ] {
        out.line(&format!(
            "v_mov_b32_dpp v{scratch}, v{v} {lanes} row_mask:0xf bank_mask:0xf"
        ));
        out.line(&format!("{op} v{v}, v{v}, v{scratch}"));
    }
    if whole {
        out.line(&format!("v_permlanex16_b32 v{scratch}, v{v}, s76, s77"));
        out.line(&format!("{op} v{v}, v{v}, v{scratch}"));
    }
}

/// **The visit of a prompt's residual streams.** Arguments: `0x00` the streams, `0x08` the update, `0x10` a second addend of
/// the update or zero, `0x18` the read row or zero, `0x20` the shortcut's row or zero, `0x28` eighteen FP32 words (the nine
/// coefficients of the mix, three gains, three coefficients of each read), `0x30` the gains of the read's norm, `0x38` those of
/// the shortcut's or zero where there is none, `0x40` a fault word a row, `0x48` the rows, `0x4c` one where all three streams
/// start as the update, `0x50` token tiles of the read or zero, `0x58` those of the shortcut or zero.
///
/// **A stream is stored in BF16**, rounded to the nearest even, as the release states it, and a row's three streams lie behind
/// each other by [`SWEEP`] columns. What a visit reads for a branch comes from the streams before they are rounded. The mix,
/// the reads and the energies are fused chains. A lane sums the squares of its columns in ascending order, the lanes of
/// half a row join in the tree of [`over_lanes`], and then the halves do. The codes are those of [`super::nano_int8::quantize`]
/// over the normed row.
///
/// A row is two waves, each of which holds what its half reads. So nothing is read back from memory: beside the streams a
/// visit reads its addends alone, and the codes of the next product leave with the row. The places of a tile behind
/// the last row get zeros.
pub fn visit() -> String {
    let mut out = Source::new(
        "nano_rows_visit_gfx1201_v1.s",
        "The update of Nano's three residual streams in BF16, and one or two normalized reads with their codes, two waves a row.",
    );
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx8 s[12:19], s[0:1], 0x20
s_load_dwordx8 s[20:27], s[0:1], 0x40
v_and_b32 v1, 0x3ff, v0
v_and_b32 v0, 31, v0
v_lshrrev_b32 v1, 5, v1
v_readfirstlane_b32 s46, v1
s_mov_b32 s76, 0x76543210
s_mov_b32 s77, 0xfedcba98
s_mov_b32 s78, 0x07060302
s_mov_b32 s79, 0x4b400000
s_waitcnt lgkmcnt(0)
s_load_dwordx16 s[28:43], s[14:15], 0x0
s_load_dwordx2 s[44:45], s[14:15], 0x40
s_and_b32 s48, s46, 1
s_lshr_b32 s49, s46, 1
s_lshl_b32 s47, ttmp9, 3
s_add_u32 s47, s47, s49",
    );
    out.comment("s47 the row, s48 its half, s49 its place in the workgroup; the places of a lane in a stream, a row and a tile");
    ops(
        &mut out,
        &format!(
            "v_lshlrev_b32 v1, 4, v0
v_lshlrev_b32 v2, 5, v0
s_and_b32 s50, s47, 15
v_lshrrev_b32 v4, 2, v0
v_mul_u32_u24 v4, {STEP_BYTES}, v4
v_and_b32 v5, 1, v0
v_lshlrev_b32 v5, 8, v5
v_bfe_u32 v3, v0, 1, 1
v_lshlrev_b32 v3, 3, v3
v_add3_u32 v3, v3, v4, v5
s_lshl_b32 s51, s50, 4
s_add_u32 s51, s51, 64
v_add_nc_u32 v3, s51, v3
s_lshl_b32 s51, s50, 2
v_add_nc_u32 v4, s51, v4
s_lshr_b32 s50, s47, 4
s_mul_hi_u32 s53, s50, {TILE_BYTES}
s_mul_i32 s52, s50, {TILE_BYTES}
s_mul_i32 s51, s48, {half}
s_add_u32 s52, s52, s51
s_addc_u32 s53, s53, 0",
            half = TILE_BYTES / 2
        ),
    );
    // a pointer that is zero stays zero
    let forward = |out: &mut Source, base: u32| {
        ops(
            out,
            &format!(
                "s_cmp_eq_u64 s[{base}:{0}], 0
s_cselect_b32 s54, 0, s52
s_cselect_b32 s55, 0, s53
s_add_u32 s{base}, s{base}, s54
s_addc_u32 s{0}, s{0}, s55",
                base + 1
            ),
        );
    };
    for base in [24, 26] {
        forward(&mut out, base);
    }
    ops(
        &mut out,
        "s_cmp_ge_u32 s47, s22
s_cbranch_scc1 .Lblank",
    );
    for (bytes, bases) in [(STREAMS_BYTES, &[4][..]), (ROW_BYTES, &[6, 8, 10, 12][..])] {
        out.line(&format!("s_mul_hi_u32 s53, s47, {bytes}"));
        out.line(&format!("s_mul_i32 s52, s47, {bytes}"));
        out.line(&format!("s_mul_i32 s51, s48, {}", bytes / 2));
        out.line("s_add_u32 s52, s52, s51");
        out.line("s_addc_u32 s53, s53, 0");
        for &base in bases {
            forward(&mut out, base);
        }
    }
    ops(
        &mut out,
        &format!(
            "s_mul_i32 s52, s48, {}
s_mov_b32 s53, 0",
            ROW_BYTES / 2
        ),
    );
    for base in [16, 18] {
        forward(&mut out, base);
    }
    out.line(&format!("v_mov_b32 v{ENERGY}, 0"));
    out.line(&format!("v_mov_b32 v{}, 0", ENERGY + 1));
    ops(
        &mut out,
        "s_waitcnt lgkmcnt(0)
s_cmp_eq_u64 s[8:9], 0
s_cbranch_scc0 .Lboth",
    );
    walk_streams(&mut out, false);
    out.line("s_branch .Lread");
    out.label(".Lboth");
    walk_streams(&mut out, true);
    out.label(".Lread");
    for energy in [ENERGY, ENERGY + 1] {
        over_lanes(&mut out, "v_add_f32", energy, 5, true);
    }
    out.comment(
        "the energy of the other half, and a one in the row's fault word where one is no number",
    );
    ops(
        &mut out,
        &format!(
            "s_lshl_b32 s51, s46, 3
s_xor_b32 s52, s51, 8
v_mov_b32 v5, s51
v_mov_b32 v6, s52
ds_store_b64 v5, v[{ENERGY}:{0}]
s_wait_dscnt 0
s_barrier_signal -1
s_barrier_wait -1
ds_load_b64 v[8:9], v6
s_wait_dscnt 0
v_add_f32 v{ENERGY}, v{ENERGY}, v8
v_add_f32 v{0}, v{0}, v9
s_mov_b32 s54, exec_lo
v_cmp_class_f32 s51, v{ENERGY}, 0x207
v_cmp_class_f32 s52, v{0}, 0x207
s_or_b32 s51, s51, s52
s_and_b32 exec_lo, s51, 1
v_mov_b32 v7, 1
s_lshl_b32 s52, s47, 2
v_mov_b32 v6, s52
global_store_dword v6, v7, s[20:21]
s_mov_b32 exec_lo, s54",
            ENERGY + 1
        ),
    );
    leave(&mut out, READS[0], ENERGY, (16, 10, 24));
    ops(
        &mut out,
        "s_cmp_eq_u64 s[18:19], 0
s_cbranch_scc1 .Ldone",
    );
    leave(&mut out, READS[1], ENERGY + 1, (18, 12, 26));
    out.line("s_branch .Ldone");
    out.label(".Lblank");
    out.line("v_mov_b32 v8, 0");
    out.line("v_mov_b32 v9, 0");
    for (read, base) in [24, 26].into_iter().enumerate() {
        out.line(&format!("s_cmp_eq_u64 s[{base}:{}], 0", base + 1));
        out.line(&format!("s_cbranch_scc1 .Lblank{read}"));
        for sweep in 0..SWEEPS {
            coded(&mut out, sweep, base, 8);
        }
        out.label(&format!(".Lblank{read}"));
    }
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// Stores a lane's eight codes, which are in `v[8:9]`, and the scale in `v[scale]` of each block of a sweep, one lane a block.
fn coded(out: &mut Source, sweep: usize, base: u32, scale: u32) {
    let at = sweep * SWEEP / 32 * STEP_BYTES;
    ops(
        out,
        &format!(
            "global_store_dwordx2 v3, v[8:9], s[{base}:{0}] offset:{at}
s_mov_b32 exec_lo, 0x11111111
global_store_dword v4, v{scale}, s[{base}:{0}] offset:{at}
s_mov_b32 exec_lo, -1",
            base + 1
        ),
    );
}

/// The new streams of a wave's half row, and what its reads take of them.
fn walk_streams(out: &mut Source, added: bool) {
    let name = if added { "both" } else { "one" };
    let loads = if added { 7 } else { 5 };
    let issue = |out: &mut Source, sweep: usize| {
        let at = LOADED[sweep % 2];
        for stream in 0..3 {
            let v = at + 4 * stream;
            out.line(&format!(
                "global_load_dwordx4 v[{v}:{}], v1, s[4:5] offset:{}",
                v + 3,
                (3 * sweep + stream as usize) * SWEEP * 2
            ));
        }
        for (plane, base) in [(12, 6), (20, 8)].into_iter().take(1 + usize::from(added)) {
            for part in 0..2 {
                let v = at + plane + 4 * part;
                out.line(&format!(
                    "global_load_dwordx4 v[{v}:{}], v2, s[{base}:{}] offset:{}",
                    v + 3,
                    base + 1,
                    sweep * SWEEP * 4 + 16 * part as usize
                ));
            }
        }
    };
    issue(out, 0);
    for sweep in 0..SWEEPS {
        let ahead = usize::from(sweep + 1 < SWEEPS);
        if ahead == 1 {
            issue(out, sweep + 1);
        }
        out.line(&format!("s_wait_loadcnt {}", loads * ahead));
        let at = LOADED[sweep % 2];
        let update = at + 12;
        if added {
            for c in 0..8 {
                out.line(&format!(
                    "v_add_f32 v{0}, v{0}, v{1}",
                    update + c,
                    at + 20 + c
                ));
            }
        }
        out.line("s_cmp_eq_u32 s23, 0");
        out.line(&format!("s_cbranch_scc1 .Lmix_{name}{sweep}"));
        for stream in 0..3 {
            for c in 0..8 {
                out.line(&format!(
                    "v_mov_b32 v{}, v{}",
                    NEW + 8 * stream + c,
                    update + c
                ));
            }
        }
        out.line(&format!("s_branch .Lmixed_{name}{sweep}"));
        out.label(&format!(".Lmix_{name}{sweep}"));
        for stream in 0..3 {
            for pair in 0..4 {
                let (old, held) = (OLD + 8 * stream + 2 * pair, at + 4 * stream + pair);
                out.line(&format!("v_lshlrev_b32 v{old}, 16, v{held}"));
                out.line(&format!("v_and_b32 v{}, 0xffff0000, v{held}", old + 1));
            }
        }
        for stream in 0..3 {
            let (new, mix) = (NEW + 8 * stream, 28 + 3 * stream);
            for c in 0..8 {
                out.line(&format!("v_mul_f32 v{}, s{mix}, v{}", new + c, OLD + c));
            }
            for (factor, from) in [
                (mix + 1, OLD + 8),
                (mix + 2, OLD + 16),
                (37 + stream, update),
            ] {
                for c in 0..8 {
                    out.line(&format!(
                        "v_fmac_f32 v{}, s{factor}, v{}",
                        new + c,
                        from + c
                    ));
                }
            }
        }
        out.label(&format!(".Lmixed_{name}{sweep}"));
        for (which, read) in READS.into_iter().enumerate() {
            let first = read + 8 * sweep as u32;
            let factors = 40 + 3 * which as u32;
            if which == 1 {
                out.line("s_cmp_eq_u64 s[18:19], 0");
                out.line(&format!("s_cbranch_scc1 .Lnext_{name}{sweep}"));
            }
            for c in 0..8 {
                out.line(&format!(
                    "v_mul_f32 v{}, s{factors}, v{}",
                    first + c,
                    NEW + c
                ));
            }
            for stream in 1..3 {
                for c in 0..8 {
                    out.line(&format!(
                        "v_fmac_f32 v{}, s{}, v{}",
                        first + c,
                        factors + stream,
                        NEW + 8 * stream + c
                    ));
                }
            }
            for c in 0..8 {
                out.line(&format!(
                    "v_fmac_f32 v{}, v{1}, v{1}",
                    ENERGY + which as u32,
                    first + c
                ));
            }
        }
        out.label(&format!(".Lnext_{name}{sweep}"));
        for stream in 0..3 {
            let (new, to) = (NEW + 8 * stream, OLD + 8 * stream);
            for c in 0..8 {
                out.line(&format!("v_bfe_u32 v{}, v{}, 16, 1", to + c, new + c));
            }
            for c in 0..8 {
                out.line(&format!(
                    "v_add3_u32 v{0}, v{0}, v{1}, 0x7fff",
                    new + c,
                    to + c
                ));
            }
            for pair in 0..4 {
                let low = new + 2 * pair;
                out.line(&format!(
                    "v_perm_b32 v{}, v{}, v{low}, s78",
                    to + pair,
                    low + 1
                ));
            }
            out.line(&format!(
                "global_store_dwordx4 v1, v[{to}:{}], s[4:5] offset:{}",
                to + 3,
                (3 * sweep + stream as usize) * SWEEP * 2
            ));
        }
    }
}

/// What a wave leaves of a read it holds: `x * scale * gain` with `scale = 1 / sqrt(energy / width + 1e-5)`, in FP32 where
/// `row` is a place, and as codes where `tiles` is one.
fn leave(out: &mut Source, read: u32, energy: u32, (gain, row, tiles): (u32, u32, u32)) {
    out.line(&format!(
        "v_mov_b32 v{SCRATCH}, {:#x}",
        (WIDTH as f32).to_bits()
    ));
    divide_f32(out, 7, energy, SCRATCH, [8, 9, 10, 11, 12]);
    out.line("v_add_f32 v7, 0x3727c5ac, v7");
    sqrt_f32(out, 8, 7, 9);
    out.line("v_mov_b32 v7, 1.0");
    divide_f32(out, SCALE, 7, 8, [9, 10, 11, 12, 13]);
    let gains = LOADED[0];
    let parts = 2 * SWEEPS as u32;
    for part in 0..parts {
        let v = gains + 4 * part;
        out.line(&format!(
            "global_load_dwordx4 v[{v}:{}], v2, s[{gain}:{}] offset:{}",
            v + 3,
            gain + 1,
            part as usize / 2 * SWEEP * 4 + 16 * (part as usize % 2)
        ));
    }
    for part in 0..parts {
        let v = read + 4 * part;
        out.line(&format!("s_wait_loadcnt {}", parts - 1 - part));
        for c in v..v + 4 {
            out.line(&format!("v_mul_f32 v{c}, v{c}, v{SCALE}"));
        }
        for c in 0..4 {
            out.line(&format!(
                "v_mul_f32 v{0}, v{0}, v{1}",
                v + c,
                gains + 4 * part + c
            ));
        }
    }
    let plain = format!(".Lplain{read}");
    out.line(&format!("s_cmp_eq_u64 s[{row}:{}], 0", row + 1));
    out.line(&format!("s_cbranch_scc1 {plain}"));
    for part in 0..parts {
        let v = read + 4 * part;
        out.line(&format!(
            "global_store_dwordx4 v2, v[{v}:{}], s[{row}:{}] offset:{}",
            v + 3,
            row + 1,
            part as usize / 2 * SWEEP * 4 + 16 * (part as usize % 2)
        ));
    }
    out.label(&plain);
    let none = format!(".Lnone{read}");
    out.line(&format!("s_cmp_eq_u64 s[{tiles}:{}], 0", tiles + 1));
    out.line(&format!("s_cbranch_scc1 {none}"));
    out.line("v_mov_b32 v36, 0x42fe0000");
    for sweep in 0..SWEEPS {
        let x = read + 8 * sweep as u32;
        let largest = 17;
        ops(
            out,
            &format!(
                "v_maximum3_f32 v{largest}, |v{x}|, |v{}|, |v{}|
v_maximum3_f32 v{largest}, v{largest}, |v{}|, |v{}|
v_maximum3_f32 v{largest}, v{largest}, |v{}|, |v{}|
v_maximum_f32 v{largest}, v{largest}, |v{}|",
                x + 1,
                x + 2,
                x + 3,
                x + 4,
                x + 5,
                x + 6,
                x + 7
            ),
        );
        over_lanes(out, "v_maximum_f32", largest, 18, false);
        divide_f32(out, 10, largest, 36, [20, 21, 22, 23, 24]);
        divide_f32(out, 19, 36, largest, [20, 21, 22, 23, 24]);
        ops(
            out,
            &format!(
                "v_cmp_class_f32 s51, v{largest}, 0x203
v_cmp_gt_f32 s52, 0x0d800000, v{largest}
s_or_b32 vcc_lo, s51, s52
v_cndmask_b32_e64 v10, v10, 0, s52
v_cndmask_b32_e64 v10, v10, 0x7fc00000, s51"
            ),
        );
        for c in 0..8 {
            out.line(&format!("v_mul_f32 v{0}, v{0}, v19", x + c));
        }
        for c in 0..8 {
            out.line(&format!("v_add_f32 v{0}, s79, v{0}", x + c));
        }
        for quad in 0..2 {
            let (q, to) = (x + 4 * quad, 8 + quad);
            out.line(&format!("v_perm_b32 v20, v{}, v{q}, 0x0c0c0400", q + 1));
            out.line(&format!(
                "v_perm_b32 v21, v{}, v{}, 0x04000c0c",
                q + 3,
                q + 2
            ));
            out.line(&format!("v_or_b32 v{to}, v20, v21"));
            out.line(&format!("v_cndmask_b32_e64 v{to}, v{to}, 0, vcc_lo"));
        }
        coded(out, sweep, tiles, 10);
    }
    out.label(&none);
}

/// **One card's part of the weighted sum of a row's experts.** Arguments: `0x00` expert rows of 768, `0x08` ten places a
/// row, `0x10` ten weights a row, `0x18` the sums, `0x20` the rows. The sum starts at `+0.0` and takes the experts in the order
/// they are listed. A place of `-1` belongs to the other card: nothing is read for it, and nothing added. A wave takes
/// eight rows, four lanes a row.
pub fn combine() -> String {
    let mut out = Source::new(
        "nano_rows_combine_gfx1201_v1.s",
        "The weighted sum of the expert rows of a token that one card has, eight rows a wave.",
    );
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dword s16, s[0:1], 0x20
v_and_b32 v0, 31, v0
s_lshl_b32 s43, ttmp9, 3
v_lshrrev_b32 v5, 2, v0
s_waitcnt lgkmcnt(0)
v_or_b32 v5, s43, v5
v_cmpx_gt_u32 s16, v5
s_mov_b32 s46, exec_lo
v_and_b32 v3, 3, v0
v_lshlrev_b32 v3, 4, v3
v_mul_u32_u24 v1, 40, v5
v_mul_u32_u24 v2, 3072, v5
v_add_nc_u32 v2, v2, v3
global_load_dwordx4 v[16:19], v1, s[6:7]
global_load_dwordx4 v[20:23], v1, s[6:7] offset:16
global_load_dwordx2 v[24:25], v1, s[6:7] offset:32
global_load_dwordx4 v[32:35], v1, s[8:9]
global_load_dwordx4 v[36:39], v1, s[8:9] offset:16
global_load_dwordx2 v[40:41], v1, s[8:9] offset:32
s_waitcnt vmcnt(0)",
    );
    // the lanes whose row finds the expert here, and a weight of zero for the others
    let own = |pick: u32| 50 + pick;
    for pick in 0..PICKS {
        let place = 16 + pick;
        out.line(&format!("v_cmp_ne_u32 s{}, -1, v{place}", own(pick)));
        out.line(&format!("v_mul_u32_u24 v{place}, 3072, v{place}"));
        out.line(&format!("v_add_nc_u32 v{place}, v{place}, v3"));
        out.line(&format!(
            "v_cndmask_b32 v{0}, 0, v{0}, s{1}",
            32 + pick,
            own(pick)
        ));
    }
    let set = |of: usize| 64 + 4 * PICKS * of as u32;
    let issue = |out: &mut Source, of: usize, group: usize| {
        for pick in 0..PICKS {
            let v = set(of) + 4 * pick;
            out.line(&format!("s_mov_b32 exec_lo, s{}", own(pick)));
            out.line(&format!(
                "global_load_dwordx4 v[{v}:{}], v{}, s[4:5] offset:{}",
                v + 3,
                16 + pick,
                group * GROUP_BYTES
            ));
        }
        out.line("s_mov_b32 exec_lo, s46");
    };
    for of in 0..4 {
        issue(&mut out, of, of);
    }
    out.line(&format!("s_mov_b32 s47, {}", LATENT / GROUP / 4));
    out.label(".Lwalk");
    for of in 0..4 {
        out.line("s_waitcnt vmcnt(30)");
        for c in 0..4 {
            out.line(&format!("v_mov_b32 v{}, 0", 48 + c));
        }
        // zero times whatever an unread register holds is zero
        for pick in 0..PICKS {
            for c in 0..4 {
                out.line(&format!(
                    "v_mul_dx9_zero_f32 v{0}, v{0}, v{1}",
                    set(of) + 4 * pick + c,
                    32 + pick
                ));
            }
        }
        for pick in 0..PICKS {
            for c in 0..4 {
                out.line(&format!(
                    "v_add_f32 v{0}, v{0}, v{1}",
                    48 + c,
                    set(of) + 4 * pick + c
                ));
            }
        }
        out.line(&format!(
            "global_store_dwordx4 v2, v[48:51], s[10:11] offset:{}",
            of * GROUP_BYTES
        ));
        issue(&mut out, of, of + 4);
    }
    ops(
        &mut out,
        "s_add_u32 s4, s4, 256
s_addc_u32 s5, s5, 0
s_add_u32 s10, s10, 256
s_addc_u32 s11, s11, 0
s_sub_u32 s47, s47, 1
s_cmp_lg_u32 s47, 0
s_cbranch_scc1 .Lwalk
s_waitcnt vmcnt(0)
s_endpgm",
    );
    out.finish()
}

/// **The sum of both cards' parts of a row's experts, normalized once.** Arguments: `0x00` and `0x08` the parts of the first
/// and of the second card, rows of 768, `0x10` the sums, `0x18` the gains of their norm, `0x20` a fault word a row, `0x28` the
/// rows. A wave takes eight rows, four lanes a row.
pub fn join() -> String {
    let mut out = Source::new(
        "nano_rows_join_gfx1201_v1.s",
        "The normalized sum of two cards' parts of a token's experts, eight rows a wave.",
    );
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx2 s[14:15], s[0:1], 0x20
s_load_dword s16, s[0:1], 0x28
v_and_b32 v0, 31, v0
s_lshl_b32 s43, ttmp9, 3
v_lshrrev_b32 v5, 2, v0
s_waitcnt lgkmcnt(0)
v_or_b32 v5, s43, v5
v_cmpx_gt_u32 s16, v5
v_and_b32 v3, 3, v0
v_lshlrev_b32 v3, 4, v3
v_mul_u32_u24 v2, 3072, v5
v_add_nc_u32 v2, v2, v3
v_lshlrev_b32 v4, 2, v5
v_mov_b32 v14, 0
s_mov_b64 s[12:13], s[10:11]
s_mov_b64 s[48:49], s[8:9]",
    );
    const PARTS: usize = 8;
    let set = |of: usize| 80 + 8 * of as u32;
    let issue = |out: &mut Source, of: usize, group: usize| {
        for part in 0..2 {
            let v = set(of) + 4 * part;
            let plane = 4 + 2 * part;
            out.line(&format!(
                "global_load_dwordx4 v[{v}:{}], v2, s[{plane}:{}] offset:{}",
                v + 3,
                plane + 1,
                group * GROUP_BYTES
            ));
        }
    };
    for of in 0..PARTS {
        issue(&mut out, of, of);
    }
    out.line(&format!("s_mov_b32 s47, {}", LATENT / GROUP / PARTS));
    out.label(".Lwalk");
    for of in 0..PARTS {
        out.line(&format!("s_waitcnt vmcnt({})", 2 * (PARTS - 1)));
        for c in 0..4 {
            out.line(&format!(
                "v_add_f32 v{}, v{}, v{}",
                48 + c,
                set(of) + c,
                set(of) + 4 + c
            ));
        }
        out.line(&format!(
            "global_store_dwordx4 v2, v[48:51], s[8:9] offset:{}",
            of * GROUP_BYTES
        ));
        for c in 0..4 {
            out.line(&format!("v_mul_f32 v{0}, v{0}, v{0}", 48 + c));
        }
        chain(&mut out, 14, 48);
        issue(&mut out, of, of + PARTS);
    }
    let bytes = PARTS * GROUP_BYTES;
    for pair in [4, 6, 8] {
        out.line(&format!("s_add_u32 s{pair}, s{pair}, {bytes}"));
        out.line(&format!("s_addc_u32 s{0}, s{0}, 0", pair + 1));
    }
    ops(
        &mut out,
        "s_sub_u32 s47, s47, 1
s_cmp_lg_u32 s47, 0
s_cbranch_scc1 .Lwalk
s_waitcnt vmcnt(0)",
    );
    chained(&mut out, 14);
    fault(&mut out, 14, 14);
    normalize(&mut out, ".Lnorm", LATENT, 14, (48, 12), 2);
    out.line("s_endpgm");
    out.finish()
}

/// Scalar pairs of [`exp2`]: the shift, the cubic, and the table of 32 powers.
const SHIFT: u32 = 60;
const CUBIC: u32 = 62;
const POWERS: u32 = 68;

pub(super) fn exp2_constants(out: &mut Source) {
    let words: [u64; 4] = [
        (6_755_399_441_055_744_f64 / 32.).to_bits(),
        0x3fac_6af8_4b91_2394,
        0x3fce_bfce_50fa_c4f3,
        0x3fe6_2e42_ff0c_52d6,
    ];
    for (i, word) in words.into_iter().enumerate() {
        let s = SHIFT + 2 * i as u32;
        out.line(&format!("s_mov_b32 s{s}, {:#x}", word as u32));
        out.line(&format!("s_mov_b32 s{}, {:#x}", s + 1, (word >> 32) as u32));
    }
}

/// The C library's `exp2f` of a value no larger than zero, in its binary64 steps: 32 powers of two and a cubic between
/// them, rounded once. It takes twelve scratch registers from an even one on, and waits for every load.
fn exp2(out: &mut Source, result: u32, x: u32, scratch: u32) {
    let [d, whole, r, square, high, word] = [0, 2, 4, 6, 8, 10].map(|at| scratch + at);
    out.line(&format!("v_max_num_f32 v{result}, 0xc3200000, v{x}"));
    out.line(&format!("v_cvt_f64_f32 v[{d}:{}], v{result}", d + 1));
    split_exponent(out, (d, r), (word, result), whole);
    powered(out, result, (r, d), (word, result), [high, square]);
}

/// Splits the binary64 exponent of two `of`: a 32nd of a whole number, whose power is asked for in the pair `power` and in
/// `shift`, and the `rest`. `whole` is a scratch pair.
pub(super) fn split_exponent(
    out: &mut Source,
    (of, rest): (u32, u32),
    (power, shift): (u32, u32),
    whole: u32,
) {
    let pair = |v: u32| format!("v[{v}:{}]", v + 1);
    ops(
        out,
        &format!(
            "v_add_f64 {whole_}, {of}, {by}
v_and_b32 v{power}, 31, v{whole}
v_lshlrev_b32 v{power}, 3, v{power}
global_load_dwordx2 {power_}, v{power}, s[{POWERS}:{}]
v_lshlrev_b32 v{shift}, 15, v{whole}
v_add_f64 {whole_}, {whole_}, -{by}
v_add_f64 {rest}, {of}, -{whole_}",
            POWERS + 1,
            whole_ = pair(whole),
            of = pair(of),
            rest = pair(rest),
            power_ = pair(power),
            by = format!("s[{SHIFT}:{}]", SHIFT + 1),
        ),
    );
}

/// The FP32 power of two of an exponent that [`split_exponent`] took apart. It waits for every load and writes over the
/// pairs `sum` and `power`.
pub(super) fn powered(
    out: &mut Source,
    result: u32,
    (rest, sum): (u32, u32),
    (power, shift): (u32, u32),
    scratch: [u32; 2],
) {
    let pair = |v: u32| format!("v[{v}:{}]", v + 1);
    let scalar = |s: u32| format!("s[{s}:{}]", s + 1);
    let [high, square] = scratch.map(pair);
    ops(
        out,
        &format!(
            "v_fma_f64 {high}, {rest}, {c3}, {c2}
v_mul_f64 {square}, {rest}, {rest}
v_fma_f64 {sum}, {rest}, {c1}, 1.0
v_fma_f64 {sum}, {high}, {square}, {sum}
s_waitcnt vmcnt(0)
v_add_nc_u32 v{upper}, v{upper}, v{shift}
v_mul_f64 {sum}, {sum}, {power}
v_cvt_f32_f64 v{result}, {sum}",
            c3 = scalar(CUBIC),
            c2 = scalar(CUBIC + 2),
            c1 = scalar(CUBIC + 4),
            upper = power + 1,
            rest = pair(rest),
            sum = pair(sum),
            power = pair(power),
        ),
    );
}

/// **The fold of a row over the cards.** Arguments: `0x00` and `0x08` the first card's sums and marks, `0x10` and `0x18`
/// the second card's or zeros, `0x20` the heads, `0x28` the table of [`exp2`], `0x30` the token tiles of the heads or zero. A
/// wave is one head of a row.
pub fn fold() -> String {
    let mut out = Source::new(
        "nano_rows_fold_gfx1201_v1.s",
        "One head of a Nano attention row from the sums, peaks and masses of the cards.",
    );
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
s_load_dwordx2 s[72:73], s[0:1], 0x30
v_and_b32 v0, 31, v0
s_lshl_b32 s18, ttmp9, 10
s_lshl_b32 s17, ttmp9, 3
v_lshlrev_b32 v1, 5, v0
v_add_nc_u32 v1, s18, v1
v_mov_b32 v2, s17
v_mov_b32 v14, 0xff800000
v_mov_b32 v15, 0
v_mov_b32 v17, 0
s_waitcnt lgkmcnt(0)
s_mov_b64 s[68:69], s[14:15]
global_load_dwordx4 v[24:27], v1, s[4:5]
global_load_dwordx4 v[28:31], v1, s[4:5] offset:16
global_load_dwordx2 v[12:13], v2, s[6:7]",
    );
    for v in 32..48 {
        out.line(&format!("v_mov_b32 v{v}, 0"));
    }
    ops(
        &mut out,
        "s_cmp_eq_u64 s[8:9], 0
s_cbranch_scc1 .Lloaded
global_load_dwordx4 v[32:35], v1, s[8:9]
global_load_dwordx4 v[36:39], v1, s[8:9] offset:16
global_load_dwordx2 v[14:15], v2, s[10:11]",
    );
    out.label(".Lloaded");
    exp2_constants(&mut out);
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_max_num_f32 v20, v12, v14");
    for (mark, sums) in [(12, 24), (14, 32)] {
        out.line(&format!("v_sub_f32 v22, v{mark}, v20"));
        out.line(&format!("v_mul_f32 v22, {LOG2_E}, v22"));
        exp2(&mut out, 19, 22, 48);
        out.line(&format!("v_fma_f32 v17, v19, v{}, v17", mark + 1));
        for c in 0..8 {
            out.line(&format!(
                "v_fma_f32 v{0}, v19, v{1}, v{0}",
                40 + c,
                sums + c
            ));
        }
    }
    out.line("v_mov_b32 v18, 1.0");
    divide_f32(&mut out, 16, 18, 17, [3, 4, 5, 6, 7]);
    for c in 0..8 {
        out.line(&format!("v_mul_f32 v{0}, v{0}, v16", 40 + c));
    }
    ops(
        &mut out,
        &format!(
            "global_store_dwordx4 v1, v[40:43], s[12:13]
global_store_dwordx4 v1, v[44:47], s[12:13] offset:16
s_cmp_eq_u64 s[72:73], 0
s_cbranch_scc1 .Ldone
s_lshr_b32 s19, ttmp9, 4
v_lshlrev_b32 v3, 3, v0
s_lshr_b32 s20, ttmp9, 8
s_mul_i32 s20, s20, {}
s_and_b32 s21, ttmp9, 15
s_mul_i32 s21, s21, {}
s_add_u32 s20, s20, s21
s_add_u32 s72, s72, s20
s_addc_u32 s73, s73, 0",
            128 * WIDE_STEP_BYTES,
            8 * WIDE_STEP_BYTES
        ),
    );
    let coded = CodedColumns {
        values: 40,
        count: 8,
        scratch: 48,
        scalars: [20, 21],
    };
    coded.placed(&mut out, 3, "s19");
    coded.code(&mut out);
    coded.stored(&mut out, 72);
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}
