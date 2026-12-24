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

use super::nano_int8::{CodedColumns, WIDE_STEP_BYTES};
use super::nano_product::ops;
use super::sampling::divide_f32;
use crate::asm::Source;

/// Words of a residual row and of an expert's row.
const WIDTH: usize = 3072;
const LATENT: usize = 768;
/// Columns the four lanes of a row take side by side, and the bytes of them in one row and in the three streams.
const GROUP: usize = 16;
const GROUP_BYTES: usize = GROUP * 4;
const STREAM_GROUP: usize = 3 * GROUP_BYTES;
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

/// Registers of the streams' walk: the new streams, a row of 16 columns, and two sets of loads.
const NEW: u32 = 16;
const READ: u32 = 64;
const LOADED: u32 = 80;
const SET_WORDS: u32 = 80;

/// **The visit of the residual streams.** Arguments: `0x00` the streams, `0x08` the update, `0x10` a second addend of the
/// update or zero, `0x18` the read row, `0x20` a second read row or zero, `0x28` eighteen FP32 words (the nine
/// coefficients of the mix, three gains, three coefficients of each read), `0x30` and `0x38` the gains of the reads'
/// norms, `0x40` a fault word a row, `0x48` the rows, `0x4c` one where all three streams start as the update. A wave takes
/// eight rows, four lanes a row. Sixteen columns of the three streams of a row lie behind each other. What is ahead of a
/// row's last turn is read and not used, so every plane has a page behind it.
pub fn visit() -> String {
    let mut out = Source::new(
        "nano_rows_visit_gfx1201_v1.s",
        "The update of Nano's three residual streams and one or two normalized reads, eight rows a wave.",
    );
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx8 s[12:19], s[0:1], 0x20
s_load_dwordx4 s[20:23], s[0:1], 0x40
v_and_b32 v0, 31, v0
s_mov_b32 s42, ttmp9
s_waitcnt lgkmcnt(0)
s_load_dwordx16 s[24:39], s[14:15], 0x0
s_load_dwordx2 s[40:41], s[14:15], 0x40
s_lshl_b32 s43, s42, 3
v_lshrrev_b32 v5, 2, v0
v_or_b32 v5, s43, v5
v_cmpx_gt_u32 s22, v5
v_and_b32 v3, 3, v0
v_lshlrev_b32 v3, 4, v3
v_mul_u32_u24 v1, 36864, v5
v_add_nc_u32 v1, v1, v3
v_mul_u32_u24 v2, 12288, v5
v_add_nc_u32 v2, v2, v3
v_lshlrev_b32 v4, 2, v5
v_mov_b32 v14, 0
v_mov_b32 v15, 0",
    );
    ops(
        &mut out,
        "s_mov_b64 s[48:49], s[10:11]
s_mov_b64 s[50:51], s[12:13]
s_waitcnt lgkmcnt(0)
s_cmp_eq_u64 s[8:9], 0
s_cbranch_scc0 .Lboth",
    );
    walk_streams(&mut out, false);
    out.line("s_branch .Lread");
    out.label(".Lboth");
    walk_streams(&mut out, true);
    out.label(".Lread");
    out.line("s_waitcnt vmcnt(0)");
    chained(&mut out, 14);
    chained(&mut out, 15);
    fault(&mut out, 14, 20);
    fault(&mut out, 15, 20);
    normalize(&mut out, ".Lnorm", WIDTH, 14, (48, 16), 2);
    ops(
        &mut out,
        "s_cmp_eq_u64 s[50:51], 0
s_cbranch_scc1 .Ldone",
    );
    normalize(&mut out, ".Lsecond", WIDTH, 15, (50, 18), 2);
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

fn walk_streams(out: &mut Source, added: bool) {
    let name = if added { "both" } else { "one" };
    let issue = |out: &mut Source, set: u32, turn: usize| {
        let at = LOADED + SET_WORDS * set;
        for quad in 0..4 {
            for stream in 0..3 {
                let v = at + 16 * stream + 4 * quad;
                out.line(&format!(
                    "global_load_dwordx4 v[{v}:{}], v1, s[4:5] offset:{}",
                    v + 3,
                    (turn * TURN + quad as usize) * STREAM_GROUP + stream as usize * GROUP_BYTES
                ));
            }
        }
        for (plane, base) in [(48, 6), (64, 8)].into_iter().take(1 + usize::from(added)) {
            for quad in 0..4 {
                let v = at + plane + 4 * quad;
                out.line(&format!(
                    "global_load_dwordx4 v[{v}:{}], v2, s[{base}:{}] offset:{}",
                    v + 3,
                    base + 1,
                    (turn * TURN + quad as usize) * GROUP_BYTES
                ));
            }
        }
    };
    let loads = if added { 20 } else { 16 };
    issue(out, 0, 0);
    out.line(&format!("s_mov_b32 s47, {}", WIDTH / GROUP / TURN / 2));
    out.label(&format!(".Lwalk_{name}"));
    for turn in 0..2_u32 {
        issue(out, 1 - turn, turn as usize + 1);
        out.line(&format!("s_waitcnt vmcnt({loads})"));
        let at = LOADED + SET_WORDS * turn;
        let (update, second) = (at + 48, at + 64);
        if added {
            for c in 0..16 {
                out.line(&format!(
                    "v_add_f32 v{0}, v{0}, v{1}",
                    update + c,
                    second + c
                ));
            }
        }
        out.line("s_cmp_eq_u32 s23, 0");
        out.line(&format!("s_cbranch_scc1 .Lmix_{name}{turn}"));
        for stream in 0..3 {
            for c in 0..16 {
                out.line(&format!(
                    "v_mov_b32 v{}, v{}",
                    NEW + 16 * stream + c,
                    update + c
                ));
            }
        }
        out.line(&format!("s_branch .Lmixed_{name}{turn}"));
        out.label(&format!(".Lmix_{name}{turn}"));
        for stream in 0..3 {
            let new = NEW + 16 * stream;
            let mix = 24 + 3 * stream;
            for c in 0..16 {
                out.line(&format!("v_mul_f32 v{}, s{mix}, v{}", new + c, at + c));
            }
            for (factor, from) in [
                (mix + 1, at + 16),
                (mix + 2, at + 32),
                (33 + stream, update),
            ] {
                for c in 0..16 {
                    out.line(&format!(
                        "v_mul_f32 v{}, s{factor}, v{}",
                        READ + c,
                        from + c
                    ));
                }
                for c in 0..16 {
                    out.line(&format!("v_add_f32 v{0}, v{0}, v{1}", new + c, READ + c));
                }
            }
        }
        out.label(&format!(".Lmixed_{name}{turn}"));
        for quad in 0..4 {
            for stream in 0..3 {
                let v = NEW + 16 * stream + 4 * quad;
                out.line(&format!(
                    "global_store_dwordx4 v1, v[{v}:{}], s[4:5] offset:{}",
                    v + 3,
                    (turn as usize * TURN + quad as usize) * STREAM_GROUP
                        + stream as usize * GROUP_BYTES
                ));
            }
        }
        // the loaded streams are free now, and hold each term
        let read = |out: &mut Source, coefficients: u32, energy: u32, base: u32| {
            for c in 0..16 {
                out.line(&format!(
                    "v_mul_f32 v{}, s{coefficients}, v{}",
                    READ + c,
                    NEW + c
                ));
            }
            for stream in 1..3 {
                for c in 0..16 {
                    out.line(&format!(
                        "v_mul_f32 v{}, s{}, v{}",
                        at + c,
                        coefficients + stream,
                        NEW + 16 * stream + c
                    ));
                }
                for c in 0..16 {
                    out.line(&format!("v_add_f32 v{0}, v{0}, v{1}", READ + c, at + c));
                }
            }
            for c in 0..16 {
                out.line(&format!("v_mul_f32 v{}, v{1}, v{1}", at + c, READ + c));
            }
            for quad in 0..4 {
                let v = READ + 4 * quad;
                out.line(&format!(
                    "global_store_dwordx4 v2, v[{v}:{}], s[{base}:{}] offset:{}",
                    v + 3,
                    base + 1,
                    (turn as usize * TURN + quad as usize) * GROUP_BYTES
                ));
            }
            for quad in 0..4 {
                chain(out, energy, at + 4 * quad);
            }
        };
        read(out, 36, 14, 10);
        out.line("s_cmp_eq_u64 s[12:13], 0");
        out.line(&format!("s_cbranch_scc1 .Lnext_{name}{turn}"));
        read(out, 39, 15, 12);
        out.label(&format!(".Lnext_{name}{turn}"));
    }
    out.line(&format!("s_add_u32 s4, s4, {}", 2 * TURN * STREAM_GROUP));
    out.line("s_addc_u32 s5, s5, 0");
    out.line("s_cmp_eq_u64 s[12:13], 0");
    out.line("s_cselect_b32 s43, 0, 512");
    for (base, step) in [(6, "512"), (8, "512"), (10, "512"), (12, "s43")] {
        out.line(&format!("s_add_u32 s{base}, s{base}, {step}"));
        out.line(&format!("s_addc_u32 s{0}, s{0}, 0", base + 1));
    }
    ops(
        out,
        &format!(
            "s_sub_u32 s47, s47, 1
s_cmp_lg_u32 s47, 0
s_cbranch_scc1 .Lwalk_{name}"
        ),
    );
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
