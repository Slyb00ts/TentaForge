// =============================================================================
// File: nano_unsure.rs
// Description: NemoChonk Nano's recurrence on gfx1201 over rows that may be taken back: the convolution of a row behind the rows of its own pass, and the delta rule over the rows of a run, either of which leaves the seat's record as it is or takes the rows into it.
// Example: kernel-forge nano-unsure-delta backends/amd/asm/nano_unsure_delta_gfx1201_v1.s
// =============================================================================

//! A verify pass has several rows of a seat, and nobody knows yet how many of them stay. So its programs read the seat's
//! record and leave it alone, and the inputs of the recurrence stay on the card. Once it is known, the same programs take the
//! rows that stay from there into the record. They have no other input than the record and the rows, so the record then has the
//! bits of those rows alone.
//!
//! The arithmetic is that of one row a seat ([`super::nano_step`]), operation for operation.
//!
//! A program finds what it reads by a run of [`NANO_RUN`] bytes: `0x00` the address of the seat's record, then two words. For
//! [`mix`] a run is one row, and the words are its number among the rows of the pass and how many of them, right before it, are
//! the same seat's. For [`delta`] they are the first row and how many rows follow from there. A run of no rows does nothing.

use super::nano_product::ops;
use super::nano_recurrent::over_lanes;
use super::nano_sparse::lanes;
use super::nano_step::{NANO_STEP_HEAD_WAVES, row_and_unit, row_of};
use crate::asm::Source;

/// Bytes of a run.
pub const NANO_RUN: usize = 16;
/// Channels of a wave of [`mix`].
const CHANNELS: u32 = 128;
/// Values of one head a wave of [`delta`] steps.
const STEPPED: u32 = 4;

/// **The causal convolution of a row** with its SiLU, and the unit norm of a query or a key. Arguments: `0x00` the mixed and
/// `0x08` the projected rows, `0x10` the runs, `0x18` the taps, `0x20` the vectors of 128 channels a row and their magic
/// number, `0x28` how many of them, from the first, are normalized, `0x2c` where the layer's history begins in a record,
/// `0x30` zero for the mixed row, one for the history behind the row in its place. Workgroup `run * vectors + vector` is one
/// wave.
pub fn mix() -> String {
    let mut out = Source::new(
        "nano_unsure_mix_gfx1201_v1.s",
        "Nano's causal convolution of rows that may be taken back, over 128 channels a wave, or the history behind those that stay.",
    );
    const TAPS: u32 = 16;
    const WINDOW: u32 = 32;
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
s_load_dword s26, s[0:1], 0x30
v_and_b32 v0, 31, v0
s_waitcnt lgkmcnt(0)",
    );
    row_and_unit(&mut out, 16, 17, 12, 13);
    row_of(&mut out, 8, "s16", NANO_RUN, false);
    ops(
        &mut out,
        &format!(
            "s_load_dwordx4 s[20:23], s[8:9], 0x0
s_mul_i32 s19, s12, {0}
s_mul_i32 s18, s17, {0}
v_lshlrev_b32 v1, 4, v0
v_add_nc_u32 v1, s18, v1
v_lshlrev_b32 v2, 2, v1",
            CHANNELS * 4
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
s_addc_u32 s21, s21, 0",
    );
    row_of(&mut out, 4, "s22", "s19", false);
    row_of(&mut out, 6, "s22", "s19", false);
    out.line(&format!(
        "global_load_dwordx4 v[{}:{}], v1, s[6:7]",
        WINDOW + 12,
        WINDOW + 15
    ));
    lanes(&mut out, 40);
    out.comment("the three rows before it: of the pass, or of the history, which ends with the row before the run");
    for lag in 0..3 {
        let (v, base) = (WINDOW + 4 * lag, 48 + 2 * lag);
        ops(
            &mut out,
            &format!(
                "s_add_u32 s28, s23, {lag}
s_mul_i32 s29, s28, s19
s_add_u32 s32, s20, s29
s_addc_u32 s33, s21, 0
s_mul_i32 s29, s19, {}
s_sub_u32 s30, s6, s29
s_subb_u32 s31, s7, 0
s_cmp_ge_u32 s28, 3
s_cselect_b64 s[{base}:{1}], s[30:31], s[32:33]
global_load_dwordx4 v[{v}:{2}], v1, s[{base}:{1}]",
                3 - lag,
                base + 1,
                v + 3
            ),
        );
    }
    ops(
        &mut out,
        "s_waitcnt vmcnt(0)
s_cmp_lg_u32 s26, 0
s_cbranch_scc1 .Lhistory",
    );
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
    out.label(".Lhistory");
    for lag in 0..3 {
        let v = WINDOW + 4 * (lag + 1);
        out.line(&format!(
            "global_store_dwordx4 v1, v[{v}:{}], s[20:21]",
            v + 3
        ));
        if lag < 2 {
            out.line("s_add_u32 s20, s20, s19");
            out.line("s_addc_u32 s21, s21, 0");
        }
    }
    out.line("s_endpgm");
    out.finish()
}

/// **The delta rule over the rows of a run.** Arguments: `0x00` the mixed rows, `0x08` the rates, `0x10` the runs, `0x18` the
/// answers, `0x20` the card's heads, `0x24` the waves of a run and their magic number, `0x2c` where the layer's state begins in
/// a record, `0x30` zero for the answers, one for the state behind the last row in its place. Workgroup `run * waves + wave`
/// steps four values of one head, a lane four keys of each, and loads a row while it steps the one before.
pub fn delta() -> String {
    let mut out = Source::new(
        "nano_unsure_delta_gfx1201_v1.s",
        "Nano GDP over the rows of a run that may be taken back, or the state behind those that stay: four values of one head a wave.",
    );
    const SETS: u32 = 2;
    // of a row: three keys and the query, four values behind each key, the decay and three strengths
    const SET: u32 = 32;
    const KEYS: u32 = 48;
    const LOADS: u32 = 11;
    const DOT: u32 = 20;
    let state = |value: u32| 32 + 4 * value;
    let base = |set: u32| KEYS + SET * set;
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
s_load_dword s31, s[0:1], 0x30
v_and_b32 v0, 31, v0
s_waitcnt lgkmcnt(0)",
    );
    row_and_unit(&mut out, 16, 17, 13, 14);
    row_of(&mut out, 8, "s16", NANO_RUN, false);
    ops(
        &mut out,
        "s_load_dwordx4 s[20:23], s[8:9], 0x0
s_waitcnt lgkmcnt(0)
s_cmp_eq_u32 s23, 0
s_cbranch_scc1 .Ldone
s_add_u32 s20, s20, s15
s_addc_u32 s21, s21, 0",
    );
    out.comment("bytes of a row of mixed words s26, of rates s27 and of answers s28");
    for (to, base, bytes) in [(26, 4, 2816), (27, 6, 16), (28, 10, 256)] {
        out.line(&format!("s_mul_i32 s{to}, s12, {bytes}"));
        row_of(&mut out, base, "s22", format!("s{to}"), false);
    }
    out.comment("offsets in a row: the query's v2, the keys' v[3:5], the values' v[6:8], the rates' v[9:12], the state's v13, the answers' v14");
    ops(
        &mut out,
        "s_lshr_b32 s18, s17, 4
s_lshl_b32 s34, s17, 4
v_lshlrev_b32 v1, 4, v0
s_lshl_b32 s35, s18, 9
s_lshl_b32 s36, s12, 9
v_add_nc_u32 v2, s35, v1
v_add_nc_u32 v3, s36, v2
v_add_nc_u32 v4, s36, v3
v_add_nc_u32 v5, s36, v4
s_lshl_b32 s37, s12, 11
s_add_u32 s37, s37, s34
s_lshl_b32 s38, s12, 8
v_mov_b32 v6, s37
v_add_nc_u32 v7, s38, v6
v_add_nc_u32 v8, s38, v7
s_lshl_b32 s39, s18, 2
s_lshl_b32 s42, s12, 2
v_mov_b32 v9, s39
v_add_nc_u32 v10, s42, v9
v_add_nc_u32 v11, s42, v10
v_add_nc_u32 v12, s42, v11
s_lshl_b32 s43, s17, 11
v_add_nc_u32 v13, s43, v1
v_mov_b32 v14, s34
s_sub_u32 s29, s23, 1",
    );
    lanes(&mut out, 24);
    for value in 0..STEPPED {
        let v = state(value);
        out.line(&format!(
            "global_load_dwordx4 v[{v}:{}], v13, s[20:21] offset:{}",
            v + 3,
            512 * value
        ));
    }
    let issue = |out: &mut Source, set: u32| {
        let at = base(set);
        for (from, to) in [(3, at), (4, at + 4), (5, at + 8), (2, at + 12)] {
            out.line(&format!(
                "global_load_dwordx4 v[{to}:{}], v{from}, s[4:5]",
                to + 3
            ));
        }
        for i in 0..3 {
            let to = at + 16 + 4 * i;
            out.line(&format!(
                "global_load_dwordx4 v[{to}:{}], v{}, s[4:5]",
                to + 3,
                6 + i
            ));
        }
        for i in 0..4 {
            out.line(&format!(
                "global_load_dword v{}, v{}, s[6:7]",
                at + 28 + i,
                9 + i
            ));
        }
        out.comment("the next row, or the last one again");
        ops(
            out,
            "s_cmp_eq_u32 s29, 0
s_cselect_b32 s44, 0, s26
s_cselect_b32 s45, 0, s27
s_cselect_b32 s47, 0, 1
s_add_u32 s4, s4, s44
s_addc_u32 s5, s5, 0
s_add_u32 s6, s6, s45
s_addc_u32 s7, s7, 0
s_sub_u32 s29, s29, s47",
        );
    };
    for set in 0..SETS {
        issue(&mut out, set);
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
    out.label(".Lrow");
    for set in 0..SETS {
        let at = base(set);
        out.line(&format!("s_waitcnt vmcnt({})", LOADS * (SETS - 1)));
        out.line(&format!("v_mul_f32 v17, 0x3fb8aa3b, v{}", at + 28));
        out.line("v_exp_f32 v17, v17");
        for v in state(0)..state(STEPPED) {
            out.line(&format!("v_mul_f32 v{v}, v17, v{v}"));
        }
        for i in 0..3 {
            let key = at + 4 * i;
            dots(&mut out, key);
            for value in 0..STEPPED {
                let v = DOT + value;
                out.line(&format!(
                    "v_sub_f32 v{v}, v{}, v{v}",
                    at + 16 + 4 * i + value
                ));
            }
            for v in DOT..DOT + STEPPED {
                out.line(&format!("v_mul_f32 v{v}, v{}, v{v}", at + 29 + i));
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
        out.line("s_cmp_lg_u32 s31, 0");
        out.line(&format!("s_cbranch_scc1 .Lquiet{set}"));
        dots(&mut out, at + 12);
        for v in DOT..DOT + STEPPED {
            out.line(&format!("v_mul_f32 v{v}, 0x3db504f3, v{v}"));
        }
        ops(
            &mut out,
            &format!(
                "s_mov_b32 exec_lo, 1
global_store_dwordx4 v14, v[{DOT}:{}], s[10:11]
s_mov_b32 exec_lo, -1
s_add_u32 s10, s10, s28
s_addc_u32 s11, s11, 0",
                DOT + 3
            ),
        );
        out.label(&format!(".Lquiet{set}"));
        ops(
            &mut out,
            "s_sub_u32 s23, s23, 1
s_cmp_eq_u32 s23, 0
s_cbranch_scc1 .Lstepped",
        );
        issue(&mut out, set);
    }
    out.line("s_branch .Lrow");
    out.label(".Lstepped");
    ops(
        &mut out,
        "s_waitcnt vmcnt(0)
s_cmp_eq_u32 s31, 0
s_cbranch_scc1 .Ldone",
    );
    for value in 0..STEPPED {
        let v = state(value);
        out.line(&format!(
            "global_store_dwordx4 v13, v[{v}:{}], s[20:21] offset:{}",
            v + 3,
            512 * value
        ));
    }
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

const _: () = assert!(NANO_STEP_HEAD_WAVES * STEPPED as usize == 64);
