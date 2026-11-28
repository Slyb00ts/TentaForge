// =============================================================================
// File: top_k.rs
// Description: The sixteen largest logits of each row and their indices, largest first and the lower index first among equals: what the DFlash 2 candidate selector rescores (TF-P02-095). One workgroup of eight waves a row, sixteen rounds, each the argmax of what the previous rounds left.
// Example: kernel-forge top16 backends/amd/asm/f32_top16_gfx1201_v1.s
// =============================================================================

use crate::asm::Source;

/// Threads of the workgroup a row runs as.
const THREADS: usize = 256;
const WAVES: usize = THREADS / 32;
/// Whole passes over the row in flight before any is waited on, as in the argmax.
const UNROLL: usize = 8;
const BLOCK: usize = THREADS * 4;
/// Where a turn's passes land: eight passes of four elements.
const BANK: u32 = 16;
/// The candidates a row answers.
pub const K: usize = 16;

/// The running best of this round, as a value and the index it came from.
const BEST: u32 = 2;
const BEST_INDEX: u32 = 3;
/// The previous round's answer, the same in every lane: what this round must come after.
const PREVIOUS: u32 = 50;
const PREVIOUS_INDEX: u32 = 51;
/// **The resident form's own best of each thread** (TF-P02-095 S28): the first of the thread's
/// elements in the order that no round has answered yet. A round's answer is the first unanswered
/// element of the whole row, so it is some thread's own best, and only that thread's own best
/// changes: it alone scans its elements again, where every thread used to scan all of its
/// elements every round. The answers are the same sixteen.
const OWN: u32 = 52;
const OWN_INDEX: u32 = 53;

/// **One total order, the argmax's.** `(v, i)` comes before `(w, j)` when `v > w`, or `v == w` and
/// `i < j`. Round `r` answers the first element of the row, in that order, that comes after round
/// `r - 1`'s answer, so the sixteen answers are the first sixteen elements of the row sorted by it:
/// the largest sixteen, ties settled toward the lower index exactly as the greedy argmax settles
/// them. Not-a-number compares false everywhere and is never chosen.
///
/// `s16` ends holding the lanes where `(value, index)` both comes after the previous answer and
/// before the lane's best, which is when the lane takes it.
fn select_eligible(out: &mut Source, value: u32, index: u32) {
    // After the previous answer: v < pv, or v == pv and i > pi.
    out.line(&format!("v_cmp_gt_f32_e32 vcc_lo, v{PREVIOUS}, v{value}"));
    out.line("s_mov_b32 s18, vcc_lo");
    out.line(&format!("v_cmp_eq_f32_e32 vcc_lo, v{PREVIOUS}, v{value}"));
    out.line("s_mov_b32 s19, vcc_lo");
    out.line(&format!(
        "v_cmp_lt_u32_e32 vcc_lo, v{PREVIOUS_INDEX}, v{index}"
    ));
    out.line("s_and_b32 s19, s19, vcc_lo");
    out.line("s_or_b32 s18, s18, s19");
    // Before the best: v > bv, or v == bv and i < bi.
    out.line(&format!("v_cmp_lt_f32_e32 vcc_lo, v{BEST}, v{value}"));
    out.line("s_mov_b32 s16, vcc_lo");
    out.line(&format!("v_cmp_eq_f32_e32 vcc_lo, v{BEST}, v{value}"));
    out.line("s_mov_b32 s17, vcc_lo");
    out.line(&format!("v_cmp_gt_u32_e32 vcc_lo, v{BEST_INDEX}, v{index}"));
    out.line("s_and_b32 s17, s17, vcc_lo");
    out.line("s_or_b32 s16, s16, s17");
    out.line("s_and_b32 s16, s16, s18");
    out.line(&format!(
        "v_cndmask_b32_e64 v{BEST}, v{BEST}, v{value}, s16"
    ));
    out.line(&format!(
        "v_cndmask_b32_e64 v{BEST_INDEX}, v{BEST_INDEX}, v{index}, s16"
    ));
}

/// The fold of two candidates that are both already eligible: the argmax's own rule.
fn select_best(out: &mut Source, value: u32, index: u32) {
    out.line(&format!("v_cmp_lt_f32_e32 vcc_lo, v{BEST}, v{value}"));
    out.line("s_mov_b32 s16, vcc_lo");
    out.line(&format!("v_cmp_eq_f32_e32 vcc_lo, v{BEST}, v{value}"));
    out.line("s_mov_b32 s17, vcc_lo");
    out.line(&format!("v_cmp_gt_u32_e32 vcc_lo, v{BEST_INDEX}, v{index}"));
    out.line("s_and_b32 s17, s17, vcc_lo");
    out.line("s_or_b32 s16, s16, s17");
    out.line(&format!(
        "v_cndmask_b32_e64 v{BEST}, v{BEST}, v{value}, s16"
    ));
    out.line(&format!(
        "v_cndmask_b32_e64 v{BEST_INDEX}, v{BEST_INDEX}, v{index}, s16"
    ));
}

/// The longest row the resident form holds in registers: eight passes of four elements a thread.
pub const RESIDENT_ELEMENTS: usize = UNROLL * BLOCK;

/// Arguments: `0x00` the indices out (`u32 [rows, 16]`), `0x08` the values out (`f32 [rows, 16]`),
/// `0x10` the logits (`f32`, a row every `stride` elements), `0x18` the elements of a row, `0x1c`
/// the row stride in elements. One workgroup a row.
///
/// **Two forms, one answer.** A row of at most [`RESIDENT_ELEMENTS`] elements, a whole number of
/// four, is loaded into registers once (the lanes past the row hold not-a-number, which is never
/// chosen) and the sixteen rounds scan the registers; a longer row is streamed from memory every
/// round. The host cuts a vocabulary row into slices the resident form takes, then takes the top
/// sixteen of the slices' candidates the same way: the order is total, so the first sixteen of the
/// candidates are the first sixteen of the row.
pub fn write() -> String {
    let mut out = Source::new(
        "f32_top16_gfx1201_v1.s",
        "Project-owned gfx1201 top sixteen of a row of logits: one workgroup of eight waves a row, sixteen rounds each the largest value after the previous round's answer, the lower index first among equals.",
    );
    out.comment("s[4:5] indices out, s[6:7] values out, s[8:9] logits, s10 count, s11 stride");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("this workgroup's row: the logits at row * stride, the answers at row * 16");
    out.line("s_mov_b32 s28, ttmp9");
    out.line("s_mul_i32 s12, s28, s11");
    out.line("s_mul_hi_u32 s13, s28, s11");
    out.line("s_lshl_b64 s[12:13], s[12:13], 2");
    out.line("s_add_u32 s8, s8, s12");
    out.line("s_addc_u32 s9, s9, s13");
    out.line(&format!("s_mul_i32 s12, s28, {}", K * 4));
    out.line("s_add_u32 s4, s4, s12");
    out.line("s_addc_u32 s5, s5, 0");
    out.line("s_add_u32 s6, s6, s12");
    out.line("s_addc_u32 s7, s7, 0");
    out.comment("before the first round everything comes after the answer: +infinity, index -1");
    out.line(&format!("v_mov_b32 v{PREVIOUS}, 0x7f800000"));
    out.line(&format!("v_mov_b32 v{PREVIOUS_INDEX}, 0xffffffff"));
    out.comment("this thread's four consecutive elements inside a pass");
    out.line("v_lshlrev_b32 v1, 2, v0");
    out.line("s_mov_b32 s20, 0");
    out.line("s_mov_b32 s21, 0");
    out.line(&format!("s_cmp_gt_u32 s10, {RESIDENT_ELEMENTS}"));
    out.line("s_cbranch_scc1 .Lround");

    out.comment("the resident form: the whole row in the bank, the lanes past it not a number");
    out.line("s_mov_b32 s21, 1");
    for register in BANK..BANK + (UNROLL * 4) as u32 {
        out.line(&format!("v_mov_b32 v{register}, 0x7fc00000"));
    }
    for pass in 0..UNROLL {
        out.line(&format!("v_add_u32 v4, {}, v1", pass * BLOCK));
        out.line("v_cmp_lt_u32 vcc_lo, v4, s10");
        out.line("s_and_saveexec_b32 s14, vcc_lo");
        out.line("v_lshlrev_b32 v4, 2, v4");
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v4, s[8:9]",
            BANK + pass as u32 * 4,
            BANK + pass as u32 * 4 + 3
        ));
        out.line("s_mov_b32 exec_lo, s14");
    }
    out.line("s_waitcnt vmcnt(0)");
    out.comment("every thread's own best before the first round");
    out.line("s_mov_b32 s14, exec_lo");
    out.line("s_branch .Lrescan");
    out.comment(
        "the next round of the resident form: only the thread that held the answer scans again",
    );
    out.label(".Lresident");
    out.line(&format!("v_cmp_eq_f32_e32 vcc_lo, v{OWN}, v{PREVIOUS}"));
    out.line("s_mov_b32 s19, vcc_lo");
    out.line(&format!(
        "v_cmp_eq_u32_e32 vcc_lo, v{OWN_INDEX}, v{PREVIOUS_INDEX}"
    ));
    out.line("s_and_b32 s19, s19, vcc_lo");
    out.line("s_mov_b32 s14, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, s19");
    out.line("s_cbranch_execz .Lscanned");
    out.label(".Lrescan");
    out.line(&format!("v_mov_b32 v{BEST}, 0xff800000"));
    out.line(&format!("v_mov_b32 v{BEST_INDEX}, 0xffffffff"));
    for pass in 0..UNROLL {
        out.line(&format!("v_add_u32 v5, {}, v1", pass * BLOCK));
        for element in 0..4u32 {
            let value = BANK + pass as u32 * 4 + element;
            if element == 0 {
                select_eligible(&mut out, value, 5);
            } else {
                out.line(&format!("v_add_u32 v6, {element}, v5"));
                select_eligible(&mut out, value, 6);
            }
        }
    }
    out.line(&format!("v_mov_b32 v{OWN}, v{BEST}"));
    out.line(&format!("v_mov_b32 v{OWN_INDEX}, v{BEST_INDEX}"));
    out.label(".Lscanned");
    out.line("s_mov_b32 exec_lo, s14");
    out.line(&format!("v_mov_b32 v{BEST}, v{OWN}"));
    out.line(&format!("v_mov_b32 v{BEST_INDEX}, v{OWN_INDEX}"));
    out.line("s_branch .Lwave");

    out.comment("the streamed form: every round reads the row again");
    out.label(".Lround");
    out.line(&format!("v_mov_b32 v{BEST}, 0xff800000"));
    out.line(&format!("v_mov_b32 v{BEST_INDEX}, 0xffffffff"));
    out.line("s_mov_b32 s12, 0");
    out.label(".Lturn");
    out.line(&format!("s_add_u32 s13, s12, {}", UNROLL * BLOCK));
    out.line("s_cmp_gt_u32 s13, s10");
    out.line("s_cbranch_scc1 .Ltail");
    for pass in 0..UNROLL {
        out.line("v_add_u32 v4, s12, v1");
        out.line(&format!("v_add_u32 v4, {}, v4", pass * BLOCK));
        out.line("v_lshlrev_b32 v4, 2, v4");
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v4, s[8:9]",
            BANK + pass as u32 * 4,
            BANK + pass as u32 * 4 + 3
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    for pass in 0..UNROLL {
        out.line("v_add_u32 v5, s12, v1");
        out.line(&format!("v_add_u32 v5, {}, v5", pass * BLOCK));
        for element in 0..4u32 {
            let value = BANK + pass as u32 * 4 + element;
            if element == 0 {
                select_eligible(&mut out, value, 5);
            } else {
                out.line(&format!("v_add_u32 v6, {element}, v5"));
                select_eligible(&mut out, value, 6);
            }
        }
    }
    out.line(&format!("s_add_u32 s12, s12, {}", UNROLL * BLOCK));
    out.line("s_branch .Lturn");

    out.comment("one element a thread, and only where the row still has one");
    out.label(".Ltail");
    out.line("s_cmp_ge_u32 s12, s10");
    out.line("s_cbranch_scc1 .Lwave");
    out.line("v_add_u32 v5, s12, v0");
    out.line("v_cmp_lt_u32 vcc_lo, v5, s10");
    out.line("s_mov_b32 s14, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("v_lshlrev_b32 v4, 2, v5");
    out.line("global_load_dword v7, v4, s[8:9]");
    out.line("s_waitcnt vmcnt(0)");
    select_eligible(&mut out, 7, 5);
    out.line("s_mov_b32 exec_lo, s14");
    out.line(&format!("s_add_u32 s12, s12, {THREADS}"));
    out.line("s_cmp_lt_u32 s12, s10");
    out.line("s_cbranch_scc1 .Ltail");

    out.comment("across the lanes of the wave, over the whole permutation network");
    out.label(".Lwave");
    for step in [
        "quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf",
        "quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf",
        "row_half_mirror row_mask:0xf bank_mask:0xf",
        "row_mirror row_mask:0xf bank_mask:0xf",
    ] {
        out.line(&format!("v_mov_b32 v14, v{BEST} {step}"));
        out.line(&format!("v_mov_b32 v15, v{BEST_INDEX} {step}"));
        select_best(&mut out, 14, 15);
    }
    out.line(&format!("v_permlanex16_b32 v14, v{BEST}, 0, 0"));
    out.line(&format!("v_permlanex16_b32 v15, v{BEST_INDEX}, 0, 0"));
    select_best(&mut out, 14, 15);

    out.comment("then across the waves: every thread folds every wave's pair, so all agree");
    out.line("v_lshrrev_b32 v8, 5, v0");
    out.line("v_and_b32 v9, 31, v0");
    out.line("v_lshlrev_b32 v10, 3, v8");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v9");
    out.line("s_mov_b32 s14, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line(&format!("ds_store_b64 v10, v[{BEST}:{BEST_INDEX}]"));
    out.line("s_mov_b32 exec_lo, s14");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line(&format!("v_mov_b32 v{BEST}, 0xff800000"));
    out.line(&format!("v_mov_b32 v{BEST_INDEX}, 0xffffffff"));
    out.line("v_mov_b32 v11, 0");
    for wave in 0..WAVES {
        out.line(&format!("ds_load_b64 v[12:13], v11 offset:{}", wave * 8));
        out.line("s_waitcnt lgkmcnt(0)");
        select_best(&mut out, 12, 13);
    }
    out.comment("every wave has read the pairs before any writes the next round's");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");

    out.comment("one thread writes this round's answer");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v0");
    out.line("s_and_saveexec_b32 s14, vcc_lo");
    out.line("s_lshl_b32 s15, s20, 2");
    out.line("v_mov_b32 v4, s15");
    out.line(&format!("global_store_dword v4, v{BEST_INDEX}, s[4:5]"));
    out.line(&format!("global_store_dword v4, v{BEST}, s[6:7]"));
    out.line("s_mov_b32 exec_lo, s14");
    out.line(&format!("v_mov_b32 v{PREVIOUS}, v{BEST}"));
    out.line(&format!("v_mov_b32 v{PREVIOUS_INDEX}, v{BEST_INDEX}"));
    out.line("s_add_u32 s20, s20, 1");
    out.line(&format!("s_cmp_ge_u32 s20, {K}"));
    out.line("s_cbranch_scc1 .Ldone");
    out.line("s_cmp_eq_u32 s21, 0");
    out.line("s_cbranch_scc1 .Lround");
    out.line("s_branch .Lresident");
    out.label(".Ldone");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}
