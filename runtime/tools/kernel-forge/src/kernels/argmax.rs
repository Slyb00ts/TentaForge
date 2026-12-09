// =============================================================================
// File: argmax.rs
// Description: The greedy selection a step ends with: the largest of a row of logits, and the lowest index among equals. One workgroup of eight waves, eight whole passes over the row in flight at once.
// Example: kernel-forge argmax backends/amd/asm/f32_argmax_gfx1201_v1.s
// =============================================================================

use crate::asm::Source;

/// Threads of the one workgroup this runs as. The row it scans is a vocabulary — a quarter of a
/// million logits for the larger of the two models here — and the shape this replaced was a single
/// wave taking one four-byte load at a time and waiting on each: `248320 / 32` loads, every one of
/// them a full memory round trip. It measured **`1.36 ms` a token**, which was `3.9%` of a
/// continuation, found by shortening the scan and watching `28.03 -> 29.15 t/s`.
const THREADS: usize = 256;
/// Whole passes over the row in flight before any of them is waited on. Four elements a thread a
/// pass, so a turn covers `THREADS * 4 * UNROLL` and the round trips go from one per thousand
/// elements to one per eight thousand.
const UNROLL: usize = 8;
/// **The greedy pick's threads**: four times the selection's. The pick runs after every step's head, alone on the
/// card, and one workgroup's scan of a quarter of a million logits is bound by its round trips: Qwen4-35B-A3B
/// measured it at 257 µs a token on 256 threads. The answer is the same for any thread count: the fold keeps the
/// lowest-index maximum whatever order it meets the elements in, and the count is a sum of integers.
const GREEDY_PICK_THREADS: usize = 1_024;
/// Where a turn's passes land. Eight passes of four elements is thirty-two registers.
const BANK: u32 = 16;

/// The running best, as a value and the index it came from.
const BEST: u32 = 2;
const BEST_INDEX: u32 = 3;

/// **The order this settles ties in is the answer's identity, not a detail.** The pass it replaces
/// took a candidate when it was strictly larger, or equal and from a lower index, so the token it
/// named was the first of any tie. Every fold here — a thread's own four elements, the lanes of a
/// wave, and the waves of the workgroup — applies the same rule, and the rule is associative, so the
/// answer is the lowest-index maximum of the whole row whatever order the folds happen in.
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

/// **The greedy pick's record** (ADR-0063, ABI 32 group 33): the same selection, and beside the word
/// it writes, a sixteen-byte record of the pick — the token, the count of elements above negative
/// infinity, the value's bits and a zero word — so a step whose host wants only the pick reads
/// sixteen bytes instead of the row.
///
/// The count rides the same loads: every element the fold sees is compared with negative infinity
/// (`-inf < x`, false for a `NaN` and for negative infinity itself) and the lanes' counts are summed
/// over the same permutation network and the same local memory the fold crosses, so the record is
/// `GreedyPickRepr::of_row` of the row: the value is the element at the token (the lowest index
/// holding the largest value is the first the fold `v > best ? v : best` keeps), negative infinity
/// and `u32::MAX` when no element held a number.
const COUNT: u32 = 48;
const NEGATIVE_INFINITY: u32 = 49;
const COUNT_STEP: u32 = 50;
/// The record, four consecutive registers for one store.
const RECORD: u32 = 52;

fn count_above(out: &mut Source, value: u32) {
    out.line(&format!(
        "v_cmp_lt_f32_e32 vcc_lo, v{NEGATIVE_INFINITY}, v{value}"
    ));
    out.line(&format!("v_cndmask_b32_e64 v{COUNT_STEP}, 0, 1, vcc_lo"));
    out.line(&format!("v_add_u32 v{COUNT}, v{COUNT}, v{COUNT_STEP}"));
}

pub fn write() -> String {
    write_variant(false)
}

/// The pick variant: [`write`]'s program, its selection word unchanged, and the record at the
/// fourth argument.
pub fn write_pick() -> String {
    write_variant(true)
}

fn write_variant(pick: bool) -> String {
    let threads = if pick { GREEDY_PICK_THREADS } else { THREADS };
    let (waves, block) = (threads / 32, threads * 4);
    let mut out = if pick {
        Source::new(
            "f32_argmax_pick_gfx1201_v1.s",
            "Project-owned gfx1201 greedy pick over a row of logits: the argmax program's selection word, and a sixteen-byte record of the token, the count of elements above negative infinity and the value (ADR-0063).",
        )
    } else {
        Source::new(
            "f32_argmax_gfx1201_v1.s",
            "Project-owned gfx1201 greedy selection over a row of logits: one workgroup of eight waves, four elements a thread a pass and eight passes in flight, the largest value and the lowest index among equals.",
        )
    };
    out.comment("s[4:5] where the chosen index goes, s[6:7] the logits, s8 how many there are");
    if pick {
        out.comment("s[10:11] the record, moved to s[20:21] before s10 counts the turns");
    }
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_waitcnt lgkmcnt(0)");
    if pick {
        out.line("s_mov_b64 s[20:21], s[10:11]");
        out.line(&format!("v_mov_b32 v{COUNT}, 0"));
        out.line(&format!("v_mov_b32 v{NEGATIVE_INFINITY}, 0xff800000"));
    }
    out.line(&format!("v_mov_b32 v{BEST}, 0xff800000"));
    out.line(&format!("v_mov_b32 v{BEST_INDEX}, 0xffffffff"));
    out.comment("this thread's four consecutive elements inside a pass");
    out.line("v_lshlrev_b32 v1, 2, v0");
    out.line("s_mov_b32 s10, 0");

    out.comment(
        "Eight passes a turn, all in flight before any is waited on. What the row has left",
    );
    out.comment("over when it is not a whole turn goes through the masked body below.");
    out.label(".Lturn");
    out.line(&format!("s_add_u32 s12, s10, {}", UNROLL * block));
    out.line("s_cmp_gt_u32 s12, s8");
    out.line("s_cbranch_scc1 .Ltail");
    for pass in 0..UNROLL {
        out.line("v_add_u32 v4, s10, v1");
        out.line(&format!("v_add_u32 v4, {}, v4", pass * block));
        out.line("v_lshlrev_b32 v4, 2, v4");
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v4, s[6:7]",
            BANK + pass as u32 * 4,
            BANK + pass as u32 * 4 + 3
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    for pass in 0..UNROLL {
        out.line("v_add_u32 v5, s10, v1");
        out.line(&format!("v_add_u32 v5, {}, v5", pass * block));
        for element in 0..4u32 {
            let value = BANK + pass as u32 * 4 + element;
            if element == 0 {
                select_best(&mut out, value, 5);
            } else {
                out.line(&format!("v_add_u32 v6, {element}, v5"));
                select_best(&mut out, value, 6);
            }
            if pick {
                count_above(&mut out, value);
            }
        }
    }
    out.line(&format!("s_add_u32 s10, s10, {}", UNROLL * block));
    out.line("s_branch .Lturn");

    out.comment("one element a thread, and only where the row still has one");
    out.label(".Ltail");
    out.line("s_cmp_ge_u32 s10, s8");
    out.line("s_cbranch_scc1 .Lwave");
    out.line("v_add_u32 v5, s10, v0");
    out.line("v_cmp_lt_u32 vcc_lo, v5, s8");
    out.line("s_mov_b32 s14, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("v_lshlrev_b32 v4, 2, v5");
    out.line("global_load_dword v7, v4, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    select_best(&mut out, 7, 5);
    if pick {
        count_above(&mut out, 7);
    }
    out.line("s_mov_b32 exec_lo, s14");
    out.line(&format!("s_add_u32 s10, s10, {threads}"));
    out.line("s_cmp_lt_u32 s10, s8");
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
        if pick {
            // every step pairs each lane with one outside its group, so a sum is a sum
            out.line(&format!("v_mov_b32 v14, v{COUNT} {step}"));
            out.line(&format!("v_add_u32 v{COUNT}, v{COUNT}, v14"));
        }
    }
    out.line(&format!("v_permlanex16_b32 v14, v{BEST}, 0, 0"));
    out.line(&format!("v_permlanex16_b32 v15, v{BEST_INDEX}, 0, 0"));
    select_best(&mut out, 14, 15);
    if pick {
        out.line(&format!("v_permlanex16_b32 v14, v{COUNT}, 0, 0"));
        out.line(&format!("v_add_u32 v{COUNT}, v{COUNT}, v14"));
    }

    out.comment("then across the waves, each leaving its pair in local memory");
    out.line("v_lshrrev_b32 v8, 5, v0");
    out.line("v_and_b32 v9, 31, v0");
    out.line("v_lshlrev_b32 v10, 3, v8");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v9");
    out.line("s_mov_b32 s14, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line(&format!("ds_store_b64 v10, v[{BEST}:{BEST_INDEX}]"));
    if pick {
        out.comment("and its count after the eight pairs");
        out.line("v_lshlrev_b32 v10, 2, v8");
        out.line(&format!("ds_store_b32 v10, v{COUNT} offset:{}", waves * 8));
    }
    out.line("s_mov_b32 exec_lo, s14");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line(&format!("v_mov_b32 v{BEST}, 0xff800000"));
    out.line(&format!("v_mov_b32 v{BEST_INDEX}, 0xffffffff"));
    out.line("v_mov_b32 v11, 0");
    for wave in 0..waves {
        out.line(&format!("ds_load_b64 v[12:13], v11 offset:{}", wave * 8));
        out.line("s_waitcnt lgkmcnt(0)");
        select_best(&mut out, 12, 13);
    }
    if pick {
        out.line(&format!("v_mov_b32 v{COUNT}, 0"));
        for wave in 0..waves {
            out.line(&format!(
                "ds_load_b32 v12, v11 offset:{}",
                waves * 8 + wave * 4
            ));
            out.line("s_waitcnt lgkmcnt(0)");
            out.line(&format!("v_add_u32 v{COUNT}, v{COUNT}, v12"));
        }
    }

    out.comment("one thread writes the index it settled on");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v0");
    out.line("s_and_saveexec_b32 s14, vcc_lo");
    out.line("v_mov_b32 v4, 0");
    out.line(&format!("global_store_dword v4, v{BEST_INDEX}, s[4:5]"));
    if pick {
        out.comment("and the record: the token, the count, the value, a zero word");
        out.line(&format!("v_mov_b32 v{}, v{BEST_INDEX}", RECORD));
        out.line(&format!("v_mov_b32 v{}, v{COUNT}", RECORD + 1));
        out.line(&format!("v_mov_b32 v{}, v{BEST}", RECORD + 2));
        out.line(&format!("v_mov_b32 v{}, 0", RECORD + 3));
        out.line(&format!(
            "global_store_dwordx4 v4, v[{}:{}], s[20:21]",
            RECORD,
            RECORD + 3
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_mov_b32 exec_lo, s14");
    out.line("s_endpgm");
    out.finish()
}
