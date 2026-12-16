// =============================================================================
// File: delta_chunked.rs
// Description: The gated delta rule in its chunked form. The per-token form reads and writes the whole state for every token, which is where a prompt spends most of its time; this one touches the state three times for a group of sixteen tokens and does everything between against two gram matrices of the group in workgroup memory.
// Example: kernel-forge delta-chunked backends/amd/asm/delta_chunked_gfx1201_v1.s
// =============================================================================

use crate::asm::{LOG2E, Source};

/// Tokens in one group. The state is touched once per group rather than once per token.
const GROUP: usize = 16;
/// Workgroups a head is cut into. The state's value dimension divides cleanly and nothing in a
/// group crosses it, so two workgroups answer a head instead of one. Four was measured and is far
/// worse — `29 -> 67 ms` a chunk — because what the split duplicates is the group's two gram
/// matrices and the reads that feed them.
pub(crate) const SPLIT: usize = 2;
/// Value elements one workgroup answers.
const VALUES: usize = 128 / SPLIT;
/// Values one thread answers at once.
///
/// This is the only lever on what this pass costs. Its projection and its carry each read the
/// whole group's keys and queries out of workgroup memory once per state element a thread holds,
/// and every thread that answers a different value of the same slice reads the same thing, so the
/// traffic is the useful data times the number of values sharing a slice. Answering two values
/// with one thread halves the elements a thread holds and therefore halves the reads, while the
/// multiplies — which the ablation below shows cost nothing — stay where they were.
///
/// Measured on this model, with one value a thread: the projection with its multiplies removed and
/// its reads kept costs `28.8 ms` a chunk, and with its reads removed and its multiplies kept it
/// costs `15.8 ms`. Staging four elements ahead instead of two was measured at `1281 -> 1273 t/s`,
/// which is what says the reads are bandwidth and not latency.
const PAIR: usize = 2;
/// Threads that share a value pair, each holding its own slice of the state row.
const LANES: usize = 128 / (VALUES / PAIR);
/// State width, which is also the width of a recurrence head and the thread count.
const WIDTH: usize = 128;
/// State elements one thread holds of each of its values.
const SLICE: usize = WIDTH / LANES;
const ROW_BYTES: usize = WIDTH * 4;
/// The bytes of one lane's slice of the staged group, padded by one read's width. The four lanes
/// of a value pair read the same element of their own slices at once; unpadded, the slices begin
/// `2,048` bytes apart, a whole number of turns of the workgroup memory's banks, so every staged
/// read of the projection and the carry met itself four times in the same banks. The pad puts the
/// four lanes on four different groups of banks, and nothing but addresses moves.
const SLICE_STRIDE: usize = SLICE * GROUP * 4 + 16;
/// One staged operand of the group, every lane's padded slice.
const STAGED_BYTES: usize = LANES * SLICE_STRIDE;

const KEYS: usize = 0;
const QUERIES: usize = KEYS + STAGED_BYTES;
const CROSS_KEY: usize = QUERIES + STAGED_BYTES;
const CROSS_QUERY: usize = CROSS_KEY + GROUP * GROUP * 4;
const CUMULATIVE: usize = CROSS_QUERY + GROUP * GROUP * 4;
const STRENGTH: usize = CUMULATIVE + GROUP * 4;
pub const GROUP_SEGMENT: usize = STRENGTH + GROUP * 4;

/// The four group quantities, one element of each per value a thread answers.
const W: usize = 8;
const P: usize = W + PAIR * GROUP;
const D: usize = P + PAIR * GROUP;
const O: usize = D + PAIR * GROUP;
const TMP: usize = O + PAIR * GROUP;

/// Where the projection and the carry keep the group they are multiplying, and the two state runs
/// they read. The second value's run is exactly one row past the first, so it is an offset on the
/// instruction rather than an address of its own.
const BANKS: [usize; 2] = [TMP + 8, TMP + 48];
const STATE: [[usize; 2]; 2] = [[TMP + 2, TMP + 40], [TMP + 80, TMP + 84]];
const ADDRESS: usize = TMP;
const STAGED: usize = TMP + 1;
const SCRATCH: usize = TMP + 6;
const STAGE_ADDRESS: usize = TMP + 7;

/// What the solve reads before it starts: the group's values, the exponential of its running
/// decay, its write strengths and the query gram row of the token being solved. The key gram row
/// of that token lands in the sixteen scratch registers below them, which nothing else holds by
/// then.
const VALUE: usize = TMP + 8;
const DECAY: usize = VALUE + PAIR * GROUP;
const WRITE: usize = DECAY + GROUP;
const CROSS_ROW: usize = WRITE + GROUP;
const CROSS: usize = CROSS_ROW + GROUP;
pub const REGISTERS: usize = CROSS + GROUP;

/// The byte offset from one value's state run to the next one this thread answers.
const NEXT_VALUE: usize = ROW_BYTES;

pub fn write() -> String {
    let mut out = Source::new(
        "delta_chunked_gfx1201_v1.s",
        "Project-owned gfx1201 gated delta rule in chunked form, two workgroups per recurrence head and two values per thread. The state is read twice and written once for a group of sixteen tokens, and everything between is two gram matrices of the group against itself in workgroup memory. That is what takes a prompt off the per-token form, which reads and writes the whole state for every token it sees.",
    );
    // The two budgets this program is written against, carried into the source rather than
    // remembered beside it: the backend declares the same group segment for `DeltaChunked`, and a
    // register count above the wave's allocation would cost occupancy silently.
    out.comment(&format!(
        "workgroup memory {GROUP_SEGMENT} bytes, {REGISTERS} registers a thread"
    ));
    // s[4:5] out, s[6:7] state, s[8:9] query, s[12:13] key, s[14:15] value, s[16:17] gate,
    // s[18:19] strength, s28 key heads, s29 tokens, s30 source stride, s31 output stride,
    // s32 coefficient stride
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_load_dwordx4 s[16:19], s[0:1], 0x30");
    out.line("s_load_dwordx4 s[28:31], s[0:1], 0x40");
    out.line("s_load_dword s32, s[0:1], 0x50");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line(&format!(
        "s_lshr_b32 s20, ttmp9, {}",
        SPLIT.trailing_zeros()
    ));
    out.line(&format!("s_and_b32 s38, ttmp9, {}", SPLIT - 1));
    out.comment("the recurrence tiles its key heads across its value heads");
    out.divide("s20", "s28", TMP as u32, (TMP + 1) as u32, (TMP + 2) as u32);
    out.line(&format!("v_readfirstlane_b32 s26, v{}", TMP + 1));
    out.line(&format!("s_mul_i32 s21, s26, {WIDTH}"));
    out.line(&format!("s_mul_i32 s27, s20, {WIDTH}"));
    out.line(&format!("s_mul_i32 s22, s27, {WIDTH}"));
    out.line("s_sub_u32 s23, s29, 1");
    out.comment("Which pair of values this thread answers and which slice of their rows it holds:");
    out.comment(
        "four threads to a pair, a quarter of the row each, and their partial sums meet in",
    );
    out.comment("the permutation network at the end of the pass.");
    out.line(&format!("v_lshrrev_b32 v3, {}, v0", LANES.trailing_zeros()));
    out.line(&format!("v_mul_u32_u24 v3, {PAIR}, v3"));
    out.line(&format!("s_mul_i32 s39, s38, {VALUES}"));
    out.line("v_add_u32 v3, s39, v3");
    out.line(&format!("v_and_b32 v4, {}, v0", LANES - 1));
    out.line("v_mov_b32 v1, s22");
    out.line(&format!("v_mul_lo_u32 v2, {WIDTH}, v3"));
    out.line("v_add_u32 v1, v1, v2");
    out.line(&format!("v_mul_u32_u24 v2, {SLICE}, v4"));
    out.line("v_add_u32 v1, v2, v1");
    out.line("v_lshlrev_b32 v1, 2, v1");
    out.comment("this thread's own lane of workgroup memory, which is still one element a thread");
    out.line("v_lshlrev_b32 v2, 2, v0");
    out.comment("and where in the staged group its slice of the row begins");
    out.line(&format!("v_mul_u32_u24 v5, {SLICE_STRIDE}, v4"));
    out.line("s_mov_b32 s33, 0");

    out.label(".Lgroup");
    // ---- stage the group's keys and queries ---------------------------------
    out.comment("One token per pass, one element per thread. The group is held transposed — the");
    out.comment(
        "sixteen values of one element together — so the passes below read sixteen of them",
    );
    out.comment(
        "in one instruction instead of sixteen, and a thread writes its own contiguous run.",
    );
    for token in 0..GROUP {
        out.line(&format!("s_add_u32 s35, s33, {token}"));
        out.line("s_min_u32 s35, s35, s23");
        out.line("s_mul_i32 s36, s35, s30");
        out.line("s_add_u32 s36, s21, s36");
        out.line(&format!("v_add_u32 v{}, s36, v0", TMP));
        out.line(&format!("v_lshlrev_b32 v{0}, 2, v{0}", TMP));
        out.line(&format!(
            "global_load_dword v{}, v{}, s[12:13]",
            W + token,
            TMP
        ));
        out.line(&format!(
            "global_load_dword v{}, v{}, s[8:9]",
            P + token,
            TMP
        ));
    }
    out.comment("one wait for all of them, not one for each");
    out.line("s_waitcnt vmcnt(0)");
    out.line(&format!("v_mul_lo_u32 v{}, {}, v0", TMP, GROUP * 4));
    out.comment("and past the pad of every slice before its own");
    out.line(&format!(
        "v_lshrrev_b32 v{}, {}, v0",
        TMP + 1,
        SLICE.trailing_zeros()
    ));
    out.line(&format!(
        "v_lshlrev_b32 v{0}, {1}, v{0}",
        TMP + 1,
        (SLICE_STRIDE - SLICE * GROUP * 4).trailing_zeros()
    ));
    out.line(&format!("v_add_u32 v{}, v{}, v{}", TMP, TMP, TMP + 1));
    for quarter in 0..GROUP / 4 {
        out.line(&format!(
            "v_add_u32 v{}, {}, v{}",
            TMP + 1,
            KEYS + quarter * 16,
            TMP
        ));
        out.line(&format!(
            "ds_store_b128 v{}, v[{}:{}]",
            TMP + 1,
            W + quarter * 4,
            W + quarter * 4 + 3
        ));
        out.line(&format!(
            "v_add_u32 v{}, {}, v{}",
            TMP + 1,
            QUERIES + quarter * 16,
            TMP
        ));
        out.line(&format!(
            "ds_store_b128 v{}, v[{}:{}]",
            TMP + 1,
            P + quarter * 4,
            P + quarter * 4 + 3
        ));
    }
    // ---- the group's decay, its running sum, and its write strength ---------
    out.comment("One token to a thread, so the group's decay and write strength cost one memory");
    out.comment("latency rather than sixteen; the running sum that follows touches no memory.");
    out.line(&format!("v_cmp_lt_u32 vcc_lo, v0, {GROUP}"));
    out.line("s_and_saveexec_b32 s34, vcc_lo");
    out.line(&format!("v_add_u32 v{}, s33, v0", TMP));
    out.line(&format!("v_mov_b32 v{}, s29", TMP + 1));
    out.line(&format!("v_cmp_lt_u32 vcc_lo, v{}, v{}", TMP, TMP + 1));
    out.line(&format!("v_mov_b32 v{}, s23", TMP + 2));
    out.line(&format!(
        "v_cndmask_b32 v{0}, v{1}, v{0}, vcc_lo",
        TMP,
        TMP + 2
    ));
    out.line(&format!("v_mul_lo_u32 v{}, s32, v{}", TMP + 3, TMP));
    out.line(&format!("v_add_u32 v{}, s20, v{}", TMP + 3, TMP + 3));
    out.line(&format!("v_lshlrev_b32 v{0}, 2, v{0}", TMP + 3));
    out.line(&format!(
        "global_load_dword v{}, v{}, s[16:17]",
        TMP + 4,
        TMP + 3
    ));
    out.line(&format!(
        "global_load_dword v{}, v{}, s[18:19]",
        TMP + 5,
        TMP + 3
    ));
    out.line("s_waitcnt vmcnt(0)");
    out.comment("a token past the prompt writes nothing and decays nothing");
    out.line(&format!("v_cndmask_b32 v{0}, 0, v{0}, vcc_lo", TMP + 4));
    out.line(&format!("v_cndmask_b32 v{0}, 0, v{0}, vcc_lo", TMP + 5));
    out.line(&format!("v_lshlrev_b32 v{}, 2, v0", TMP + 6));
    out.line(&format!(
        "v_add_u32 v{}, {}, v{}",
        TMP + 7,
        CUMULATIVE,
        TMP + 6
    ));
    out.line(&format!("ds_store_b32 v{}, v{}", TMP + 7, TMP + 4));
    out.line(&format!(
        "v_add_u32 v{}, {}, v{}",
        TMP + 7,
        STRENGTH,
        TMP + 6
    ));
    out.line(&format!("ds_store_b32 v{}, v{}", TMP + 7, TMP + 5));
    out.comment(
        "The running sum of the decay is the same sixteen numbers for every token, so each",
    );
    out.comment("of the sixteen threads reads all of them once and keeps the ones up to its own.");
    out.comment("Walking them on one thread cost thirty-two workgroup-memory round trips in a row");
    out.comment("while the other hundred and twenty-seven waited at the barrier behind it.");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line(&format!("v_mov_b32 v{}, 0", TMP + 26));
    for quarter in 0..GROUP / 4 {
        out.line(&format!(
            "ds_load_b128 v[{}:{}], v{} offset:{}",
            TMP + 8 + quarter * 4,
            TMP + 11 + quarter * 4,
            TMP + 26,
            CUMULATIVE + quarter * 16
        ));
    }
    out.line("s_waitcnt lgkmcnt(0)");
    out.line(&format!("v_mov_b32 v{}, v{}", TMP + 24, TMP + 8));
    for token in 1..GROUP {
        out.line(&format!("v_cmp_le_u32 vcc_lo, {token}, v0"));
        out.line(&format!(
            "v_cndmask_b32 v{}, 0, v{}, vcc_lo",
            TMP + 25,
            TMP + 8 + token
        ));
        out.line(&format!("v_add_f32 v{0}, v{0}, v{1}", TMP + 24, TMP + 25));
    }
    out.line(&format!(
        "v_add_u32 v{}, {}, v{}",
        TMP + 7,
        CUMULATIVE,
        TMP + 6
    ));
    out.line(&format!("ds_store_b32 v{}, v{}", TMP + 7, TMP + 24));
    out.line("s_mov_b32 exec_lo, s34");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");

    // ---- the state, read once, against every key and query of the group -----
    out.comment("the state entering this group, read once, against every key and query in it");
    for slot in 0..PAIR * GROUP {
        out.line(&format!("v_mov_b32 v{}, 0", W + slot));
        out.line(&format!("v_mov_b32 v{}, 0", P + slot));
    }
    out.line(&format!("v_mov_b32 v{ADDRESS}, v1"));
    out.line(&format!("v_mov_b32 v{STAGED}, v5"));
    out.line("s_mov_b32 s35, 0");
    out.comment("Two state loads a value are in flight at once, and the second value's run is one");
    out.comment("row past the first, so it is the same address with an offset on the instruction.");
    for (value, slot) in STATE.iter().enumerate() {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{ADDRESS}, s[6:7] offset:{}",
            slot[0],
            slot[0] + 3,
            value * NEXT_VALUE
        ));
    }
    out.label(".Lproject");
    out.line(&format!("v_add_u32 v{SCRATCH}, 16, v{ADDRESS}"));
    for (value, slot) in STATE.iter().enumerate() {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{SCRATCH}, s[6:7] offset:{}",
            slot[1],
            slot[1] + 3,
            value * NEXT_VALUE
        ));
    }
    out.comment("The group's keys and queries for the next element are staged while this one is");
    out.comment("still being multiplied.");
    let stage = |out: &mut Source, element: usize, bank: usize| {
        for quarter in 0..GROUP / 4 {
            out.line(&format!(
                "v_add_u32 v{STAGE_ADDRESS}, {}, v{STAGED}",
                KEYS + element * GROUP * 4 + quarter * 16
            ));
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v{STAGE_ADDRESS}",
                bank + quarter * 4,
                bank + 3 + quarter * 4
            ));
            out.line(&format!(
                "v_add_u32 v{STAGE_ADDRESS}, {}, v{STAGED}",
                QUERIES + element * GROUP * 4 + quarter * 16
            ));
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v{STAGE_ADDRESS}",
                bank + GROUP + quarter * 4,
                bank + GROUP + 3 + quarter * 4
            ));
        }
    };
    stage(&mut out, 0, BANKS[0]);
    for element in 0..8 {
        if element == 0 {
            out.line(&format!("s_waitcnt vmcnt({PAIR})"));
        }
        if element == 4 {
            out.line(&format!("v_add_u32 v{SCRATCH}, 32, v{ADDRESS}"));
            for (value, slot) in STATE.iter().enumerate() {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{SCRATCH}, s[6:7] offset:{}",
                    slot[0],
                    slot[0] + 3,
                    value * NEXT_VALUE
                ));
            }
            out.line(&format!("s_waitcnt vmcnt({PAIR})"));
        }
        if element + 1 < 8 {
            stage(&mut out, element + 1, BANKS[(element + 1) % 2]);
            out.line(&format!("s_waitcnt lgkmcnt({})", 2 * GROUP / 4));
        } else {
            out.line("s_waitcnt lgkmcnt(0)");
        }
        let bank = BANKS[element % 2];
        for (value, slot) in STATE.iter().enumerate() {
            let state = slot[usize::from(element >= 4)] + element % 4;
            for index in 0..GROUP {
                out.line(&format!(
                    "v_fmac_f32 v{}, v{state}, v{}",
                    W + value * GROUP + index,
                    bank + index
                ));
                out.line(&format!(
                    "v_fmac_f32 v{}, v{state}, v{}",
                    P + value * GROUP + index,
                    bank + GROUP + index
                ));
            }
        }
    }
    out.line(&format!("v_add_u32 v{ADDRESS}, 32, v{ADDRESS}"));
    out.line(&format!(
        "v_add_u32 v{STAGED}, {}, v{STAGED}",
        8 * GROUP * 4
    ));
    out.line("s_add_u32 s35, s35, 8");
    out.line(&format!("s_cmp_lt_u32 s35, {SLICE}"));
    out.line("s_cbranch_scc1 .Lproject");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("the threads of a value pair meet: a quad of the permutation network is exactly");
    out.comment("the four of them, so the folds below finish every partial sum at once");
    let folds: &[&str] = match LANES {
        1 => &[],
        2 => &["[1,0,3,2]"],
        _ => &["[1,0,3,2]", "[2,3,0,1]"],
    };
    for slot in 0..PAIR * GROUP {
        for register in [W + slot, P + slot] {
            for order in folds {
                out.line(&format!(
                    "v_add_f32_dpp v{register}, v{register}, v{register} quad_perm:{order} row_mask:0xf bank_mask:0xf"
                ));
            }
        }
    }

    // ---- both grams of the group against itself -----------------------------
    out.comment("Two entries of each gram to a thread, and they are the two that share a row: the");
    out.comment(
        "second is the column next to the first, so one pair of reads answers both and the",
    );
    out.comment("row's own key and query are read once for the two of them. Eight elements are");
    out.comment("read before any of them is multiplied, which is the whole of what this pass was");
    out.comment("waiting on: one workgroup-memory latency for every eight, not two for every one.");
    out.comment("Every address is this thread's row or column plus a constant, so the element the");
    out.comment("read belongs to is the instruction's own offset and the loop adds nothing.");
    let (row_address, column_address) = (TMP, TMP + 1);
    let (key_gram, query_gram) = (TMP + 2, TMP + 4);
    let (row_index, column_index) = (TMP + 6, TMP + 7);
    let entry = TMP + 8;
    let (scratch, row_decay, column_decay, decay, next_column) =
        (TMP + 9, TMP + 10, TMP + 12, TMP + 14, TMP + 15);
    let (row_key, row_query, columns) = (TMP + 16, TMP + 24, TMP + 32);
    const UNROLL: usize = 8;
    out.line(&format!("v_lshlrev_b32 v{entry}, 1, v0"));
    out.line(&format!(
        "v_lshrrev_b32 v{row_index}, {}, v{entry}",
        (GROUP as u32).ilog2()
    ));
    out.line(&format!(
        "v_and_b32 v{column_index}, {}, v{entry}",
        GROUP - 1
    ));
    out.line(&format!("v_lshlrev_b32 v{row_address}, 2, v{row_index}"));
    out.line(&format!(
        "v_lshlrev_b32 v{column_address}, 2, v{column_index}"
    ));
    for slot in 0..4 {
        out.line(&format!("v_mov_b32 v{}, 0", key_gram + slot));
    }
    out.line("s_mov_b32 s35, 0");
    out.label(".Lgram");
    for step in 0..UNROLL {
        out.line(&format!(
            "ds_load_b32 v{}, v{row_address} offset:{}",
            row_key + step,
            KEYS + step * GROUP * 4
        ));
        out.line(&format!(
            "ds_load_b32 v{}, v{row_address} offset:{}",
            row_query + step,
            QUERIES + step * GROUP * 4
        ));
        out.line(&format!(
            "ds_load_b64 v[{}:{}], v{column_address} offset:{}",
            columns + step * 2,
            columns + step * 2 + 1,
            KEYS + step * GROUP * 4
        ));
    }
    out.line("s_waitcnt lgkmcnt(0)");
    for step in 0..UNROLL {
        for slot in 0..2 {
            out.line(&format!(
                "v_fmac_f32 v{}, v{}, v{}",
                key_gram + slot,
                row_key + step,
                columns + step * 2 + slot
            ));
            out.line(&format!(
                "v_fmac_f32 v{}, v{}, v{}",
                query_gram + slot,
                row_query + step,
                columns + step * 2 + slot
            ));
        }
    }
    out.line(&format!(
        "v_add_u32 v{row_address}, {}, v{row_address}",
        UNROLL * GROUP * 4
    ));
    out.line(&format!(
        "v_add_u32 v{column_address}, {}, v{column_address}",
        UNROLL * GROUP * 4
    ));
    out.line(&format!("s_add_u32 s35, s35, {UNROLL}"));
    out.comment("the next element opens a lane's slice: step over its pad");
    out.line(&format!("s_and_b32 s36, s35, {}", SLICE - 1));
    out.line("s_cmp_eq_u32 s36, 0");
    out.line(&format!(
        "s_cselect_b32 s36, {}, 0",
        SLICE_STRIDE - SLICE * GROUP * 4
    ));
    out.line(&format!("v_add_u32 v{row_address}, s36, v{row_address}"));
    out.line(&format!(
        "v_add_u32 v{column_address}, s36, v{column_address}"
    ));
    out.line(&format!("s_cmp_lt_u32 s35, {WIDTH}"));
    out.line("s_cbranch_scc1 .Lgram");
    out.comment("the decay between the two tokens of the entry, and the triangle it belongs to");
    out.line(&format!("v_lshlrev_b32 v{scratch}, 2, v{row_index}"));
    out.line(&format!(
        "ds_load_b32 v{row_decay}, v{scratch} offset:{CUMULATIVE}"
    ));
    out.line(&format!("v_lshlrev_b32 v{scratch}, 2, v{column_index}"));
    out.line(&format!(
        "ds_load_b64 v[{column_decay}:{}], v{scratch} offset:{CUMULATIVE}",
        column_decay + 1
    ));
    out.line(&format!("v_add_u32 v{next_column}, 1, v{column_index}"));
    out.line("s_waitcnt lgkmcnt(0)");
    for slot in 0..2 {
        out.line(&format!(
            "v_sub_f32 v{decay}, v{row_decay}, v{}",
            column_decay + slot
        ));
        out.line(&format!("v_mul_f32 v{decay}, {LOG2E}, v{decay}"));
        out.line(&format!("v_exp_f32 v{decay}, v{decay}"));
        out.line("s_nop 1");
        out.line(&format!("v_mul_f32 v{0}, v{0}, v{decay}", key_gram + slot));
        out.line(&format!(
            "v_mul_f32 v{0}, v{0}, v{decay}",
            query_gram + slot
        ));
        out.comment("the key gram is strictly earlier, the query gram includes the token itself");
        let column = if slot == 0 { column_index } else { next_column };
        out.line(&format!("v_cmp_lt_u32 vcc_lo, v{column}, v{row_index}"));
        out.line(&format!(
            "v_cndmask_b32 v{0}, 0, v{0}, vcc_lo",
            key_gram + slot
        ));
        out.line(&format!("v_cmp_le_u32 vcc_lo, v{column}, v{row_index}"));
        out.line(&format!(
            "v_cndmask_b32 v{0}, 0, v{0}, vcc_lo",
            query_gram + slot
        ));
    }
    out.comment("the two entries of a thread are neighbours, so each gram is one store");
    out.line(&format!("v_lshlrev_b32 v{scratch}, 3, v0"));
    out.line(&format!(
        "ds_store_b64 v{scratch}, v[{key_gram}:{}] offset:{CROSS_KEY}",
        key_gram + 1
    ));
    out.line(&format!(
        "ds_store_b64 v{scratch}, v[{query_gram}:{}] offset:{CROSS_QUERY}",
        query_gram + 1
    ));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");

    // ---- the triangular solve, then the output ------------------------------
    out.comment("Every token's correction depends on the ones before it, which is the whole of");
    out.comment("what makes this recurrent; it is a triangular solve over the group, not over the");
    out.comment("state, and every thread solves it for both of its values.");
    out.comment("What the group needs from memory does not depend on the solve, so all of it is");
    out.comment("asked for before the first token: the values in one round trip instead of one a");
    out.comment(
        "token, and each gram row in one pair of workgroup-memory reads instead of one read",
    );
    out.comment("per earlier token. The solve itself is the only thing left sequential.");
    out.line("v_mov_b32 v6, 0");
    for token in 0..GROUP {
        out.line(&format!("s_add_u32 s35, s33, {token}"));
        out.line("s_min_u32 s35, s35, s23");
        out.line("s_mul_i32 s36, s35, s30");
        out.line("s_add_u32 s36, s27, s36");
        out.comment("the value is indexed by the value this thread answers, which is not the");
        out.comment("thread's own number once a head is cut across workgroups");
        out.line(&format!("v_add_u32 v{SCRATCH}, s36, v3"));
        out.line(&format!("v_lshlrev_b32 v{SCRATCH}, 2, v{SCRATCH}"));
        for value in 0..PAIR {
            out.line(&format!(
                "global_load_dword v{}, v{SCRATCH}, s[14:15] offset:{}",
                VALUE + value * GROUP + token,
                value * 4
            ));
        }
    }
    for quarter in 0..GROUP / 4 {
        out.line(&format!(
            "ds_load_b128 v[{}:{}], v6 offset:{}",
            DECAY + quarter * 4,
            DECAY + quarter * 4 + 3,
            CUMULATIVE + quarter * 16
        ));
        out.line(&format!(
            "ds_load_b128 v[{}:{}], v6 offset:{}",
            WRITE + quarter * 4,
            WRITE + quarter * 4 + 3,
            STRENGTH + quarter * 16
        ));
    }
    out.line("s_waitcnt lgkmcnt(0)");
    for token in 0..GROUP {
        out.line(&format!("v_mul_f32 v{0}, {LOG2E}, v{0}", DECAY + token));
    }
    for token in 0..GROUP {
        out.line(&format!("v_exp_f32 v{0}, v{0}", DECAY + token));
    }
    out.line("s_nop 1");
    out.line("s_waitcnt vmcnt(0)");
    for token in 0..GROUP {
        out.comment("the gram rows this token reads, both of them in one wait, for both values");
        for quarter in 0..GROUP / 4 {
            if token > 0 {
                out.line(&format!(
                    "ds_load_b128 v[{}:{}], v6 offset:{}",
                    CROSS_ROW + quarter * 4,
                    CROSS_ROW + quarter * 4 + 3,
                    CROSS_KEY + token * GROUP * 4 + quarter * 16
                ));
            }
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v6 offset:{}",
                CROSS + quarter * 4,
                CROSS + quarter * 4 + 3,
                CROSS_QUERY + token * GROUP * 4 + quarter * 16
            ));
        }
        out.line("s_waitcnt lgkmcnt(0)");
        for value in 0..PAIR {
            let slot = value * GROUP + token;
            out.line(&format!(
                "v_fma_f32 v7, -v{}, v{}, v{}",
                DECAY + token,
                W + slot,
                VALUE + slot
            ));
            for earlier in 0..token {
                out.line(&format!(
                    "v_fma_f32 v7, -v{}, v{}, v7",
                    CROSS_ROW + earlier,
                    D + value * GROUP + earlier
                ));
            }
            out.line(&format!("v_mul_f32 v{}, v{}, v7", D + slot, WRITE + token));
            out.comment("and what this token reads back out");
            out.line(&format!(
                "v_mul_f32 v{}, v{}, v{}",
                O + slot,
                DECAY + token,
                P + slot
            ));
            for earlier in 0..=token {
                out.line(&format!(
                    "v_fmac_f32 v{}, v{}, v{}",
                    O + slot,
                    CROSS + earlier,
                    D + value * GROUP + earlier
                ));
            }
        }
    }
    out.comment("the outputs go out where their tokens sit, once the whole group is solved: a");
    out.comment("padding token of the last group (its inputs the last real token's) into its own");
    out.comment("row, so every row of the group the pass reads holds a number (ADR-0063 amendment");
    out.comment("of 2026-11-08); a real token's row is what it was");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v4");
    out.line("s_and_saveexec_b32 s40, vcc_lo");
    for token in 0..GROUP {
        out.line(&format!("s_add_u32 s35, s33, {token}"));
        out.line("s_mul_i32 s37, s35, s31");
        out.line("s_add_u32 s37, s27, s37");
        out.line(&format!("v_add_u32 v{SCRATCH}, s37, v3"));
        out.line(&format!("v_lshlrev_b32 v{SCRATCH}, 2, v{SCRATCH}"));
        for value in 0..PAIR {
            out.line(&format!(
                "global_store_dword v{SCRATCH}, v{}, s[4:5] offset:{}",
                O + value * GROUP + token,
                value * 4
            ));
        }
    }
    out.line("s_mov_b32 exec_lo, s40");

    // ---- the state the next group starts from -------------------------------
    out.comment("the state, read a second time and written once: decayed over the whole group and");
    out.comment("carrying every correction the group made, each decayed from where it was made");
    out.line(&format!(
        "v_mov_b32 v{}, {}",
        TMP,
        CUMULATIVE + (GROUP - 1) * 4
    ));
    out.line(&format!("ds_load_b32 v{}, v{}", TMP + 1, TMP));
    out.line("s_waitcnt lgkmcnt(0)");
    for token in 0..GROUP {
        out.line(&format!("v_mov_b32 v{}, {}", TMP, CUMULATIVE + token * 4));
        out.line(&format!("ds_load_b32 v{}, v{}", TMP + 2, TMP));
        out.line("s_waitcnt lgkmcnt(0)");
        out.line(&format!(
            "v_sub_f32 v{}, v{}, v{}",
            TMP + 3,
            TMP + 1,
            TMP + 2
        ));
        out.line(&format!("v_mul_f32 v{0}, {LOG2E}, v{0}", TMP + 3));
        out.line(&format!("v_exp_f32 v{0}, v{0}", TMP + 3));
        out.line("s_nop 1");
        for value in 0..PAIR {
            let slot = value * GROUP + token;
            out.line(&format!(
                "v_mul_f32 v{}, v{}, v{}",
                O + slot,
                TMP + 3,
                D + slot
            ));
        }
    }
    out.line(&format!("v_mul_f32 v{0}, {LOG2E}, v{0}", TMP + 1));
    out.line(&format!("v_exp_f32 v{0}, v{0}", TMP + 1));
    out.line("s_nop 1");
    out.line(&format!("v_mov_b32 v{ADDRESS}, v1"));
    out.line(&format!("v_mov_b32 v{STAGE_ADDRESS}, v5"));
    out.line("s_mov_b32 s35, 0");
    for (value, slot) in STATE.iter().enumerate() {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{ADDRESS}, s[6:7] offset:{}",
            slot[0],
            slot[0] + 3,
            value * NEXT_VALUE
        ));
    }
    out.label(".Lcarry");
    out.line(&format!("v_add_u32 v{SCRATCH}, 16, v{ADDRESS}"));
    for (value, slot) in STATE.iter().enumerate() {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{SCRATCH}, s[6:7] offset:{}",
            slot[1],
            slot[1] + 3,
            value * NEXT_VALUE
        ));
    }
    for half in 0..2 {
        out.line(&format!("s_waitcnt vmcnt({PAIR})"));
        for element in 0..4 {
            for slot in &STATE {
                let state = slot[half] + element;
                out.line(&format!("v_mul_f32 v{0}, v{1}, v{0}", state, TMP + 1));
            }
            for quarter in 0..GROUP / 4 {
                out.line(&format!(
                    "v_add_u32 v{SCRATCH}, {}, v{STAGE_ADDRESS}",
                    KEYS + (half * 4 + element) * GROUP * 4 + quarter * 16
                ));
                out.line(&format!(
                    "ds_load_b128 v[{}:{}], v{SCRATCH}",
                    TMP + 8 + quarter * 4,
                    TMP + 11 + quarter * 4
                ));
            }
            out.line("s_waitcnt lgkmcnt(0)");
            for (value, slot) in STATE.iter().enumerate() {
                let state = slot[half] + element;
                for token in 0..GROUP {
                    out.line(&format!(
                        "v_fmac_f32 v{}, v{}, v{}",
                        state,
                        TMP + 8 + token,
                        O + value * GROUP + token
                    ));
                }
            }
        }
        out.line(&format!("v_add_u32 v{SCRATCH}, {}, v{ADDRESS}", half * 16));
        for (value, slot) in STATE.iter().enumerate() {
            out.line(&format!(
                "global_store_dwordx4 v{SCRATCH}, v[{}:{}], s[6:7] offset:{}",
                slot[half],
                slot[half] + 3,
                value * NEXT_VALUE
            ));
        }
        if half == 0 {
            out.line(&format!("v_add_u32 v{SCRATCH}, 32, v{ADDRESS}"));
            for (value, slot) in STATE.iter().enumerate() {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{SCRATCH}, s[6:7] offset:{}",
                    slot[0],
                    slot[0] + 3,
                    value * NEXT_VALUE
                ));
            }
        }
    }
    out.line(&format!("v_add_u32 v{ADDRESS}, 32, v{ADDRESS}"));
    out.line(&format!(
        "v_add_u32 v{STAGE_ADDRESS}, {}, v{STAGE_ADDRESS}",
        8 * GROUP * 4
    ));
    out.line("s_add_u32 s35, s35, 8");
    out.line(&format!("s_cmp_lt_u32 s35, {SLICE}"));
    out.line("s_cbranch_scc1 .Lcarry");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line(&format!("s_add_u32 s33, s33, {GROUP}"));
    out.line("s_cmp_lt_u32 s33, s29");
    out.line("s_cbranch_scc1 .Lgroup");
    out.line("s_endpgm");
    out.finish()
}
