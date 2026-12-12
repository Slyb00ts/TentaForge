// =============================================================================
// File: attention_decode_rows.rs
// Description: The multi-row decode attention of a speculative verify pass: one workgroup answers up to ROWS consecutive rows of one seat and reads that seat's cache once for all of them, while every row's arithmetic is the single-step decode attention's own, instruction for instruction.
// Example: kernel-forge attention-decode-rows backends/amd/asm/attention_decode_rows_gfx1201_v1.s
// =============================================================================

//! **Why a second program, and what it must not change.**
//!
//! A verify pass of the dense engine attends every drafted row of a seat over that seat's cache.
//! The fused decode attention gives a row a workgroup of its own, so a seat's run of `n` rows reads
//! the seat's cache `n` times; at eight seats and a thousand positions a pass of sixty-four rows
//! cost `30.9 ms` against `12.2 ms` for a plain step of eight. This program gives a workgroup a
//! seat's run of up to [`ROWS`] rows: each turn of the position loop loads a bank of keys and
//! values once and folds it into every row that reaches it.
//!
//! **A row answers bit for bit what the single step answers.** That is the invariant of this kernel
//! family (speculation phase 2), so nothing about a row's reduction may move:
//!
//! - a lane group walks the same positions in the same order — the wave, slice and turn geometry is
//!   the single step's (`attention_decode::WAVES`, `POSITIONS_PER_WAVE`, the slice shift) — and a
//!   row stops at its own end: rows of a run are causal inside the draft, so the shortest row bounds
//!   the turns every row takes and the tail masks each row to its own positions;
//! - every fold of one position is the single step's sixteen mixed multiply-adds, the same
//!   three-step reduction inside eight lanes, the same running maximum, exponentials and rescale,
//!   in the same order for that row. Rows are *interleaved* — row one's first multiply-add follows
//!   row zero's — which moves when an instruction issues and never what it computes;
//! - the fold across the wave's two position groups, across the sixteen waves and across slices is
//!   the single step's merge, run once per row, by a wave of its own. Its reads are issued together
//!   and waited for once, and its arithmetic keeps the fused program's order.
//!
//! The rotation of the query is the single step's, from the row's own position; the key and value
//! the row appends are already in the cache, written by the append-only pass of the fused program
//! that a verify pass runs first. The `Q8_1` copy of the answer is not produced: a verify pass never
//! asks for it.
//!
//! **What the shape is bound by, measured on the R9700** (`examples/verify-attention-cost.rs`,
//! eight seats by sixteen rows at a thousand positions, thirty-two layers). With the reads removed
//! the stage costs what it costs with them (`18.2 ms` either way), and with the folds removed it
//! costs `12.2`: past a couple of rows a run, it is bound by the instructions every row must issue
//! to stay its single step's, not by reading the cache. So the shape is chosen for the waves a
//! compute unit holds: three rows, a merge in one round, and a register map cut so the loop holds
//! the rows, two banks and five words — a hundred and sixty registers. Four rows (two hundred and
//! twenty-four), a prefetched second set of banks, the run in the identifier's low bits so a
//! seat's runs share the last level, and a merged last turn were each measured and none was faster.

use super::attention_decode::{
    Cache, DecodeGeometry, GROUPS, HEADS_PER_WAVE, POSITIONS_PER_WAVE, WAVES, WHOLE, WHOLE_FP8,
};
use crate::asm::{LOG2E, Source};

/// **Rows one workgroup answers at most.**
pub const ROWS: u32 = 3;
/// Rows whose partial sums local memory holds at once: the merge runs in one round, so this bounds
/// [`ROWS`]. One row's sixteen waves leave 16 640 bytes and a workgroup is given at most 65 536.
pub const ROUND: u32 = 3;
/// Bytes one row's partial sums occupy in local memory: an accumulator a wave, then a maximum and a
/// total a head a wave. The same layout the fused program declares as its whole segment.
pub const SLOT: u32 = WAVES * 1024 + WAVES * HEADS_PER_WAVE * 8;
/// **The most slices of a head the last one folds**: two, four or this many, each slice's maximum,
/// total and row in flight at once. The fused program folds any count in a loop; this one writes
/// each count out, so the host's widest cut is bound to it.
pub const SLICES_MOST: u32 = 8;
const _: () = assert!(
    2 * SLICES_MOST <= TOTALS - MAXIMA && 4 * SLICES_MOST <= PUBLISHED - TOTALS,
    "every slice's header and row is held at once"
);
/// Where the maxima and totals of a slot begin.
const MAXOFF: u32 = WAVES * 1024;
const SUMOFF: u32 = MAXOFF + WAVES * 8;
/// Where the run table starts in the argument block: one word a run of rows, the first row of the
/// pass in the low half and the count in the high one.
pub const RUN_TABLE_OFFSET: u32 = 0x60;
/// The scale of a head of a hundred and twenty-eight, `1 / sqrt(128)`, as the single step writes it.
const SCALE: &str = "0x3db504f3";

// ---- the register map ----------------------------------------------------------------------------
// Live through the whole program.
const LANE4: u32 = 4;
const LANE7: u32 = 5;
// Live through the position loop.
const TAIL_POSITION: u32 = 6;
const ADDRESS_A: u32 = 7;
const ADDRESS_B: u32 = 8;
const LANE_BASE: u32 = 9;
const GROUP_BIT: u32 = 10;
const TAIL_SECOND: u32 = 11;
/// The two banks of keys and values a turn loads, eight words of halves each.
const BANK: [u32; 2] = [12, 28];
/// Where row `r`'s registers begin, and what sits inside them.
const ROW_BASE: u32 = 44;
const ROW_SPAN: u32 = 38;
const QUERY: u32 = 0;
const ACCUMULATOR: u32 = 16;
const MAXIMUM: u32 = 32;
const TOTAL: u32 = 33;
const SCORE: u32 = 34;
const NEWMAX: u32 = 35;
const ALPHA: u32 = 36;
const WEIGHT: u32 = 37;
// The prologue's temporaries, in the banks before the loop uses them.
const ROTATE: [u32; 2] = [12, 13];
const STAGE_STORE: u32 = 15;
const STAGE_LOAD: u32 = 16;
const HEAD_ELEMENTS: u32 = 17;
const LANE8: u32 = 18;
const SCRATCH: u32 = 19;
// The publication's temporaries, in the banks once the loop is done.
const OTHER_MAXIMUM: u32 = 12;
const MERGED_MAXIMUM: u32 = 13;
const OWN_WEIGHT: u32 = 14;
const OTHER_WEIGHT: u32 = 15;
const OTHER_TOTAL: u32 = 16;
const OTHER_WORD: u32 = 17;
const SLOT_ROW: u32 = 18;
const SLOT_TOTALS: u32 = 19;
const LANE15: u32 = 20;
// The merge's, which may take every row's registers: every row is published before it starts.
const HEAD: u32 = 21;
const ANSWER: u32 = 22;
const ANSWER_BYTES: u32 = 23;
const SUM: [u32; 4] = [24, 25, 26, 27];
const MAXIMA_AT: u32 = 28;
const MAX: u32 = 29;
const WEIGHT_TEMP: u32 = 30;
const TOTAL_SUM: u32 = 31;
const ROWS_AT: u32 = 32;
const LANE16: u32 = 33;
const MAXIMA: u32 = 36;
const TOTALS: u32 = 52;
const BATCH: [u32; 4] = [68, 72, 76, 80];
const PUBLISHED: u32 = 84;
const PUBLISHED_AT: u32 = 86;
const PUBLISHED_ROW_AT: u32 = 87;
const COUNTER_AT: u32 = 88;
const ONE: u32 = 89;
const ANNOUNCED: u32 = 90;
const SLICE_HEADERS_AT: u32 = 91;
const SLICE_ROWS_AT: u32 = 92;
/// The first of the scalar registers that hold each row's end, `position + 1`.
const ENDS: u32 = 88;
/// And each row's position.
const POSITIONS: u32 = 80;

const _: () = assert!(
    ROW_BASE + ROW_SPAN * ROWS <= 256,
    "the rows outgrow the register file"
);
const _: () = assert!(ROWS >= 1 && ROWS <= ROUND, "the merge runs in one round");
const _: () = assert!(ROUND * SLOT <= 65_536, "a round outgrows local memory");
const _: () = assert!(
    HEADS_PER_WAVE == 2 && POSITIONS_PER_WAVE == 2,
    "the lane groups are two heads by two positions"
);
const _: () = assert!(
    GROUPS == 16,
    "the identifier carries sixteen groups of heads in its low bits"
);
const _: () = assert!(WAVES == 16, "the merge reads sixteen waves");

/// **What a bank of the FP8 cache holds beside its sixteen dwords** (`dense_fp8`): four dwords of
/// key codes at its foot and four of value codes at its middle, the key scale of the lane's
/// position, the pair a pair of codes is widened in (once for every row: the rows read one cache),
/// and, until its loads are issued, its key and scale addresses.
const FP8_KEY_SCALE: u32 = 4;
const FP8_WIDENED: u32 = 5;
const FP8_KEY_ADDRESS: u32 = 12;
const FP8_SCALE_ADDRESS: u32 = 13;
/// What does not move of a scale's address: the key head's scales and the lane group's place in the
/// wave's run. Above the rows.
const FP8_LANE_SCALE: u32 = ROW_BASE + ROWS * ROW_SPAN;
/// The scalars a bank's key block and its position's scales pass through on the way to the bank's
/// address registers, beside the value stream's `s53` and `s59`: free in the half-precision
/// program.
const FP8_KEY_BLOCK: &str = "s28";
const FP8_SCALES: &str = "s29";

fn row(row: u32, field: u32) -> u32 {
    ROW_BASE + row * ROW_SPAN + field
}

/// One interleaved rotary pair, in the reference's operation order (the fused program's own).
fn rotate(out: &mut Source, low: u32, high: u32, cosine: u32, sine: u32) {
    let [a, b] = ROTATE;
    out.line(&format!("v_mul_f32 v{a}, v{low}, v{cosine}"));
    out.line(&format!("v_mul_f32 v{b}, v{high}, v{sine}"));
    out.line(&format!("v_sub_f32 v{a}, v{a}, v{b}"));
    out.line(&format!("v_mul_f32 v{b}, v{low}, v{sine}"));
    out.line(&format!("v_mul_f32 v{high}, v{high}, v{cosine}"));
    out.line(&format!("v_add_f32 v{high}, v{b}, v{high}"));
    out.line(&format!("v_mov_b32 v{low}, v{a}"));
}

/// **Two logical positions of this seat, turned into the byte addresses of their key rows for this
/// lane**, through the seat's row of the block table: the fused program's `address_at` twice, with
/// the two table reads in flight together and one wait for both.
fn addresses_at(out: &mut Source, first: &str, second: Option<&str>, kv_row: usize, cache: Cache) {
    if cache == Cache::Fp8 {
        return addresses_at_fp8(out, first, second, kv_row);
    }
    out.line(&format!("s_lshr_b32 s52, {first}, 4"));
    out.line("s_lshl_b32 s52, s52, 2");
    out.line("s_load_dword s53, s[2:3], s52");
    if let Some(second) = second {
        // **The table is read only inside the seat's own positions.** A partial turn's second bank
        // can stand past the run's last position, and a block index read there lies past the
        // seat's row of the table — past the table itself for the last seat (PM review M1). Its
        // loads are masked off whatever the entry says, so the index is clamped to the last
        // position (`s61`); a bank that is read is never clamped, so no row's arithmetic moves.
        out.line(&format!("s_min_u32 s58, {second}, s61"));
        out.line("s_lshr_b32 s58, s58, 4");
        out.line("s_lshl_b32 s58, s58, 2");
        out.line("s_load_dword s59, s[2:3], s58");
    }
    out.line(&format!("s_and_b32 s54, {first}, 15"));
    out.scalar_times("s54", "s54", kv_row);
    out.line("s_wait_kmcnt 0x0");
    out.scalar_times("s53", "s53", 16 * kv_row);
    out.line("s_add_u32 s53, s53, s54");
    out.line(&format!("v_mov_b32 v{ADDRESS_A}, s53"));
    out.line(&format!(
        "v_add_u32 v{ADDRESS_A}, v{LANE_BASE}, v{ADDRESS_A}"
    ));
    out.line(&format!("v_lshlrev_b32 v{ADDRESS_A}, 1, v{ADDRESS_A}"));
    if let Some(second) = second {
        out.line(&format!("s_and_b32 s54, {second}, 15"));
        out.scalar_times("s54", "s54", kv_row);
        out.scalar_times("s59", "s59", 16 * kv_row);
        out.line("s_add_u32 s59, s59, s54");
        out.line(&format!("v_mov_b32 v{ADDRESS_B}, s59"));
        out.line(&format!(
            "v_add_u32 v{ADDRESS_B}, v{LANE_BASE}, v{ADDRESS_B}"
        ));
        out.line(&format!("v_lshlrev_b32 v{ADDRESS_B}, 1, v{ADDRESS_B}"));
    }
}

/// **The same two positions in the FP8 cache**: each stream's block is its own size, so a bank has
/// three addresses, the value codes' in the half-precision program's register and the key codes'
/// and the scale's in two registers of the bank its loads will not write.
fn addresses_at_fp8(out: &mut Source, first: &str, second: Option<&str>, kv_row: usize) {
    let row = kv_row as u32;
    out.line(&format!("s_lshr_b32 s52, {first}, 4"));
    out.line("s_lshl_b32 s52, s52, 2");
    out.line("s_load_dword s53, s[2:3], s52");
    if let Some(second) = second {
        // the table is read only inside the seat's own positions, as the half-precision program
        out.line(&format!("s_min_u32 s58, {second}, s61"));
        out.line("s_lshr_b32 s58, s58, 4");
        out.line("s_lshl_b32 s58, s58, 2");
        out.line("s_load_dword s59, s[2:3], s58");
    }
    out.line("s_wait_kmcnt 0x0");
    let banks = [
        (Some(first), "s53", ADDRESS_A, BANK[0]),
        (second, "s59", ADDRESS_B, BANK[1]),
    ];
    for (position, block, address, bank) in banks {
        let Some(position) = position else { continue };
        let (key, scales) = (FP8_KEY_BLOCK, FP8_SCALES);
        out.line(&format!("s_and_b32 s54, {position}, 15"));
        out.line(&format!(
            "s_mul_i32 {key}, {block}, {}",
            super::dense_fp8::key_block_bytes(row)
        ));
        out.scalar_times(
            block,
            block,
            super::dense_fp8::value_block_bytes(row) as usize,
        );
        out.scalar_times("s52", "s54", kv_row);
        out.line("s_lshl_b32 s54, s54, 2");
        out.line(&format!("s_add_u32 {scales}, {key}, s54"));
        out.line(&format!(
            "s_add_u32 {scales}, {scales}, {}",
            super::dense_fp8::scale_plane(row)
        ));
        out.line(&format!("s_add_u32 {key}, {key}, s52"));
        out.line(&format!("s_add_u32 {block}, {block}, s52"));
        out.line(&format!("v_add_u32 v{address}, {block}, v{LANE_BASE}"));
        out.line(&format!(
            "v_add_u32 v{}, {key}, v{LANE_BASE}",
            bank + FP8_KEY_ADDRESS
        ));
        out.line(&format!(
            "v_add_u32 v{}, {scales}, v{FP8_LANE_SCALE}",
            bank + FP8_SCALE_ADDRESS
        ));
    }
}

fn load_bank(out: &mut Source, bank: u32, address: u32, cache: Cache) {
    if cache == Cache::Fp8 {
        out.line(&format!(
            "global_load_dwordx4 v[{bank}:{}], v{}, s[8:9]",
            bank + 3,
            bank + FP8_KEY_ADDRESS
        ));
        out.line(&format!(
            "global_load_dword v{}, v{}, s[8:9]",
            bank + FP8_KEY_SCALE,
            bank + FP8_SCALE_ADDRESS
        ));
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{address}, s[10:11]",
            bank + 8,
            bank + 11
        ));
        return;
    }
    for (half, stream) in [(0, "s[8:9]"), (8, "s[10:11]")] {
        for quad in 0..2 {
            let first = bank + half + quad * 4;
            let offset = if quad == 0 {
                String::new()
            } else {
                " offset:16".to_owned()
            };
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{address}, {stream}{offset}",
                first,
                first + 3
            ));
        }
    }
}

/// The three phases of one position's fold for one row: the dot product, the reduction and the
/// softmax bookkeeping, and the accumulator. Each is the fused program's text with the row's own
/// registers; [`fold`] interleaves them across rows.
fn phases(r: u32, bank: u32) -> [Vec<String>; 3] {
    let (score, newmax, alpha, weight) =
        (row(r, SCORE), row(r, NEWMAX), row(r, ALPHA), row(r, WEIGHT));
    let (maximum, total) = (row(r, MAXIMUM), row(r, TOTAL));
    let mut dot = Vec::with_capacity(16);
    for element in 0..16 {
        let carry = if element == 0 {
            "0".to_owned()
        } else {
            format!("v{score}")
        };
        dot.push(format!(
            "v_fma_mix_f32 v{score}, v{}, v{}, {carry} op_sel:[0,{},0] op_sel_hi:[0,1,0]",
            row(r, QUERY + element),
            bank + element / 2,
            element % 2
        ));
    }
    let softmax = vec![
        format!(
            "v_add_f32 v{score}, v{score}, v{score} quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"
        ),
        format!(
            "v_add_f32 v{score}, v{score}, v{score} quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf"
        ),
        format!(
            "v_add_f32 v{score}, v{score}, v{score} row_half_mirror row_mask:0xf bank_mask:0xf"
        ),
        format!("v_mul_f32 v{score}, {SCALE}, v{score}"),
        format!("v_max_f32 v{newmax}, v{maximum}, v{score}"),
        format!("v_sub_f32 v{alpha}, v{maximum}, v{newmax}"),
        format!("v_mul_f32 v{alpha}, {LOG2E}, v{alpha}"),
        format!("v_exp_f32 v{alpha}, v{alpha}"),
        format!("v_sub_f32 v{weight}, v{score}, v{newmax}"),
        format!("v_mul_f32 v{weight}, {LOG2E}, v{weight}"),
        format!("v_exp_f32 v{weight}, v{weight}"),
        format!("v_mov_b32 v{maximum}, v{newmax}"),
        format!("v_mul_f32 v{total}, v{total}, v{alpha}"),
        format!("v_add_f32 v{total}, v{total}, v{weight}"),
    ];
    let mut accumulate = Vec::with_capacity(32);
    for element in 0..16 {
        let accumulator = row(r, ACCUMULATOR + element);
        accumulate.push(format!(
            "v_mul_f32 v{accumulator}, v{accumulator}, v{alpha}"
        ));
        accumulate.push(format!(
            "v_fma_mix_f32 v{accumulator}, v{weight}, v{}, v{accumulator} op_sel:[0,{},0] op_sel_hi:[0,1,0]",
            bank + 8 + element / 2,
            element % 2
        ));
    }
    [dot, softmax, accumulate]
}

/// **One position folded into `rows` rows, interleaved.** Each phase is emitted round-robin across
/// the rows, so a row's instructions keep their order and only gain independent work between them —
/// which hides the latency of the sixteen-long dependent chain without changing one rounding.
fn fold(out: &mut Source, rows: &[u32], bank: u32, cache: Cache) {
    if cache == Cache::Fp8 {
        return fold_fp8(out, rows, bank);
    }
    let all: Vec<[Vec<String>; 3]> = rows.iter().map(|&r| phases(r, bank)).collect();
    for phase in 0..3 {
        if phase == 1 {
            // the single step's wait before the reduction reads the dot product
            out.line("s_nop 1");
        }
        let length = all[0][phase].len();
        for index in 0..length {
            for row in &all {
                out.line(&row[phase][index]);
            }
        }
    }
}

/// **One position of the FP8 cache folded into `rows` rows.** A pair of codes is widened once and
/// every row takes it: each row's chain of fused multiply-adds, its reduction, its softmax and its
/// accumulation are the fused FP8 program's for that row, in that order, and the key's scale is
/// taken after the sum.
fn fold_fp8(out: &mut Source, rows: &[u32], bank: u32) {
    let widened = bank + FP8_WIDENED;
    for pair in 0..8 {
        out.line(&format!(
            "v_cvt_pk_f32_fp8 v[{widened}:{}], v{} op_sel:[{},0]",
            widened + 1,
            bank + pair / 2,
            pair % 2
        ));
        for half in 0..2 {
            for &r in rows {
                let (score, query) = (row(r, SCORE), row(r, QUERY + pair * 2 + half));
                if pair == 0 && half == 0 {
                    out.line(&format!("v_fma_f32 v{score}, v{query}, v{widened}, 0"));
                } else {
                    out.line(&format!(
                        "v_fmac_f32 v{score}, v{query}, v{}",
                        widened + half
                    ));
                }
            }
        }
    }
    out.line("s_nop 1");
    let softmax: Vec<Vec<String>> = rows
        .iter()
        .map(|&r| {
            let mut lines = phases(r, bank)[1].clone();
            // after the constant the summed score is scaled by, the key's own scale
            let score = row(r, SCORE);
            let scaled = format!("v_mul_f32 v{score}, {SCALE}, v{score}");
            let at = lines
                .iter()
                .position(|line| *line == scaled)
                .expect("the softmax scales its score");
            lines.insert(
                at + 1,
                format!("v_mul_f32 v{score}, v{score}, v{}", bank + FP8_KEY_SCALE),
            );
            lines
        })
        .collect();
    for index in 0..softmax[0].len() {
        for lines in &softmax {
            out.line(&lines[index]);
        }
    }
    for pair in 0..8 {
        out.line(&format!(
            "v_cvt_pk_f32_fp8 v[{widened}:{}], v{} op_sel:[{},0]",
            widened + 1,
            bank + 8 + pair / 2,
            pair % 2
        ));
        for half in 0..2 {
            for &r in rows {
                let accumulator = row(r, ACCUMULATOR + pair * 2 + half);
                out.line(&format!(
                    "v_mul_f32 v{accumulator}, v{accumulator}, v{}",
                    row(r, ALPHA)
                ));
                out.line(&format!(
                    "v_fmac_f32 v{accumulator}, v{}, v{}",
                    row(r, WEIGHT),
                    widened + half
                ));
            }
        }
    }
}

/// The position loop of a workgroup that holds `count` rows: whole turns while every row reaches
/// both banks, then one bank at a time, each row masked to its own end.
fn position_loop(out: &mut Source, count: u32, kv_row: usize, cache: Cache) {
    let rows: Vec<u32> = (0..count).collect();
    let label = |name: &str| format!(".L{name}{count}");
    out.label(&label("wide"));
    out.line("s_cmp_ge_u32 s22, s15");
    out.line("s_cbranch_scc1 .Lmerge");
    out.line("s_add_u32 s55, s22, s48");
    addresses_at(out, "s22", Some("s55"), kv_row, cache);
    out.line("s_add_u32 s38, s22, s50");
    out.line("s_cmp_gt_u32 s38, s14");
    out.line(&format!("s_cbranch_scc1 {}", label("partial")));
    load_bank(out, BANK[0], ADDRESS_A, cache);
    load_bank(out, BANK[1], ADDRESS_B, cache);
    // the second bank's loads may still be in flight: four of them, or the FP8 cache's three
    out.line(if cache == Cache::Fp8 {
        "s_wait_loadcnt 0x3"
    } else {
        "s_wait_loadcnt 0x4"
    });
    fold(out, &rows, BANK[0], cache);
    out.line("s_wait_loadcnt 0x0");
    fold(out, &rows, BANK[1], cache);
    out.line("s_add_u32 s22, s22, s49");
    out.line(&format!("s_branch {}", label("wide")));
    out.comment("A turn some row does not wholly reach: both banks read at once, each under the");
    out.comment("mask of the positions any row reaches, then each row folded under its own mask —");
    out.comment("bank before bank, so every lane group still walks its positions in order.");
    out.label(&label("partial"));
    out.line("s_mov_b32 s56, exec_lo");
    for (bank, position, address, first) in [
        (BANK[0], TAIL_POSITION, ADDRESS_A, "s22"),
        (BANK[1], TAIL_SECOND, ADDRESS_B, "s55"),
    ] {
        out.line(&format!("v_mov_b32 v{position}, {first}"));
        out.line(&format!("v_add_u32 v{position}, v{GROUP_BIT}, v{position}"));
        out.line(&format!("v_cmp_lt_u32 vcc_lo, v{position}, s15"));
        out.line("s_and_b32 exec_lo, s56, vcc_lo");
        load_bank(out, bank, address, cache);
        out.line("s_mov_b32 exec_lo, s56");
    }
    out.line("s_wait_loadcnt 0x0");
    for (bank, position) in [(BANK[0], TAIL_POSITION), (BANK[1], TAIL_SECOND)] {
        for &r in &rows {
            // **The comparison runs under the whole mask, not the row before's**: a comparison
            // writes zero for a lane the mask has turned off.
            out.line(&format!("v_cmp_lt_u32 vcc_lo, v{position}, s{}", ENDS + r));
            out.line("s_and_b32 exec_lo, s56, vcc_lo");
            out.line(&format!("s_cbranch_execz .Lskip{count}_{bank}_{r}"));
            fold(out, &[r], bank, cache);
            out.label(&format!(".Lskip{count}_{bank}_{r}"));
            out.line("s_mov_b32 exec_lo, s56");
        }
    }
    out.line("s_add_u32 s22, s22, s49");
    out.line(&format!("s_branch {}", label("wide")));
}

/// **Row `r`'s two position groups folded into one, then its partial sums written to its slot of
/// local memory**: the fused program's merge inside a wave and its store, with the row's registers.
fn publish_row(out: &mut Source, r: u32) {
    let (maximum, total) = (row(r, MAXIMUM), row(r, TOTAL));
    let (other, merged, own_weight, other_weight) =
        (OTHER_MAXIMUM, MERGED_MAXIMUM, OWN_WEIGHT, OTHER_WEIGHT);
    out.line(&format!(
        "v_mov_b32 v{other}, v{maximum} row_ror:8 row_mask:0xf bank_mask:0xf"
    ));
    out.line(&format!("v_max_f32 v{merged}, v{maximum}, v{other}"));
    out.line(&format!("v_max_f32 v{merged}, v{merged}, 0xff7fffff"));
    out.line(&format!("v_sub_f32 v{own_weight}, v{maximum}, v{merged}"));
    out.line(&format!("v_mul_f32 v{own_weight}, {LOG2E}, v{own_weight}"));
    out.line(&format!("v_exp_f32 v{own_weight}, v{own_weight}"));
    out.line(&format!("v_sub_f32 v{other_weight}, v{other}, v{merged}"));
    out.line(&format!(
        "v_mul_f32 v{other_weight}, {LOG2E}, v{other_weight}"
    ));
    out.line(&format!("v_exp_f32 v{other_weight}, v{other_weight}"));
    out.line(&format!("v_mov_b32 v{maximum}, v{merged}"));
    out.line(&format!(
        "v_mov_b32 v{OTHER_TOTAL}, v{total} row_ror:8 row_mask:0xf bank_mask:0xf"
    ));
    out.line(&format!("v_mul_f32 v{total}, v{total}, v{own_weight}"));
    out.line(&format!(
        "v_fmac_f32 v{total}, v{OTHER_TOTAL}, v{other_weight}"
    ));
    for element in 0..16 {
        let accumulator = row(r, ACCUMULATOR + element);
        out.line(&format!(
            "v_mov_b32 v{OTHER_WORD}, v{accumulator} row_ror:8 row_mask:0xf bank_mask:0xf"
        ));
        out.line(&format!(
            "v_mul_f32 v{accumulator}, v{accumulator}, v{own_weight}"
        ));
        out.line(&format!(
            "v_fmac_f32 v{accumulator}, v{OTHER_WORD}, v{other_weight}"
        ));
    }
    let base = r * SLOT;
    out.comment("the first eight lanes of each half hold that half's whole row");
    out.line(&format!("v_cmp_gt_u32 vcc_lo, 8, v{LANE15}"));
    out.line("s_mov_b32 s56, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    for quad in 0..4 {
        let first = row(r, ACCUMULATOR + quad * 4);
        out.line(&format!(
            "ds_store_b128 v{SLOT_ROW}, v[{}:{}] offset:{}",
            first,
            first + 3,
            base + quad * 16
        ));
    }
    out.line("s_mov_b32 exec_lo, s56");
    out.line(&format!("v_cmp_eq_u32_e32 vcc_lo, 0, v{LANE15}"));
    out.line("s_and_saveexec_b32 s56, vcc_lo");
    out.line(&format!(
        "ds_store_b32 v{SLOT_TOTALS}, v{maximum} offset:{}",
        base + MAXOFF
    ));
    out.line(&format!(
        "ds_store_b32 v{SLOT_TOTALS}, v{total} offset:{}",
        base + SUMOFF
    ));
    out.line("s_mov_b32 exec_lo, s56");
}

/// **The merge across waves and slices**: wave `2t + h` folds head `h` of the run's row `t`. The
/// fused program's merge, with the row's own place in the pass for its scratch block, its answer
/// and its counter.
fn merge(out: &mut Source, query_row: usize) {
    let end = ".Ldone";
    out.line("s_lshr_b32 s58, s20, 1");
    out.line("s_and_b32 s59, s20, 1");
    out.line("s_cmp_lt_u32 s58, s37");
    out.line(&format!("s_cbranch_scc0 {end}"));
    out.comment("this wave's row of the pass and its head");
    out.line("s_add_u32 s61, s36, s58");
    out.line(&format!("v_add_u32 v{HEAD}, s59, v3"));
    out.scalar_times("s63", "s61", query_row);
    out.line(&format!("v_lshlrev_b32 v{ANSWER}, 7, v{HEAD}"));
    out.line(&format!("v_add_u32 v{ANSWER}, s63, v{ANSWER}"));
    out.line(&format!("v_add_u32 v{ANSWER}, v{ANSWER}, v{LANE4}"));
    out.comment("its slot of local memory, and where its head's maxima and row sit in it");
    out.line(&format!("s_mul_i32 s64, s58, {SLOT}"));
    out.line("s_lshl_b32 s65, s59, 2");
    out.line(&format!("v_mov_b32 v{MAXIMA_AT}, s64"));
    out.line(&format!("v_add_u32 v{MAXIMA_AT}, s65, v{MAXIMA_AT}"));
    out.comment(
        "Every wave's maximum and total in flight at once, then the fused program's fold in",
    );
    out.comment(
        "its own order: the maximum over the waves, each wave's weight, and the weighted sum",
    );
    out.comment("wave after wave. Only when the reads are waited for moves; no rounding does.");
    for wave in 0..WAVES {
        out.line(&format!(
            "ds_load_b32 v{}, v{MAXIMA_AT} offset:{}",
            MAXIMA + wave,
            MAXOFF + 8 * wave
        ));
    }
    for wave in 0..WAVES {
        out.line(&format!(
            "ds_load_b32 v{}, v{MAXIMA_AT} offset:{}",
            TOTALS + wave,
            SUMOFF + 8 * wave
        ));
    }
    out.line("s_wait_dscnt 0x0");
    out.line(&format!("v_mov_b32 v{MAX}, 0xff800000"));
    for wave in 0..WAVES {
        out.line(&format!("v_max_f32 v{MAX}, v{MAX}, v{}", MAXIMA + wave));
    }
    out.comment("an empty slice holds the starting maximum; clamping turns its weight into zero");
    out.line(&format!("v_max_f32 v{MAX}, v{MAX}, 0xff7fffff"));
    out.line(&format!("v_mov_b32 v{TOTAL_SUM}, 0"));
    for register in SUM {
        out.line(&format!("v_mov_b32 v{register}, 0"));
    }
    for wave in 0..WAVES {
        let weight = MAXIMA + wave;
        out.line(&format!("v_sub_f32 v{weight}, v{weight}, v{MAX}"));
        out.line(&format!("v_mul_f32 v{weight}, {LOG2E}, v{weight}"));
        out.line(&format!("v_exp_f32 v{weight}, v{weight}"));
    }
    out.line(&format!("v_lshlrev_b32 v{ROWS_AT}, 4, v1"));
    out.line("s_lshl_b32 s65, s59, 9");
    out.line("s_add_u32 s65, s65, s64");
    out.line(&format!("v_add_u32 v{ROWS_AT}, s65, v{ROWS_AT}"));
    for first in (0..WAVES).step_by(BATCH.len()) {
        for (index, bank) in BATCH.iter().enumerate() {
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v{ROWS_AT} offset:{}",
                bank,
                bank + 3,
                1024 * (first + index as u32)
            ));
        }
        out.line("s_wait_dscnt 0x0");
        for (index, bank) in BATCH.iter().enumerate() {
            let wave = first + index as u32;
            out.line(&format!(
                "v_fmac_f32 v{TOTAL_SUM}, v{}, v{}",
                TOTALS + wave,
                MAXIMA + wave
            ));
            for (element, register) in SUM.iter().enumerate() {
                out.line(&format!(
                    "v_fmac_f32 v{register}, v{}, v{}",
                    bank + element as u32,
                    MAXIMA + wave
                ));
            }
        }
    }
    out.line("s_cmp_eq_u32 s41, 0");
    out.line("s_cbranch_scc1 .Lwhole");
    out.comment("this row's own scratch block: its maxima and totals, its rows and its counters");
    out.line("s_mul_i32 s66, s62, s61");
    out.line("s_add_u32 s68, s12, s66");
    out.line("s_addc_u32 s69, s13, 0");
    out.line("s_add_u32 s70, s44, s66");
    out.line("s_addc_u32 s71, s45, 0");
    out.line("s_add_u32 s72, s46, s66");
    out.line("s_addc_u32 s73, s47, 0");
    out.line(&format!("v_readfirstlane_b32 s52, v{HEAD}"));
    out.line("s_lshl_b32 s53, s52, s40");
    out.line("s_add_u32 s54, s53, s39");
    out.line("s_add_u32 s74, s41, 1");
    out.line(&format!("v_lshlrev_b32 v{LANE16}, 4, v1"));
    out.comment("this slice's maximum and total");
    out.line("s_lshl_b32 s55, s54, 4");
    out.line(&format!("v_mov_b32 v{PUBLISHED_AT}, s55"));
    out.line(&format!("v_mov_b32 v{PUBLISHED}, v{MAX}"));
    out.line(&format!("v_mov_b32 v{}, v{TOTAL_SUM}", PUBLISHED + 1));
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v1");
    out.line("s_mov_b32 s56, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line(&format!(
        "global_store_dwordx2 v{PUBLISHED_AT}, v[{PUBLISHED}:{}], s[70:71] scope:SCOPE_DEV",
        PUBLISHED + 1
    ));
    out.line("s_mov_b32 exec_lo, s56");
    out.comment("and the row it accumulated, four elements a lane");
    out.line("s_lshl_b32 s55, s54, 9");
    out.line(&format!("v_mov_b32 v{PUBLISHED_ROW_AT}, s55"));
    out.line(&format!(
        "v_add_u32 v{PUBLISHED_ROW_AT}, v{LANE16}, v{PUBLISHED_ROW_AT}"
    ));
    out.line(&format!(
        "global_store_dwordx4 v{PUBLISHED_ROW_AT}, v[{}:{}], s[68:69] scope:SCOPE_DEV",
        SUM[0], SUM[3]
    ));
    out.line("s_wait_storecnt 0x0");
    out.line("s_wait_loadcnt 0x0");
    out.line("s_wait_storecnt 0x0");
    out.comment("announce the slice");
    out.line(&format!("v_mov_b32 v{COUNTER_AT}, s52"));
    out.line(&format!("v_lshlrev_b32 v{COUNTER_AT}, 2, v{COUNTER_AT}"));
    out.line(&format!("v_mov_b32 v{ONE}, 1"));
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v1");
    out.line("s_mov_b32 s56, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line(&format!(
        "global_atomic_add_u32 v{ANNOUNCED}, v{COUNTER_AT}, v{ONE}, s[72:73] th:TH_ATOMIC_RETURN scope:SCOPE_DEV"
    ));
    out.line("s_wait_loadcnt 0x0");
    out.line("s_wait_storecnt 0x0");
    out.line("s_mov_b32 exec_lo, s56");
    out.line(&format!("v_readfirstlane_b32 s75, v{ANNOUNCED}"));
    out.line("s_add_u32 s75, s75, 1");
    out.line("s_cmp_lg_u32 s75, s74");
    out.line(&format!("s_cbranch_scc1 {end}"));
    out.comment("the last slice folds every slice of this head: every slice's maximum, total and");
    out.comment("row in flight at once, then the fused program's fold in its own order");
    out.line("s_lshl_b32 s76, s53, 4");
    out.line("s_lshl_b32 s77, s53, 9");
    out.line(&format!("v_mov_b32 v{SLICE_HEADERS_AT}, s76"));
    out.line(&format!("v_mov_b32 v{SLICE_ROWS_AT}, s77"));
    out.line(&format!(
        "v_add_u32 v{SLICE_ROWS_AT}, v{LANE16}, v{SLICE_ROWS_AT}"
    ));
    out.line("s_cmp_eq_u32 s74, 4");
    out.line("s_cbranch_scc1 .Lfourslices");
    out.line(&format!("s_cmp_eq_u32 s74, {SLICES_MOST}"));
    out.line("s_cbranch_scc1 .Leightslices");
    // Where slice `s`'s row waits for the fold: the first four in the banks a wave's rows were
    // read into, the rest in the waves' totals, which the fold across waves is done with.
    let row_of = |slice: u32| match BATCH.get(slice as usize) {
        Some(bank) => *bank,
        None => TOTALS + 4 * (slice - BATCH.len() as u32),
    };
    for (label, slices) in [
        (None, 2u32),
        (Some(".Lfourslices"), 4),
        (Some(".Leightslices"), SLICES_MOST),
    ] {
        if let Some(label) = label {
            out.label(label);
        }
        for slice in 0..slices {
            out.line(&format!(
                "global_load_dwordx2 v[{}:{}], v{SLICE_HEADERS_AT}, s[70:71] offset:{} scope:SCOPE_DEV",
                MAXIMA + 2 * slice,
                MAXIMA + 2 * slice + 1,
                16 * slice
            ));
            let bank = row_of(slice);
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{SLICE_ROWS_AT}, s[68:69] offset:{} scope:SCOPE_DEV",
                bank,
                bank + 3,
                512 * slice
            ));
        }
        out.line("s_wait_loadcnt 0x0");
        out.line(&format!("v_mov_b32 v{MAX}, 0xff800000"));
        for slice in 0..slices {
            out.line(&format!(
                "v_max_f32 v{MAX}, v{MAX}, v{}",
                MAXIMA + 2 * slice
            ));
        }
        out.line(&format!("v_max_f32 v{MAX}, v{MAX}, 0xff7fffff"));
        out.line(&format!("v_mov_b32 v{TOTAL_SUM}, 0"));
        for register in SUM {
            out.line(&format!("v_mov_b32 v{register}, 0"));
        }
        for slice in 0..slices {
            out.line(&format!(
                "v_sub_f32 v{WEIGHT_TEMP}, v{}, v{MAX}",
                MAXIMA + 2 * slice
            ));
            out.line(&format!(
                "v_mul_f32 v{WEIGHT_TEMP}, {LOG2E}, v{WEIGHT_TEMP}"
            ));
            out.line(&format!("v_exp_f32 v{WEIGHT_TEMP}, v{WEIGHT_TEMP}"));
            out.line("s_nop 1");
            out.line(&format!(
                "v_fmac_f32 v{TOTAL_SUM}, v{}, v{WEIGHT_TEMP}",
                MAXIMA + 2 * slice + 1
            ));
            for (element, register) in SUM.iter().enumerate() {
                out.line(&format!(
                    "v_fmac_f32 v{register}, v{}, v{WEIGHT_TEMP}",
                    row_of(slice) + element as u32
                ));
            }
        }
        out.line("s_branch .Lslicesfolded");
    }
    out.label(".Lslicesfolded");
    out.comment("the counter goes back to zero for the next step; every other slice has passed it");
    out.line(&format!("v_mov_b32 v{ONE}, 0"));
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v1");
    out.line("s_mov_b32 s56, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line(&format!(
        "global_store_dword v{COUNTER_AT}, v{ONE}, s[72:73] scope:SCOPE_DEV"
    ));
    out.line("s_wait_storecnt 0x0");
    out.line("s_wait_loadcnt 0x0");
    out.line("s_wait_storecnt 0x0");
    out.line("s_mov_b32 exec_lo, s56");
    out.label(".Lwhole");
    out.line(&format!("v_rcp_f32 v{TOTAL_SUM}, v{TOTAL_SUM}"));
    out.line("s_nop 1");
    for register in SUM {
        out.line(&format!("v_mul_f32 v{register}, v{register}, v{TOTAL_SUM}"));
    }
    out.line(&format!("v_lshlrev_b32 v{ANSWER_BYTES}, 2, v{ANSWER}"));
    out.line(&format!(
        "global_store_dwordx4 v{ANSWER_BYTES}, v[{}:{}], s[4:5]",
        SUM[0], SUM[3]
    ));
}

pub fn write() -> String {
    write_at(WHOLE)
}

/// **The same program over the dense engine's FP8 cache** (ADR-0050 amendment of 2026-11-27): each
/// row answers what the fused FP8 program answers for it, from codes every row of the run reads
/// once.
pub fn write_fp8() -> String {
    write_at(WHOLE_FP8)
}

/// The file [`write_fp8`] is written to.
pub const FP8_FILE: &str = "attention_decode_rows_fp8_gfx1201_v1.s";

/// **The FP8 rows program over one card's share of the dense engine's heads** (the group's slice
/// of the same amendment): the program emitted at the share's geometry over its own FP8 row.
pub fn write_fp8_share(key_heads: u32) -> String {
    write_at(super::attention_decode::share_fp8(key_heads))
}

/// The file a share's FP8 rows program is written to.
pub fn fp8_share_file(key_heads: u32) -> &'static str {
    match key_heads {
        1 => "attention_decode_rows_fp8_h4_gfx1201_v1.s",
        2 => "attention_decode_rows_fp8_h8_gfx1201_v1.s",
        3 => "attention_decode_rows_fp8_h12_gfx1201_v1.s",
        _ => "attention_decode_rows_fp8_h16_gfx1201_v1.s",
    }
}

/// **The same program over one card's share of the dense engine's heads on a tensor-parallel
/// group** (ADR-0049 slice S24-7b): `key_heads` key heads and their four query heads each, a query
/// row of the card's heads and a cache row of its key heads; every row of every head answers what
/// the thirty-two-head program answers for it.
pub fn write_share(key_heads: u32) -> String {
    write_at(super::attention_decode::share(key_heads))
}

/// The file a share's program is written to.
pub fn share_file(key_heads: u32) -> &'static str {
    match key_heads {
        1 => "attention_decode_rows_h4_gfx1201_v1.s",
        2 => "attention_decode_rows_h8_gfx1201_v1.s",
        3 => "attention_decode_rows_h12_gfx1201_v1.s",
        _ => "attention_decode_rows_h16_gfx1201_v1.s",
    }
}

#[allow(clippy::too_many_lines)]
/// **The routed engine's verify reader** (OLMoE, ADR-0066 amendment of 2026-11-05): the same
/// program at sixteen query heads over sixteen key heads of a hundred and twenty-eight, one query
/// head a key head, with no rotary: each row's query arrives normed and rotated, so a row answers
/// what the routed engine's decode reader (`attention_decode_fused::write_mha128`) answers for it.
pub fn write_mha128() -> String {
    write_at(super::attention_decode::MHA128)
}

/// The routed engine's verify reader's file.
pub const MHA128_FILE: &str = "attention_decode_rows_mha128_gfx1201_v1.s";

/// **The routed engine's verify reader over one card's share of `key_heads` key heads**
/// (`attention_decode::mha128_share`): every row of every head answers what [`write_mha128`] answers for it.
pub fn write_mha128_share(key_heads: u32) -> String {
    write_at(super::attention_decode::mha128_share(key_heads))
}

/// The file [`write_mha128_share`] is written to.
pub const fn mha128_share_file(key_heads: u32) -> &'static str {
    match key_heads {
        4 => "attention_decode_rows_mha128_h4_gfx1201_v1.s",
        _ => "attention_decode_rows_mha128_h8_gfx1201_v1.s",
    }
}

fn write_at(geometry: DecodeGeometry) -> String {
    let DecodeGeometry {
        groups,
        real_groups,
        query_row,
        kv_row,
        ratio,
        folds,
        ..
    } = geometry;
    assert!(
        (ratio == 4 && folds) || (ratio == 1 && !folds),
        "the dense heads fold their rotary, the routed engine's arrive rotated"
    );
    let (query_row, kv_row) = (query_row as usize, kv_row as usize);
    let mut out = if !folds {
        Source::new(
            MHA128_FILE,
            &format!(
                "Project-owned gfx1201 decode attention over runs of a seat's consecutive rows for the routed engine (OLMoE, ADR-0066): {} heads of one hundred and twenty-eight over as many key heads, one query head to a key head, a query row of {query_row} and a cache row of {kv_row} elements. The thirty-two-head program emitted at this geometry with no rotary, each row's query arriving normed and rotated: one workgroup answers up to three rows of one seat for two query heads and one slice, and every row's arithmetic is the routed decode reader's own.",
                geometry.heads()
            ),
        )
    } else if geometry.cache == Cache::Fp8 && !geometry.whole() {
        Source::new(
            fp8_share_file(geometry.heads() / 4),
            &format!(
                "Project-owned gfx1201 decode attention over runs of a seat's consecutive rows over the dense engine's FP8 cache of one card's share of a tensor-parallel group's heads (ADR-0050 amendment of 2026-11-27): {} heads of one hundred and twenty-eight over {} key heads, a query row of {query_row} and a cache row of {kv_row} elements. The whole model's FP8 rows program emitted at this geometry: every row answers the fused FP8 step's bits for its heads.",
                geometry.heads(),
                geometry.heads() / 4
            ),
        )
    } else if geometry.cache == Cache::Fp8 {
        Source::new(
            FP8_FILE,
            "Project-owned gfx1201 decode attention over runs of a seat's consecutive rows over the dense engine's FP8 cache (ADR-0050 amendment of 2026-11-27, lossy, the operator's word only), the speculative verify pass's attention: the half-precision rows program's workgroup and arguments, each bank of the seat's cache read once for the run as E4M3 codes (a key's power-of-two scale beside them) and widened once for every row; each row's arithmetic is the fused FP8 program's for that row.",
        )
    } else if geometry.whole() {
        Source::new(
            "attention_decode_rows_gfx1201_v1.s",
            "Project-owned gfx1201 decode attention over runs of a seat's consecutive rows, the speculative verify pass's attention: one workgroup answers up to three rows of one seat for two query heads and one slice, loading each bank of the seat's keys and values once for every row, and every row's arithmetic is the fused single-step program's own.",
        )
    } else {
        Source::new(
            share_file(geometry.heads() / 4),
            &format!(
                "Project-owned gfx1201 decode attention over runs of a seat's consecutive rows over one card's share of a tensor-parallel group's heads (ADR-0049 S24-7b): {} heads of one hundred and twenty-eight over {} key heads, a query row of {query_row} and a cache row of {kv_row} elements. The thirty-two-head program emitted at this geometry: one workgroup answers up to three rows of one seat for two query heads and one slice, and every row's arithmetic is the fused single-step program's own.",
                geometry.heads(),
                geometry.heads() / 4
            ),
        )
    };
    out.comment(
        "s[4:5] answer, s[6:7] query, s[8:9] keys, s[10:11] values, s[12:13] the slices' rows,",
    );
    out.comment(
        "s[16:17] where each row stands, s62 a row's scratch stride, s40/s41 the slice shift and",
    );
    out.comment(
        "mask, s[24:27] the rotary tables, s[44:45] the slices' maxima, s[46:47] the counters,",
    );
    out.comment("and from 0x60 the run table: a run's first row of the pass and its count");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line("s_load_dwordx2 s[16:17], s[0:1], 0x28");
    out.line("s_load_dword s62, s[0:1], 0x30");
    out.line("s_load_dwordx2 s[40:41], s[0:1], 0x38");
    out.line("s_load_dwordx4 s[24:27], s[0:1], 0x40");
    out.line("s_load_dwordx4 s[44:47], s[0:1], 0x50");
    out.line("s_wait_kmcnt 0x0");
    out.comment("the identifier: the group of heads in the low bits, then the slice, then the run");
    out.line(&format!("s_and_b32 s38, ttmp9, {}", groups - 1));
    if real_groups < groups {
        out.comment("a padding group of a share whose groups are no power of two answers nothing");
        out.line(&format!("s_cmp_ge_u32 s38, {real_groups}"));
        out.line("s_cbranch_scc1 .Ldone");
    }
    out.line("v_mov_b32 v3, s38");
    out.line("v_lshlrev_b32 v3, 1, v3");
    out.line(&format!(
        "s_lshr_b32 s33, ttmp9, {}",
        groups.trailing_zeros()
    ));
    out.line("s_and_b32 s39, s33, s41");
    out.line("s_lshr_b32 s34, s33, s40");
    out.line("s_lshl_b32 s15, s34, 2");
    out.line(&format!("s_add_u32 s15, s15, {RUN_TABLE_OFFSET:#x}"));
    out.line("s_load_dword s35, s[0:1], s15");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_and_b32 s36, s35, 0xffff");
    out.line("s_lshr_b32 s37, s35, 16");
    out.comment("every row's position and end, its index clamped to the run's last row so a");
    out.comment("register set past the count reads a real row and is never folded; the last row's");
    out.comment("entry names the seat's block table row");
    out.line("s_sub_u32 s33, s37, 1");
    for r in 0..ROWS {
        out.line(&format!("s_min_u32 s38, s33, {r}"));
        out.line("s_add_u32 s38, s38, s36");
        out.line("s_lshl_b32 s38, s38, 4");
        out.line(&format!("s_load_dword s{}, s[16:17], s38", POSITIONS + r));
        if r + 1 == ROWS {
            out.line("s_load_dwordx2 s[52:53], s[16:17], s38 offset:0x8");
        }
    }
    out.line("s_wait_kmcnt 0x0");
    for r in 0..ROWS {
        out.line(&format!("s_add_u32 s{}, s{}, 1", ENDS + r, POSITIONS + r));
    }
    out.line(&format!("s_mov_b32 s15, s{}", ENDS + ROWS - 1));
    out.line("s_mov_b64 s[2:3], s[52:53]");
    out.line(&format!("s_mov_b32 s14, s{ENDS}"));
    out.comment("the lane, the wave, and the addresses every row's query and merge reuse");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_readfirstlane_b32 s20, v2");
    out.line(&format!("v_lshlrev_b32 v{HEAD_ELEMENTS}, 7, v3"));
    out.line(&format!("v_lshlrev_b32 v{LANE4}, 2, v1"));
    out.line(&format!("v_lshlrev_b32 v{LANE8}, 3, v1"));
    out.line(&format!("v_and_b32 v{LANE7}, 7, v1"));
    out.comment("the wave's own block of local memory: four elements a lane in, sixteen out");
    out.line(&format!("v_lshlrev_b32 v{SCRATCH}, 10, v2"));
    out.line(&format!("v_lshlrev_b32 v{STAGE_STORE}, 4, v1"));
    out.line(&format!(
        "v_add_u32 v{STAGE_STORE}, v{SCRATCH}, v{STAGE_STORE}"
    ));
    out.line(&format!("v_lshrrev_b32 v{STAGE_LOAD}, 4, v1"));
    out.line(&format!("v_lshlrev_b32 v{STAGE_LOAD}, 9, v{STAGE_LOAD}"));
    out.line(&format!(
        "v_add_u32 v{STAGE_LOAD}, v{SCRATCH}, v{STAGE_LOAD}"
    ));
    out.line(&format!("v_lshlrev_b32 v{SCRATCH}, 6, v{LANE7}"));
    out.line(&format!(
        "v_add_u32 v{STAGE_LOAD}, v{STAGE_LOAD}, v{SCRATCH}"
    ));
    out.comment(
        "Each row's query, rotated to its own position the way the single step rotates it,",
    );
    out.comment(
        "then spread through local memory from four elements a lane to sixteen. Every row's",
    );
    out.comment("reads are in flight together, staged in its own accumulator.");
    for r in 0..ROWS {
        let staged = row(r, ACCUMULATOR);
        out.line(&format!("s_min_u32 s38, s33, {r}"));
        out.line("s_add_u32 s38, s38, s36");
        out.scalar_times("s38", "s38", query_row);
        out.line(&format!(
            "v_add_u32 v{}, s38, v{HEAD_ELEMENTS}",
            staged + 12
        ));
        out.line(&format!("v_add_u32 v{0}, v{0}, v{LANE4}", staged + 12));
        out.line(&format!("v_lshlrev_b32 v{0}, 2, v{0}", staged + 12));
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{}, s[6:7]",
            staged,
            staged + 3,
            staged + 12
        ));
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{}, s[6:7] offset:512",
            staged + 4,
            staged + 7,
            staged + 12
        ));
        if folds {
            out.line(&format!("s_mul_i32 s38, s{}, 256", POSITIONS + r));
            out.line(&format!("v_add_u32 v{}, s38, v{LANE8}", staged + 13));
            out.line(&format!(
                "global_load_dwordx2 v[{}:{}], v{}, s[24:25]",
                staged + 8,
                staged + 9,
                staged + 13
            ));
            out.line(&format!(
                "global_load_dwordx2 v[{}:{}], v{}, s[26:27]",
                staged + 10,
                staged + 11,
                staged + 13
            ));
        }
    }
    out.line("s_wait_loadcnt 0x0");
    for r in 0..ROWS {
        let staged = row(r, ACCUMULATOR);
        for head in (0..2).filter(|_| folds) {
            let at = staged + head * 4;
            rotate(&mut out, at, at + 1, staged + 8, staged + 10);
            rotate(&mut out, at + 2, at + 3, staged + 9, staged + 11);
        }
        out.line(&format!(
            "ds_store_b128 v{STAGE_STORE}, v[{}:{}] offset:{}",
            staged,
            staged + 3,
            r * SLOT
        ));
        out.line(&format!(
            "ds_store_b128 v{STAGE_STORE}, v[{}:{}] offset:{}",
            staged + 4,
            staged + 7,
            r * SLOT + 512
        ));
    }
    out.line("s_wait_dscnt 0x0");
    for r in 0..ROWS {
        for quad in 0..4 {
            let query = row(r, QUERY + quad * 4);
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v{STAGE_LOAD} offset:{}",
                query,
                query + 3,
                r * SLOT + quad * 16
            ));
        }
    }
    out.line("s_wait_dscnt 0x0");
    for r in 0..ROWS {
        out.line(&format!("v_mov_b32 v{}, 0xff800000", row(r, MAXIMUM)));
        out.line(&format!("v_mov_b32 v{}, 0", row(r, TOTAL)));
        for element in 0..16 {
            out.line(&format!("v_mov_b32 v{}, 0", row(r, ACCUMULATOR + element)));
        }
    }
    out.comment("where this lane reads the cache, as the single step reads it");
    if ratio == 1 {
        out.comment(
            "one query head a key head: each half of the wave reads its own head's key head",
        );
        out.line(&format!("v_lshrrev_b32 v{LANE_BASE}, 4, v1"));
        out.line(&format!("v_add_u32 v{LANE_BASE}, v3, v{LANE_BASE}"));
    } else {
        out.line(&format!("v_lshrrev_b32 v{LANE_BASE}, 2, v3"));
    }
    out.line(&format!("v_lshlrev_b32 v{LANE_BASE}, 7, v{LANE_BASE}"));
    out.line(&format!("v_lshrrev_b32 v{GROUP_BIT}, 3, v1"));
    out.line(&format!("v_and_b32 v{GROUP_BIT}, 1, v{GROUP_BIT}"));
    out.vector_times(&format!("v{SCRATCH}"), &format!("v{GROUP_BIT}"), kv_row);
    out.line(&format!("v_add_u32 v{LANE_BASE}, v{LANE_BASE}, v{SCRATCH}"));
    out.line(&format!("v_lshlrev_b32 v{SCRATCH}, 4, v{LANE7}"));
    out.line(&format!("v_add_u32 v{LANE_BASE}, v{LANE_BASE}, v{SCRATCH}"));
    if geometry.cache == Cache::Fp8 {
        out.comment("what does not move of a scale's address: the key head's sixteen scales and");
        out.comment("the lane group's place in the wave's run");
        out.line(&format!("v_lshrrev_b32 v{FP8_LANE_SCALE}, 2, v3"));
        out.line(&format!(
            "v_lshlrev_b32 v{FP8_LANE_SCALE}, {}, v{FP8_LANE_SCALE}",
            (4 * super::BLOCK_POSITIONS).trailing_zeros()
        ));
        out.line(&format!("v_lshlrev_b32 v{SCRATCH}, 2, v{GROUP_BIT}"));
        out.line(&format!(
            "v_add_u32 v{FP8_LANE_SCALE}, v{FP8_LANE_SCALE}, v{SCRATCH}"
        ));
    }
    out.line(&format!("s_mov_b32 s48, {}", WAVES * POSITIONS_PER_WAVE));
    out.line("s_lshl_b32 s48, s48, s40");
    out.line("s_lshl_b32 s49, s48, 1");
    out.line("s_add_u32 s50, s48, 2");
    out.line(&format!(
        "s_lshl_b32 s43, s39, {}",
        (WAVES * POSITIONS_PER_WAVE).trailing_zeros()
    ));
    out.line("s_lshl_b32 s22, s20, 1");
    out.line("s_add_u32 s22, s43, s22");
    out.comment("the run's last position, which every block-table read is clamped to");
    out.line("s_sub_u32 s61, s15, 1");
    for count in 1..ROWS {
        out.line(&format!("s_cmp_eq_u32 s37, {count}"));
        out.line(&format!("s_cbranch_scc1 .Lwide{count}"));
    }
    out.line(&format!("s_branch .Lwide{ROWS}"));
    for count in 1..=ROWS {
        position_loop(&mut out, count, kv_row, geometry.cache);
    }
    out.label(".Lmerge");
    out.comment("where a row's partial sums go in its slot: the single step's own addresses");
    out.line(&format!("v_lshrrev_b32 v{LANE15}, 4, v1"));
    out.line(&format!("v_lshlrev_b32 v{SLOT_ROW}, 10, v2"));
    out.line(&format!("v_lshlrev_b32 v{SLOT_TOTALS}, 9, v{LANE15}"));
    out.line(&format!(
        "v_add_u32 v{SLOT_ROW}, v{SLOT_ROW}, v{SLOT_TOTALS}"
    ));
    out.line(&format!("v_lshlrev_b32 v{SLOT_TOTALS}, 6, v{LANE7}"));
    out.line(&format!(
        "v_add_u32 v{SLOT_ROW}, v{SLOT_ROW}, v{SLOT_TOTALS}"
    ));
    out.line(&format!("v_lshlrev_b32 v{SLOT_TOTALS}, 1, v2"));
    out.line(&format!(
        "v_add_u32 v{SLOT_TOTALS}, v{SLOT_TOTALS}, v{LANE15}"
    ));
    out.line(&format!("v_lshlrev_b32 v{SLOT_TOTALS}, 2, v{SLOT_TOTALS}"));
    out.line(&format!("v_and_b32 v{LANE15}, 15, v1"));
    for r in 0..ROWS {
        if r > 0 {
            out.line(&format!("s_cmp_gt_u32 s37, {r}"));
            out.line("s_cbranch_scc0 .Lpublished");
        }
        publish_row(&mut out, r);
    }
    out.label(".Lpublished");
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    merge(&mut out, query_row);
    out.label(".Ldone");
    out.line("s_wait_loadcnt 0x0");
    out.line("s_wait_storecnt 0x0");
    out.line("s_endpgm");
    out.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Every block-table read is of a position the run holds** (PM review M1): the second
    /// bank's index is clamped to the run's last position before the table is read, and the
    /// first bank's is read only after the loop has checked it is inside the run.
    #[test]
    fn every_table_read_stays_inside_the_seats_positions() {
        let text = write();
        let lines: Vec<&str> = text.lines().map(str::trim).collect();
        let mut reads = 0;
        for (index, line) in lines.iter().enumerate() {
            if line.starts_with("s_load_dword s59, s[2:3]") {
                reads += 1;
                assert_eq!(
                    lines[index - 3],
                    "s_min_u32 s58, s55, s61",
                    "an unclamped read"
                );
            }
        }
        assert!(reads > 0);
        assert!(lines.contains(&"s_sub_u32 s61, s15, 1"));
    }

    #[test]
    fn the_slot_is_the_fused_programs_segment() {
        // `chunk.rs`'s `ATTENTION_DECODE_GROUP_SEGMENT` for two heads a group and sixteen waves.
        assert_eq!(SLOT, 16 * 512 * 2 + 16 * 8 * 2);
    }

    #[test]
    fn every_row_count_has_its_loop_and_no_old_counters() {
        let text = write();
        for count in 1..=ROWS {
            assert!(text.contains(&format!(".Lwide{count}:")));
            assert!(text.contains(&format!(".Lpartial{count}:")));
        }
        assert!(!text.contains("vmcnt"), "native counters only");
    }

    /// **The merge never writes a register the loop keeps live past it**: the lane words, and —
    /// only if a row could still be unpublished — the rows. Every row is published before the
    /// merge, so the rows may be reused; the lane words may not.
    #[test]
    fn the_merge_keeps_the_lane_words() {
        for register in [
            HEAD,
            ANSWER,
            ANSWER_BYTES,
            MAXIMA_AT,
            MAX,
            WEIGHT_TEMP,
            TOTAL_SUM,
            ROWS_AT,
            LANE16,
            PUBLISHED,
            PUBLISHED_AT,
            PUBLISHED_ROW_AT,
            COUNTER_AT,
            ONE,
            ANNOUNCED,
            SLICE_HEADERS_AT,
            SLICE_ROWS_AT,
        ]
        .into_iter()
        .chain(SUM)
        .chain(MAXIMA..TOTALS + WAVES)
        .chain(BATCH.iter().flat_map(|bank| *bank..bank + 4))
        {
            assert!(register > LANE7, "v{register} overwrites a lane word");
        }
    }
}
