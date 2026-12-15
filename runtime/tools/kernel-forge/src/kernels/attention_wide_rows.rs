// =============================================================================
// File: attention_wide_rows.rs
// Description: The hybrid engine's verify-pass attention over a head of two hundred and fifty-six: one workgroup answers up to ROWS consecutive rows of one seat for one query head and reads each position of the seat's cache once for all of them, while every row's arithmetic is the wide attention's own.
// Example: kernel-forge attention-wide-rows backends/amd/asm/attention_wide_rows_gfx1201_v1.s
// =============================================================================

//! **The wide attention's multi-row twin** (TF-P02-021). `recurrence::attention_wide` gives a row a
//! workgroup a query head: eight waves, a wave a position at a time — every eighth position — the
//! whole wave one head of two hundred and fifty-six, eight elements a lane. A verify pass of the
//! hybrid engine runs a seat's drafted rows over the same cache, so a seat's run of `n` rows read
//! each position `n` times. Here a workgroup takes a run of up to [`ROWS`] rows: each position is
//! loaded once and folded into every row that reaches it.
//!
//! **A row answers what the single step answers, bit for bit.** A wave walks the same positions in
//! the same order (the first a wave index, then every eighth), six at a time while every row
//! reaches all six and one at a time after, each row stopping at its own reach; a position's fold
//! is the wide attention's — the eight mixed multiply-adds, the reduction across the wave, the
//! lagging maximum with its rescale when a score passes it by `TILE_TAU`, the weight and the
//! accumulate — with the row's own registers; rows are interleaved where nothing branches. The fold
//! across the eight waves is `recurrence::attention_wide_fold`'s, a wave a row.
//!
//! **Slices, as the wide attention cuts them** (TF-P02-095 S12). The hybrid engine cuts a head into
//! slices by the row's reach (`schedule::wide_row_slices`). A workgroup is then a run of rows, a query
//! head and a slice: the host cuts runs so that every row of one has the same slice count and the
//! same positions to a slice, so slice `s` is `[s · per, (s + 1) · per)` for all of them and each
//! row stops at its own reach inside it — exactly the positions, in exactly the waves and order,
//! the wide attention's workgroup for that row and slice walks. Each row's slice then publishes its
//! accumulator, maximum and total into the row's own slice buffers and announces itself on the
//! row's own counter, and the last slice to arrive folds every slice of the row's head in slice
//! order — `recurrence::attention_wide_fold`'s instructions — so a row answers what the single
//! step answers, bit for bit, at any reach. One slice is the program it was. The cache is half
//! precision: the four-bit/eight-bit pair keeps its own reader.

use super::recurrence::TILE_TAU;
use crate::asm::Source;

/// Rows one workgroup answers at most.
pub const ROWS: u32 = 4;
/// Waves in the workgroup and positions in flight a turn: the wide attention's own.
const WAVES: u32 = 8;
const WIDE: u32 = 6;
/// Local memory one row's partials take: a wave's accumulator, then the maxima and the totals.
pub const SLOT: u32 = WAVES * 1024 + WAVES * 4 * 2 + 64;
/// Local memory one workgroup declares, bound to the host's `ATTENTION_WIDE_ROWS_SEGMENT`.
pub const SEGMENT: u32 = ROWS * SLOT;
const MAXOFF: u32 = WAVES * 1024;
const SUMOFF: u32 = MAXOFF + WAVES * 4;
/// Where the run table starts in the argument block: after the fold (0x60) and the block row
/// (0x70), one word a run, the first row of the pass in the low half and the count in the high.
pub const RUN_TABLE_OFFSET: u32 = 0x78;

/// Where the host writes the grid's slice count: the widest run's (TF-P02-095 S12). The wide
/// attention's arguments leave this word unwritten.
pub const GRID_SLICES_OFFSET: u32 = 0x3c;

// ---- the register map ----------------------------------------------------------------------------
const LANE8: u32 = 3;
const QUERY_AT: u32 = 4;
const KEY_BASE: u32 = 5;
const PHYSICAL: u32 = 6;
const ADDRESS: u32 = 7;
/// Six positions of keys and values, four words of halves each.
const BANK: u32 = 8;
const ROW_BASE: u32 = BANK + WIDE * 8;
const ROW_SPAN: u32 = 24;
const QUERY: u32 = 0;
const ACCUMULATOR: u32 = 8;
const MAXIMUM: u32 = 16;
const TOTAL: u32 = 17;
const SCORE: u32 = 18;
const BROADCAST: u32 = 19;
const THRESHOLD: u32 = 20;
const ALPHA: u32 = 21;
const WEIGHT: u32 = 22;
/// The scalar each row's reduction reads its halves through.
const LANES_SCALAR: u32 = 84;
/// Each row's reach.
const REACH: u32 = 88;

const _: () = assert!(
    ROW_BASE + ROW_SPAN * ROWS <= 256,
    "the rows outgrow the register file"
);
const _: () = assert!(ROWS <= WAVES, "the merge folds a row a wave");
const _: () = assert!(ROWS * SLOT <= 65_536, "the rows outgrow local memory");
const _: () = assert!(SLOT == 8_320, "a slot is the wide attention's segment");

fn row(row: u32, field: u32) -> u32 {
    ROW_BASE + row * ROW_SPAN + field
}

/// One position's read: the wide attention's `issue`, a block-table entry and two loads.
fn issue(out: &mut Source, bank: u32, step: u32) {
    out.line(&format!("s_add_u32 s50, s30, {}", 8 * step));
    out.line("s_lshr_b32 s51, s50, 4");
    out.line("s_lshl_b32 s51, s51, 2");
    out.line("s_load_dword s52, s[54:55], s51");
    out.line("s_and_b32 s53, s50, 15");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_lshl_b32 s52, s52, 4");
    out.line("s_add_u32 s52, s52, s53");
    out.line(&format!("v_mov_b32 v{PHYSICAL}, s52"));
    out.line(&format!("v_mul_lo_u32 v{ADDRESS}, s15, v{PHYSICAL}"));
    out.line(&format!("v_add_u32 v{ADDRESS}, v{KEY_BASE}, v{ADDRESS}"));
    out.line(&format!("v_lshlrev_b32 v{ADDRESS}, 1, v{ADDRESS}"));
    out.line(&format!(
        "global_load_dwordx4 v[{}:{}], v{ADDRESS}, s[8:9]",
        bank,
        bank + 3
    ));
    out.line(&format!(
        "global_load_dwordx4 v[{}:{}], v{ADDRESS}, s[10:11]",
        bank + 4,
        bank + 7
    ));
}

/// **One position folded into `rows`.** The dot products and the reduction are interleaved across
/// the rows; the lagging-maximum test branches a row at a time; the weight and the accumulate are
/// interleaved again. Every row's instructions keep the wide attention's order.
fn fold(out: &mut Source, rows: &[u32], bank: u32, tag: &str) {
    let mut dot: Vec<Vec<String>> = Vec::new();
    let mut reduce: Vec<Vec<String>> = Vec::new();
    for &r in rows {
        let score = row(r, SCORE);
        let mut lines = Vec::new();
        for index in 0..8 {
            let carry = if index == 0 {
                "0".to_owned()
            } else {
                format!("v{score}")
            };
            lines.push(format!(
                "v_fma_mix_f32 v{score}, v{}, v{}, {carry} op_sel:[0,{},0] op_sel_hi:[0,1,0]",
                row(r, QUERY + index),
                bank + index / 2,
                index % 2
            ));
        }
        dot.push(lines);
        let scalar = LANES_SCALAR + r;
        let broadcast = row(r, BROADCAST);
        let mut lines = Vec::new();
        for shift in [1, 2, 4, 8] {
            lines.push(format!(
                "v_add_f32 v{score}, v{score}, v{score} row_shr:{shift} bound_ctrl:0"
            ));
        }
        lines.push(format!("v_readlane_b32 s{scalar}, v{score}, 15"));
        lines.push(format!("v_mov_b32 v{broadcast}, s{scalar}"));
        lines.push(format!("v_add_f32 v{score}, v{score}, v{broadcast}"));
        lines.push(format!("v_readlane_b32 s{scalar}, v{score}, 31"));
        lines.push(format!("v_mov_b32 v{score}, s{scalar}"));
        reduce.push(lines);
    }
    let interleave = |out: &mut Source, lists: &[Vec<String>]| {
        for index in 0..lists[0].len() {
            for list in lists {
                out.line(&list[index]);
            }
        }
    };
    interleave(out, &dot);
    out.line("s_nop 1");
    interleave(out, &reduce);
    for &r in rows {
        let (score, maximum, total) = (row(r, SCORE), row(r, MAXIMUM), row(r, TOTAL));
        let (threshold, alpha) = (row(r, THRESHOLD), row(r, ALPHA));
        let held = format!(".Lheld{tag}_{r}");
        out.line(&format!("v_add_f32 v{threshold}, {TILE_TAU}, v{maximum}"));
        out.line(&format!("v_cmp_gt_f32 vcc_lo, v{score}, v{threshold}"));
        out.line(&format!("s_cbranch_vccz {held}"));
        out.line(&format!("v_sub_f32 v{alpha}, v{maximum}, v{score}"));
        out.line(&format!("v_exp_f32 v{alpha}, v{alpha}"));
        out.line(&format!("v_mov_b32 v{maximum}, v{score}"));
        out.line("s_nop 1");
        out.line(&format!("v_mul_f32 v{total}, v{total}, v{alpha}"));
        for index in 0..8 {
            let accumulator = row(r, ACCUMULATOR + index);
            out.line(&format!(
                "v_mul_f32 v{accumulator}, v{accumulator}, v{alpha}"
            ));
        }
        out.label(&held);
    }
    let mut weigh: Vec<Vec<String>> = Vec::new();
    for &r in rows {
        let (score, maximum, total, weight) = (
            row(r, SCORE),
            row(r, MAXIMUM),
            row(r, TOTAL),
            row(r, WEIGHT),
        );
        let mut lines = vec![
            format!("v_sub_f32 v{weight}, v{score}, v{maximum}"),
            format!("v_exp_f32 v{weight}, v{weight}"),
        ];
        lines.push("s_nop 1".to_owned());
        lines.push(format!("v_add_f32 v{total}, v{total}, v{weight}"));
        for index in 0..8 {
            let accumulator = row(r, ACCUMULATOR + index);
            lines.push(format!(
                "v_fma_mix_f32 v{accumulator}, v{weight}, v{}, v{accumulator} op_sel:[0,{},0] op_sel_hi:[0,1,0]",
                bank + 4 + index / 2,
                index % 2
            ));
        }
        weigh.push(lines);
    }
    // The wait after the exponential is the wide attention's; once a row, not once a row a row.
    for index in 0..weigh[0].len() {
        for (position, list) in weigh.iter().enumerate() {
            if list[index] == "s_nop 1" && position > 0 {
                continue;
            }
            out.line(&list[index]);
        }
    }
}

/// **A sliced row's head, folded across its slices** (TF-P02-095 S12): wave `t` holds row `t`'s
/// accumulator (`v96..v103`), maximum (`v25`) and total (`v26`) for this workgroup's slice. With
/// one slice it falls through to the normalization. With several it publishes them in the row's own
/// slice buffers, announces the slice on the row's counter for its head, and the slice that finds
/// itself last folds every slice of the head, in slice order, exactly as
/// `recurrence::attention_wide_fold` does, into the same registers; the others end.
fn slice_fold(out: &mut Source) {
    out.line("s_cmp_le_u32 s70, 1");
    out.line("s_cbranch_scc1 .Lwhole");
    out.comment("this row's slice buffers: row zero's, moved by the row's own deltas (slots 4-6)");
    out.line("s_add_u32 s79, s36, s19");
    out.line("s_lshl_b32 s79, s79, 7");
    out.line("s_load_dwordx2 s[60:61], s[0:1], 0x60");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_add_u32 s80, s60, s79");
    out.line("s_addc_u32 s81, s61, 0");
    out.line("s_load_dwordx2 s[56:57], s[80:81], 0x20");
    out.line("s_load_dwordx2 s[58:59], s[80:81], 0x28");
    out.line("s_load_dwordx2 s[62:63], s[80:81], 0x30");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_add_u32 s64, s64, s56");
    out.line("s_addc_u32 s65, s65, s57");
    out.line("s_add_u32 s66, s66, s58");
    out.line("s_addc_u32 s67, s67, s59");
    out.line("s_add_u32 s68, s68, s62");
    out.line("s_addc_u32 s69, s69, s63");
    out.comment("this slice's place among the slices of its head");
    out.line("s_mul_i32 s50, s74, s73");
    out.line("s_add_u32 s50, s50, s24");
    out.line("s_lshl_b32 s51, s50, 3");
    out.line("v_mov_b32 v106, s51");
    out.line("v_mov_b32 v104, v25");
    out.line("v_mov_b32 v105, v26");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v1");
    out.line("s_mov_b32 s52, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("global_store_dwordx2 v106, v[104:105], s[66:67] scope:SCOPE_DEV");
    out.line("s_mov_b32 exec_lo, s52");
    out.comment("and the row it accumulated, eight elements a lane");
    out.line("s_lshl_b32 s51, s50, 10");
    out.line("v_mov_b32 v107, s51");
    out.line("v_lshlrev_b32 v108, 5, v1");
    out.line("v_add_u32 v107, v108, v107");
    out.line("global_store_dwordx4 v107, v[96:99], s[64:65] scope:SCOPE_DEV");
    out.line("global_store_dwordx4 v107, v[100:103], s[64:65] offset:16 scope:SCOPE_DEV");
    out.comment("the row is visible before the announcement: a release at device scope, the");
    out.comment("vector caches written back and the stores waited for");
    out.line("global_wb scope:SCOPE_DEV");
    out.line("s_wait_storecnt 0x0");
    out.comment("announce the slice");
    out.line("v_mov_b32 v109, s24");
    out.line("v_lshlrev_b32 v109, 2, v109");
    out.line("v_mov_b32 v110, 1");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v1");
    out.line("s_mov_b32 s52, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line(
        "global_atomic_add_u32 v111, v109, v110, s[68:69] th:TH_ATOMIC_RETURN scope:SCOPE_DEV",
    );
    out.line("s_wait_loadcnt 0x0");
    out.line("s_mov_b32 exec_lo, s52");
    out.comment("an acquire at device scope: what the other slices published, not a cached copy");
    out.line("global_inv scope:SCOPE_DEV");
    out.line("v_readfirstlane_b32 s53, v111");
    out.line("s_add_u32 s53, s53, 1");
    out.line("s_cmp_lg_u32 s53, s70");
    out.line("s_cbranch_scc1 .Ldone");
    out.comment("the last slice folds every slice of this head, in slice order");
    out.line("s_lshl_b32 s56, s24, 3");
    out.line("s_lshl_b32 s57, s73, 3");
    out.line("v_mov_b32 v106, s56");
    out.line("v_mov_b32 v25, 0xff800000");
    out.line("s_mov_b32 s58, 0");
    out.label(".Lslicemax");
    out.line("global_load_dwordx2 v[104:105], v106, s[66:67] scope:SCOPE_DEV");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_max_f32 v25, v25, v104");
    out.line("v_add_u32 v106, s57, v106");
    out.line("s_add_u32 s58, s58, 1");
    out.line("s_cmp_lt_u32 s58, s70");
    out.line("s_cbranch_scc1 .Lslicemax");
    out.comment(
        "an empty slice holds the maximum this fold starts from; the clamp keeps it finite",
    );
    out.line("v_max_f32 v25, v25, 0xff7fffff");
    out.line("v_mov_b32 v26, 0");
    for index in 0..8 {
        out.line(&format!("v_mov_b32 v{}, 0", 96 + index));
    }
    out.line("v_mov_b32 v106, s56");
    out.line("s_lshl_b32 s59, s24, 10");
    out.line("s_lshl_b32 s62, s73, 10");
    out.line("v_mov_b32 v107, s59");
    out.line("v_lshlrev_b32 v108, 5, v1");
    out.line("v_add_u32 v107, v108, v107");
    out.line("s_mov_b32 s58, 0");
    out.label(".Lslicefold");
    out.line("global_load_dwordx2 v[104:105], v106, s[66:67] scope:SCOPE_DEV");
    out.line("global_load_dwordx4 v[112:115], v107, s[64:65] scope:SCOPE_DEV");
    out.line("global_load_dwordx4 v[116:119], v107, s[64:65] offset:16 scope:SCOPE_DEV");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_sub_f32 v120, v104, v25");
    out.line("v_exp_f32 v120, v120");
    out.line("s_nop 1");
    out.line("v_fmac_f32 v26, v120, v105");
    for index in 0..4 {
        out.line(&format!(
            "v_fmac_f32 v{}, v120, v{}",
            96 + index,
            112 + index
        ));
    }
    for index in 0..4 {
        out.line(&format!(
            "v_fmac_f32 v{}, v120, v{}",
            100 + index,
            116 + index
        ));
    }
    out.line("v_add_u32 v106, s57, v106");
    out.line("v_add_u32 v107, s62, v107");
    out.line("s_add_u32 s58, s58, 1");
    out.line("s_cmp_lt_u32 s58, s70");
    out.line("s_cbranch_scc1 .Lslicefold");
    out.comment("the counter goes back to zero for the next pass: every other slice has passed it");
    out.line("v_mov_b32 v110, 0");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v1");
    out.line("s_mov_b32 s52, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("global_store_dword v109, v110, s[68:69] scope:SCOPE_DEV");
    out.line("s_mov_b32 exec_lo, s52");
    out.line("s_wait_storecnt 0x0");
}

fn position_loop(out: &mut Source, count: u32) {
    let rows: Vec<u32> = (0..count).collect();
    out.label(&format!(".Lwide{count}"));
    out.line(&format!("s_add_u32 s33, s30, {}", 8 * WIDE - 7));
    out.line("s_cmp_gt_u32 s33, s12");
    out.line(&format!("s_cbranch_scc1 .Lposition{count}"));
    for step in 0..WIDE {
        issue(out, BANK + step * 8, step);
    }
    out.line("s_wait_loadcnt 0x0");
    for step in 0..WIDE {
        fold(out, &rows, BANK + step * 8, &format!("{count}_{step}"));
    }
    out.line(&format!("s_add_u32 s30, s30, {}", 8 * WIDE));
    out.line(&format!("s_branch .Lwide{count}"));
    out.comment("one position at a time, each row stopping at its own reach");
    out.label(&format!(".Lposition{count}"));
    out.line("s_cmp_ge_u32 s30, s13");
    out.line("s_cbranch_scc1 .Lmerge");
    issue(out, BANK, 0);
    out.line("s_wait_loadcnt 0x0");
    for &r in &rows {
        let skip = format!(".Lbeyond{count}_{r}");
        out.line(&format!("s_cmp_ge_u32 s30, s{}", REACH + r));
        out.line(&format!("s_cbranch_scc1 {skip}"));
        fold(out, &[r], BANK, &format!("{count}_tail"));
        out.label(&skip);
    }
    out.line("s_add_u32 s30, s30, 8");
    out.line(&format!("s_branch .Lposition{count}"));
}

pub fn write() -> String {
    let mut out = Source::new(
        "attention_wide_rows_gfx1201_v1.s",
        "Project-owned gfx1201 attention over a head of two hundred and fifty-six for the hybrid engine's verify pass: one workgroup answers up to four consecutive rows of one seat for one query head, reading each position of the seat's half-precision cache once for every row, and every row's arithmetic is the wide attention's own.",
    );
    out.comment("s[4:5] answer, s[6:7] query, s[8:9] keys, s[10:11] values, s12 row zero's reach,");
    out.comment("s13 heads, s14 query heads a key head, s15 cache row, s16 the scale with log2 e,");
    out.comment(
        "s[54:55] row zero's block table row, s[60:61] the attention's row table, and from",
    );
    out.comment("0x78 the run table: a run's first row of the pass and its count");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_load_dword s16, s[0:1], 0x30");
    out.line("s_load_dwordx2 s[54:55], s[0:1], 0x70");
    out.line("s_load_dwordx2 s[60:61], s[0:1], 0x60");
    out.comment("s[64:65] the rows the slices publish, s[66:67] their maxima and totals, s[68:69]");
    out.comment(
        "the counter each head announces itself through, s70 slices and s71 positions to a",
    );
    out.comment("slice (row zero's), s72 the slices of the grid");
    out.line("s_load_dwordx4 s[64:67], s[0:1], 0x40");
    out.line("s_load_dwordx4 s[68:71], s[0:1], 0x50");
    out.line(&format!(
        "s_load_dword s72, s[0:1], {GRID_SLICES_OFFSET:#x}"
    ));
    out.line("s_wait_kmcnt 0x0");
    out.comment(
        "the identifier: the run times the grid's slices, plus the slice, times the heads,",
    );
    out.comment("plus the head");
    out.line("s_mov_b32 s73, s13");
    out.line("s_mov_b32 s26, ttmp9");
    out.divide("s26", "s13", 16, 17, 18);
    out.line("v_readfirstlane_b32 s34, v16");
    out.line("v_readfirstlane_b32 s24, v17");
    out.line("s_max_u32 s72, s72, 1");
    out.divide("s34", "s72", 16, 17, 18);
    out.line("v_readfirstlane_b32 s34, v16");
    out.line("v_readfirstlane_b32 s74, v17");
    out.line("s_lshl_b32 s39, s34, 2");
    out.line(&format!("s_add_u32 s39, s39, {RUN_TABLE_OFFSET:#x}"));
    out.line("s_load_dword s35, s[0:1], s39");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_and_b32 s36, s35, 0xffff");
    out.line("s_lshr_b32 s37, s35, 16");
    out.comment(
        "the run's first row: its reach and its seat's row of the block table, as the fold's",
    );
    out.comment(
        "deltas against row zero (slots seven and ten), as the wide attention applies them",
    );
    out.line("s_lshl_b32 s38, s36, 7");
    out.line("s_add_u32 s60, s60, s38");
    out.line("s_addc_u32 s61, s61, 0");
    out.line("s_load_dword s38, s[60:61], 0x38");
    out.line("s_load_dwordx2 s[56:57], s[60:61], 0x50");
    out.line("s_load_dword s77, s[60:61], 0x40");
    out.line("s_load_dword s78, s[60:61], 0x48");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_add_u32 s12, s12, s38");
    out.line("s_add_u32 s54, s54, s56");
    out.line("s_addc_u32 s55, s55, s57");
    out.comment("the run's slice count and positions to a slice: every row of a run shares them");
    out.line("s_add_u32 s71, s71, s77");
    out.line("s_add_u32 s70, s70, s78");
    out.comment("a slice past the run's own count is nothing, and leaves before it is anything");
    out.line("s_cmp_ge_u32 s74, s70");
    out.line("s_cbranch_scc0 .Lslicekept");
    out.line("s_endpgm");
    out.label(".Lslicekept");
    out.comment("where the slice begins and the position it ends before; one slice is all of it");
    out.line("s_mul_i32 s75, s74, s71");
    out.line("s_add_u32 s76, s75, s71");
    out.line("s_cmp_gt_u32 s70, 1");
    out.line("s_cselect_b32 s75, s75, 0");
    out.line("s_cselect_b32 s76, s76, -1");
    out.comment(
        "every row's reach, its index clamped to the run's last row so a register set past",
    );
    out.comment("the count reads a real row and is never folded; s13 becomes the farthest reach");
    out.line("s_sub_u32 s33, s37, 1");
    for r in 0..ROWS {
        out.line(&format!("s_min_u32 s38, s33, {r}"));
        out.line(&format!("s_add_u32 s{}, s12, s38", REACH + r));
        out.line(&format!("s_min_u32 s{0}, s{0}, s76", REACH + r));
    }
    out.line("s_mov_b32 s25, s13");
    out.line("s_add_u32 s13, s12, s33");
    out.comment("the bounds of the walk: row zero's and the farthest reach, inside the slice");
    out.line("s_min_u32 s13, s13, s76");
    out.line("s_min_u32 s12, s12, s76");
    out.comment(
        "one row of the query or the answer: every head, two hundred and fifty-six floats each",
    );
    out.line("s_mul_i32 s28, s25, 1024");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_readfirstlane_b32 s19, v2");
    out.line(&format!("v_lshlrev_b32 v{LANE8}, 3, v1"));
    out.comment("each row's query, scaled as the wide attention scales it");
    for r in 0..ROWS {
        let query = row(r, QUERY);
        out.line(&format!("s_min_u32 s38, s33, {r}"));
        out.line("s_add_u32 s38, s38, s36");
        out.line("s_mul_i32 s38, s38, s28");
        out.line("s_mul_i32 s20, s24, 1024");
        out.line("s_add_u32 s38, s38, s20");
        out.line(&format!("v_lshlrev_b32 v{QUERY_AT}, 2, v{LANE8}"));
        out.line(&format!("v_add_u32 v{QUERY_AT}, s38, v{QUERY_AT}"));
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{QUERY_AT}, s[6:7]",
            query,
            query + 3
        ));
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{QUERY_AT}, s[6:7] offset:16",
            query + 4,
            query + 7
        ));
    }
    out.line("s_wait_loadcnt 0x0");
    for r in 0..ROWS {
        for index in 0..8 {
            let query = row(r, QUERY + index);
            out.line(&format!("v_mul_f32 v{query}, s16, v{query}"));
        }
        out.line(&format!("v_mov_b32 v{}, 0xff800000", row(r, MAXIMUM)));
        out.line(&format!("v_mov_b32 v{}, 0", row(r, TOTAL)));
        for index in 0..8 {
            out.line(&format!("v_mov_b32 v{}, 0", row(r, ACCUMULATOR + index)));
        }
    }
    out.comment("the key head this query head shares, and this lane's elements of it");
    out.divide("s24", "s14", 16, 17, 18);
    out.line("v_readfirstlane_b32 s25, v16");
    out.line("s_mul_i32 s26, s25, 256");
    out.line(&format!("v_add_u32 v{KEY_BASE}, s26, v{LANE8}"));
    out.comment("the walk starts where the slice starts, a wave a position");
    out.line("s_add_u32 s30, s75, s19");
    for count in 1..ROWS {
        out.line(&format!("s_cmp_eq_u32 s37, {count}"));
        out.line(&format!("s_cbranch_scc1 .Lwide{count}"));
    }
    out.line(&format!("s_branch .Lwide{ROWS}"));
    for count in 1..=ROWS {
        position_loop(&mut out, count);
    }
    out.label(".Lmerge");
    out.comment("every wave publishes each row's accumulator, maximum and total in the row's slot");
    out.line("v_lshlrev_b32 v4, 5, v1");
    out.line("v_lshlrev_b32 v5, 10, v2");
    out.line("v_add_u32 v5, v4, v5");
    out.line("v_lshlrev_b32 v6, 2, v2");
    for r in 0..ROWS {
        if r > 0 {
            out.line(&format!("s_cmp_gt_u32 s37, {r}"));
            out.line("s_cbranch_scc0 .Lpublished");
        }
        let accumulator = row(r, ACCUMULATOR);
        out.line(&format!(
            "ds_store_b128 v5, v[{}:{}] offset:{}",
            accumulator,
            accumulator + 3,
            r * SLOT
        ));
        out.line(&format!(
            "ds_store_b128 v5, v[{}:{}] offset:{}",
            accumulator + 4,
            accumulator + 7,
            r * SLOT + 16
        ));
        out.line("v_cmp_eq_u32 vcc_lo, 0, v1");
        out.line("s_and_saveexec_b32 s32, vcc_lo");
        out.line(&format!(
            "ds_store_b32 v6, v{} offset:{}",
            row(r, MAXIMUM),
            r * SLOT + MAXOFF
        ));
        out.line(&format!(
            "ds_store_b32 v6, v{} offset:{}",
            row(r, TOTAL),
            r * SLOT + SUMOFF
        ));
        out.line("s_mov_b32 exec_lo, s32");
    }
    out.label(".Lpublished");
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.comment("Wave t folds row t: `attention_wide_fold`'s order, its reads issued together.");
    out.line("s_cmp_lt_u32 s19, s37");
    out.line("s_cbranch_scc0 .Ldone");
    out.line(&format!("s_mul_i32 s38, s19, {SLOT}"));
    out.line("v_mov_b32 v7, s38");
    for wave in 0..WAVES {
        out.line(&format!(
            "ds_load_b32 v{}, v7 offset:{}",
            8 + wave,
            MAXOFF + 4 * wave
        ));
        out.line(&format!(
            "ds_load_b32 v{}, v7 offset:{}",
            16 + wave,
            SUMOFF + 4 * wave
        ));
    }
    out.line("v_add_u32 v24, v7, v4");
    for wave in 0..WAVES {
        out.line(&format!(
            "ds_load_b128 v[{}:{}], v24 offset:{}",
            32 + wave * 8,
            35 + wave * 8,
            wave * 1024
        ));
        out.line(&format!(
            "ds_load_b128 v[{}:{}], v24 offset:{}",
            36 + wave * 8,
            39 + wave * 8,
            wave * 1024 + 16
        ));
    }
    out.line("s_wait_dscnt 0x0");
    out.line("v_mov_b32 v25, 0xff800000");
    for wave in 0..WAVES {
        out.line(&format!("v_max_f32 v25, v25, v{}", 8 + wave));
    }
    out.line("v_max_f32 v25, v25, 0xff7fffff");
    out.line("v_mov_b32 v26, 0");
    for index in 0..8 {
        out.line(&format!("v_mov_b32 v{}, 0", 96 + index));
    }
    for wave in 0..WAVES {
        let weight = 8 + wave;
        out.line(&format!("v_sub_f32 v{weight}, v{weight}, v25"));
        out.line(&format!("v_exp_f32 v{weight}, v{weight}"));
        out.line("s_nop 1");
        out.line(&format!("v_fmac_f32 v26, v{weight}, v{}", 16 + wave));
        for index in 0..8 {
            out.line(&format!(
                "v_fmac_f32 v{}, v{weight}, v{}",
                96 + index,
                32 + wave * 8 + index
            ));
        }
    }
    slice_fold(&mut out);
    out.label(".Lwhole");
    out.line("v_rcp_f32 v26, v26");
    out.line("s_nop 1");
    for index in 0..8 {
        out.line(&format!("v_mul_f32 v{0}, v26, v{0}", 96 + index));
    }
    out.comment("the answer, at this row's place in the pass and this head's place in the row");
    out.line("s_add_u32 s38, s36, s19");
    out.line("s_mul_i32 s38, s38, s28");
    out.line("s_mul_i32 s20, s24, 1024");
    out.line("s_add_u32 s38, s38, s20");
    out.line("v_lshlrev_b32 v27, 2, v3");
    out.line("v_add_u32 v27, s38, v27");
    out.line("global_store_dwordx4 v27, v[96:99], s[4:5]");
    out.line("global_store_dwordx4 v27, v[100:103], s[4:5] offset:16");
    out.label(".Ldone");
    out.line("s_wait_loadcnt 0x0");
    out.line("s_wait_storecnt 0x0");
    out.line("s_endpgm");
    out.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_row_count_has_its_loop() {
        let text = write();
        for count in 1..=ROWS {
            assert!(text.contains(&format!(".Lwide{count}:")));
            assert!(text.contains(&format!(".Lposition{count}:")));
        }
        assert!(!text.contains("vmcnt"), "native counters only");
    }
}
