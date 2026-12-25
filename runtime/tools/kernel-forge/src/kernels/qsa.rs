// =============================================================================
// File: qsa.rs
// Description: The QSA indexer of the qwen4exp family (Qwen4-35B-A3B's ten sparse-attention layers, ADR-0068 §9) on
//              gfx1201: the indexer's queries normed and turned and every block that closes in a pass pooled into the
//              index layer of the key/value pool (`qsa_index_prep`, which also keeps a seat's open block in its ring),
//              every complete block's score (`qsa_index_scores`) and the top 512 blocks of each row as a bit mask
//              (`qsa_index_select`).
// Example: kernel-forge qsa-index-prep backends/amd/asm/qsa_index_prep_gfx1201_v1.s
// =============================================================================

//! **The rule** is `tenta_schedule::qsa`'s (the oracle's `SparseAttention::select`): four index heads of 128 and one
//! raw key of 128 a token, blocks of four positions, a budget of 512 blocks. What this backend fixes:
//!
//! - A norm's squares are summed by each wave's row-shift tree (the two rows of sixteen, the second row's sum first),
//!   the four waves' sums added in ascending order from `+0`; the mean is a product by `1/128`, the inverse root
//!   `v_rcp_f32(v_sqrt_f32(mean + eps))`, then `(x · inverse) · gain`.
//! - The rotary's angle of pair `i` is in turns from `tenta_schedule::qsa::turn_table`: `t = p · hi` with its rounding
//!   error and `p · lo` added by fused multiply-adds, its fraction taken twice, then the hardware's sine and cosine;
//!   `(lo, hi) -> (lo c - hi s, hi c + lo s)`, each product and each sum rounded apart.
//! - A block key: the four raw keys added from `+0` in position order, times `0.25`, normed, turned to the block's first
//!   position, rounded to half precision.
//! - A score is `tenta_schedule::qsa::score` bit for bit: four fused multiply-add chains over the widened halves, then
//!   `max(d, 0)` added in head order from `+0`.
//! - The selection's threshold is found bit by bit from the top (the largest `T` with at least 512 keys at or above
//!   it), the ties at `T` taken from the lowest block; integers only.
//!
//! **Where a block key stands**: in its sparse layer's key cache, past the sixteen key rows of pool block
//! `table[q / 16]`: one more row a pool block (the key block is `17 · 1024` bytes) holding its four blocks' keys, byte
//! `entry · block bytes + 16 · 1024 + ((q / 4) % 4) · 256`, 128 halves.
//!
//! **The rows a dispatch answers**: unfolded, one seat's `seated` consecutive rows from the first position (`seated`
//! one, a single row); folded (a batched step), one row a seat, each moved by its own entry of the step's index table:
//! slot 0 its position, slot 1 its seat's row of the block table, slot 2 its seat's record (the ring), slot 3 its row.

use crate::asm::Source;

/// The indexer's query heads and the width of a head and of the raw key.
pub const INDEX_HEADS: usize = 4;
pub const INDEX_WIDTH: usize = 128;
/// **The halves a pool block's block keys take past its sixteen key rows**: its four blocks of four positions, a key of
/// [`INDEX_WIDTH`] each. One row of a whole card's 512 (two key heads), two of a tensor group's card's 256 (one key
/// head, ADR-0049 amendment of 2026-12-11): every card holds every block key, as the indexer is replicated.
pub const BLOCK_KEY_ELEMENTS: usize = 4 * INDEX_WIDTH;
/// Threads of `qsa_index_prep`: one element of a head.
pub const PREP_THREADS: usize = INDEX_WIDTH;
/// Local memory of `qsa_index_prep`: the waves' sums of five norms, the four heads' normed rows and the block key's.
pub const PREP_GROUP_SEGMENT: usize = PREP_KEY_ROW + INDEX_WIDTH * 4;
const PREP_SUMS: usize = 0;
const PREP_HEAD_ROWS: usize = 128;
const PREP_KEY_ROW: usize = PREP_HEAD_ROWS + INDEX_HEADS * INDEX_WIDTH * 4;
/// Threads of `qsa_index_scores`: one block a thread.
pub const SCORE_THREADS: usize = 256;
/// Rows of one seat a score workgroup holds the queries of.
pub const SCORE_TILE_ROWS: usize = 16;
/// Local memory of `qsa_index_scores`: none, a row's queries are scalar operands every lane shares.
pub const SCORE_GROUP_SEGMENT: usize = 0;
/// Rows of a tile `qsa_index_scores` scores at once (eight independent chains a thread), and the elements of each of
/// their heads a stage loads into scalar registers ahead of its products. Measured on the R9700 (a 256-row chunk at
/// 32K positions, diagnostic): two rows of four-element stages 0.089 ms, four rows of two heads by four 0.092, two rows
/// of two heads by eight 0.128, four rows of two elements 0.168; before the dual issue one row of eight 0.133 and two
/// rows of four 0.115 (the queries read from local memory: 0.385).
const SCORE_ROWS_AT_ONCE: usize = 2;
const SCORE_STAGE_ELEMENTS: usize = 4;
/// The first register of a thread's widened key (`f32`, 128 registers; its halves are loaded into the upper 64). Keys
/// from `v20` (ten waves a SIMD where these take eight) measured 0.097 against 0.089 ms.
const SCORE_KEY: usize = 64;
/// Threads of `qsa_index_select`: one mask word (32 blocks) a thread, so a row selects among at most 32,768 blocks.
pub const SELECT_THREADS: usize = 1024;
pub const SELECT_MOST_BLOCKS: usize = SELECT_THREADS * 32;
/// Local memory of `qsa_index_select`: two banks of the waves' counts, the waves' tie counts, then the threshold's two
/// banks of sixteen counts a wave.
pub const SELECT_GROUP_SEGMENT: usize = RADIX_BANKS + 2 * RADIX_BANK_BYTES;
/// Where the threshold's two banks of counts begin: past the count banks (`0`, `128`) and the ties' row (`256`).
const RADIX_BANKS: usize = 3 * (SELECT_THREADS / 32) * 4;
/// A bank of the threshold's counts: sixteen a wave.
const RADIX_BANK_BYTES: usize = (SELECT_THREADS / 32) * 16 * 4;
/// Complete blocks a row selects at most.
pub const BUDGET_BLOCKS: usize = 512;

const ONE_OVER_WIDTH: &str = "0x3c000000";

fn barrier(out: &mut Source) {
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait 0xffff");
}

/// `v` summed over the wave into `s` (and into lane 31 of `v`): the row-shift tree of each row of sixteen, the first
/// row's sum added to the second's.
fn wave_sum(out: &mut Source, v: u32, temporary: u32, s: u32) {
    out.line("s_nop 1");
    for shift in [1, 2, 4, 8] {
        out.line(&format!(
            "v_add_f32 v{v}, v{v}, v{v} row_shr:{shift} bound_ctrl:0"
        ));
    }
    out.line("s_nop 1");
    out.line(&format!("v_readlane_b32 s{s}, v{v}, 15"));
    out.line(&format!("v_mov_b32 v{temporary}, s{s}"));
    out.line(&format!("v_add_f32 v{v}, v{v}, v{temporary}"));
    out.line("s_nop 1");
    out.line(&format!("v_readlane_b32 s{s}, v{v}, 31"));
}

/// **The norm of one value a thread over the workgroup's 128**: `v{result} = (v{x} · inverse) · v{gain}`, the waves'
/// sums at `sums` (sixteen bytes) of local memory. Reads `v2` the wave's byte offset of a sum (`wave · 4`), `s22` eps.
fn block_norm(out: &mut Source, x: u32, gain: u32, result: u32, sums: usize) {
    out.line(&format!("v_mul_f32 v{result}, v{x}, v{x}"));
    wave_sum(out, result, 5, 38);
    out.line(&format!("v_mov_b32 v{result}, s38"));
    out.line(&format!("ds_store_b32 v2, v{result} offset:{sums}"));
    barrier(out);
    out.line("v_mov_b32 v5, 0");
    out.line(&format!("ds_load_b128 v[6:9], v5 offset:{sums}"));
    out.line("s_wait_dscnt 0x0");
    out.line(&format!("v_add_f32 v{result}, 0, v6"));
    for index in 7..10 {
        out.line(&format!("v_add_f32 v{result}, v{result}, v{index}"));
    }
    out.line(&format!("v_mul_f32 v{result}, {ONE_OVER_WIDTH}, v{result}"));
    out.line(&format!("v_add_f32 v{result}, s22, v{result}"));
    out.line(&format!("v_sqrt_f32 v{result}, v{result}"));
    out.line("s_nop 1");
    out.line(&format!("v_rcp_f32 v{result}, v{result}"));
    out.line("s_nop 1");
    out.line(&format!("v_mul_f32 v{result}, v{x}, v{result}"));
    out.line(&format!("v_mul_f32 v{result}, v{result}, v{gain}"));
}

/// **The sine `v{sin}` and cosine `v{cos}` of this thread's pair at the position in `s{position}`**, from the turn
/// table at `s[24:25]` (`v3` the thread's pair's byte offset in it, its two words loaded into `v[30:31]`).
fn angle(out: &mut Source, position: u32, sin: u32, cos: u32) {
    out.line(&format!("v_cvt_f32_u32 v32, s{position}"));
    out.line("v_mul_f32 v33, v32, v30");
    out.line("v_xor_b32 v34, 0x80000000, v33");
    out.line("v_fma_f32 v34, v32, v30, v34");
    out.line("v_fma_f32 v34, v32, v31, v34");
    out.line("v_fract_f32 v33, v33");
    out.line("v_add_f32 v33, v33, v34");
    out.line("v_fract_f32 v33, v33");
    out.line(&format!("v_sin_f32 v{sin}, v33"));
    out.line(&format!("v_cos_f32 v{cos}, v33"));
    out.line("s_nop 1");
}

/// **The rotate-half turn of the normed rows at `rows` of local memory** (`count` rows of 128, one at `v{first}` and on
/// in this thread's element): thread `e < 32` pairs with `e + 32`; the turned values replace `v{first..}`.
fn turn(out: &mut Source, first: u32, count: u32, rows: usize, sin: u32, cos: u32) {
    for row in 0..count {
        out.line(&format!(
            "ds_store_b32 v1, v{} offset:{}",
            first + row,
            rows + row as usize * INDEX_WIDTH * 4
        ));
    }
    barrier(out);
    out.comment("the partner element: e xor 32");
    out.line("v_xor_b32 v4, 32, v0");
    out.line("v_lshlrev_b32 v4, 2, v4");
    for row in 0..count {
        out.line(&format!(
            "ds_load_b32 v{}, v4 offset:{}",
            40 + row,
            rows + row as usize * INDEX_WIDTH * 4
        ));
    }
    out.line("s_wait_dscnt 0x0");
    out.comment("vcc: e < 32 (the low element of a pair); s36: e < 64 (a turned element)");
    out.line("v_cmp_gt_u32 vcc_lo, 32, v0");
    out.line("v_cmp_gt_u32_e64 s36, 64, v0");
    for row in 0..count {
        let (value, partner) = (first + row, 40 + row);
        out.line(&format!("v_mul_f32 v44, v{value}, v{cos}"));
        out.line(&format!("v_mul_f32 v45, v{partner}, v{sin}"));
        out.line("v_sub_f32 v46, v44, v45");
        out.line("v_add_f32 v47, v44, v45");
        out.line("v_cndmask_b32 v46, v47, v46, vcc_lo");
        out.line(&format!("v_cndmask_b32_e64 v{value}, v{value}, v46, s36"));
    }
}

/// **`qsa_index_prep`**: the turned queries of a row and, where the row closes a block, the block's key.
///
/// Kernarg block: `0x00` the index queries (`f32`, 512 a row), `0x08` the raw keys (`f32`, 128 a row), `0x10` the
/// turned queries out (512 a row), `0x18` and `0x20` the query and key norms' gains (128 `f32` each), `0x28` the index
/// layer, `0x30` the seat's row of the block table (`u32` entries), `0x38` the seat's ring (`f32`, four slots of 128),
/// `0x40` the first row's position, `0x44` the rows of one seat in the dispatch (`seated`), `0x48` eps, `0x4c` the
/// layer's byte offset in a pool block, `0x50` the turn table (32 pairs of `f32`), `0x58` the mode (bit 0: queries and
/// block keys; bit 1: the ring), `0x5c` a pool block's bytes, `0x60` the fold. One workgroup a row.
///
/// **The ring** keeps the raw keys of a seat's open block, slot `q % 4` for position `q`: a row whose position is in the
/// open block its seat's last row of the dispatch stands in writes its own key there. A closing block reads the keys
/// of positions before the seat's first row of the dispatch from the ring and the rest from the pass, so a dispatch of
/// several rows of one seat runs the queries (bit 0) and then the ring (bit 1) as two dispatches.
#[must_use]
pub fn index_prep() -> String {
    let mut out = Source::new(
        "qsa_index_prep_gfx1201_v1.s",
        "Project-owned gfx1201 QSA indexer prep of the qwen4exp family (ADR-0068): one workgroup a row, its four index query heads of 128 normed against their gain and the first 64 elements of each turned to the row's position, and where the row closes a block of four positions the block's key (the four raw keys added from +0, a quarter, normed, turned to the block's first position, in half precision) into the pool's index layer; the seat's open block's raw keys kept in its ring.",
    );
    out.comment("s[4:5] queries, s[6:7] raw keys, s[8:9] turned queries, s[10:11] query gain, s[12:13] key gain,");
    out.comment("s[14:15] index layer, s[16:17] the table row, s[18:19] the ring, s20 first position, s21 seated,");
    out.comment("s22 eps, s23 the layer's offset, s[24:25] the turn table, s26 the mode, s27 a block's bytes");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx8 s[12:19], s[0:1], 0x20");
    out.line("s_load_dwordx8 s[20:27], s[0:1], 0x40");
    out.row_fold_load(0x60);
    out.line("s_mov_b32 s29, 0");
    out.line("s_waitcnt lgkmcnt(0)");
    out.row_fold(28, &[(1, 16), (2, 18)], &[(0, 20), (3, 29)]);
    out.comment("s28 the row, s30 its index in its seat's rows, s31 its position");
    out.line("s_add_u32 s28, s28, s29");
    out.line("s_cmp_gt_u32 s21, 1");
    out.line("s_cselect_b32 s30, s28, 0");
    out.line("s_add_u32 s31, s20, s30");
    out.line("v_lshlrev_b32 v1, 2, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line("v_and_b32 v3, 31, v0");
    out.line("v_lshlrev_b32 v3, 3, v3");
    out.line("s_lshl_b32 s33, s28, 11");
    out.line("s_lshl_b32 s34, s28, 9");
    out.line("s_and_b32 s35, s26, 1");
    out.line("s_cmp_eq_u32 s35, 0");
    out.line("s_cbranch_scc1 .Lring");
    out.comment("the four heads' elements of this thread, the gains and the turn table's pair");
    out.line("v_add_u32 v10, s33, v1");
    for head in 0..4 {
        out.line(&format!(
            "global_load_dword v{}, v10, s[4:5] offset:{}",
            11 + head,
            head * 512
        ));
    }
    out.line("global_load_dword v15, v1, s[10:11]");
    out.line("global_load_dword v16, v1, s[12:13]");
    out.line("global_load_dwordx2 v[30:31], v3, s[24:25]");
    out.line("s_waitcnt vmcnt(0)");
    for head in 0..4_u32 {
        block_norm(
            &mut out,
            11 + head,
            15,
            20 + head,
            PREP_SUMS + head as usize * 16,
        );
    }
    angle(&mut out, 31, 26, 27);
    turn(&mut out, 20, 4, PREP_HEAD_ROWS, 26, 27);
    out.line("v_add_u32 v10, s33, v1");
    for head in 0..4 {
        out.line(&format!(
            "global_store_dword v10, v{}, s[8:9] offset:{}",
            20 + head,
            head * 512
        ));
    }
    out.comment("a row at 4b + 3 closes block b");
    out.line("s_add_u32 s36, s31, 1");
    out.line("s_and_b32 s36, s36, 3");
    out.line("s_cmp_lg_u32 s36, 0");
    out.line("s_cbranch_scc1 .Lring");
    out.line("s_lshr_b32 s37, s31, 2");
    for k in 0..4_u32 {
        let distance = 3 - k;
        out.comment(&format!(
            "position 4b + {k}: the pass's row {distance} back where the seat has it, else the ring's slot {k}"
        ));
        out.line(&format!("s_cmp_ge_u32 s30, {distance}"));
        out.line(&format!("s_cbranch_scc0 .Lfromring{k}"));
        out.line(&format!("s_sub_u32 s38, s28, {distance}"));
        out.line("s_lshl_b32 s38, s38, 9");
        out.line("v_add_u32 v10, s38, v1");
        out.line(&format!("global_load_dword v{}, v10, s[6:7]", 50 + k));
        out.line(&format!("s_branch .Lgot{k}"));
        out.label(&format!(".Lfromring{k}"));
        out.line(&format!(
            "global_load_dword v{}, v1, s[18:19] offset:{}",
            50 + k,
            k * 512
        ));
        out.label(&format!(".Lgot{k}"));
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_add_f32 v54, 0, v50");
    for k in 1..4 {
        out.line(&format!("v_add_f32 v54, v54, v{}", 50 + k));
    }
    out.line("v_mul_f32 v54, 0.25, v54");
    block_norm(&mut out, 54, 16, 24, PREP_SUMS + 4 * 16);
    out.line("s_lshl_b32 s39, s37, 2");
    angle(&mut out, 39, 26, 27);
    turn(&mut out, 24, 1, PREP_KEY_ROW, 26, 27);
    out.line("v_cvt_f16_f32 v24, v24");
    out.comment("the pool block of position 4b and the block's slot in it");
    out.line("s_lshr_b32 s38, s37, 2");
    out.line("s_lshl_b32 s38, s38, 2");
    out.line("s_load_dword s40, s[16:17], s38");
    out.line("s_mov_b32 s41, 0");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_mul_hi_u32 s41, s40, s27");
    out.line("s_mul_i32 s40, s40, s27");
    out.line("s_add_u32 s40, s40, s14");
    out.line("s_addc_u32 s41, s41, s15");
    out.line("s_and_b32 s38, s37, 3");
    out.line("s_lshl_b32 s38, s38, 8");
    out.line("s_add_u32 s38, s38, s23");
    out.line("v_lshlrev_b32 v10, 1, v0");
    out.line("v_add_u32 v10, s38, v10");
    out.line("global_store_short v10, v24, s[40:41]");
    out.label(".Lring");
    out.line("s_and_b32 s35, s26, 2");
    out.line("s_cmp_eq_u32 s35, 0");
    out.line("s_cbranch_scc1 .Ldone");
    out.comment(
        "the open block's first position: four times the blocks complete at the seat's last row",
    );
    out.line("s_and_b32 s36, s31, 3");
    out.line("s_cmp_eq_u32 s36, 3");
    out.line("s_cbranch_scc1 .Ldone");
    out.line("s_add_u32 s38, s20, s21");
    out.line("s_lshr_b32 s38, s38, 2");
    out.line("s_lshl_b32 s38, s38, 2");
    out.line("s_cmp_lt_u32 s31, s38");
    out.line("s_cbranch_scc1 .Ldone");
    out.line("v_add_u32 v10, s34, v1");
    out.line("global_load_dword v50, v10, s[6:7]");
    out.line("s_lshl_b32 s39, s36, 9");
    out.line("v_add_u32 v11, s39, v1");
    out.line("s_waitcnt vmcnt(0)");
    out.line("global_store_dword v11, v50, s[18:19]");
    out.label(".Ldone");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// **`qsa_index_scores`**: the score of every complete block a row sees.
///
/// Kernarg block: `0x00` the turned queries (`f32`, 512 a row, row 0 the dispatch's), `0x08` the index layer, `0x10` the
/// seat's row of the block table, `0x18` the scores out (`f32`, `stride` a row), `0x20` the first row's position,
/// `0x24` `seated`, `0x28` the scores' stride, `0x2c` the layer's byte offset in a pool block, `0x30` the workgroups a
/// tile's blocks take (`chunks`, 256 blocks each), `0x34` a pool block's bytes, `0x40` the fold. A
/// workgroup is a tile of up to sixteen rows of one seat (one row when folded) and 256 blocks: identifier
/// `tile · chunks + chunk`. A thread holds one block's key, widened to `f32` once, and scores it for every row of the
/// tile that sees it, two rows at a time: every lane reads the same query, so the queries are scalar operands loaded a
/// stage ahead of the products, and two heads' fused multiply-adds issue as one dual instruction. Each product is the
/// same `fma(query, widened key, sum)` in the same place of its chain as `tenta_schedule::qsa::score`'s.
#[must_use]
pub fn index_scores() -> String {
    let mut out = Source::new(
        "qsa_index_scores_gfx1201_v1.s",
        "Project-owned gfx1201 QSA block scores of the qwen4exp family (ADR-0068): a workgroup a tile of up to sixteen rows of one seat and 256 blocks, a thread a block whose half-precision key it holds widened, two rows at a time with their queries as scalar operands, each row's score the four index heads' fused multiply-add chains over the 128 widened elements from +0, each clamped at zero and added in head order from +0.",
    );
    out.comment("s[4:5] turned queries, s[6:7] index layer, s[8:9] the table row, s[10:11] scores, s12 first");
    out.comment(
        "position, s13 seated, s14 stride, s15 the layer's offset, s16 chunks, s17 a block's bytes",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx8 s[12:19], s[0:1], 0x20");
    out.row_fold_load(0x40);
    out.line("s_waitcnt lgkmcnt(0)");
    // the load behind s18 writes this one too, so it is cleared once that has landed
    out.line("s_mov_b32 s19, 0");
    out.row_fold(18, &[(1, 8)], &[(0, 12), (3, 19)]);
    out.comment("s20 the tile, s21 the chunk");
    out.line("v_mov_b32 v1, s18");
    out.line("v_mov_b32 v2, s16");
    out.divide("v1", "v2", 3, 4, 5);
    out.line("v_readfirstlane_b32 s20, v3");
    out.line("v_readfirstlane_b32 s21, v4");
    out.comment(
        "s22 the tile's first index in its seat, s23 its rows, s24 its first row of the dispatch",
    );
    out.line(&format!("s_mul_i32 s22, s20, {SCORE_TILE_ROWS}"));
    out.line("s_sub_u32 s23, s13, s22");
    out.line(&format!("s_min_u32 s23, s23, {SCORE_TILE_ROWS}"));
    out.line("s_cmp_gt_u32 s13, 1");
    out.line("s_cselect_b32 s22, s22, 0");
    out.line("s_add_u32 s24, s19, s22");
    out.comment("s25 the position of the tile's first row, s26 the blocks its last row sees");
    out.line("s_add_u32 s25, s12, s22");
    out.line("s_add_u32 s26, s25, s23");
    out.line("s_lshr_b32 s26, s26, 2");
    out.comment("v1 this thread's block; a chunk past the last row's blocks has nothing to score");
    out.line(&format!(
        "s_lshl_b32 s27, s21, {}",
        SCORE_THREADS.trailing_zeros()
    ));
    out.line("s_cmp_ge_u32 s27, s26");
    out.line("s_cbranch_scc1 .Ldone");
    out.line("v_add_u32 v1, s27, v0");
    out.comment("this thread's key: 64 words of halves; a block past the last row's has none");
    out.line("v_cmp_gt_u32 vcc_lo, s26, v1");
    out.line("s_and_saveexec_b32 s30, vcc_lo");
    out.line("s_cbranch_execz .Lscored");
    out.line("v_lshrrev_b32 v3, 2, v1");
    out.line("v_lshlrev_b32 v3, 2, v3");
    out.line("global_load_dword v4, v3, s[8:9]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_mul_lo_u32 v4, s17, v4");
    out.line("v_and_b32 v5, 3, v1");
    out.line("v_lshlrev_b32 v5, 8, v5");
    out.line("v_add3_u32 v4, v4, v5, s15");
    for quad in 0..16 {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v4, s[6:7] offset:{}",
            SCORE_KEY + INDEX_WIDTH / 2 + quad * 4,
            SCORE_KEY + INDEX_WIDTH / 2 + 3 + quad * 4,
            quad * 16
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    out.comment(
        &format!(
            "the key widened once, element e into v[{SCORE_KEY} + e] (exact: every half is an f32), each word read \
             before it is overwritten"
        ),
    );
    for element in 0..INDEX_WIDTH {
        out.line(&format!(
            "v_cvt_f32_f16 v{}, v{}.{}",
            SCORE_KEY + element,
            SCORE_KEY + INDEX_WIDTH / 2 + element / 2,
            if element % 2 == 1 { "h" } else { "l" }
        ));
    }
    // A row's index in the tile (`s31` the first, the second clamped to the tile's last row, so a row past it repeats
    // the last row's score and store), the address of its queries, its clamped dots' sum and its store's address.
    let index: [usize; SCORE_ROWS_AT_ONCE] = [31, 20];
    let address: [usize; SCORE_ROWS_AT_ONCE] = [36, 38];
    let sum: [usize; SCORE_ROWS_AT_ONCE] = [7, 9];
    let at: [usize; SCORE_ROWS_AT_ONCE] = [8, 10];
    let rows = SCORE_ROWS_AT_ONCE;
    out.comment(&format!(
        "{rows} rows at once: s{} the tile's first of them, the next ones clamped to the tile's last row (s33), s32 the \
         blocks a row's position sees",
        index[0]
    ));
    out.line("s_sub_u32 s33, s23, 1");
    out.line("s_mov_b32 s31, 0");
    out.label(".Ltilerow");
    for (row, register) in index.iter().enumerate().skip(1) {
        out.line(&format!("s_add_u32 s{register}, s31, {row}"));
        out.line(&format!("s_min_u32 s{register}, s{register}, s33"));
    }
    let seen = |out: &mut Source, row: usize| {
        out.line(&format!("s_add_u32 s32, s25, s{}", index[row]));
        out.line("s_add_u32 s32, s32, 1");
        out.line("s_lshr_b32 s32, s32, 2");
        out.line("v_cmp_gt_u32 vcc_lo, s32, v1");
    };
    out.comment("the last row sees every block the others see");
    seen(&mut out, rows - 1);
    out.line("s_and_saveexec_b32 s34, vcc_lo");
    out.line("s_cbranch_execz .Lnext");
    let row_bytes = (INDEX_HEADS * INDEX_WIDTH * 4).trailing_zeros();
    for (pointer, register) in address.iter().zip(&index) {
        out.line(&format!("s_add_u32 s{pointer}, s24, s{register}"));
        out.line(&format!("s_lshl_b32 s{pointer}, s{pointer}, {row_bytes}"));
        out.line(&format!("s_add_u32 s{pointer}, s4, s{pointer}"));
        out.line(&format!("s_addc_u32 s{}, s5, 0", pointer + 1));
    }
    let per_row = SCORE_STAGE_ELEMENTS * INDEX_HEADS;
    out.comment(&format!(
        "the rows' queries as scalar operands, a stage of {SCORE_STAGE_ELEMENTS} elements of each head of each row ahead \
         of the products (s[40:71] even stages, s[72:103] odd ones, {per_row} a row)"
    ));
    let bank = |stage: usize| 40 + (stage % 2) * per_row * rows;
    let slot = |stage: usize, row: usize, head: usize, step: usize| {
        bank(stage) + row * per_row + head * SCORE_STAGE_ELEMENTS + step
    };
    let stage_load = |out: &mut Source, stage: usize| {
        for (row, pointer) in address.iter().enumerate() {
            for head in 0..INDEX_HEADS {
                let first = slot(stage, row, head, 0);
                out.line(&format!(
                    "s_load_b{} s[{}:{}], s[{}:{}], {:#x}",
                    SCORE_STAGE_ELEMENTS * 32,
                    first,
                    first + SCORE_STAGE_ELEMENTS - 1,
                    pointer,
                    pointer + 1,
                    (head * INDEX_WIDTH + stage * SCORE_STAGE_ELEMENTS) * 4
                ));
            }
        }
    };
    stage_load(&mut out, 0);
    for chain in 0..INDEX_HEADS * rows {
        out.line(&format!("v_mov_b32 v{}, 0", 12 + chain));
    }
    let stages = INDEX_WIDTH / SCORE_STAGE_ELEMENTS;
    for stage in 0..stages {
        out.line("s_wait_kmcnt 0x0");
        if stage + 1 < stages {
            stage_load(&mut out, stage + 1);
        }
        for step in 0..SCORE_STAGE_ELEMENTS {
            let element = stage * SCORE_STAGE_ELEMENTS + step;
            for row in 0..rows {
                // two heads' fused multiply-adds issued as one dual instruction (the accumulators an even and an odd
                // register, the widened key element shared)
                for head in (0..INDEX_HEADS).step_by(2) {
                    let chain = 12 + row * INDEX_HEADS + head;
                    out.line(&format!(
                        "v_dual_fmac_f32 v{chain}, s{0}, v{1} :: v_dual_fmac_f32 v{2}, s{3}, v{1}",
                        slot(stage, row, head, step),
                        SCORE_KEY + element,
                        chain + 1,
                        slot(stage, row, head + 1, step),
                    ));
                }
            }
        }
    }
    out.comment("each row's clamped dots added in head order from +0");
    for chain in 0..INDEX_HEADS * rows {
        out.line(&format!("v_max_num_f32 v{0}, 0, v{0}", 12 + chain));
    }
    for (row, total) in sum.iter().enumerate() {
        let first = 12 + row * INDEX_HEADS;
        out.line(&format!("v_add_f32 v{total}, 0, v{first}"));
        for head in 1..INDEX_HEADS {
            out.line(&format!("v_add_f32 v{total}, v{total}, v{}", first + head));
        }
    }
    out.comment(
        "scores[(first row + row) * stride + block], the last row first, each over the blocks its row sees",
    );
    for row in (0..rows).rev() {
        if row + 1 < rows {
            seen(&mut out, row);
            out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
        }
        out.line(&format!("s_add_u32 s35, s24, s{}", index[row]));
        out.line("s_mul_i32 s35, s35, s14");
        out.line(&format!("v_add_u32 v{}, s35, v1", at[row]));
        out.line(&format!("v_lshlrev_b32 v{0}, 2, v{0}", at[row]));
        out.line(&format!(
            "global_store_dword v{}, v{}, s[10:11]",
            at[row], sum[row]
        ));
    }
    out.label(".Lnext");
    out.line("s_mov_b32 exec_lo, s34");
    out.line(&format!("s_add_u32 s31, s31, {rows}"));
    out.line("s_cmp_lt_u32 s31, s23");
    out.line("s_cbranch_scc1 .Ltilerow");
    out.label(".Lscored");
    out.line("s_mov_b32 exec_lo, s30");
    out.label(".Ldone");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// `s{total}` = the workgroup's count of keys `>= s{threshold}` over this thread's strided keys (`v[64:95]`, key `k`
/// block `t + 1024 k`, the first `s28` of them loaded): each wave's count by its lanes' compare masks, the waves' counts
/// through the local memory bank at byte `s44` (0 or 128), summed by a tree (integers: any order is the same count). `id`
/// names its label.
fn count_at_least(out: &mut Source, threshold: u32, total: u32, id: usize) {
    out.line("s_mov_b32 s40, 0");
    for key in 0..32 {
        out.line(&format!("s_cmp_le_u32 s28, {key}"));
        out.line(&format!("s_cbranch_scc1 .Lcounted{id}"));
        out.line(&format!("v_cmp_ge_u32 vcc_lo, v{}, s{threshold}", 64 + key));
        out.line("s_bcnt1_i32_b32 s41, vcc_lo");
        out.line("s_add_u32 s40, s40, s41");
    }
    out.label(&format!(".Lcounted{id}"));
    out.line("v_mov_b32 v5, s40");
    out.line("v_add_u32 v53, s44, v2");
    out.line("ds_store_b32 v53, v5");
    barrier(out);
    out.line("v_mov_b32 v5, s44");
    for quad in 0..8 {
        out.line(&format!(
            "ds_load_b128 v[{}:{}], v5 offset:{}",
            8 + quad * 4,
            11 + quad * 4,
            quad * 16
        ));
    }
    out.line("s_wait_dscnt 0x0");
    for step in [16, 8, 4, 2, 1] {
        for word in 0..step {
            out.line(&format!(
                "v_add_u32 v{0}, v{0}, v{1}",
                8 + word,
                8 + word + step
            ));
        }
    }
    out.line(&format!("v_readfirstlane_b32 s{total}, v8"));
}

/// **The ordered key of `v{value}`, zero where `s{valid}` is clear**: NaN and a block past the complete ones are zero.
fn ordered_key(out: &mut Source, value: u32, valid: &str) {
    out.line(&format!("v_not_b32 v9, v{value}"));
    out.line(&format!("v_or_b32 v10, 0x80000000, v{value}"));
    out.line(&format!("v_cmp_gt_i32 vcc_lo, 0, v{value}"));
    out.line("v_cndmask_b32 v9, v10, v9, vcc_lo");
    out.line(&format!("v_cmp_u_f32 vcc_lo, v{value}, v{value}"));
    out.line("v_cndmask_b32 v9, v9, 0, vcc_lo");
    out.line(&format!("v_cndmask_b32_e64 v{value}, 0, v9, {valid}"));
}

/// **The threshold's rounds at a digit of `bits` bits** (`s20` from zero, the keys `v[64:95]`, `s28` a thread): `s42`
/// the digit's shift, from the top; `s44` its bank (two, by the shift's lowest set bit, so a bank is never written
/// while another wave reads it); lane `d` of `v5` this wave's count at or above candidate `d`, its lanes `0..2^bits`
/// stored at the wave's row and summed over the waves in wave order; the largest digit whose count holds the budget
/// joins `s20` (digit zero always does: the prefix's own count).
fn threshold_rounds(out: &mut Source, bits: u32) {
    let candidates = 1_u32 << bits;
    out.line(&format!("s_mov_b32 s42, {}", 32 - bits));
    out.label(&format!(".Ldigit{bits}"));
    out.line(&format!("s_and_b32 s44, s42, {bits}"));
    out.line(&format!(
        "s_lshl_b32 s44, s44, {}",
        11 - bits.trailing_zeros()
    ));
    out.line(&format!("s_add_u32 s44, s44, {RADIX_BANKS}"));
    out.line("v_mov_b32 v5, 0");
    for digit in 1..candidates {
        out.line(&format!("s_lshl_b32 s21, {digit}, s42"));
        out.line("s_or_b32 s21, s20, s21");
        out.line("s_mov_b32 s40, 0");
        for key in 0..32 {
            out.line(&format!("s_cmp_le_u32 s28, {key}"));
            out.line(&format!("s_cbranch_scc1 .Lcount{bits}_{digit}"));
            out.line(&format!("v_cmp_ge_u32 vcc_lo, v{}, s21", 64 + key));
            out.line("s_bcnt1_i32_b32 s41, vcc_lo");
            out.line("s_add_u32 s40, s40, s41");
        }
        out.label(&format!(".Lcount{bits}_{digit}"));
        out.line(&format!("v_writelane_b32 v5, s40, {digit}"));
    }
    out.line(&format!("v_cmp_gt_u32 vcc_lo, {}, v55", candidates * 4));
    out.line("s_and_saveexec_b32 s30, vcc_lo");
    out.line("v_add3_u32 v53, v54, v55, s44");
    out.line("ds_store_b32 v53, v5");
    out.line("s_mov_b32 exec_lo, s30");
    barrier(out);
    out.line(&format!("v_cmp_gt_u32 vcc_lo, {}, v55", candidates * 4));
    out.line("s_and_saveexec_b32 s30, vcc_lo");
    out.line("v_add_u32 v53, s44, v55");
    for wave in 0..SELECT_THREADS / 32 {
        out.line(&format!(
            "ds_load_b32 v{}, v53 offset:{}",
            8 + wave,
            wave * 64
        ));
    }
    out.line("s_wait_dscnt 0x0");
    for step in [16, 8, 4, 2, 1] {
        for word in 0..step {
            out.line(&format!(
                "v_add_u32 v{0}, v{0}, v{1}",
                8 + word,
                8 + word + step
            ));
        }
    }
    out.line("s_mov_b32 exec_lo, s30");
    out.line(&format!("v_cmp_le_u32 vcc_lo, {BUDGET_BLOCKS}, v8"));
    out.line(&format!(
        "s_and_b32 vcc_lo, vcc_lo, 0x{:x}",
        ((1_u64 << candidates) - 2) as u32
    ));
    out.line("s_or_b32 vcc_lo, vcc_lo, 1");
    out.line("s_clz_i32_u32 s46, vcc_lo");
    out.line("s_sub_u32 s46, 31, s46");
    out.line("s_lshl_b32 s46, s46, s42");
    out.line("s_or_b32 s20, s20, s46");
    out.line(&format!("s_sub_u32 s42, s42, {bits}"));
    out.line("s_cmp_lt_i32 s42, 0");
    out.line(&format!("s_cbranch_scc0 .Ldigit{bits}"));
}

/// **`qsa_index_select`**: each row's mask of the blocks it attends.
///
/// Kernarg block: `0x00` the scores (`f32`, row 0 the dispatch's), `0x08` the masks out (`u32`, `words` a row), `0x10`
/// the first row's position, `0x14` `seated`, `0x18` the scores' stride, `0x1c` `words`, `0x20` the fold. One workgroup
/// a row; thread `t` holds blocks `32t .. 32t + 31` and writes word `t` (`t < words`). A row that sees at most 512
/// complete blocks sets every block up to its own; past that, the top 512 by `tenta_schedule::qsa::ordered`, equal
/// keys to the lower block, and the open block the row stands in.
#[must_use]
pub fn index_select() -> String {
    let mut out = Source::new(
        "qsa_index_select_gfx1201_v1.s",
        "Project-owned gfx1201 QSA block selection of the qwen4exp family (ADR-0068): one workgroup a row, a thread a word of 32 blocks; a row past 512 complete blocks keeps the 512 with the largest scores in the order where NaN ranks below every number and equal scores go to the lower block (the threshold found bit by bit from the top, the ties counted in block order), and the open block it stands in; a row within the budget keeps every block up to its own.",
    );
    out.comment("s[4:5] scores, s[6:7] masks, s8 first position, s9 seated, s10 stride, s11 words");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.row_fold_load(0x20);
    out.line("s_mov_b32 s13, 0");
    out.line("s_waitcnt lgkmcnt(0)");
    out.row_fold(12, &[], &[(0, 8), (3, 13)]);
    out.comment(
        "s12 the row, s14 its position, s15 its complete blocks, s16 the blocks it attends",
    );
    out.line("s_add_u32 s12, s12, s13");
    out.line("s_cmp_gt_u32 s9, 1");
    out.line("s_cselect_b32 s14, s12, 0");
    out.line("s_add_u32 s14, s8, s14");
    out.line("s_add_u32 s15, s14, 1");
    out.line("s_lshr_b32 s15, s15, 2");
    out.line("s_lshr_b32 s16, s14, 2");
    out.line("s_add_u32 s16, s16, 1");
    out.comment(
        "v1 this thread's first block, v2 its wave's byte in a bank, v3 its word's address",
    );
    out.line("v_lshlrev_b32 v1, 5, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line("s_mul_i32 s17, s12, s11");
    out.line("s_lshl_b32 s17, s17, 2");
    out.line("v_lshlrev_b32 v3, 2, v0");
    out.line("v_add_u32 v3, s17, v3");
    out.comment(
        "v4: this thread's attended blocks, clamped to its 32: (1 << n) - 1, all ones at 32",
    );
    out.line("v_sub_nc_u32 v4, s16, v1");
    out.line("v_cmp_gt_i32 vcc_lo, 0, v4");
    out.line("v_cndmask_b32 v4, v4, 0, vcc_lo");
    out.line("v_min_u32 v4, 32, v4");
    out.line("v_bfm_b32 v6, v4, 0");
    out.line("v_cmp_eq_u32 vcc_lo, 32, v4");
    out.line("v_cndmask_b32 v6, v6, -1, vcc_lo");
    out.line(&format!("s_cmp_gt_u32 s15, {BUDGET_BLOCKS}"));
    out.line("s_cbranch_scc1 .Lselect");
    out.comment("within the budget: every block up to the row's own");
    out.line("v_cmp_gt_u32 vcc_lo, s11, v0");
    out.line("s_and_saveexec_b32 s30, vcc_lo");
    out.line("global_store_dword v3, v6, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.label(".Lselect");
    out.comment(
        "the threshold's keys strided over the workgroup: key k of thread t is block t + 1024 k (s28 keys a thread, v52 \
         the complete blocks from this thread's first), so every wave counts a share of the row's blocks",
    );
    out.line("s_add_u32 s28, s15, 1023");
    out.line("s_lshr_b32 s28, s28, 10");
    out.line("v_sub_nc_u32 v52, s15, v0");
    out.line("s_mul_i32 s18, s12, s10");
    out.line("s_lshl_b32 s18, s18, 2");
    out.line("v_lshlrev_b32 v8, 2, v0");
    out.line("v_add_u32 v8, s18, v8");
    for key in 0..32 {
        out.line(&format!("s_cmp_le_u32 s28, {key}"));
        out.line("s_cbranch_scc1 .Lstrided");
        out.line(&format!("v_cmp_gt_i32 vcc_lo, v52, {}", key * 1024));
        out.line("s_and_saveexec_b32 s30, vcc_lo");
        out.line(&format!(
            "global_load_dword v{}, v8, s[4:5] offset:{}",
            64 + key,
            key * 4096
        ));
        out.line("s_mov_b32 exec_lo, s30");
    }
    out.label(".Lstrided");
    out.line("s_waitcnt vmcnt(0)");
    for key in 0..32 {
        out.comment(&format!("strided key {key}"));
        out.line(&format!("s_cmp_le_u32 s28, {key}"));
        out.line("s_cbranch_scc1 .Lordered");
        out.line(&format!("v_cmp_gt_i32 s31, v52, {}", key * 1024));
        ordered_key(&mut out, 64 + key, "s31");
    }
    out.label(".Lordered");
    out.comment(
        "s20 the threshold: the largest T with at least 512 keys at or above it, found from the top a digit a round: a \
         round counts the keys at or above each candidate of its digit, every wave its counts into a bank, and takes \
         the largest digit whose count holds the budget (integers: the same T at any digit's width). The width is the \
         row's own: four bits where a thread holds at most two keys (8K: 19.8 against 26.2 us bit by bit), two at \
         most sixteen (32K: 23.5 against 28.2), one past that (128K, whose count reads the banks four words a load)",
    );
    out.comment("v54 this wave's row of sixteen counts in a bank, v55 this lane's count in every wave's row");
    out.line("s_mov_b32 s20, 0");
    out.line("v_lshlrev_b32 v54, 4, v2");
    out.line("v_and_b32 v55, 31, v0");
    out.line("v_lshlrev_b32 v55, 2, v55");
    out.line("s_cmp_le_u32 s28, 2");
    out.line("s_cbranch_scc1 .Lwidth4");
    out.line("s_cmp_le_u32 s28, 16");
    out.line("s_cbranch_scc1 .Lwidth2");
    out.comment("one bit a round, each round's count through the two count banks (s44 0 or 128)");
    out.line("s_mov_b32 s42, 31");
    out.label(".Lbit");
    out.line("s_lshl_b32 s43, 1, s42");
    out.line("s_and_b32 s44, s42, 1");
    out.line("s_lshl_b32 s44, s44, 7");
    out.line("s_or_b32 s21, s20, s43");
    count_at_least(&mut out, 21, 22, 0);
    out.line(&format!("s_cmp_ge_u32 s22, {BUDGET_BLOCKS}"));
    out.line("s_cselect_b32 s20, s21, s20");
    out.line("s_sub_u32 s42, s42, 1");
    out.line("s_cmp_lt_i32 s42, 0");
    out.line("s_cbranch_scc0 .Lbit");
    out.line("s_branch .Lthreshold");
    out.label(".Lwidth2");
    threshold_rounds(&mut out, 2);
    out.line("s_branch .Lthreshold");
    out.label(".Lwidth4");
    threshold_rounds(&mut out, 4);
    out.label(".Lthreshold");
    out.comment("s23 the keys above T, s24 the ties at T still taken");
    out.line("s_add_u32 s21, s20, 1");
    out.line("s_mov_b32 s44, 128");
    count_at_least(&mut out, 21, 23, 1);
    out.line(&format!("s_sub_u32 s24, {BUDGET_BLOCKS}, s23"));
    out.comment("the keys: ordered scores of the complete blocks, zero past them (v7 this thread's complete ones)");
    out.line("v_sub_nc_u32 v7, s15, v1");
    out.line("v_cmp_gt_i32 vcc_lo, 0, v7");
    out.line("v_cndmask_b32 v7, v7, 0, vcc_lo");
    out.line("v_min_u32 v7, 32, v7");
    out.line("s_mul_i32 s18, s12, s10");
    out.line("s_lshl_b32 s18, s18, 2");
    out.line("v_lshlrev_b32 v8, 2, v1");
    out.line("v_add_u32 v8, s18, v8");
    for key in 0..32 {
        out.line(&format!("v_cmp_gt_u32 vcc_lo, v7, {key}"));
        out.line("s_and_saveexec_b32 s30, vcc_lo");
        out.line(&format!(
            "global_load_dword v{}, v8, s[4:5] offset:{}",
            64 + key,
            key * 4
        ));
        out.line("s_mov_b32 exec_lo, s30");
    }
    out.line("s_waitcnt vmcnt(0)");
    for key in 0..32 {
        let value = 64 + key;
        out.comment(&format!(
            "key {key}: NaN and a block past the complete ones are zero"
        ));
        out.line(&format!("v_cmp_gt_u32 s31, v7, {key}"));
        out.line(&format!("v_not_b32 v9, v{value}"));
        out.line(&format!("v_or_b32 v10, 0x80000000, v{value}"));
        out.line(&format!("v_cmp_gt_i32 vcc_lo, 0, v{value}"));
        out.line("v_cndmask_b32 v9, v10, v9, vcc_lo");
        out.line(&format!("v_cmp_u_f32 vcc_lo, v{value}, v{value}"));
        out.line("v_cndmask_b32 v9, v9, 0, vcc_lo");
        out.line(&format!("v_cndmask_b32_e64 v{value}, 0, v9, s31"));
    }

    out.comment("this thread's ties at T among its complete blocks (v11), and the ties of the threads before it");
    out.line("v_mov_b32 v11, 0");
    for key in 0..32 {
        out.line(&format!("v_cmp_eq_u32 s31, s20, v{}", 64 + key));
        out.line(&format!("v_cmp_gt_u32 vcc_lo, v7, {key}"));
        out.line("s_and_b32 vcc_lo, vcc_lo, s31");
        out.line("v_add_co_ci_u32_e32 v11, vcc_lo, 0, v11, vcc_lo");
    }
    out.comment("an inclusive scan of the wave's lanes: two rows of sixteen, then the first row's sum into the second");
    out.line("v_mov_b32 v12, v11");
    out.line("s_nop 1");
    for shift in [1, 2, 4, 8] {
        out.line(&format!(
            "v_add_u32 v12, v12, v12 row_shr:{shift} bound_ctrl:0"
        ));
        out.line("s_nop 1");
    }
    out.line("v_readlane_b32 s25, v12, 15");
    out.line("s_mov_b32 s26, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, 0xffff0000");
    out.line("v_add_u32 v12, s25, v12");
    out.line("s_mov_b32 exec_lo, s26");
    out.line("s_nop 1");
    out.line("v_readlane_b32 s25, v12, 31");
    out.line("v_mov_b32 v13, s25");
    out.line("ds_store_b32 v2, v13 offset:256");
    barrier(&mut out);
    out.comment("v14: the ties of the waves before this one");
    out.line("v_mov_b32 v5, 0");
    for quad in 0..8 {
        out.line(&format!(
            "ds_load_b128 v[{}:{}], v5 offset:{}",
            20 + quad * 4,
            23 + quad * 4,
            256 + quad * 16
        ));
    }
    out.line("s_wait_dscnt 0x0");
    out.line("v_mov_b32 v14, 0");
    out.line("v_lshrrev_b32 v15, 5, v0");
    for wave in 0..32 {
        out.line(&format!("v_cmp_lt_u32 vcc_lo, {wave}, v15"));
        out.line(&format!("v_cndmask_b32 v16, 0, v{}, vcc_lo", 20 + wave));
        out.line("v_add_u32 v14, v14, v16");
    }
    out.comment(
        "v14 = the ties before this thread; v15 = the ties it may take (clamped to [0, its own])",
    );
    out.line("v_add_u32 v14, v14, v12");
    out.line("v_sub_nc_u32 v14, v14, v11");
    out.line("v_sub_nc_u32 v15, s24, v14");
    out.line("v_cmp_gt_i32 vcc_lo, 0, v15");
    out.line("v_cndmask_b32 v15, v15, 0, vcc_lo");
    out.line("v_min_u32 v15, v15, v11");
    out.comment(
        "the word: above T, a taken tie (v16 counts this thread's ties so far), the open block",
    );
    out.line("v_mov_b32 v16, 0");
    out.line("v_mov_b32 v17, 0");
    for key in 0..32 {
        let value = 64 + key;
        out.line(&format!("v_cmp_lt_u32 s31, s20, v{value}"));
        out.line(&format!("v_cmp_eq_u32 s32, s20, v{value}"));
        out.line(&format!("v_cmp_gt_u32 vcc_lo, v7, {key}"));
        out.line("s_and_b32 s32, s32, vcc_lo");
        out.line("v_cmp_lt_u32 vcc_lo, v16, v15");
        out.line("s_and_b32 vcc_lo, vcc_lo, s32");
        out.line("s_or_b32 vcc_lo, vcc_lo, s31");
        out.line(&format!(
            "v_cndmask_b32 v18, 0, 0x{:x}, vcc_lo",
            1_u32 << key
        ));
        out.line("v_or_b32 v17, v17, v18");
        out.line("v_mov_b32 v18, 0");
        out.line("v_cndmask_b32_e64 v18, 0, 1, s32");
        out.line("v_add_u32 v16, v16, v18");
    }
    out.comment("the open block, where the row stands in one: bit s15 when s16 > s15");
    out.line("s_cmp_gt_u32 s16, s15");
    out.line("s_cbranch_scc0 .Lstore");
    out.line("v_sub_nc_u32 v18, s15, v1");
    out.line("v_cmp_gt_u32 vcc_lo, 32, v18");
    out.line("v_lshlrev_b32 v19, v18, 1");
    out.line("v_cndmask_b32 v19, 0, v19, vcc_lo");
    out.line("v_or_b32 v17, v17, v19");
    out.label(".Lstore");
    out.line("v_cmp_gt_u32 vcc_lo, s11, v0");
    out.line("s_and_saveexec_b32 s30, vcc_lo");
    out.line("global_store_dword v3, v17, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}
