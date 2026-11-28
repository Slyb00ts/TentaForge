// =============================================================================
// File: attention_flash_fp8_cache.rs
// Description: The default FP8 mode's prompt attention read directly from the FP8 E4M3 key and value cache (TF-P02-095 S23): attention_flash_fp8's grouped shape, eight-bit products and lazy maximum, with the staged tile copied from the cache's codes as they lie and each position's single-precision key and value scales applied in single precision.
// Example: kernel-forge attention-flash-fp8-cache backends/amd/asm/attention_flash_fp8_cache_gfx1201_v1.s
// =============================================================================

//! **Why a third prompt attention.** With the FP8 cache (`attention_fp8`'s layout: E4M3 codes under
//! one single-precision scale a position and key head) the prompt pass attended through
//! `AttentionFp8`, the flash-decoding program a verify run and a step use: one wave a sixteen-query
//! tile, the key codes widened to half precision, slices of 4,096 positions and a fold after them.
//! At sixteen thousand positions that was four times `AttentionFlashFp8` over the half-precision
//! cache. This program is `AttentionFlashFp8` — a workgroup of twelve waves is the six query heads
//! of a key head over two tiles of sixteen queries, both products on
//! `v_wmma_f32_16x16x16_fp8_fp8`, the causal mask on the diagonal tile only and a running maximum
//! that moves only past eight binades — reading the FP8 cache.
//!
//! **The staged tile is the cache's bytes.** A key tile's operand pair is sixteen consecutive
//! bytes of a position's head, so the depth is permuted (logical dimension tile `2j + e`, lane half
//! `h`, element `k` is dimension `32j + 16h + 8e + k`) and the query is narrowed in the same order;
//! the score is the same sum. A value operand is eight consecutive bytes of the cache's transposed
//! block. Nothing is converted while a tile is staged.
//!
//! **The scales, in single precision, through the scalar cache.** Every wave loads the tile's
//! sixteen key and sixteen value scales into scalar registers (a vector lane would need eight of
//! each from the group segment, which cost a tenth of the program). A score is the product times
//! its key's scale (`fma` with minus the running maximum, which the product no longer starts from;
//! a lane half takes its eight keys' scales under its half of the execution mask). A softmax weight
//! is multiplied by its value's scale before it narrows; the denominator sums the weights before.
//! So that the scaled weight stays inside E4M3's range, the value scales are taken relative to
//! `2^G`, the smallest power of two at or above the largest value scale the walk has met (a
//! position past the chunk's last counts as zero): when a tile's largest passes `1.5 · 2^G`, `G`
//! moves to it and the accumulators are multiplied by the change, as the running maximum does.
//! Every wave reaches the same `G` from the same scales. A weight is below `2^8`, its scaled form
//! below `384`, under E4M3's `448`. The output is multiplied by `2^G` with the reciprocal of the
//! denominator.

use super::BLOCK_POSITIONS;
use crate::asm::Source;

/// Query tokens and keys in one matrix tile.
const TILE: usize = 16;
const HEAD_DIM: usize = 256;
const DIM_TILES: usize = HEAD_DIM / TILE;
/// Query heads sharing one key head: the waves of one query tile.
pub const GROUP: usize = 6;
/// Bytes one wave's E4M3 operand of two dimension tiles occupies in the group segment: sixteen a
/// lane.
const PAIR_SLOT: usize = 512;
/// Bytes of one staged tile's key operands; the value operands follow.
const KEY_BYTES: usize = PAIR_SLOT * DIM_TILES / 2;
/// Bytes of one staged tile, keys and values: the group segment holds two.
pub const TILE_BYTES: usize = 2 * KEY_BYTES;
/// Query tiles of sixteen one workgroup covers.
pub const QUERY_TILES: usize = 2;
/// Waves of one workgroup.
pub const WAVES: usize = GROUP * QUERY_TILES;
/// Operand pairs of a staged tile: eight of keys, then eight of values.
const PAIRS: usize = DIM_TILES;
/// Pairs one wave stages at most; the last of them only some waves have.
const JOBS: usize = PAIRS.div_ceil(WAVES);
/// Scalar registers a job's index, its group-segment place and its memory offset sit in.
const fn job_registers(job: usize) -> (usize, usize, usize) {
    (61 + job, 56 + job, 66 + job)
}
/// Scalar registers of a tile's sixteen key scales, then its sixteen value scales.
const KEY_SCALES: usize = 72;
const VALUE_SCALES: usize = KEY_SCALES + TILE;
/// Binades a row's maximum may grow before the running maximum follows it.
const GROWTH: f32 = 8.0;
/// How far past `2^G` a tile's largest value scale may lie before `G` follows it: a weight below
/// `2^8` times this stays below E4M3's 448.
const SCALE_HEADROOM: f32 = 1.5;
/// E4M3's largest finite value: every query element is clamped to it before it narrows.
const E4M3_MAX: f32 = 448.0;
const E4M3_HIGH: usize = 70;
const E4M3_LOW: usize = 71;
/// The chunk's last position.
const LAST: usize = 34;
/// `2^-G`, the bound `1.5 · 2^G` and `2^G`.
const GSCALE: usize = 35;
const GBOUND: usize = 36;
const GINVERSE: usize = 37;
/// This tile's block, as a byte offset, and its scales' offset past it.
const BLOCK: usize = 45;
const SCALE_OFFSET: usize = 52;

/// **Vector registers a lane the module declares** (`compute_pgm_rsrc1` granule 29 in the backend's
/// `attention_flash_fp8_cache_spec`): two twelve-wave workgroups a work-group processor. Every
/// register the program names lies below it, or the hardware hands it another wave's.
pub const REGISTERS: usize = 240;

/// Bytes one block of a cache row of `row` elements takes (`attention_fp8::block_bytes`).
const fn block_bytes(row: usize) -> usize {
    BLOCK_POSITIONS as usize * row + row / 4
}

/// One card's or the whole model's heads.
#[derive(Clone, Copy)]
struct Geometry {
    query_stride: usize,
    heads: usize,
    kv_row: usize,
}

/// `qwen35`'s twenty-four heads over four key heads.
const QWEN35: Geometry = Geometry {
    query_stride: 6144,
    heads: 24,
    kv_row: 1024,
};

/// **One card's share of `qwen35`'s heads on a tensor-parallel group**: `key_heads` key heads and
/// their six query heads each, compact (two on the pair, TF-P02-095; one on the cards of a group
/// of three or four, ADR-0049 slice S24-7).
const fn qwen35_share(key_heads: usize) -> Geometry {
    Geometry {
        query_stride: key_heads * GROUP * 256,
        heads: key_heads * GROUP,
        kv_row: key_heads * 256,
    }
}

pub fn write() -> String {
    emit(QWEN35)
}

pub fn write_pair() -> String {
    emit(qwen35_share(2))
}

/// The same program over one card's key head of a tensor-parallel group (ADR-0049 slice S24-7).
pub fn write_share_h6() -> String {
    emit(qwen35_share(1))
}

/// The byte a query lane's element of logical dimension tile `tile` starts at, past its half's
/// sixteen elements: the depth permutation the key pairs are staged in.
const fn query_offset(tile: usize, half: usize) -> usize {
    4 * (32 * (tile / 2) + 8 * (tile % 2)) + 16 * half
}

#[allow(clippy::too_many_lines)]
fn emit(geometry: Geometry) -> String {
    let Geometry {
        query_stride,
        heads,
        kv_row,
    } = geometry;
    let kv_heads = heads / GROUP;
    let block = block_bytes(kv_row);
    let (file, who) = if heads == 24 {
        (
            "attention_flash_fp8_cache_gfx1201_v1.s",
            "twenty-four heads over four key heads",
        )
    } else if heads == 12 {
        (
            "attention_flash_fp8_cache_h12_gfx1201_v1.s",
            "one card's twelve heads over two key heads on a tensor-parallel pair",
        )
    } else {
        assert_eq!(heads, GROUP, "a share of one key head");
        (
            "attention_flash_fp8_cache_h6_gfx1201_v1.s",
            "one card's six heads over one key head on a tensor-parallel group",
        )
    };
    let mut out = Source::new(
        file,
        &format!(
            "Project-owned gfx1201 prompt attention over the FP8 E4M3 cache (TF-P02-095 S23, the default FP8 mode): causal grouped-query attention over heads of 256, {who}, the cache's codes staged as they lie for the twelve waves of a key head's two tiles of queries, both products on v_wmma_f32_16x16x16_fp8_fp8, each score times its key's scale and each weight times its value's scale relative to a lazily moved power of two before it narrows."
        ),
    );
    let qf = 8;
    let o = qf + 2 * DIM_TILES;
    let s = o + 8 * DIM_TILES;
    let bank = s + 8;
    let raw = bank + 32;
    let maxv = raw + 4 * JOBS;
    let den = maxv + 1;
    let kaddr = den + 1;
    let vaddr = kaddr + 1;
    let lds = vaddr + 1;
    let lread = lds + 1;
    let keyidx = lread + 1;
    let qidx = keyidx + 1;
    let negbig = qidx + 1;
    let tmp = negbig + 1;
    let kbase = tmp + 6;
    let vbase = kbase + 1;
    let negm = vbase + 1;
    assert!(
        negm < REGISTERS,
        "the program fits the {REGISTERS} registers its module declares"
    );
    let fold = format!(
        "{:#010x}",
        (std::f32::consts::LOG2_E / (HEAD_DIM as f32).sqrt()).to_bits()
    );
    let growth = format!("{:#010x}", GROWTH.to_bits());
    let headroom = format!("{:#010x}", SCALE_HEADROOM.to_bits());
    let tile_shift = TILE.ilog2();

    out.comment("s[4:5] out, s[6:7] query, s[8:9] key cache, s[10:11] value cache, s14 the");
    out.comment("chunk's first position, s16 tokens in the chunk, s[40:41] the seat's row of the");
    out.comment("block table; the layer's first element (0x34) is zero: a layer's FP8 cache is");
    out.comment("its own allocation");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s14, s[0:1], 0x30");
    out.line("s_load_dword s16, s[0:1], 0x38");
    out.line("s_load_dwordx2 s[40:41], s[0:1], 0x20");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_and_b32 v2, 15, v1");
    out.line("v_lshrrev_b32 v3, 4, v1");
    out.comment("a workgroup is a key head's query heads over two tiles of queries: wave w the");
    out.comment("head key head * group + w mod 6 over the tile w / 6");
    out.line("s_mov_b32 s19, ttmp9");
    out.line("v_lshrrev_b32 v5, 5, v0");
    out.line("v_readfirstlane_b32 s48, v5");
    out.divide("s19", &format!("{kv_heads}"), 5, 6, 4);
    out.line("v_readfirstlane_b32 s30, v5");
    out.line("v_readfirstlane_b32 s31, v6");
    out.line("s_mov_b32 s51, 0");
    for tile in 1..QUERY_TILES {
        out.line(&format!("s_cmp_ge_u32 s48, {}", GROUP * tile));
        out.line("s_addc_u32 s51, s51, 0");
    }
    out.line(&format!("s_mul_i32 s49, s51, {GROUP}"));
    out.line("s_sub_u32 s49, s48, s49");
    out.line(&format!("s_mul_i32 s20, s31, {GROUP}"));
    out.line("s_add_u32 s20, s20, s49");
    out.line(&format!(
        "s_lshl_b32 s47, s30, {}",
        tile_shift + QUERY_TILES.ilog2()
    ));
    out.line(&format!("s_lshl_b32 s21, s51, {tile_shift}"));
    out.line("s_add_u32 s21, s21, s47");
    out.comment("the key head's first byte of a position's codes");
    out.line(&format!("s_mul_i32 s22, s31, {HEAD_DIM}"));
    out.line(&format!("s_mul_i32 s23, s20, {HEAD_DIM}"));
    out.comment("this lane's query, absolute, and the first key its row of the score tile holds");
    out.line(&format!("v_lshlrev_b32 v{keyidx}, 3, v3"));
    out.line(&format!("v_add_u32 v{qidx}, s21, v2"));
    out.line(&format!("v_add_u32 v{qidx}, s14, v{qidx}"));
    out.line(&format!("v_mov_b32 v{negbig}, 0xf149f2ca"));
    out.comment("E4M3's largest finite magnitude: every narrowed query element is clamped to it");
    out.line(&format!(
        "s_mov_b32 s{E4M3_HIGH}, {:#010x}",
        E4M3_MAX.to_bits()
    ));
    out.line(&format!(
        "s_mov_b32 s{E4M3_LOW}, {:#010x}",
        (-E4M3_MAX).to_bits()
    ));
    out.line("s_mov_b32 s28, 0x76543210");
    out.line("s_mov_b32 s29, 0xfedcba98");
    out.comment("rows past the chunk's last token read its last row and are not stored");
    out.line("s_sub_u32 s17, s16, 1");
    out.line(&format!("v_add_u32 v{tmp}, s21, v2"));
    out.line(&format!("v_min_u32 v{}, s17, v{tmp}", tmp + 1));
    out.line(&format!(
        "v_mul_u32_u24 v{tmp}, {query_stride}, v{}",
        tmp + 1
    ));
    out.line(&format!("v_add_u32 v{tmp}, s23, v{tmp}"));
    out.comment("the lane's half h starts its sixteen of each pair of dimension tiles at 16h");
    out.line(&format!("v_lshlrev_b32 v{}, 4, v3", tmp + 1));
    out.line(&format!("v_add_u32 v{tmp}, v{}, v{tmp}", tmp + 1));
    out.line(&format!("v_lshlrev_b32 v{tmp}, 2, v{tmp}"));
    out.comment("**The query, narrowed once, in the keys' depth order**: eight single-precision");
    out.comment("elements a dimension tile, times the score scale and log2(e), into two registers");
    out.comment("of E4M3 codes");
    for quarter in 0..DIM_TILES / 4 {
        for slot in 0..4 {
            let dimension = 4 * quarter + slot;
            for half in 0..2 {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{tmp}, s[6:7] offset:{}",
                    bank + 8 * slot + 4 * half,
                    bank + 8 * slot + 4 * half + 3,
                    query_offset(dimension, half)
                ));
            }
        }
        out.line("s_waitcnt vmcnt(0)");
        for slot in 0..4 {
            let dimension = 4 * quarter + slot;
            for index in 0..8 {
                out.line(&format!(
                    "v_mul_f32 v{0}, {fold}, v{0}",
                    bank + 8 * slot + index
                ));
                out.line(&format!(
                    "v_med3_num_f32 v{0}, v{0}, s{E4M3_LOW}, s{E4M3_HIGH}",
                    bank + 8 * slot + index
                ));
            }
            for word in 0..2 {
                let first = bank + 8 * slot + 4 * word;
                let destination = qf + 2 * dimension + word;
                out.line(&format!(
                    "v_cvt_pk_fp8_f32 v{destination}, v{first}, v{}",
                    first + 1
                ));
                out.line(&format!(
                    "v_cvt_pk_fp8_f32 v{destination}, v{}, v{} op_sel:[0,0,1]",
                    first + 2,
                    first + 3
                ));
            }
        }
    }
    out.comment("key pair address, the lane's part: key c, bytes 16h.. of each 32 of its head");
    out.line(&format!("v_mul_u32_u24 v{kbase}, {kv_row}, v2"));
    out.line(&format!("v_add_u32 v{kbase}, s22, v{kbase}"));
    out.line(&format!("v_lshlrev_b32 v{tmp}, 4, v3"));
    out.line(&format!("v_add_u32 v{kbase}, v{tmp}, v{kbase}"));
    out.comment("value operand address: the transposed block's dimension r, positions 8h..");
    out.line(&format!(
        "s_mul_i32 s55, s31, {}",
        HEAD_DIM * BLOCK_POSITIONS as usize
    ));
    out.line(&format!("v_lshlrev_b32 v{vbase}, 4, v2"));
    out.line(&format!("v_add_u32 v{vbase}, s55, v{vbase}"));
    out.line(&format!("v_lshlrev_b32 v{tmp}, 3, v3"));
    out.line(&format!("v_add_u32 v{vbase}, v{tmp}, v{vbase}"));
    out.comment("the scales' offset in a block: past the codes, the key head's sixteen");
    out.line(&format!(
        "s_mul_i32 s{SCALE_OFFSET}, s31, {}",
        4 * BLOCK_POSITIONS
    ));
    out.line(&format!(
        "s_add_u32 s{SCALE_OFFSET}, s{SCALE_OFFSET}, {}",
        BLOCK_POSITIONS as usize * kv_row
    ));
    out.comment("the first tile sets the running maximum whatever it starts at, and 2^G");
    out.line(&format!("v_mov_b32 v{maxv}, 0"));
    out.line(&format!("v_mov_b32 v{negm}, 0"));
    out.line(&format!("v_mov_b32 v{den}, 0"));
    out.line(&format!("s_mov_b32 s{GSCALE}, 1.0"));
    out.line(&format!("s_mov_b32 s{GBOUND}, 0"));
    out.line(&format!("s_mov_b32 s{GINVERSE}, 1.0"));
    for index in 0..8 * DIM_TILES {
        out.line(&format!("v_mov_b32 v{}, 0", o + index));
    }
    out.comment("key tiles to walk: every position up to the workgroup's last query, held to");
    out.comment("the chunk's last position, so no tile past the chunk's last block is read (its");
    out.comment("entry of the block table may be unmapped or another seat's); s24 the first,");
    out.comment("which the diagonal test is held to for both tiles of queries");
    out.line("s_add_u32 s24, s14, s47");
    out.line(&format!("s_add_u32 s25, s24, {}", QUERY_TILES * TILE - 1));
    out.line("s_add_u32 s55, s14, s17");
    out.line(&format!("s_mov_b32 s{LAST}, s55"));
    out.line("s_min_u32 s25, s25, s55");
    out.line(&format!("s_lshr_b32 s25, s25, {tile_shift}"));
    out.line("s_add_u32 s25, s25, 1");
    out.line("s_mov_b32 s26, 0");
    out.line("s_mov_b32 s27, 0");
    out.comment("this lane's sixteen bytes of every staged pair of operands, and the buffer");
    out.line(&format!("v_lshlrev_b32 v{lds}, 4, v1"));
    out.line("s_mov_b32 s50, 0");
    out.comment("this wave's share of a tile: pair w and, below four, pair w + 12 of the eight");
    out.comment("key and eight value pairs; where each loads from and lands");
    for j in 0..JOBS {
        let (job, place, offset) = job_registers(j);
        let (job, place, offset) = (format!("s{job}"), format!("s{place}"), format!("s{offset}"));
        out.line(&format!("s_add_u32 {job}, s48, {}", WAVES * j));
        out.line(&format!("s_and_b32 s55, {job}, {}", PAIRS / 2 - 1));
        out.comment("a key pair's 32 bytes, a value pair's two transposed tiles of 256");
        out.line(&format!("s_lshl_b32 {offset}, s55, 5"));
        out.line(&format!("s_lshl_b32 s54, s55, {}", PAIR_SLOT.ilog2()));
        out.line(&format!("s_cmp_ge_u32 {job}, {}", PAIRS / 2));
        out.line(&format!("s_cselect_b32 {offset}, s54, {offset}"));
        out.line(&format!("s_cselect_b32 s55, {KEY_BYTES}, 0"));
        out.line(&format!("s_add_u32 {place}, s54, s55"));
    }
    // **The next tile's operands load while this one computes**: one block of the table, one
    // tile; the last tile loads itself again rather than run past the table.
    let issue = |out: &mut Source, tile: &str, name: &str| {
        out.line(&format!("s_lshl_b32 s42, {tile}, 2"));
        out.line("s_load_dword s43, s[40:41], s42");
        out.line("s_waitcnt lgkmcnt(0)");
        out.line(&format!("s_mul_i32 s43, s43, {block}"));
        out.line(&format!("s_mov_b32 s{BLOCK}, s43"));
        out.line(&format!("v_add_u32 v{kaddr}, s43, v{kbase}"));
        out.line(&format!("v_add_u32 v{vaddr}, s43, v{vbase}"));
        for j in 0..JOBS {
            let (job, _, offset) = job_registers(j);
            let (job, offset) = (format!("s{job}"), format!("s{offset}"));
            let raw = raw + 4 * j;
            if (j + 1) * WAVES > PAIRS {
                out.line(&format!("s_cmp_lt_u32 {job}, {PAIRS}"));
                out.line(&format!("s_cbranch_scc0 .Lissued{j}{name}"));
            }
            out.line(&format!("s_cmp_lt_u32 {job}, {}", PAIRS / 2));
            out.line(&format!("s_cbranch_scc0 .Lvalue{j}{name}"));
            out.line(&format!("v_add_u32 v{tmp}, {offset}, v{kaddr}"));
            out.line(&format!(
                "global_load_dwordx4 v[{raw}:{}], v{tmp}, s[8:9]",
                raw + 3
            ));
            out.line(&format!("s_branch .Lissued{j}{name}"));
            out.label(&format!(".Lvalue{j}{name}"));
            out.line(&format!("v_add_u32 v{tmp}, {offset}, v{vaddr}"));
            out.line(&format!(
                "global_load_dwordx2 v[{raw}:{}], v{tmp}, s[10:11]",
                raw + 1
            ));
            out.line(&format!(
                "global_load_dwordx2 v[{}:{}], v{tmp}, s[10:11] offset:256",
                raw + 2,
                raw + 3
            ));
            out.label(&format!(".Lissued{j}{name}"));
        }
    };
    out.comment("the first tile's operands");
    issue(&mut out, "s27", "first");
    out.label(".Lkeytile");
    out.comment("this tile's scales through the scalar cache, arriving while the tile is staged");
    out.line(&format!("s_add_u32 s46, s{BLOCK}, s{SCALE_OFFSET}"));
    out.line(&format!(
        "s_load_dwordx16 s[{KEY_SCALES}:{}], s[8:9], s46",
        KEY_SCALES + TILE - 1
    ));
    out.line(&format!(
        "s_load_dwordx16 s[{VALUE_SCALES}:{}], s[10:11], s46",
        VALUE_SCALES + TILE - 1
    ));
    out.line("s_waitcnt vmcnt(0)");
    out.comment("**Staged as they lie**: a pair's sixteen bytes a lane");
    for j in 0..JOBS {
        let (job, place, _) = job_registers(j);
        let (job, place) = (format!("s{job}"), format!("s{place}"));
        let raw = raw + 4 * j;
        if (j + 1) * WAVES > PAIRS {
            out.line(&format!("s_cmp_lt_u32 {job}, {PAIRS}"));
            out.line(&format!("s_cbranch_scc0 .Lstaged{j}"));
        }
        out.line(&format!("s_add_u32 s54, {place}, s50"));
        out.line(&format!("v_add_u32 v{tmp}, s54, v{lds}"));
        out.line(&format!("ds_store_b128 v{tmp}, v[{raw}:{}]", raw + 3));
        out.label(&format!(".Lstaged{j}"));
    }
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.comment("the next tile, or this one again when it is the last");
    out.line("s_add_u32 s59, s27, 1");
    out.line("s_sub_u32 s55, s25, 1");
    out.line("s_min_u32 s59, s59, s55");
    issue(&mut out, "s59", "next");
    out.comment("the tile's buffer, which every operand read below addresses");
    out.line(&format!("v_add_u32 v{lread}, s50, v{lds}"));
    for pair in 0..DIM_TILES / 2 {
        out.line(&format!(
            "ds_load_b128 v[{}:{}], v{lread} offset:{}",
            bank + 4 * pair,
            bank + 4 * pair + 3,
            PAIR_SLOT * pair
        ));
    }
    out.comment("**2^G follows the tile's largest value scale** past 1.5 * 2^G, the accumulators");
    out.comment("with it; a position past the chunk's last counts as zero (the scales arrived");
    out.comment("with the table entry the next tile's issue waited for)");
    out.line(&format!("s_add_u32 s55, s26, {}", TILE - 1));
    out.line(&format!("s_cmp_le_u32 s55, s{LAST}"));
    out.line("s_cbranch_scc1 .Lwhole");
    for position in 0..TILE {
        out.line(&format!("s_add_u32 s55, s26, {position}"));
        out.line(&format!("s_cmp_le_u32 s55, s{LAST}"));
        out.line(&format!(
            "s_cselect_b32 s{0}, s{0}, 0",
            VALUE_SCALES + position
        ));
    }
    out.label(".Lwhole");
    out.line(&format!(
        "s_max_num_f32 s55, s{VALUE_SCALES}, s{}",
        VALUE_SCALES + 1
    ));
    for position in 2..TILE {
        out.line(&format!(
            "s_max_num_f32 s55, s55, s{}",
            VALUE_SCALES + position
        ));
    }
    out.line(&format!("s_cmp_lt_f32 s{GBOUND}, s55"));
    out.line("s_cbranch_scc0 .Lscaled");
    out.line(&format!("v_mov_b32 v{tmp}, s55"));
    out.line(&format!("v_frexp_exp_i32_f32 v{}, v{tmp}", tmp + 1));
    out.line(&format!("v_sub_u32 v{}, 0, v{}", tmp + 2, tmp + 1));
    out.line(&format!("v_ldexp_f32 v{}, 1.0, v{}", tmp + 3, tmp + 2));
    out.line(&format!(
        "v_ldexp_f32 v{}, {headroom}, v{}",
        tmp + 4,
        tmp + 1
    ));
    out.line(&format!("v_ldexp_f32 v{}, 1.0, v{}", tmp + 2, tmp + 1));
    out.line(&format!(
        "v_mul_f32 v{}, s{GINVERSE}, v{}",
        tmp + 5,
        tmp + 3
    ));
    for index in 0..8 * DIM_TILES {
        out.line(&format!("v_mul_f32 v{0}, v{0}, v{1}", o + index, tmp + 5));
    }
    out.line(&format!("v_readfirstlane_b32 s{GSCALE}, v{}", tmp + 3));
    out.line(&format!("v_readfirstlane_b32 s{GBOUND}, v{}", tmp + 4));
    out.line(&format!("v_readfirstlane_b32 s{GINVERSE}, v{}", tmp + 2));
    out.line("s_nop 4");
    out.label(".Lscaled");
    out.comment("the value scales over 2^G");
    for position in 0..TILE {
        out.line(&format!(
            "s_mul_f32 s{0}, s{0}, s{GSCALE}",
            VALUE_SCALES + position
        ));
    }
    for index in 0..8 {
        out.line(&format!("v_mov_b32 v{}, 0", s + index));
    }
    for dimension in 0..DIM_TILES {
        if dimension % 2 == 0 {
            out.line(&format!(
                "s_wait_dscnt {:#x}",
                DIM_TILES / 2 - 1 - dimension / 2
            ));
        }
        out.line(&format!(
            "v_wmma_f32_16x16x16_fp8_fp8 v[{s}:{}], v[{}:{}], v[{}:{}], v[{s}:{}]",
            s + 7,
            bank + 2 * dimension,
            bank + 2 * dimension + 1,
            qf + 2 * dimension,
            qf + 2 * dimension + 1,
            s + 7
        ));
    }
    out.comment("**Each score times its key's scale**, less the running maximum: the exponent of");
    out.comment("the weight; lanes 0-15 hold keys 0-7 of the tile, lanes 16-31 keys 8-15");
    for (mask, first) in [("0xffff", KEY_SCALES), ("0xffff0000", KEY_SCALES + 8)] {
        out.line(&format!("s_mov_b32 exec_lo, {mask}"));
        for index in 0..8 {
            out.line(&format!(
                "v_fma_f32 v{0}, v{0}, s{1}, v{negm}",
                s + index,
                first + index
            ));
        }
    }
    out.line("s_mov_b32 exec_lo, -1");
    out.comment("**The causal mask on the diagonal tile only**: a tile whose last key is at or");
    out.comment("before the workgroup's first query is seen whole by every row");
    out.line(&format!("s_add_u32 s55, s26, {}", TILE - 1));
    out.line("s_cmp_le_u32 s55, s24");
    out.line("s_cbranch_scc1 .Lseen");
    out.line(&format!("v_add_u32 v{tmp}, s26, v{keyidx}"));
    for index in 0..8 {
        out.line(&format!("v_add_u32 v{}, {index}, v{tmp}", tmp + 1));
        out.line(&format!("v_cmp_le_u32_e32 vcc_lo, v{}, v{qidx}", tmp + 1));
        out.line(&format!(
            "v_cndmask_b32_e32 v{0}, v{negbig}, v{0}, vcc_lo",
            s + index
        ));
    }
    out.label(".Lseen");
    out.comment("this lane's half of the tile's row maximum, over the running one");
    out.line(&format!("v_max3_f32 v{tmp}, v{s}, v{}, v{}", s + 1, s + 2));
    out.line(&format!(
        "v_max3_f32 v{tmp}, v{tmp}, v{}, v{}",
        s + 3,
        s + 4
    ));
    out.line(&format!(
        "v_max3_f32 v{tmp}, v{tmp}, v{}, v{}",
        s + 5,
        s + 6
    ));
    out.line(&format!("v_max_f32 v{tmp}, v{tmp}, v{}", s + 7));
    out.comment("the value operands load while the softmax runs: the key operands are read");
    for pair in 0..DIM_TILES / 2 {
        out.line(&format!(
            "ds_load_b128 v[{}:{}], v{lread} offset:{}",
            bank + 4 * pair,
            bank + 4 * pair + 3,
            KEY_BYTES + PAIR_SLOT * pair
        ));
    }
    out.comment("**The maximum moves only past eight binades**, so a weight stays below 2^8; no");
    out.comment(
        "half of the wave past them is no row past them, and the first tile always moves it",
    );
    out.line(&format!("v_cmp_lt_f32_e32 vcc_lo, {growth}, v{tmp}"));
    out.line("s_cmp_eq_u32 s27, 0");
    out.line("s_cselect_b32 vcc_lo, exec_lo, vcc_lo");
    out.line("s_cbranch_vccz .Lkept");
    out.line(&format!("v_permlanex16_b32 v{}, v{tmp}, s28, s29", tmp + 1));
    out.line(&format!("v_max_f32 v{tmp}, v{tmp}, v{}", tmp + 1));
    out.line(&format!("v_cmp_lt_f32_e32 vcc_lo, {growth}, v{tmp}"));
    out.line("s_cselect_b32 vcc_lo, exec_lo, vcc_lo");
    out.comment("how far each row's maximum moves: its tile maximum or nothing");
    out.line(&format!(
        "v_cndmask_b32_e64 v{}, 0, v{tmp}, vcc_lo",
        tmp + 2
    ));
    out.line(&format!("v_add_f32 v{maxv}, v{maxv}, v{}", tmp + 2));
    out.line(&format!("v_sub_f32 v{negm}, 0, v{maxv}"));
    out.comment("the factor, held finite where the first tile scales nothing but zeros");
    out.line(&format!("v_sub_f32 v{}, 0, v{}", tmp + 3, tmp + 2));
    out.line(&format!("v_min_f32 v{0}, 0x42800000, v{0}", tmp + 3));
    out.line(&format!("v_exp_f32 v{0}, v{0}", tmp + 3));
    out.line(&format!("v_mul_f32 v{den}, v{den}, v{}", tmp + 3));
    for index in 0..8 {
        out.line(&format!("v_sub_f32 v{0}, v{0}, v{1}", s + index, tmp + 2));
    }
    for index in 0..8 * DIM_TILES {
        out.line(&format!("v_mul_f32 v{0}, v{0}, v{1}", o + index, tmp + 3));
    }
    out.label(".Lkept");
    for index in 0..8 {
        out.line(&format!("v_exp_f32 v{0}, v{0}", s + index));
    }
    out.comment("this lane's half of the denominator; the halves meet once, after the walk");
    for index in 0..8 {
        out.line(&format!("v_add_f32 v{den}, v{den}, v{}", s + index));
    }
    out.comment("each weight times its value's scale over 2^G, narrowed where it sits: keys 8h..");
    out.comment("of the lane's query, in order");
    for (mask, first) in [("0xffff", VALUE_SCALES), ("0xffff0000", VALUE_SCALES + 8)] {
        out.line(&format!("s_mov_b32 exec_lo, {mask}"));
        for index in 0..8 {
            out.line(&format!(
                "v_mul_f32_e64 v{0}, v{0}, s{1}",
                s + index,
                first + index
            ));
        }
    }
    out.line("s_mov_b32 exec_lo, -1");
    for pair in 0..2 {
        out.line(&format!(
            "v_cvt_pk_fp8_f32 v{}, v{}, v{}",
            s + pair,
            s + 4 * pair,
            s + 4 * pair + 1
        ));
        out.line(&format!(
            "v_cvt_pk_fp8_f32 v{}, v{}, v{} op_sel:[0,0,1]",
            s + pair,
            s + 4 * pair + 2,
            s + 4 * pair + 3
        ));
    }
    for dimension in 0..DIM_TILES {
        if dimension % 2 == 0 {
            out.line(&format!(
                "s_wait_dscnt {:#x}",
                DIM_TILES / 2 - 1 - dimension / 2
            ));
        }
        out.line(&format!(
            "v_wmma_f32_16x16x16_fp8_fp8 v[{0}:{1}], v[{2}:{3}], v[{s}:{4}], v[{0}:{1}]",
            o + 8 * dimension,
            o + 8 * dimension + 7,
            bank + 2 * dimension,
            bank + 2 * dimension + 1,
            s + 1
        ));
    }
    out.line(&format!("s_xor_b32 s50, s50, {TILE_BYTES}"));
    out.line(&format!("s_add_u32 s26, s26, {TILE}"));
    out.line("s_add_u32 s27, s27, 1");
    out.line("s_cmp_lt_u32 s27, s25");
    out.line("s_cbranch_scc1 .Lkeytile");
    out.comment("the output transposed back by the address rather than by a shuffle, times 2^G");
    out.line(&format!("v_permlanex16_b32 v{tmp}, v{den}, s28, s29"));
    out.line(&format!("v_add_f32 v{den}, v{den}, v{tmp}"));
    out.line(&format!("v_rcp_f32 v{tmp}, v{den}"));
    out.line(&format!("v_mul_f32 v{tmp}, s{GINVERSE}, v{tmp}"));
    for index in 0..8 * DIM_TILES {
        out.line(&format!("v_mul_f32 v{0}, v{0}, v{tmp}", o + index));
    }
    out.comment("a row past the last token of the chunk is computed and not stored");
    out.line(&format!("v_add_u32 v{tmp}, s21, v2"));
    out.line(&format!("v_cmp_gt_u32_e32 vcc_lo, s16, v{tmp}"));
    out.line("s_and_saveexec_b32 s33, vcc_lo");
    out.line("s_cbranch_execz .Ldone");
    out.line(&format!("v_mul_u32_u24 v{lds}, {query_stride}, v{tmp}"));
    out.line(&format!("v_add_u32 v{lds}, s23, v{lds}"));
    out.line(&format!("v_lshlrev_b32 v{tmp}, 3, v3"));
    out.line(&format!("v_add_u32 v{lds}, v{tmp}, v{lds}"));
    out.line(&format!("v_lshlrev_b32 v{lds}, 2, v{lds}"));
    for dimension in 0..DIM_TILES {
        out.line(&format!(
            "global_store_dwordx4 v{lds}, v[{}:{}], s[4:5] offset:{}",
            o + 8 * dimension,
            o + 8 * dimension + 3,
            64 * dimension
        ));
        out.line(&format!(
            "global_store_dwordx4 v{lds}, v[{}:{}], s[4:5] offset:{}",
            o + 8 * dimension + 4,
            o + 8 * dimension + 7,
            64 * dimension + 16
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Ldone");
    out.line("s_mov_b32 exec_lo, s33");
    out.line("s_endpgm");
    out.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The query's depth order is the staged keys'**: logical tile `2j + e`, half `h`, element
    /// `k` is dimension `32j + 16h + 8e + k`, and every dimension is read exactly once a lane pair.
    #[test]
    fn the_query_is_read_in_the_staged_keys_depth_order() {
        let mut seen = vec![0u32; HEAD_DIM];
        for tile in 0..DIM_TILES {
            for lane_half in 0..2 {
                for half in 0..2 {
                    // the lane's base is 16h elements; the offset is in bytes past it
                    let first = 16 * lane_half + query_offset(tile, half) / 4;
                    for k in 0..4 {
                        let dimension = first + k;
                        let (j, e) = (tile / 2, tile % 2);
                        assert_eq!(dimension, 32 * j + 16 * lane_half + 8 * e + 4 * half + k);
                        seen[dimension] += 1;
                    }
                }
            }
        }
        assert!(seen.iter().all(|&count| count == 1));
    }

    /// The twelve waves stage the sixteen operand pairs once each, and the group segment holds two
    /// tiles; the scales' registers stay below every other scalar the program names past them.
    #[test]
    fn every_pair_of_a_tile_is_one_wave_s() {
        assert_eq!(JOBS, 2);
        let mut jobs: Vec<usize> = (0..WAVES)
            .flat_map(|wave| (0..JOBS).map(move |j| wave + WAVES * j))
            .filter(|&job| job < PAIRS)
            .collect();
        jobs.sort_unstable();
        assert_eq!(jobs, (0..PAIRS).collect::<Vec<_>>());
        assert_eq!(2 * TILE_BYTES, 16_384);
        assert_eq!(VALUE_SCALES + TILE, 104);
        for text in [write(), write_pair()] {
            let highest = text
                .split(|c: char| !c.is_ascii_alphanumeric())
                .filter_map(|word| word.strip_prefix('v')?.parse::<usize>().ok())
                .max()
                .expect("vector registers");
            assert!(highest < REGISTERS, "v{highest}");
            assert!(text.contains(&format!("s_xor_b32 s50, s50, {TILE_BYTES}")));
            assert!(!text.contains("s105") && !text.contains("s104"));
        }
    }
}
