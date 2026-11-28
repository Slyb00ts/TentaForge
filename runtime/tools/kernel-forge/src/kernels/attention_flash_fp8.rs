// =============================================================================
// File: attention_flash_fp8.rs
// Description: The lossy W4A8 mode's prompt attention on the eight-bit matrix instruction (TF-P02-095 S18, default off), after the reference design's fp8 QK and PV legs: the query narrowed to E4M3 once with the score scale and log2(e) folded in, each staged key and value tile narrowed to E4M3 once for the six query heads that read it, both products on v_wmma_f32_16x16x16_fp8_fp8, the causal mask only on the diagonal tile and the running maximum moved only when a row's grows by more than eight binades.
// Example: kernel-forge attention-flash-fp8 backends/amd/asm/attention_flash_fp8_gfx1201_v1.s
// =============================================================================

//! **The shape is `attention_flash_wide`'s grouped one**: a workgroup is the six query heads of one
//! key head, one wave a head, over one tile of sixteen query tokens, walking the key history in
//! sixteen-key tiles staged once through the group segment. The arguments, the grid and the
//! half-precision cache are the same, so the W4A8 rewrite swaps the program and nothing else.
//!
//! **What changes, and why each is lossy.**
//!
//! - The query enters the first product as E4M3 codes of `q · 2^-4 · log2(e)` (the score scale of a
//!   head of 256 and the exponential's base change folded in, as the reference's `FOLDQ`), so the
//!   score is already a base-two exponent and the softmax needs no multiply.
//! - A key or value operand is narrowed from half precision to E4M3 when it is staged — once a tile
//!   for the six waves that read it — and enters the product as it lies in the group segment, half
//!   the bytes of the half-precision operand. No scale: a key or value beyond ±448 is clamped to
//!   ±448 rather than narrowed to NaN (which a masked key's zero weight would still spread over its
//!   row), and one below `2^-6` keeps fewer bits, which is the reference's own cache.
//! - A softmax weight is `2^(s - m)` with `m` a running maximum that moves only when a row's tile
//!   maximum passes it by more than eight binades, so a weight lies in `(0, 2^8]`, inside E4M3's
//!   448, and narrows to E4M3 for the second product; the denominator sums the weights before they
//!   narrow.

use super::BLOCK_POSITIONS;
use crate::asm::Source;

/// Query tokens and keys in one matrix tile.
const TILE: usize = 16;
const HEAD_DIM: usize = 256;
const DIM_TILES: usize = HEAD_DIM / TILE;
/// Query heads sharing one key head: the waves of one workgroup.
pub const GROUP: usize = 6;
/// Bytes one wave's E4M3 operand of two dimension tiles occupies in the group segment: sixteen a
/// lane.
const PAIR_SLOT: usize = 512;
/// Bytes of one staged tile's key operands; the value operands follow.
const KEY_BYTES: usize = PAIR_SLOT * DIM_TILES / 2;
/// Bytes of one staged tile, keys and values: the group segment holds two.
pub const TILE_BYTES: usize = 2 * KEY_BYTES;
/// Query tiles of sixteen one workgroup covers, one set of six waves each: the staged key and
/// value tile is shared by twelve waves, so a wave narrows half the operands it would alone.
pub const QUERY_TILES: usize = 2;
/// Waves of one workgroup.
pub const WAVES: usize = GROUP * QUERY_TILES;
/// Operands of one staged tile, key and value.
const OPERANDS: usize = 2 * DIM_TILES;
/// Operands one wave stages at most; the last of them only some waves have.
const JOBS: usize = OPERANDS.div_ceil(WAVES);
/// Scalar registers a job's operand index, its group-segment place and its memory offset sit in.
const fn job_registers(job: usize) -> (usize, usize, usize) {
    (61 + job, 56 + job, 66 + job)
}
/// Binades a row's maximum may grow before the running maximum follows it.
const GROWTH: f32 = 8.0;
/// E4M3's largest finite value: `v_cvt_pk_fp8_f32` answers NaN past it, so every query, key and
/// value element is clamped to `±E4M3_MAX` before it narrows (a weight lies below `2^8` by
/// construction).
const E4M3_MAX: f32 = 448.0;
/// Scalar registers holding `E4M3_MAX` and its negation, above every other scalar the program uses.
const E4M3_HIGH: usize = 70;
const E4M3_LOW: usize = 71;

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

#[allow(clippy::too_many_lines)]
fn emit(geometry: Geometry) -> String {
    let Geometry {
        query_stride,
        heads,
        kv_row,
    } = geometry;
    let kv_heads = heads / GROUP;
    let (file, who) = if heads == 24 {
        (
            "attention_flash_fp8_gfx1201_v1.s",
            "twenty-four heads over four key heads",
        )
    } else if heads == 12 {
        (
            "attention_flash_fp8_h12_gfx1201_v1.s",
            "one card's twelve heads over two key heads on a tensor-parallel pair",
        )
    } else {
        assert_eq!(heads, GROUP, "a share of one key head");
        (
            "attention_flash_fp8_h6_gfx1201_v1.s",
            "one card's six heads over one key head on a tensor-parallel group",
        )
    };
    let mut out = Source::new(
        file,
        &format!(
            "Project-owned gfx1201 lossy prompt attention (TF-P02-095 S18, W4A8 mode only): causal grouped-query attention over heads of 256, {who}, a half-precision block-tabled cache, both products on v_wmma_f32_16x16x16_fp8_fp8. The query is narrowed to E4M3 once with the score scale and log2(e) folded in, each sixteen-key tile is narrowed to E4M3 once in the group segment for the twelve waves of a key head's two tiles of queries, the causal mask runs on the diagonal tile only and the running maximum moves only when a row grows by more than eight binades, so the softmax weights narrow to E4M3 below 2^8."
        ),
    );
    let qf = 8;
    let o = qf + 2 * DIM_TILES;
    let s = o + 8 * DIM_TILES;
    let bank = s + 8;
    // the conversion's scratch and its codes live in the operand bank, which is idle while a tile
    // is staged; the next tile's half-precision operands land beside it while this one computes
    let cv = bank;
    let narrow = cv + 8;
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
    // minus the running maximum, which the first product starts from
    let negm = vbase + 1;
    assert!(negm <= 255, "the program fits the register file");
    let fold = format!(
        "{:#010x}",
        (std::f32::consts::LOG2_E / (HEAD_DIM as f32).sqrt()).to_bits()
    );
    let growth = format!("{:#010x}", GROWTH.to_bits());
    let tile_shift = TILE.ilog2();

    out.comment("s[4:5] out, s[6:7] query, s[8:9] key cache, s[10:11] value cache, s14 the");
    out.comment("chunk's first position, s18 the layer's first element, s16 tokens in the chunk,");
    out.comment("s[40:41] the seat's row of the block table");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s14, s[0:1], 0x30");
    out.line("s_load_dword s18, s[0:1], 0x34");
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
    out.line(&format!("s_mul_i32 s22, s31, {HEAD_DIM}"));
    out.line("s_add_u32 s22, s18, s22");
    out.line(&format!("s_mul_i32 s23, s20, {HEAD_DIM}"));
    out.comment("this lane's query, absolute, and the first key its row of the score tile holds");
    out.line(&format!("v_lshlrev_b32 v{keyidx}, 3, v3"));
    out.line(&format!("v_add_u32 v{qidx}, s21, v2"));
    out.line(&format!("v_add_u32 v{qidx}, s14, v{qidx}"));
    out.line(&format!("v_mov_b32 v{negbig}, 0xf149f2ca"));
    out.comment("E4M3's largest finite magnitude: every narrowed operand is clamped to it first,");
    out.comment("since the conversion answers NaN past it and a masked key's NaN value poisons");
    out.comment("its row (0 times NaN)");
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
    out.line(&format!("v_lshlrev_b32 v{}, 3, v3", tmp + 1));
    out.line(&format!("v_add_u32 v{tmp}, v{}, v{tmp}", tmp + 1));
    out.line(&format!("v_lshlrev_b32 v{tmp}, 2, v{tmp}"));
    out.comment("**The query, narrowed once**: eight single-precision elements a dimension tile,");
    out.comment("times the score scale and log2(e), into two registers of E4M3 codes");
    for quarter in 0..DIM_TILES / 4 {
        for slot in 0..4 {
            let dimension = 4 * quarter + slot;
            for half in 0..2 {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{tmp}, s[6:7] offset:{}",
                    bank + 8 * slot + 4 * half,
                    bank + 8 * slot + 4 * half + 3,
                    64 * dimension + 16 * half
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
    out.comment("key operand address, the lane's part: key c, dimensions 8h.. of a tile");
    out.line(&format!("v_mul_u32_u24 v{kbase}, {kv_row}, v2"));
    out.line(&format!("v_add_u32 v{kbase}, s22, v{kbase}"));
    out.line(&format!("v_lshlrev_b32 v{tmp}, 3, v3"));
    out.line(&format!("v_add_u32 v{kbase}, v{tmp}, v{kbase}"));
    out.line(&format!("v_lshlrev_b32 v{kbase}, 1, v{kbase}"));
    out.comment("transposed value operand: donor lane D covers position 8*(D/16) + D mod 8");
    out.comment("and dimension 8*((D/8) mod 2)");
    out.line(&format!("v_lshrrev_b32 v{tmp}, 4, v1"));
    out.line(&format!("v_lshlrev_b32 v{tmp}, 3, v{tmp}"));
    out.line(&format!("v_and_b32 v{}, 7, v1", tmp + 1));
    out.line(&format!("v_add_u32 v{tmp}, v{}, v{tmp}", tmp + 1));
    out.line(&format!("v_mul_u32_u24 v{vbase}, {kv_row}, v{tmp}"));
    out.line(&format!("v_add_u32 v{vbase}, s22, v{vbase}"));
    out.line(&format!("v_lshrrev_b32 v{tmp}, 3, v1"));
    out.line(&format!("v_and_b32 v{tmp}, 1, v{tmp}"));
    out.line(&format!("v_lshlrev_b32 v{tmp}, 3, v{tmp}"));
    out.line(&format!("v_add_u32 v{vbase}, v{tmp}, v{vbase}"));
    out.line(&format!("v_lshlrev_b32 v{vbase}, 1, v{vbase}"));
    out.comment("the first tile sets the running maximum whatever it starts at");
    out.line(&format!("v_mov_b32 v{maxv}, 0"));
    out.line(&format!("v_mov_b32 v{negm}, 0"));
    out.line(&format!("v_mov_b32 v{den}, 0"));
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
    out.line("s_min_u32 s25, s25, s55");
    out.line(&format!("s_lshr_b32 s25, s25, {tile_shift}"));
    out.line("s_add_u32 s25, s25, 1");
    out.line("s_mov_b32 s26, 0");
    out.line("s_mov_b32 s27, 0");
    out.comment("this lane's sixteen bytes of every staged pair of operands, and the buffer");
    out.line(&format!("v_lshlrev_b32 v{lds}, 4, v1"));
    out.line("s_mov_b32 s50, 0");
    out.comment("this wave's share of a tile: operands w, w + 12 and, below eight, w + 24 of the");
    out.comment("sixteen key and sixteen value operands; where each loads from and lands");
    for j in 0..JOBS {
        let (job, place, offset) = job_registers(j);
        let (job, place, offset) = (format!("s{job}"), format!("s{place}"), format!("s{offset}"));
        out.line(&format!("s_add_u32 {job}, s48, {}", WAVES * j));
        out.line(&format!("s_and_b32 s55, {job}, {}", DIM_TILES - 1));
        out.line(&format!("s_lshl_b32 {offset}, s55, 5"));
        out.line("s_lshr_b32 s54, s55, 1");
        out.line(&format!("s_lshl_b32 s54, s54, {}", PAIR_SLOT.ilog2()));
        out.line("s_and_b32 s55, s55, 1");
        out.line("s_lshl_b32 s55, s55, 3");
        out.line(&format!("s_add_u32 {place}, s54, s55"));
        out.line(&format!("s_cmp_ge_u32 {job}, {DIM_TILES}"));
        out.line(&format!("s_cselect_b32 s54, {KEY_BYTES}, 0"));
        out.line(&format!("s_add_u32 {place}, {place}, s54"));
    }
    // **The next tile's operands load while this one computes**: one block of the table, one
    // tile; the last tile loads itself again rather than run past the table.
    let issue = |out: &mut Source, tile: &str, name: &str| {
        out.line(&format!("s_lshl_b32 s42, {tile}, 2"));
        out.line("s_load_dword s43, s[40:41], s42");
        out.line("s_waitcnt lgkmcnt(0)");
        out.line(&format!(
            "s_lshl_b32 s43, s43, {}",
            BLOCK_POSITIONS.ilog2() + kv_row.ilog2() + 1
        ));
        out.line(&format!("v_add_u32 v{kaddr}, s43, v{kbase}"));
        out.line(&format!("v_add_u32 v{vaddr}, s43, v{vbase}"));
        for j in 0..JOBS {
            let (job, _, offset) = job_registers(j);
            let (job, offset) = (format!("s{job}"), format!("s{offset}"));
            if (j + 1) * WAVES > OPERANDS {
                out.line(&format!("s_cmp_lt_u32 {job}, {OPERANDS}"));
                out.line(&format!("s_cbranch_scc0 .Lissued{j}{name}"));
            }
            out.line(&format!("s_cmp_lt_u32 {job}, {DIM_TILES}"));
            out.line(&format!("s_cbranch_scc0 .Lvalue{j}{name}"));
            out.line(&format!("v_add_u32 v{tmp}, {offset}, v{kaddr}"));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{tmp}, s[8:9]",
                raw + 4 * j,
                raw + 4 * j + 3
            ));
            out.line(&format!("s_branch .Lissued{j}{name}"));
            out.label(&format!(".Lvalue{j}{name}"));
            out.line(&format!("v_add_u32 v{tmp}, {offset}, v{vaddr}"));
            out.line(&format!(
                "global_load_tr_b128 v[{}:{}], v{tmp}, s[10:11]",
                raw + 4 * j,
                raw + 4 * j + 3
            ));
            out.label(&format!(".Lissued{j}{name}"));
        }
    };
    out.comment("the first tile's operands");
    issue(&mut out, "s27", "first");
    out.label(".Lkeytile");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("**Narrowed once for the group**: eight halves an operand into two registers of");
    out.comment("E4M3 codes, element order kept, so the operand's layout is the wide one's");
    for operand in 0..JOBS {
        if (operand + 1) * WAVES > OPERANDS {
            out.line(&format!(
                "s_cmp_lt_u32 s{}, {OPERANDS}",
                job_registers(operand).0
            ));
            out.line("s_cbranch_scc0 .Lnarrowed");
        }
        let raw = raw + 4 * operand;
        for word in 0..4 {
            out.line(&format!(
                "v_cvt_f32_f16_e64 v{}, v{}",
                cv + 2 * word,
                raw + word
            ));
            out.line(&format!(
                "v_fma_mix_f32 v{}, v{}, 1.0, 0 op_sel:[1,0,0] op_sel_hi:[1,0,0]",
                cv + 2 * word + 1,
                raw + word
            ));
        }
        for index in 0..8 {
            out.line(&format!(
                "v_med3_num_f32 v{0}, v{0}, s{E4M3_LOW}, s{E4M3_HIGH}",
                cv + index
            ));
        }
        for word in 0..2 {
            let destination = narrow + 2 * operand + word;
            out.line(&format!(
                "v_cvt_pk_fp8_f32 v{destination}, v{}, v{}",
                cv + 4 * word,
                cv + 4 * word + 1
            ));
            out.line(&format!(
                "v_cvt_pk_fp8_f32 v{destination}, v{}, v{} op_sel:[0,0,1]",
                cv + 4 * word + 2,
                cv + 4 * word + 3
            ));
        }
        let place = format!("s{}", job_registers(operand).1);
        out.line(&format!("s_add_u32 s54, {place}, s50"));
        out.line(&format!("v_add_u32 v{tmp}, s54, v{lds}"));
        out.line(&format!(
            "ds_store_b64 v{tmp}, v[{}:{}]",
            narrow + 2 * operand,
            narrow + 2 * operand + 1
        ));
    }
    out.label(".Lnarrowed");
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
    out.comment(
        "**The product starts from minus the running maximum**, so the score it answers is",
    );
    out.comment("already the exponent of the weight");
    for index in 0..8 {
        out.line(&format!("v_mov_b32 v{}, v{negm}", s + index));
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
    out.comment("the weights narrow where they sit: keys 8h.. of the lane's query, in order");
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
    out.comment("the output transposed back by the address rather than by a shuffle");
    out.line(&format!("v_permlanex16_b32 v{tmp}, v{den}, s28, s29"));
    out.line(&format!("v_add_f32 v{den}, v{den}, v{tmp}"));
    out.line(&format!("v_rcp_f32 v{tmp}, v{den}"));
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
    use std::collections::{BTreeMap, BTreeSet};

    /// A scalar operand of the emitted walk: a register or an immediate.
    fn operand(registers: &BTreeMap<String, u32>, text: &str) -> u32 {
        let text = text.trim();
        if let Some(hex) = text.strip_prefix("0x") {
            return u32::from_str_radix(hex, 16).expect("hexadecimal immediate");
        }
        if text.starts_with('s') {
            return *registers
                .get(text)
                .unwrap_or_else(|| panic!("the walk reads {text} before it is written"));
        }
        text.parse().expect("decimal immediate")
    }

    /// Runs the emitted scalar lines from the chunk's last row to the walk's first tile and
    /// answers how many key tiles the workgroup walks (`s25`).
    fn walked_tiles(text: &str, chunk_start: u32, tokens: u32, workgroup_first: u32) -> u32 {
        let mut registers = BTreeMap::from([
            ("s14".to_string(), chunk_start),
            ("s16".to_string(), tokens),
            ("s47".to_string(), workgroup_first),
        ]);
        let mut running = false;
        for line in text.lines().map(str::trim) {
            if line.starts_with("s_sub_u32 s17, s16, 1") {
                running = true;
            }
            if !running {
                continue;
            }
            if line == "s_mov_b32 s26, 0" {
                return registers["s25"];
            }
            let Some((op, rest)) = line.split_once(' ') else {
                continue;
            };
            let parts: Vec<&str> = rest.split(',').map(str::trim).collect();
            let value = match op {
                "s_add_u32" => {
                    operand(&registers, parts[1]).wrapping_add(operand(&registers, parts[2]))
                }
                "s_sub_u32" => {
                    operand(&registers, parts[1]).wrapping_sub(operand(&registers, parts[2]))
                }
                "s_lshr_b32" => operand(&registers, parts[1]) >> operand(&registers, parts[2]),
                "s_min_u32" => operand(&registers, parts[1]).min(operand(&registers, parts[2])),
                "s_mov_b32" => operand(&registers, parts[1]),
                _ => continue,
            };
            registers.insert(parts[0].to_string(), value);
        }
        panic!("the walk's setup was not found");
    }

    /// **No tile past the chunk's last block is walked** (TF-P02-095 S18 review M1): the block
    /// table holds one slack entry past a seat's region, so a walk two blocks past the chunk
    /// reads an entry that may be unmapped or another seat's. Every tile up to the workgroup's last
    /// real query is still walked.
    #[test]
    fn the_walk_stops_at_the_chunk_s_last_block() {
        for text in [write(), write_pair()] {
            for chunk_start in [0, 1, 15, 16, 17, 31, 32, 1_000, 1_007, 1_008, 2_047, 2_048] {
                for tokens in [1_u32, 2, 5, 15, 16, 17, 31, 32, 33, 100, 2_048] {
                    let last = chunk_start + tokens - 1;
                    let span = (QUERY_TILES * TILE) as u32;
                    for workgroup in 0..tokens.div_ceil(span) {
                        let first = workgroup * span;
                        let tiles = walked_tiles(&text, chunk_start, tokens, first);
                        let needed = (chunk_start + first + span - 1).min(last) >> 4;
                        assert_eq!(
                            tiles - 1,
                            needed,
                            "start {chunk_start}, {tokens} tokens, workgroup {workgroup}"
                        );
                        assert!(tiles - 1 <= last >> 4);
                    }
                }
            }
        }
        // the reviewer's case: a continuation of five tokens after a cached thousand
        assert_eq!(walked_tiles(&write(), 1_000, 5, 0), 1_004 / 16 + 1);
    }

    /// Vector registers an emitted line writes: its first operand, a range in full.
    fn written(line: &str) -> Vec<u32> {
        let Some((_, rest)) = line.split_once(' ') else {
            return Vec::new();
        };
        let first = rest.split(',').next().unwrap_or("").trim();
        if let Some(range) = first.strip_prefix("v[") {
            let range = range.trim_end_matches(']');
            let (low, high) = range.split_once(':').expect("register range");
            let (low, high): (u32, u32) = (low.parse().unwrap(), high.parse().unwrap());
            return (low..=high).collect();
        }
        first
            .strip_prefix('v')
            .and_then(|number| number.parse().ok())
            .into_iter()
            .collect()
    }

    /// **Every query, key and value element is clamped to E4M3's range before it narrows**
    /// (TF-P02-095 S18 review M2): the conversion answers NaN past ±448, and a masked key's NaN
    /// value poisons its row through the zero weight that multiplies it. The softmax weights are
    /// below `2^8` by construction and are the one conversion left unclamped.
    #[test]
    fn every_operand_narrowed_to_e4m3_is_clamped_first() {
        let weights = {
            let s = 8 + 2 * DIM_TILES + 8 * DIM_TILES;
            s as u32..(s + 8) as u32
        };
        let clamp = format!(", s{E4M3_LOW}, s{E4M3_HIGH}");
        for text in [write(), write_pair()] {
            assert!(text.contains(&format!("s_mov_b32 s{E4M3_HIGH}, 0x43e00000")));
            assert!(text.contains(&format!("s_mov_b32 s{E4M3_LOW}, 0xc3e00000")));
            let mut clamped = BTreeSet::new();
            let mut conversions = 0;
            for line in text.lines().map(str::trim) {
                if line.starts_with("//") {
                    continue;
                }
                if line.starts_with("v_cvt_pk_fp8_f32") {
                    let sources: Vec<u32> = line
                        .split(',')
                        .skip(1)
                        .take(2)
                        .map(|source| {
                            let source = source.split_whitespace().next().unwrap();
                            source.trim_start_matches('v').parse().unwrap()
                        })
                        .collect();
                    let destination = written(line)[0];
                    if !weights.contains(&destination) {
                        for source in sources {
                            assert!(
                                clamped.contains(&source),
                                "v{source} narrows unclamped: {line}"
                            );
                        }
                        conversions += 1;
                    }
                    continue;
                }
                if line.starts_with("v_med3_num_f32") && line.ends_with(&clamp) {
                    clamped.insert(written(line)[0]);
                    continue;
                }
                for register in written(line) {
                    clamped.remove(&register);
                }
            }
            // four lines a dimension tile of the query and four an operand of a staged tile
            assert_eq!(conversions, 4 * DIM_TILES + 4 * JOBS);
        }
    }
}
