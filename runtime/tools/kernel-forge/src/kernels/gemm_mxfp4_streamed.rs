// =============================================================================
// File: gemm_mxfp4_streamed.rs
// Description: The MXFP4 products of a verify pass or decode batch of 17 to 64 rows that stream each weight tile once for every token of the pass: a wave holds sixteen rows by two or four sixteen-token accumulators, unpacks each group of sixteen contraction values once and feeds it to every token tile, and keeps its weights a step and its activations three groups ahead of what it computes; with the gated activation and its quantization as the epilogue for the feed-forward's gate and up projections.
// Example: kernel-forge gemm-mxfp4-t64 backends/amd/asm/mxfp4_gemm_f16_t64_gfx1201_v1.s
// =============================================================================

//! **Why a pass of 17 to 64 rows needs its own product** (TF-P02-131). The pipelined
//! sixteen-token tile (`gemm_mxfp4::write_tile_pipelined`) streams a plane at 480-490 GB/s for a
//! pass of up to sixteen rows, but a wider pass runs it over two or four token tiles, and each tile
//! unpacks the same weights again: its cost is the unpack's, linear in the tiles (TF-P02-127: a
//! 64-row pass 40.1 -> 42.2 ms on it). The two sixty-four-token products it replaced did unpack
//! once, but neither kept a load in flight while it computed — the wide tile had a wave and a
//! quarter a SIMD on a 5,120-row plane, the shared-unpack tile waited for every exchange's loads —
//! and both streamed at 200-280 GB/s.
//!
//! Here a wave is the pipelined tile's wave with **one accumulator a token tile**: its sixteen rows
//! by the pass's 32 or 64 tokens. Every group of sixteen contraction values is unpacked once, by the
//! same instructions the sixteen-token tile issues, and feeds one matrix instruction a token tile;
//! the unpack of the next group is issued between them. The weights of step `t + 1` are asked for
//! at the top of step `t` (two sets), the activations three groups ahead (a ring of four groups of
//! every tile), so a wave computes while a step of weights and three groups of activations are in
//! flight. Two waves a workgroup, thirty-two rows. Measured in isolation on one R9700 at 64 tokens
//! (examples/mxfp4-ops `--shards --pair`): the matrix instructions alone run at the card's rate and
//! the product is bound by them and the unpack, not by memory.
//!
//! **The arithmetic is the sixteen-token tile's**: the same operand bits for the weights (the same
//! unpack and scale), the same activation bits, each output its own accumulator, the sixteen groups
//! of every step in order into it, so every value is bit for bit what the 1-, 16-, wide and 256-
//! token products answer for the same row and token.
//!
//! **A cut sum** (`gemm_mxfp4::SPLIT_ARGUMENT`) keeps level zero in registers the loop leaves
//! alone, as the pipelined forms do, and every odd piece's pair sum `P(2k) + P(2k+1)` in rows of its
//! own — piece one in level one's rows, piece three in level two's, piece five in level zero's (the
//! output, or the cut rows) — stored as it ends and never loaded inside the loop, so no load in
//! flight is waited on. The last piece joins them at the end in the balanced tree's order:
//! `P(2^h - 2) + P(2^h - 1)` first, then for `h = 2` level one plus it, and for `h = 3`
//! `(level one + level two) + (level zero + it)`. These are the binary counter's additions of the
//! other forms with the same operands, so the same bits. An accumulating product of eight pieces
//! keeps piece five's pair sum in level zero's rows, so it needs cut rows of its own
//! (`CUT_ROWS_ARGUMENT`); the host's `product::cut` refuses it without them.
//!
//! **The gated form** (`write_t64_glu`) is the sixteen-token gated product's (`gemm_mxfp4::
//! write_tile_pipelined_glu`) at four token tiles: four waves, two of gate rows and two of up
//! rows of the same thirty-two features; every wave's accumulators meet in the group segment, and
//! wave `j` forms token tile `j`'s blocks by `mx_quantize::block_tail`, the instructions
//! `SiluHalfMx` runs, into the tile the down product reads.

use crate::asm::Source;

use super::gemm_mxfp4::{
    ACCUMULATE_ARGUMENT, CODES_OFFSET, CUT_END, CUT_HELD, CUT_LEVEL_ONE, CUT_LEVEL_ONE_ARGUMENT,
    CUT_LEVEL_TWO, CUT_PIECE, CUT_ROWS_ARGUMENT, GLU_T16_UP_ARGUMENT, KERNEL, MAGNITUDE_MASK,
    MIRROR_ARGUMENT, MIRROR_ROWS_ARGUMENT, MXFP4_STEP_BYTES, SIGN_MASK, SPLIT_ARGUMENT,
    TENSOR_SCALE_ARGUMENT, cut_advance, cut_setup, mirror_block, mirror_store, unpack_pairs,
};

/// Waves a workgroup of the streamed product holds: thirty-two rows.
pub const STREAMED_WAVES: usize = 2;
/// Waves a workgroup of the gated streamed product holds: two of gate rows, two of up rows.
pub const STREAMED_GLU_WAVES: usize = 4;
/// Features one workgroup of the gated streamed product answers: one block of the activation's
/// quantization, as the sixteen-token gated product.
pub const STREAMED_GLU_FEATURES: usize = 32;
/// Activation load sets in flight or being computed: the one computed and three ahead, one group
/// of sixteen contraction values of every token tile each.
const BUFFERS: usize = 4;
/// Weight load sets: the step computed and the next.
const SETS: usize = 2;
/// Loads one step of a lane's weights takes: the scales, then four quads of codes.
const W_LOADS: usize = 5;
/// Bytes one step of a sixteen-token activation tile occupies, as a shift: sixteen groups of 512.
const ACTIVATION_STEP_SHIFT: u32 = 13;
/// Bytes of the group segment a token tile of the gated form's accumulators takes: four waves of
/// thirty-two lanes of eight values.
const GLU_TILE_SEGMENT: usize = 4 * 32 * 32;

/// **The 33-to-64-token product** (TF-P02-131): thirty-two rows by sixty-four tokens a workgroup.
#[must_use]
pub fn write_t64() -> String {
    write_streamed(4, false)
}

/// **The 17-to-32-token product** (TF-P02-131): thirty-two rows by thirty-two tokens a workgroup.
/// Exact and faster alone, no faster in a 32-row verify pass than the sixteen-token tile twice, so
/// the host takes it only under a diagnostic.
#[must_use]
pub fn write_t32() -> String {
    write_streamed(2, false)
}

/// **The gated 33-to-64-token product** (TF-P02-131): thirty-two features by sixty-four tokens.
#[must_use]
pub fn write_t64_glu() -> String {
    write_streamed(4, true)
}

/// **Stores or loads a wave's accumulators at their places in the output**: token tile `tile`'s
/// eight registers from `first(tile)`, a lane's eight rows of its token. `tmp` to `tmp + 2` are
/// scratch.
fn rows_at(
    out: &mut Source,
    tiles: usize,
    first: &dyn Fn(usize) -> usize,
    load: bool,
    base: &str,
    registers: (usize, usize, usize),
) {
    let (tmp, tbase, rowb) = registers;
    out.line(&format!("v_lshlrev_b32 v{}, 3, v4", tmp + 2));
    out.line(&format!("v_add_u32 v{}, v{rowb}, v{}", tmp + 1, tmp + 2));
    for tile in 0..tiles {
        let register = first(tile);
        out.line(&format!("v_add_u32 v{tmp}, v{tbase}, v3"));
        if tile > 0 {
            out.line(&format!("v_add_u32 v{tmp}, {}, v{tmp}", 16 * tile));
        }
        out.line(&format!("v_mul_lo_u32 v{tmp}, s11, v{tmp}"));
        out.line(&format!("v_add_u32 v{tmp}, v{}, v{tmp}", tmp + 1));
        out.line(&format!("v_lshlrev_b32 v{tmp}, 2, v{tmp}"));
        for (half, offset) in [(0, ""), (4, " offset:16")] {
            if load {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{tmp}, {base}{offset}",
                    register + half,
                    register + half + 3
                ));
            } else {
                out.line(&format!(
                    "global_store_dwordx4 v{tmp}, v[{}:{}], {base}{offset}",
                    register + half,
                    register + half + 3
                ));
            }
        }
    }
}

/// `into += from` over every accumulator of the wave, the kept sum first as the other forms add.
fn add_rows(out: &mut Source, count: usize, into: usize, from: usize) {
    for index in 0..count {
        out.line(&format!(
            "v_add_f32 v{0}, v{1}, v{0}",
            into + index,
            from + index
        ));
    }
}

/// **The gated form's epilogue**: every wave's accumulators into the group segment, token tile `j`
/// at `j · GLU_TILE_SEGMENT` and the wave's thirty-two lanes of eight values in it as the
/// sixteen-token gated product lays its one tile out (`gemm_mxfp4::glu_epilogue`); then wave `j`
/// forms tile `j`'s blocks — lane `l` token `l mod 16`, half `l / 16` of the thirty-two features —
/// and stores them where `SiluHalfMx` stores them: `(column / 16) · 512 + 16 · token` from the start
/// of the down product's tile, the sixteen-token group the workgroup's token tile times `tiles`
/// plus `j`.
fn glu_epilogue(out: &mut Source, tiles: usize, accumulator: &dyn Fn(usize) -> usize) {
    out.comment("each wave's accumulators, a lane's eight rows of its token, into the segment");
    out.line("v_lshlrev_b32 v9, 5, v1");
    out.line("v_lshlrev_b32 v26, 10, v2");
    out.line("v_add_u32 v9, v26, v9");
    for tile in 0..tiles {
        let acc = accumulator(tile);
        out.line(&format!(
            "ds_store_b128 v9, v[{acc}:{}] offset:{}",
            acc + 3,
            GLU_TILE_SEGMENT * tile
        ));
        out.line(&format!(
            "ds_store_b128 v9, v[{}:{}] offset:{}",
            acc + 4,
            acc + 7,
            GLU_TILE_SEGMENT * tile + 16
        ));
    }
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.comment(&format!(
        "wave j forms token tile j's blocks; waves {tiles} and up are done"
    ));
    out.line("v_readfirstlane_b32 s46, v2");
    out.line(&format!("s_cmp_ge_u32 s46, {tiles}"));
    out.line("s_cbranch_scc1 .Lgluend");
    out.comment(
        "the tile's group of sixteen tokens in the down product's tile: its index times the",
    );
    out.comment("bytes of a group, features * 32");
    out.line(&format!("s_mul_i32 s47, s15, {tiles}"));
    out.line("s_add_u32 s47, s47, s46");
    out.line("s_mul_i32 s47, s47, s11");
    out.line("s_lshl_b32 s47, s47, 5");
    out.comment("this lane's sixteen gate rows and sixteen up rows of its token: rows 0-7 of its");
    out.comment("half's tile from the token's lane, rows 8-15 from the lane sixteen above");
    out.line(&format!("s_mul_i32 s48, s46, {GLU_TILE_SEGMENT}"));
    out.line("v_lshlrev_b32 v9, 10, v4");
    out.line("v_lshlrev_b32 v26, 5, v3");
    out.line("v_add_u32 v9, v26, v9");
    out.line("v_add_u32 v9, s48, v9");
    for (base, offset) in [(10, 0), (36, 2048)] {
        for (index, at) in [0, 16, 512, 528].into_iter().enumerate() {
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v9 offset:{}",
                base + 4 * index,
                base + 4 * index + 3,
                offset + at
            ));
        }
    }
    out.line("s_wait_dscnt 0x0");
    out.comment("SiluHalfMx's constants: minus log2 e, one, the sign mask, the identity lanes");
    out.line("s_mov_b32 s10, 0xbfb8aa3b");
    out.line("s_mov_b32 s11, 1.0");
    out.line("s_mov_b32 s21, 0x80000000");
    out.line("s_mov_b32 s40, 0x76543210");
    out.line("s_mov_b32 s41, 0xfedcba98");
    super::mx_quantize::block_tail(out, true);
    out.comment("the block's place in the tile: its half's first column over sixteen times 512,");
    out.comment("plus sixteen bytes a token");
    out.line("v_lshlrev_b32 v9, 4, v4");
    out.line("v_add_u32 v9, s17, v9");
    out.line("v_lshrrev_b32 v9, 4, v9");
    out.line("v_lshlrev_b32 v9, 9, v9");
    out.line("v_lshlrev_b32 v26, 4, v3");
    out.line("v_add_u32 v9, v26, v9");
    out.line("v_add_u32 v9, s47, v9");
    out.line("global_store_dwordx4 v9, v[28:31], s[4:5]");
    out.line("global_store_dwordx4 v9, v[32:35], s[4:5] offset:256");
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Lgluend");
    out.line("s_endpgm");
}

#[allow(clippy::too_many_lines)]
fn write_streamed(tiles: usize, glu: bool) -> String {
    let waves = if glu {
        STREAMED_GLU_WAVES
    } else {
        STREAMED_WAVES
    };
    let chunks = 16;
    let buffers = BUFFERS;
    let sets = SETS;
    assert!((sets * chunks).is_multiple_of(buffers));
    assert!(tiles.is_power_of_two() && (2..=4).contains(&tiles));
    let a_loads = tiles;
    let accumulators = 8 * tiles;
    // registers: the two operand banks, the step's eight half-precision scales, the unpack's
    // scratch, the accumulators, level zero of a cut sum, the weight sets, the activation ring
    let banks = [8, 12];
    let dsc = 16;
    let pair = 24;
    let acc = 32;
    let accumulator = |tile: usize| acc + 8 * tile;
    let saved = acc + accumulators;
    let weights = |set: usize| saved + accumulators + 18 * set;
    let a_base = weights(sets);
    let a_size = 4 * tiles;
    let activation = |buffer: usize, tile: usize| a_base + a_size * buffer + 4 * tile;
    let misc = a_base + a_size * buffers;
    let wh = misc;
    let wq = misc + 1;
    let xq = misc + 2;
    let rowb = misc + 3;
    let tbase = misc + 4;
    let tmp = misc + 5;
    let address_w = misc + 9;
    let address_c = misc + 10;
    let address_a = misc + 11;
    assert!(address_a < 256);
    // the epilogue's scratch: three sets of a wave's accumulators, past the loop's last use
    let slot = |index: usize| weights(0) + accumulators * index;
    assert!(slot(3) <= misc);
    // the gated epilogue's `block_tail` works in v9..v67, every one of them free by then
    assert!(!glu || saved >= 32);

    let rows_per_group = if glu {
        STREAMED_GLU_FEATURES
    } else {
        16 * waves
    };
    let tokens_per_group = 16 * tiles;
    let token_shift = tokens_per_group.trailing_zeros();
    let description = if glu {
        format!(
            "gfx1201 MXFP4 gate and up products of a verify pass or decode batch of up to {tokens_per_group} rows on half-precision WMMA, each weight tile streamed once for every token, with the gated activation and its dynamic MXFP4 quantization as the epilogue: thirty-two features a workgroup, two waves of gate rows and two of up rows, every accumulator met in the group segment and each token tile's blocks formed by SiluHalfMx's instructions."
        )
    } else {
        format!(
            "gfx1201 MXFP4 matrix product of a verify pass or decode batch of up to {tokens_per_group} rows on half-precision WMMA that streams each weight tile once for all of them: a wave holds sixteen rows by one accumulator a sixteen-token tile, each group of sixteen contraction values is unpacked once and feeds every token tile, and the weights are asked for a step and the activations three groups ahead of the group computed. The E2M1 code is placed bit for bit into a half-precision number, where it reads as its own value times 2^-14; the E8M0 block scale becomes 2^(e-127) by one shift, is multiplied by 2^14 and applied by one packed multiply, so every output's sum is the sixteen-token tile's bits."
        )
    };
    let mut out = Source::new(
        &format!(
            "{KERNEL}_t{tokens_per_group}{}_gfx1201_v1.s",
            if glu { "_glu" } else { "" }
        ),
        &description,
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line(&format!(
        "s_load_dword s24, s[0:1], {TENSOR_SCALE_ARGUMENT:#x}"
    ));
    out.line("s_load_dword s25, s[0:1], 0x78");
    if glu {
        out.comment("the up projection's weights (GLU_T16_UP_ARGUMENT)");
        out.line(&format!(
            "s_load_dwordx2 s[44:45], s[0:1], {GLU_T16_UP_ARGUMENT:#x}"
        ));
    } else {
        out.line(&format!("s_load_dword s32, s[0:1], {SPLIT_ARGUMENT:#x}"));
        out.comment("the mirror and the tokens it takes (zero for none)");
        out.line(&format!(
            "s_load_dwordx2 s[34:35], s[0:1], {MIRROR_ARGUMENT:#x}"
        ));
        out.line(&format!(
            "s_load_dword s33, s[0:1], {MIRROR_ROWS_ARGUMENT:#x}"
        ));
        out.line(&format!(
            "s_load_dword s37, s[0:1], {ACCUMULATE_ARGUMENT:#x}"
        ));
        out.line(&format!(
            "s_load_dwordx2 s[38:39], s[0:1], {CUT_ROWS_ARGUMENT:#x}"
        ));
        out.line(&format!(
            "s_load_dwordx4 s[56:59], s[0:1], {CUT_LEVEL_ONE_ARGUMENT:#x}"
        ));
    }
    out.line("s_waitcnt lgkmcnt(0)");
    if !glu {
        cut_setup(&mut out);
        out.comment(
            "where level zero's pair sums are kept: the output, unless the host names rows",
        );
        out.line("s_cmp_eq_u64 s[38:39], 0");
        out.line("s_cselect_b64 s[38:39], s[4:5], s[38:39]");
    }
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    out.line("s_mov_b32 s14, ttmp9");
    out.line("s_and_b32 s15, s14, s13");
    out.line("s_lshr_b32 s16, s14, s12");
    out.line(&format!("s_mul_i32 s17, s16, {rows_per_group}"));
    out.line(&format!("s_lshl_b32 s19, s15, {token_shift}"));
    out.comment("A shift of zero is row-major and anything else is a group stride with an offset");
    out.comment("inside it, exactly as for the other resident products.");
    out.line(&format!("s_mul_i32 s18, s10, {MXFP4_STEP_BYTES}"));
    out.line("s_lshl_b32 s18, s18, s25");
    out.line(&format!("s_lshl_b32 s26, {MXFP4_STEP_BYTES}, s25"));
    out.line("s_lshl_b32 s27, 1, s25");
    out.line("s_add_i32 s27, s27, -1");
    out.comment("the last step of a row, which every later one is clamped to");
    out.line("s_add_i32 s28, s10, -1");
    out.comment("the magnitude field and the sign bit of both halves of a register");
    out.line(&format!("s_mov_b32 s22, {MAGNITUDE_MASK:#010x}"));
    out.line(&format!("s_mov_b32 s23, {SIGN_MASK:#010x}"));
    out.comment("each token tile's activations: the lane-major tile at its own stride, one scalar");
    out.comment("base a tile, so a group's loads share one address register");
    out.line(&format!(
        "s_mul_i32 s20, s10, {}",
        1 << ACTIVATION_STEP_SHIFT
    ));
    for tile in 0..tiles {
        let base = 60 + 2 * tile;
        out.line("s_lshr_b32 s29, s19, 4");
        if tile > 0 {
            out.line(&format!("s_add_u32 s29, s29, {tile}"));
        }
        out.line("s_mul_i32 s29, s29, s20");
        out.line(&format!("s_add_u32 s{base}, s8, s29"));
        out.line(&format!("s_addc_u32 s{}, s9, 0", base + 1));
    }
    if glu {
        out.comment("waves two and three walk the up projection's rows, the same rows of it");
        out.line("v_readfirstlane_b32 s46, v2");
        out.line("s_cmp_ge_u32 s46, 2");
        out.line("s_cselect_b64 s[6:7], s[44:45], s[6:7]");
        out.line(&format!("v_and_b32 v{tmp}, 1, v2"));
    } else {
        out.line(&format!("v_and_b32 v{tmp}, {}, v2", waves - 1));
    }
    out.line(&format!("v_mul_u32_u24 v{rowb}, 16, v{tmp}"));
    out.line(&format!("v_add_u32 v{rowb}, s17, v{rowb}"));
    out.line(&format!("v_mov_b32 v{tbase}, s19"));
    out.comment(
        "this lane's row's step zero, and its half of every group's codes after the scales",
    );
    out.line(&format!("v_lshlrev_b32 v{}, 6, v4", tmp + 1));
    out.line(&format!("v_add_u32 v{tmp}, v{rowb}, v3"));
    out.line(&format!("v_lshrrev_b32 v{}, s25, v{tmp}", tmp + 2));
    out.line(&format!("v_mul_lo_u32 v{wh}, s18, v{}", tmp + 2));
    out.line(&format!("v_and_b32 v{}, s27, v{tmp}", tmp + 2));
    out.line(&format!(
        "v_mul_u32_u24 v{0}, {MXFP4_STEP_BYTES}, v{0}",
        tmp + 2
    ));
    out.line(&format!("v_add_u32 v{wh}, v{}, v{wh}", tmp + 2));
    out.line(&format!("v_add_u32 v{wq}, v{}, v{wh}", tmp + 1));
    out.comment("sixteen bytes a lane in each 512-byte matrix step of a token tile");
    out.line(&format!("v_lshlrev_b32 v{xq}, 4, v1"));
    for index in 0..accumulators {
        out.line(&format!("v_mov_b32 v{}, 0", acc + index));
        if !glu {
            out.line(&format!("v_mov_b32 v{}, 0", saved + index));
        }
    }

    // the step in `s31`, clamped to the row, into weight set `set`
    let issue_weights = |out: &mut Source, set: usize| {
        out.line("s_min_u32 s29, s31, s28");
        out.line("s_mul_i32 s29, s29, s26");
        out.line(&format!("v_add_u32 v{address_w}, s29, v{wh}"));
        out.line(&format!("v_add_u32 v{address_c}, s29, v{wq}"));
        out.line(&format!(
            "global_load_dwordx2 v[{}:{}], v{address_w}, s[6:7]",
            weights(set),
            weights(set) + 1
        ));
        for quad in 0..4 {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{address_c}, s[6:7] offset:{}",
                weights(set) + 2 + 4 * quad,
                weights(set) + 5 + 4 * quad,
                CODES_OFFSET + 16 * quad
            ));
        }
    };
    // group `group` of the step in `s30`, clamped to the row, into ring buffer `buffer`
    let issue_activations = |out: &mut Source, buffer: usize, group: usize| {
        out.line("s_min_u32 s30, s30, s28");
        out.line(&format!("s_lshl_b32 s30, s30, {ACTIVATION_STEP_SHIFT}"));
        out.line(&format!("v_add_u32 v{address_a}, s30, v{xq}"));
        let offset = 512 * (group % 8) + 4096 * (group / 8);
        for tile in 0..tiles {
            let register = activation(buffer, tile);
            out.line(&format!(
                "global_load_dwordx4 v[{register}:{}], v{address_a}, s[{}:{}] offset:{offset}",
                register + 3,
                60 + 2 * tile,
                61 + 2 * tile
            ));
        }
    };
    let unpack = |out: &mut Source, set: usize, group: usize| {
        let bank = banks[group % 2];
        unpack_pairs(out, weights(set) + 2 + group, bank, pair);
        for index in 0..4 {
            out.line(&format!(
                "v_pk_mul_f16 v{0}, v{0}, v{1} op_sel_hi:[1,0]",
                bank + index,
                dsc + group / 2
            ));
        }
    };
    // a piece of a cut sum ends at the top of step `s29`: an even piece is kept in registers, an
    // odd one joins it and their pair sum goes to its own rows
    let piece_end = |out: &mut Source, sub: usize| {
        out.line(&format!("s_cmp_eq_u32 s29, {CUT_END}"));
        out.line(&format!("s_cbranch_scc0 .Lbody{sub}"));
        out.line(&format!("s_bitcmp1_b32 {CUT_PIECE}, 0"));
        out.line(&format!("s_cbranch_scc1 .Lodd{sub}"));
        for index in 0..accumulators {
            out.line(&format!("v_mov_b32 v{}, v{}", saved + index, acc + index));
        }
        out.line(&format!("s_branch .Lkept{sub}"));
        out.label(&format!(".Lodd{sub}"));
        add_rows(out, accumulators, acc, saved);
        out.line(&format!("s_cmp_eq_u32 {CUT_PIECE}, 1"));
        out.line(&format!("s_cbranch_scc1 .Lone{sub}"));
        out.line(&format!("s_cmp_eq_u32 {CUT_PIECE}, 3"));
        out.line(&format!("s_cbranch_scc1 .Ltwo{sub}"));
        let registers = (tmp, tbase, rowb);
        rows_at(out, tiles, &accumulator, false, "s[38:39]", registers);
        out.line(&format!("s_branch .Lkept{sub}"));
        out.label(&format!(".Lone{sub}"));
        rows_at(out, tiles, &accumulator, false, CUT_LEVEL_ONE, registers);
        out.line(&format!("s_branch .Lkept{sub}"));
        out.label(&format!(".Ltwo{sub}"));
        rows_at(out, tiles, &accumulator, false, CUT_LEVEL_TWO, registers);
        out.label(&format!(".Lkept{sub}"));
        for index in 0..accumulators {
            out.line(&format!("v_mov_b32 v{}, 0", acc + index));
        }
        cut_advance(out);
        out.label(&format!(".Lbody{sub}"));
    };

    out.comment("the prologue: W(0), then the activations of the first groups the ring holds");
    out.line("s_mov_b32 s21, 0");
    for set in 0..sets - 1 {
        out.line(&format!("s_mov_b32 s31, {set}"));
        issue_weights(&mut out, set);
    }
    for index in 0..buffers - 1 {
        out.line(&format!("s_mov_b32 s30, {}", index / chunks));
        issue_activations(&mut out, index % buffers, index % chunks);
    }
    out.label(".Lsteps");
    for sub in 0..sets {
        for group in 0..chunks {
            let at = sub * chunks + group;
            let ahead = at + buffers - 1;
            out.comment(&format!(
                "step s21 + {sub}, group {group}: ask for the group {} ahead{}, then wait for this one",
                buffers - 1,
                if group == 0 { " and the next step's weights" } else { "" }
            ));
            out.line(&format!("s_add_u32 s30, s21, {}", ahead / chunks));
            issue_activations(&mut out, ahead % buffers, ahead % chunks);
            if group == 0 {
                out.line(&format!("s_add_u32 s31, s21, {}", sub + sets - 1));
                issue_weights(&mut out, (sub + sets - 1) % sets);
            }
            // the loads issued after this group's: the ring's other groups, and the next step's
            // weights while they were issued after it (the step's first `buffers` groups)
            let waiting = (buffers - 1) * a_loads + if group < buffers { W_LOADS } else { 0 };
            out.line(&format!("s_waitcnt vmcnt({waiting})"));
            out.comment("a step past the row's last is asked for (clamped) and not summed");
            out.line(&format!("s_add_u32 s29, s21, {sub}"));
            out.line("s_cmp_ge_u32 s29, s10");
            out.line(&format!("s_cbranch_scc1 .Lskip{sub}_{group}"));
            if group == 0 {
                if !glu {
                    piece_end(&mut out, sub);
                }
                out.comment(
                    "byte e of a scale is the single e << 23, then times 2^14, then half precision",
                );
                let set = weights(sub);
                for block in 0..8 {
                    out.line(&format!(
                        "v_bfe_u32 v{}, v{}, {}, 8",
                        dsc + block,
                        set + block / 4,
                        8 * (block % 4)
                    ));
                }
                for block in 0..8 {
                    out.line(&format!("v_lshlrev_b32 v{0}, 23, v{0}", dsc + block));
                }
                for block in 0..8 {
                    out.line(&format!("v_mul_f32 v{0}, s24, v{0}", dsc + block));
                }
                for block in 0..8 {
                    out.line(&format!("v_cvt_f16_f32 v{0}, v{0}", dsc + block));
                }
                unpack(&mut out, sub, 0);
            }
            let bank = banks[group % 2];
            for tile in 0..tiles {
                let target = accumulator(tile);
                let operand = activation(at % buffers, tile);
                out.line(&format!(
                    "v_wmma_f32_16x16x16_f16 v[{target}:{}], v[{bank}:{}], v[{operand}:{}], v[{target}:{}]",
                    target + 7,
                    bank + 3,
                    operand + 3,
                    target + 7
                ));
            }
            if group + 1 < 16 {
                unpack(&mut out, sub, group + 1);
            }
            out.label(&format!(".Lskip{sub}_{group}"));
        }
    }
    out.line(&format!("s_add_u32 s21, s21, {sets}"));
    out.line("s_cmp_lt_u32 s21, s10");
    out.line("s_cbranch_scc1 .Lsteps");
    out.comment("the loads still out past the last step are clamped re-reads; let them land");
    out.line("s_waitcnt vmcnt(0)");
    if glu {
        glu_epilogue(&mut out, tiles, &accumulator);
        return out.finish();
    }

    out.comment("a cut sum's last piece joins the pair sums kept, in the balanced tree's order");
    out.line("s_cmp_eq_u32 s32, 0");
    out.line("s_cbranch_scc1 .Lwhole");
    add_rows(&mut out, accumulators, acc, saved);
    out.line(&format!("s_cmp_lt_u32 {CUT_HELD}, 2"));
    out.line("s_cbranch_scc1 .Lwhole");
    out.comment("the pair sums were stored by this lane; they are loaded back once written");
    out.line("s_wait_storecnt 0x0");
    let registers = (tmp, tbase, rowb);
    let at_slot = |index: usize| move |tile: usize| slot(index) + 8 * tile;
    out.line(&format!("s_cmp_lt_u32 {CUT_HELD}, 3"));
    out.line("s_cbranch_scc0 .Leight");
    out.comment("four pieces: (P0 + P1) + (P2 + P3)");
    rows_at(&mut out, tiles, &at_slot(0), true, CUT_LEVEL_ONE, registers);
    out.line("s_waitcnt vmcnt(0)");
    add_rows(&mut out, accumulators, acc, slot(0));
    out.line("s_branch .Lwhole");
    out.label(".Leight");
    out.comment("eight pieces: ((P0 + P1) + (P2 + P3)) + ((P4 + P5) + (P6 + P7))");
    rows_at(&mut out, tiles, &at_slot(0), true, "s[38:39]", registers);
    rows_at(&mut out, tiles, &at_slot(1), true, CUT_LEVEL_ONE, registers);
    rows_at(&mut out, tiles, &at_slot(2), true, CUT_LEVEL_TWO, registers);
    out.line("s_waitcnt vmcnt(0)");
    add_rows(&mut out, accumulators, acc, slot(0));
    add_rows(&mut out, accumulators, slot(1), slot(2));
    add_rows(&mut out, accumulators, acc, slot(1));
    out.label(".Lwhole");

    out.comment("the residual the result is added to, when there is one (ACCUMULATE_ARGUMENT)");
    out.line("s_cmp_eq_u32 s37, 0");
    out.line("s_cbranch_scc1 .Lnoresidual");
    rows_at(&mut out, tiles, &at_slot(0), true, "s[4:5]", registers);
    out.line("s_waitcnt vmcnt(0)");
    add_rows(&mut out, accumulators, acc, slot(0));
    out.label(".Lnoresidual");
    out.comment("the result, token major");
    rows_at(&mut out, tiles, &accumulator, false, "s[4:5]", registers);
    out.comment("the same rows into the mirror, when there is one (MIRROR_ARGUMENT), the pass's");
    out.comment("real tokens only");
    mirror_block(&mut out, (weights(0), weights(0) + 1), |out, bf16| {
        out.line(&format!("v_lshlrev_b32 v{}, 3, v4", tmp + 2));
        out.line(&format!("v_add_u32 v{}, v{rowb}, v{}", tmp + 1, tmp + 2));
        for tile in 0..tiles {
            let source = accumulator(tile);
            out.line(&format!("v_add_u32 v{tmp}, v{tbase}, v3"));
            if tile > 0 {
                out.line(&format!("v_add_u32 v{tmp}, {}, v{tmp}", 16 * tile));
            }
            out.line(&format!("v_cmp_gt_u32 vcc_lo, s33, v{tmp}"));
            out.line("s_and_saveexec_b32 s36, vcc_lo");
            out.line(&format!("v_mul_lo_u32 v{tmp}, s11, v{tmp}"));
            out.line(&format!("v_add_u32 v{tmp}, v{}, v{tmp}", tmp + 1));
            out.line(&format!("v_lshlrev_b32 v{tmp}, 2, v{tmp}"));
            mirror_store(out, source, tmp, bf16);
            out.line("s_mov_b32 exec_lo, s36");
        }
    });
    out.label(".Lnomirror");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Every form fits the register file and its gated epilogue's scratch is free**: the streamed
    /// forms address at most `v255`, and the gated forms leave `block_tail`'s registers to it.
    /// **Mutation caught:** a ring or a weight set more, or the gated epilogue moved above `v67`.
    #[test]
    fn every_streamed_form_fits_the_register_file() {
        for text in [write_t32(), write_t64(), write_t64_glu()] {
            // `vN` and the last register of `v[N:M]`
            let highest = text
                .split(|c: char| c.is_whitespace() || c == ',')
                .filter_map(|word| {
                    let word = word.strip_prefix('v')?;
                    let last = word
                        .trim_start_matches('[')
                        .trim_end_matches(']')
                        .rsplit(':')
                        .next()?;
                    last.parse::<u32>().ok()
                })
                .max()
                .unwrap_or(0);
            assert!(highest < 256, "v{highest}");
        }
    }

    /// **The waits count exactly what the loop issued after the group they wait for**: at the top
    /// of a step the next step's weights (five loads) were issued after the ring's last group, so
    /// the first `BUFFERS` groups wait for three groups of activations and the weights, the rest for
    /// the activations alone. **Mutation caught:** a wait one load short or long.
    #[test]
    fn the_waits_count_the_loads_issued_after_the_group() {
        // the source writer spells `s_waitcnt vmcnt(n)` as gfx1201's `s_wait_loadcnt n`
        let waits = |text: &str| -> Vec<String> {
            text.lines()
                .filter_map(|line| line.trim().strip_prefix("s_wait_loadcnt "))
                .map(str::to_owned)
                .collect()
        };
        let wide = waits(&write_t64());
        assert!(wide.iter().any(|wait| wait == "0x11"));
        assert!(wide.iter().any(|wait| wait == "0xc"));
        let narrow = waits(&write_t32());
        assert!(narrow.iter().any(|wait| wait == "0xb"));
        assert!(narrow.iter().any(|wait| wait == "0x6"));
    }
}
