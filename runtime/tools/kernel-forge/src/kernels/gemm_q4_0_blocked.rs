//! **The `Q4_0` product's 128-token tile, blocked through local memory** (2026-12-16, the `F16` product's blocked tile
//! carried over, [`super::gemm_f16_blocked`]): a workgroup of eight waves answers 128 output rows by 128 tokens, each
//! wave 32 rows by 64 tokens. Each 64-value slice of the contraction (two of the file's 18-byte blocks a row) is staged
//! once into local memory, the weights' 128 rows at a 36-byte pitch beside the activation tile's eight 2 KiB token-tile
//! runs as they lie, and the next slice is loaded into registers while this one computes. A wave reads its two row
//! tiles' codes and scales and its four token tiles' activations from local memory, unpacks each block into the matrix
//! operand and runs sixteen WMMAs a block, where the 64-token tile read every block and every activation tile from
//! global memory in each of its four waves.
//!
//! **The same bits.** A lane reads the same code bytes and scale of the same block, unpacks them by the same
//! instructions (the nibble placed under the `0x6400` seed, the seed and the eight removed together, then the block's
//! scale, each in half precision) into the same operand registers' order, and reads the same sixteen activation bytes of
//! the lane-major tile; every accumulator still adds one WMMA a 16-value chunk of the contraction in ascending order from
//! zero, then the residual's one addition where the call names it. So every column is the 64-token tile's
//! (`q4_0_product_device_tests`).

use super::gemm_mxfp4::{mirror_block, mirror_store};
use crate::asm::Source;

/// Rows a workgroup answers, and tokens.
const BLOCK_ROWS: usize = 128;
const BLOCK_TOKENS: usize = 128;
/// Bytes a row's slice takes (two blocks), and its pitch in local memory: nine words, so the sixteen rows a fragment
/// read touches, and their halves eight bytes on, fall in different banks.
const SLICE_BYTES: usize = 36;
/// Bytes of the file's 256-value step a row (eight blocks).
const STEP_BYTES: usize = 8 * (2 + 16);
/// Where the staged activations start in local memory.
const ACTIVATION_AT: usize = BLOCK_ROWS * SLICE_BYTES;
/// A word no read takes: where the threads with no fifth weight word store theirs.
const SPARE_AT: usize = ACTIVATION_AT + 8 * 4 * 512;
/// **The local memory a workgroup takes** (the dispatch packet's group segment): the weights' rows, the activations'
/// eight token tiles of four 512-byte chunks, and the spare word.
pub const GROUP_SEGMENT: usize = SPARE_AT + 16;
/// `65536 / 9`, rounded up: `(d · 7282) >> 16` is `d / 9` for every staged word `d` below 1,280.
const NINTH: usize = 7282;

pub fn write() -> String {
    // registers
    let acc = 8; // 2 row tiles x 4 token tiles x 8
    let act = acc + 64; // 4 token tiles x 4 chunks x 4
    let ops = act + 64; // 2 blocks x 2 row tiles x 2 halves x 4
    let codes = ops + 32; // 2 row tiles x 5 words
    let scales = codes + 10; // 2 row tiles x 2 words
    let pw = scales + 4; // the next slice's five weight words
    let pa = pw + 5; // and its four activation chunks
    let wv = pa + 16; // 5 weight word addresses
    let wl = wv + 5; // 5 local weight stores
    let av = wl + 5; // 4 activation addresses
    let al = av + 4; // 4 local activation stores
    let rb = al + 4; // a wave's row base in local memory
    let wfc = rb + 1; // and its half's code base
    let afa = wfc + 1; // its activation fragment base
    let seed = afa + 1; // 0x6400 in both halves
    let less = seed + 1; // -1032 in both halves
    let t = less + 1; // temporaries, eight
    let acc_of = |i: usize, j: usize| acc + 8 * (4 * i + j);
    let act_of = |j: usize, c: usize| act + 16 * j + 4 * c;
    let op_of = |block: usize, i: usize, half: usize| ops + 16 * block + 8 * i + 4 * half;
    let codes_of = |i: usize| codes + 5 * i;
    let scale_of = |i: usize| scales + 2 * i;
    assert!(t + 8 <= 256, "the registers");

    let mut out = Source::new(
        "q4_0_gemm_f16_t128_gfx1201_v1.s",
        "gfx1201 Q4_0 matrix product at a 128-token tile, its operands staged through local memory: 128 rows by 128 tokens a workgroup, each wave 32 rows by 64 tokens, every block unpacked and every column's WMMA chain the 64-token tile's.",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line("s_load_dword s25, s[0:1], 0x78");
    out.comment("s44: add the product to what the output already holds (the residual it feeds)");
    out.line("s_load_dword s44, s[0:1], 0x30");
    out.comment("s[34:35] the mirror (zero none), s33 its tokens and the BF16 exchange's bit");
    out.line("s_load_dwordx2 s[34:35], s[0:1], 0x70");
    out.line("s_load_dword s33, s[0:1], 0x6c");
    out.line("s_wait_kmcnt 0x0");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    out.comment("s15 the token block, s16 the row block, s17 its first row, s19 its first token");
    out.line("s_mov_b32 s14, ttmp9");
    out.line("s_and_b32 s15, s14, s13");
    out.line("s_lshr_b32 s16, s14, s12");
    out.line(&format!("s_mul_i32 s17, s16, {BLOCK_ROWS}"));
    out.line(&format!(
        "s_lshl_b32 s19, s15, {}",
        BLOCK_TOKENS.trailing_zeros()
    ));
    out.comment("a row's place: a shift of zero is row-major, anything else a group stride with an offset inside it");
    out.line(&format!("s_mul_i32 s18, s10, {STEP_BYTES}"));
    out.line("s_lshl_b32 s18, s18, s25");
    out.line(&format!("s_lshl_b32 s26, {STEP_BYTES}, s25"));
    out.line("s_lshl_b32 s27, 1, s25");
    out.line("s_add_i32 s27, s27, -1");
    out.comment("s20 a 16-token tile's activation bytes; s28 the slices of 64 values");
    out.line(&format!("s_mul_i32 s20, s10, {}", 16 * 512));
    out.line("s_lshl_b32 s28, s10, 2");
    out.line("s_mov_b32 s22, 0x000f000f");
    out.line(&format!("v_mov_b32 v{seed}, 0x64006400"));
    out.comment("the seed and the eight the codes are stored above, removed together: -1032");
    out.line(&format!("v_mov_b32 v{less}, 0xe408e408"));
    out.comment("the five weight words this thread stages: word d = t + 256 k of the slice's 128 rows of nine (the fifth only below 128)");
    for k in 0..5 {
        let (d, row, word, high) = (t, t + 1, t + 2, t + 3);
        out.line(&format!("v_add_u32 v{d}, {}, v0", 256 * k));
        out.line(&format!("v_mul_u32_u24 v{row}, {NINTH}, v{d}"));
        out.line(&format!("v_lshrrev_b32 v{row}, 16, v{row}"));
        out.line(&format!("v_mul_u32_u24 v{word}, 9, v{row}"));
        out.line(&format!("v_sub_nc_u32 v{word}, v{d}, v{word}"));
        out.line(&format!("v_lshlrev_b32 v{word}, 2, v{word}"));
        out.line(&format!("v_mul_u32_u24 v{}, {SLICE_BYTES}, v{row}", wl + k));
        out.line(&format!("v_add_u32 v{0}, v{word}, v{0}", wl + k));
        out.line(&format!("v_add_u32 v{row}, s17, v{row}"));
        out.line(&format!("v_lshrrev_b32 v{high}, s25, v{row}"));
        out.line(&format!("v_mul_lo_u32 v{}, s18, v{high}", wv + k));
        out.line(&format!("v_and_b32 v{row}, s27, v{row}"));
        out.line(&format!("v_mul_u32_u24 v{row}, {STEP_BYTES}, v{row}"));
        out.line(&format!("v_add_u32 v{0}, v{row}, v{0}", wv + k));
        out.line(&format!("v_add_u32 v{0}, v{word}, v{0}", wv + k));
    }
    out.comment(
        "a thread past the 1,152 words loads the first word again and stores it to the spare word",
    );
    out.line("v_cmp_gt_u32 vcc_lo, 128, v0");
    out.line(&format!(
        "v_cndmask_b32 v{0}, v{1}, v{0}, vcc_lo",
        wv + 4,
        wv
    ));
    out.line(&format!("v_mov_b32 v{t}, {SPARE_AT}"));
    out.line(&format!("v_cndmask_b32 v{0}, v{t}, v{0}, vcc_lo", wl + 4));
    out.comment("the four activation chunks: token tile t/128 + 2i of the block, sixteen bytes (t%128) of its run");
    out.line(&format!("v_and_b32 v{t}, 127, v0"));
    out.line(&format!("v_lshlrev_b32 v{t}, 4, v{t}"));
    out.line(&format!("v_lshrrev_b32 v{}, 7, v0", t + 1));
    out.line("s_lshl_b32 s29, s15, 3");
    for i in 0..4 {
        out.line(&format!("v_add_u32 v{}, {}, v{}", t + 2, 2 * i, t + 1));
        out.line(&format!("v_lshlrev_b32 v{}, 11, v{}", al + i, t + 2));
        out.line(&format!("v_add_u32 v{0}, v{t}, v{0}", al + i));
        out.line(&format!("v_add_u32 v{0}, {ACTIVATION_AT}, v{0}", al + i));
        out.line(&format!("v_add_u32 v{0}, s29, v{0}", t + 2));
        out.line(&format!("v_mul_lo_u32 v{}, s20, v{}", av + i, t + 2));
        out.line(&format!("v_add_u32 v{0}, v{t}, v{0}", av + i));
    }
    out.comment("a wave's fragments: row 32 (w % 4) + lane % 16 of the slice, its half's codes eight bytes on; tokens 64 (w / 4)");
    out.line(&format!("v_and_b32 v{t}, 3, v2"));
    out.line(&format!("v_lshlrev_b32 v{t}, 5, v{t}"));
    out.line(&format!("v_add_u32 v{t}, v3, v{t}"));
    out.line(&format!("v_mul_u32_u24 v{rb}, {SLICE_BYTES}, v{t}"));
    out.line(&format!("v_lshlrev_b32 v{}, 3, v4", t + 1));
    out.line(&format!("v_add_u32 v{wfc}, v{}, v{rb}", t + 1));
    out.line(&format!("v_lshrrev_b32 v{t}, 2, v2"));
    out.line(&format!("v_lshlrev_b32 v{afa}, 13, v{t}"));
    out.line(&format!("v_lshlrev_b32 v{}, 4, v1", t + 1));
    out.line(&format!("v_add_u32 v{afa}, v{}, v{afa}", t + 1));
    out.line(&format!("v_add_u32 v{afa}, {ACTIVATION_AT}, v{afa}"));
    for index in 0..64 {
        out.line(&format!("v_mov_b32 v{}, 0", acc + index));
    }
    let load_slice = |out: &mut Source| {
        for k in 0..5 {
            out.line(&format!(
                "global_load_dword v{}, v{}, s[40:41]",
                pw + k,
                wv + k
            ));
        }
        for i in 0..4 {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{}, s[42:43]",
                pa + 4 * i,
                pa + 4 * i + 3,
                av + i
            ));
        }
    };
    // slice s21's bases: the weights' step (s21 / 4) at s26 a step and 36 bytes a quarter; the activations' 2 KiB a slice
    let bases = |out: &mut Source| {
        out.line("s_lshr_b32 s24, s21, 2");
        out.line("s_mul_i32 s24, s24, s26");
        out.line("s_and_b32 s29, s21, 3");
        out.line(&format!("s_mul_i32 s29, s29, {SLICE_BYTES}"));
        out.line("s_add_u32 s24, s24, s29");
        out.line("s_add_u32 s40, s6, s24");
        out.line("s_addc_u32 s41, s7, 0");
        out.line("s_lshl_b32 s24, s21, 11");
        out.line("s_add_u32 s42, s8, s24");
        out.line("s_addc_u32 s43, s9, 0");
    };
    out.comment("the first slice's words and chunks into registers");
    out.line("s_mov_b32 s21, 0");
    bases(&mut out);
    load_slice(&mut out);
    out.label(".Lslice");
    out.comment("every wave has read the slice before: its words and chunks go into local memory");
    out.line("s_wait_loadcnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    for k in 0..5 {
        out.line(&format!("ds_store_b32 v{}, v{}", wl + k, pw + k));
    }
    for i in 0..4 {
        out.line(&format!(
            "ds_store_b128 v{}, v[{}:{}]",
            al + i,
            pa + 4 * i,
            pa + 4 * i + 3
        ));
    }
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.comment("the next slice's words and chunks load while this one computes");
    out.line("s_add_u32 s21, s21, 1");
    out.line("s_cmp_lt_u32 s21, s28");
    out.line("s_cbranch_scc0 .Lstaged");
    bases(&mut out);
    load_slice(&mut out);
    out.label(".Lstaged");
    out.comment("each row tile's words: the even block's codes (0, 1, 2 from the half's base, two bytes past a word), the odd block's (5, 6), and the two scales (0, 4 from the row's)");
    for i in 0..2 {
        let (c, s, at) = (codes_of(i), scale_of(i), 9 * 16 * i);
        out.line(&format!(
            "ds_load_2addr_b32 v[{c}:{}], v{wfc} offset0:{at} offset1:{}",
            c + 1,
            at + 1
        ));
        out.line(&format!(
            "ds_load_2addr_b32 v[{}:{}], v{wfc} offset0:{} offset1:{}",
            c + 2,
            c + 3,
            at + 2,
            at + 5
        ));
        out.line(&format!(
            "ds_load_b32 v{}, v{wfc} offset:{}",
            c + 4,
            4 * (at + 6)
        ));
        out.line(&format!(
            "ds_load_2addr_b32 v[{s}:{}], v{rb} offset0:{at} offset1:{}",
            s + 1,
            at + 4
        ));
    }
    for j in 0..4 {
        for c in 0..4 {
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v{afa} offset:{}",
                act_of(j, c),
                act_of(j, c) + 3,
                2048 * j + 512 * c
            ));
        }
    }
    out.line("s_wait_dscnt 0x0");
    for block in 0..2 {
        for i in 0..2 {
            let c = codes_of(i);
            let (low, high) = if block == 0 {
                out.line(&format!("v_alignbyte_b32 v{c}, v{}, v{c}, 2", c + 1));
                out.line(&format!(
                    "v_alignbyte_b32 v{}, v{}, v{}, 2",
                    c + 1,
                    c + 2,
                    c + 1
                ));
                (c, c + 1)
            } else {
                (c + 3, c + 4)
            };
            let (lo, hi) = (op_of(block, i, 0), op_of(block, i, 1));
            out.comment("A nibble placed in the mantissa field of a half-precision number with exponent seed 0x6400 reads back as 1024 + q, exactly; one register holds contraction values zero and two, as the activation tile is stored");
            out.line(&format!("v_lshrrev_b32 v{t}, 4, v{low}"));
            out.line(&format!("v_lshrrev_b32 v{}, 4, v{high}", t + 1));
            out.line(&format!("v_and_or_b32 v{lo}, v{low}, s22, v{seed}"));
            out.line(&format!("v_and_or_b32 v{}, v{high}, s22, v{seed}", lo + 2));
            out.line(&format!("v_and_or_b32 v{hi}, v{t}, s22, v{seed}"));
            out.line(&format!(
                "v_and_or_b32 v{}, v{}, s22, v{seed}",
                hi + 2,
                t + 1
            ));
            out.line(&format!("v_lshrrev_b32 v{}, 8, v{low}", t + 2));
            out.line(&format!("v_lshrrev_b32 v{}, 8, v{high}", t + 3));
            out.line(&format!("v_lshrrev_b32 v{}, 8, v{t}", t + 4));
            out.line(&format!("v_lshrrev_b32 v{}, 8, v{}", t + 5, t + 1));
            out.line(&format!(
                "v_and_or_b32 v{}, v{}, s22, v{seed}",
                lo + 1,
                t + 2
            ));
            out.line(&format!(
                "v_and_or_b32 v{}, v{}, s22, v{seed}",
                lo + 3,
                t + 3
            ));
            out.line(&format!(
                "v_and_or_b32 v{}, v{}, s22, v{seed}",
                hi + 1,
                t + 4
            ));
            out.line(&format!(
                "v_and_or_b32 v{}, v{}, s22, v{seed}",
                hi + 3,
                t + 5
            ));
            out.comment("the seed's own value removed before the scale is applied, both exact in half precision");
            for register in [lo, lo + 1, lo + 2, lo + 3, hi, hi + 1, hi + 2, hi + 3] {
                out.line(&format!("v_pk_add_f16 v{register}, v{register}, v{less}"));
            }
            for register in [lo, lo + 1, lo + 2, lo + 3, hi, hi + 1, hi + 2, hi + 3] {
                if block == 0 {
                    out.line(&format!(
                        "v_pk_mul_f16 v{register}, v{register}, v{} op_sel_hi:[1,0]",
                        scale_of(i)
                    ));
                } else {
                    out.line(&format!(
                        "v_pk_mul_f16 v{register}, v{register}, v{} op_sel:[0,1] op_sel_hi:[1,1]",
                        scale_of(i) + 1
                    ));
                }
            }
        }
        out.comment("the block's two 16-value chunks, each row tile over the four token tiles");
        for half in 0..2 {
            for i in 0..2 {
                for j in 0..4 {
                    let target = acc_of(i, j);
                    let a = op_of(block, i, half);
                    let b = act_of(j, 2 * block + half);
                    out.line(&format!(
                        "v_wmma_f32_16x16x16_f16 v[{target}:{}], v[{a}:{}], v[{b}:{}], v[{target}:{}]",
                        target + 7,
                        a + 3,
                        b + 3,
                        target + 7
                    ));
                }
            }
        }
    }
    out.line("s_cmp_lt_u32 s21, s28");
    out.line("s_cbranch_scc1 .Lslice");
    // the result: the 64-token tile's stores at this wave's rows and tokens
    let (rowb, tbase, tmp, b) = (rb, wfc, t, act);
    out.comment("the result, token major: tile (i, j)'s rows 32 (w % 4) + 16 i + 8 (lane / 16), token 64 (w / 4) + 16 j + lane % 16");
    out.line(&format!("v_and_b32 v{rowb}, 3, v2"));
    out.line(&format!("v_lshlrev_b32 v{rowb}, 5, v{rowb}"));
    out.line(&format!("v_add_u32 v{rowb}, s17, v{rowb}"));
    out.line(&format!("v_lshrrev_b32 v{tbase}, 2, v2"));
    out.line(&format!("v_lshlrev_b32 v{tbase}, 6, v{tbase}"));
    out.line(&format!("v_add_u32 v{tbase}, s19, v{tbase}"));
    out.line(&format!("v_lshlrev_b32 v{}, 3, v4", tmp + 2));
    let address = |out: &mut Source, i: usize, j: usize| {
        out.line(&format!("v_add_u32 v{tmp}, v{tbase}, v3"));
        if j > 0 {
            out.line(&format!("v_add_u32 v{tmp}, {}, v{tmp}", 16 * j));
        }
        out.line(&format!("v_mul_lo_u32 v{tmp}, s11, v{tmp}"));
        out.line(&format!("v_add_u32 v{}, v{rowb}, v{}", tmp + 1, tmp + 2));
        if i > 0 {
            out.line(&format!("v_add_u32 v{0}, {1}, v{0}", tmp + 1, 16 * i));
        }
        out.line(&format!("v_add_u32 v{tmp}, v{}, v{tmp}", tmp + 1));
        out.line(&format!("v_lshlrev_b32 v{tmp}, 2, v{tmp}"));
    };
    for i in 0..2 {
        for j in 0..4 {
            let source = acc_of(i, j);
            address(&mut out, i, j);
            let plain = format!(".Lstore_{i}_{j}");
            out.line("s_cmp_eq_u32 s44, 0");
            out.line(&format!("s_cbranch_scc1 {plain}"));
            out.comment("the residual: what the output holds plus the product, one addition each");
            out.line(&format!(
                "global_load_dwordx4 v[{b}:{}], v{tmp}, s[4:5]",
                b + 3
            ));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{tmp}, s[4:5] offset:16",
                b + 4,
                b + 7
            ));
            out.line("s_wait_loadcnt 0x0");
            for index in 0..8 {
                out.line(&format!(
                    "v_add_f32 v{0}, v{1}, v{0}",
                    source + index,
                    b + index
                ));
            }
            out.label(&plain);
            out.line(&format!(
                "global_store_dwordx4 v{tmp}, v[{source}:{}], s[4:5]",
                source + 3
            ));
            out.line(&format!(
                "global_store_dwordx4 v{tmp}, v[{}:{}], s[4:5] offset:16",
                source + 4,
                source + 7
            ));
        }
    }
    out.comment("**the same rows into the mirror**, the tile's tokens below the mirror's (the pass's real rows), as");
    out.comment("f32 rows or, under the BF16 exchange, two bytes a value at half the offset");
    out.line("s_mov_b32 s48, exec_lo");
    mirror_block(&mut out, (b, b + 1), |out, bf16| {
        for i in 0..2 {
            for j in 0..4 {
                let source = acc_of(i, j);
                // (every lane back before its token is computed: the last tile's mask may have left none)
                out.line("s_mov_b32 exec_lo, s48");
                out.line(&format!("v_add_u32 v{tmp}, v{tbase}, v3"));
                if j > 0 {
                    out.line(&format!("v_add_u32 v{tmp}, {}, v{tmp}", 16 * j));
                }
                out.line(&format!("v_cmp_gt_u32 vcc_lo, s33, v{tmp}"));
                out.line("s_and_b32 exec_lo, s48, vcc_lo");
                out.line(&format!("v_mul_lo_u32 v{tmp}, s11, v{tmp}"));
                out.line(&format!("v_add_u32 v{}, v{rowb}, v{}", tmp + 1, tmp + 2));
                if i > 0 {
                    out.line(&format!("v_add_u32 v{0}, {1}, v{0}", tmp + 1, 16 * i));
                }
                out.line(&format!("v_add_u32 v{tmp}, v{}, v{tmp}", tmp + 1));
                out.line(&format!("v_lshlrev_b32 v{tmp}, 2, v{tmp}"));
                mirror_store(out, source, tmp, bf16);
            }
        }
    });
    out.label(".Lnomirror");
    out.line("s_mov_b32 exec_lo, s48");
    out.line("s_wait_loadcnt 0x0");
    out.line("s_endpgm");
    out.finish()
}
