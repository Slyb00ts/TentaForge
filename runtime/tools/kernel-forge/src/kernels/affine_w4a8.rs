// =============================================================================
// File: affine_w4a8.rs
// Description: The MLX affine 4-bit prompt product on the eight-bit matrix instruction (an MLX release's FP8 prompt mode, the Q4_0 file's): a 64-group's codes q enter v_wmma_f32_16x16x16_fp8_fp8 as exact E4M3 integers beside E4M3 activations under a token's scale, the group's four matrix steps summed from zero and added into the row's accumulator by one fused multiply-add by its scale, the group's activation sum by one by its bias, the token's scale applied once at the end.
// Example: kernel-forge mlx-affine-q4-w4a8-t256 backends/amd/asm/mlx_affine_q4_w4a8_t256_gfx1201_v1.s
// =============================================================================

//! **The definition.** Row `r`, token `t`: `y[t][r] = s_t · acc`, where `acc` runs over the row's 64-value groups `g`
//! in contraction order, `acc = fma(A_tg, b_rg, fma(W_tg, s_rg, acc))`: `W_tg = Σ_{k in g} e4m3(a_tk) · q_rk` is the
//! group's four matrix steps summed by the matrix instruction from zero, `A_tg = Σ_{k in g} e4m3(a_tk)` the same four
//! steps over a fragment of ones, `(s_rg, b_rg)` the group's `f32` scale and bias as the affine resident layout keeps
//! them, and `s_t` the token's scale (`max |x| / 448`, the activation quantization of `mxfp4_w4a8`). An affine value is
//! `s · q + b`, so a group's sum is `s · Σ a q + b · Σ a`: the codes `0..15` are exact E4M3 integers and need no
//! centring. Every term of a row depends on that row's weights and its token's codes alone, so a row is the same bits
//! in any batch the token tiles hold.
//!
//! **The shape, the split and the epilogue** are `q4_0_w4a8`'s: a workgroup of eight waves multiplies 128 rows by 256
//! tokens, wave `w` the 64 rows `(w % 2) · 64` by the 64 tokens `(w / 2) · 64`; a narrow plane splits a row's steps
//! (here 128-column steps, the layout's) into parts added in part order before the token's scale.
//!
//! **The weights** are staged a group (one 64-value slab) at a time through the group segment in fragment order, two
//! buffers, one barrier a slab: thread `t` the row `t % 128` and the group's half `t / 128` (a wave-uniform parity):
//! its two even chunks (the group's matrix steps' first eight values) and its two odd ones (their last eight) as they
//! lie in the step, and the group's scale (half 0) or bias (half 1). A chunk is eight codes in MLX's little-endian
//! nibble order, so each of its two halves is spread to one code a byte by one `v_perm_b32` and two masks, and a code
//! becomes its E4M3 code by `q4_0_w4a8`'s three permutes over the tables of `0..7` and `8..15`.

use crate::asm::{LoadQueue, Source};
use crate::kernels::q4_0_w4a8::{
    GROUP_ROWS, GROUP_SHIFT_ARGUMENT, GROUP_TOKENS, SPLIT_ARGUMENT, SPLIT_REGION_ARGUMENT,
    TOKEN_SCALES_ARGUMENT, split_fold,
};

/// Bytes of one 128-column step of a 4-bit, 64-group row: two `f32` pairs, then 64 bytes of codes.
const STEP_BYTES: usize = 2 * 8 + 64;
/// Where a step's codes begin, and where its odd chunks begin among them.
const CODES_AT: usize = 16;
const ODD_AT: usize = 32;
/// Bytes of one slab's weight fragments in the group segment: four matrix steps, eight row tiles.
const SLAB_CODES: usize = 4 * 8 * 256;
/// Bytes of one slab buffer: the fragments, then the rows' scales and biases as `f32`.
const SLAB_BYTES: usize = SLAB_CODES + 2 * GROUP_ROWS * 4;
/// The group segment the product declares: two slab buffers.
pub const SEGMENT_BYTES: usize = 2 * SLAB_BYTES;
const _: () = assert!(SEGMENT_BYTES == 18_432);
/// Bytes of one sixteen-token by sixteen-value tile of the E4M3 activations (`mxfp4_w4a8::TILE_BYTES`).
const TILE_BYTES: usize = 256;

/// The E4M3 codes of `q` for `q` in `8..16`, and for `q` in `0..8`, four a dword.
const HIGH: [u32; 2] = [0x5352_5150, 0x5756_5554];
const LOW: [u32; 2] = [0x4440_3800, 0x4e4c_4a48];
/// The E4M3 code of one, four a dword: the fragment the groups' activation sums are taken over.
const ONES: u32 = 0x3838_3838;
/// The selectors that spread a chunk dword's bytes `0, 0, 1, 1` (its first four codes) and `2, 2, 3, 3` (its last).
const SPREAD: [u32; 2] = [0x0101_0000, 0x0303_0202];

/// **The product.** Arguments: `0x00` the output (`f32 [token][row]`), `0x08` the plane (the affine resident layout at 4
/// bits and group 64, `f32` pairs, 80 bytes a 128-column step, in groups of `1 << shift` rows), `0x10` the E4M3
/// activation tile (`mxfp4_w4a8::write_quantize`'s), `0x18` the 128-column steps a row holds, `0x1c` the output's row
/// stride, `0x20`/`0x24` the 256-token tiles as a shift and a mask, `0x28` the plane's row-group shift, `0x30` the token
/// scales, `0x38` the split's region and `0x40` the split (`q4_0_w4a8`'s, over 128-column steps). Grid: `rows / 128`
/// times the token tiles (times four where it splits). The plane's rows are a multiple of 128 and the pass a multiple
/// of 256 tokens, which the caller checks.
#[allow(clippy::too_many_lines)]
pub fn write() -> String {
    const TM: usize = GROUP_TOKENS / 64;
    const TN: usize = 4;
    // the accumulators, a token tile i by a row tile j
    let acc = |i: usize, j: usize| 8 + 8 * (i * TN + j);
    // a group's sum, one a token tile
    let temp = |i: usize| 136 + 8 * i;
    // the activation fragments of the slab: matrix step, token tile
    let afrag = |m: usize, i: usize| 168 + 2 * (m * TM + i);
    // the weight fragments of one row tile, two buffers: matrix step
    let bfrag = |buffer: usize, m: usize| 200 + 2 * (buffer * 4 + m);
    let scale = |j: usize| 216 + j;
    // the thread's staged half group: its scale or bias, its two even chunks, its two odd ones
    let raw = |n: usize| 220 + n;
    let ones = 225;
    let (spread, low, high, idx, positive, negative) = (227, 228, 229, 230, 231, 232);
    let piece = |n: usize| 233 + n;
    let (a_off, b_read, s_read, w_code, store_at, t0, t1, w_head) =
        (241, 242, 243, 244, 245, 246, 247, 248);

    let mut out = Source::new(
        "mlx_affine_q4_w4a8_t256_gfx1201_v1.s",
        "gfx1201 MLX affine 4-bit prompt product with eight-bit float activations on v_wmma_f32_16x16x16_fp8_fp8 (an MLX release's FP8 prompt mode): eight waves multiply 128 rows by 256 tokens, four token tiles by four row tiles a wave; a 64-group's codes q staged as exact E4M3 integers through the group segment a group at a time, its four matrix steps summed from zero and added into the row's accumulator by one fused multiply-add by the group's scale, the group's activation sum over a fragment of ones by one by its bias, the token's scale applied once at the end.",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line(&format!(
        "s_load_dword s14, s[0:1], {GROUP_SHIFT_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dwordx2 s[16:17], s[0:1], {TOKEN_SCALES_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dwordx2 s[48:49], s[0:1], {SPLIT_REGION_ARGUMENT:#x}"
    ));
    out.line(&format!("s_load_dword s50, s[0:1], {SPLIT_ARGUMENT:#x}"));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    out.line("v_readfirstlane_b32 s28, v2");
    out.comment(
        "the workgroup: its row group s18 (first row s19) and its token tile s20 (first token s21)",
    );
    out.line("s_mov_b32 s15, ttmp9");
    out.comment("the split: s51 the parts, s53 this workgroup's part (the number's two lowest bits where it splits)");
    out.line("s_lshr_b32 s51, s50, 24");
    out.line("s_cmp_gt_u32 s51, 1");
    out.line("s_cselect_b32 s52, 2, 0");
    out.line("s_bfm_b32 s54, s52, 0");
    out.line("s_and_b32 s53, s15, s54");
    out.line("s_lshr_b32 s15, s15, s52");
    out.line("s_cmp_lt_u32 s53, s51");
    out.line("s_cbranch_scc1 .Lpart");
    out.line("s_endpgm");
    out.label(".Lpart");
    out.comment("its steps: s55 the first, s56 past the last");
    out.line("s_lshl_b32 s54, s53, 3");
    out.line("s_sub_u32 s54, s54, 8");
    out.line("s_lshr_b32 s55, s50, s54");
    out.line("s_and_b32 s55, s55, 0xff");
    out.line("s_cmp_eq_u32 s53, 0");
    out.line("s_cselect_b32 s55, 0, s55");
    out.line("s_lshl_b32 s54, s53, 3");
    out.line("s_lshr_b32 s56, s50, s54");
    out.line("s_and_b32 s56, s56, 0xff");
    out.line("s_add_u32 s57, s53, 1");
    out.line("s_cmp_eq_u32 s57, s51");
    out.line("s_cselect_b32 s56, s10, s56");
    out.line("s_and_b32 s20, s15, s13");
    out.line("s_lshr_b32 s18, s15, s12");
    out.line(&format!("s_mul_i32 s19, s18, {GROUP_ROWS}"));
    out.line(&format!("s_lshl_b32 s21, s20, {}", GROUP_TOKENS.ilog2()));
    out.comment("the plane's strides: a group of 1 << shift rows holds its steps together");
    out.line(&format!("s_mul_i32 s22, s10, {STEP_BYTES}"));
    out.line("s_lshl_b32 s22, s22, s14");
    out.line(&format!("s_lshl_b32 s23, {STEP_BYTES}, s14"));
    out.line("s_lshl_b32 s24, 1, s14");
    out.line("s_add_i32 s24, s24, -1");
    out.comment("the staging thread: row t % 128, the group's half t / 128 (wave-uniform: s29)");
    out.line("s_lshr_b32 s29, s28, 2");
    out.line("v_and_b32 v5, 127, v0");
    out.line("v_add_u32 v6, s19, v5");
    out.line("v_lshrrev_b32 v7, s14, v6");
    out.line(&format!("v_mul_lo_u32 v{w_code}, s22, v7"));
    out.line("v_and_b32 v7, s24, v6");
    out.line(&format!("v_mul_u32_u24 v7, {STEP_BYTES}, v7"));
    out.line(&format!("v_add_u32 v{w_code}, v7, v{w_code}"));
    out.comment("the part's first step");
    out.line("s_mul_i32 s25, s55, s23");
    out.line(&format!("v_add_u32 v{w_code}, s25, v{w_code}"));
    out.comment("a half's word of the pair (its scale or bias) 4 bytes past the pair, its chunks 8 bytes past the half before");
    out.line("s_lshl_b32 s25, s29, 2");
    out.line(&format!("v_add_u32 v{w_head}, s25, v{w_code}"));
    out.line("s_lshl_b32 s25, s29, 3");
    out.line(&format!("v_add_u32 v{w_code}, s25, v{w_code}"));
    let mut queue = LoadQueue::default();
    let load_raw = |out: &mut Source, group: usize| {
        out.line(&format!(
            "global_load_dword v{}, v{w_head}, s[6:7] offset:{}",
            raw(0),
            group * 8
        ));
        out.line(&format!(
            "global_load_dwordx2 v[{}:{}], v{w_code}, s[6:7] offset:{}",
            raw(1),
            raw(2),
            CODES_AT + group * 16
        ));
        out.line(&format!(
            "global_load_dwordx2 v[{}:{}], v{w_code}, s[6:7] offset:{}",
            raw(3),
            raw(4),
            CODES_AT + ODD_AT + group * 16
        ));
    };
    load_raw(&mut out, 0);
    queue.issue("raw", 3);
    out.comment("its stores: row tile r / 16 at lane r % 16 (and + 16 for the step's upper half)");
    out.line("v_lshrrev_b32 v7, 4, v5");
    out.line("s_lshl_b32 s25, s29, 4");
    out.line("v_add_u32 v7, s25, v7");
    out.line("v_lshlrev_b32 v7, 8, v7");
    out.line("v_and_b32 v8, 15, v5");
    out.line(&format!("v_lshl_add_u32 v{store_at}, v8, 3, v7"));
    out.comment("and its word's: SLAB_CODES + (half * 128 + row) * 4, the scales then the biases");
    out.line("s_lshl_b32 s25, s29, 7");
    out.line("v_add_u32 v8, s25, v5");
    out.line(&format!("v_lshl_add_u32 v{t1}, v8, 2, {SLAB_CODES}"));
    out.comment("wave w: s30 = w % 2 its rows' sixty-fours, s31 = w / 2 its tokens' sixty-fours");
    out.line("s_and_b32 s30, s28, 1");
    out.line("s_lshr_b32 s31, s28, 1");
    out.comment(
        "the fragment reads: row tile 4 * s30 + j at lane, and its words at 64 * s30 + lane % 16",
    );
    out.line("s_lshl_b32 s25, s30, 10");
    out.line(&format!("v_lshl_add_u32 v{b_read}, v1, 3, s25"));
    out.line("s_lshl_b32 s25, s30, 6");
    out.line("v_add_u32 v8, s25, v3");
    out.line(&format!("v_lshl_add_u32 v{s_read}, v8, 2, {SLAB_CODES}"));
    out.comment("the activation tiles' bases: steps * 8 tiles of 256 bytes a sixteen-token group");
    out.line(&format!(
        "s_lshl_b32 s25, s10, {}",
        (8 * TILE_BYTES).ilog2()
    ));
    out.line(&format!("s_lshl_b32 s26, s20, {}", (4 * TM).ilog2()));
    out.line(&format!("s_lshl_b32 s27, s31, {}", TM.ilog2()));
    out.line("s_add_u32 s26, s26, s27");
    out.line("s_mul_i32 s26, s26, s25");
    out.line("s_add_u32 s40, s8, s26");
    out.line("s_addc_u32 s41, s9, 0");
    for i in 1..TM {
        out.line(&format!("s_add_u32 s{}, s{}, s25", 40 + 2 * i, 38 + 2 * i));
        out.line(&format!("s_addc_u32 s{}, s{}, 0", 41 + 2 * i, 39 + 2 * i));
    }
    out.line(&format!("v_lshlrev_b32 v{a_off}, 3, v1"));
    out.line(&format!(
        "s_lshl_b32 s25, s55, {}",
        (8 * TILE_BYTES).ilog2()
    ));
    out.line(&format!("v_add_u32 v{a_off}, s25, v{a_off}"));
    out.comment("the walk over the part's steps (the strides above took the row's)");
    out.line("s_mov_b32 s10, s56");
    out.comment("the lookup tables, the masks and the fragment of ones");
    out.line(&format!("s_mov_b32 s32, {:#010x}", HIGH[0]));
    out.line(&format!("s_mov_b32 s33, {:#010x}", HIGH[1]));
    out.line(&format!("s_mov_b32 s34, {:#010x}", LOW[0]));
    out.line(&format!("s_mov_b32 s35, {:#010x}", LOW[1]));
    out.line("s_mov_b32 s36, 0x000f000f");
    out.line("s_mov_b32 s37, 0x07070707");
    out.line("s_mov_b32 s38, 0x04040404");
    out.line("s_mov_b32 s68, 0x0f000f00");
    out.line(&format!("s_mov_b32 s69, {:#010x}", SPREAD[0]));
    out.line(&format!("s_mov_b32 s70, {:#010x}", SPREAD[1]));
    out.line(&format!("v_mov_b32 v{ones}, {ONES:#010x}"));
    out.line(&format!("v_mov_b32 v{}, {ONES:#010x}", ones + 1));
    out.line("s_add_i32 s39, s10, -1");
    for i in 0..TM {
        for j in 0..TN {
            for e in 0..8 {
                out.line(&format!("v_mov_b32 v{}, 0", acc(i, j) + e));
            }
        }
    }
    out.line("s_mov_b32 s27, s55");
    out.label(".Lstep");
    for q in 0..2 {
        let buffer = q * SLAB_BYTES;
        out.comment(&format!(
            "group {q} of the step: the wave's activation fragments"
        ));
        for m in 0..4 {
            for i in 0..TM {
                out.line(&format!(
                    "global_load_dwordx2 v[{}:{}], v{a_off}, s[{}:{}] offset:{}",
                    afrag(m, i),
                    afrag(m, i) + 1,
                    40 + 2 * i,
                    41 + 2 * i,
                    m * TILE_BYTES
                ));
            }
        }
        queue.issue("a", 4 * TM);
        out.line(&format!("v_add_u32 v{a_off}, {}, v{a_off}", 4 * TILE_BYTES));
        queue.wait(&mut out, "raw");
        out.comment("each chunk's halves spread to a code a byte, each code its E4M3 code by the three permutes");
        // the even chunks are the matrix steps' lanes 0..15 (values 0..7), the odd ones their lanes 16..31 (8..15); a
        // piece `4 · step + 2 · lane half + dword` is a lane's eight bytes as `q4_0_w4a8` stores them
        for (step, lane_half) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let code = raw(1 + 2 * lane_half + step);
            for dword in 0..2 {
                let selector = if dword == 0 { 69 } else { 70 };
                out.line(&format!(
                    "v_perm_b32 v{spread}, v{code}, v{code}, s{selector}"
                ));
                out.line(&format!("v_and_b32 v{low}, s36, v{spread}"));
                out.line(&format!("v_lshrrev_b32 v{high}, 4, v{spread}"));
                out.line(&format!("v_and_or_b32 v{spread}, v{high}, s68, v{low}"));
                out.line(&format!("v_and_b32 v{idx}, s37, v{spread}"));
                out.line(&format!("v_perm_b32 v{positive}, s33, s32, v{idx}"));
                out.line(&format!("v_perm_b32 v{negative}, s35, s34, v{idx}"));
                out.line(&format!("v_lshrrev_b32 v{high}, 1, v{spread}"));
                out.line(&format!("v_and_or_b32 v{high}, v{high}, s38, 0x03020100"));
                out.line(&format!(
                    "v_perm_b32 v{}, v{positive}, v{negative}, v{high}",
                    piece(4 * step + 2 * lane_half + dword)
                ));
            }
        }
        out.comment(
            "the next group: this step's second, or the next step's first (the last's again)",
        );
        if q == 1 {
            out.line("s_cmp_lt_u32 s27, s39");
            out.line("s_cselect_b32 s25, s23, 0");
            out.line(&format!("v_add_u32 v{w_code}, s25, v{w_code}"));
            out.line(&format!("v_add_u32 v{w_head}, s25, v{w_head}"));
        }
        out.line(&format!("v_mov_b32 v{t0}, v{}", raw(0)));
        load_raw(&mut out, (q + 1) % 2);
        queue.issue("next raw", 3);
        for step in 0..2 {
            for lane_half in 0..2 {
                let first = piece(4 * step + 2 * lane_half);
                out.line(&format!(
                    "ds_store_b64 v{store_at}, v[{first}:{}] offset:{}",
                    first + 1,
                    buffer + step * 8 * 256 + lane_half * 128
                ));
            }
        }
        out.line(&format!("ds_store_b32 v{t1}, v{t0} offset:{buffer}"));
        out.line("s_wait_dscnt 0x0");
        out.line("s_barrier_signal -1");
        out.line("s_barrier_wait -1");
        queue.wait(&mut out, "a");
        out.comment("the rows' scales");
        for j in 0..TN {
            out.line(&format!(
                "ds_load_b32 v{}, v{s_read} offset:{}",
                scale(j),
                buffer + j * 64
            ));
        }
        let load_tile = |out: &mut Source, j: usize| {
            for m in 0..4 {
                out.line(&format!(
                    "ds_load_b64 v[{}:{}], v{b_read} offset:{}",
                    bfrag(j % 2, m),
                    bfrag(j % 2, m) + 1,
                    buffer + m * 8 * 256 + j * 256
                ));
            }
        };
        load_tile(&mut out, 0);
        for j in 0..TN {
            out.comment(&format!(
                "row tile {j}: the group's four steps, then its scale"
            ));
            if j + 1 < TN {
                load_tile(&mut out, j + 1);
                out.line("s_wait_dscnt 0x4");
            } else {
                out.line("s_wait_dscnt 0x0");
            }
            for m in 0..4 {
                for i in 0..TM {
                    let accumulate = if m == 0 {
                        "0".to_string()
                    } else {
                        format!("v[{}:{}]", temp(i), temp(i) + 7)
                    };
                    out.line(&format!(
                        "v_wmma_f32_16x16x16_fp8_fp8 v[{}:{}], v[{}:{}], v[{}:{}], {accumulate}",
                        temp(i),
                        temp(i) + 7,
                        afrag(m, i),
                        afrag(m, i) + 1,
                        bfrag(j % 2, m),
                        bfrag(j % 2, m) + 1
                    ));
                }
            }
            for i in 0..TM {
                for e in (0..8).step_by(2) {
                    out.line(&format!(
                        "v_dual_fmac_f32 v{}, v{}, v{} :: v_dual_fmac_f32 v{}, v{}, v{}",
                        acc(i, j) + e,
                        temp(i) + e,
                        scale(j),
                        acc(i, j) + e + 1,
                        temp(i) + e + 1,
                        scale(j)
                    ));
                }
            }
        }
        out.comment("the group's activation sums over the fragment of ones, then each row's bias");
        for j in 0..TN {
            out.line(&format!(
                "ds_load_b32 v{}, v{s_read} offset:{}",
                scale(j),
                buffer + GROUP_ROWS * 4 + j * 64
            ));
        }
        for m in 0..4 {
            for i in 0..TM {
                let accumulate = if m == 0 {
                    "0".to_string()
                } else {
                    format!("v[{}:{}]", temp(i), temp(i) + 7)
                };
                out.line(&format!(
                    "v_wmma_f32_16x16x16_fp8_fp8 v[{}:{}], v[{}:{}], v[{ones}:{}], {accumulate}",
                    temp(i),
                    temp(i) + 7,
                    afrag(m, i),
                    afrag(m, i) + 1,
                    ones + 1
                ));
            }
        }
        out.line("s_wait_dscnt 0x0");
        for j in 0..TN {
            for i in 0..TM {
                for e in (0..8).step_by(2) {
                    out.line(&format!(
                        "v_dual_fmac_f32 v{}, v{}, v{} :: v_dual_fmac_f32 v{}, v{}, v{}",
                        acc(i, j) + e,
                        temp(i) + e,
                        scale(j),
                        acc(i, j) + e + 1,
                        temp(i) + e + 1,
                        scale(j)
                    ));
                }
            }
        }
        queue.next_step();
    }
    out.line("s_add_u32 s27, s27, 1");
    out.line("s_cmp_lt_u32 s27, s10");
    out.line("s_cbranch_scc1 .Lstep");
    split_fold(&mut out, (temp(0), t0, t1, idx));

    out.comment(
        "each value times its token's scale: a lane's eight values are tokens 8 * (lane / 16) + e",
    );
    out.line(&format!("s_lshl_b32 s25, s31, {}", (16 * TM).ilog2()));
    out.line("s_add_u32 s25, s25, s21");
    out.line("v_lshlrev_b32 v5, 3, v4");
    out.line("v_add_u32 v5, s25, v5");
    out.line("v_lshlrev_b32 v6, 2, v5");
    for i in 0..TM {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v6, s[16:17] offset:{}",
            afrag(0, 0) + 8 * i,
            afrag(0, 0) + 8 * i + 3,
            64 * i
        ));
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v6, s[16:17] offset:{}",
            afrag(0, 0) + 8 * i + 4,
            afrag(0, 0) + 8 * i + 7,
            64 * i + 16
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    for i in 0..TM {
        for j in 0..TN {
            for e in 0..8 {
                let target = acc(i, j) + e;
                out.line(&format!(
                    "v_mul_f32 v{target}, v{}, v{target}",
                    afrag(0, 0) + 8 * i + e
                ));
            }
        }
    }
    out.comment(
        "the result, token major: a lane's row 64 * (w % 2) + 16 j + lane % 16, its tokens",
    );
    out.line("s_lshl_b32 s26, s30, 6");
    out.line("s_add_u32 s26, s26, s19");
    out.line("v_add_u32 v7, s26, v3");
    for i in 0..TM {
        for e in 0..8 {
            out.line(&format!("v_add_u32 v{t0}, {}, v5", 16 * i + e));
            out.line(&format!("v_mul_lo_u32 v{t0}, s11, v{t0}"));
            out.line(&format!("v_add_u32 v{t0}, v7, v{t0}"));
            out.line(&format!("v_lshlrev_b32 v{t0}, 2, v{t0}"));
            for j in 0..TN {
                out.line(&format!(
                    "global_store_dword v{t0}, v{}, s[4:5] offset:{}",
                    acc(i, j) + e,
                    64 * j
                ));
            }
        }
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The value of an E4M3 code (no infinities; `0x7f` and `0xff` are NaN).
    fn e4m3(code: u8) -> f64 {
        let sign = if code & 0x80 == 0 { 1.0 } else { -1.0 };
        let exponent = i32::from((code >> 3) & 15);
        let mantissa = f64::from(code & 7);
        if exponent == 0 {
            sign * mantissa / 8.0 * 2.0_f64.powi(-6)
        } else {
            sign * (1.0 + mantissa / 8.0) * 2.0_f64.powi(exponent - 7)
        }
    }

    /// `v_perm_b32` as the instruction computes it: byte `sel` of `{S0, S1}`, `S1` the low word (selectors 0 to 7).
    fn perm(s0: u32, s1: u32, sel: u32) -> u32 {
        let bytes = (u64::from(s0) << 32) | u64::from(s1);
        (0..4)
            .map(|k| (((bytes >> (8 * ((sel >> (8 * k)) & 7))) & 0xff) as u32) << (8 * k))
            .sum()
    }

    /// **The tables are the E4M3 codes of the codes**, and the ones' fragment is one: mutation (a table byte swapped)
    /// fails it.
    #[test]
    fn the_tables_are_the_e4m3_codes_of_the_codes() {
        for q in 0..16_u32 {
            let table = if q >= 8 { HIGH } else { LOW };
            let byte = (table[((q & 7) / 4) as usize] >> (8 * ((q & 7) % 4))) & 0xff;
            assert_eq!(e4m3(byte as u8), f64::from(q), "code {q}");
        }
        assert!(ONES.to_le_bytes().iter().all(|byte| e4m3(*byte) == 1.0));
    }

    /// **A chunk's every code reaches its byte as its E4M3 code**, in MLX's order (code `c` nibble `c` of the chunk's
    /// dword), through the program's operations modelled as the instructions compute them: mutation (a selector's
    /// byte, a mask or the shift off) fails it.
    #[test]
    fn a_chunks_codes_reach_their_bytes_in_order() {
        let code_of = |q: u32| -> u32 {
            let table = if q >= 8 { HIGH } else { LOW };
            (table[((q & 7) / 4) as usize] >> (8 * ((q & 7) % 4))) & 0xff
        };
        let mut seed = 0x9e37_79b9_u32;
        for round in 0..4096 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let chunk = if round < 16 {
                0x1111_1111 * round
            } else {
                seed
            };
            for (dword, selector) in SPREAD.into_iter().enumerate() {
                let spread = perm(chunk, chunk, selector);
                let low = spread & 0x000f_000f;
                let nibbles = ((spread >> 4) & 0x0f00_0f00) | low;
                let index = nibbles & 0x0707_0707;
                let positive = perm(HIGH[1], HIGH[0], index);
                let negative = perm(LOW[1], LOW[0], index);
                let select = ((nibbles >> 1) & 0x0404_0404) | 0x0302_0100;
                let codes = perm(positive, negative, select);
                for byte in 0..4 {
                    let q = (chunk >> (4 * (4 * dword + byte))) & 15;
                    assert_eq!(
                        (codes >> (8 * byte)) & 0xff,
                        code_of(q),
                        "{chunk:#x} {dword} {byte}"
                    );
                }
            }
        }
    }

    /// The program stays within 256 vector registers.
    #[test]
    fn the_program_assembles_within_its_registers() {
        let text = write();
        assert!(text.contains("v_wmma_f32_16x16x16_fp8_fp8"));
        assert!(!text.contains("v256"));
        assert!(text.contains("s_endpgm"));
    }
}
