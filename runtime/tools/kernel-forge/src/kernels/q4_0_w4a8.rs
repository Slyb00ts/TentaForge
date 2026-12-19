// =============================================================================
// File: q4_0_w4a8.rs
// Description: The Q4_0 prompt product on the eight-bit matrix instruction (Gemma 4 31B's FP8 prompt mode, the owner's word of 2026-12-07): a 32-block's codes q - 8 enter v_wmma_f32_16x16x16_fp8_fp8 as exact E4M3 integers beside E4M3 activations under a token's scale, each block's two matrix steps summed into a fresh accumulator and added into the row's by one fused multiply-add by its half-precision scale, the token's scale applied once at the end.
// Example: kernel-forge q4-0-w4a8-t256 backends/amd/asm/q4_0_w4a8_t256_gfx1201_v1.s
// =============================================================================

//! **The definition.** Row `r`, token `t`: `y[t][r] = s_t · Σ_b f32(d_rb) · W_b`, where `W_b = Σ_{k in b}
//! e4m3(a_tk) · (q_rk − 8)` is block `b`'s two matrix steps summed by the matrix instruction from zero, each block added
//! in contraction order by one `f32` fused multiply-add `acc = fma(W_b, d_rb, acc)`, and `s_t` the token's scale
//! (`max |x| / 448`, the activation quantization of `mxfp4_w4a8`). A `Q4_0` block's scale is a half-precision number,
//! not a power of two, so it cannot be folded into the E4M3 codes as an MXFP4 block's E8M0 scale is
//! (`mxfp4_w4a8::write`): it is applied a block. Every term of a row depends on that row's weights and its token's
//! codes alone, so a row is the same bits in any batch the token tiles hold.
//!
//! **The shape.** A workgroup of eight waves multiplies 128 rows by 256 tokens; wave `w` the 64 rows `(w % 2) · 64` by
//! the 64 tokens `(w / 2) · 64`: four token tiles by four row tiles, sixteen accumulators. (Half as many tokens a
//! workgroup, twice the workgroups over Gemma 4 31B's 5,376-row products, was 7 % slower at 2K over HTTP.) The matrix instruction reads
//! the activations as its first operand (a token a row of it) and the weights as its second (a weight row a column),
//! so a lane's eight results are one weight row's: its block scale is one register a row tile, and the block's adds
//! are four dual-issued fused multiply-adds a tile.
//!
//! **The split** (2026-12-07): a plane whose row groups leave the card's compute units idle (Gemma 4 31B's 5,376-row
//! planes: 42 groups on 64 units) splits a row's steps into `P` consecutive parts, a workgroup a part
//! ([`SPLIT_ARGUMENT`]). Each part's sum runs from zero over its own blocks as above; every wave stores its unscaled
//! sums in the split region and counts itself in, and the last of a wave's `P` parts to arrive adds the parts in part
//! order, `(acc_0 + acc_1) + acc_2`, before the token's scale. So a row's bits are a function of its plane's split,
//! which is a function of the plane's rows and the card's units, never of the batch. A wave's slot is its row group's
//! token tile's (2026-12-08): a pass of several 256-token tiles splits each tile as one tile alone, so a row's bits do
//! not depend on the tiles beside it.
//!
//! **The weights** are staged a 64-value slab (two 32-blocks) at a time through the group segment in fragment order,
//! two buffers, one barrier a slab: thread `t` the row `t % 128` and the slab's block `t / 128` (a wave-uniform
//! parity, so the realignment of an even block's codes, which sit two bytes past a dword, is a branch and not a select).
//! A code nibble `q` becomes the E4M3 code of `q − 8` by two `v_perm_b32` lookups (`q ≥ 8` and `q < 8`) and a third
//! `v_perm_b32` that picks each byte from one of them by bit 3 (selector `k + 4` the positive lookup's byte `k`, `k` the
//! negative's; 2026-12-11, two operations fewer a dword than a byte mask and a bit-field insert, the same codes). The block's `f16` scale is widened to `f32` beside the codes.

use crate::asm::{LoadQueue, Source};

/// Rows one workgroup answers.
pub const GROUP_ROWS: usize = 128;
/// Tokens one workgroup answers.
pub const GROUP_TOKENS: usize = 256;
/// Bytes of one 256-value step of a `Q4_0` row: eight 18-byte blocks.
const STEP_BYTES: usize = 8 * (2 + 16);
/// Bytes of one slab's weight fragments in the group segment: two blocks, two matrix steps, eight row tiles.
const SLAB_CODES: usize = 2 * 2 * 8 * 256;
/// Bytes of one slab buffer: the fragments, then the rows' two block scales as `f32`.
const SLAB_BYTES: usize = SLAB_CODES + 2 * GROUP_ROWS * 4;
/// The group segment the product declares: two slab buffers.
pub const SEGMENT_BYTES: usize = 2 * SLAB_BYTES;
const _: () = assert!(SEGMENT_BYTES == 18_432);
/// Bytes of one sixteen-token by sixteen-value tile of the E4M3 activations (`mxfp4_w4a8::TILE_BYTES`).
const TILE_BYTES: usize = 256;

/// Where the host writes the token scales (`f32`, one a token).
pub const TOKEN_SCALES_ARGUMENT: usize = 0x30;
/// Where it writes the plane's row-group shift (zero row-major, five for groups of 32 rows).
pub const GROUP_SHIFT_ARGUMENT: usize = 0x28;
/// Where it writes the split's region: a counter a row group's token tile's wave ([`SPLIT_COUNTER_BYTES`]), then each
/// row group's token tile's waves' sums of each part, 16 KiB a wave's part (the backend's `q4_0_w4a8_split_bytes`).
pub const SPLIT_REGION_ARGUMENT: usize = 0x38;
/// Where it writes the split: byte 3 the parts `P` (1 to [`MOST_PARTS`]), bytes 0 and 1 the steps parts 1 and 2 start
/// at (part 0 starts at step 0, the last ends at the row's steps).
pub const SPLIT_ARGUMENT: usize = 0x40;
/// The most parts a row's steps are split into.
pub const MOST_PARTS: usize = 3;
/// Bytes of the split region's counters (one a row group's token tile's wave, 2,048 such workgroups at most).
pub const SPLIT_COUNTER_BYTES: usize = 65_536;
/// Bytes of one wave's partial sums of one part: its 128 accumulators, lane-major in fours.
const PARTIAL_BYTES: usize = 128 * 32 * 4;

/// The E4M3 codes of `q − 8` for `q` in `8..16` (`0..7`), and for `q` in `0..8` (`−8..−1`), four a dword.
const POSITIVE: [u32; 2] = [0x4440_3800, 0x4e4c_4a48];
const NEGATIVE: [u32; 2] = [0xcacc_ced0, 0xb8c0_c4c8];

/// **The product.** Arguments: `0x00` the output (`f32 [token][row]`), `0x08` the plane (`Q4_0`, 144 bytes a step, row
/// major or in groups of `1 << shift` rows), `0x10` the E4M3 activation tile (`mxfp4_w4a8::write_quantize`'s), `0x18`
/// the steps a row holds, `0x1c` the output's row stride, `0x20`/`0x24` the 256-token tiles as a shift and a mask,
/// `0x28` the plane's row-group shift, `0x30` the token scales. Grid: `rows / 128` times the token tiles. The plane's
/// rows are a multiple of 128 and the pass a multiple of 256 tokens, which the caller checks.
#[allow(clippy::too_many_lines)]
pub fn write() -> String {
    const TM: usize = GROUP_TOKENS / 64;
    const TN: usize = 4;
    // the accumulators, a token tile i by a row tile j
    let acc = |i: usize, j: usize| 8 + 8 * (i * TN + j);
    // a block's sum, one a token tile
    let temp = |i: usize| 136 + 8 * i;
    // the activation fragments of the slab: block, matrix step, token tile
    let afrag = |blk: usize, k: usize, i: usize| 168 + 2 * ((blk * 2 + k) * TM + i);
    // the weight fragments of one block: matrix step, row tile
    let bfrag = |k: usize, j: usize| 200 + 2 * (k * TN + j);
    let scale = |j: usize| 216 + j;
    // the thread's staged block: five dwords as loaded, four code dwords and the scale realigned
    let raw = |n: usize| 220 + n;
    let code = |n: usize| 225 + n;
    let (idx, negative, positive, high, mask, nibbles) = (230, 231, 232, 233, 234, 235);
    let piece = |n: usize| 236 + n;
    let (a_off, b_read, s_read, w_off, store_at) = (244, 245, 246, 247, 248);
    let (t0, t1) = (249, 250);

    let mut out = Source::new(
        "q4_0_w4a8_t256_gfx1201_v1.s",
        "gfx1201 Q4_0 prompt product with eight-bit float activations on v_wmma_f32_16x16x16_fp8_fp8 (Gemma 4's FP8 prompt mode, ADR-0016 amendment of 2026-12-07): eight waves multiply 128 rows by 256 tokens, four token tiles by four row tiles a wave; a block's codes q - 8 staged as exact E4M3 integers through the group segment a 64-value slab at a time, its two matrix steps summed from zero and added into the row's accumulator by one fused multiply-add by the block's half-precision scale, the token's scale applied once at the end.",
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
    out.comment("a pair's mirror (the pair scaling series of 2026-12-12): s[68:69] the peer's slot, s70 its tokens and BF16 bit");
    out.line(&format!(
        "s_load_dwordx2 s[68:69], s[0:1], {:#x}",
        super::gemm_mxfp4::MIRROR_ARGUMENT
    ));
    out.line(&format!(
        "s_load_dword s70, s[0:1], {:#x}",
        super::gemm_mxfp4::MIRROR_ROWS_ARGUMENT
    ));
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
    out.comment("the staging thread: row t % 128, the slab's block t / 128 (wave-uniform: s29)");
    out.line("s_lshr_b32 s29, s28, 2");
    out.line("v_and_b32 v5, 127, v0");
    out.line("v_add_u32 v6, s19, v5");
    out.line("v_lshrrev_b32 v7, s14, v6");
    out.line(&format!("v_mul_lo_u32 v{w_off}, s22, v7"));
    out.line("v_and_b32 v7, s24, v6");
    out.line(&format!("v_mul_u32_u24 v7, {STEP_BYTES}, v7"));
    out.line(&format!("v_add_u32 v{w_off}, v7, v{w_off}"));
    out.comment(
        "an odd block of a slab is loaded from 16 bytes past the slab: its scale, then its codes",
    );
    out.line("s_lshl_b32 s25, s29, 4");
    out.line(&format!("v_add_u32 v{w_off}, s25, v{w_off}"));
    out.comment("the part's first step");
    out.line("s_mul_i32 s25, s55, s23");
    out.line(&format!("v_add_u32 v{w_off}, s25, v{w_off}"));
    let mut queue = LoadQueue::default();
    out.line(&format!(
        "global_load_dwordx4 v[{}:{}], v{w_off}, s[6:7]",
        raw(0),
        raw(3)
    ));
    out.line(&format!(
        "global_load_dword v{}, v{w_off}, s[6:7] offset:16",
        raw(4)
    ));
    queue.issue("raw", 2);
    out.comment("its stores: row tile r / 16 at lane r % 16 (and + 16 for the step's upper half)");
    out.line("v_lshrrev_b32 v7, 4, v5");
    out.line("s_lshl_b32 s25, s29, 4");
    out.line("v_add_u32 v7, s25, v7");
    out.line("v_lshlrev_b32 v7, 8, v7");
    out.line("v_and_b32 v8, 15, v5");
    out.line(&format!("v_lshl_add_u32 v{store_at}, v8, 3, v7"));
    out.comment("and its scale's: SLAB_CODES + (block * 128 + row) * 4");
    out.line("s_lshl_b32 s25, s29, 7");
    out.line("v_add_u32 v8, s25, v5");
    out.line(&format!("v_lshl_add_u32 v{t1}, v8, 2, {SLAB_CODES}"));
    out.comment("wave w: s30 = w % 2 its rows' sixty-fours, s31 = w / 2 its tokens' sixty-fours");
    out.line("s_and_b32 s30, s28, 1");
    out.line("s_lshr_b32 s31, s28, 1");
    out.comment(
        "the fragment reads: row tile 4 * s30 + j at lane, and its scales at 64 * s30 + lane % 16",
    );
    out.line("s_lshl_b32 s25, s30, 10");
    out.line(&format!("v_lshl_add_u32 v{b_read}, v1, 3, s25"));
    out.line("s_lshl_b32 s25, s30, 6");
    out.line("v_add_u32 v8, s25, v3");
    out.line(&format!("v_lshl_add_u32 v{s_read}, v8, 2, {SLAB_CODES}"));
    out.comment("the activation tiles' bases: steps * 16 tiles of 256 bytes a sixteen-token group");
    out.line(&format!(
        "s_lshl_b32 s25, s10, {}",
        (16 * TILE_BYTES).ilog2()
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
        (16 * TILE_BYTES).ilog2()
    ));
    out.line(&format!("v_add_u32 v{a_off}, s25, v{a_off}"));
    out.comment("the walk over the part's steps (the strides above took the row's)");
    out.line("s_mov_b32 s10, s56");
    out.comment("the lookup tables and the masks");
    out.line(&format!("s_mov_b32 s32, {:#010x}", POSITIVE[0]));
    out.line(&format!("s_mov_b32 s33, {:#010x}", POSITIVE[1]));
    out.line(&format!("s_mov_b32 s34, {:#010x}", NEGATIVE[0]));
    out.line(&format!("s_mov_b32 s35, {:#010x}", NEGATIVE[1]));
    out.line("s_mov_b32 s37, 0x07070707");
    out.line("s_mov_b32 s38, 0x04040404");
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
    for q in 0..4 {
        let buffer = (q % 2) * SLAB_BYTES;
        out.comment(&format!("slab {q}: the wave's activation fragments"));
        for blk in 0..2 {
            for k in 0..2 {
                for i in 0..TM {
                    out.line(&format!(
                        "global_load_dwordx2 v[{}:{}], v{a_off}, s[{}:{}] offset:{}",
                        afrag(blk, k, i),
                        afrag(blk, k, i) + 1,
                        40 + 2 * i,
                        41 + 2 * i,
                        (blk * 2 + k) * TILE_BYTES
                    ));
                }
            }
        }
        queue.issue("a", 2 * 2 * TM);
        out.line(&format!("v_add_u32 v{a_off}, {}, v{a_off}", 4 * TILE_BYTES));
        queue.wait(&mut out, "raw");
        out.comment("the block's codes and scale, realigned by the slab's parity");
        let (odd, joined) = (format!(".Lodd{q}"), format!(".Ljoined{q}"));
        out.line("s_cmp_eq_u32 s29, 0");
        out.line(&format!("s_cbranch_scc0 {odd}"));
        for n in 0..4 {
            out.line(&format!(
                "v_alignbyte_b32 v{}, v{}, v{}, 2",
                code(n),
                raw(n + 1),
                raw(n)
            ));
        }
        out.line(&format!("v_cvt_f32_f16 v{t0}, v{}", raw(0)));
        out.line(&format!("s_branch {joined}"));
        out.label(&odd);
        for n in 0..4 {
            out.line(&format!("v_mov_b32 v{}, v{}", code(n), raw(n + 1)));
        }
        out.line(&format!("v_lshrrev_b32 v{t0}, 16, v{}", raw(0)));
        out.line(&format!("v_cvt_f32_f16 v{t0}, v{t0}"));
        out.label(&joined);
        out.comment(
            "the next slab's block: this step's next, or the next step's first (the last's again)",
        );
        let next = 36 * ((q + 1) % 4);
        if q == 3 {
            out.line("s_cmp_lt_u32 s27, s39");
            out.line("s_cselect_b32 s25, s23, 0");
            out.line(&format!("v_add_u32 v{w_off}, s25, v{w_off}"));
        }
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{w_off}, s[6:7] offset:{next}",
            raw(0),
            raw(3)
        ));
        out.line(&format!(
            "global_load_dword v{}, v{w_off}, s[6:7] offset:{}",
            raw(4),
            next + 16
        ));
        queue.issue("next raw", 2);
        out.comment("each nibble q as the E4M3 code of q - 8: values 0..7 the low nibbles of bytes 0..7, 8..15 of");
        out.comment(
            "bytes 8..15, 16..31 the high nibbles of the same; a piece is a lane's eight bytes",
        );
        for (half, w) in (0..2).flat_map(|half| (0..4).map(move |w| (half, w))) {
            // half 0 the low nibbles (matrix step 0), 1 the high (step 1); w the code dword; a nibble's low three
            // bits index both tables, its bit 3 picks the positive table's byte (selector `k + 4`) or the negative's
            // (`k`) in a third permute
            if half == 0 {
                out.line(&format!("v_and_b32 v{idx}, s37, v{}", code(w)));
            } else {
                out.line(&format!("v_lshrrev_b32 v{nibbles}, 4, v{}", code(w)));
                out.line(&format!("v_and_b32 v{idx}, s37, v{nibbles}"));
            }
            out.line(&format!("v_perm_b32 v{positive}, s33, s32, v{idx}"));
            out.line(&format!("v_perm_b32 v{negative}, s35, s34, v{idx}"));
            out.line(&format!(
                "v_lshrrev_b32 v{high}, {}, v{}",
                1 + 4 * half,
                code(w)
            ));
            out.line(&format!("v_and_or_b32 v{mask}, v{high}, s38, 0x03020100"));
            // matrix step `half`, the lane half `w / 2`, the dword `w % 2` of the piece
            out.line(&format!(
                "v_perm_b32 v{}, v{positive}, v{negative}, v{mask}",
                piece(4 * half + w)
            ));
        }
        for half in 0..2 {
            for lane_half in 0..2 {
                let first = piece(4 * half + 2 * lane_half);
                out.line(&format!(
                    "ds_store_b64 v{store_at}, v[{first}:{}] offset:{}",
                    first + 1,
                    buffer + half * 8 * 256 + lane_half * 128
                ));
            }
        }
        out.line(&format!("ds_store_b32 v{t1}, v{t0} offset:{buffer}"));
        out.line("s_wait_dscnt 0x0");
        out.line("s_barrier_signal -1");
        out.line("s_barrier_wait -1");
        queue.wait(&mut out, "a");
        for blk in 0..2 {
            out.comment(&format!(
                "block {blk}: its weight fragments and the rows' scales"
            ));
            for k in 0..2 {
                for j in 0..TN {
                    out.line(&format!(
                        "ds_load_b64 v[{}:{}], v{b_read} offset:{}",
                        bfrag(k, j),
                        bfrag(k, j) + 1,
                        buffer + (blk * 2 + k) * 8 * 256 + j * 256
                    ));
                }
            }
            for j in 0..TN {
                out.line(&format!(
                    "ds_load_b32 v{}, v{s_read} offset:{}",
                    scale(j),
                    buffer + blk * GROUP_ROWS * 4 + j * 64
                ));
            }
            out.line("s_wait_dscnt 0x0");
            for j in 0..TN {
                for i in 0..TM {
                    out.line(&format!(
                        "v_wmma_f32_16x16x16_fp8_fp8 v[{}:{}], v[{}:{}], v[{}:{}], 0",
                        temp(i),
                        temp(i) + 7,
                        afrag(blk, 0, i),
                        afrag(blk, 0, i) + 1,
                        bfrag(0, j),
                        bfrag(0, j) + 1
                    ));
                }
                for i in 0..TM {
                    out.line(&format!(
                        "v_wmma_f32_16x16x16_fp8_fp8 v[{0}:{1}], v[{2}:{3}], v[{4}:{5}], v[{0}:{1}]",
                        temp(i),
                        temp(i) + 7,
                        afrag(blk, 1, i),
                        afrag(blk, 1, i) + 1,
                        bfrag(1, j),
                        bfrag(1, j) + 1
                    ));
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
        }
        out.line("s_wait_dscnt 0x0");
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
            afrag(0, 0, 0) + 8 * i,
            afrag(0, 0, 0) + 8 * i + 3,
            64 * i
        ));
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v6, s[16:17] offset:{}",
            afrag(0, 0, 0) + 8 * i + 4,
            afrag(0, 0, 0) + 8 * i + 7,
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
                    afrag(0, 0, 0) + 8 * i + e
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
    mirror(&mut out, TM, TN, &acc, (t0, t1, idx));
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// **The mirror of a pair's partial** (the pair scaling series of 2026-12-12, `gemm_mxfp4::MIRROR_ARGUMENT`): where
/// `s[68:69]` names the peer's slot, the stored values of the real tokens (below `s70`'s low 31 bits) again at their
/// offsets in it, as `f32`, or under `gemm_mxfp4::MIRROR_BF16` rounded to BF16 (`exchange_bf16::round`) two bytes a
/// value at half the offset: the bytes the exchange's copy or pack would store. `v5` the lane's first token, `v7` its
/// row, `s11` the output's stride; `s71` holds the exec mask.
pub(crate) fn mirror(
    out: &mut Source,
    tm: usize,
    tn: usize,
    acc: &dyn Fn(usize, usize) -> usize,
    (address, token, rounded): (usize, usize, usize),
) {
    out.line("s_cmp_eq_u64 s[68:69], 0");
    out.line("s_cbranch_scc1 .Lnomirror");
    out.line("s_mov_b32 s71, exec_lo");
    out.line(&format!(
        "s_bitcmp1_b32 s70, {}",
        super::gemm_mxfp4::MIRROR_BF16_BIT
    ));
    out.line("s_cselect_b32 s72, 1, 0");
    out.line(&format!(
        "s_bitset0_b32 s70, {}",
        super::gemm_mxfp4::MIRROR_BF16_BIT
    ));
    for i in 0..tm {
        for e in 0..8 {
            // (every lane back before its token is computed: the last token's mask may have left none)
            out.line("s_mov_b32 exec_lo, s71");
            out.line(&format!("v_add_u32 v{token}, {}, v5", 16 * i + e));
            out.line(&format!("v_cmp_gt_u32 vcc_lo, s70, v{token}"));
            out.line("s_and_b32 exec_lo, s71, vcc_lo");
            out.line(&format!("v_mul_lo_u32 v{address}, s11, v{token}"));
            out.line(&format!("v_add_u32 v{address}, v7, v{address}"));
            out.line("s_cmp_eq_u32 s72, 0");
            out.line(&format!("s_cbranch_scc0 .Lmirror_bf16_{i}_{e}"));
            out.line(&format!("v_lshlrev_b32 v{address}, 2, v{address}"));
            for j in 0..tn {
                out.line(&format!(
                    "global_store_dword v{address}, v{}, s[68:69] offset:{}",
                    acc(i, j) + e,
                    64 * j
                ));
            }
            out.line(&format!("s_branch .Lmirrored_{i}_{e}"));
            out.label(&format!(".Lmirror_bf16_{i}_{e}"));
            out.line(&format!("v_lshlrev_b32 v{address}, 1, v{address}"));
            for j in 0..tn {
                super::exchange_bf16::round(out, acc(i, j) + e, rounded);
                out.line(&format!(
                    "global_store_d16_hi_b16 v{address}, v{rounded}, s[68:69] offset:{}",
                    32 * j
                ));
            }
            out.label(&format!(".Lmirrored_{i}_{e}"));
        }
    }
    out.line("s_mov_b32 exec_lo, s71");
    out.label(".Lnomirror");
}

/// **A split's fold**: the wave's sums stored at its part's place, the wave counted in at its row group's counter, and
/// the last of its parts to arrive loads every part's sums back in part order and adds them, `(acc_0 + acc_1) + acc_2`,
/// before the token's scale. One part skips it. Registers: `temp` 32 free from it, `t0`/`t1`/`zero` free.
pub(crate) fn split_fold(out: &mut Source, (temp, t0, t1, zero): (usize, usize, usize, usize)) {
    const ACC: usize = 8;
    out.line("s_cmp_gt_u32 s51, 1");
    out.line("s_cbranch_scc0 .Lwhole");
    out.comment(
        "s58 the wave's slot ((row group's token tile: the workgroup's number past its part) * 8 + wave), s[60:61] its counter, s[62:63] its part 0's sums",
    );
    out.line("s_lshl_b32 s58, s15, 3");
    out.line("s_add_u32 s58, s58, s28");
    out.line("s_lshl_b32 s59, s58, 2");
    out.line("s_add_u32 s60, s48, s59");
    out.line("s_addc_u32 s61, s49, 0");
    out.line("s_mul_i32 s59, s58, s51");
    out.line(&format!("s_mul_i32 s59, s59, {PARTIAL_BYTES}"));
    out.line(&format!("s_add_u32 s59, s59, {SPLIT_COUNTER_BYTES}"));
    out.line("s_add_u32 s62, s48, s59");
    out.line("s_addc_u32 s63, s49, 0");
    out.comment("this part's sums, unscaled");
    out.line(&format!("s_mul_i32 s59, s53, {PARTIAL_BYTES}"));
    out.line("s_add_u32 s64, s62, s59");
    out.line("s_addc_u32 s65, s63, 0");
    out.line(&format!("v_lshlrev_b32 v{t0}, 4, v1"));
    for quad in 0..32 {
        out.line(&format!(
            "global_store_dwordx4 v{t0}, v[{}:{}], s[64:65] offset:{} scope:SCOPE_DEV",
            ACC + 4 * quad,
            ACC + 4 * quad + 3,
            512 * quad
        ));
    }
    out.comment("published at device scope, then counted in by the wave's first lane");
    out.line("global_wb scope:SCOPE_DEV");
    out.line("s_wait_storecnt 0x0");
    out.line(&format!("v_mov_b32 v{zero}, 0"));
    out.line(&format!("v_mov_b32 v{t1}, 1"));
    out.line("s_mov_b32 s66, exec_lo");
    out.line("s_mov_b32 exec_lo, 1");
    out.line(&format!(
        "global_atomic_add_u32 v{t1}, v{zero}, v{t1}, s[60:61] th:TH_ATOMIC_RETURN scope:SCOPE_DEV"
    ));
    out.line("s_wait_loadcnt 0x0");
    out.line("s_mov_b32 exec_lo, s66");
    out.line(&format!("v_readfirstlane_b32 s67, v{t1}"));
    out.line("s_add_u32 s67, s67, 1");
    out.line("s_cmp_eq_u32 s67, s51");
    out.line("s_cbranch_scc1 .Llast_part");
    out.line("s_endpgm");
    out.label(".Llast_part");
    out.comment("an acquire at device scope; the counter back to zero for the next dispatch");
    out.line("global_inv scope:SCOPE_DEV");
    out.line("s_mov_b32 exec_lo, 1");
    out.line(&format!(
        "global_store_dword v{zero}, v{zero}, s[60:61] scope:SCOPE_DEV"
    ));
    out.line("s_mov_b32 exec_lo, s66");
    out.comment("part 0's sums, then each later part's added in part order");
    for quad in 0..32 {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{t0}, s[62:63] offset:{} scope:SCOPE_DEV",
            ACC + 4 * quad,
            ACC + 4 * quad + 3,
            512 * quad
        ));
    }
    for part in 1..MOST_PARTS {
        out.line(&format!("s_cmp_gt_u32 s51, {part}"));
        out.line("s_cbranch_scc0 .Lparts_added");
        out.line(&format!("s_add_u32 s62, s62, {PARTIAL_BYTES}"));
        out.line("s_addc_u32 s63, s63, 0");
        for round in 0..4 {
            for quad in 0..8 {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{t0}, s[62:63] offset:{} scope:SCOPE_DEV",
                    temp + 4 * quad,
                    temp + 4 * quad + 3,
                    512 * (8 * round + quad)
                ));
            }
            out.line("s_wait_loadcnt 0x0");
            for register in 0..32 {
                out.line(&format!(
                    "v_add_f32 v{0}, v{0}, v{1}",
                    ACC + 32 * round + register,
                    temp + register
                ));
            }
        }
    }
    out.label(".Lparts_added");
    out.line("s_wait_loadcnt 0x0");
    out.label(".Lwhole");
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

    /// **The lookup tables are the E4M3 codes of `q − 8`**, every nibble: mutation (a table byte swapped) fails it.
    #[test]
    fn the_tables_are_the_e4m3_codes_of_the_centred_nibbles() {
        for q in 0..16_u32 {
            let index = q & 7;
            let table = if q >= 8 { POSITIVE } else { NEGATIVE };
            let byte = (table[(index / 4) as usize] >> (8 * (index % 4))) & 0xff;
            assert_eq!(e4m3(byte as u8), f64::from(q as i32 - 8), "nibble {q}");
        }
    }

    /// **The decode's three permutes give every nibble its E4M3 code of `q − 8`** (2026-12-11): for every code byte of
    /// a dword (each of its two nibbles through each byte position), the program's operations, modelled as the
    /// instructions compute them (`v_perm_b32` picking byte `sel` of `{S0, S1}`, `S1` the low word), answer the tables'
    /// code. Mutation (the selector's shift off by one, or the two tables swapped in the last permute) fails it.
    #[test]
    fn the_three_permutes_decode_every_nibble() {
        let perm = |s0: u32, s1: u32, sel: u32| -> u32 {
            let bytes = (u64::from(s0) << 32) | u64::from(s1);
            (0..4)
                .map(|k| (((bytes >> (8 * ((sel >> (8 * k)) & 7))) & 0xff) as u32) << (8 * k))
                .sum()
        };
        let code_of = |q: u32| -> u32 {
            let table = if q >= 8 { POSITIVE } else { NEGATIVE };
            (table[((q & 7) / 4) as usize] >> (8 * ((q & 7) % 4))) & 0xff
        };
        for (low, high) in (0..16_u32).flat_map(|low| (0..16_u32).map(move |high| (low, high))) {
            for byte in 0..4 {
                let word = (low | high << 4) << (8 * byte) | 0x5a5a_5a5a & !(0xff << (8 * byte));
                for half in 0..2 {
                    let nibbles = if half == 0 { word } else { word >> 4 };
                    let index = nibbles & 0x0707_0707;
                    let positive = perm(POSITIVE[1], POSITIVE[0], index);
                    let negative = perm(NEGATIVE[1], NEGATIVE[0], index);
                    let select = ((word >> (1 + 4 * half)) & 0x0404_0404) | 0x0302_0100;
                    let codes = perm(positive, negative, select);
                    let q = if half == 0 { low } else { high };
                    assert_eq!(
                        (codes >> (8 * byte)) & 0xff,
                        code_of(q),
                        "{low} {high} {byte} {half}"
                    );
                }
            }
        }
    }

    /// The program stays within 256 vector registers and the declared group segment.
    #[test]
    fn the_program_assembles_within_its_registers() {
        let text = write();
        assert!(text.contains("v_wmma_f32_16x16x16_fp8_fp8"));
        assert!(!text.contains("v256"));
        assert!(text.contains("s_endpgm"));
    }
}
