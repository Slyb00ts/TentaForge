// =============================================================================
// File: gemma4.rs
// Description: Gemma 4's products on gfx1201 (ADR-0016 amendment of 2026-12-02, slice 5): the Q8 activation quantizer in blocks of 32 or 256, the file's Q4_0 matrices and Q6_K head against those blocks by v_dot4_i32_iu8, and the F16 projection as the exact f32 product; each one the CPU oracle's bits.
// Example: kernel-forge gemma4-product-q4-0 backends/amd/asm/gemma4_product_q4_0_gfx1201_v1.s
// =============================================================================

//! **The arithmetic is the CPU oracle's** (`tenta-backend-cpu`'s `encoder_int` and `dense_kernels`), so a row's
//! values are the CPU's bits on every card, alone and in any batch.
//!
//! - **The quantizer** (`gemma4-quantize`): one lane a run of 32 values. A block of `B` (32 or 256) has the largest
//!   magnitude `m` of its values (the bit patterns as unsigned integers: every finite value orders the same), its
//!   scale `m / 127` and its codes `clamp(rne(v · (127 / m)), −127, 127)`, both quotients by the IEEE division idiom;
//!   a block whose `m` is zero has scale `+0` and codes `0`. A block of 256 is eight lanes, their `m` the largest of
//!   the eight by `row_xmask`. Beside the codes and the scales it writes the sum of every sixteen codes, which the
//!   products subtract their weights' offsets with.
//! - **The `Q4_0` product** (`gemma4-product-q4-0`): one lane an output row, four tokens a workgroup. A block's
//!   integer is `Σ (n − 8) · q`, eight `v_dot4_i32_iu8` over the unsigned nibbles less eight times the block's code
//!   sum, exact in `i32`; then `p = f32(f32(d_w · d_a) · f32(I))`, the eight blocks of a 256-column step added from
//!   `+0` in ascending order, and the steps added from `+0` in ascending order: the CPU's `block_dot` and its loop.
//! - **The `Q6_K` product** (`gemma4-product-q6-k`): one lane an output row, four tokens a workgroup. A step's
//!   integer is `Σ_sub sc · (Σ c · q − 32 · Σ q)` over its sixteen sub-blocks, `c` the unsigned six-bit codes; then
//!   `f32(d_a · f32(d · f32(I)))`, the steps added from `+0` in ascending order.
//! - **The `F16` product** (`gemma4-product-f16`): one lane an output row, four tokens a workgroup; lane `l` of a
//!   row's sixteen accumulators sums the columns `≡ l (mod 16)` in ascending order as a separate multiply and add,
//!   then `(l, l + 8)`, `(l, l + 4)`, `(0, 2)` and `(1, 3)`, then the two: `dense_kernels::reduce`.
//!
//! Every program keeps single-precision denormals and fuses nothing the definition does not. A token past the
//! dispatch's last is computed over the last token's activations and never stored, so no program branches on how
//! many tokens a workgroup carries.

use super::sampling::divide_f32;
use crate::asm::Source;

/// Threads of the quantizer's workgroup.
pub const QUANTIZE_THREADS: u32 = 256;
/// Threads of a product's workgroup: one lane an output row.
pub const PRODUCT_THREADS: u32 = 64;
/// Tokens a product's workgroup carries.
pub const PRODUCT_TOKENS: u32 = 4;

/// `127.0` and `-127.0`.
const ONE_TWENTY_SEVEN: u32 = 0x42fe_0000;
const MINUS_ONE_TWENTY_SEVEN: u32 = 0xc2fe_0000;
/// The pattern of a binary32 infinity, the least of a non-finite magnitude's, and the quiet NaN a non-finite block's
/// scale takes (the CPU's `f32::NAN`).
const INFINITY: u32 = 0x7f80_0000;
const QUIET_NAN: u32 = 0x7fc0_0000;

/// **The Q8 activation quantizer** (see the module comment). Kernel arguments: the binary32 rows (`0x00`), the
/// codes (`0x08`), the scales (`0x10`, one a block), the sums of sixteen codes (`0x18`, `i32`), the runs of 32
/// (`0x20`, rows · K/32) and `log2(B / 32)` (`0x24`, 0 or 3).
pub fn quantize() -> String {
    let mut out = Source::new(
        "gemma4_quantize_gfx1201_v1.s",
        "Project-owned gfx1201 Q8 activation quantizer of Gemma 4's products (ADR-0016 amendment of 2026-12-02, slice 5): one lane a run of 32 binary32 values, a block of 32 or 256 (eight lanes, row_xmask), m the largest magnitude bit pattern, scale m / 127 and codes clamp(rne(v * (127 / m)), -127, 127) by the IEEE division, a block of m = 0 scale +0 and codes 0, a block holding a NaN or an infinity a NaN scale and codes 0, a NaN code (0 times an infinite 127 / m) 0, and the sums of every sixteen codes; the CPU oracle's quantise_rows bit for bit, denormals kept.",
    );
    out.comment(
        "s[4:5] values, s[6:7] codes, s[8:9] scales, s[10:11] sums, s12 runs, s13 log2(B / 32)",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_lshl_b32 s14, ttmp9, 8");
    out.line("v_add_nc_u32 v1, s14, v0");
    out.line("v_cmp_gt_u32 vcc_lo, s12, v1");
    out.line("s_and_saveexec_b32 s15, vcc_lo");
    out.line("s_cbranch_execz .Lq_end");
    out.line("v_lshlrev_b32 v2, 7, v1");
    for quad in 0..8 {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v2, s[4:5] offset:{}",
            8 + 4 * quad,
            11 + 4 * quad,
            16 * quad
        ));
    }
    out.line("s_wait_loadcnt 0x0");
    let (m, t, c127, d, rcp) = (40, 41, 42, 43, 44);
    let scratch = [45, 46, 47, 48, 49];
    let (sum_low, sum_high) = (50, 51);
    let codes = 52;
    let (p0, p1) = (60, 61);
    out.comment("m: the largest magnitude pattern of the run");
    out.line(&format!("v_mov_b32 v{m}, 0"));
    for element in 0..32 {
        out.line(&format!("v_and_b32 v{t}, 0x7fffffff, v{}", 8 + element));
        out.line(&format!("v_max_u32 v{m}, v{m}, v{t}"));
    }
    out.comment("a block of 256: the largest of its eight runs");
    out.line("s_cmp_eq_u32 s13, 0");
    out.line("s_cbranch_scc1 .Lq_single");
    for mask in [1, 2, 4] {
        out.line("s_nop 1");
        out.line(&format!(
            "v_max_u32_dpp v{m}, v{m}, v{m} row_xmask:{mask} row_mask:0xf bank_mask:0xf"
        ));
    }
    out.label(".Lq_single");
    out.line(&format!("v_mov_b32 v{c127}, {ONE_TWENTY_SEVEN:#010x}"));
    divide_f32(&mut out, d, m, c127, scratch);
    divide_f32(&mut out, rcp, c127, m, scratch);
    out.comment("s20: a block holding a NaN or an infinity (m at or above infinity's pattern): a NaN scale, no code");
    out.line(&format!("v_cmp_le_u32 vcc_lo, {INFINITY:#010x}, v{m}"));
    out.line("s_mov_b32 s20, vcc_lo");
    out.comment("s16: no code, a block of m = 0 or a non-finite one");
    out.line(&format!("v_cmp_eq_u32 vcc_lo, 0, v{m}"));
    out.line("s_or_b32 s16, vcc_lo, s20");
    out.line(&format!("s_mov_b32 s17, {MINUS_ONE_TWENTY_SEVEN:#010x}"));
    out.comment(
        "the clamp keeps a NaN (0 times an infinite 127/m), which converts to code 0 as the CPU's cast does",
    );
    for element in 0..32 {
        let v = 8 + element;
        out.line(&format!("v_mul_f32 v{v}, v{v}, v{rcp}"));
        out.line(&format!("v_rndne_f32 v{v}, v{v}"));
        out.line(&format!("v_maximum_f32 v{v}, v{v}, s17"));
        out.line(&format!(
            "v_minimum_f32 v{v}, v{v}, {ONE_TWENTY_SEVEN:#010x}"
        ));
        out.line(&format!("v_cvt_i32_f32 v{v}, v{v}"));
        out.line(&format!("v_cndmask_b32_e64 v{v}, v{v}, 0, s16"));
    }
    out.comment("the sums of the two sixteens");
    for (sum, first) in [(sum_low, 8), (sum_high, 24)] {
        out.line(&format!("v_add_nc_u32 v{sum}, v{first}, v{}", first + 1));
        for element in 2..16 {
            out.line(&format!(
                "v_add_nc_u32 v{sum}, v{sum}, v{}",
                first + element
            ));
        }
    }
    for word in 0..8 {
        let first = 8 + 4 * word;
        out.line(&format!(
            "v_perm_b32 v{p0}, v{}, v{first}, 0x0c0c0400",
            first + 1
        ));
        out.line(&format!(
            "v_perm_b32 v{p1}, v{}, v{}, 0x04000c0c",
            first + 3,
            first + 2
        ));
        out.line(&format!("v_or_b32 v{}, v{p0}, v{p1}", codes + word));
    }
    out.line(&format!("v_cndmask_b32_e64 v{d}, v{d}, 0, s16"));
    out.line(&format!(
        "v_cndmask_b32_e64 v{d}, v{d}, {QUIET_NAN:#010x}, s20"
    ));
    out.line("v_lshlrev_b32 v3, 5, v1");
    out.line(&format!(
        "global_store_dwordx4 v3, v[{}:{}], s[6:7]",
        codes,
        codes + 3
    ));
    out.line(&format!(
        "global_store_dwordx4 v3, v[{}:{}], s[6:7] offset:16",
        codes + 4,
        codes + 7
    ));
    out.line("v_lshlrev_b32 v4, 3, v1");
    out.line(&format!(
        "global_store_dwordx2 v4, v[{sum_low}:{sum_high}], s[10:11]"
    ));
    out.comment("the block's first run writes its scale");
    out.line("s_lshl_b32 s18, 1, s13");
    out.line("s_sub_u32 s18, s18, 1");
    out.line("v_and_b32 v5, s18, v1");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v5");
    out.line("s_and_saveexec_b32 s19, vcc_lo");
    out.line("s_cbranch_execz .Lq_end");
    out.line("v_lshrrev_b32 v5, s13, v1");
    out.line("v_lshlrev_b32 v5, 2, v5");
    out.line(&format!("global_store_dword v5, v{d}, s[8:9]"));
    out.label(".Lq_end");
    out.line("s_endpgm");
    out.finish()
}

/// The scalar registers every product shares.
mod sgpr {
    /// `out`, `weights` (or the `F16` plane), `codes` (or the binary32 rows), `scales`, `sums`.
    pub const OUT: u32 = 4;
    pub const WEIGHTS: u32 = 6;
    pub const CODES: u32 = 8;
    pub const SCALES: u32 = 10;
    pub const SUMS: u32 = 12;
    /// `O`, `K`, the tokens, the output row stride and `log2` of the token tiles.
    pub const ROWS: u32 = 14;
    pub const K: u32 = 15;
    pub const TOKENS: u32 = 16;
    pub const LDO: u32 = 17;
    pub const SHIFT: u32 = 18;
    /// The workgroup's first token and its tile of rows.
    pub const FIRST: u32 = 20;
    pub const TILE: u32 = 21;
    /// The steps of a row and the step walked.
    pub const STEPS: u32 = 22;
    pub const STEP: u32 = 23;
    /// The four tokens' indices, the last token's in place of one past it.
    pub const TOKEN: u32 = 24;
    pub const T0: u32 = 28;
    pub const T1: u32 = 29;
    pub const T2: u32 = 30;
    pub const T3: u32 = 31;
    /// The activation bank: up to 32 code dwords, then scales and sums.
    pub const BANK: u32 = 36;
    pub const BANK_SCALES: u32 = 68;
    pub const BANK_SUMS: u32 = 72;
}

/// The arguments every product reads: `out` 0x00, `weights` 0x08, `codes` 0x10, `scales` 0x18, `sums` 0x20, `O`
/// 0x28, `K` 0x2c, tokens 0x30, output row stride 0x34, `log2` of the token tiles 0x38.
fn product_prologue(out: &mut Source) {
    use sgpr::*;
    out.line(&format!("s_load_dwordx8 s[{OUT}:{}], s[0:1], 0x0", OUT + 7));
    out.line(&format!(
        "s_load_dwordx4 s[{SUMS}:{}], s[0:1], 0x20",
        SUMS + 3
    ));
    out.line(&format!(
        "s_load_dwordx4 s[{TOKENS}:{}], s[0:1], 0x30",
        TOKENS + 3
    ));
    out.line("s_wait_kmcnt 0x0");
    out.comment("the workgroup's token tile (low bits) and row tile");
    out.line(&format!("s_lshl_b32 s{T0}, 1, s{SHIFT}"));
    out.line(&format!("s_sub_u32 s{T0}, s{T0}, 1"));
    out.line(&format!("s_and_b32 s{FIRST}, ttmp9, s{T0}"));
    out.line(&format!("s_lshl_b32 s{FIRST}, s{FIRST}, 2"));
    out.line(&format!("s_lshr_b32 s{TILE}, ttmp9, s{SHIFT}"));
    out.line(&format!("s_cmp_ge_u32 s{FIRST}, s{TOKENS}"));
    out.line("s_cbranch_scc1 .Lp_end");
    out.comment("each token of the tile, the last token where the tile runs past it");
    out.line(&format!("s_sub_u32 s{T1}, s{TOKENS}, 1"));
    for t in 0..PRODUCT_TOKENS {
        out.line(&format!("s_add_u32 s{}, s{FIRST}, {t}", TOKEN + t));
        out.line(&format!("s_min_u32 s{0}, s{0}, s{T1}", TOKEN + t));
    }
    out.comment("v1: this lane's output row");
    out.line(&format!("s_lshl_b32 s{T0}, s{TILE}, 6"));
    out.line(&format!("v_add_nc_u32 v1, s{T0}, v0"));
    out.line(&format!("v_cmp_gt_u32 vcc_lo, s{ROWS}, v1"));
    out.line("s_and_saveexec_b32 s19, vcc_lo");
    out.line("s_cbranch_execz .Lp_end");
}

/// Stores the tile's tokens' sums from `v[sums + t]`, a token past the dispatch's last not at all.
fn product_store(out: &mut Source, sums: u32) {
    use sgpr::*;
    out.comment("each stored token's sum at token · ldo + row");
    for t in 0..PRODUCT_TOKENS {
        out.line(&format!("s_add_u32 s{T0}, s{FIRST}, {t}"));
        out.line(&format!("s_cmp_ge_u32 s{T0}, s{TOKENS}"));
        out.line("s_cbranch_scc1 .Lp_end");
        out.line(&format!("s_mul_i32 s{T0}, s{T0}, s{LDO}"));
        out.line(&format!("v_add_nc_u32 v3, s{T0}, v1"));
        out.line("v_lshlrev_b32 v3, 2, v3");
        out.line(&format!(
            "global_store_dword v3, v{}, s[{OUT}:{}]",
            sums + t,
            OUT + 1
        ));
    }
    out.label(".Lp_end");
    out.line("s_endpgm");
}

/// **The `Q4_0` product** (see the module comment): `out[t][o] = Σ_steps Σ_blocks f32(d_w · d_a) · I`, the file's
/// row-major 18-byte blocks (a row `K/32 · 18` bytes, every step of 144 bytes 16-byte aligned) against the
/// quantizer's blocks of 32.
pub fn product_q4_0() -> String {
    use sgpr::*;
    let mut out = Source::new(
        "gemma4_product_q4_0_gfx1201_v1.s",
        "Project-owned gfx1201 Q4_0 product of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one lane an output row of the file's row-major Q4_0 blocks, four tokens a workgroup, a block's integer the unsigned nibbles' v_dot4_i32_iu8 against the Q8 codes less eight times their sum, f32(f32(d_w * d_a) * f32(I)) added from +0 over a step's eight blocks in ascending order and the steps from +0 in ascending order: the CPU oracle's integer product bit for bit, denormals kept.",
    );
    product_prologue(&mut out);
    // v2: the lane's byte offset of the step it walks; v[4:39] a step's 144 bytes; v[40:47] the eight blocks'
    // scales; v[48:111] the eight blocks' low then high nibble dwords; v[112:115] the totals, v[116:119] a step's sums
    let (raw, scales, nibbles, totals, partial) = (4, 40, 48, 112, 116);
    let (integer, product) = (120, 121);
    out.comment("v2: the row's byte offset, K/32 * 18 a row");
    out.line(&format!("s_lshr_b32 s{STEPS}, s{K}, 8"));
    out.line(&format!("s_mul_i32 s{T0}, s{STEPS}, 144"));
    out.line(&format!("v_mul_u32_u24 v2, s{T0}, v1"));
    for t in 0..PRODUCT_TOKENS {
        out.line(&format!("v_mov_b32 v{}, 0", totals + t));
    }
    out.line(&format!("s_mov_b32 s{STEP}, 0"));
    out.label(".Lq4_step");
    for quad in 0..9 {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v2, s[{WEIGHTS}:{}] offset:{}",
            raw + 4 * quad,
            raw + 4 * quad + 3,
            WEIGHTS + 1,
            16 * quad
        ));
    }
    out.line("s_wait_loadcnt 0x0");
    out.comment(
        "the eight blocks: scale, then the sixteen code bytes as low and high nibble dwords",
    );
    for block in 0..8_u32 {
        let first = 9 * block / 2;
        let scale = scales + block;
        if block % 2 == 0 {
            out.line(&format!("v_cvt_f32_f16 v{scale}, v{}", raw + first));
        } else {
            out.line(&format!("v_lshrrev_b32 v{integer}, 16, v{}", raw + first));
            out.line(&format!("v_cvt_f32_f16 v{scale}, v{integer}"));
        }
        for k in 0..4 {
            let bytes = integer;
            if block % 2 == 0 {
                out.line(&format!(
                    "v_alignbyte_b32 v{bytes}, v{}, v{}, 2",
                    raw + first + k + 1,
                    raw + first + k
                ));
            } else {
                out.line(&format!("v_mov_b32 v{bytes}, v{}", raw + first + 1 + k));
            }
            let low = nibbles + 8 * block + k;
            out.line(&format!("v_and_b32 v{low}, 0x0f0f0f0f, v{bytes}"));
            out.line(&format!("v_lshrrev_b32 v{bytes}, 4, v{bytes}"));
            out.line(&format!("v_and_b32 v{}, 0x0f0f0f0f, v{bytes}", low + 4));
        }
    }
    for t in 0..PRODUCT_TOKENS {
        out.comment(&format!("token {t} of the tile"));
        out.line(&format!("v_mov_b32 v{}, 0", partial + t));
        for half in 0..2_u32 {
            // codes: token · K + step · 256 + half · 128; scales and sums: their runs' word offsets
            out.line(&format!("s_mul_i32 s{T1}, s{}, s{K}", TOKEN + t));
            out.line(&format!("s_lshl_b32 s{T2}, s{STEP}, 8"));
            out.line(&format!("s_add_u32 s{T1}, s{T1}, s{T2}"));
            out.line(&format!(
                "s_load_dwordx16 s[{BANK}:{}], s[{CODES}:{}], s{T1} offset:{}",
                BANK + 15,
                CODES + 1,
                128 * half
            ));
            out.line(&format!(
                "s_load_dwordx16 s[{}:{}], s[{CODES}:{}], s{T1} offset:{}",
                BANK + 16,
                BANK + 31,
                CODES + 1,
                128 * half + 64
            ));
            out.line(&format!("s_lshr_b32 s{T2}, s{T1}, 3"));
            out.line(&format!(
                "s_load_dwordx4 s[{BANK_SCALES}:{}], s[{SCALES}:{}], s{T2} offset:{}",
                BANK_SCALES + 3,
                SCALES + 1,
                16 * half
            ));
            out.line(&format!("s_lshr_b32 s{T2}, s{T1}, 2"));
            out.line(&format!(
                "s_load_dwordx8 s[{BANK_SUMS}:{}], s[{SUMS}:{}], s{T2} offset:{}",
                BANK_SUMS + 7,
                SUMS + 1,
                32 * half
            ));
            out.line("s_wait_kmcnt 0x0");
            for within in 0..4_u32 {
                let block = 4 * half + within;
                for k in 0..8_u32 {
                    let carry = if k == 0 {
                        "0".to_string()
                    } else {
                        format!("v{integer}")
                    };
                    let nibble = nibbles + 8 * block + k;
                    out.line(&format!(
                        "v_dot4_i32_iu8 v{integer}, v{nibble}, s{}, {carry} neg_lo:[0,1,0]",
                        BANK + 8 * within + k
                    ));
                }
                out.line(&format!(
                    "s_add_u32 s{T3}, s{}, s{}",
                    BANK_SUMS + 2 * within,
                    BANK_SUMS + 2 * within + 1
                ));
                out.line(&format!("s_lshl_b32 s{T3}, s{T3}, 3"));
                out.line(&format!("v_subrev_nc_u32 v{integer}, s{T3}, v{integer}"));
                out.line(&format!("v_cvt_f32_i32 v{integer}, v{integer}"));
                out.line(&format!(
                    "v_mul_f32 v{product}, s{}, v{}",
                    BANK_SCALES + within,
                    scales + block
                ));
                out.line(&format!("v_mul_f32 v{integer}, v{product}, v{integer}"));
                out.line(&format!("v_add_f32 v{0}, v{0}, v{integer}", partial + t));
            }
        }
        out.line(&format!(
            "v_add_f32 v{0}, v{0}, v{1}",
            totals + t,
            partial + t
        ));
    }
    out.line("v_add_nc_u32 v2, 144, v2");
    out.line(&format!("s_add_u32 s{STEP}, s{STEP}, 1"));
    out.line(&format!("s_cmp_lt_u32 s{STEP}, s{STEPS}"));
    out.line("s_cbranch_scc1 .Lq4_step");
    product_store(&mut out, totals);
    out.finish()
}

/// **The `Q6_K` product** (see the module comment): the file's row-major 210-byte blocks (a row `K/256 · 210`
/// bytes; a step read as 52 dwords from its dword below and its last four bytes as two halves at its own address, so
/// nothing past a plane's last row is read)
/// against the quantizer's blocks of 256.
pub fn product_q6_k() -> String {
    use sgpr::*;
    let mut out = Source::new(
        "gemma4_product_q6_k_gfx1201_v1.s",
        "Project-owned gfx1201 Q6_K product of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one lane an output row of the file's row-major Q6_K blocks, four tokens a workgroup, a step's integer sum_sub sc * (v_dot4_i32_iu8 of the unsigned six-bit codes and the Q8 codes less 32 times their sum), f32(d_a * f32(d * f32(I))) added from +0 over the steps in ascending order: the CPU oracle's integer product bit for bit, denormals kept.",
    );
    product_prologue(&mut out);
    // v2: the lane's byte offset of the step; v3 store scratch; v4: the step's misalignment; v[8:60] the step's 53
    // dwords (realigned in place: ql 0..31, qh 32..47, scales 48..51; 52 read only for a misaligned step's 51); v[64:127] the 256 codes
    // as 64 dwords; v[128:143] the sixteen scales; v144 d; v[148:151] the totals; v152.. scratch
    let (raw, codes, subscales, d, totals) = (8, 64, 128, 144, 148);
    let (integer, sub, low, high) = (152, 153, 154, 155);
    out.comment("v2: the row's byte offset, K/256 * 210 a row");
    out.line(&format!("s_lshr_b32 s{STEPS}, s{K}, 8"));
    out.line(&format!("s_mul_i32 s{T0}, s{STEPS}, 210"));
    out.line(&format!("v_mul_u32_u24 v2, s{T0}, v1"));
    for t in 0..PRODUCT_TOKENS {
        out.line(&format!("v_mov_b32 v{}, 0", totals + t));
    }
    out.line(&format!("s_mov_b32 s{STEP}, 0"));
    out.label(".Lq6_step");
    out.line("v_and_b32 v4, 3, v2");
    out.line("v_sub_nc_u32 v5, v2, v4");
    for quad in 0..13 {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v5, s[{WEIGHTS}:{}] offset:{}",
            raw + 4 * quad,
            raw + 4 * quad + 3,
            WEIGHTS + 1,
            16 * quad
        ));
    }
    // the step's last four bytes as two halves read at the step's own address, within the row's 210 bytes
    out.line(&format!(
        "global_load_u16 v{}, v2, s[{WEIGHTS}:{}] offset:206",
        raw + 52,
        WEIGHTS + 1
    ));
    out.line(&format!(
        "global_load_u16 v{integer}, v2, s[{WEIGHTS}:{}] offset:208",
        WEIGHTS + 1
    ));
    out.line("s_wait_loadcnt 0x0");
    out.comment("d; the dword at 208 of a misaligned step is bytes 206..210 of the step");
    out.line(&format!("v_cvt_f32_f16 v{d}, v{integer}"));
    out.line(&format!(
        "v_lshl_or_b32 v{0}, v{integer}, 16, v{0}",
        raw + 52
    ));
    out.comment("realigned in place, ascending");
    for word in 0..52 {
        out.line(&format!(
            "v_alignbyte_b32 v{0}, v{1}, v{0}, v4",
            raw + word,
            raw + word + 1
        ));
    }
    out.comment("the sixteen signed scales");
    for index in 0..16 {
        out.line(&format!(
            "v_bfe_i32 v{}, v{}, {}, 8",
            subscales + index,
            raw + 48 + index / 4,
            8 * (index % 4)
        ));
    }
    out.comment("the codes: (ql nibble) | (qh pair << 4), element order of ggml's Q6_K");
    for half in 0..2_u32 {
        for j in 0..8_u32 {
            let a = raw + 16 * half + j;
            let b = raw + 16 * half + 8 + j;
            let c = raw + 32 + 8 * half + j;
            for (offset, source, nibble_shift, pair_shift) in [
                (0_u32, a, 0, 0),
                (32, b, 0, 2),
                (64, a, 4, 4),
                (96, b, 4, 6),
            ] {
                let target = codes + 32 * half + offset / 4 + j;
                if nibble_shift == 0 {
                    out.line(&format!("v_and_b32 v{low}, 0x0f0f0f0f, v{source}"));
                } else {
                    out.line(&format!("v_lshrrev_b32 v{low}, 4, v{source}"));
                    out.line(&format!("v_and_b32 v{low}, 0x0f0f0f0f, v{low}"));
                }
                if pair_shift == 0 {
                    out.line(&format!("v_and_b32 v{high}, 0x03030303, v{c}"));
                } else {
                    out.line(&format!("v_lshrrev_b32 v{high}, {pair_shift}, v{c}"));
                    out.line(&format!("v_and_b32 v{high}, 0x03030303, v{high}"));
                }
                out.line(&format!("v_lshl_or_b32 v{target}, v{high}, 4, v{low}"));
            }
        }
    }
    for t in 0..PRODUCT_TOKENS {
        out.comment(&format!("token {t} of the tile"));
        for half in 0..2_u32 {
            // codes: token · K + step · 256 + half · 128; the scale: token · K/256 + step; sums: K/16 a token
            out.line(&format!("s_mul_i32 s{T1}, s{}, s{K}", TOKEN + t));
            out.line(&format!("s_lshl_b32 s{T2}, s{STEP}, 8"));
            out.line(&format!("s_add_u32 s{T1}, s{T1}, s{T2}"));
            out.line(&format!(
                "s_load_dwordx16 s[{BANK}:{}], s[{CODES}:{}], s{T1} offset:{}",
                BANK + 15,
                CODES + 1,
                128 * half
            ));
            out.line(&format!(
                "s_load_dwordx16 s[{}:{}], s[{CODES}:{}], s{T1} offset:{}",
                BANK + 16,
                BANK + 31,
                CODES + 1,
                128 * half + 64
            ));
            if half == 0 {
                out.line(&format!("s_lshr_b32 s{T2}, s{T1}, 6"));
                out.line(&format!(
                    "s_load_dword s{BANK_SCALES}, s[{SCALES}:{}], s{T2}",
                    SCALES + 1
                ));
            }
            out.line(&format!("s_lshr_b32 s{T2}, s{T1}, 2"));
            out.line(&format!(
                "s_load_dwordx8 s[{BANK_SUMS}:{}], s[{SUMS}:{}], s{T2} offset:{}",
                BANK_SUMS + 7,
                SUMS + 1,
                32 * half
            ));
            out.line("s_wait_kmcnt 0x0");
            for within in 0..8_u32 {
                let group = 8 * half + within;
                for i in 0..4_u32 {
                    let carry = if i == 0 {
                        "0".to_string()
                    } else {
                        format!("v{sub}")
                    };
                    out.line(&format!(
                        "v_dot4_i32_iu8 v{sub}, v{}, s{}, {carry} neg_lo:[0,1,0]",
                        codes + 4 * group + i,
                        BANK + 4 * within + i
                    ));
                }
                out.line(&format!("s_lshl_b32 s{T3}, s{}, 5", BANK_SUMS + within));
                out.line(&format!("v_subrev_nc_u32 v{sub}, s{T3}, v{sub}"));
                if group == 0 {
                    out.line(&format!(
                        "v_mul_i32_i24 v{integer}, v{}, v{sub}",
                        subscales + group
                    ));
                } else {
                    out.line(&format!(
                        "v_mad_i32_i24 v{integer}, v{}, v{sub}, v{integer}",
                        subscales + group
                    ));
                }
            }
        }
        out.line(&format!("v_cvt_f32_i32 v{integer}, v{integer}"));
        out.line(&format!("v_mul_f32 v{integer}, v{d}, v{integer}"));
        out.line(&format!("v_mul_f32 v{integer}, s{BANK_SCALES}, v{integer}"));
        out.line(&format!("v_add_f32 v{0}, v{0}, v{integer}", totals + t));
    }
    out.line("v_add_nc_u32 v2, 210, v2");
    out.line(&format!("s_add_u32 s{STEP}, s{STEP}, 1"));
    out.line(&format!("s_cmp_lt_u32 s{STEP}, s{STEPS}"));
    out.line("s_cbranch_scc1 .Lq6_step");
    product_store(&mut out, totals);
    out.finish()
}

/// **The `F16` product, exact** (see the module comment): the plane's rows of `K` halves against binary32 rows
/// (the `codes` argument), sixteen columns a step. The `scales` and `sums` arguments are not read.
pub fn product_f16() -> String {
    use sgpr::*;
    let mut out = Source::new(
        "gemma4_product_f16_gfx1201_v1.s",
        "Project-owned gfx1201 exact F16 product of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one lane an output row of half-precision weights, four tokens a workgroup, sixteen accumulators a token summing the columns congruent to their lane modulo 16 in ascending order as a separate multiply and add, then the fixed tree (l + 8, l + 4, then 0 + 2 and 1 + 3, then the two): the CPU oracle's dense product bit for bit, denormals kept.",
    );
    product_prologue(&mut out);
    // v2: the lane's byte offset of its row's chunk; v[4:11] a chunk's sixteen halves; v[12:27] as binary32;
    // v[28:91] four tokens' sixteen accumulators; v92 the product; v[96:99] the sums
    let (raw, weights, accumulators, product, sums) = (4, 12, 28, 92, 96);
    out.comment("v2: the row's byte offset, 2K a row");
    out.line(&format!("s_lshr_b32 s{STEPS}, s{K}, 4"));
    out.line(&format!("s_lshl_b32 s{T0}, s{K}, 1"));
    out.line(&format!("v_mul_u32_u24 v2, s{T0}, v1"));
    for index in 0..(16 * PRODUCT_TOKENS) {
        out.line(&format!("v_mov_b32 v{}, 0", accumulators + index));
    }
    out.line(&format!("s_mov_b32 s{STEP}, 0"));
    out.label(".Lf16_step");
    out.line(&format!(
        "global_load_dwordx4 v[{raw}:{}], v2, s[{WEIGHTS}:{}]",
        raw + 3,
        WEIGHTS + 1
    ));
    out.line(&format!(
        "global_load_dwordx4 v[{}:{}], v2, s[{WEIGHTS}:{}] offset:16",
        raw + 4,
        raw + 7,
        WEIGHTS + 1
    ));
    out.line("s_wait_loadcnt 0x0");
    for word in 0..8 {
        out.line(&format!(
            "v_cvt_f32_f16 v{}, v{}",
            weights + 2 * word,
            raw + word
        ));
        out.line(&format!("v_lshrrev_b32 v{0}, 16, v{0}", raw + word));
        out.line(&format!(
            "v_cvt_f32_f16 v{}, v{}",
            weights + 2 * word + 1,
            raw + word
        ));
    }
    for t in 0..PRODUCT_TOKENS {
        // the token's sixteen values at (token · K + step · 16) · 4
        out.line(&format!("s_mul_i32 s{T1}, s{}, s{K}", TOKEN + t));
        out.line(&format!("s_lshl_b32 s{T2}, s{STEP}, 4"));
        out.line(&format!("s_add_u32 s{T1}, s{T1}, s{T2}"));
        out.line(&format!("s_lshl_b32 s{T1}, s{T1}, 2"));
        out.line(&format!(
            "s_load_dwordx16 s[{BANK}:{}], s[{CODES}:{}], s{T1}",
            BANK + 15,
            CODES + 1
        ));
        out.line("s_wait_kmcnt 0x0");
        for lane in 0..16 {
            let accumulator = accumulators + 16 * t + lane;
            out.line(&format!(
                "v_mul_f32 v{product}, s{}, v{}",
                BANK + lane,
                weights + lane
            ));
            out.line(&format!(
                "v_add_f32 v{accumulator}, v{accumulator}, v{product}"
            ));
        }
    }
    out.line("v_add_nc_u32 v2, 32, v2");
    out.line(&format!("s_add_u32 s{STEP}, s{STEP}, 1"));
    out.line(&format!("s_cmp_lt_u32 s{STEP}, s{STEPS}"));
    out.line("s_cbranch_scc1 .Lf16_step");
    out.comment("the fixed tree of each token's sixteen");
    for t in 0..PRODUCT_TOKENS {
        let a = accumulators + 16 * t;
        for i in 0..8 {
            out.line(&format!("v_add_f32 v{}, v{}, v{}", a + i, a + i, a + i + 8));
        }
        for i in 0..4 {
            out.line(&format!("v_add_f32 v{}, v{}, v{}", a + i, a + i, a + i + 4));
        }
        out.line(&format!("v_add_f32 v{a}, v{a}, v{}", a + 2));
        out.line(&format!("v_add_f32 v{}, v{}, v{}", a + 1, a + 1, a + 3));
        out.line(&format!("v_add_f32 v{}, v{a}, v{}", sums + t, a + 1));
    }
    product_store(&mut out, sums);
    out.finish()
}

/// Threads of the norm's workgroup: one segment a workgroup.
pub const NORM_THREADS: u32 = 256;
/// The widest segment the norm takes: eight values a lane.
pub const NORM_WIDEST: u32 = 2048;
/// Threads of the GELU gate's workgroup: one value a lane.
pub const GELU_THREADS: u32 = 256;

fn barrier(out: &mut Source) {
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
}

/// **The root-mean-square norm of segments** (Gemma 4's four sandwich norms, its query, key and value head norms,
/// the per-layer input norm and the final norm), in the card's own reduction order: lane `l` of the workgroup squares
/// and adds its values `l, l + 256, …` in ascending order, each wave adds its lanes by the xor butterfly of
/// `ds_swizzle`, and every lane adds the eight waves' sums as `((0+1)+(2+3))+((4+5)+(6+7))`; then
/// `r = 1 / sqrt(sum / W + ε)` (the division IEEE's, the root `v_sqrt_f32`'s) and each value `(x · r) · w` (`x · r`
/// where no weight is given). Under the add flag the result is added into the output (`h += norm(x) · w`); where a
/// scale is given the output is then multiplied by it (`layer_output_scale`). Kernel arguments: the output (`0x00`),
/// the input (`0x08`), the weight of `W` values or 0 (`0x10`), the scale's address or 0 (`0x18`), the segments
/// (`0x20`), `W` (`0x24`, a multiple of 256 up to 2,048), ε's bits (`0x28`), the flags (`0x2c`, bit 0 add) and `W`
/// as binary32 (`0x30`).
pub fn norm() -> String {
    let mut out = Source::new(
        "gemma4_norm_gfx1201_v1.s",
        "Project-owned gfx1201 root-mean-square norm of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one workgroup a segment of W values (a multiple of 256 up to 2048), each lane's squares in ascending order, the wave's by the ds_swizzle xor butterfly, the eight waves' by a fixed tree, r = 1 / sqrt(sum / W + eps) by the IEEE division over v_sqrt_f32, (x * r) * w or x * r, written or added into the output, then multiplied by a scale where one is given; denormals kept.",
    );
    out.comment("s[4:5] out, s[6:7] x, s[8:9] weight, s[10:11] scale, s12 segments, s13 W, s14 eps, s15 flags, s16 W as f32");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_load_dword s16, s[0:1], 0x30");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_cmp_ge_u32 ttmp9, s12");
    out.line("s_cbranch_scc1 .Ln_end");
    out.comment("v1: the lane's first element; v2 its byte offset in the segment's rows");
    out.line("s_mul_i32 s17, ttmp9, s13");
    out.line("v_add_nc_u32 v1, s17, v0");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("s_lshr_b32 s18, s13, 8");
    // v[8:15] the lane's values, v[16:23] its weights; v24 the squares' sum, v25 scratch
    let (values, weights, sum, scratch) = (8, 16, 24, 25);
    out.line(&format!("v_mov_b32 v{sum}, 0"));
    for j in 0..(NORM_WIDEST / NORM_THREADS) {
        let value = values + j;
        out.line(&format!("s_cmp_ge_u32 {j}, s18"));
        out.line(&format!("s_cbranch_scc1 .Ln_loaded{j}"));
        out.line(&format!(
            "global_load_dword v{value}, v2, s[6:7] offset:{}",
            1024 * j
        ));
        out.line("s_wait_loadcnt 0x0");
        out.line(&format!("v_mul_f32 v{scratch}, v{value}, v{value}"));
        out.line(&format!("v_add_f32 v{sum}, v{sum}, v{scratch}"));
        out.label(&format!(".Ln_loaded{j}"));
    }
    out.comment("the wave's sum by the xor butterfly, every lane the same value");
    for mask in [1, 2, 4, 8, 16] {
        out.line(&format!(
            "ds_swizzle_b32 v{scratch}, v{sum} offset:swizzle(SWAP,{mask})"
        ));
        out.line("s_wait_dscnt 0x0");
        out.line(&format!("v_add_f32 v{sum}, v{sum}, v{scratch}"));
    }
    out.comment("the eight waves' sums through the group segment, added by the fixed tree");
    out.line("v_lshrrev_b32 v3, 5, v0");
    out.line("v_and_b32 v4, 31, v0");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v4");
    out.line("s_and_saveexec_b32 s19, vcc_lo");
    out.line("v_lshlrev_b32 v3, 2, v3");
    out.line(&format!("ds_store_b32 v3, v{sum}"));
    out.line("s_mov_b32 exec_lo, s19");
    barrier(&mut out);
    out.line("v_mov_b32 v3, 0");
    for wave in 0..8 {
        out.line(&format!(
            "ds_load_b32 v{}, v3 offset:{}",
            26 + wave,
            4 * wave
        ));
    }
    out.line("s_wait_dscnt 0x0");
    out.line("v_add_f32 v26, v26, v27");
    out.line("v_add_f32 v28, v28, v29");
    out.line("v_add_f32 v30, v30, v31");
    out.line("v_add_f32 v32, v32, v33");
    out.line("v_add_f32 v26, v26, v28");
    out.line("v_add_f32 v30, v30, v32");
    out.line(&format!("v_add_f32 v{sum}, v26, v30"));
    out.comment("r = 1 / sqrt(sum / W + eps)");
    out.line("v_mov_b32 v26, s16");
    divide_f32(&mut out, 27, sum, 26, [40, 41, 42, 43, 44]);
    out.line("v_add_f32 v27, s14, v27");
    out.line("v_sqrt_f32 v27, v27");
    out.line("v_mov_b32 v26, 1.0");
    // v28: r
    divide_f32(&mut out, 28, 26, 27, [40, 41, 42, 43, 44]);
    out.line("s_cmp_eq_u64 s[10:11], 0");
    out.line("s_cselect_b32 s20, 0, 1");
    out.line("s_cmp_eq_u64 s[10:11], 0");
    out.line("s_cbranch_scc1 .Ln_no_scale");
    out.line("s_load_dword s21, s[10:11], 0x0");
    out.line("s_wait_kmcnt 0x0");
    out.label(".Ln_no_scale");
    out.comment("v29: the weight's byte offset (the lane's place in the segment)");
    out.line("v_lshlrev_b32 v29, 2, v0");
    for j in 0..(NORM_WIDEST / NORM_THREADS) {
        let (value, weight) = (values + j, weights + j);
        out.line(&format!("s_cmp_ge_u32 {j}, s18"));
        out.line(&format!("s_cbranch_scc1 .Ln_done{j}"));
        out.line(&format!("v_mul_f32 v{value}, v{value}, v28"));
        out.line("s_cmp_eq_u64 s[8:9], 0");
        out.line(&format!("s_cbranch_scc1 .Ln_unweighted{j}"));
        out.line(&format!(
            "global_load_dword v{weight}, v29, s[8:9] offset:{}",
            1024 * j
        ));
        out.line("s_wait_loadcnt 0x0");
        out.line(&format!("v_mul_f32 v{value}, v{value}, v{weight}"));
        out.label(&format!(".Ln_unweighted{j}"));
        out.line("s_bitcmp1_b32 s15, 0");
        out.line(&format!("s_cbranch_scc0 .Ln_written{j}"));
        out.line(&format!(
            "global_load_dword v{weight}, v2, s[4:5] offset:{}",
            1024 * j
        ));
        out.line("s_wait_loadcnt 0x0");
        out.line(&format!("v_add_f32 v{value}, v{weight}, v{value}"));
        out.label(&format!(".Ln_written{j}"));
        out.line("s_cmp_eq_u32 s20, 0");
        out.line(&format!("s_cbranch_scc1 .Ln_store{j}"));
        out.line(&format!("v_mul_f32 v{value}, s21, v{value}"));
        out.label(&format!(".Ln_store{j}"));
        out.line(&format!(
            "global_store_dword v2, v{value}, s[4:5] offset:{}",
            1024 * j
        ));
        out.label(&format!(".Ln_done{j}"));
    }
    out.label(".Ln_end");
    out.line("s_endpgm");
    out.finish()
}

/// **The GELU-tanh gate**, one lane a value: `out = gelu(g) · u` with `gelu(x) = 0.5 · x · (1 + tanh(y))` computed as
/// its equal `x / (1 + e)`, `y = √(2/π) · (x + 0.044715 · x³)` in binary32 and `e = 2^(−2·log2(e)·y)` by
/// `v_exp_f32`, the quotient IEEE's: no cancellation on either side of zero. Value `i`'s other operand is element
/// `(i >> s) · stride + (i & (2^s − 1))`: the per-layer input of one layer, a row's 256 values `stride` apart (a shift
/// of 31 and a stride of 0 read the operand whole). Kernel arguments: the output (`0x00`), the gate (`0x08`), the
/// other operand (`0x10`), the count (`0x18`), the shift `s` (`0x1c`) and the stride (`0x20`).
pub fn gelu_gate() -> String {
    let mut out = Source::new(
        "gemma4_gelu_gate_gfx1201_v1.s",
        "Project-owned gfx1201 GELU-tanh gate of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one lane a value, out = (g / (1 + e)) * u in binary32 with u read at (i >> s) * stride + (i & (2^s - 1)), the tanh GELU's equal form, y = sqrt(2/pi) * (g + 0.044715 * g^3), e = v_exp_f32(-2 log2(e) y), the quotient by the IEEE division; denormals kept.",
    );
    out.comment(
        "s[4:5] out, s[6:7] gate, s[8:9] other, s10 count, s11 the other's shift, s14 its stride",
    );
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[8:11], s[0:1], 0x10");
    out.line("s_load_dword s14, s[0:1], 0x20");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_lshl_b32 s12, ttmp9, 8");
    out.line("v_add_nc_u32 v1, s12, v0");
    out.line("v_cmp_gt_u32 vcc_lo, s10, v1");
    out.line("s_and_saveexec_b32 s13, vcc_lo");
    out.line("s_cbranch_execz .Lg_end");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.comment("the other operand's element: (i >> s) * stride + (i & (2^s - 1))");
    out.line("s_lshl_b32 s15, 1, s11");
    out.line("s_sub_u32 s15, s15, 1");
    out.line("v_lshrrev_b32 v20, s11, v1");
    out.line("v_mul_lo_u32 v20, v20, s14");
    out.line("v_and_b32 v21, s15, v1");
    out.line("v_add_nc_u32 v20, v20, v21");
    out.line("v_lshlrev_b32 v20, 2, v20");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("global_load_dword v4, v20, s[8:9]");
    out.line("s_wait_loadcnt 0x0");
    out.comment("y = sqrt(2/pi) * (x + 0.044715 * x^3)");
    out.line("v_mul_f32 v5, v3, v3");
    out.line("v_mul_f32 v5, v5, v3");
    out.line("v_mul_f32 v5, 0x3d372713, v5");
    out.line("v_add_f32 v5, v3, v5");
    out.line("v_mul_f32 v5, 0x3f4c422a, v5");
    out.comment("x / (1 + 2^(-2 log2(e) y))");
    out.line("v_mul_f32 v7, 0xc038aa3b, v5");
    out.line("v_exp_f32 v7, v7");
    out.line("v_add_f32 v9, 1.0, v7");
    divide_f32(&mut out, 10, 3, 9, [11, 12, 13, 14, 15]);
    out.line("v_mul_f32 v3, v10, v4");
    out.line("global_store_dword v2, v3, s[4:5]");
    out.label(".Lg_end");
    out.line("s_endpgm");
    out.finish()
}

/// Threads of the rotary's, the gather's and the scaled sum's workgroups: the rotary and the sum one lane a value, the
/// gather one lane an element of a 256-value step.
pub const ELEMENT_THREADS: u32 = 256;

/// **The rotary from the host's angle tables** (`gemma4-rotary`), in place: one lane a pair `(i, i + half)` of a head,
/// `a' = a·c − b·s` and `b' = b·c + a·s` in binary32, each product and the sum rounded once (the CPU oracle's
/// `rotate_halves`). Kernel arguments: the rows (`0x00`, rows of `heads · 2 · half` values), the angle rows (`0x08`, a
/// row's `half` cosines then its `half` sines), the pairs (`0x10`, rows · heads · half), `log2(heads · half)` (`0x14`)
/// and `log2(half)` (`0x18`).
pub fn rotary() -> String {
    let mut out = Source::new(
        "gemma4_rotary_gfx1201_v1.s",
        "Project-owned gfx1201 rotary of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): in place, one lane a pair (i, i + half) of a head, a' = a*c - b*s and b' = b*c + a*s in binary32 with every product and sum rounded once, the cosines and sines read from the host's angle table of the row (tenta_schedule::rotary); the CPU oracle's rotate_halves bit for bit, denormals kept.",
    );
    out.comment("s[4:5] rows, s[6:7] angles, s8 pairs, s9 log2(heads * half), s10 log2(half)");
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[8:11], s[0:1], 0x10");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_lshl_b32 s12, ttmp9, 8");
    out.line("v_add_nc_u32 v1, s12, v0");
    out.line("v_cmp_gt_u32 vcc_lo, s8, v1");
    out.line("s_and_saveexec_b32 s13, vcc_lo");
    out.line("s_cbranch_execz .Lr_end");
    out.comment("v2 row, v3 the pair's place in its row, v4 head, v5 pair");
    out.line("v_lshrrev_b32 v2, s9, v1");
    out.line("s_lshl_b32 s14, 1, s9");
    out.line("s_sub_u32 s14, s14, 1");
    out.line("v_and_b32 v3, s14, v1");
    out.line("v_lshrrev_b32 v4, s10, v3");
    out.line("s_lshl_b32 s15, 1, s10");
    out.line("s_sub_u32 s16, s15, 1");
    out.line("v_and_b32 v5, s16, v3");
    out.comment("v6: element a = (row << (log2(heads*half) + 1)) + (head << (log2(half) + 1)) + pair, in bytes");
    out.line("s_add_u32 s17, s9, 1");
    out.line("s_add_u32 s18, s10, 1");
    out.line("v_lshlrev_b32 v6, s17, v2");
    out.line("v_lshlrev_b32 v7, s18, v4");
    out.line("v_add3_u32 v6, v6, v7, v5");
    out.line("v_lshlrev_b32 v6, 2, v6");
    out.line("s_lshl_b32 s19, s15, 2");
    out.line("v_add_nc_u32 v7, s19, v6");
    out.comment(
        "v8: the cosine = (row << (log2(half) + 1)) + pair, in bytes; the sine half a row further",
    );
    out.line("v_lshlrev_b32 v8, s18, v2");
    out.line("v_add_nc_u32 v8, v8, v5");
    out.line("v_lshlrev_b32 v8, 2, v8");
    out.line("v_add_nc_u32 v9, s19, v8");
    out.line("global_load_dword v10, v6, s[4:5]");
    out.line("global_load_dword v11, v7, s[4:5]");
    out.line("global_load_dword v12, v8, s[6:7]");
    out.line("global_load_dword v13, v9, s[6:7]");
    out.line("s_wait_loadcnt 0x0");
    out.comment("a' = a*c - b*s; b' = b*c + a*s");
    out.line("v_mul_f32 v14, v10, v12");
    out.line("v_mul_f32 v15, v11, v13");
    out.line("v_sub_f32 v14, v14, v15");
    out.line("v_mul_f32 v16, v11, v12");
    out.line("v_mul_f32 v17, v10, v13");
    out.line("v_add_f32 v16, v16, v17");
    out.line("global_store_dword v6, v14, s[4:5]");
    out.line("global_store_dword v7, v16, s[4:5]");
    out.label(".Lr_end");
    out.line("s_endpgm");
    out.finish()
}

/// **A `Q6_K` table's rows gathered by token** (`gemma4-gather`): one workgroup a row, one lane an element of each
/// 256-value step, `((d · f32(sc)) · f32(q − 32)) · scale` in binary32 (the CPU's `dequantize_q6k` and the engine's scale
/// after it). Kernel arguments: the binary32 rows (`0x00`), the table (`0x08`, row-major 210-byte steps), the tokens
/// (`0x10`, `u32`), the scale (`0x18`), the steps a row (`0x1c`), the table's rows (`0x20`). A token at or past the
/// table's rows reads nothing and writes a row of NaN (the host refuses such a token before it dispatches).
pub fn gather() -> String {
    let mut out = Source::new(
        "gemma4_gather_gfx1201_v1.s",
        "Project-owned gfx1201 gather of Gemma 4's Q6_K tables (ADR-0016 amendment of 2026-12-02, slice 5): one workgroup a token's row, one lane an element of each 256-value step, value ((d * f32(sc)) * f32(q - 32)) * scale in binary32, every product rounded once; the CPU oracle's dequantize_q6k and the engine's scale bit for bit, denormals kept; a token past the table's rows reads nothing and writes a NaN row.",
    );
    out.comment(
        "s[4:5] out, s[6:7] table, s[8:9] tokens, s10 scale, s11 steps, s20 the table's rows",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s20, s[0:1], 0x20");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_lshl_b32 s12, ttmp9, 2");
    out.line("s_load_dword s13, s[8:9], s12");
    out.line("s_mul_i32 s14, s11, 210");
    out.line("s_wait_kmcnt 0x0");
    out.comment(
        "s15: the token's row in the table; s16: the row's first value in the output, in bytes",
    );
    out.line("s_mul_i32 s15, s13, s14");
    out.line("s_mul_i32 s16, ttmp9, s11");
    out.line("s_lshl_b32 s16, s16, 10");
    out.comment(
        "v2 half, v3 lane, v4 quarter: the element's ql byte, qh byte and scale byte, the shifts",
    );
    out.line("v_lshrrev_b32 v2, 7, v0");
    out.line("v_and_b32 v3, 31, v0");
    out.line("v_bfe_u32 v4, v0, 5, 2");
    out.comment("v5 = half*64 + lane + 32*(quarter & 1): the ql byte");
    out.line("v_and_b32 v5, 1, v4");
    out.line("v_lshlrev_b32 v5, 5, v5");
    out.line("v_lshl_add_u32 v5, v2, 6, v5");
    out.line("v_add_nc_u32 v5, v5, v3");
    out.comment("v6 = 128 + half*32 + lane: the qh byte");
    out.line("v_lshl_add_u32 v6, v2, 5, v3");
    out.line("v_add_nc_u32 v6, 0x80, v6");
    out.comment("v7 = 192 + half*8 + lane/16 + 2*quarter: the scale byte");
    out.line("v_lshrrev_b32 v7, 4, v3");
    out.line("v_lshl_add_u32 v7, v2, 3, v7");
    out.line("v_lshl_add_u32 v7, v4, 1, v7");
    out.line("v_add_nc_u32 v7, 0xc0, v7");
    out.comment("v8: the nibble shift 4*(quarter >> 1); v9: the pair shift 2*quarter");
    out.line("v_lshrrev_b32 v8, 1, v4");
    out.line("v_lshlrev_b32 v8, 2, v8");
    out.line("v_lshlrev_b32 v9, 1, v4");
    out.comment("v10: the lane's output byte offset of the first step");
    out.line("v_lshlrev_b32 v10, 2, v0");
    out.line("v_add_nc_u32 v10, s16, v10");
    out.line("s_mov_b32 s17, 0");
    out.comment("a token past the table's rows: a NaN row, nothing read");
    out.line("s_cmp_lt_u32 s13, s20");
    out.line("s_cbranch_scc1 .Lg_step");
    out.line(&format!("v_mov_b32 v19, {QUIET_NAN:#010x}"));
    out.label(".Lg_nan");
    out.line("global_store_dword v10, v19, s[4:5]");
    out.line("v_add_nc_u32 v10, 0x400, v10");
    out.line("s_add_u32 s17, s17, 1");
    out.line("s_cmp_lt_u32 s17, s11");
    out.line("s_cbranch_scc1 .Lg_nan");
    out.line("s_endpgm");
    out.label(".Lg_step");
    out.line("s_mul_i32 s18, s17, 210");
    out.line("s_add_u32 s18, s18, s15");
    out.line("v_add_nc_u32 v11, s18, v5");
    out.line("v_add_nc_u32 v12, s18, v6");
    out.line("v_add_nc_u32 v13, s18, v7");
    out.line("v_mov_b32 v14, s18");
    out.line("global_load_u8 v15, v11, s[6:7]");
    out.line("global_load_u8 v16, v12, s[6:7]");
    out.line("global_load_i8 v17, v13, s[6:7]");
    out.line("global_load_u16 v18, v14, s[6:7] offset:208");
    out.line("s_wait_loadcnt 0x0");
    out.comment("q = ((ql >> nibble) & 15) | (((qh >> pair) & 3) << 4), less 32");
    out.line("v_lshrrev_b32 v15, v8, v15");
    out.line("v_and_b32 v15, 15, v15");
    out.line("v_lshrrev_b32 v16, v9, v16");
    out.line("v_and_b32 v16, 3, v16");
    out.line("v_lshl_or_b32 v15, v16, 4, v15");
    out.line("v_subrev_nc_u32 v15, 32, v15");
    out.line("v_cvt_f32_i32 v15, v15");
    out.line("v_cvt_f32_i32 v17, v17");
    out.line("v_cvt_f32_f16 v18, v18");
    out.comment("((d * sc) * q) * scale");
    out.line("v_mul_f32 v19, v18, v17");
    out.line("v_mul_f32 v19, v19, v15");
    out.line("v_mul_f32 v19, s10, v19");
    out.line("global_store_dword v10, v19, s[4:5]");
    out.line("v_add_nc_u32 v10, 0x400, v10");
    out.line("s_add_u32 s17, s17, 1");
    out.line("s_cmp_lt_u32 s17, s11");
    out.line("s_cbranch_scc1 .Lg_step");
    out.line("s_endpgm");
    out.finish()
}

/// **A scaled sum** (`gemma4-scale-add`): `out[i] = (x[i] + y[i]) · s`, or `x[i] · s` where the add flag is clear, in
/// binary32 (the engine's per-layer input: the projection's `hidden^−½` before its norm, and `(normed + table) · 2^−½`).
/// Kernel arguments: out (`0x00`), x (`0x08`), y (`0x10`), the count (`0x18`), s (`0x1c`), the add flag (`0x20`).
pub fn scale_add() -> String {
    let mut out = Source::new(
        "gemma4_scale_add_gfx1201_v1.s",
        "Project-owned gfx1201 scaled sum of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one lane a value, out = (x + y) * s, or x * s without the add, in binary32 with each operation rounded once; the CPU oracle's bits, denormals kept.",
    );
    out.comment("s[4:5] out, s[6:7] x, s[8:9] y, s10 count, s11 s, s12 add");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s12, s[0:1], 0x20");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_lshl_b32 s13, ttmp9, 8");
    out.line("v_add_nc_u32 v1, s13, v0");
    out.line("v_cmp_gt_u32 vcc_lo, s10, v1");
    out.line("s_and_saveexec_b32 s14, vcc_lo");
    out.line("s_cbranch_execz .Ls_end");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("s_cmp_eq_u32 s12, 0");
    out.line("s_cbranch_scc1 .Ls_scale");
    out.line("global_load_dword v4, v2, s[8:9]");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_add_f32 v3, v3, v4");
    out.label(".Ls_scale");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_mul_f32 v3, s11, v3");
    out.line("global_store_dword v2, v3, s[4:5]");
    out.label(".Ls_end");
    out.line("s_endpgm");
    out.finish()
}

/// Elements of a row the key/value write takes: four of the workgroup's lanes' worth (two key heads of 512).
pub const KV_WRITE_WIDEST: u32 = 4 * ELEMENT_THREADS;

/// **The key/value write** (`gemma4-kv-write`): one workgroup a row, the row's keys and values (`width` binary32 each,
/// an owning layer's after their norms and rotary) rounded to half precision by `v_cvt_f16_f32` (to nearest, ties to
/// even: `tenta_quant`'s `f32_to_fp16` for every finite value) and stored at the layer's place in the paged pool: the
/// row's seat's position `p` in block `table[p / 16]` of its seat's own table row, pool row `16 · block + p % 16`,
/// `row_bytes` apart, elements `offset ..` of it. **The program trusts the row table** as the attention does: the
/// engine promises every row's position within its seat's mapped blocks before the dispatch. Kernel arguments: the
/// keys (`0x00`), the values (`0x08`), the key pool (`0x10`), the value pool (`0x18`), `0x20` not read, the rows
/// (`0x28`, sixteen bytes a row: the address of its seat's table row of `u32` blocks, its position, and a word not
/// read), the pool row's bytes (`0x30`), the place's element offset (`0x34`) and the width (`0x38`, at most
/// [`KV_WRITE_WIDEST`]).
pub fn kv_write() -> String {
    let mut out = Source::new(
        "gemma4_kv_write_gfx1201_v1.s",
        "Project-owned gfx1201 key/value write of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one workgroup a row, its binary32 keys and values rounded to half precision (v_cvt_f16_f32, to nearest even) and stored at the layer's place in the paged pool (blocks of 16 positions through the row's seat's own table row, its address and position from the row table); denormals kept.",
    );
    out.comment("s[4:5] keys, s[6:7] values, s[8:9] key pool, s[10:11] value pool, s[14:15] rows");
    out.comment("s16 row bytes, s17 place offset, s18 width");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_load_dwordx4 s[16:19], s[0:1], 0x30");
    out.line("s_wait_kmcnt 0x0");
    out.comment("s[12:13] the row's seat's table row, s22 its first entry (0), s23 the position");
    out.line("s_lshl_b32 s21, ttmp9, 4");
    out.line("s_load_dwordx4 s[36:39], s[14:15], s21");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_mov_b32 s12, s36");
    out.line("s_mov_b32 s13, s37");
    out.line("s_mov_b32 s22, 0");
    out.line("s_mov_b32 s23, s38");
    out.line("s_lshr_b32 s24, s23, 4");
    out.line("s_add_u32 s24, s24, s22");
    out.line("s_lshl_b32 s24, s24, 2");
    out.line("s_load_dword s25, s[12:13], s24");
    out.line("s_wait_kmcnt 0x0");
    out.comment("s25 the pool row; s[26:27] its bytes plus the place's");
    out.line("s_and_b32 s24, s23, 15");
    out.line("s_lshl_b32 s25, s25, 4");
    out.line("s_or_b32 s25, s25, s24");
    out.line("s_mul_i32 s26, s25, s16");
    out.line("s_mul_hi_u32 s27, s25, s16");
    out.line("s_lshl_b32 s24, s17, 1");
    out.line("s_add_u32 s26, s26, s24");
    out.line("s_addc_u32 s27, s27, 0");
    out.line("s_add_u32 s28, s8, s26");
    out.line("s_addc_u32 s29, s9, s27");
    out.line("s_add_u32 s30, s10, s26");
    out.line("s_addc_u32 s31, s11, s27");
    out.comment("s32 the row's first input byte");
    out.line("s_mul_i32 s32, ttmp9, s18");
    out.line("s_lshl_b32 s32, s32, 2");
    for part in 0..4 {
        out.line(&format!("v_add_nc_u32 v1, {}, v0", part * ELEMENT_THREADS));
        out.line("v_cmp_gt_u32 vcc_lo, s18, v1");
        out.line("s_and_saveexec_b32 s33, vcc_lo");
        out.line(&format!("s_cbranch_execz .Lw_done{part}"));
        out.line("v_lshlrev_b32 v2, 2, v1");
        out.line("v_add_nc_u32 v2, s32, v2");
        out.line("global_load_dword v3, v2, s[4:5]");
        out.line("global_load_dword v4, v2, s[6:7]");
        out.line("s_wait_loadcnt 0x0");
        out.line("v_cvt_f16_f32 v3, v3");
        out.line("v_cvt_f16_f32 v4, v4");
        out.line("v_lshlrev_b32 v5, 1, v1");
        out.line("global_store_short v5, v3, s[28:29]");
        out.line("global_store_short v5, v4, s[30:31]");
        out.label(&format!(".Lw_done{part}"));
        out.line("s_mov_b32 exec_lo, s33");
    }
    out.line("s_endpgm");
    out.finish()
}

/// Threads of the attention's workgroup: one a position of a tile, then one (or two) a value of the head.
pub const ATTENTION_WORKGROUP: u32 = 256;
/// Bytes of the attention's group segment: the query head (2,048), a tile's weights (1,024), the eight waves' maxima
/// and sums (64).
pub const ATTENTION_GROUP_BYTES: u32 = 3_136;

/// The workgroup's maximum (`max`) or sum of `value` into every lane: the wave's by the xor butterfly, the eight waves'
/// through the group segment at `at` by the fixed tree `((0,1),(2,3)),((4,5),(6,7))`. `scratch` holds nine registers.
fn workgroup_fold(out: &mut Source, op: &str, value: u32, at: u32, scratch: u32) {
    for mask in [1, 2, 4, 8, 16] {
        out.line(&format!(
            "ds_swizzle_b32 v{scratch}, v{value} offset:swizzle(SWAP,{mask})"
        ));
        out.line("s_wait_dscnt 0x0");
        out.line(&format!("{op} v{value}, v{value}, v{scratch}"));
    }
    out.line("v_and_b32 v3, 31, v0");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v3");
    out.line("s_and_saveexec_b32 s60, vcc_lo");
    out.line("v_lshrrev_b32 v3, 5, v0");
    out.line("v_lshlrev_b32 v3, 2, v3");
    out.line(&format!("ds_store_b32 v3, v{value} offset:{at}"));
    out.line("s_mov_b32 exec_lo, s60");
    barrier(out);
    out.line("v_mov_b32 v3, 0");
    for wave in 0..8 {
        out.line(&format!(
            "ds_load_b32 v{}, v3 offset:{}",
            scratch + 1 + wave,
            at + 4 * wave
        ));
    }
    out.line("s_wait_dscnt 0x0");
    let s = scratch + 1;
    out.line(&format!("{op} v{s}, v{s}, v{}", s + 1));
    out.line(&format!("{op} v{}, v{}, v{}", s + 2, s + 2, s + 3));
    out.line(&format!("{op} v{}, v{}, v{}", s + 4, s + 4, s + 5));
    out.line(&format!("{op} v{}, v{}, v{}", s + 6, s + 6, s + 7));
    out.line(&format!("{op} v{s}, v{s}, v{}", s + 2));
    out.line(&format!("{op} v{}, v{}, v{}", s + 4, s + 4, s + 6));
    out.line(&format!("{op} v{value}, v{s}, v{}", s + 4));
}

/// **The attention of one query head over a seat's keys and values in the paged pool** (`gemma4-attention`): one
/// workgroup a (row, query head), the row's visible positions (`max(0, p + 1 − window) ..= p`, every position up to `p`
/// without a window: `tenta_schedule::shared_kv`'s sliding mask) walked in tiles of 256. A tile's lane `j` scores its
/// position, `q · k` with the products added in ascending order by `v_fmac_f32` (scale 1); the tile's maximum and the
/// running one give the correction `2^((M − M′)·log2 e)` and the weights `2^((s − M′)·log2 e)`; lane `d` (and
/// `d + 256` for a head of 512) adds `w · v[d]` in ascending position after scaling its sum by the correction; the
/// answer is the sum over the weights' total by the IEEE division. Every order is the row's own, so a row answers the
/// same bits alone and in any batch. A NaN or an infinity in a visible key or in the query answers a NaN head: a NaN
/// score's weight is NaN, a `+∞` score's is `∞ − ∞`, and a `−∞` score is made NaN before the maximum.
///
/// Keys and values are half precision, a position a row of one of the pool's arenas (`row_bytes` apart: a
/// `tenta_pool_runtime::KvRows` row) and a layer's key heads at its place's element offset, `head` apart (a shared
/// layer reads its producer's place); a seat's position `p` lies in block `table[p / 16]` of its seat's own table row,
/// row `16 · block + p % 16`. **The kernel trusts the row table**: a row's position past its seat's mapped blocks reads
/// past them, so the engine promises every row's `p` within its seat's blocks by a host check before the dispatch, in
/// its admission. Kernel arguments: out (`0x00`, binary32 rows of
/// `heads · head`), the queries (`0x08`, the same rows), the keys (`0x10`), the values (`0x18`), `0x20` not read, the
/// rows (`0x28`, sixteen bytes a row: the address of its seat's table row of `u32` blocks, its position, and a word not
/// read), the pool row's
/// bytes (`0x30`), the place's element offset (`0x34`), the head (`0x38`, 256 or 512), the window (`0x3c`, 0 for
/// none), `log2(heads)` (`0x40`) and `log2(heads / key heads)` (`0x44`).
pub fn attention() -> String {
    let mut out = Source::new(
        "gemma4_attention_gfx1201_v1.s",
        "Project-owned gfx1201 attention of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5): one workgroup a row's query head over its seat's half-precision keys and values in the paged pool (blocks of 16 positions through the row's seat's own table row, a layer's heads at its place's offset), the sliding mask max(0, p + 1 - window) ..= p, scale 1, tiles of 256 positions under the running maximum, the scores' products added in ascending order, the weighted values in ascending position, the total by the IEEE division; every order the row's own, so a row's bits are the same alone and in any batch; denormals kept.",
    );
    out.comment("s[4:5] out, s[6:7] q, s[8:9] keys, s[10:11] values, s[14:15] rows");
    out.comment(
        "s16 row bytes, s17 place offset, s18 head, s19 window, s20 log2(heads), s21 log2(group)",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_load_dwordx4 s[16:19], s[0:1], 0x30");
    out.line("s_load_dwordx2 s[20:21], s[0:1], 0x40");
    out.line("s_wait_kmcnt 0x0");
    out.comment("s22 row, s23 query head, s24 key head");
    out.line("s_lshr_b32 s22, ttmp9, s20");
    out.line("s_lshl_b32 s23, 1, s20");
    out.line("s_sub_u32 s23, s23, 1");
    out.line("s_and_b32 s23, ttmp9, s23");
    out.line("s_lshr_b32 s24, s23, s21");
    out.comment("s[12:13] the row's seat's table row, s26 its first entry (0), s27 the position");
    out.line("s_lshl_b32 s25, s22, 4");
    out.line("s_load_dwordx4 s[36:39], s[14:15], s25");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_mov_b32 s12, s36");
    out.line("s_mov_b32 s13, s37");
    out.line("s_mov_b32 s26, 0");
    out.line("s_mov_b32 s27, s38");
    out.comment("s28 = p + 1; s29 the first visible position; s30 the visible positions");
    out.line("s_add_u32 s28, s27, 1");
    out.line("s_mov_b32 s29, 0");
    out.line("s_cmp_eq_u32 s19, 0");
    out.line("s_cbranch_scc1 .La_low");
    out.line("s_cmp_le_u32 s28, s19");
    out.line("s_cbranch_scc1 .La_low");
    out.line("s_sub_u32 s29, s28, s19");
    out.label(".La_low");
    out.line("s_sub_u32 s30, s28, s29");
    out.comment("s31: the head's first query value in bytes (row * heads + head is the workgroup)");
    out.line("s_mul_i32 s31, ttmp9, s18");
    out.line("s_lshl_b32 s31, s31, 2");
    out.comment("s32: the key head's bytes within a pool row, (offset + key head * head) * 2");
    out.line("s_mul_i32 s32, s24, s18");
    out.line("s_add_u32 s32, s32, s17");
    out.line("s_lshl_b32 s32, s32, 1");
    out.comment("s33: values a lane holds, 1 or 2");
    out.line("s_lshr_b32 s33, s18, 8");
    out.comment("the query head into the group segment: lane l its values l and l + 256");
    out.line("v_lshlrev_b32 v1, 2, v0");
    out.line("v_add_nc_u32 v2, s31, v1");
    out.line("global_load_dword v4, v2, s[6:7]");
    out.line("s_wait_loadcnt 0x0");
    out.line("ds_store_b32 v1, v4");
    out.line("s_cmp_lt_u32 s33, 2");
    out.line("s_cbranch_scc1 .La_q_done");
    out.line("global_load_dword v4, v2, s[6:7] offset:1024");
    out.line("s_wait_loadcnt 0x0");
    out.line("ds_store_b32 v1, v4 offset:1024");
    out.label(".La_q_done");
    barrier(&mut out);
    // v40 M, v41 S, v42/v43 the lane's sums, v44 score, v45 correction
    out.line(&format!("v_mov_b32 v40, {NEG_INFINITY:#010x}"));
    out.line("v_mov_b32 v41, 0");
    out.line("v_mov_b32 v42, 0");
    out.line("v_mov_b32 v43, 0");
    out.comment("v[48:49]: the keys' base plus the key head's bytes");
    out.line("v_mov_b32 v48, s8");
    out.line("v_mov_b32 v49, s9");
    out.line("v_add_co_u32 v48, vcc_lo, v48, s32");
    out.line("v_add_co_ci_u32_e32 v49, vcc_lo, 0, v49, vcc_lo");
    out.line("s_mov_b32 s34, 0");
    out.label(".La_tile");
    out.comment("lane j scores position low + tile + j where it is visible");
    out.line(&format!("v_mov_b32 v44, {NEG_INFINITY:#010x}"));
    out.line("v_add_nc_u32 v5, s34, v0");
    out.line("v_cmp_gt_u32 vcc_lo, s30, v5");
    out.line("s_and_saveexec_b32 s61, vcc_lo");
    out.line("s_cbranch_execz .La_scored");
    out.line("v_add_nc_u32 v5, s29, v5");
    out.comment("v6: the block's table entry; v7 its block; v8 the pool row");
    out.line("v_lshrrev_b32 v6, 4, v5");
    out.line("v_add_nc_u32 v6, s26, v6");
    out.line("v_lshlrev_b32 v6, 2, v6");
    out.line("global_load_dword v7, v6, s[12:13]");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_and_b32 v9, 15, v5");
    out.line("v_lshl_or_b32 v8, v7, 4, v9");
    out.line("v_mad_u64_u32 v[46:47], null, v8, s16, v[48:49]");
    out.line("v_mov_b32 v44, 0");
    out.line("s_mov_b32 s35, 0");
    out.label(".La_dot");
    out.line("global_load_dwordx4 v[50:53], v[46:47], off");
    out.line("v_mov_b32 v10, s35");
    out.line("ds_load_b128 v[54:57], v10");
    out.line("ds_load_b128 v[58:61], v10 offset:16");
    out.line("s_wait_loadcnt 0x0");
    out.line("s_wait_dscnt 0x0");
    for (index, word) in (50..54).enumerate() {
        let (low, high) = (54 + 2 * index as u32, 55 + 2 * index as u32);
        let (low, high) = if index < 2 {
            (low, high)
        } else {
            (58 + 2 * (index as u32 - 2), 59 + 2 * (index as u32 - 2))
        };
        out.line(&format!("v_cvt_f32_f16 v11, v{word}"));
        out.line(&format!("v_lshrrev_b32 v12, 16, v{word}"));
        out.line("v_cvt_f32_f16 v12, v12");
        out.line(&format!("v_fmac_f32 v44, v{low}, v11"));
        out.line(&format!("v_fmac_f32 v44, v{high}, v12"));
    }
    out.line("v_add_co_u32 v46, vcc_lo, v46, 16");
    out.line("v_add_co_ci_u32_e32 v47, vcc_lo, 0, v47, vcc_lo");
    out.line("s_add_u32 s35, s35, 32");
    out.line("s_lshl_b32 s36, s18, 2");
    out.line("s_cmp_lt_u32 s35, s36");
    out.line("s_cbranch_scc1 .La_dot");
    out.comment(
        "a visible position's -inf score (an infinite key or query) is NaN, never a weight of zero",
    );
    out.line("v_cmp_class_f32 vcc_lo, v44, 0x4");
    out.line(&format!(
        "v_cndmask_b32_e64 v44, v44, {QUIET_NAN:#010x}, vcc_lo"
    ));
    out.label(".La_scored");
    out.line("s_mov_b32 exec_lo, -1");
    out.comment("the tile's maximum, M' = max(M, it), the correction and the weights");
    out.line("v_mov_b32 v13, v44");
    workgroup_fold(&mut out, "v_max_num_f32", 13, 3072, 14);
    out.line("v_max_num_f32 v13, v40, v13");
    out.line("v_sub_f32 v45, v40, v13");
    out.line(&format!("v_mul_f32 v45, {LOG2_E:#010x}, v45"));
    out.line("v_exp_f32 v45, v45");
    out.line("v_mov_b32 v40, v13");
    out.line("v_sub_f32 v44, v44, v40");
    out.line(&format!("v_mul_f32 v44, {LOG2_E:#010x}, v44"));
    out.line("v_exp_f32 v44, v44");
    out.line("ds_store_b32 v1, v44 offset:2048");
    out.line("v_mov_b32 v13, v44");
    workgroup_fold(&mut out, "v_add_f32", 13, 3104, 14);
    out.line("v_mul_f32 v41, v41, v45");
    out.line("v_add_f32 v41, v41, v13");
    out.line("v_mul_f32 v42, v42, v45");
    out.line("v_mul_f32 v43, v43, v45");
    out.comment("s37: the tile's visible positions, at most 256");
    out.line("s_sub_u32 s37, s30, s34");
    out.line("s_min_u32 s37, s37, 256");
    out.line("s_mov_b32 s38, 0");
    out.label(".La_value");
    out.comment("s39 the position; s40 its block (scalar); s[42:43] its value row");
    out.line("s_add_u32 s39, s29, s34");
    out.line("s_add_u32 s39, s39, s38");
    out.line("s_lshr_b32 s40, s39, 4");
    out.line("s_add_u32 s40, s40, s26");
    out.line("s_lshl_b32 s40, s40, 2");
    out.line("s_load_dword s41, s[12:13], s40");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_and_b32 s40, s39, 15");
    out.line("s_lshl_b32 s41, s41, 4");
    out.line("s_or_b32 s41, s41, s40");
    out.line("s_mul_i32 s42, s41, s16");
    out.line("s_mul_hi_u32 s43, s41, s16");
    out.line("s_add_u32 s42, s42, s10");
    out.line("s_addc_u32 s43, s43, s11");
    out.line("s_add_u32 s42, s42, s32");
    out.line("s_addc_u32 s43, s43, 0");
    out.line("v_lshlrev_b32 v15, 1, v0");
    out.line("global_load_u16 v16, v15, s[42:43]");
    out.line("s_lshl_b32 s44, s38, 2");
    out.line("v_mov_b32 v17, s44");
    out.line("ds_load_b32 v18, v17 offset:2048");
    out.line("s_wait_loadcnt 0x0");
    out.line("s_wait_dscnt 0x0");
    out.line("v_cvt_f32_f16 v16, v16");
    out.line("v_fmac_f32 v42, v18, v16");
    out.line("s_cmp_lt_u32 s33, 2");
    out.line("s_cbranch_scc1 .La_value_next");
    out.line("global_load_u16 v16, v15, s[42:43] offset:512");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_cvt_f32_f16 v16, v16");
    out.line("v_fmac_f32 v43, v18, v16");
    out.label(".La_value_next");
    out.line("s_add_u32 s38, s38, 1");
    out.line("s_cmp_lt_u32 s38, s37");
    out.line("s_cbranch_scc1 .La_value");
    barrier(&mut out);
    out.line("s_add_u32 s34, s34, 256");
    out.line("s_cmp_lt_u32 s34, s30");
    out.line("s_cbranch_scc1 .La_tile");
    out.comment("the answer: the sums over the weights' total");
    out.line("v_add_nc_u32 v2, s31, v1");
    divide_f32(&mut out, 20, 42, 41, [21, 22, 23, 24, 25]);
    out.line("global_store_dword v2, v20, s[4:5]");
    out.line("s_cmp_lt_u32 s33, 2");
    out.line("s_cbranch_scc1 .La_end");
    divide_f32(&mut out, 20, 43, 41, [21, 22, 23, 24, 25]);
    out.line("global_store_dword v2, v20, s[4:5] offset:1024");
    out.label(".La_end");
    out.line("s_endpgm");
    out.finish()
}

/// `−∞` and `log2(e)` in binary32.
const NEG_INFINITY: u32 = 0xff80_0000;
const LOG2_E: u32 = 0x3fb8_aa3b;
