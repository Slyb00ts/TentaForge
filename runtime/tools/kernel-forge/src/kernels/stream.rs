// =============================================================================
// File: stream.rs
// Description: The residual-stream engine's own gfx1201 programs (Qwen3.8-Flash-Next, schedule class 5, ADR-0068, TF-P02-138 F3b): a BF16 matrix product over f32 rows, a grouped root-mean-square norm, an elementwise family (SiLU, the gated-residual read's branch mean, its write and the exchange's write, the sigmoid gate, the broadcast into four branches, the partial rotary, the half-precision key and value append, the addition), the n-gram layer's gate and its dilated convolution, and a dense causal attention over a seat's half-precision cache.
// Example: kernel-forge stream-norm backends/amd/asm/stream_norm_gfx1201_v1.s
// =============================================================================

//! **Correct first, each row its own** (TF-P02-138 slice F3b). These programs carry the parts of a
//! Flash-Next forward that no earlier engine had: the four-branch stream of 10,240 values, its
//! gated-residual reads and writes, the n-gram layer, and attention with 24 query heads of 256 over
//! two key heads. Every one computes a row from that row alone, in an order fixed by the row's own
//! width and position, never by the batch: the product's lane partials and their sum, a norm's
//! partials and the tree over its eight waves, the attention's absolute 256-position chunks and the
//! fixed trees over them. So a row has the same bits alone, in any batch and in any pass width.
//!
//! **What they are not yet**: the fast forms. The product is one wave an output row over tiles of
//! four tokens; the attention is one workgroup a row and head. The expert and dense MXFP4 products
//! are the W4A8 programs (`super::w4a8`), and the Gated DeltaNet walk is the mixed engine's
//! `delta_rule` and `conv_causal`; these fill in around them.

use crate::asm::Source;

/// Threads of every program here but the convolution's walk: eight waves.
pub const THREADS: usize = 256;
/// Output rows one product workgroup answers: a wave each.
pub const PRODUCT_ROWS: usize = 8;
/// Tokens one product workgroup carries, in sub-tiles of [`PRODUCT_SUBTILE`].
pub const PRODUCT_TOKENS: usize = 16;
const PRODUCT_SUBTILE: usize = 4;
/// Contraction elements one product step covers: eight BF16 values a lane.
pub const PRODUCT_STEP: usize = 256;
/// Local memory of the product: a wave's four tokens' lane partials.
pub const PRODUCT_GROUP_SEGMENT: usize = PRODUCT_ROWS * PRODUCT_SUBTILE * 32 * 4;
/// Local memory of the norm and the n-gram gate: a partial a thread, then the eight wave sums.
pub const NORM_GROUP_SEGMENT: usize = THREADS * 4 + 64;
/// Elements of a norm's group one thread holds in registers between its two loops.
const NORM_HELD: usize = 16;
/// The widest group a norm takes: every element held by a thread.
pub const NORM_MOST_GROUP: usize = THREADS * NORM_HELD;
/// Positions one attention chunk covers: a thread each for the scores.
pub const ATTENTION_CHUNK: usize = 256;
/// Local memory of the attention: the group's queries, its trees, and the weights transposed.
pub const ATTENTION_GROUP_SEGMENT: usize = 3 * 16 * ATTENTION_CHUNK * 4;
/// The head width the attention reads (Flash-Next's 256).
pub const ATTENTION_HEAD: usize = 256;
/// Elements of one cache position: two key heads then two value heads of [`ATTENTION_HEAD`].
pub const CACHE_POSITION: usize = 1024;
/// Rows of the n-gram convolution's history: dilation 3, kernel 4.
pub const PLE_HISTORY: usize = 9;

/// The elementwise family's operations, the word at `0x20`.
pub const OP_SILU: u32 = 0;
pub const OP_MIX: u32 = 1;
pub const OP_WRITE: u32 = 2;
pub const OP_WRITE_EXCHANGE: u32 = 3;
pub const OP_SIGMOID_GATE: u32 = 4;
pub const OP_BROADCAST: u32 = 5;
pub const OP_ROTARY: u32 = 6;
pub const OP_KV_APPEND: u32 = 7;
pub const OP_ADD: u32 = 8;
/// The exchange's write with the partials added as they are (`--exchange-precision f32`).
pub const OP_WRITE_EXCHANGE_F32: u32 = 9;
/// The gated addition, `out = c + a · sigmoid(b[(j / p0) · p1 + j mod p0 + p2])`: the sigmoid gate and the
/// addition after it in one launch, the same bits.
pub const OP_GATE_ADD: u32 = 11;
/// The gated activation, `silu(a) · c`, `a` and `c` each summed over the slices of their cut contractions in ascending
/// order: its half form where `0x50` names it (one row's in `half_flat`'s order, or several rows' in the products' tile
/// under [`TILE_HALF_ARGUMENT`]), else `out`'s `f32` rows, which the pass converts into the tile its products read.
pub const OP_SILU_MUL: u32 = 12;
/// **The read's mean over the stream itself**, [`OP_MIX`]'s bits where the norm before it stored each group's scale in
/// place of its rows (several rows' read, a prompt's or a decode step's, ADR-0068): `out = (Σ_b sigmoid(a_b) · c_b) · 1/4` with `c_b = (x_b · r_b) · w_b`
/// recomputed in the norm's operations and order, `x` the stream at `c`, `r` the row's four scales at `b` (stride the
/// groups a row), `w` the norm's gains at [`OPS_GAINS_ARGUMENT`], `p0` elements between two branches' gains (zero: one
/// group of gains). The norm's rows are neither stored nor read back: 32 MB written and read a read of 1,024 rows
/// become 16 bytes a row.
pub const OP_MIX_STREAM: u32 = 13;
/// **Where [`OP_MIX_STREAM`] reads the norm's gains** (`0x68`).
pub const OPS_GAINS_ARGUMENT: usize = 0x68;
/// The copy, `out = a`: a pass's rows staged between host pages and the card's memory in whole
/// coalesced rows (the n-gram rows read once, a partial written once).
pub const OP_COPY: u32 = 10;

/// `-log2(e)`: `exp(-x)` as the base-two exponent the hardware has.
const LOG2E_NEGATED: &str = "0xbfb8aa3b";
/// **Where the elementwise family reads the slices of a cut contraction** (`0x58`): their count, then the elements
/// between two slices (`0x5c`). SiLU sums its `a` and the write its four `b` over the slices in ascending order; zero or
/// one is a contraction of one piece.
pub const SLICES_ARGUMENT: usize = 0x58;

/// **Where a norm reads the stream write fused before it** (`0x50`): `y`'s address (zero: no write), the write's
/// inputs' address, `y`'s row stride, the inputs' row stride, the first branch's input column, the slices and their
/// stride, as [`OP_WRITE`] reads them, then the slices `y` is summed over (a cut contraction's planes, in ascending
/// order) and the elements between two. Each group of the norm is a branch: `x = x + 2 sigmoid(v_g) y` is stored back
/// into the stream, then normalised.
pub const NORM_WRITE_ARGUMENT: usize = 0x50;

/// The most slices a fused write's gate inputs are summed over (`product::MOST_SLICES_SHIFT`'s sixteen): each a lane of
/// one load, read back in ascending order.
pub const GATE_MOST_SLICES: usize = 16;

/// The canonical quiet NaN.
const CANONICAL_NAN: &str = "0x7fc00000";
const MINUS_INFINITY: &str = "0xff800000";

/// `q = value / divisor`, `r = value mod divisor` on scalars, by the reciprocal `magic`
/// (`floor((2^32 - 1) / divisor)`) and one correction step, as the W4A8 programs split a workgroup.
fn split(
    out: &mut Source,
    label: &str,
    value: u32,
    quotient: u32,
    remainder: u32,
    divisor: u32,
    magic: u32,
) {
    out.line(&format!("s_mul_hi_u32 s{quotient}, s{value}, s{magic}"));
    out.line(&format!("s_mul_i32 s{remainder}, s{quotient}, s{divisor}"));
    out.line(&format!("s_sub_u32 s{remainder}, s{value}, s{remainder}"));
    out.line(&format!("s_cmp_ge_u32 s{remainder}, s{divisor}"));
    out.line(&format!("s_cbranch_scc0 {label}"));
    out.line(&format!("s_add_u32 s{quotient}, s{quotient}, 1"));
    out.line(&format!("s_sub_u32 s{remainder}, s{remainder}, s{divisor}"));
    out.label(label);
}

fn barrier(out: &mut Source) {
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
}

/// `result = sigmoid(value)` = `1 / (1 + 2^(-value * log2 e))`, `scratch` free.
pub(crate) fn sigmoid(out: &mut Source, result: u32, value: u32, scratch: u32) {
    out.line(&format!("v_mul_f32 v{scratch}, {LOG2E_NEGATED}, v{value}"));
    out.line(&format!("v_exp_f32 v{scratch}, v{scratch}"));
    out.line("s_nop 1");
    out.line(&format!("v_add_f32 v{scratch}, 1.0, v{scratch}"));
    out.line(&format!("v_rcp_f32 v{result}, v{scratch}"));
    out.line("s_nop 1");
}

/// `result = silu(value)` = `value * sigmoid(value)`, `scratch` and `scratch + 1` free.
pub(crate) fn silu(out: &mut Source, result: u32, value: u32, scratch: u32) {
    sigmoid(out, scratch + 1, value, scratch);
    out.line(&format!("v_mul_f32 v{result}, v{value}, v{}", scratch + 1));
}

/// **The sum of a value a thread over the workgroup, into `total` on every thread**: each thread's
/// value at `4 * tid`, each wave's first lane adds its 32 in lane order, every thread adds the eight
/// wave sums in wave order. `slot` holds `4 * tid`; `v[scratch .. scratch + 10]` free; `exec_save` an
/// SGPR. The order is the workgroup's, never the batch's.
fn workgroup_sum(
    out: &mut Source,
    total: u32,
    value: u32,
    slot: u32,
    scratch: u32,
    exec_save: u32,
) {
    let (lane, address) = (scratch + 8, scratch + 9);
    out.line(&format!("ds_store_b32 v{slot}, v{value}"));
    out.line("s_wait_dscnt 0x0");
    out.line(&format!("v_and_b32 v{lane}, 31, v0"));
    out.line(&format!("v_cmp_eq_u32 vcc_lo, 0, v{lane}"));
    out.line(&format!("s_and_saveexec_b32 s{exec_save}, vcc_lo"));
    out.line(&format!("v_mov_b32 v{total}, 0"));
    for quad in 0..8 {
        out.line(&format!(
            "ds_load_b128 v[{}:{}], v{slot} offset:{}",
            scratch,
            scratch + 3,
            16 * quad
        ));
        out.line("s_wait_dscnt 0x0");
        for element in 0..4 {
            out.line(&format!(
                "v_add_f32 v{total}, v{total}, v{}",
                scratch + element
            ));
        }
    }
    out.line(&format!("v_lshrrev_b32 v{address}, 5, v0"));
    out.line(&format!("v_lshlrev_b32 v{address}, 2, v{address}"));
    out.line(&format!(
        "ds_store_b32 v{address}, v{total} offset:{}",
        THREADS * 4
    ));
    out.line(&format!("s_mov_b32 exec_lo, s{exec_save}"));
    barrier(out);
    out.line(&format!("v_mov_b32 v{address}, 0"));
    out.line(&format!(
        "ds_load_b128 v[{}:{}], v{address} offset:{}",
        scratch,
        scratch + 3,
        THREADS * 4
    ));
    out.line(&format!(
        "ds_load_b128 v[{}:{}], v{address} offset:{}",
        scratch + 4,
        scratch + 7,
        THREADS * 4 + 16
    ));
    out.line("s_wait_dscnt 0x0");
    out.line(&format!("v_mov_b32 v{total}, 0"));
    for wave in 0..8 {
        out.line(&format!(
            "v_add_f32 v{total}, v{total}, v{}",
            scratch + wave
        ));
    }
    barrier(out);
}

/// One product step's arithmetic: the eight BF16 weights at `v[weights..+4]` widened into
/// `v[56..64]`, then each token's eight products at `v[values + 8 t..]` added to its partial in
/// element order.
fn product_step(out: &mut Source, weights: u32, values: u32) {
    for word in 0..4 {
        out.line(&format!(
            "v_lshlrev_b32 v{}, 16, v{}",
            56 + 2 * word,
            weights + word
        ));
        out.line(&format!(
            "v_and_b32 v{}, 0xffff0000, v{}",
            57 + 2 * word,
            weights + word
        ));
    }
    for token in 0..PRODUCT_SUBTILE as u32 {
        for element in 0..8 {
            out.line(&format!(
                "v_fmac_f32 v{}, v{}, v{}",
                10 + token,
                56 + element,
                values + 8 * token + element
            ));
        }
    }
}

/// **`y[t][o] = Σ_k f32(W[o][k]) · x[t][k]`**: a BF16 matrix (`O × K` row-major, `K` a multiple of
/// 256) over `f32` rows. One wave an output row, a workgroup eight rows and sixteen tokens in
/// sub-tiles of four; lane `l` of a step reads `W[o][256 s + 8 l .. + 8]` and each token's same
/// eight values and adds their products to its own partial in ascending `k`, then each token's 32
/// lane partials are added in lane order. Kernel arguments: `y`, `W`, `x`, `O`, `K`, `T`, `x`'s and
/// `y`'s row strides (elements), the token groups `ceil(T / 16)` and their magic.
#[must_use]
pub fn product() -> String {
    let mut out = Source::new(
        "stream_product_bf16_gfx1201_v1.s",
        "Project-owned gfx1201 BF16 matrix product over f32 rows (Flash-Next stream engine, TF-P02-138 F3b): one wave an output row over tiles of four tokens, each lane's eight-element steps in ascending k by fused multiply-adds, the 32 lane partials added in lane order; a row's bits are its own in any batch.",
    );
    out.comment("s[4:5] y, s[6:7] W, s[8:9] x, s10 O, s11 K, s12 T, s13 x stride, s14 y stride,");
    out.comment("s15 token groups, s16 their magic");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_load_dword s16, s[0:1], 0x30");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_mov_b32 s17, ttmp9");
    split(&mut out, ".Lp_split", 17, 18, 19, 15, 16);
    out.line("v_lshrrev_b32 v9, 5, v0");
    out.line("v_readfirstlane_b32 s20, v9");
    out.line("v_and_b32 v1, 31, v0");
    out.line(&format!(
        "s_lshl_b32 s21, s18, {}",
        PRODUCT_ROWS.trailing_zeros()
    ));
    out.line("s_add_u32 s21, s21, s20");
    out.line("s_cmp_ge_u32 s21, s10");
    out.line("s_cbranch_scc1 .Lp_end");
    out.comment("the weight row's base: W + 2 o K");
    out.line("s_mul_i32 s24, s21, s11");
    out.line("s_mul_hi_u32 s25, s21, s11");
    out.line("s_add_u32 s24, s24, s24");
    out.line("s_addc_u32 s25, s25, s25");
    out.line("s_add_u32 s24, s24, s6");
    out.line("s_addc_u32 s25, s25, s7");
    out.line("s_lshr_b32 s26, s11, 8");
    out.line(&format!(
        "s_lshl_b32 s22, s19, {}",
        PRODUCT_TOKENS.trailing_zeros()
    ));
    out.line("s_mov_b32 s23, s22");
    out.line("s_sub_u32 s28, s12, 1");
    out.comment("this wave's corner of the local memory, and its lanes' slots in it");
    out.line("s_lshl_b32 s29, s20, 9");
    out.line("v_lshlrev_b32 v7, 2, v1");
    out.line("v_add_u32 v7, s29, v7");
    out.line("v_lshlrev_b32 v8, 7, v1");
    out.line("v_add_u32 v8, s29, v8");
    out.label(".Lp_sub");
    out.line("s_cmp_ge_u32 s23, s12");
    out.line("s_cbranch_scc1 .Lp_end");
    out.line("v_lshlrev_b32 v2, 4, v1");
    out.line("v_lshlrev_b32 v9, 5, v1");
    for token in 0..PRODUCT_SUBTILE {
        out.comment(&format!(
            "token {token} of the sub-tile, the last token standing in past T"
        ));
        out.line(&format!("s_add_u32 s30, s23, {token}"));
        out.line("s_min_u32 s30, s30, s28");
        out.line("s_mul_i32 s30, s30, s13");
        out.line("s_lshl_b32 s30, s30, 2");
        out.line(&format!("v_add_u32 v{}, s30, v9", 3 + token));
        out.line(&format!("v_mov_b32 v{}, 0", 10 + token));
    }
    out.line("s_mov_b32 s27, 0");
    out.comment(
        "two steps in flight while two remain (their products added in step order), then one",
    );
    out.label(".Lp_step");
    out.line("s_add_u32 s30, s27, 2");
    out.line("s_cmp_gt_u32 s30, s26");
    out.line("s_cbranch_scc1 .Lp_single");
    for (step, (weights, values)) in [(20_u32, 24_u32), (64, 68)].into_iter().enumerate() {
        let offset = step * 512;
        out.line(&format!(
            "global_load_dwordx4 v[{weights}:{}], v2, s[24:25] offset:{offset}",
            weights + 3
        ));
        for token in 0..PRODUCT_SUBTILE as u32 {
            let base = values + 8 * token;
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{}, s[8:9] offset:{}",
                base,
                base + 3,
                3 + token,
                step * 1024
            ));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{}, s[8:9] offset:{}",
                base + 4,
                base + 7,
                3 + token,
                step * 1024 + 16
            ));
        }
    }
    out.line("s_wait_loadcnt 0x0");
    for (weights, values) in [(20_u32, 24_u32), (64, 68)] {
        product_step(&mut out, weights, values);
    }
    out.line("v_add_u32 v2, 1024, v2");
    for token in 0..PRODUCT_SUBTILE {
        out.line(&format!("v_add_u32 v{0}, 2048, v{0}", 3 + token));
    }
    out.line("s_add_u32 s27, s27, 2");
    out.line("s_branch .Lp_step");
    out.label(".Lp_single");
    out.line("s_cmp_lt_u32 s27, s26");
    out.line("s_cbranch_scc0 .Lp_reduce");
    out.line("global_load_dwordx4 v[20:23], v2, s[24:25]");
    for token in 0..PRODUCT_SUBTILE {
        let base = 24 + 8 * token;
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{}, s[8:9]",
            base,
            base + 3,
            3 + token
        ));
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{}, s[8:9] offset:16",
            base + 4,
            base + 7,
            3 + token
        ));
    }
    out.line("s_wait_loadcnt 0x0");
    product_step(&mut out, 20, 24);
    out.line("v_add_u32 v2, 512, v2");
    for token in 0..PRODUCT_SUBTILE {
        out.line(&format!("v_add_u32 v{0}, 1024, v{0}", 3 + token));
    }
    out.line("s_add_u32 s27, s27, 1");
    out.line("s_branch .Lp_single");
    out.label(".Lp_reduce");
    out.comment("each token's lane partials, then lane j adds token j's 32 in lane order");
    for token in 0..PRODUCT_SUBTILE {
        out.line(&format!(
            "ds_store_b32 v7, v{} offset:{}",
            10 + token,
            128 * token
        ));
    }
    out.line("s_wait_dscnt 0x0");
    out.line(&format!("v_cmp_gt_u32 vcc_lo, {PRODUCT_SUBTILE}, v1"));
    out.line("s_and_saveexec_b32 s31, vcc_lo");
    for quad in 0..8 {
        out.line(&format!(
            "ds_load_b128 v[{}:{}], v8 offset:{}",
            24 + 4 * quad,
            27 + 4 * quad,
            16 * quad
        ));
    }
    out.line("s_wait_dscnt 0x0");
    out.line("v_mov_b32 v14, 0");
    for lane in 0..32 {
        out.line(&format!("v_add_f32 v14, v14, v{}", 24 + lane));
    }
    out.line("v_add_u32 v9, s23, v1");
    out.line("v_cmp_gt_u32 vcc_lo, s12, v9");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("v_mul_lo_u32 v9, s14, v9");
    out.line("v_add_u32 v9, s21, v9");
    out.line("v_lshlrev_b32 v9, 2, v9");
    out.line("global_store_dword v9, v14, s[4:5]");
    out.line("s_mov_b32 exec_lo, s31");
    out.line(&format!("s_add_u32 s23, s23, {PRODUCT_SUBTILE}"));
    out.line(&format!("s_add_u32 s30, s22, {PRODUCT_TOKENS}"));
    out.line("s_cmp_lt_u32 s23, s30");
    out.line("s_cbranch_scc1 .Lp_sub");
    out.label(".Lp_end");
    out.line("s_endpgm");
    out.finish()
}

/// **The half form of one row's element**, `v{value}` at element `v{index}` of the row, into `s[{base}:{base}+1]` where
/// that is not zero, in the single-token products' order (`half_flat`'s pack: each eight's elements 1 and 2, 5 and 6
/// swapped). Takes `v24..v27`.
pub(crate) fn store_half_flat(out: &mut Source, value: u32, index: u32, base: u32, skip: &str) {
    out.line(&format!("s_cmp_eq_u64 s[{base}:{}], 0", base + 1));
    out.line(&format!("s_cbranch_scc1 {skip}"));
    out.line(&format!("v_cvt_f16_f32 v24, v{value}"));
    out.line(&format!("v_and_b32 v25, 1, v{index}"));
    out.line("v_lshlrev_b32 v25, 1, v25");
    out.line(&format!("v_bfe_u32 v26, v{index}, 1, 1"));
    out.line(&format!("v_and_b32 v27, -4, v{index}"));
    out.line("v_or3_b32 v27, v27, v25, v26");
    out.line("v_lshlrev_b32 v27, 1, v27");
    out.line(&format!(
        "global_store_short v27, v24, s[{base}:{}]",
        base + 1
    ));
    out.label(skip);
}

/// **Where the elementwise family reads whether its half form is the products' tile** (`0x60`, nonzero: a pass of
/// several rows, the half written into `PrefillHalf`'s sixteen-token tile at `0x50`, its conversion gone; zero: one
/// row's flat half).
pub const TILE_HALF_ARGUMENT: usize = 0x60;

/// **Where the norm reads whether its quarter's half form is the products' tile** (`0x80`), as
/// [`TILE_HALF_ARGUMENT`].
pub const NORM_TILE_HALF_ARGUMENT: usize = 0x80;

/// **Where the norm reads a pair's received partial of `y`** (`0x88`, zero: none; the pair scaling series of
/// 2026-12-12): the fused write's `y` is this card's partial and the received one is added to it as the pair's
/// all-reduce added the two into a cleared row, `0 + (own + received)`. At `0x90` their forms (bit 0: this card's own
/// rounded to BF16, bit 1: the received stored as BF16, two bytes a value at the element's index), at `0x94` the real
/// rows the exchange carried (a row past them keeps its own partial alone: a padding row no seat reads).
pub const NORM_FOLD_ARGUMENT: usize = 0x88;

/// **Where a norm stores each group's scale** (`0x98`, zero: none): `1 / sqrt(mean(x²) + eps)` of row `r` and group `g`
/// at element `r · groups + g`, the very value its rows are scaled by, so [`OP_MIX_STREAM`] recomputes a row from the
/// stream bit for bit. A norm that stores scales may name no `out` (zero), whose rows are then not stored.
pub const NORM_SCALES_ARGUMENT: usize = 0x98;

/// **The half form of one element in the products' sixteen-token tile**, `PrefillHalf`'s layout bit for bit: `v{value}`
/// of row `s{row}` at column `v{column}` of rows `s{width}` wide, into `s[{base}:{base}+1]`. Token group `g = row / 16`
/// takes `32 · width` bytes; inside it, a contraction step of 128 columns 4096 bytes, its eight runs of sixteen columns
/// 512 bytes each, a lane `token + 16 · (which eight)` sixteen bytes, and the eight halves of a lane in
/// `0, 2, 1, 3, 4, 6, 5, 7` order (the flat pack's swaps). Takes `v{v}..v{v}+4` and `s{s}`, `s{s}+1`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn store_half_tile(
    out: &mut Source,
    value: u32,
    column: u32,
    row: u32,
    width: u32,
    base: u32,
    v: u32,
    s: u32,
) {
    let (s0, s1) = (s, s + 1);
    let [h, a, b, c, d] = [v, v + 1, v + 2, v + 3, v + 4];
    out.line(&format!("s_lshr_b32 s{s0}, s{row}, 4"));
    out.line(&format!("s_mul_i32 s{s0}, s{s0}, s{width}"));
    out.line(&format!("s_lshl_b32 s{s0}, s{s0}, 5"));
    out.line(&format!("s_and_b32 s{s1}, s{row}, 15"));
    out.line(&format!("s_lshl_b32 s{s1}, s{s1}, 4"));
    out.line(&format!("s_add_u32 s{s0}, s{s0}, s{s1}"));
    out.line(&format!("v_cvt_f16_f32 v{h}, v{value}"));
    out.line(&format!("v_lshrrev_b32 v{a}, 7, v{column}"));
    out.line(&format!("v_lshlrev_b32 v{a}, 12, v{a}"));
    out.line(&format!("v_bfe_u32 v{b}, v{column}, 4, 3"));
    out.line(&format!("v_lshl_add_u32 v{a}, v{b}, 9, v{a}"));
    out.line(&format!("v_bfe_u32 v{b}, v{column}, 3, 1"));
    out.line(&format!("v_lshl_add_u32 v{a}, v{b}, 8, v{a}"));
    out.line(&format!("v_and_b32 v{b}, 1, v{column}"));
    out.line(&format!("v_lshlrev_b32 v{b}, 1, v{b}"));
    out.line(&format!("v_bfe_u32 v{c}, v{column}, 1, 1"));
    out.line(&format!("v_and_b32 v{d}, 4, v{column}"));
    out.line(&format!("v_or_b32 v{b}, v{b}, v{c}"));
    out.line(&format!("v_or_b32 v{b}, v{b}, v{d}"));
    out.line(&format!("v_lshl_add_u32 v{a}, v{b}, 1, v{a}"));
    out.line(&format!("v_add_u32 v{a}, s{s0}, v{a}"));
    out.line(&format!(
        "global_store_short v{a}, v{h}, s[{base}:{}]",
        base + 1
    ));
}

/// **The elementwise family's half form of `v{value}`** where `0x50` names one: the tile ([`store_half_tile`], row
/// `s27`, column `v1`, width `s13`) where [`TILE_HALF_ARGUMENT`] is set, else one row's flat half at element `v2`.
fn store_ops_half(out: &mut Source, value: u32, skip: &str) {
    out.line("s_cmp_eq_u64 s[44:45], 0");
    out.line(&format!("s_cbranch_scc1 {skip}"));
    out.line("s_cmp_eq_u32 s50, 0");
    out.line(&format!("s_cbranch_scc1 {skip}_flat"));
    // the flat form's temporaries and v28: the program's thirty-two registers
    store_half_tile(out, value, 1, 27, 13, 44, 24, 52);
    out.line(&format!("s_branch {skip}"));
    out.label(&format!("{skip}_flat"));
    store_half_flat(out, value, 2, 44, &format!("{skip}_flat_done"));
    out.label(skip);
}

/// **A grouped root-mean-square norm**: for row `r` and group `g` of `group` elements,
/// `out = x · (1 / sqrt(mean(x²) + eps)) · w`, the weight `w` indexed by the element within its
/// group and, when `weight groups` is not one, by the group too (a four-branch stream's own gains).
/// The weight is the effective one: a zero-centred norm's `1 + w` is formed at load. One workgroup a
/// row and group. Kernel arguments: `out`, `in`, `w`, `group`, `groups`, `in`'s row and group
/// strides, `out`'s row and group strides (elements), the weight groups (1 or `groups`), `eps`,
/// `1 / group`, the magic of `groups`, then at `0x40` the quarter rows (`out · 0.25` at `out`'s place, exact: the
/// routed stream's read scales its products' input by a quarter) or zero, and at `0x48` their half form for a
/// single-token product (one row, `half_flat`'s order; under [`NORM_TILE_HALF_ARGUMENT`] several rows' in the products'
/// sixteen-token tile) or zero. A group is at most [`NORM_MOST_GROUP`] elements.
#[must_use]
pub fn norm() -> String {
    let mut out = Source::new(
        "stream_norm_gfx1201_v1.s",
        "Project-owned gfx1201 grouped root-mean-square norm (Flash-Next stream engine, TF-P02-138 F3b): one workgroup a row and group, each thread holding its elements in registers between the two loops, its squares in ascending element order, each wave's lanes added in lane order and the eight wave sums in wave order, then x * (1 / sqrt(sum / n + eps)) * w; a row's bits are its own.",
    );
    out.comment("s[4:5] out, s[6:7] in, s[8:9] w, s10 group, s11 groups, s12 in row stride,");
    out.comment(
        "s13 in group stride, s14 out row stride, s15 out group stride, s16 weight groups,",
    );
    out.comment("s17 eps, s18 1 / group, s19 the magic of groups");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx8 s[12:19], s[0:1], 0x20");
    out.comment("s[32:33] the quarter rows or zero, s[34:35] their half form or zero");
    out.line("s_load_dwordx4 s[32:35], s[0:1], 0x40");
    out.comment("the write fused before the norm (zero `y`: none): s[36:37] y, s[38:39] the write's inputs, s40 y's row");
    out.comment("stride, s41 the inputs' row stride, s42 the branches' first input, s43 the slices, s44 their stride");
    out.line(&format!(
        "s_load_dwordx8 s[36:43], s[0:1], {NORM_WRITE_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dword s44, s[0:1], {:#x}",
        NORM_WRITE_ARGUMENT + 0x20
    ));
    out.comment(
        "s50 the slices `y` is summed over (zero or one: none), s51 the elements between two",
    );
    out.line(&format!(
        "s_load_dwordx2 s[50:51], s[0:1], {:#x}",
        NORM_WRITE_ARGUMENT + 0x24
    ));
    out.comment("s56: the quarter's half form is the products' tile (several rows) rather than one row's flat half");
    out.line(&format!(
        "s_load_dword s56, s[0:1], {NORM_TILE_HALF_ARGUMENT:#x}"
    ));
    out.comment(
        "s[60:61] a pair's received partial of `y` (zero: none), s62 the forms, s63 the real rows",
    );
    out.line(&format!(
        "s_load_dwordx4 s[60:63], s[0:1], {NORM_FOLD_ARGUMENT:#x}"
    ));
    out.comment("s[64:65] where each group's scale is stored, or zero");
    out.line(&format!(
        "s_load_dwordx2 s[64:65], s[0:1], {NORM_SCALES_ARGUMENT:#x}"
    ));
    out.line("s_wait_kmcnt 0x0");
    out.line("s_mov_b32 s20, ttmp9");
    split(&mut out, ".Ln_split", 20, 21, 22, 11, 19);
    out.line("s_mul_i32 s23, s21, s12");
    out.line("s_mul_i32 s24, s22, s13");
    out.line("s_add_u32 s23, s23, s24");
    out.line("s_mul_i32 s24, s21, s14");
    out.line("s_mul_i32 s25, s22, s15");
    out.line("s_add_u32 s24, s24, s25");
    out.line("s_cmp_eq_u32 s16, 1");
    out.line("s_cselect_b32 s25, 0, s22");
    out.line("s_mul_i32 s25, s25, s10");
    out.line("s_add_u32 s26, s10, 255");
    out.line("s_lshr_b32 s26, s26, 8");
    out.comment(
        "the fused write's gate of this group's branch: 2 sigmoid(v), v the slices' ascending sum",
    );
    out.line("s_cmp_eq_u64 s[36:37], 0");
    out.line("s_cbranch_scc1 .Ln_unwritten");
    out.line("s_mul_i32 s45, s21, s41");
    out.line("s_add_u32 s45, s45, s42");
    out.line("s_add_u32 s45, s45, s22");
    out.line("s_lshl_b32 s45, s45, 2");
    out.comment("every slice's input a lane's (at most `GATE_MOST_SLICES`, in v72 before the loads that hold it), one");
    out.comment("wait, then added in ascending order");
    out.line("s_lshl_b32 s47, s44, 2");
    out.line("v_and_b32 v73, 31, v0");
    out.line("v_cmp_gt_u32 vcc_lo, s43, v73");
    out.line("s_and_saveexec_b32 s48, vcc_lo");
    out.line("v_mul_lo_u32 v73, s47, v73");
    out.line("v_add_u32 v73, s45, v73");
    out.line("global_load_dword v72, v73, s[38:39]");
    out.line("s_mov_b32 exec_lo, s48");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_readlane_b32 s46, v72, 0");
    out.line("v_mov_b32 v20, s46");
    for slice in 1..GATE_MOST_SLICES {
        out.line(&format!("s_cmp_gt_u32 s43, {slice}"));
        out.line("s_cbranch_scc0 .Ln_write_summed");
        out.line(&format!("v_readlane_b32 s46, v72, {slice}"));
        out.line("v_add_f32 v20, s46, v20");
    }
    out.label(".Ln_write_summed");
    sigmoid(&mut out, 29, 20, 21);
    out.line("v_add_f32 v29, v29, v29");
    out.line("s_mul_i32 s49, s21, s40");
    out.label(".Ln_unwritten");
    // **The row's values are held in registers between the two loops**: thread `t` holds elements
    // `t + 256 i` in `v[40 + i]` (zero past the group, whose square adds `+0` to a sum that is never
    // `-0`: the same bits as the lane that skipped it), every load of a loop issued before one wait.
    // The squares are added in ascending `i` as the walk added them, and the scale reads the very
    // values the stream was written with, so a row's bits are the walk's.
    let held = |i: usize| 40 + i as u32;
    let side = |i: usize| 56 + i as u32;
    let slice = |i: usize| 72 + i as u32;
    // `body(out, i)` for every held element the group has: `s26` of them, `v3` its element, `exec`
    // the lanes inside the group (restored from `s28` after)
    let each = |out: &mut Source, tag: &str, body: &dyn Fn(&mut Source, usize)| {
        for i in 0..NORM_HELD {
            out.line(&format!("s_cmp_le_u32 s26, {i}"));
            out.line(&format!("s_cbranch_scc1 {tag}_end"));
            out.line(&format!("v_add_u32 v3, 0x{:x}, v0", THREADS * i));
            out.line("v_cmp_gt_u32 vcc_lo, s10, v3");
            out.line("s_and_saveexec_b32 s28, vcc_lo");
            body(out, i);
            out.line("s_mov_b32 exec_lo, s28");
        }
        out.label(&format!("{tag}_end"));
    };
    for i in 0..NORM_HELD {
        out.line(&format!("v_mov_b32 v{}, 0", held(i)));
    }
    each(&mut out, ".Ln_load", &|out, i| {
        out.line("v_add_u32 v4, s23, v3");
        out.line("v_lshlrev_b32 v4, 2, v4");
        out.line(&format!("global_load_dword v{}, v4, s[6:7]", held(i)));
    });
    out.comment(
        "the write, `x = x + 2 sigmoid(v) y`, stored back into the stream before it is squared",
    );
    out.line("s_cmp_eq_u64 s[36:37], 0");
    out.line("s_cbranch_scc1 .Ln_square");
    each(&mut out, ".Ln_y_load", &|out, i| {
        out.line("v_add_u32 v21, s49, v3");
        out.line("v_lshlrev_b32 v21, 2, v21");
        out.line(&format!("global_load_dword v{}, v21, s[36:37]", side(i)));
    });
    out.comment("`y`'s slices, added in ascending order");
    out.line("s_lshl_b32 s53, s51, 2");
    out.line("s_mov_b32 s52, 1");
    out.line("s_mov_b32 s54, 0");
    out.label(".Ln_y_slices");
    out.line("s_cmp_lt_u32 s52, s50");
    out.line("s_cbranch_scc0 .Ln_y_summed");
    out.line("s_add_u32 s54, s54, s53");
    each(&mut out, ".Ln_y_slice", &|out, i| {
        out.line("v_add_u32 v21, s49, v3");
        out.line("v_lshlrev_b32 v21, 2, v21");
        out.line("v_add_u32 v21, s54, v21");
        out.line(&format!("global_load_dword v{}, v21, s[36:37]", slice(i)));
    });
    out.line("s_wait_loadcnt 0x0");
    each(&mut out, ".Ln_y_add", &|out, i| {
        out.line(&format!(
            "v_add_f32 v{}, v{}, v{}",
            side(i),
            side(i),
            slice(i)
        ));
    });
    out.line("s_add_u32 s52, s52, 1");
    out.line("s_branch .Ln_y_slices");
    out.label(".Ln_y_summed");
    out.line("s_wait_loadcnt 0x0");
    out.comment("**a pair's received partial added**, `0 + (own + received)` in the forms the all-reduce's add read");
    out.line("s_cmp_eq_u64 s[60:61], 0");
    out.line("s_cbranch_scc1 .Ln_unfolded");
    out.line("s_cmp_ge_u32 s21, s63");
    out.line("s_cbranch_scc0 .Ln_real_row");
    out.comment(
        "a padding row reads the cleared row's `+0`, as the exchange summed only the real rows",
    );
    each(&mut out, ".Ln_padding", &|out, i| {
        out.line(&format!("v_mov_b32 v{}, 0", side(i)));
    });
    out.line("s_branch .Ln_unfolded");
    out.label(".Ln_real_row");
    out.line("s_bitcmp1_b32 s62, 0");
    out.line("s_cbranch_scc0 .Ln_own_kept");
    each(&mut out, ".Ln_own_round", &|out, i| {
        round_bf16(out, slice(i), side(i));
        out.line(&format!("v_mov_b32 v{}, v{}", side(i), slice(i)));
    });
    out.label(".Ln_own_kept");
    out.line("s_bitcmp1_b32 s62, 1");
    out.line("s_cbranch_scc0 .Ln_received_f32");
    each(&mut out, ".Ln_received_bf16", &|out, i| {
        out.line("v_add_u32 v21, s49, v3");
        out.line("v_lshlrev_b32 v21, 1, v21");
        out.line(&format!("global_load_u16 v{}, v21, s[60:61]", slice(i)));
    });
    out.line("s_wait_loadcnt 0x0");
    each(&mut out, ".Ln_received_widened", &|out, i| {
        out.line(&format!("v_lshlrev_b32 v{0}, 16, v{0}", slice(i)));
    });
    out.line("s_branch .Ln_received");
    out.label(".Ln_received_f32");
    each(&mut out, ".Ln_received_f32_load", &|out, i| {
        out.line("v_add_u32 v21, s49, v3");
        out.line("v_lshlrev_b32 v21, 2, v21");
        out.line(&format!("global_load_dword v{}, v21, s[60:61]", slice(i)));
    });
    out.label(".Ln_received");
    out.line("s_wait_loadcnt 0x0");
    each(&mut out, ".Ln_fold", &|out, i| {
        out.line(&format!(
            "v_add_f32 v{}, v{}, v{}",
            side(i),
            side(i),
            slice(i)
        ));
        out.comment("the cleared row's zero, as the add added it (a `-0` sum becomes `+0`)");
        out.line(&format!("v_add_f32 v{0}, 0, v{0}", side(i)));
    });
    out.label(".Ln_unfolded");
    each(&mut out, ".Ln_write", &|out, i| {
        out.line(&format!("v_mul_f32 v23, v29, v{}", side(i)));
        out.line(&format!("v_add_f32 v{}, v{}, v23", held(i), held(i)));
        out.line("v_add_u32 v4, s23, v3");
        out.line("v_lshlrev_b32 v4, 2, v4");
        out.line(&format!("global_store_dword v4, v{}, s[6:7]", held(i)));
    });
    out.label(".Ln_square");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_mov_b32 v2, 0");
    for i in 0..NORM_HELD {
        out.line(&format!("v_fmac_f32 v2, v{}, v{}", held(i), held(i)));
    }
    out.comment("the weights loaded while the workgroup sums");
    each(&mut out, ".Ln_w_load", &|out, i| {
        out.line("v_add_u32 v20, s25, v3");
        out.line("v_lshlrev_b32 v20, 2, v20");
        out.line(&format!("global_load_dword v{}, v20, s[8:9]", side(i)));
    });
    out.line("v_lshlrev_b32 v6, 2, v0");
    workgroup_sum(&mut out, 8, 2, 6, 10, 28);
    out.line("v_mul_f32 v8, s18, v8");
    out.line("v_add_f32 v8, s17, v8");
    out.line("v_sqrt_f32 v8, v8");
    out.line("s_nop 1");
    out.line("v_rcp_f32 v8, v8");
    out.line("s_nop 1");
    out.comment("the group's scale, by the first lane, where scales are named");
    out.line("s_cmp_eq_u64 s[64:65], 0");
    out.line("s_cbranch_scc1 .Ln_unscaled");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v0");
    out.line("s_and_saveexec_b32 s66, vcc_lo");
    out.line("s_mul_i32 s67, s21, s11");
    out.line("s_add_u32 s67, s67, s22");
    out.line("s_lshl_b32 s67, s67, 2");
    out.line("v_mov_b32 v22, s67");
    out.line("global_store_dword v22, v8, s[64:65]");
    out.line("s_mov_b32 exec_lo, s66");
    out.label(".Ln_unscaled");
    out.line("s_wait_loadcnt 0x0");
    each(&mut out, ".Ln_scale", &|out, i| {
        out.line("v_add_u32 v22, s24, v3");
        out.line("v_lshlrev_b32 v22, 2, v22");
        out.line(&format!("v_mul_f32 v5, v{}, v8", held(i)));
        out.line(&format!("v_mul_f32 v5, v5, v{}", side(i)));
        out.comment("the rows where `out` is named (a norm that stores its scales may name none)");
        out.line("s_cmp_eq_u64 s[4:5], 0");
        out.line(&format!("s_cbranch_scc1 .Ln_unnormed{i}"));
        out.line("global_store_dword v22, v5, s[4:5]");
        out.label(&format!(".Ln_unnormed{i}"));
        out.comment("the quarter rows, out * 0.25 exactly, at out's place where they are named; then their half form in");
        out.comment(
            "the single-token products' order (each eight's elements 1 and 2, 5 and 6 swapped: `half_flat`'s pack)",
        );
        out.comment(
            "where it is named, from the same quarter: a read whose products take the half form alone names no rows",
        );
        out.line("v_mul_f32 v23, 0.25, v5");
        out.line("s_cmp_eq_u64 s[32:33], 0");
        out.line(&format!("s_cbranch_scc1 .Ln_unquartered{i}"));
        out.line("global_store_dword v22, v23, s[32:33]");
        out.label(&format!(".Ln_unquartered{i}"));
        out.line("v_lshrrev_b32 v28, 2, v22");
        out.line("s_cmp_eq_u64 s[34:35], 0");
        out.line(&format!("s_cbranch_scc1 .Ln_stored{i}"));
        out.line("s_cmp_eq_u32 s56, 0");
        out.line(&format!("s_cbranch_scc1 .Ln_flat{i}"));
        out.comment("the tile: row s21, its column the element less the row's start (s21 * s14), rows s14 wide");
        out.line("s_mul_i32 s57, s21, s14");
        out.line("v_subrev_nc_u32 v29, s57, v28");
        store_half_tile(out, 23, 29, 21, 14, 34, 30, 58);
        out.line(&format!("s_branch .Ln_stored{i}"));
        out.label(&format!(".Ln_flat{i}"));
        store_half_flat(out, 23, 28, 34, &format!(".Ln_half_stored{i}"));
        out.label(&format!(".Ln_stored{i}"));
    });
    out.line("s_endpgm");
    out.finish()
}

/// `result = bf16(value)` as a binary32: ties to even, every NaN `0x7fc0_0000` (the exchange's
/// rounding, ADR-0050 amendment of 2026-11-12 §8.3).
fn round_bf16(out: &mut Source, result: u32, value: u32) {
    out.line(&format!("v_bfe_u32 v{result}, v{value}, 16, 1"));
    out.line(&format!(
        "v_add3_u32 v{result}, v{value}, 0x7fff, v{result}"
    ));
    out.line(&format!("v_and_b32 v{result}, 0xffff0000, v{result}"));
    out.line(&format!("v_cmp_u_f32 vcc_lo, v{value}, v{value}"));
    out.line(&format!(
        "v_cndmask_b32_e64 v{result}, v{result}, {CANONICAL_NAN}, vcc_lo"
    ));
}

/// **The elementwise family** (one workgroup a row and 256 elements of it; the operation at `0x20`):
///
/// - [`OP_SILU`]: `out = silu(a)`;
/// - [`OP_MIX`]: the gated-residual read's mean, `out = (Σ_b sigmoid(a_b) · c_b) · 1/4` over the
///   four branches (`width` apart) of the gate `a` and the normed stream `c`;
/// - [`OP_MIX_STREAM`]: the same mean with `c_b = (x_b · r_b) · w_b` recomputed from the stream `c`, the norm's scales
///   `b` and its gains at [`OPS_GAINS_ARGUMENT`];
/// - [`OP_WRITE`]: the gated-residual write, `R_b = R_b + 2 sigmoid(v_b) · y` with `y` from `a`,
///   the four `v` of the row at `b + p0`, `R` the output's row, branches `width` apart;
/// - [`OP_WRITE_EXCHANGE`]: the same with `y = bf16(a) + bf16(c)`, the pair's two partials;
/// - [`OP_WRITE_EXCHANGE_F32`]: the same with `y = a + c`, the exact exchange;
/// - [`OP_SIGMOID_GATE`]: `out = a · sigmoid(b[(j / p0) · p1 + j mod p0 + p2])`;
/// - [`OP_BROADCAST`]: `out_b = a` for the four branches;
/// - [`OP_ROTARY`]: the rotate-half rotary of the first 64 elements of each head of `a` (head
///   stride `p0`), in place, at the row's position (`b`, a word a row) from the table `c`
///   (`[position][32]` cosines then sines);
/// - [`OP_KV_APPEND`]: the row as half precision into the cache `out` at the row's slot (`b`, a word
///   a row; `p0` elements a slot);
/// - [`OP_ADD`]: `out = a + c`;
/// - [`OP_COPY`]: `out = a`, every bit as read;
/// - [`OP_GATE_ADD`]: `out = c + a · sigmoid(b[(j / p0) · p1 + j mod p0 + p2])`;
/// - [`OP_SILU_MUL`]: `out = silu(Σ a) · Σ c`, the `f32` rows or a single row's flat half form.
///
/// Kernel arguments: `out`, `a`, `b`, `c`, the operation, `width`, `rows`, `ceil(width / 256)`, its
/// magic, the row strides of `a`, `b`, `out` and `c` (elements), `p0`, `p1`, `p2`, then at `0x50` where SiLU and the
/// mix also write their half form, or zero: one row's for the single-token products (`half_flat`'s order), or under
/// [`TILE_HALF_ARGUMENT`] several rows' in the products' sixteen-token tile ([`store_half_tile`]).
#[must_use]
pub fn ops() -> String {
    let mut out = Source::new(
        "stream_ops_gfx1201_v1.s",
        "Project-owned gfx1201 elementwise family of the Flash-Next stream engine (TF-P02-138 F3b): SiLU, the gated-residual read's branch mean, its write and the exchange's write with BF16 partials, the sigmoid gate, the broadcast into four branches, the partial rotate-half rotary, the half-precision cache append, and the addition; one thread an element, a row's bits its own.",
    );
    out.comment("s[4:5] out, s[6:7] a, s[8:9] b, s[10:11] c, s12 operation, s13 width, s14 rows,");
    out.comment("s15 chunks, s16 their magic, s17 a stride, s18 b stride, s19 out stride,");
    out.comment("s20 c stride, s21 p0, s22 p1, s23 p2");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx8 s[12:19], s[0:1], 0x20");
    out.line("s_load_dwordx4 s[20:23], s[0:1], 0x40");
    out.comment("s[44:45] the half form of a single row's output (SiLU and the mix) or zero");
    out.line("s_load_dwordx2 s[44:45], s[0:1], 0x50");
    out.comment("s46 the slices SiLU's `a` and the write's `b` are summed over (zero or one: none), s47 the");
    out.comment("elements between two slices");
    out.line(&format!(
        "s_load_dwordx2 s[46:47], s[0:1], {SLICES_ARGUMENT:#x}"
    ));
    out.comment(
        "s50: the half form is the products' tile (several rows) rather than one row's flat half",
    );
    out.line(&format!(
        "s_load_dword s50, s[0:1], {TILE_HALF_ARGUMENT:#x}"
    ));
    out.comment("s[60:61] the norm's gains the mix over the stream reads, or zero");
    out.line(&format!(
        "s_load_dwordx2 s[60:61], s[0:1], {OPS_GAINS_ARGUMENT:#x}"
    ));
    out.line("s_wait_kmcnt 0x0");
    out.line("s_mov_b32 s26, ttmp9");
    split(&mut out, ".Lo_split", 26, 27, 28, 15, 16);
    out.line("s_lshl_b32 s29, s28, 8");
    out.line("v_add_u32 v1, s29, v0");
    out.line("v_cmp_gt_u32 vcc_lo, s13, v1");
    out.line("s_and_saveexec_b32 s30, vcc_lo");
    out.line("s_cbranch_execz .Lo_end");
    out.line("s_mul_i32 s31, s27, s17");
    out.line("s_mul_i32 s33, s27, s18");
    out.line("s_mul_i32 s34, s27, s19");
    out.line("s_mul_i32 s35, s27, s20");
    for (op, label) in [
        (OP_SILU, ".Lo_silu"),
        (OP_MIX, ".Lo_mix"),
        (OP_MIX_STREAM, ".Lo_mix_stream"),
        (OP_WRITE, ".Lo_write"),
        (OP_WRITE_EXCHANGE, ".Lo_write"),
        (OP_WRITE_EXCHANGE_F32, ".Lo_write"),
        (OP_SIGMOID_GATE, ".Lo_gate"),
        (OP_BROADCAST, ".Lo_broadcast"),
        (OP_ROTARY, ".Lo_rotary"),
        (OP_KV_APPEND, ".Lo_append"),
        (OP_ADD, ".Lo_add"),
        (OP_COPY, ".Lo_copy"),
        (OP_GATE_ADD, ".Lo_gate"),
        (OP_SILU_MUL, ".Lo_silu_mul"),
    ] {
        out.line(&format!("s_cmp_eq_u32 s12, {op}"));
        out.line(&format!("s_cbranch_scc1 {label}"));
    }
    out.line("s_branch .Lo_end");

    out.label(".Lo_silu");
    out.line("v_add_u32 v2, s31, v1");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("s_wait_loadcnt 0x0");
    out.comment("the slices of a cut contraction, added in ascending order");
    out.line("s_lshl_b32 s49, s47, 2");
    out.line("s_mov_b32 s48, 1");
    out.label(".Lo_silu_slices");
    out.line("s_cmp_lt_u32 s48, s46");
    out.line("s_cbranch_scc0 .Lo_silu_summed");
    out.line("v_add_u32 v2, s49, v2");
    out.line("global_load_dword v10, v2, s[6:7]");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_add_f32 v3, v3, v10");
    out.line("s_add_u32 s48, s48, 1");
    out.line("s_branch .Lo_silu_slices");
    out.label(".Lo_silu_summed");
    silu(&mut out, 4, 3, 5);
    out.line("v_add_u32 v2, s34, v1");
    out.line("v_lshlrev_b32 v9, 2, v2");
    out.line("global_store_dword v9, v4, s[4:5]");
    store_ops_half(&mut out, 4, ".Lo_silu_half");
    out.line("s_branch .Lo_end");

    out.label(".Lo_mix");
    for branch in 0..4 {
        out.line(&format!("s_mul_i32 s36, s13, {branch}"));
        out.line("v_add_u32 v2, s31, v1");
        out.line("v_add_u32 v2, s36, v2");
        out.line("v_lshlrev_b32 v2, 2, v2");
        out.line("global_load_dword v3, v2, s[6:7]");
        out.line("v_add_u32 v2, s35, v1");
        out.line("v_add_u32 v2, s36, v2");
        out.line("v_lshlrev_b32 v2, 2, v2");
        out.line("global_load_dword v4, v2, s[10:11]");
        out.line("s_wait_loadcnt 0x0");
        sigmoid(&mut out, 5, 3, 6);
        if branch == 0 {
            out.line("v_mul_f32 v7, v5, v4");
        } else {
            out.line("v_mul_f32 v5, v5, v4");
            out.line("v_add_f32 v7, v7, v5");
        }
    }
    out.line("v_mul_f32 v7, 0x3e800000, v7");
    out.line("v_add_u32 v2, s34, v1");
    out.line("v_lshlrev_b32 v9, 2, v2");
    out.line("global_store_dword v9, v7, s[4:5]");
    store_ops_half(&mut out, 7, ".Lo_mix_half");
    out.line("s_branch .Lo_end");

    // **The mix over the stream** ([`OP_MIX_STREAM`]): every branch's gate input, stream value and gain loaded before
    // one wait, the row's four scales as scalars, then `c_b = (x_b · r_b) · w_b` in the norm's operations and order
    // and the sum in `OP_MIX`'s
    out.label(".Lo_mix_stream");
    out.line("s_lshl_b32 s40, s33, 2");
    out.line("s_load_dwordx4 s[56:59], s[8:9], s40");
    for branch in 0..4u32 {
        out.line(&format!("s_mul_i32 s36, s13, {branch}"));
        out.line("v_add_u32 v2, s31, v1");
        out.line("v_add_u32 v2, s36, v2");
        out.line("v_lshlrev_b32 v2, 2, v2");
        out.line(&format!("global_load_dword v{}, v2, s[6:7]", 10 + branch));
        out.line("v_add_u32 v2, s35, v1");
        out.line("v_add_u32 v2, s36, v2");
        out.line("v_lshlrev_b32 v2, 2, v2");
        out.line(&format!("global_load_dword v{}, v2, s[10:11]", 14 + branch));
        out.line(&format!("s_mul_i32 s37, s21, {branch}"));
        out.line("v_add_u32 v2, s37, v1");
        out.line("v_lshlrev_b32 v2, 2, v2");
        out.line(&format!("global_load_dword v{}, v2, s[60:61]", 18 + branch));
    }
    out.line("s_wait_kmcnt 0x0");
    out.line("s_wait_loadcnt 0x0");
    for branch in 0..4u32 {
        out.line(&format!("v_mov_b32 v8, s{}", 56 + branch));
        out.line(&format!("v_mul_f32 v4, v{}, v8", 14 + branch));
        out.line(&format!("v_mul_f32 v4, v4, v{}", 18 + branch));
        sigmoid(&mut out, 5, 10 + branch, 6);
        if branch == 0 {
            out.line("v_mul_f32 v7, v5, v4");
        } else {
            out.line("v_mul_f32 v5, v5, v4");
            out.line("v_add_f32 v7, v7, v5");
        }
    }
    out.line("v_mul_f32 v7, 0x3e800000, v7");
    out.line("v_add_u32 v2, s34, v1");
    out.line("v_lshlrev_b32 v9, 2, v2");
    out.line("global_store_dword v9, v7, s[4:5]");
    store_ops_half(&mut out, 7, ".Lo_mix_stream_half");
    out.line("s_branch .Lo_end");

    out.label(".Lo_write");
    out.line("v_add_u32 v2, s31, v1");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line("global_load_dword v8, v2, s[6:7]");
    out.line(&format!("s_cmp_eq_u32 s12, {OP_WRITE_EXCHANGE_F32}"));
    out.line("s_cbranch_scc1 .Lo_sum");
    out.line(&format!("s_cmp_eq_u32 s12, {OP_WRITE_EXCHANGE}"));
    out.line("s_cbranch_scc0 .Lo_plain");
    out.line("v_add_u32 v2, s35, v1");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line("global_load_dword v9, v2, s[10:11]");
    out.line("s_wait_loadcnt 0x0");
    round_bf16(&mut out, 10, 8);
    round_bf16(&mut out, 11, 9);
    out.line("v_add_f32 v8, v10, v11");
    out.line("s_branch .Lo_plain");
    out.label(".Lo_sum");
    out.line("v_add_u32 v2, s35, v1");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line("global_load_dword v9, v2, s[10:11]");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_add_f32 v8, v8, v9");
    out.label(".Lo_plain");
    out.line("s_wait_loadcnt 0x0");
    out.comment("the row's four write pre-activations, as scalars");
    out.line("s_add_u32 s40, s33, s21");
    out.line("s_lshl_b32 s40, s40, 2");
    out.line("s_load_dwordx4 s[36:39], s[8:9], s40");
    out.line("s_wait_kmcnt 0x0");
    for branch in 0..4 {
        out.line(&format!("v_mov_b32 v{}, s{}", 20 + branch, 36 + branch));
    }
    out.comment("the slices of a cut contraction, added in ascending order");
    out.line("s_lshl_b32 s49, s47, 2");
    out.line("s_mov_b32 s48, 1");
    out.label(".Lo_write_slices");
    out.line("s_cmp_lt_u32 s48, s46");
    out.line("s_cbranch_scc0 .Lo_write_summed");
    out.line("s_add_u32 s40, s40, s49");
    out.line("s_load_dwordx4 s[36:39], s[8:9], s40");
    out.line("s_wait_kmcnt 0x0");
    for branch in 0..4 {
        out.line(&format!(
            "v_add_f32 v{0}, s{1}, v{0}",
            20 + branch,
            36 + branch
        ));
    }
    out.line("s_add_u32 s48, s48, 1");
    out.line("s_branch .Lo_write_slices");
    out.label(".Lo_write_summed");
    for branch in 0..4 {
        out.line(&format!("v_mov_b32 v3, v{}", 20 + branch));
        sigmoid(&mut out, 4, 3, 5);
        out.line("v_add_f32 v4, v4, v4");
        out.line(&format!("s_mul_i32 s41, s13, {branch}"));
        out.line("v_add_u32 v2, s34, v1");
        out.line("v_add_u32 v2, s41, v2");
        out.line("v_lshlrev_b32 v2, 2, v2");
        out.line("global_load_dword v6, v2, s[4:5]");
        out.line("s_wait_loadcnt 0x0");
        out.line("v_mul_f32 v7, v4, v8");
        out.line("v_add_f32 v6, v6, v7");
        out.line("global_store_dword v2, v6, s[4:5]");
    }
    out.line("s_branch .Lo_end");

    out.label(".Lo_gate");
    out.divide("v1", "s21", 12, 13, 14);
    out.line("v_mul_lo_u32 v15, s22, v12");
    out.line("v_add_u32 v15, v15, v13");
    out.line("v_add_u32 v15, s23, v15");
    out.line("v_add_u32 v15, s33, v15");
    out.line("v_lshlrev_b32 v15, 2, v15");
    out.line("global_load_dword v3, v15, s[8:9]");
    out.line("v_add_u32 v2, s31, v1");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line("global_load_dword v4, v2, s[6:7]");
    out.line("s_wait_loadcnt 0x0");
    sigmoid(&mut out, 5, 3, 6);
    out.line("v_mul_f32 v4, v4, v5");
    out.comment("the gated addition: `c + gated`, the addition's own order");
    out.line(&format!("s_cmp_eq_u32 s12, {OP_GATE_ADD}"));
    out.line("s_cbranch_scc0 .Lo_gate_store");
    out.line("v_add_u32 v2, s35, v1");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line("global_load_dword v16, v2, s[10:11]");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_add_f32 v4, v16, v4");
    out.label(".Lo_gate_store");
    out.line("v_add_u32 v2, s34, v1");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line("global_store_dword v2, v4, s[4:5]");
    out.line("s_branch .Lo_end");

    out.label(".Lo_broadcast");
    out.line("v_add_u32 v2, s31, v1");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("s_wait_loadcnt 0x0");
    for branch in 0..4 {
        out.line(&format!("s_mul_i32 s36, s13, {branch}"));
        out.line("v_add_u32 v2, s34, v1");
        out.line("v_add_u32 v2, s36, v2");
        out.line("v_lshlrev_b32 v2, 2, v2");
        out.line("global_store_dword v2, v3, s[4:5]");
    }
    out.line("s_branch .Lo_end");

    out.label(".Lo_rotary");
    out.comment("element j is pair i = j mod 32 of head h = j / 32");
    out.line("s_lshl_b32 s36, s27, 2");
    out.line("s_load_dword s37, s[8:9], s36");
    out.line("s_wait_kmcnt 0x0");
    out.line("v_lshrrev_b32 v2, 5, v1");
    out.line("v_and_b32 v3, 31, v1");
    out.line("v_mul_lo_u32 v2, s21, v2");
    out.line("v_add_u32 v2, s31, v2");
    out.line("v_add_u32 v2, v3, v2");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line("global_load_dword v4, v2, s[6:7]");
    out.line("global_load_dword v5, v2, s[6:7] offset:128");
    out.line("s_lshl_b32 s38, s37, 6");
    out.line("v_add_u32 v6, s38, v3");
    out.line("v_lshlrev_b32 v6, 2, v6");
    out.line("global_load_dword v7, v6, s[10:11]");
    out.line("global_load_dword v8, v6, s[10:11] offset:128");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_mul_f32 v9, v4, v7");
    out.line("v_mul_f32 v10, v5, v8");
    out.line("v_sub_f32 v9, v9, v10");
    out.line("v_mul_f32 v11, v5, v7");
    out.line("v_mul_f32 v12, v4, v8");
    out.line("v_add_f32 v11, v11, v12");
    out.line("global_store_dword v2, v9, s[6:7]");
    out.line("global_store_dword v2, v11, s[6:7] offset:128");
    out.line("s_branch .Lo_end");

    out.label(".Lo_append");
    out.line("s_lshl_b32 s36, s27, 2");
    out.line("s_load_dword s37, s[8:9], s36");
    out.line("s_wait_kmcnt 0x0");
    out.line("v_add_u32 v2, s31, v1");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("s_mul_i32 s38, s37, s21");
    out.line("v_add_u32 v4, s38, v1");
    out.line("v_lshlrev_b32 v4, 1, v4");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_cvt_f16_f32 v3, v3");
    out.line("global_store_short v4, v3, s[4:5]");
    out.line("s_branch .Lo_end");

    out.label(".Lo_silu_mul");
    out.line("v_add_u32 v2, s31, v1");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("v_add_u32 v6, s35, v1");
    out.line("v_lshlrev_b32 v6, 2, v6");
    out.line("global_load_dword v11, v6, s[10:11]");
    out.line("s_wait_loadcnt 0x0");
    out.comment("the slices of both cut contractions, each added in ascending order");
    out.line("s_lshl_b32 s49, s47, 2");
    out.line("s_mov_b32 s48, 1");
    out.label(".Lo_silu_mul_slices");
    out.line("s_cmp_lt_u32 s48, s46");
    out.line("s_cbranch_scc0 .Lo_silu_mul_summed");
    out.line("v_add_u32 v2, s49, v2");
    out.line("v_add_u32 v6, s49, v6");
    out.line("global_load_dword v10, v2, s[6:7]");
    out.line("global_load_dword v12, v6, s[10:11]");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_add_f32 v3, v3, v10");
    out.line("v_add_f32 v11, v11, v12");
    out.line("s_add_u32 s48, s48, 1");
    out.line("s_branch .Lo_silu_mul_slices");
    out.label(".Lo_silu_mul_summed");
    silu(&mut out, 4, 3, 5);
    out.line("v_mul_f32 v4, v4, v11");
    out.line("v_add_u32 v2, s34, v1");
    out.line("s_cmp_eq_u64 s[44:45], 0");
    out.line("s_cbranch_scc0 .Lo_silu_mul_half_form");
    out.comment("no half form named: the f32 rows, which the pass's own conversion turns into the tile its products read");
    out.line("v_lshlrev_b32 v9, 2, v2");
    out.line("global_store_dword v9, v4, s[4:5]");
    out.line("s_branch .Lo_end");
    out.label(".Lo_silu_mul_half_form");
    store_ops_half(&mut out, 4, ".Lo_silu_mul_half");
    out.line("s_branch .Lo_end");

    out.label(".Lo_add");
    out.line("v_add_u32 v2, s31, v1");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("v_add_u32 v2, s35, v1");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line("global_load_dword v4, v2, s[10:11]");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_add_f32 v3, v3, v4");
    out.line("v_add_u32 v2, s34, v1");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line("global_store_dword v2, v3, s[4:5]");
    out.line("s_branch .Lo_end");

    out.label(".Lo_copy");
    out.line("v_add_u32 v2, s31, v1");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_add_u32 v2, s34, v1");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line("global_store_dword v2, v3, s[4:5]");

    out.label(".Lo_end");
    out.line("s_endpgm");
    out.finish()
}

/// **The n-gram layer's gate** (the F0 note §5.2): one workgroup a row; for each branch `b`,
/// `g = (K̂_b · Q_b) · s` (`s = 1 / sqrt(H)`), `g = sign(g) · sqrt(max(|g|, floor))` (`sign(0) = 0`; a NaN `g`
/// stays the NaN it is, so the branch is not a number, where the floor's maximum had answered a finite gate),
/// then `u_b = sigmoid(g) · v`. The dot's partials are each thread's in ascending element order and
/// the workgroup's sum. Kernel arguments: `u`, `K̂`, `Q`, `v`, `H`, the branches, `s`, `floor`.
#[must_use]
pub fn ple_gate() -> String {
    let mut out = Source::new(
        "stream_ple_gate_gfx1201_v1.s",
        "Project-owned gfx1201 n-gram gate of Flash-Next (TF-P02-138 F3b): one workgroup a row, each branch's dot of the normed key and the normed stream summed in a fixed order, the signed square root, the sigmoid, and the value scaled into the branch.",
    );
    out.comment(
        "s[4:5] u, s[6:7] K, s[8:9] Q, s[10:11] v, s12 H, s13 branches, s14 1/sqrt(H), s15 floor",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_mov_b32 s16, ttmp9");
    out.line("s_mul_i32 s24, s16, s12");
    out.line("s_mul_i32 s18, s24, s13");
    out.line("s_add_u32 s19, s12, 255");
    out.line("s_lshr_b32 s19, s19, 8");
    out.line("v_lshlrev_b32 v6, 2, v0");
    out.line("s_mov_b32 s20, 0");
    out.label(".Lg_branch");
    out.line("s_mul_i32 s21, s20, s12");
    out.line("s_add_u32 s21, s21, s18");
    out.line("v_mov_b32 v2, 0");
    out.line("v_mov_b32 v3, v0");
    out.line("s_mov_b32 s22, 0");
    out.label(".Lg_dot");
    out.line("v_cmp_gt_u32 vcc_lo, s12, v3");
    out.line("s_and_saveexec_b32 s23, vcc_lo");
    out.line("v_add_u32 v4, s21, v3");
    out.line("v_lshlrev_b32 v4, 2, v4");
    out.line("global_load_dword v5, v4, s[6:7]");
    out.line("global_load_dword v7, v4, s[8:9]");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_fmac_f32 v2, v5, v7");
    out.line("s_mov_b32 exec_lo, s23");
    out.line("v_add_u32 v3, 256, v3");
    out.line("s_add_u32 s22, s22, 1");
    out.line("s_cmp_lt_u32 s22, s19");
    out.line("s_cbranch_scc1 .Lg_dot");
    workgroup_sum(&mut out, 8, 2, 6, 10, 23);
    out.line("v_mul_f32 v8, s14, v8");
    out.line("v_and_b32 v20, 0x7fffffff, v8");
    out.line("v_max_f32 v20, s15, v20");
    out.line("v_sqrt_f32 v20, v20");
    out.line("s_nop 1");
    out.line("v_and_b32 v21, 0x80000000, v8");
    out.line("v_or_b32 v20, v21, v20");
    out.line("v_cmp_eq_f32 vcc_lo, 0, v8");
    out.line("v_cndmask_b32_e64 v20, v20, 0, vcc_lo");
    // (a dot that is not a number gates as one: the floor's maximum answers the floor for a NaN, so the signed root is
    // the dot itself there, and the sigmoid and the branch carry it; every number keeps its bits)
    out.line("v_cmp_u_f32 vcc_lo, v8, v8");
    out.line("v_cndmask_b32_e64 v20, v20, v8, vcc_lo");
    sigmoid(&mut out, 22, 20, 23);
    out.line("v_mov_b32 v3, v0");
    out.line("s_mov_b32 s22, 0");
    out.label(".Lg_scale");
    out.line("v_cmp_gt_u32 vcc_lo, s12, v3");
    out.line("s_and_saveexec_b32 s23, vcc_lo");
    out.line("v_add_u32 v4, s24, v3");
    out.line("v_lshlrev_b32 v4, 2, v4");
    out.line("global_load_dword v5, v4, s[10:11]");
    out.line("v_add_u32 v4, s21, v3");
    out.line("v_lshlrev_b32 v4, 2, v4");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_mul_f32 v5, v22, v5");
    out.line("global_store_dword v4, v5, s[4:5]");
    out.line("s_mov_b32 exec_lo, s23");
    out.line("v_add_u32 v3, 256, v3");
    out.line("s_add_u32 s22, s22, 1");
    out.line("s_cmp_lt_u32 s22, s19");
    out.line("s_cbranch_scc1 .Lg_scale");
    out.line("s_add_u32 s20, s20, 1");
    out.line("s_cmp_lt_u32 s20, s13");
    out.line("s_cbranch_scc1 .Lg_branch");
    out.line("s_endpgm");
    out.finish()
}

/// **The n-gram layer's dilated convolution and its addition into the stream** (the F0 note §5.2):
/// a thread a channel walks the pass's rows in order, its window of the last nine normed rows of
/// the row's seat in registers (read from the seat's history when the seat changes, written back
/// when it is left), `c = silu(w0 n[t-9] + w1 n[t-6] + w2 n[t-3] + w3 n[t])` and
/// `R = R + (u + c)`. The rows of one seat are consecutive and in position order. Kernel arguments:
/// `R`, `u`, `n`, the weights (`[C][4]`), the history (`[seat][9][C]`), the rows' seats (a word a
/// row), `T`, `C`.
#[must_use]
pub fn ple_conv() -> String {
    let mut out = Source::new(
        "stream_ple_conv_gfx1201_v1.s",
        "Project-owned gfx1201 n-gram convolution of Flash-Next (TF-P02-138 F3b): a thread a channel walks the rows in order with its seat's last nine normed rows in registers, the dilated four-tap sum, its SiLU, and the stream's addition; the window read and written back at a seat's edges.",
    );
    out.comment(
        "s[4:5] R, s[6:7] u, s[8:9] n, s[10:11] w, s[12:13] history, s[14:15] seats, s16 T, s17 C",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_load_dwordx2 s[16:17], s[0:1], 0x30");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_lshl_b32 s18, ttmp9, 8");
    out.line("v_add_u32 v1, s18, v0");
    out.line("v_cmp_gt_u32 vcc_lo, s17, v1");
    out.line("s_and_saveexec_b32 s30, vcc_lo");
    out.line("s_cbranch_execz .Lc_end");
    out.line("v_lshlrev_b32 v2, 4, v1");
    out.line("global_load_dwordx4 v[4:7], v2, s[10:11]");
    out.line("s_wait_loadcnt 0x0");
    out.line("s_mov_b32 s19, -1");
    out.line("s_mov_b32 s20, 0");
    let window = |out: &mut Source, seat: &str, store: bool| {
        for slot in 0..PLE_HISTORY {
            out.line(&format!("s_mul_i32 s23, {seat}, {PLE_HISTORY}"));
            out.line(&format!("s_add_u32 s23, s23, {slot}"));
            out.line("s_mul_i32 s23, s23, s17");
            out.line("v_add_u32 v3, s23, v1");
            out.line("v_lshlrev_b32 v3, 2, v3");
            if store {
                out.line(&format!("global_store_dword v3, v{}, s[12:13]", 10 + slot));
            } else {
                out.line(&format!("global_load_dword v{}, v3, s[12:13]", 10 + slot));
            }
        }
        if !store {
            out.line("s_wait_loadcnt 0x0");
        }
    };
    out.label(".Lc_row");
    out.line("s_cmp_lt_u32 s20, s16");
    out.line("s_cbranch_scc0 .Lc_finish");
    out.line("s_lshl_b32 s21, s20, 2");
    out.line("s_load_dword s22, s[14:15], s21");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_cmp_eq_u32 s22, s19");
    out.line("s_cbranch_scc1 .Lc_same");
    out.line("s_cmp_eq_u32 s19, -1");
    out.line("s_cbranch_scc1 .Lc_load");
    window(&mut out, "s19", true);
    out.label(".Lc_load");
    window(&mut out, "s22", false);
    out.line("s_mov_b32 s19, s22");
    out.label(".Lc_same");
    out.line("s_mul_i32 s24, s20, s17");
    out.line("v_add_u32 v3, s24, v1");
    out.line("v_lshlrev_b32 v3, 2, v3");
    out.line("global_load_dword v20, v3, s[8:9]");
    out.line("global_load_dword v21, v3, s[6:7]");
    out.line("global_load_dword v22, v3, s[4:5]");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_mul_f32 v23, v4, v10");
    out.line("v_fmac_f32 v23, v5, v13");
    out.line("v_fmac_f32 v23, v6, v16");
    out.line("v_fmac_f32 v23, v7, v20");
    silu(&mut out, 24, 23, 25);
    out.line("v_add_f32 v24, v21, v24");
    out.line("v_add_f32 v22, v22, v24");
    out.line("global_store_dword v3, v22, s[4:5]");
    for slot in 0..PLE_HISTORY - 1 {
        out.line(&format!("v_mov_b32 v{}, v{}", 10 + slot, 11 + slot));
    }
    out.line(&format!("v_mov_b32 v{}, v20", 10 + PLE_HISTORY - 1));
    out.line("s_add_u32 s20, s20, 1");
    out.line("s_branch .Lc_row");
    out.label(".Lc_finish");
    out.line("s_cmp_eq_u32 s19, -1");
    out.line("s_cbranch_scc1 .Lc_end");
    window(&mut out, "s19", true);
    out.line("s_wait_storecnt 0x0");
    out.label(".Lc_end");
    out.line("s_endpgm");
    out.finish()
}

/// The most query heads one key/value head serves in [`attention`] (Flash-Next's 12 a head).
pub const ATTENTION_GROUP_MOST: usize = 16;

/// **Dense causal attention over a seat's half-precision cache, a key/value head's query heads
/// together**: one workgroup a row and key/value head, its `G` query heads into local memory, then
/// the row's positions `0 ..= p` in absolute chunks of 256 (a thread a position, the key read once for
/// every head): each head's score `(q_h · k_j) · s` (`s = log2 e / sqrt(256)`, the dot in ascending
/// element order), each head's chunk maximum and tree sum of `2^(score - m)` over the chunk's 256 slots
/// (fixed trees), the running maximum, total and accumulator rescaled and the chunk's `p_j v_j` added in
/// position order (the value read once for every head); then `acc / total`. Each head's arithmetic is
/// the order a head alone would take, so the grouping moves no bit. Kernel arguments: `out` (`[T][heads
/// · 256]`), the query rows, the layer's cache (`[slot][P]` halves: the key heads, then from `V` the
/// value heads), the rows' records (the seat's first slot and the position, two words a row), the
/// key/value heads, `G`, the query's row and head strides (elements), `s`, the key/value heads' magic,
/// `P` and `V`.
#[must_use]
pub fn attention() -> String {
    let mut out = Source::new(
        "stream_attention_gfx1201_v1.s",
        "Project-owned gfx1201 dense causal attention of the Flash-Next stream engine (TF-P02-138 F3b): one workgroup a row and key/value head over a seat's half-precision cache in absolute chunks of 256 positions, the head's query heads together (each key and value read once for all of them), each head's chunk scores, maximum and sum over fixed trees, the running maximum and the accumulator rescaled; a row's bits its own.",
    );
    let group_most = ATTENTION_GROUP_MOST as u32;
    let (acc, m, l, score, p) = (100_u32, 116_u32, 132_u32, 148_u32, 164_u32);
    let queries = 0_usize;
    let tree = ATTENTION_GROUP_MOST * ATTENTION_CHUNK * 4;
    let transposed = 2 * tree;
    out.comment("s[4:5] out, s[6:7] q, s[8:9] cache, s[10:11] rows, s12 key/value heads, s13 G,");
    out.comment(
        "s14 q row stride, s15 q head stride, s16 scale, s17 the key/value heads' magic, s18 a",
    );
    out.comment("cache position's halves, s19 where its value heads start");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx8 s[12:19], s[0:1], 0x20");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_mov_b32 s20, ttmp9");
    split(&mut out, ".La_split", 20, 21, 22, 12, 17);
    out.comment("s21 the row, s22 the key/value head; its first query head and the row's record");
    out.line("s_lshl_b32 s25, s21, 3");
    out.line("s_load_dwordx2 s[26:27], s[10:11], s25");
    out.line("s_mul_i32 s28, s21, s14");
    out.line("s_mul_i32 s29, s22, s13");
    out.line("s_mul_i32 s29, s29, s15");
    out.line("s_add_u32 s28, s28, s29");
    out.line("s_wait_kmcnt 0x0");
    out.line("v_lshlrev_b32 v3, 2, v0");
    for head in 0..group_most {
        out.line(&format!("s_cmp_ge_u32 {head}, s13"));
        out.line("s_cbranch_scc1 .La_qdone");
        out.line(&format!("s_mul_i32 s29, s15, {head}"));
        out.line("s_add_u32 s29, s28, s29");
        out.line("v_add_u32 v1, s29, v0");
        out.line("v_lshlrev_b32 v1, 2, v1");
        out.line("global_load_dword v2, v1, s[6:7]");
        out.line("s_wait_loadcnt 0x0");
        out.line(&format!(
            "ds_store_b32 v3, v2 offset:{}",
            queries + head as usize * ATTENTION_CHUNK * 4
        ));
    }
    out.label(".La_qdone");
    barrier(&mut out);
    out.comment("the key head's and the value head's first element in a slot, in halves");
    out.line(&format!(
        "s_lshl_b32 s30, s22, {}",
        ATTENTION_HEAD.trailing_zeros()
    ));
    out.line("s_add_u32 s31, s30, s19");
    out.line("s_lshl_b32 s39, s18, 1");
    for head in 0..group_most {
        out.line(&format!("v_mov_b32 v{}, {MINUS_INFINITY}", m + head));
        out.line(&format!("v_mov_b32 v{}, 0", l + head));
        out.line(&format!("v_mov_b32 v{}, 0", acc + head));
    }
    out.comment("v4: the local memory's first byte, a base no load overwrites");
    out.line("v_mov_b32 v4, 0");
    out.line("s_mov_b32 s32, 0");
    out.label(".La_chunk");
    out.line("s_cmp_gt_u32 s32, s27");
    out.line("s_cbranch_scc1 .La_final");
    out.line("v_add_u32 v7, s32, v0");
    out.line("v_cmp_ge_u32 vcc_lo, s27, v7");
    out.line("s_and_saveexec_b32 s33, vcc_lo");
    out.line("v_add_u32 v8, s26, v7");
    out.line("v_mul_lo_u32 v8, s18, v8");
    out.line("v_add_u32 v8, s30, v8");
    out.line("v_lshlrev_b32 v8, 1, v8");
    for head in 0..group_most {
        out.line(&format!("v_mov_b32 v{}, 0", score + head));
    }
    out.comment(
        "v10: the query elements' byte offset of this pair of batches of four groups of eight",
    );
    out.line("v_mov_b32 v10, 0");
    out.line("s_mov_b32 s34, 0");
    out.label(".La_batch");
    // two batches of the key's 32 elements in flight (v12.. and v48..), the second loaded while the
    // first is used; each head's eight query elements loaded while the head before adds its own, in
    // two banks (v28.. and v64..); every head's score still adds its elements in ascending order
    for (batch, keys) in [(0_usize, 12_u32), (1, 48)] {
        for quad in 0..4_u32 {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v8, s[8:9] offset:{}",
                keys + 4 * quad,
                keys + 4 * quad + 3,
                batch * 64 + quad as usize * 16
            ));
        }
    }
    for (batch, keys) in [(0_usize, 12_u32), (1, 48)] {
        out.line(if batch == 0 {
            "s_wait_loadcnt 0x4"
        } else {
            "s_wait_loadcnt 0x0"
        });
        for quad in 0..4_u32 {
            for word in 0..4 {
                let source = keys + 4 * quad + word;
                out.line(&format!("v_cvt_f32_f16 v{}, v{source}", 36 + 2 * word));
                out.line(&format!("v_lshrrev_b32 v{}, 16, v{source}", 37 + 2 * word));
                out.line(&format!("v_cvt_f32_f16 v{0}, v{0}", 37 + 2 * word));
            }
            let bank = |head: u32| if head.is_multiple_of(2) { 28_u32 } else { 64 };
            let query = |out: &mut Source, head: u32| {
                let at = queries
                    + head as usize * ATTENTION_CHUNK * 4
                    + batch * 128
                    + quad as usize * 32;
                out.line(&format!(
                    "ds_load_b128 v[{}:{}], v10 offset:{at}",
                    bank(head),
                    bank(head) + 3
                ));
                out.line(&format!(
                    "ds_load_b128 v[{}:{}], v10 offset:{}",
                    bank(head) + 4,
                    bank(head) + 7,
                    at + 16
                ));
            };
            let done = format!(".La_q{batch}{quad}done");
            query(&mut out, 0);
            for head in 0..group_most {
                if head + 1 < group_most {
                    out.line(&format!("s_cmp_lt_u32 {}, s13", head + 1));
                    out.line(&format!("s_cbranch_scc0 .La_q{batch}{quad}w{head}"));
                    query(&mut out, head + 1);
                    out.line("s_wait_dscnt 0x2");
                    out.line(&format!("s_branch .La_q{batch}{quad}f{head}"));
                    out.label(&format!(".La_q{batch}{quad}w{head}"));
                }
                out.line("s_wait_dscnt 0x0");
                if head + 1 < group_most {
                    out.label(&format!(".La_q{batch}{quad}f{head}"));
                }
                for element in 0..8 {
                    out.line(&format!(
                        "v_fmac_f32 v{}, v{}, v{}",
                        score + head,
                        bank(head) + element,
                        36 + element
                    ));
                }
                if head + 1 < group_most {
                    out.line(&format!("s_cmp_le_u32 s13, {}", head + 1));
                    out.line(&format!("s_cbranch_scc1 {done}"));
                }
            }
            out.label(&done);
        }
    }
    out.line("v_add_u32 v8, 0x80, v8");
    out.line("v_add_u32 v10, 0x100, v10");
    out.line("s_add_u32 s34, s34, 1");
    out.line("s_cmp_lt_u32 s34, 4");
    out.line("s_cbranch_scc1 .La_batch");
    for head in 0..group_most {
        out.line(&format!("v_mul_f32 v{0}, s16, v{0}", score + head));
    }
    out.line("s_mov_b32 exec_lo, s33");
    for head in 0..group_most {
        out.line(&format!(
            "v_cndmask_b32_e64 v{0}, {MINUS_INFINITY}, v{0}, vcc_lo",
            score + head
        ));
    }
    let for_heads = |out: &mut Source, label: &str, body: &dyn Fn(&mut Source, u32)| {
        for head in 0..group_most {
            out.line(&format!("s_cmp_ge_u32 {head}, s13"));
            out.line(&format!("s_cbranch_scc1 {label}"));
            body(out, head);
        }
        out.label(label);
    };
    let tree_of = |head: u32| tree + head as usize * ATTENTION_CHUNK * 4;
    for_heads(&mut out, ".La_s1", &|out, head| {
        out.line(&format!(
            "ds_store_b32 v3, v{} offset:{}",
            score + head,
            tree_of(head)
        ));
    });
    barrier(&mut out);
    let reduce = |out: &mut Source, op: &str, name: &str| {
        let mut stride = ATTENTION_CHUNK / 2;
        while stride >= 1 {
            out.line(&format!("v_cmp_gt_u32 vcc_lo, {stride}, v0"));
            out.line("s_and_saveexec_b32 s35, vcc_lo");
            // every head's two leaves loaded at once, then every head's sum: the same pairs as
            // one head at a time
            for_heads(out, &format!(".La_{name}{stride}l"), &|out, head| {
                out.line(&format!(
                    "ds_load_b32 v{}, v3 offset:{}",
                    12 + 2 * head,
                    tree_of(head)
                ));
                out.line(&format!(
                    "ds_load_b32 v{}, v3 offset:{}",
                    13 + 2 * head,
                    tree_of(head) + stride * 4
                ));
            });
            out.line("s_wait_dscnt 0x0");
            for_heads(out, &format!(".La_{name}{stride}s"), &|out, head| {
                out.line(&format!(
                    "{op} v{0}, v{0}, v{1}",
                    12 + 2 * head,
                    13 + 2 * head
                ));
                out.line(&format!(
                    "ds_store_b32 v3, v{} offset:{}",
                    12 + 2 * head,
                    tree_of(head)
                ));
            });
            out.line("s_mov_b32 exec_lo, s35");
            barrier(out);
            stride /= 2;
        }
    };
    reduce(&mut out, "v_max_f32", "max");
    out.comment("each head: the new maximum, the rescale, its chunk's weights");
    for_heads(&mut out, ".La_w", &|out, head| {
        out.line(&format!("ds_load_b32 v11, v4 offset:{}", tree_of(head)));
        out.line("s_wait_dscnt 0x0");
        out.line(&format!("v_max_f32 v14, v{}, v11", m + head));
        out.line(&format!("v_sub_f32 v15, v{}, v14", m + head));
        out.line("v_exp_f32 v15, v15");
        out.line("s_nop 1");
        out.line(&format!("v_sub_f32 v16, v{}, v14", score + head));
        out.line("v_exp_f32 v16, v16");
        out.line("s_nop 1");
        out.line(&format!("v_mov_b32 v{}, v14", m + head));
        out.line(&format!("v_mul_f32 v{0}, v{0}, v15", l + head));
        out.line(&format!("v_mul_f32 v{0}, v{0}, v15", acc + head));
        out.line(&format!("v_mov_b32 v{}, v16", p + head));
    });
    barrier(&mut out);
    out.comment("each position's weights, a row of the transposed table, and the trees' leaves");
    out.line(&format!(
        "v_lshlrev_b32 v9, {}, v0",
        (ATTENTION_GROUP_MOST * 4).trailing_zeros()
    ));
    for_heads(&mut out, ".La_s2", &|out, head| {
        out.line(&format!(
            "ds_store_b32 v9, v{} offset:{}",
            p + head,
            transposed + head as usize * 4
        ));
        out.line(&format!(
            "ds_store_b32 v3, v{} offset:{}",
            p + head,
            tree_of(head)
        ));
    });
    barrier(&mut out);
    reduce(&mut out, "v_add_f32", "sum");
    for_heads(&mut out, ".La_l", &|out, head| {
        out.line(&format!("ds_load_b32 v11, v4 offset:{}", tree_of(head)));
        out.line("s_wait_dscnt 0x0");
        out.line(&format!("v_add_f32 v{0}, v{0}, v11", l + head));
    });
    barrier(&mut out);
    out.comment("the chunk's positions: at most 256, at most to the row's own");
    out.line("s_sub_u32 s35, s27, s32");
    out.line("s_add_u32 s35, s35, 1");
    out.line(&format!("s_min_u32 s35, s35, {ATTENTION_CHUNK}"));
    out.line("s_add_u32 s36, s26, s32");
    out.line("s_mul_i32 s36, s36, s18");
    out.line("s_add_u32 s36, s36, s31");
    out.line("v_add_u32 v17, s36, v0");
    out.line("v_lshlrev_b32 v17, 1, v17");
    out.line(&format!("v_mov_b32 v18, {transposed}"));
    out.line("s_mov_b32 s37, 0");
    out.comment("eight positions at a time: their values in flight together, each position's weights loaded");
    out.comment("while the position before adds its own (banks v180.. and v28..), positions in ascending order");
    out.line("s_lshl_b32 s40, s39, 3");
    out.label(".La_pv8");
    out.line("s_add_u32 s36, s37, 8");
    out.line("s_cmp_gt_u32 s36, s35");
    out.line("s_cbranch_scc1 .La_pv");
    out.line("v_mov_b32 v12, v17");
    for position in 0..8 {
        out.line(&format!("global_load_u16 v{}, v12, s[8:9]", 20 + position));
        if position < 7 {
            out.line("v_add_u32 v12, s39, v12");
        }
    }
    let weights_bank = |position: usize| {
        if position.is_multiple_of(2) {
            180_u32
        } else {
            28
        }
    };
    let weights = |out: &mut Source, position: usize| {
        for quad in 0..ATTENTION_GROUP_MOST as u32 / 4 {
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v18 offset:{}",
                weights_bank(position) + 4 * quad,
                weights_bank(position) + 4 * quad + 3,
                position * ATTENTION_GROUP_MOST * 4 + 16 * quad as usize
            ));
        }
    };
    weights(&mut out, 0);
    for position in 0..8 {
        if position < 7 {
            weights(&mut out, position + 1);
            out.line("s_wait_dscnt 0x4");
        } else {
            out.line("s_wait_dscnt 0x0");
        }
        out.line(&format!("s_wait_loadcnt 0x{:x}", 7 - position));
        out.line(&format!("v_cvt_f32_f16 v{0}, v{0}", 20 + position));
        for_heads(&mut out, &format!(".La_pv8h{position}"), &|out, head| {
            out.line(&format!(
                "v_fmac_f32 v{}, v{}, v{}",
                acc + head,
                weights_bank(position) + head,
                20 + position
            ));
        });
    }
    out.line("v_add_u32 v17, s40, v17");
    out.line(&format!(
        "v_add_u32 v18, {}, v18",
        8 * ATTENTION_GROUP_MOST * 4
    ));
    out.line("s_add_u32 s37, s37, 8");
    out.line("s_branch .La_pv8");
    out.label(".La_pv");
    out.line("s_cmp_lt_u32 s37, s35");
    out.line("s_cbranch_scc0 .La_chunkdone");
    out.line("global_load_u16 v20, v17, s[8:9]");
    for quad in 0..ATTENTION_GROUP_MOST as u32 / 4 {
        out.line(&format!(
            "ds_load_b128 v[{}:{}], v18 offset:{}",
            180 + 4 * quad,
            183 + 4 * quad,
            16 * quad
        ));
    }
    out.line("s_wait_loadcnt 0x0");
    out.line("s_wait_dscnt 0x0");
    out.line("v_cvt_f32_f16 v20, v20");
    for_heads(&mut out, ".La_pvh", &|out, head| {
        out.line(&format!("v_fmac_f32 v{}, v{}, v20", acc + head, 180 + head));
    });
    out.line("v_add_u32 v17, s39, v17");
    out.line(&format!("v_add_u32 v18, {}, v18", ATTENTION_GROUP_MOST * 4));
    out.line("s_add_u32 s37, s37, 1");
    out.line("s_branch .La_pv");
    out.label(".La_chunkdone");
    out.line(&format!("s_add_u32 s32, s32, {ATTENTION_CHUNK}"));
    barrier(&mut out);
    out.line("s_branch .La_chunk");
    out.label(".La_final");
    out.comment("out[row][(kv head · G + h) · 256 + d] = acc_h / total_h");
    out.line("s_mul_i32 s38, s21, s12");
    out.line("s_mul_i32 s38, s38, s13");
    out.line("s_mul_i32 s40, s22, s13");
    out.line("s_add_u32 s38, s38, s40");
    for_heads(&mut out, ".La_out", &|out, head| {
        out.line(&format!("v_rcp_f32 v{0}, v{0}", l + head));
        out.line("s_nop 1");
        out.line(&format!("v_mul_f32 v{0}, v{0}, v{1}", acc + head, l + head));
        out.line(&format!("s_add_u32 s41, s38, {head}"));
        out.line(&format!(
            "s_lshl_b32 s41, s41, {}",
            ATTENTION_HEAD.trailing_zeros()
        ));
        out.line("v_add_u32 v19, s41, v0");
        out.line("v_lshlrev_b32 v19, 2, v19");
        out.line(&format!("global_store_dword v19, v{}, s[4:5]", acc + head));
    });
    out.line("s_endpgm");
    out.finish()
}

#[cfg(test)]
mod tests;
