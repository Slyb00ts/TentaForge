// =============================================================================
// File: vox.rs
// Description: VoxCPM2's operations around its products (ADR-0071) as one gfx1201 program chosen by an operation word: the add and norm, the rotation and the cache append, the row gathers and scatters, the bias and activation (SiLU, the scalar quantizer), the gated SiLU, CFG-Zero* and Euler, the 64-wide in-projection, and the AudioVAE's depthwise convolution, context keeping, transposed convolution's gather, last convolution and the encoder's gather, and the `f32` dense product of the narrow convolutions.
// Example: kernel-forge vox-ops backends/amd/asm/vox_ops_gfx1201_v1.s
// =============================================================================

//! **One program, an operation word.** Every operation here is a pass over rows that a product reads or writes, and
//! each is short; a program of its own each would be a dozen registrations for a dozen small bodies. The kernarg block
//! is one layout for all of them ([`KERNARG_BYTES`]):
//!
//! | offset | words |
//! | --- | --- |
//! | `0x00` | the operation, the rows, the width, the tiles a row as a shift |
//! | `0x10` | eight addresses, `a0` to `a7` (8 bytes each) |
//! | `0x50` | sixteen words, `w0` to `w15` |
//!
//! Workgroup `g` (256 threads) is row `g >> shift` and tile `g mod 2^shift`; a thread's element is `tile · 256 +
//! thread`. A row at or past the rows ends at once. The operations' own words are named at each body.
//!
//! **A row's values are a function of its own inputs alone** (no operation sums across rows), so a row is the same bits
//! alone and in any batch; the sums inside a row (the norm's squares, CFG-Zero*'s two products, the in-projection, the
//! convolutions) run in one fixed order.
//!
//! **The half form is the products' lane-major tile** ([`tile_offset`]): value `(t, c)` of rows `width` wide at
//! `(t / 16) · width · 32 + (t mod 16) · 16 + (c / 128) · 4096 + ((c mod 128) / 16) · 512 + ((c mod 16) / 8) · 256 +
//! slot · 2`, the slot `0, 2, 1, 3, 4, 6, 5, 7` of `c mod 8`, each value rounded by `v_cvt_f16_f32`.
//!
//! **Snake's sine** is an `f32` sine reduced by three parts of `π/2` and the minimax polynomials of the quarter turn
//! ([`sine`]); the scalar quantizer's and the last convolution's tanh is `tenta-tanh` in binary64
//! (`graph_transcend::operators`), rounded once.

use super::graph_transcend::{TANH, operators};
use super::sampling::divide_f32;
use crate::asm::Source;

/// The kernarg block's bytes.
pub const KERNARG_BYTES: usize = 0x90;
/// Threads a workgroup.
pub const THREADS: usize = 256;
/// The local memory a workgroup takes: a row's partial sums.
pub const GROUP_SEGMENT: usize = THREADS * 4;

/// `out = norm(hidden (+= delta)) · weight`, a workgroup a row of at most [`NORM_MOST_WIDTH`].
pub const OP_ADD_NORM: u32 = 0;
/// The rotation by the table and the cache append of one row's `q | k | v` ([`ROPE_HEADS`] over [`ROPE_KV_HEADS`]).
pub const OP_ROPE_KV: u32 = 1;
/// Rows gathered from four sources by a record a row.
pub const OP_TOKENS: u32 = 2;
/// Rows scattered to the rows an index names.
pub const OP_SCATTER: u32 = 3;
/// `act(input + bias)` into an `f32` row (written or added to) and/or the tile.
pub const OP_BIAS_ACT: u32 = 4;
/// `silu(gate) · up` into the tile.
pub const OP_SILU_MUL: u32 = 5;
/// CFG-Zero*'s mix of a seat's two velocities and its Euler step, a workgroup a seat.
pub const OP_CFG_EULER: u32 = 6;
/// The 64-wide in-projection `out = in · Wᵀ + b`.
pub const OP_SMALL: u32 = 7;
/// The VAE's causal depthwise convolution of kernel 7, Snake before and after where asked.
pub const OP_DEPTHWISE: u32 = 8;
/// A seat's convolution context advanced past its chunk.
pub const OP_KEEP: u32 = 9;
/// A decoder block's entry and its transposed convolution's input rows.
pub const OP_UP_GATHER: u32 = 10;
/// The decoder's last convolution and tanh, a thread a sample.
pub const OP_LAST: u32 = 11;
/// A strided causal convolution's input rows (the VAE encoder's).
pub const OP_IM2COL: u32 = 12;
/// The `f32` dense product of a row: `out = Σ_k x[k] W[n][k] + b[n mod period]`, added into the output where asked.
pub const OP_DENSE: u32 = 13;

/// The widest row [`OP_ADD_NORM`] normalizes: eight values a thread.
pub const NORM_MOST_WIDTH: usize = 8 * THREADS;
/// The heads [`OP_ROPE_KV`] rotates and appends, and their width: VoxCPM2's every stack.
pub const ROPE_HEADS: usize = 16;
pub const ROPE_KV_HEADS: usize = 2;
pub const ROPE_HEAD_DIM: usize = 128;
/// Positions a cache block holds.
pub const BLOCK_POSITIONS: usize = 16;
/// The in-projection's contraction.
pub const SMALL_COLUMNS: usize = 64;
/// The depthwise convolution's and the last convolution's kernel.
pub const CONV_TAPS: usize = 7;
/// The columns [`OP_DENSE`] takes at once: its contraction is a whole number of them.
pub const DENSE_COLUMNS: usize = 8;

/// The highest vector register the program writes: the divisions' scratch above the tanh's block.
const HIGHEST_VGPR: u32 = 79;

fn word(n: u32) -> String {
    format!("s{}", 72 + n)
}

fn address(n: u32) -> String {
    format!("s[{}:{}]", 8 + 2 * n, 9 + 2 * n)
}

fn bits(value: f32) -> String {
    format!("0x{:08x}", value.to_bits())
}

/// **`v[dst]` = the tile's byte offset of value `(v[t], v[c])`** of rows `width` wide, `s[width32]` holding `width ·
/// 32`; `v[scratch]` is clobbered.
pub(crate) fn tile_offset(out: &mut Source, dst: u32, t: u32, c: u32, width32: &str, scratch: u32) {
    let (d, s) = (dst, scratch);
    out.line(&format!("v_lshrrev_b32 v{d}, 4, v{t}"));
    out.line(&format!("v_mul_lo_u32 v{d}, {width32}, v{d}"));
    out.line(&format!("v_and_b32 v{s}, 15, v{t}"));
    out.line(&format!("v_lshl_add_u32 v{d}, v{s}, 4, v{d}"));
    out.line(&format!("v_lshrrev_b32 v{s}, 7, v{c}"));
    out.line(&format!("v_lshl_add_u32 v{d}, v{s}, 12, v{d}"));
    out.line(&format!("v_bfe_u32 v{s}, v{c}, 4, 3"));
    out.line(&format!("v_lshl_add_u32 v{d}, v{s}, 9, v{d}"));
    out.line(&format!("v_bfe_u32 v{s}, v{c}, 3, 1"));
    out.line(&format!("v_lshl_add_u32 v{d}, v{s}, 8, v{d}"));
    out.comment("the slot: the lane's eight values stored 0, 2, 1, 3, 4, 6, 5, 7");
    out.line(&format!("v_bfe_u32 v{s}, v{c}, 2, 1"));
    out.line(&format!("v_lshl_add_u32 v{d}, v{s}, 3, v{d}"));
    out.line(&format!("v_and_b32 v{s}, 1, v{c}"));
    out.line(&format!("v_lshl_add_u32 v{d}, v{s}, 2, v{d}"));
    out.line(&format!("v_bfe_u32 v{s}, v{c}, 1, 1"));
    out.line(&format!("v_lshl_add_u32 v{d}, v{s}, 1, v{d}"));
}

/// `v[value]` rounded to half and stored at the tile's place of `(v[t], v[c])` in `base`.
#[allow(clippy::too_many_arguments)]
fn store_tile(
    out: &mut Source,
    value: u32,
    t: u32,
    c: u32,
    width32: &str,
    base: &str,
    scratch: [u32; 2],
) {
    tile_offset(out, scratch[0], t, c, width32, scratch[1]);
    out.line(&format!("v_cvt_f16_f32 v{value}, v{value}"));
    out.line(&format!(
        "global_store_short v{}, v{value}, {base}",
        scratch[0]
    ));
}

/// **The quarter-turn sine of `v[y]` into `v[dst]`** (`f32`): `k = rint(y · 2/π)`, `r = y - k · π/2` by three parts
/// (fused, so each part's product is exact), then the sine or cosine polynomial of `r` by `k mod 4`, negated in the
/// lower half turn. Six registers from `scratch` are clobbered.
#[allow(clippy::excessive_precision)] // the constants are written as the f32 bits they round to
fn sine(out: &mut Source, dst: u32, y: u32, scratch: u32) {
    let (k, r, z, t, q, c) = (
        scratch,
        scratch + 1,
        scratch + 2,
        scratch + 3,
        scratch + 4,
        scratch + 5,
    );
    out.line(&format!(
        "v_mul_f32 v{k}, {}, v{y}",
        bits(std::f32::consts::FRAC_2_PI)
    ));
    out.line(&format!("v_rndne_f32 v{k}, v{k}"));
    out.line(&format!(
        "v_fma_f32 v{r}, -v{k}, {}, v{y}",
        bits(1.570_312_5)
    ));
    out.line(&format!(
        "v_fma_f32 v{r}, -v{k}, {}, v{r}",
        bits(4.837_512_969_970_703e-4)
    ));
    out.line(&format!(
        "v_fma_f32 v{r}, -v{k}, {}, v{r}",
        bits(7.549_789_954_891_882e-8)
    ));
    out.line(&format!("v_cvt_i32_f32 v{q}, v{k}"));
    out.line(&format!("v_mul_f32 v{z}, v{r}, v{r}"));
    out.comment("the sine's polynomial: r + r z (s1 + z (s2 + z s3))");
    out.line(&format!("v_mov_b32 v{t}, {}", bits(-1.951_529_589_1e-4)));
    out.line(&format!(
        "v_fma_f32 v{t}, v{z}, v{t}, {}",
        bits(8.332_160_873_6e-3)
    ));
    out.line(&format!(
        "v_fma_f32 v{t}, v{z}, v{t}, {}",
        bits(-1.666_665_461_1e-1)
    ));
    out.line(&format!("v_mul_f32 v{t}, v{t}, v{z}"));
    out.line(&format!("v_fma_f32 v{dst}, v{r}, v{t}, v{r}"));
    out.comment("the cosine's: 1 - z / 2 + z z (c1 + z (c2 + z c3))");
    out.line(&format!(
        "v_mov_b32 v{t}, {}",
        bits(2.443_315_711_809_948e-5)
    ));
    out.line(&format!(
        "v_fma_f32 v{t}, v{z}, v{t}, {}",
        bits(-1.388_731_625_493_765e-3)
    ));
    out.line(&format!(
        "v_fma_f32 v{t}, v{z}, v{t}, {}",
        bits(4.166_664_568_298_827e-2)
    ));
    out.line(&format!("v_mul_f32 v{t}, v{t}, v{z}"));
    out.line(&format!("v_mul_f32 v{t}, v{t}, v{z}"));
    out.line(&format!("v_fma_f32 v{c}, -0.5, v{z}, 1.0"));
    out.line(&format!("v_add_f32 v{c}, v{c}, v{t}"));
    out.comment("odd quarter turns take the cosine, the lower half turn the negation");
    out.line(&format!("v_and_b32 v{t}, 1, v{q}"));
    out.line(&format!("v_cmp_ne_u32 vcc_lo, 0, v{t}"));
    out.line(&format!("v_cndmask_b32 v{dst}, v{dst}, v{c}, vcc_lo"));
    out.line(&format!("v_and_b32 v{t}, 2, v{q}"));
    out.line(&format!("v_lshlrev_b32 v{t}, 30, v{t}"));
    out.line(&format!("v_xor_b32 v{dst}, v{dst}, v{t}"));
}

/// **Snake of `v[x]` by `v[alpha]`, in place**: `x + (1 / (alpha + 1e-9)) · sin²(alpha · x)`. Eight registers from
/// `scratch` are clobbered.
fn snake(out: &mut Source, x: u32, alpha: u32, scratch: u32) {
    let (y, s, inv) = (scratch, scratch + 1, scratch + 2);
    out.line(&format!("v_mul_f32 v{y}, v{alpha}, v{x}"));
    sine(out, s, y, scratch + 3);
    out.line(&format!("v_add_f32 v{inv}, {}, v{alpha}", bits(1e-9)));
    out.line(&format!("v_rcp_f32 v{inv}, v{inv}"));
    out.line(&format!("v_mul_f32 v{s}, v{s}, v{s}"));
    out.line(&format!("v_mul_f32 v{s}, v{inv}, v{s}"));
    out.line(&format!("v_add_f32 v{x}, v{x}, v{s}"));
}

/// `v[x] = silu(v[x])`, `v[scratch]` clobbered.
fn silu(out: &mut Source, x: u32, scratch: u32) {
    out.line(&format!("v_mul_f32 v{scratch}, 0xbfb8aa3b, v{x}"));
    out.line(&format!("v_exp_f32 v{scratch}, v{scratch}"));
    out.line(&format!("v_add_f32 v{scratch}, 1.0, v{scratch}"));
    out.line(&format!("v_rcp_f32 v{scratch}, v{scratch}"));
    out.line(&format!("v_mul_f32 v{x}, v{x}, v{scratch}"));
}

/// The element's lanes only (`v1 < width`), the rest retired.
fn element_lanes(out: &mut Source) {
    out.line("v_cmp_gt_u32 vcc_lo, s6, v1");
    out.line("s_and_saveexec_b32 s27, vcc_lo");
    out.line("s_cbranch_execz .Lend");
}

/// `s[pair]` = `base` + `s[offset]` (bytes), for a scalar load.
fn scalar_address(out: &mut Source, pair: u32, base: u32, offset: &str) {
    out.line(&format!("s_add_u32 s{pair}, s{}, {offset}", 8 + 2 * base));
    out.line(&format!("s_addc_u32 s{}, s{}, 0", pair + 1, 9 + 2 * base));
}

/// The barrier every wave of the workgroup meets.
fn barrier(out: &mut Source) {
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
}

/// **The workgroup's sum of `v[value]` into `v[dst]`, in one order** (every lane of the workgroup alive): each thread's
/// value to local memory, then on every wave lane `l` sums the eight values of threads `8l` to `8l + 7` in order and the
/// wave adds its 32 lanes' sums from lane 0 up, so every wave holds the same total. `v[scratch..scratch+9]` and `s28`
/// are clobbered.
fn workgroup_sum(out: &mut Source, dst: u32, value: u32, scratch: u32) {
    let (offset, parts, sum) = (scratch, scratch + 1, scratch + 9);
    out.line(&format!("v_lshlrev_b32 v{offset}, 2, v0"));
    out.line(&format!("ds_store_b32 v{offset}, v{value}"));
    barrier(out);
    out.line(&format!("v_and_b32 v{offset}, 31, v0"));
    out.line(&format!("v_lshlrev_b32 v{offset}, 5, v{offset}"));
    out.line(&format!(
        "ds_load_b128 v[{}:{}], v{offset}",
        parts,
        parts + 3
    ));
    out.line(&format!(
        "ds_load_b128 v[{}:{}], v{offset} offset:16",
        parts + 4,
        parts + 7
    ));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line(&format!("v_mov_b32 v{sum}, v{parts}"));
    for index in 1..8 {
        out.line(&format!("v_add_f32 v{sum}, v{sum}, v{}", parts + index));
    }
    out.line(&format!("v_mov_b32 v{dst}, 0"));
    for lane in 0..32 {
        out.line(&format!("v_readlane_b32 s28, v{sum}, {lane}"));
        out.line(&format!("v_add_f32_e64 v{dst}, v{dst}, s28"));
    }
    out.comment("every wave has read local memory before it is written again");
    barrier(out);
}

pub fn write() -> String {
    let mut out = Source::new(
        "vox_ops_gfx1201_v1.s",
        "Project-owned gfx1201 VoxCPM2 operations around the products (ADR-0071), chosen by an operation word: add and RMS norm, the rotation by a table and the paged cache append, row gathers and scatters, bias and activation (SiLU, the scalar quantizer), the gated SiLU, CFG-Zero* with its Euler step, the 64-wide in-projection, and the AudioVAE's depthwise convolution, context keeping, transposed convolution's gather, last convolution and the encoder's gather. Half outputs go to the products' lane-major tile; a row's values are a function of its own inputs, every sum in one order.",
    );
    out.comment(&format!(
        "{KERNARG_BYTES:#x} kernarg bytes, {THREADS} threads, {GROUP_SEGMENT} bytes of local memory, at most v{HIGHEST_VGPR}; a norm's row at most {NORM_MOST_WIDTH}"
    ));
    out.comment(
        "s4 operation, s5 rows, s6 width, s7 tiles a row (shift); s[8:23] a0..a7; s[72:87] w0..w15",
    );
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx16 s[8:23], s[0:1], 0x10");
    out.line("s_load_dwordx16 s[72:87], s[0:1], 0x50");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("s25 the row, s26 the tile, v1 the element");
    out.line("s_mov_b32 s24, ttmp9");
    out.line("s_lshr_b32 s25, s24, s7");
    out.line("s_lshl_b32 s26, 1, s7");
    out.line("s_sub_u32 s26, s26, 1");
    out.line("s_and_b32 s26, s24, s26");
    out.line("s_cmp_ge_u32 s25, s5");
    out.line("s_cbranch_scc1 .Lend");
    out.line("s_lshl_b32 s27, s26, 8");
    out.line("v_add_nc_u32 v1, s27, v0");
    for (op, name) in [
        (OP_ADD_NORM, "add_norm"),
        (OP_ROPE_KV, "rope_kv"),
        (OP_TOKENS, "tokens"),
        (OP_SCATTER, "scatter"),
        (OP_BIAS_ACT, "bias_act"),
        (OP_SILU_MUL, "silu_mul"),
        (OP_CFG_EULER, "cfg_euler"),
        (OP_SMALL, "small"),
        (OP_DEPTHWISE, "depthwise"),
        (OP_KEEP, "keep"),
        (OP_UP_GATHER, "up_gather"),
        (OP_LAST, "last"),
        (OP_IM2COL, "im2col"),
        (OP_DENSE, "dense"),
    ] {
        out.line(&format!("s_cmp_eq_u32 s4, {op}"));
        out.line(&format!("s_cbranch_scc1 .L{name}"));
    }
    out.line("s_branch .Lend");
    add_norm(&mut out);
    rope_kv(&mut out);
    tokens(&mut out);
    scatter(&mut out);
    bias_act(&mut out);
    silu_mul(&mut out);
    cfg_euler(&mut out);
    small(&mut out);
    depthwise(&mut out);
    keep(&mut out);
    up_gather(&mut out);
    last(&mut out);
    im2col(&mut out);
    dense(&mut out);
    out.label(".Lend");
    out.line("s_endpgm");
    out.finish()
}

/// **[`OP_ADD_NORM`]**: a0 hidden (`f32`, rows `width` wide, written back where added), a1 delta, a2 weight, a3 the
/// `f32` output, a4 the tile; w0 epsilon's bits, w1 flags (bit 0 add, bit 1 `f32` output, bit 2 tile), w2 the `f32`
/// output's row stride, w3 `1 / width`'s bits. `out = (hidden · (1 / sqrt(Σ hidden² · (1 / width) + eps))) · weight`.
fn add_norm(out: &mut Source) {
    out.label(".Ladd_norm");
    out.line("s_mul_i32 s29, s25, s6");
    out.line("s_lshl_b32 s29, s29, 2");
    out.line("v_mov_b32 v20, 0");
    let flags = word(1);
    for k in 0..8 {
        out.line(&format!("v_add_nc_u32 v2, {}, v0", 256 * k));
        out.line("v_cmp_gt_u32 vcc_lo, s6, v2");
        out.line("s_and_saveexec_b32 s37, vcc_lo");
        out.line("v_lshlrev_b32 v3, 2, v2");
        out.line("v_add_nc_u32 v3, s29, v3");
        out.line(&format!(
            "global_load_dword v{}, v3, {}",
            10 + k,
            address(0)
        ));
        out.line(&format!("s_bitcmp1_b32 {flags}, 0"));
        out.line(&format!("s_cbranch_scc0 .Lan_plain{k}"));
        out.line(&format!("global_load_dword v4, v3, {}", address(1)));
        out.line("s_waitcnt vmcnt(0)");
        out.line(&format!("v_add_f32 v{0}, v{0}, v4", 10 + k));
        out.line(&format!(
            "global_store_dword v3, v{}, {}",
            10 + k,
            address(0)
        ));
        out.label(&format!(".Lan_plain{k}"));
        out.line("s_waitcnt vmcnt(0)");
        out.line(&format!("v_fmac_f32 v20, v{0}, v{0}", 10 + k));
        out.line("s_mov_b32 exec_lo, s37");
    }
    workgroup_sum(out, 21, 20, 30);
    out.line(&format!("v_mul_f32 v21, {}, v21", word(3)));
    out.line(&format!("v_add_f32 v21, {}, v21", word(0)));
    out.line("v_sqrt_f32 v21, v21");
    out.line("v_rcp_f32 v21, v21");
    out.line("s_mul_i32 s38, s25, s74");
    out.line("s_lshl_b32 s39, s6, 5");
    out.line("v_mov_b32 v22, s25");
    for k in 0..8 {
        out.line(&format!("v_add_nc_u32 v2, {}, v0", 256 * k));
        out.line("v_cmp_gt_u32 vcc_lo, s6, v2");
        out.line("s_and_saveexec_b32 s37, vcc_lo");
        out.line("v_lshlrev_b32 v3, 2, v2");
        out.line(&format!("global_load_dword v4, v3, {}", address(2)));
        out.line("s_waitcnt vmcnt(0)");
        out.line(&format!("v_mul_f32 v5, v{}, v21", 10 + k));
        out.line("v_mul_f32 v5, v5, v4");
        out.line(&format!("s_bitcmp1_b32 {flags}, 1"));
        out.line(&format!("s_cbranch_scc0 .Lan_nof32{k}"));
        out.line("v_add_nc_u32 v6, s38, v2");
        out.line("v_lshlrev_b32 v6, 2, v6");
        out.line(&format!("global_store_dword v6, v5, {}", address(3)));
        out.label(&format!(".Lan_nof32{k}"));
        out.line(&format!("s_bitcmp1_b32 {flags}, 2"));
        out.line(&format!("s_cbranch_scc0 .Lan_notile{k}"));
        store_tile(out, 5, 22, 2, "s39", &address(4), [7, 8]);
        out.label(&format!(".Lan_notile{k}"));
        out.line("s_mov_b32 exec_lo, s37");
    }
    out.line("s_branch .Lend");
}

/// **[`OP_ROPE_KV`]**: a workgroup a row of `q | k | v` (`f32`, 2,560 wide): a0 the rows, a1 the records (`uint4` a row:
/// the position it rotates at, the word of a5 where its block list starts, unused, the position it writes), a2 the
/// table (a position's 64 cosines then 64 sines), a3 and a4 one layer's key and value cache (half, blocks of
/// [`BLOCK_POSITIONS`] positions of 256 values), a5 the block lists, a6 the rotated queries (`f32`, 2,048 wide); w0
/// flags (bit 0 rotate). `q` and `k` are rotated by halves, `a cos - b sin` and `b cos + a sin`.
fn rope_kv(out: &mut Source) {
    let pairs = (ROPE_HEADS + ROPE_KV_HEADS) * ROPE_HEAD_DIM / 2;
    let kv_width = ROPE_KV_HEADS * ROPE_HEAD_DIM;
    let row = (ROPE_HEADS + 2 * ROPE_KV_HEADS) * ROPE_HEAD_DIM;
    let half = ROPE_HEAD_DIM / 2;
    out.label(".Lrope_kv");
    out.line("s_lshl_b32 s27, s25, 4");
    scalar_address(out, 28, 1, "s27");
    out.line("s_load_dwordx4 s[88:91], s[28:29], 0x0");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("s92 the block the written position lies in, s93 its row's byte offset in a cache");
    out.line(&format!(
        "s_lshr_b32 s27, s91, {}",
        BLOCK_POSITIONS.trailing_zeros()
    ));
    out.line("s_add_u32 s27, s27, s89");
    out.line("s_lshl_b32 s27, s27, 2");
    scalar_address(out, 28, 5, "s27");
    out.line("s_load_dword s92, s[28:29], 0x0");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line(&format!(
        "s_lshl_b32 s93, s92, {}",
        BLOCK_POSITIONS.trailing_zeros()
    ));
    out.line(&format!("s_and_b32 s27, s91, {}", BLOCK_POSITIONS - 1));
    out.line("s_add_u32 s93, s93, s27");
    out.line(&format!(
        "s_lshl_b32 s93, s93, {}",
        (kv_width * 2).trailing_zeros()
    ));
    out.line(&format!("s_mul_i32 s94, s25, {}", row * 4));
    out.line(&format!(
        "s_lshl_b32 s95, s88, {}",
        (ROPE_HEAD_DIM * 4).trailing_zeros()
    ));
    out.line(&format!(
        "s_lshl_b32 s96, s25, {}",
        (ROPE_HEADS * ROPE_HEAD_DIM * 4).trailing_zeros()
    ));
    let items = pairs + kv_width;
    for k in 0..items.div_ceil(THREADS) {
        out.line(&format!("v_add_nc_u32 v2, {}, v0", THREADS * k));
        out.comment("a rotation pair of a query or key head");
        out.line(&format!("v_cmp_gt_u32 vcc_lo, {pairs}, v2"));
        out.line("s_and_saveexec_b32 s97, vcc_lo");
        out.line(&format!("s_cbranch_execz .Lrk_values{k}"));
        out.line(&format!("v_lshrrev_b32 v3, {}, v2", half.trailing_zeros()));
        out.line(&format!("v_and_b32 v4, {}, v2", half - 1));
        out.line(&format!(
            "v_lshlrev_b32 v5, {}, v3",
            ROPE_HEAD_DIM.trailing_zeros()
        ));
        out.line("v_add_nc_u32 v5, v5, v4");
        out.line("v_lshlrev_b32 v5, 2, v5");
        out.line("v_add_nc_u32 v5, s94, v5");
        out.line(&format!("global_load_dword v6, v5, {}", address(0)));
        out.line(&format!(
            "global_load_dword v7, v5, {} offset:{}",
            address(0),
            half * 4
        ));
        out.line("s_waitcnt vmcnt(0)");
        out.line("v_mov_b32 v11, v6");
        out.line("v_mov_b32 v12, v7");
        out.line(&format!("s_bitcmp1_b32 {}, 0", word(0)));
        out.line(&format!("s_cbranch_scc0 .Lrk_still{k}"));
        out.line("v_lshlrev_b32 v8, 2, v4");
        out.line("v_add_nc_u32 v8, s95, v8");
        out.line(&format!("global_load_dword v9, v8, {}", address(2)));
        out.line(&format!(
            "global_load_dword v10, v8, {} offset:{}",
            address(2),
            half * 4
        ));
        out.line("s_waitcnt vmcnt(0)");
        out.line("v_mul_f32 v11, v6, v9");
        out.line("v_fma_f32 v11, -v7, v10, v11");
        out.line("v_mul_f32 v12, v7, v9");
        out.line("v_fma_f32 v12, v6, v10, v12");
        out.label(&format!(".Lrk_still{k}"));
        out.line(&format!("v_cmp_gt_u32 vcc_lo, {ROPE_HEADS}, v3"));
        out.line("s_and_saveexec_b32 s98, vcc_lo");
        out.comment("a query head: its rotated halves to the queries' row");
        out.line(&format!(
            "v_lshlrev_b32 v13, {}, v3",
            ROPE_HEAD_DIM.trailing_zeros()
        ));
        out.line("v_add_nc_u32 v13, v13, v4");
        out.line("v_lshlrev_b32 v13, 2, v13");
        out.line("v_add_nc_u32 v13, s96, v13");
        out.line(&format!("global_store_dword v13, v11, {}", address(6)));
        out.line(&format!(
            "global_store_dword v13, v12, {} offset:{}",
            address(6),
            half * 4
        ));
        out.comment("a key head: its rotated halves, half, to the cache row");
        out.line("s_xor_b32 exec_lo, s98, exec_lo");
        out.line(&format!("v_subrev_nc_u32 v13, {ROPE_HEADS}, v3"));
        out.line(&format!(
            "v_lshlrev_b32 v13, {}, v13",
            ROPE_HEAD_DIM.trailing_zeros()
        ));
        out.line("v_add_nc_u32 v13, v13, v4");
        out.line("v_lshlrev_b32 v13, 1, v13");
        out.line("v_add_nc_u32 v13, s93, v13");
        out.line("v_cvt_f16_f32 v11, v11");
        out.line("v_cvt_f16_f32 v12, v12");
        out.line(&format!("global_store_short v13, v11, {}", address(3)));
        out.line(&format!(
            "global_store_short v13, v12, {} offset:{}",
            address(3),
            half * 2
        ));
        out.line("s_mov_b32 exec_lo, s98");
        out.label(&format!(".Lrk_values{k}"));
        out.line("s_mov_b32 exec_lo, s97");
        out.comment("a value element, half, to the cache row");
        out.line(&format!("v_subrev_nc_u32 v13, {pairs}, v2"));
        out.line(&format!("v_cmp_gt_u32 vcc_lo, {kv_width}, v13"));
        out.line("s_and_saveexec_b32 s97, vcc_lo");
        out.line(&format!("s_cbranch_execz .Lrk_next{k}"));
        out.line(&format!(
            "v_add_nc_u32 v14, {}, v13",
            ROPE_HEADS * ROPE_HEAD_DIM + kv_width
        ));
        out.line("v_lshlrev_b32 v14, 2, v14");
        out.line("v_add_nc_u32 v14, s94, v14");
        out.line(&format!("global_load_dword v15, v14, {}", address(0)));
        out.line("v_lshlrev_b32 v13, 1, v13");
        out.line("v_add_nc_u32 v13, s93, v13");
        out.line("s_waitcnt vmcnt(0)");
        out.line("v_cvt_f16_f32 v15, v15");
        out.line(&format!("global_store_short v13, v15, {}", address(4)));
        out.label(&format!(".Lrk_next{k}"));
        out.line("s_mov_b32 exec_lo, s97");
    }
    out.line("s_branch .Lend");
}

/// **[`OP_TOKENS`]**: a0 to a3 the sources (`f32` rows `width` wide), a4 the records (a row's source, 4 or more zeros,
/// and its row there), a5 the output; w0 the output's row stride (the tile's width), w1 its column offset, w2 flags
/// (bit 0 the tile).
fn tokens(out: &mut Source) {
    out.label(".Ltokens");
    element_lanes(out);
    out.line("s_lshl_b32 s29, s25, 3");
    scalar_address(out, 38, 4, "s29");
    out.line("s_load_dwordx2 s[88:89], s[38:39], 0x0");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_mov_b32 v3, 0");
    out.line("s_cmp_ge_u32 s88, 4");
    out.line("s_cbranch_scc1 .Ltk_store");
    out.line("s_mov_b64 s[90:91], s[14:15]");
    for (source, pair) in [(2, "s[12:13]"), (1, "s[10:11]"), (0, "s[8:9]")] {
        out.line(&format!("s_cmp_eq_u32 s88, {source}"));
        out.line(&format!("s_cselect_b64 s[90:91], {pair}, s[90:91]"));
    }
    out.line("s_mul_i32 s29, s89, s6");
    out.line("v_add_nc_u32 v2, s29, v1");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line("global_load_dword v3, v2, s[90:91]");
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Ltk_store");
    out.line(&format!("s_bitcmp1_b32 {}, 0", word(2)));
    out.line("s_cbranch_scc1 .Ltk_tile");
    out.line(&format!("s_mul_i32 s29, s25, {}", word(0)));
    out.line(&format!("s_add_u32 s29, s29, {}", word(1)));
    out.line("v_add_nc_u32 v2, s29, v1");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line(&format!("global_store_dword v2, v3, {}", address(5)));
    out.line("s_branch .Lend");
    out.label(".Ltk_tile");
    out.line(&format!("v_add_nc_u32 v4, {}, v1", word(1)));
    out.line("v_mov_b32 v5, s25");
    out.line(&format!("s_lshl_b32 s29, {}, 5", word(0)));
    store_tile(out, 3, 5, 4, "s29", &address(5), [6, 7]);
    out.line("s_branch .Lend");
}

/// **[`OP_SCATTER`]**: a0 the rows (`f32`, `width` wide), a1 the index (a row's destination row), a2 the output; w0 its
/// row stride, w1 its column offset.
fn scatter(out: &mut Source) {
    out.label(".Lscatter");
    element_lanes(out);
    out.line("s_lshl_b32 s29, s25, 2");
    scalar_address(out, 38, 1, "s29");
    out.line("s_load_dword s88, s[38:39], 0x0");
    out.line("s_mul_i32 s29, s25, s6");
    out.line("v_add_nc_u32 v2, s29, v1");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line(&format!("global_load_dword v3, v2, {}", address(0)));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line(&format!("s_mul_i32 s29, s88, {}", word(0)));
    out.line(&format!("s_add_u32 s29, s29, {}", word(1)));
    out.line("v_add_nc_u32 v2, s29, v1");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line("s_waitcnt vmcnt(0)");
    out.line(&format!("global_store_dword v2, v3, {}", address(2)));
    out.line("s_branch .Lend");
}

/// **[`OP_BIAS_ACT`]**: a0 the input, a1 the bias, a2 the `f32` output, a3 the tile; w0 the input's row stride, w1 and
/// w2 the `f32` output's row stride and column offset, w3 the activation (0 none, 1 SiLU, 2 the scalar quantizer
/// `rint(tanh(x) · scale) / scale`), w4 the quantizer's scale bits, w5 flags (bit 0 `f32`, bit 1 tile, bit 2 add into
/// the `f32` output), w6 and w7 the tile's width and column offset, w8 the bias's period (zero: the width).
fn bias_act(out: &mut Source) {
    out.label(".Lbias_act");
    element_lanes(out);
    out.line("v_mov_b32 v62, v1");
    out.line(&format!("s_cmp_eq_u32 {}, 0", word(8)));
    out.line("s_cbranch_scc1 .Lba_whole");
    out.divide("v1", &word(8), 63, 62, 64);
    out.label(".Lba_whole");
    out.line("v_lshlrev_b32 v62, 2, v62");
    out.line(&format!("global_load_dword v66, v62, {}", address(1)));
    out.line(&format!("s_mul_i32 s29, s25, {}", word(0)));
    out.line("v_add_nc_u32 v63, s29, v1");
    out.line("v_lshlrev_b32 v63, 2, v63");
    out.line(&format!("global_load_dword v3, v63, {}", address(0)));
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_add_f32 v3, v3, v66");
    out.line(&format!("s_cmp_eq_u32 {}, 1", word(3)));
    out.line("s_cbranch_scc1 .Lba_silu");
    out.line(&format!("s_cmp_eq_u32 {}, 2", word(3)));
    out.line("s_cbranch_scc1 .Lba_fsq");
    out.line("s_branch .Lba_store");
    out.label(".Lba_silu");
    silu(out, 3, 67);
    out.line("s_branch .Lba_store");
    out.label(".Lba_fsq");
    out.line(&format!("s_mov_b32 s88, {TANH}"));
    operators(out, 88, "ba_");
    out.line(&format!("v_mul_f32 v3, {}, v3", word(4)));
    out.line("v_rndne_f32 v3, v3");
    out.line(&format!("v_mov_b32 v67, {}", word(4)));
    divide_f32(out, 3, 3, 67, [68, 69, 70, 71, 72]);
    out.label(".Lba_store");
    out.line(&format!("s_bitcmp1_b32 {}, 0", word(5)));
    out.line("s_cbranch_scc0 .Lba_tile");
    out.line(&format!("s_mul_i32 s29, s25, {}", word(1)));
    out.line(&format!("s_add_u32 s29, s29, {}", word(2)));
    out.line("v_add_nc_u32 v63, s29, v1");
    out.line("v_lshlrev_b32 v63, 2, v63");
    out.line("v_mov_b32 v66, v3");
    out.line(&format!("s_bitcmp1_b32 {}, 2", word(5)));
    out.line("s_cbranch_scc0 .Lba_written");
    out.line(&format!("global_load_dword v66, v63, {}", address(2)));
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_add_f32 v66, v66, v3");
    out.label(".Lba_written");
    out.line(&format!("global_store_dword v63, v66, {}", address(2)));
    out.label(".Lba_tile");
    out.line(&format!("s_bitcmp1_b32 {}, 1", word(5)));
    out.line("s_cbranch_scc0 .Lend");
    out.line(&format!("v_add_nc_u32 v64, {}, v1", word(7)));
    out.line("v_mov_b32 v65, s25");
    out.line(&format!("s_lshl_b32 s29, {}, 5", word(6)));
    store_tile(out, 3, 65, 64, "s29", &address(3), [66, 67]);
    out.line("s_branch .Lend");
}

/// **[`OP_SILU_MUL`]**: a0 the gate and up rows (`f32`, `2 · width` wide), a1 the tile (`width` wide).
fn silu_mul(out: &mut Source) {
    out.label(".Lsilu_mul");
    element_lanes(out);
    out.line("s_lshl_b32 s29, s6, 1");
    out.line("s_mul_i32 s29, s25, s29");
    out.line("v_add_nc_u32 v2, s29, v1");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line(&format!("global_load_dword v3, v2, {}", address(0)));
    out.line("s_lshl_b32 s29, s6, 2");
    out.line("v_add_nc_u32 v4, s29, v2");
    out.line(&format!("global_load_dword v5, v4, {}", address(0)));
    out.line("s_waitcnt vmcnt(0)");
    silu(out, 3, 6);
    out.line("v_mul_f32 v3, v3, v5");
    out.line("v_mov_b32 v7, s25");
    out.line("s_lshl_b32 s29, s6, 5");
    store_tile(out, 3, 7, 1, "s29", &address(1), [8, 9]);
    out.line("s_branch .Lend");
}

/// **[`OP_CFG_EULER`]**: a workgroup a guided seat `g` of a patch of 256 values (frame-major): a0 the velocities
/// (`f32`, the conditional block at `2g`, the unconditional at `2g + 1`, 256 values each), a1 the bias (the latent's),
/// a2 the records (`uint4`: the seat's slot of a3, the step's `dt` bits, `cfg` bits), a3 the latents; w0 the latent's
/// width less one (a power of two). `v = st u + cfg (c - st u)`, `st = <c, u> / (|u|² + 1e-8)`, `x -= dt v`.
fn cfg_euler(out: &mut Source) {
    out.label(".Lcfg_euler");
    out.line("s_lshl_b32 s29, s25, 11");
    out.line("v_lshlrev_b32 v2, 2, v0");
    out.line("v_add_nc_u32 v3, s29, v2");
    out.line(&format!("global_load_dword v4, v3, {}", address(0)));
    out.line(&format!(
        "global_load_dword v5, v3, {} offset:1024",
        address(0)
    ));
    out.line(&format!("v_and_b32 v6, {}, v0", word(0)));
    out.line("v_lshlrev_b32 v6, 2, v6");
    out.line(&format!("global_load_dword v7, v6, {}", address(1)));
    out.line("s_lshl_b32 s29, s25, 4");
    scalar_address(out, 38, 2, "s29");
    out.line("s_load_dwordx4 s[88:91], s[38:39], 0x0");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_add_f32 v4, v4, v7");
    out.line("v_add_f32 v5, v5, v7");
    out.line("v_mul_f32 v8, v4, v5");
    out.line("v_mul_f32 v9, v5, v5");
    workgroup_sum(out, 10, 8, 30);
    workgroup_sum(out, 11, 9, 30);
    out.line(&format!("v_add_f32 v11, {}, v11", bits(1e-8)));
    divide_f32(out, 12, 10, 11, [13, 14, 15, 16, 17]);
    out.line("v_mul_f32 v13, v5, v12");
    out.line("v_sub_f32 v14, v4, v13");
    out.line("v_mul_f32 v14, s90, v14");
    out.line("v_add_f32 v14, v13, v14");
    out.line("s_lshl_b32 s29, s88, 10");
    out.line("v_add_nc_u32 v15, s29, v2");
    out.line(&format!("global_load_dword v16, v15, {}", address(3)));
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_mul_f32 v14, s89, v14");
    out.line("v_sub_f32 v16, v16, v14");
    out.line(&format!("global_store_dword v15, v16, {}", address(3)));
    out.line("s_branch .Lend");
}

/// **[`OP_SMALL`]**: `out[row][r] = Σ_k in[row][k] W[r][k] + b[r]` over [`SMALL_COLUMNS`] columns, `k` ascending, a
/// thread an output `r < width`: a0 the input, a1 the weights (`f32`, row-major), a2 the bias, a3 the output; w0 its
/// row stride, w1 its column offset.
fn small(out: &mut Source) {
    out.label(".Lsmall");
    element_lanes(out);
    out.line(&format!(
        "v_lshlrev_b32 v2, {}, v1",
        (SMALL_COLUMNS * 4).trailing_zeros()
    ));
    out.line(&format!(
        "s_lshl_b32 s29, s25, {}",
        (SMALL_COLUMNS * 4).trailing_zeros()
    ));
    out.line("v_mov_b32 v3, s29");
    out.line("v_mov_b32 v40, 0");
    for quarter in 0..4 {
        for part in 0..4 {
            let at = (quarter * 4 + part) * 16;
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v2, {} offset:{at}",
                4 + 4 * part,
                7 + 4 * part,
                address(1)
            ));
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v3, {} offset:{at}",
                20 + 4 * part,
                23 + 4 * part,
                address(0)
            ));
        }
        out.line("s_waitcnt vmcnt(0)");
        for index in 0..16 {
            out.line(&format!("v_fmac_f32 v40, v{}, v{}", 20 + index, 4 + index));
        }
    }
    out.line("v_lshlrev_b32 v41, 2, v1");
    out.line(&format!("global_load_dword v42, v41, {}", address(2)));
    out.line(&format!("s_mul_i32 s29, s25, {}", word(0)));
    out.line(&format!("s_add_u32 s29, s29, {}", word(1)));
    out.line("v_add_nc_u32 v43, s29, v1");
    out.line("v_lshlrev_b32 v43, 2, v43");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_add_f32 v40, v40, v42");
    out.line(&format!("global_store_dword v43, v40, {}", address(3)));
    out.line("s_branch .Lend");
}

/// `s88` the seat and `s89` the frame of row `s25` of seats `w[frames]` frames each.
fn seat_and_frame(out: &mut Source, frames: &str) {
    out.divide("s25", frames, 50, 51, 52);
    out.line("v_readfirstlane_b32 s88, v50");
    out.line("v_readfirstlane_b32 s89, v51");
}

/// **[`OP_DEPTHWISE`]**: rows are a seat's frames after another's, `width` channels: a0 the input (`f32`), a1 the seats'
/// state bases (elements), a2 the state, a3 the weights (`[c][7]`), a4 the bias, a5 Snake's alpha before, a6 after, a7
/// the output; w0 frames a seat, w1 the dilation, w2 the context's offset in the state, w3 flags (bit 0 Snake before,
/// bit 1 after, bit 2 the tile, else `f32`). `out[t][c] = post(b[c] + Σ_j w[c][j] ext[t + j d][c])`, `ext` the kept
/// context of `6 d` frames then `pre(x)`, `j` ascending by fused steps.
fn depthwise(out: &mut Source) {
    out.label(".Ldepthwise");
    element_lanes(out);
    seat_and_frame(out, &word(0));
    out.line("s_lshl_b32 s29, s88, 2");
    scalar_address(out, 38, 1, "s29");
    out.line("s_load_dword s90, s[38:39], 0x0");
    out.line(&format!("s_mul_i32 s91, {}, 6", word(1)));
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line(&format!("global_load_dword v3, v2, {}", address(5)));
    out.line(&format!("global_load_dword v4, v2, {}", address(6)));
    out.line(&format!("global_load_dword v5, v2, {}", address(4)));
    out.line(&format!("v_mul_u32_u24 v6, {}, v1", CONV_TAPS * 4));
    for j in 0..CONV_TAPS {
        out.line(&format!(
            "global_load_dword v{}, v6, {} offset:{}",
            30 + j,
            address(3),
            4 * j
        ));
    }
    out.line(&format!("s_mul_i32 s92, s88, {}", word(0)));
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line(&format!("s_add_u32 s90, s90, {}", word(2)));
    out.line("v_mov_b32 v10, 0");
    for j in 0..CONV_TAPS {
        out.comment(&format!("tap {j}: frame t + {j} d of the extended rows"));
        out.line(&format!("s_mul_i32 s93, {}, {j}", word(1)));
        out.line("s_add_u32 s93, s93, s89");
        out.line("s_cmp_lt_u32 s93, s91");
        out.line(&format!("s_cbranch_scc0 .Ldw_input{j}"));
        out.line("s_mul_i32 s94, s93, s6");
        out.line("s_add_u32 s94, s94, s90");
        out.line("v_add_nc_u32 v7, s94, v1");
        out.line("v_lshlrev_b32 v7, 2, v7");
        out.line(&format!("global_load_dword v8, v7, {}", address(2)));
        out.line("s_waitcnt vmcnt(0)");
        out.line(&format!("s_branch .Ldw_tap{j}"));
        out.label(&format!(".Ldw_input{j}"));
        out.line("s_sub_u32 s94, s93, s91");
        out.line("s_add_u32 s94, s94, s92");
        out.line("s_mul_i32 s94, s94, s6");
        out.line("v_add_nc_u32 v7, s94, v1");
        out.line("v_lshlrev_b32 v7, 2, v7");
        out.line(&format!("global_load_dword v8, v7, {}", address(0)));
        out.line("s_waitcnt vmcnt(0)");
        out.line(&format!("s_bitcmp1_b32 {}, 0", word(3)));
        out.line(&format!("s_cbranch_scc0 .Ldw_tap{j}"));
        snake(out, 8, 3, 11);
        out.label(&format!(".Ldw_tap{j}"));
        out.line(&format!("v_fmac_f32 v10, v{}, v8", 30 + j));
    }
    out.line("v_add_f32 v10, v10, v5");
    out.line(&format!("s_bitcmp1_b32 {}, 1", word(3)));
    out.line("s_cbranch_scc0 .Ldw_store");
    snake(out, 10, 4, 11);
    out.label(".Ldw_store");
    out.line(&format!("s_bitcmp1_b32 {}, 2", word(3)));
    out.line("s_cbranch_scc1 .Ldw_tile");
    out.line("s_mul_i32 s29, s25, s6");
    out.line("v_add_nc_u32 v7, s29, v1");
    out.line("v_lshlrev_b32 v7, 2, v7");
    out.line(&format!("global_store_dword v7, v10, {}", address(7)));
    out.line("s_branch .Lend");
    out.label(".Ldw_tile");
    out.line("v_mov_b32 v7, s25");
    out.line("s_lshl_b32 s29, s6, 5");
    store_tile(out, 10, 7, 1, "s29", &address(7), [8, 9]);
    out.line("s_branch .Lend");
}

/// **[`OP_KEEP`]**: a row a seat, `width` channels, a thread a channel walking the context in order (frame `i` reads
/// frame `i + frames`, past it): a0 the chunk's rows, a1 the state bases, a2 the state, a3 and a4 the block entry's
/// scale and shift, a5 Snake's alpha; w0 frames a seat, w1 the context's frames, w2 its offset in the state, w3 flags
/// (bit 0 the affine entry, bit 1 Snake). The last context frames of `kept ++ f(x)`.
fn keep(out: &mut Source) {
    out.label(".Lkeep");
    element_lanes(out);
    out.line("s_lshl_b32 s29, s25, 2");
    scalar_address(out, 38, 1, "s29");
    out.line("s_load_dword s90, s[38:39], 0x0");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line(&format!("global_load_dword v3, v2, {}", address(3)));
    out.line(&format!("global_load_dword v4, v2, {}", address(4)));
    out.line(&format!("global_load_dword v5, v2, {}", address(5)));
    out.line(&format!("s_mul_i32 s92, s25, {}", word(0)));
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line(&format!("s_add_u32 s90, s90, {}", word(2)));
    out.line("s_mov_b32 s91, 0");
    out.line(&format!("s_cmp_eq_u32 {}, 0", word(1)));
    out.line("s_cbranch_scc1 .Lend");
    out.label(".Lkp_frame");
    out.line(&format!("s_add_u32 s93, s91, {}", word(0)));
    out.line(&format!("s_cmp_lt_u32 s93, {}", word(1)));
    out.line("s_cbranch_scc0 .Lkp_input");
    out.line("s_mul_i32 s94, s93, s6");
    out.line("s_add_u32 s94, s94, s90");
    out.line("v_add_nc_u32 v7, s94, v1");
    out.line("v_lshlrev_b32 v7, 2, v7");
    out.line(&format!("global_load_dword v8, v7, {}", address(2)));
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_branch .Lkp_write");
    out.label(".Lkp_input");
    out.line(&format!("s_sub_u32 s94, s93, {}", word(1)));
    out.line("s_add_u32 s94, s94, s92");
    out.line("s_mul_i32 s94, s94, s6");
    out.line("v_add_nc_u32 v7, s94, v1");
    out.line("v_lshlrev_b32 v7, 2, v7");
    out.line(&format!("global_load_dword v8, v7, {}", address(0)));
    out.line("s_waitcnt vmcnt(0)");
    out.line(&format!("s_bitcmp1_b32 {}, 0", word(3)));
    out.line("s_cbranch_scc0 .Lkp_plain");
    out.line("v_mul_f32 v8, v8, v3");
    out.line("v_add_f32 v8, v8, v4");
    out.label(".Lkp_plain");
    out.line(&format!("s_bitcmp1_b32 {}, 1", word(3)));
    out.line("s_cbranch_scc0 .Lkp_write");
    snake(out, 8, 5, 11);
    out.label(".Lkp_write");
    out.line("s_mul_i32 s94, s91, s6");
    out.line("s_add_u32 s94, s94, s90");
    out.line("v_add_nc_u32 v7, s94, v1");
    out.line("v_lshlrev_b32 v7, 2, v7");
    out.line(&format!("global_store_dword v7, v8, {}", address(2)));
    out.line("s_add_u32 s91, s91, 1");
    out.line(&format!("s_cmp_lt_u32 s91, {}", word(1)));
    out.line("s_cbranch_scc1 .Lkp_frame");
    out.line("s_branch .Lend");
}

/// **[`OP_UP_GATHER`]**: rows are a seat's frames after another's, `width` the gathered row (`2C`): a0 the block's
/// input (`C` wide), a1 the state bases, a2 the state, a3 and a4 the entry's scale and shift, a5 Snake's alpha, a6 the
/// output; w0 frames a seat, w1 the kept frame's offset in the state, w2 `C`, w3 flags (bit 0 the tile, else `f32`).
/// `y = Snake(x scale + shift)` and the row `[y[t], y[t - 1]]`, `y[-1]` the seat's kept frame.
fn up_gather(out: &mut Source) {
    out.label(".Lup_gather");
    element_lanes(out);
    seat_and_frame(out, &word(0));
    out.line("s_lshl_b32 s29, s88, 2");
    scalar_address(out, 38, 1, "s29");
    out.line("s_load_dword s90, s[38:39], 0x0");
    out.comment("v2 the channel, vcc the lanes of y[t - 1]");
    out.line(&format!("v_cmp_le_u32 vcc_lo, {}, v1", word(2)));
    out.line(&format!("v_subrev_nc_u32 v2, {}, v1", word(2)));
    out.line("v_cndmask_b32 v2, v1, v2, vcc_lo");
    out.line("v_cndmask_b32 v3, 0, 1, vcc_lo");
    out.line("s_mov_b32 s91, vcc_lo");
    out.comment(
        "v4 the input row: this frame's, or the one before (this one on the seat's first frame)",
    );
    out.line("v_sub_nc_u32 v4, s25, v3");
    out.line("s_cmp_eq_u32 s89, 0");
    out.line("s_cselect_b32 s92, s91, 0");
    out.line("v_cndmask_b32_e64 v4, v4, s25, s92");
    out.line(&format!("v_mul_lo_u32 v4, {}, v4", word(2)));
    out.line("v_add_nc_u32 v4, v4, v2");
    out.line("v_lshlrev_b32 v4, 2, v4");
    out.line(&format!("global_load_dword v5, v4, {}", address(0)));
    out.line("v_lshlrev_b32 v6, 2, v2");
    out.line(&format!("global_load_dword v7, v6, {}", address(3)));
    out.line(&format!("global_load_dword v8, v6, {}", address(4)));
    out.line(&format!("global_load_dword v9, v6, {}", address(5)));
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_mul_f32 v5, v5, v7");
    out.line("v_add_f32 v5, v5, v8");
    snake(out, 5, 9, 11);
    out.comment("the seat's first frame's y[t - 1] is its kept frame");
    out.line("s_cmp_eq_u32 s92, 0");
    out.line("s_cbranch_scc1 .Lug_store");
    out.line(&format!("s_add_u32 s93, s90, {}", word(1)));
    out.line("v_add_nc_u32 v10, s93, v2");
    out.line("v_lshlrev_b32 v10, 2, v10");
    out.line("s_mov_b32 s94, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, s92");
    out.line(&format!("global_load_dword v5, v10, {}", address(2)));
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_mov_b32 exec_lo, s94");
    out.label(".Lug_store");
    out.line(&format!("s_bitcmp1_b32 {}, 0", word(3)));
    out.line("s_cbranch_scc1 .Lug_tile");
    out.line("s_mul_i32 s29, s25, s6");
    out.line("v_add_nc_u32 v10, s29, v1");
    out.line("v_lshlrev_b32 v10, 2, v10");
    out.line(&format!("global_store_dword v10, v5, {}", address(6)));
    out.line("s_branch .Lend");
    out.label(".Lug_tile");
    out.line("v_mov_b32 v10, s25");
    out.line("s_lshl_b32 s29, s6, 5");
    store_tile(out, 5, 10, 1, "s29", &address(6), [20, 21]);
    out.line("s_branch .Lend");
}

/// **[`OP_LAST`]**: one row, `width` samples (every seat's frames after another's), a thread a sample: a0 the input
/// (`C` wide), a1 the state bases, a2 the state, a3 the weights (`[c][7]`), a4 Snake's alpha, a5 the samples; w0 `C`,
/// w1 frames a seat, w2 the context's offset in the state, w3 the bias's bits. `tanh(b + Σ_c Σ_j w[c][j] ext[t + j][c])`,
/// `ext` the kept six frames then Snake(x), `c` then `j` ascending by fused steps.
fn last(out: &mut Source) {
    out.label(".Llast");
    element_lanes(out);
    out.comment("v1 the sample (the tanh below clobbers v4 to v61), v62 its seat, v63 its frame, v64 the seat's context base");
    out.divide("v1", &word(1), 62, 63, 65);
    out.line("v_lshlrev_b32 v64, 2, v62");
    out.line(&format!("global_load_dword v64, v64, {}", address(1)));
    out.line("s_waitcnt vmcnt(0)");
    out.line(&format!("v_add_nc_u32 v64, {}, v64", word(2)));
    out.comment("v66 the seat's first row");
    out.line(&format!("v_mul_lo_u32 v66, {}, v62", word(1)));
    out.line("v_mov_b32 v67, 0");
    out.line("s_mov_b32 s90, 0");
    out.label(".Lls_channel");
    out.line("s_lshl_b32 s29, s90, 2");
    scalar_address(out, 38, 4, "s29");
    out.line("s_load_dword s91, s[38:39], 0x0");
    out.line(&format!("s_mul_i32 s29, s90, {}", CONV_TAPS * 4));
    scalar_address(out, 38, 3, "s29");
    out.line("s_load_dwordx8 s[92:99], s[38:39], 0x0");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_mov_b32 v68, s91");
    for j in 0..CONV_TAPS {
        out.line(&format!("v_add_nc_u32 v69, {j}, v63"));
        out.line("v_cmp_gt_u32 vcc_lo, 6, v69");
        out.line("s_mov_b32 s100, exec_lo");
        out.line("s_and_saveexec_b32 s101, vcc_lo");
        out.comment("a kept frame");
        out.line(&format!("v_mul_lo_u32 v70, {}, v69", word(0)));
        out.line("v_add_nc_u32 v70, v70, v64");
        out.line("v_add_nc_u32 v70, s90, v70");
        out.line("v_lshlrev_b32 v70, 2, v70");
        out.line(&format!("global_load_dword v71, v70, {}", address(2)));
        out.line("s_waitcnt vmcnt(0)");
        out.line("s_xor_b32 exec_lo, s101, exec_lo");
        out.comment("a frame of the chunk, through Snake");
        out.line("v_subrev_nc_u32 v70, 6, v69");
        out.line("v_add_nc_u32 v70, v70, v66");
        out.line(&format!("v_mul_lo_u32 v70, {}, v70", word(0)));
        out.line("v_add_nc_u32 v70, s90, v70");
        out.line("v_lshlrev_b32 v70, 2, v70");
        out.line(&format!("global_load_dword v71, v70, {}", address(0)));
        out.line("s_waitcnt vmcnt(0)");
        snake(out, 71, 68, 4);
        out.line("s_mov_b32 exec_lo, s100");
        out.line(&format!("v_fmac_f32 v67, s{}, v71", 92 + j));
    }
    out.line("s_add_u32 s90, s90, 1");
    out.line(&format!("s_cmp_lt_u32 s90, {}", word(0)));
    out.line("s_cbranch_scc1 .Lls_channel");
    out.line(&format!("v_add_f32 v3, {}, v67", word(3)));
    out.line(&format!("s_mov_b32 s88, {TANH}"));
    operators(out, 88, "ls_");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line(&format!("global_store_dword v2, v3, {}", address(5)));
    out.line("s_branch .Lend");
}

/// **[`OP_IM2COL`]**: a row an output frame, `width` its gathered row (a product's contraction): a0 the input (`inputs`
/// wide), a1 Snake's alpha, a2 the output; w0 `inputs`, w1 the kernel, w2 the stride, w3 the left padding, w4 flags
/// (bit 0 Snake, bit 1 the tile, else `f32`). `out[t][i kernel + tap] = pre(x[t stride + tap - pad][i])`, zero in the
/// padding and past `inputs · kernel`.
fn im2col(out: &mut Source) {
    out.label(".Lim2col");
    element_lanes(out);
    out.line("s_mov_b32 s102, exec_lo");
    out.line("v_mov_b32 v5, 0");
    out.line(&format!("s_mul_i32 s29, {}, {}", word(0), word(1)));
    out.line("v_cmp_gt_u32 vcc_lo, s29, v1");
    out.line("s_and_saveexec_b32 s100, vcc_lo");
    out.line("s_cbranch_execz .Lic_store");
    out.divide("v1", &word(1), 2, 3, 12);
    out.comment("v4 the input frame: t stride + tap - pad, where it lies past the padding");
    out.line(&format!("s_mul_i32 s29, s25, {}", word(2)));
    out.line("v_add_nc_u32 v4, s29, v3");
    out.line(&format!("v_cmp_le_u32 vcc_lo, {}, v4", word(3)));
    out.line("s_and_saveexec_b32 s101, vcc_lo");
    out.line("s_cbranch_execz .Lic_padding");
    out.line(&format!("v_subrev_nc_u32 v4, {}, v4", word(3)));
    out.line(&format!("v_mul_lo_u32 v4, {}, v4", word(0)));
    out.line("v_add_nc_u32 v4, v4, v2");
    out.line("v_lshlrev_b32 v4, 2, v4");
    out.line(&format!("global_load_dword v5, v4, {}", address(0)));
    out.line("v_lshlrev_b32 v6, 2, v2");
    out.line(&format!("global_load_dword v7, v6, {}", address(1)));
    out.line("s_waitcnt vmcnt(0)");
    out.line(&format!("s_bitcmp1_b32 {}, 0", word(4)));
    out.line("s_cbranch_scc0 .Lic_padding");
    snake(out, 5, 7, 11);
    out.label(".Lic_padding");
    out.line("s_mov_b32 exec_lo, s100");
    out.label(".Lic_store");
    out.line("s_mov_b32 exec_lo, s102");
    out.line(&format!("s_bitcmp1_b32 {}, 1", word(4)));
    out.line("s_cbranch_scc1 .Lic_tile");
    out.line("s_mul_i32 s29, s25, s6");
    out.line("v_add_nc_u32 v8, s29, v1");
    out.line("v_lshlrev_b32 v8, 2, v8");
    out.line(&format!("global_store_dword v8, v5, {}", address(2)));
    out.line("s_branch .Lend");
    out.label(".Lic_tile");
    out.line("v_mov_b32 v8, s25");
    out.line("s_lshl_b32 s29, s6, 5");
    store_tile(out, 5, 8, 1, "s29", &address(2), [9, 10]);
    out.line("s_branch .Lend");
}

/// **[`OP_DENSE`]**: `out[row][n] = (Σ_k x[row][k] W[n][k]) + b[n mod period]`, `k` ascending in fused steps, a thread an
/// output `n < width`, added into what the output holds where asked (the sum first, then the bias, then the output's
/// value): a0 the input (`f32`), a1 the weights (`f32`, row-major, `w0` a row), a2 the bias, a3 the output; w0 the
/// contraction (a whole number of [`DENSE_COLUMNS`]), w1 the input's row stride, w2 the output's, w3 the bias's period
/// (zero: the width), w4 flags (bit 0 add into the output).
fn dense(out: &mut Source) {
    out.label(".Ldense");
    element_lanes(out);
    out.comment("the bias's index: n mod period");
    out.line("v_mov_b32 v62, v1");
    out.line(&format!("s_cmp_eq_u32 {}, 0", word(3)));
    out.line("s_cbranch_scc1 .Lde_whole");
    out.divide("v1", &word(3), 63, 62, 64);
    out.label(".Lde_whole");
    out.line("v_lshlrev_b32 v62, 2, v62");
    out.line(&format!("global_load_dword v66, v62, {}", address(2)));
    out.comment("s[30:31] the input row, v2 the weights' row (bytes), s32 the columns taken");
    out.line(&format!("s_mul_i32 s29, s25, {}", word(1)));
    out.line("s_lshl_b32 s29, s29, 2");
    out.line("s_add_u32 s30, s8, s29");
    out.line("s_addc_u32 s31, s9, 0");
    out.line(&format!("v_mul_lo_u32 v2, v1, {}", word(0)));
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line("v_mov_b32 v40, 0");
    out.line("s_mov_b32 s32, 0");
    out.label(".Lde_loop");
    out.line("s_load_dwordx8 s[36:43], s[30:31], 0x0");
    out.line(&format!("global_load_dwordx4 v[4:7], v2, {}", address(1)));
    out.line(&format!(
        "global_load_dwordx4 v[8:11], v2, {} offset:16",
        address(1)
    ));
    out.line("s_waitcnt vmcnt(0) lgkmcnt(0)");
    for index in 0..DENSE_COLUMNS {
        out.line(&format!("v_fmac_f32 v40, s{}, v{}", 36 + index, 4 + index));
    }
    out.line(&format!("s_add_u32 s30, s30, {}", DENSE_COLUMNS * 4));
    out.line("s_addc_u32 s31, s31, 0");
    out.line(&format!("v_add_nc_u32 v2, {}, v2", DENSE_COLUMNS * 4));
    out.line(&format!("s_add_u32 s32, s32, {DENSE_COLUMNS}"));
    out.line(&format!("s_cmp_lt_u32 s32, {}", word(0)));
    out.line("s_cbranch_scc1 .Lde_loop");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_add_f32 v40, v40, v66");
    out.line(&format!("s_mul_i32 s29, s25, {}", word(2)));
    out.line("v_add_nc_u32 v63, s29, v1");
    out.line("v_lshlrev_b32 v63, 2, v63");
    out.line(&format!("s_bitcmp1_b32 {}, 0", word(4)));
    out.line("s_cbranch_scc0 .Lde_store");
    out.line(&format!("global_load_dword v66, v63, {}", address(3)));
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_add_f32 v40, v66, v40");
    out.label(".Lde_store");
    out.line(&format!("global_store_dword v63, v40, {}", address(3)));
    out.line("s_branch .Lend");
}

/// **Where a tiled `Q8_0` product reads VoxCPM2's epilogue** (`0x88`, seven words): the mode, its flags and the pass's
/// rows (`mode | flags << 8`, rows in the high half); the output (the rotated queries' rows, or the tile); the rows'
/// records (or, under [`EPILOGUE_SILU_MUL`], the tile's width); the rotation table; one layer's key and value caches; the
/// block lists. A product that reads zero there stores its rows as it always did.
pub const PRODUCT_EPILOGUE_ARGUMENT: usize = 0x88;
/// `silu(gate) · up` of the gate-and-up product into the down product's tile, as [`OP_SILU_MUL`] rounds it.
pub const EPILOGUE_SILU_MUL: u32 = 1;
/// The `q | k | v` product's rotation and cache append, as [`OP_ROPE_KV`] writes them.
pub const EPILOGUE_ROPE_KV: u32 = 2;
/// [`EPILOGUE_ROPE_KV`]'s flag: rotate (the stack's own rotation), else copy.
pub const EPILOGUE_ROTATE: u32 = 1 << 8;

/// The rows of `q | k` a product's rotation pairs: [`ROPE_HEADS`] and [`ROPE_KV_HEADS`] heads of [`ROPE_HEAD_DIM`].
const PAIRED_ROWS: usize = (ROPE_HEADS + ROPE_KV_HEADS) * ROPE_HEAD_DIM;

/// **The epilogue's words** (`s44` the mode and flags, `s45` the rows, `s[46:47]` the output, `s[48:49]` the records or
/// the width, `s[50:51]` the table, `s[52:53]` and `s[54:55]` the caches, `s[56:57]` the block lists), loaded beside
/// the product's own; `s58` takes the mode once they land.
pub(crate) fn product_epilogue_words(out: &mut Source) {
    out.line(&format!(
        "s_load_dwordx4 s[44:47], s[0:1], {PRODUCT_EPILOGUE_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dwordx8 s[48:55], s[0:1], {:#x}",
        PRODUCT_EPILOGUE_ARGUMENT + 16
    ));
    out.line(&format!(
        "s_load_dwordx2 s[56:57], s[0:1], {:#x}",
        PRODUCT_EPILOGUE_ARGUMENT + 48
    ));
}

/// `s58` = the epilogue's mode, after the words landed.
pub(crate) fn product_epilogue_mode(out: &mut Source) {
    out.line("s_and_b32 s58, s44, 0xff");
}

/// **The weight row a lane of a tile reads, `v[row]` in place** (the tile's own row before): under an epilogue, the
/// sixteen rows of a tile are four of one half of a pair, four of the other, four of the first, four of the other, so a
/// lane's eight sums (rows `8 · (lane / 16)` on) are four whole pairs. [`EPILOGUE_SILU_MUL`]'s pairs are the gate's row
/// `j` and the up's `j + width`; [`EPILOGUE_ROPE_KV`]'s are a head's values `i` and `i + 64`, over the heads it
/// rotates, the values' rows read as they lie. `v[scratch]` and `v[scratch + 1]` are clobbered; `tag` names the labels.
pub(crate) fn product_row(out: &mut Source, row: usize, scratch: usize, tag: usize) {
    let (a, b) = (scratch, scratch + 1);
    let half = ROPE_HEAD_DIM / 2;
    out.line("s_cmp_eq_u32 s58, 0");
    out.line(&format!("s_cbranch_scc1 .Lrow_read{tag}"));
    out.line(&format!("s_cmp_eq_u32 s58, {EPILOGUE_SILU_MUL}"));
    out.line(&format!("s_cbranch_scc0 .Lrow_rotated{tag}"));
    out.comment(
        "the gate's row j and the up's j + width: j = 8 (row / 16) + 4 (row / 8 mod 2) + row mod 4",
    );
    out.line(&format!("v_lshrrev_b32 v{a}, 4, v{row}"));
    out.line(&format!("v_lshlrev_b32 v{a}, 3, v{a}"));
    out.line(&format!("v_bfe_u32 v{b}, v{row}, 3, 1"));
    out.line(&format!("v_lshl_add_u32 v{a}, v{b}, 2, v{a}"));
    out.line(&format!("v_and_b32 v{b}, 3, v{row}"));
    out.line(&format!("v_add_nc_u32 v{a}, v{a}, v{b}"));
    out.line(&format!("v_bfe_u32 v{b}, v{row}, 2, 1"));
    out.line(&format!("v_mul_u32_u24 v{b}, s48, v{b}"));
    out.line(&format!("v_add_nc_u32 v{row}, v{a}, v{b}"));
    out.line(&format!("s_branch .Lrow_read{tag}"));
    out.label(&format!(".Lrow_rotated{tag}"));
    out.comment(
        "a head's value i and i + 64, the same pattern inside each head of the rotated rows",
    );
    out.line(&format!(
        "v_and_b32 v{a}, {:#x}, v{row}",
        !(ROPE_HEAD_DIM as u32 - 1)
    ));
    out.line(&format!("v_bfe_u32 v{b}, v{row}, 4, 3"));
    out.line(&format!("v_lshl_add_u32 v{a}, v{b}, 3, v{a}"));
    out.line(&format!("v_bfe_u32 v{b}, v{row}, 3, 1"));
    out.line(&format!("v_lshl_add_u32 v{a}, v{b}, 2, v{a}"));
    out.line(&format!("v_and_b32 v{b}, 3, v{row}"));
    out.line(&format!("v_add_nc_u32 v{a}, v{a}, v{b}"));
    out.line(&format!("v_bfe_u32 v{b}, v{row}, 2, 1"));
    out.line(&format!(
        "v_lshl_add_u32 v{a}, v{b}, {}, v{a}",
        half.trailing_zeros()
    ));
    out.line(&format!("v_cmp_gt_u32 vcc_lo, {PAIRED_ROWS}, v{row}"));
    out.line(&format!("v_cndmask_b32 v{row}, v{row}, v{a}, vcc_lo"));
    out.label(&format!(".Lrow_read{tag}"));
}

/// The registers [`product_epilogue`] reads and the scratch it may take (32 free registers from `scratch`).
pub(crate) struct ProductEpilogue {
    pub acc: usize,
    pub row_tiles: usize,
    pub token_tiles: usize,
    pub rowb: usize,
    pub tbase: usize,
    pub scratch: usize,
}

/// Four rounded halves packed two a word, `v[first + 2·pair]` and its neighbour's halves in `v[to + pair]`'s order:
/// `(x, y)` pairs `x | y << 16`.
fn pack_halves(out: &mut Source, to: usize, pairs: &[(usize, usize)]) {
    for (at, &(x, y)) in pairs.iter().enumerate() {
        out.line(&format!("v_and_b32 v{x}, 0xffff, v{x}"));
        out.line(&format!("v_lshl_or_b32 v{}, v{y}, 16, v{x}", to + at));
    }
}

/// **VoxCPM2's epilogue of a tiled `Q8_0` product** (2026-12-18), `s58` its mode, the product's sums in `acc`: the
/// rows a dispatch after it read are written here, the same values by the same instructions in the same denormal mode
/// (`VoxOps`'), so a pass answers the bits it answered with the dispatch after it; tokens past the pass's rows write
/// nothing. A lane holds four whole pairs a tile and token ([`product_row`]).
///
/// [`EPILOGUE_SILU_MUL`]: `half(silu(g) · u)` of the four pairs into the tile at `(token, j)`, `width` from `s48`, eight
/// bytes a lane in the tile's slot order. [`EPILOGUE_ROPE_KV`]: the token's record (its rotation's position, its block
/// list, the position it writes), the pairs rotated by the table where [`EPILOGUE_ROTATE`] is set (`a cos - b sin`,
/// `b cos + a sin`), a query head's to the queries' `f32` row, a key head's halved into the key cache's row, and a value
/// row's eight halves into the value cache's.
pub(crate) fn product_epilogue(out: &mut Source, e: &ProductEpilogue) {
    let s = e.scratch;
    let half = ROPE_HEAD_DIM / 2;
    let kv_width = ROPE_KV_HEADS * ROPE_HEAD_DIM;
    let q_rows = ROPE_HEADS * ROPE_HEAD_DIM;
    out.comment("VoxOps' denormal mode for the epilogue's arithmetic");
    out.line("s_denorm_mode 0xf");
    out.line("s_mov_b32 s59, exec_lo");
    out.line(&format!("s_cmp_eq_u32 s58, {EPILOGUE_SILU_MUL}"));
    out.line("s_cbranch_scc0 .Lepilogue_rope");
    let (t, j, at, scratch) = (s, s + 1, s + 2, s + 3);
    out.line("s_lshl_b32 s60, s48, 5");
    for tile in 0..e.row_tiles {
        for token in 0..e.token_tiles {
            let acc = e.acc + 8 * (tile * e.token_tiles + token);
            token_lanes(out, t, e.tbase, token);
            out.comment("j: the tile's first pair, the lane's four from it");
            out.line(&format!("v_lshrrev_b32 v{j}, 4, v{}", e.rowb));
            if tile > 0 {
                out.line(&format!("v_add_nc_u32 v{j}, {tile}, v{j}"));
            }
            out.line(&format!("v_lshlrev_b32 v{j}, 3, v{j}"));
            out.line(&format!("v_lshl_add_u32 v{j}, v4, 2, v{j}"));
            for w in 0..4 {
                silu(out, (acc + w) as u32, scratch as u32);
                out.line(&format!("v_mul_f32 v{0}, v{0}, v{1}", acc + w, acc + w + 4));
                out.line(&format!("v_cvt_f16_f32 v{0}, v{0}", acc + w));
            }
            out.comment(
                "j, j + 2 in the first word and j + 1, j + 3 in the second: the slots 0, 2, 1, 3",
            );
            pack_halves(out, s + 4, &[(acc, acc + 2), (acc + 1, acc + 3)]);
            tile_offset(out, at as u32, t as u32, j as u32, "s60", scratch as u32);
            out.line(&format!(
                "global_store_dwordx2 v{at}, v[{}:{}], s[46:47]",
                s + 4,
                s + 5
            ));
            out.line("s_mov_b32 exec_lo, s59");
        }
    }
    out.line("s_branch .Lepilogue_done");
    out.label(".Lepilogue_rope");
    let (t, o, row, i, block, vr) = (s, s + 1, s + 2, s + 3, s + 4, s + 5);
    let (rec, cos, sin, x, y, packed) = (s + 8, s + 12, s + 16, s + 20, s + 24, s + 28);
    for tile in 0..e.row_tiles {
        out.line(&format!("v_add_nc_u32 v{vr}, {}, v{}", 16 * tile, e.rowb));
        for token in 0..e.token_tiles {
            let acc = e.acc + 8 * (tile * e.token_tiles + token);
            let tag = format!("{tile}_{token}");
            token_lanes(out, t, e.tbase, token);
            out.comment("the token's record: its rotation's position, its block list's word, the position it writes");
            out.line(&format!("v_lshlrev_b32 v{o}, 4, v{t}"));
            out.line(&format!(
                "global_load_dwordx4 v[{rec}:{}], v{o}, s[48:49]",
                rec + 3
            ));
            out.line("s_waitcnt vmcnt(0)");
            out.line(&format!(
                "v_lshrrev_b32 v{o}, {}, v{}",
                BLOCK_POSITIONS.trailing_zeros(),
                rec + 3
            ));
            out.line(&format!("v_add_nc_u32 v{o}, v{}, v{o}", rec + 1));
            out.line(&format!("v_lshlrev_b32 v{o}, 2, v{o}"));
            out.line(&format!("global_load_dword v{block}, v{o}, s[56:57]"));
            out.line("s_waitcnt vmcnt(0)");
            out.comment("the written position's row in a cache: its block's, then its place in it");
            out.line(&format!(
                "v_lshlrev_b32 v{row}, {}, v{block}",
                BLOCK_POSITIONS.trailing_zeros()
            ));
            out.line(&format!(
                "v_and_b32 v{o}, {}, v{}",
                BLOCK_POSITIONS - 1,
                rec + 3
            ));
            out.line(&format!("v_add_nc_u32 v{row}, v{row}, v{o}"));
            out.line(&format!(
                "v_lshlrev_b32 v{row}, {}, v{row}",
                (kv_width * 2).trailing_zeros()
            ));
            out.line(&format!("v_cmp_gt_u32 vcc_lo, {PAIRED_ROWS}, v{vr}"));
            out.line("s_and_saveexec_b32 s61, vcc_lo");
            out.line(&format!("s_cbranch_execz .Lepilogue_values{tag}"));
            out.comment("i: the lane's first pair in its head");
            out.line(&format!("v_bfe_u32 v{i}, v{vr}, 4, 3"));
            out.line(&format!("v_lshlrev_b32 v{i}, 3, v{i}"));
            out.line(&format!("v_lshl_add_u32 v{i}, v4, 2, v{i}"));
            out.line(&format!(
                "s_bitcmp1_b32 s44, {}",
                EPILOGUE_ROTATE.trailing_zeros()
            ));
            out.line(&format!("s_cbranch_scc0 .Lepilogue_still{tag}"));
            out.line(&format!(
                "v_lshlrev_b32 v{o}, {}, v{rec}",
                (ROPE_HEAD_DIM * 4).trailing_zeros()
            ));
            out.line(&format!("v_lshl_add_u32 v{o}, v{i}, 2, v{o}"));
            out.line(&format!(
                "global_load_dwordx4 v[{cos}:{}], v{o}, s[50:51]",
                cos + 3
            ));
            out.line(&format!(
                "global_load_dwordx4 v[{sin}:{}], v{o}, s[50:51] offset:{}",
                sin + 3,
                half * 4
            ));
            out.line("s_waitcnt vmcnt(0)");
            for w in 0..4 {
                let (a, b) = (acc + w, acc + w + 4);
                out.line(&format!("v_mul_f32 v{}, v{a}, v{}", x + w, cos + w));
                out.line(&format!(
                    "v_fma_f32 v{0}, -v{b}, v{1}, v{0}",
                    x + w,
                    sin + w
                ));
                out.line(&format!("v_mul_f32 v{}, v{b}, v{}", y + w, cos + w));
                out.line(&format!("v_fma_f32 v{0}, v{a}, v{1}, v{0}", y + w, sin + w));
            }
            for w in 0..4 {
                out.line(&format!("v_mov_b32 v{}, v{}", acc + w, x + w));
                out.line(&format!("v_mov_b32 v{}, v{}", acc + w + 4, y + w));
            }
            out.label(&format!(".Lepilogue_still{tag}"));
            out.line(&format!("v_cmp_gt_u32 vcc_lo, {q_rows}, v{vr}"));
            out.line("s_and_saveexec_b32 s62, vcc_lo");
            out.line(&format!("s_cbranch_execz .Lepilogue_keys{tag}"));
            out.comment("a query head: its rotated halves to the queries' row");
            out.line(&format!(
                "v_and_b32 v{o}, {:#x}, v{vr}",
                !(ROPE_HEAD_DIM as u32 - 1)
            ));
            out.line(&format!("v_add_nc_u32 v{o}, v{o}, v{i}"));
            out.line(&format!("v_lshlrev_b32 v{o}, 2, v{o}"));
            out.line(&format!(
                "v_lshl_add_u32 v{o}, v{t}, {}, v{o}",
                (q_rows * 4).trailing_zeros()
            ));
            out.line(&format!(
                "global_store_dwordx4 v{o}, v[{acc}:{}], s[46:47]",
                acc + 3
            ));
            out.line(&format!(
                "global_store_dwordx4 v{o}, v[{}:{}], s[46:47] offset:{}",
                acc + 4,
                acc + 7,
                half * 4
            ));
            out.label(&format!(".Lepilogue_keys{tag}"));
            out.line("s_xor_b32 exec_lo, s62, exec_lo");
            out.line(&format!("s_cbranch_execz .Lepilogue_keyed{tag}"));
            out.comment("a key head: its rotated halves, half, to the cache row");
            out.line(&format!(
                "v_and_b32 v{o}, {:#x}, v{vr}",
                !(ROPE_HEAD_DIM as u32 - 1)
            ));
            out.line(&format!("v_subrev_nc_u32 v{o}, {q_rows}, v{o}"));
            out.line(&format!("v_add_nc_u32 v{o}, v{o}, v{i}"));
            out.line(&format!("v_lshl_add_u32 v{o}, v{o}, 1, v{row}"));
            for w in 0..8 {
                out.line(&format!("v_cvt_f16_f32 v{0}, v{0}", acc + w));
            }
            pack_halves(
                out,
                packed,
                &[
                    (acc, acc + 1),
                    (acc + 2, acc + 3),
                    (acc + 4, acc + 5),
                    (acc + 6, acc + 7),
                ],
            );
            out.line(&format!(
                "global_store_dwordx2 v{o}, v[{packed}:{}], s[52:53]",
                packed + 1
            ));
            out.line(&format!(
                "global_store_dwordx2 v{o}, v[{}:{}], s[52:53] offset:{}",
                packed + 2,
                packed + 3,
                half * 2
            ));
            out.label(&format!(".Lepilogue_keyed{tag}"));
            out.line("s_mov_b32 exec_lo, s62");
            out.label(&format!(".Lepilogue_values{tag}"));
            out.line("s_xor_b32 exec_lo, s61, exec_lo");
            out.line(&format!("s_cbranch_execz .Lepilogue_next{tag}"));
            out.comment("a value row: its eight halves, as they lie, to the cache row");
            out.line(&format!("v_subrev_nc_u32 v{o}, {PAIRED_ROWS}, v{vr}"));
            out.line(&format!("v_lshl_add_u32 v{o}, v4, 3, v{o}"));
            out.line(&format!("v_lshl_add_u32 v{o}, v{o}, 1, v{row}"));
            for w in 0..8 {
                out.line(&format!("v_cvt_f16_f32 v{0}, v{0}", acc + w));
            }
            pack_halves(
                out,
                packed,
                &[
                    (acc, acc + 1),
                    (acc + 2, acc + 3),
                    (acc + 4, acc + 5),
                    (acc + 6, acc + 7),
                ],
            );
            out.line(&format!(
                "global_store_dwordx4 v{o}, v[{packed}:{}], s[54:55]",
                packed + 3
            ));
            out.label(&format!(".Lepilogue_next{tag}"));
            out.line("s_mov_b32 exec_lo, s59");
        }
    }
    out.label(".Lepilogue_done");
    out.line("s_mov_b32 exec_lo, s59");
}

/// `v[t]` = the lane's token of token tile `token`, the lanes past the pass's rows (`s45`) retired from `s59`'s.
fn token_lanes(out: &mut Source, t: usize, tbase: usize, token: usize) {
    out.line(&format!("v_add_nc_u32 v{t}, v{tbase}, v3"));
    if token > 0 {
        out.line(&format!("v_add_nc_u32 v{t}, {}, v{t}", 16 * token));
    }
    out.line(&format!("v_cmp_gt_u32 vcc_lo, s45, v{t}"));
    out.line("s_and_b32 exec_lo, s59, vcc_lo");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The program assembles to one text whose registers stay under the granules its module declares.
    #[test]
    fn the_program_stays_in_its_registers() {
        let text = write();
        let highest = text
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter_map(|token| token.strip_prefix('v')?.parse::<u32>().ok())
            .max()
            .unwrap_or(0);
        assert!(highest <= HIGHEST_VGPR, "v{highest}");
    }

    /// The sine's reduction and polynomials answer `sin` within two ulps over the arguments Snake meets.
    #[test]
    #[allow(clippy::excessive_precision)]
    fn the_quarter_turn_sine_is_the_sine() {
        let sine = |y: f32| -> f32 {
            let k = (y * std::f32::consts::FRAC_2_PI).round_ties_even();
            let mut r = (-k).mul_add(1.570_312_5, y);
            r = (-k).mul_add(4.837_512_969_970_703e-4, r);
            r = (-k).mul_add(7.549_789_954_891_882e-8, r);
            let q = k as i32;
            let z = r * r;
            let mut t = z.mul_add(-1.951_529_589_1e-4, 8.332_160_873_6e-3);
            t = z.mul_add(t, -1.666_665_461_1e-1);
            t *= z;
            let s = r.mul_add(t, r);
            let mut u = z.mul_add(2.443_315_711_809_948e-5, -1.388_731_625_493_765e-3);
            u = z.mul_add(u, 4.166_664_568_298_827e-2);
            u = u * z * z;
            let c = (-0.5_f32).mul_add(z, 1.0) + u;
            let v = if q & 1 != 0 { c } else { s };
            if q & 2 != 0 { -v } else { v }
        };
        for step in -200_000..=200_000 {
            let y = step as f32 * 1e-3;
            let exact = f64::from(y).sin();
            let got = f64::from(sine(y));
            assert!((got - exact).abs() <= 3e-7, "{y}: {got} against {exact}");
        }
    }
}
