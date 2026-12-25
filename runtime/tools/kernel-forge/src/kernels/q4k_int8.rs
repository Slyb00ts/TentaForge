// =============================================================================
// File: q4k_int8.rs
// Description: The per-token INT8 activation product of a release trained for it (Muse Glimmer 1.5's "INT4w / INT8a", ADR-0050 amendment of 2026-12-19) on gfx1201: the release's quantizer of the half-precision tile to one f16 scale a token, and the Q4_K product of one-run superblocks on v_wmma_i32_16x16x16_iu8, a superblock's sixteen matrix steps one exact integer, two fused multiply-adds a superblock after it, at four token tiles.
// Example: kernel-forge q4k-int8-t128 backends/amd/asm/q4k_int8_t128_gfx1201_v1.s
// =============================================================================

//! **The definition** is `tenta_quant::token_int8`'s, bit for bit, every backend's and the oracle's. The activations: a
//! token's `m = max |x|` over its half values (a NaN anywhere makes it NaN), `s = f32(f16(max(m / 127, 2^-24)))` (an
//! infinite `m` an infinite `s`, a NaN `m` a NaN `s`), `q = clamp(rne(x / s), -127, 127)` with both quotients IEEE
//! binary32's (`sampling::divide_f32`), a NaN quotient coding 0; beside the codes each superblock's code sum `A_b`. The
//! product of row `r` and token `t`: from `+0.0`, over the row's superblocks in order, `acc = fma(ws_b, f32(S_b), acc)`
//! then `acc = fma(wm_b, f32(A_b), acc)`, where `S_b` is the superblock's sixteen matrix steps summed by the integer
//! matrix instruction (exact: `|S_b| < 2^22`), `ws_b = f32(d) · sc` and `wm_b = -(f32(dmin) · m)` the one-run
//! superblock's (exact); then `rn(acc · s_t)`.
//!
//! **The integer is read as a float by its accumulator's start.** The first matrix step of a superblock starts from
//! the bits of `1.5 · 2^23` (`0x4b40_0000`), so the accumulator's bits after the sixteen steps are those of the float
//! `1.5 · 2^23 + I` (`|I| < 2^22`, one integer a unit at that binade), and one dual-issued subtraction of `1.5 · 2^23`
//! leaves `f32(I)` exactly.
//!
//! **The shape.** A workgroup of eight waves multiplies 128 rows by a tile of tokens (16, 32, 64 or 128): `row_waves`
//! waves across the rows, each `tn` row tiles of sixteen, and `8 / row_waves` across the tokens, each `tm` token tiles
//! of sixteen. A wave's `tm · tn` superblock accumulators live across the superblock's four slabs, which is what
//! bounds a wave at 64 rows by 32 tokens. The weights are staged a 64-value slab (one 32-byte chunk of every row's
//! codes) at a time through the group segment in fragment order, two buffers, one barrier a slab: thread `t` the row
//! `t % 128` and the chunk's half `t / 128`, whose sixteen bytes are values `16h..16h + 16` (their low nibbles) and
//! `32 + 16h..` (their high nibbles), so its two matrix steps' fragments are two masks and a shift; the codes `0..15`
//! enter the matrix unit as they are. The rows' `(ws, wm)` are written beside the slabs once a superblock, two buffers.

use super::sampling::divide_f32;
use crate::asm::{LoadQueue, Source};
use crate::kernels::q4_0_w4a8::{GROUP_SHIFT_ARGUMENT, TOKEN_SCALES_ARGUMENT, mirror};

/// Rows one workgroup answers.
pub const GROUP_ROWS: usize = 128;
/// Bytes of one `Q4_K` superblock: `d`, `dmin`, twelve scale bytes, 128 bytes of codes.
const STEP_BYTES: usize = super::embed_q4::Q4_STEP_BYTES;
/// Where a superblock's codes begin.
const CODES_AT: usize = 16;
/// Bytes of one slab's weight fragments in the group segment: four matrix steps, eight row tiles.
const SLAB_BYTES: usize = 4 * 8 * 256;
/// Where the rows' `(ws, wm)` pairs sit, two superblock buffers of 128 rows.
const PAIRS_AT: usize = 2 * SLAB_BYTES;
/// Bytes of one buffer of pairs.
const PAIRS_BYTES: usize = GROUP_ROWS * 8;
/// The group segment the product declares.
pub const SEGMENT_BYTES: usize = PAIRS_AT + 2 * PAIRS_BYTES;
const _: () = assert!(SEGMENT_BYTES == 18_432);
/// Bytes of one sixteen-token by sixteen-value tile of the eight-bit activations.
const TILE_BYTES: usize = 256;
/// The bits of `2^-24`, the least scale a token takes.
const SCALE_FLOOR_BITS: u32 = 0x3380_0000;
/// The bits of `1.5 · 2^23`, a superblock accumulator's start.
const MAGIC: u32 = 0x4b40_0000;
/// Where the host writes the token tiles of the pass (a count, not a power of two).
pub const TOKEN_TILES_ARGUMENT: usize = 0x20;
/// Where the direct product reads the pass's live tokens (its rows the engine reads): a lane whose token is past them
/// loads no activations (zero codes), so a decode step of a few rows reads a few rows' fragments; zero reads all.
pub const LIVE_TOKENS_ARGUMENT: usize = 0x24;
/// Where it writes the superblock code sums (`f32 [16-token group][superblock][16]`).
pub const SUMS_ARGUMENT: usize = 0x48;
/// The workgroups of a sixteen-token group the quantizer runs (its waves take the superblocks in turn).
/// Lanes of the quantizer's workgroup.
pub const QUANTIZE_THREADS: usize = 256;
/// The widest row the quantizer takes: one card's feed-forward (19,968) and every narrower input.
pub const QUANTIZE_WIDEST: usize = 20_480;

/// **A token tile of the product**: its tokens, the token tiles and row tiles of a wave, and the waves across the rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tile {
    /// Tokens a workgroup answers.
    pub tokens: usize,
    /// Token tiles of sixteen a wave.
    pub tm: usize,
    /// Row tiles of sixteen a wave.
    pub tn: usize,
    /// Waves across the 128 rows.
    pub row_waves: usize,
    /// **Whether a slab's loads are issued a superblock ahead**: its codes, its activation fragments and (the last
    /// slab's) the superblock's sums, one bundle a slab in four register sets, so the in-order load counter waits only
    /// for the oldest bundle; else a slab's activation fragments are issued and awaited in the slab and its codes one
    /// slab ahead. The narrow tiles (a decode step's) take it, the widest has no registers for it.
    pub ahead: bool,
}

impl Tile {
    const fn token_waves(self) -> usize {
        8 / self.row_waves
    }
}

/// The three staged tiles, the narrowest first (sixteen tokens run [`write_direct`]).
pub const TILES: [Tile; 3] = [
    Tile {
        tokens: 32,
        tm: 1,
        tn: 2,
        row_waves: 4,
        ahead: true,
    },
    Tile {
        tokens: 64,
        tm: 1,
        tn: 4,
        row_waves: 2,
        ahead: true,
    },
    Tile {
        tokens: 128,
        tm: 2,
        tn: 4,
        row_waves: 2,
        ahead: false,
    },
];
const _: () = {
    let mut n = 0;
    while n < TILES.len() {
        let t = TILES[n];
        assert!(t.row_waves * t.tn * 16 == GROUP_ROWS);
        assert!(t.token_waves() * t.tm * 16 == t.tokens);
        n += 1;
    }
};

/// The programs, by kernel-forge name, file and emitter stem: the quantizer, then a product a tile.
pub const PRODUCTS: [(&str, Option<usize>, &str, &str); 9] = [
    (
        "q4k-int8-quantize",
        None,
        "q4k_int8_quantize_gfx1201_v1.s",
        "q4k_int8_quantize",
    ),
    (
        "q4k-int8-t32",
        Some(0),
        "q4k_int8_t32_gfx1201_v1.s",
        "q4k_int8_t32",
    ),
    (
        "q4k-int8-t64",
        Some(1),
        "q4k_int8_t64_gfx1201_v1.s",
        "q4k_int8_t64",
    ),
    (
        "q4k-int8-t128",
        Some(2),
        "q4k_int8_t128_gfx1201_v1.s",
        "q4k_int8_t128",
    ),
    (
        "q4k-int8-compact",
        None,
        "q4k_int8_compact_gfx1201_v1.s",
        "q4k_int8_compact",
    ),
    (
        "q4k-int8-c32",
        Some(0),
        "q4k_int8_c32_gfx1201_v1.s",
        "q4k_int8_c32",
    ),
    (
        "q4k-int8-c64",
        Some(1),
        "q4k_int8_c64_gfx1201_v1.s",
        "q4k_int8_c64",
    ),
    (
        "q4k-int8-c128",
        Some(2),
        "q4k_int8_c128_gfx1201_v1.s",
        "q4k_int8_c128",
    ),
    (
        DIRECT_NAME,
        None,
        "q4k_int8_d16_gfx1201_v1.s",
        "q4k_int8_d16",
    ),
];

/// The kernel-forge name of the direct product ([`write_direct`]).
pub const DIRECT_NAME: &str = "q4k-int8-d16";
/// Rows one wave of the direct product answers, and the waves of its workgroup.
pub const DIRECT_ROWS: usize = 16;
pub const DIRECT_WAVES: usize = 2;
/// The direct product's register sets: a superblock's loads are issued this many less one superblocks ahead.
pub const DIRECT_DEPTH: usize = 3;

/// The source of a program of [`PRODUCTS`] by its kernel-forge name.
#[must_use]
pub fn source(kernel: &str) -> Option<(String, &'static str)> {
    if kernel == "q4k-int8-repack" {
        return Some((repack(), "q4k_int8_repack_gfx1201_v1.s"));
    }
    PRODUCTS
        .iter()
        .find(|(name, ..)| *name == kernel)
        .map(|(name, tile, file, _)| {
            let compact = name.starts_with("q4k-int8-c");
            let text = match tile {
                Some(n) => write(TILES[*n], file, compact),
                None if compact || *name == DIRECT_NAME => write_direct(file, compact),
                None => write_quantize(),
            };
            (text, *file)
        })
}

/// **The quantizer**: a token's binary32 row (`tenta_quant::token_int8::quantize_token_int8`'s input, as the producer
/// of a product's input wrote it) to its scale, its codes in the eight-bit tile's fragment order (a lane's eight in
/// contraction order) and each superblock's code sum. One workgroup a token, [`QUANTIZE_THREADS`] lanes: lane `q` of a
/// pass (`q = 256·pass + lane`) holds values `8q .. 8q + 7`, so wave `w` of pass `p` holds superblock `8p + w` whole and
/// its code sum is the wave's. The row's largest magnitude by `v_maximum_f32` (a NaN anywhere a NaN; the order moves no
/// bit), `s = f32(f16(max(m / 127, 2^-24)))`, each code `clamp(rne(x / s), ±127)` with both quotients IEEE binary32's
/// (a NaN quotient codes 0). Arguments: the code tile `0x00`, the rows `0x08` (`f32`), the token scales `0x10`, the sums
/// `0x18`, the row's values `W` `0x20` (a multiple of 256, at most [`QUANTIZE_WIDEST`]), the rows' stride in values
/// `0x24` (zero: `W`). Grid: the tokens.
#[allow(clippy::too_many_lines)]
pub fn write_quantize() -> String {
    const PASSES: usize = QUANTIZE_WIDEST / (8 * QUANTIZE_THREADS);
    let value = |pass: usize, e: usize| u32::try_from(24 + 8 * pass + e).expect("a register");
    let temps = [12, 13, 14, 15, 16];
    let mut out = Source::new(
        "q4k_int8_quantize_gfx1201_v1.s",
        "gfx1201 per-token INT8 quantization of binary32 rows as Muse Glimmer 1.5's release trains it (ADR-0050 amendment of 2026-12-19, tenta_quant::token_int8): one workgroup a token, the row's scale f32(f16(max(max|x| / 127, 2^-24))) (a NaN anywhere a NaN scale, an infinity an infinite one), its codes clamp(rne(x / s), -127, 127) with both quotients IEEE binary32's (a NaN quotient coding 0) in the eight-bit tile's fragment order, and each 256-value superblock's code sum beside them.",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("s[4:5] the codes, s[6:7] the rows, s[8:9] the scales, s[10:11] the sums, s12 W, s13 the stride");
    out.line("s_cmp_eq_u32 s13, 0");
    out.line("s_cselect_b32 s13, s12, s13");
    out.comment(
        "s20 the token, s21 its group, s22 its place in the group; s23 the superblocks a row",
    );
    out.line("s_mov_b32 s20, ttmp9");
    out.line("s_lshr_b32 s21, s20, 4");
    out.line("s_and_b32 s22, s20, 15");
    out.line("s_lshr_b32 s23, s12, 8");
    out.comment("v1 the lane in its wave, s24 the wave; s25 the lanes a row's values take (W / 8)");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_readfirstlane_b32 s24, v2");
    out.line("s_lshr_b32 s25, s12, 3");
    out.comment("v3 the lane's first value's byte in the row: (t * stride + 8 * lane) * 4");
    out.line("s_mul_i32 s26, s20, s13");
    out.line("s_lshl_b32 s26, s26, 2");
    out.line("v_lshlrev_b32 v3, 5, v0");
    out.line("v_add_u32 v3, s26, v3");
    out.comment("every pass's values loaded before one wait; v5 the lane's largest magnitude");
    out.line("v_mov_b32 v5, 0");
    for pass in 0..PASSES {
        out.line(&format!("s_cmp_le_u32 s25, {}", pass * QUANTIZE_THREADS));
        out.line(&format!("s_cbranch_scc1 .Lloaded{pass}"));
        out.line(&format!("v_add_u32 v4, {}, v0", pass * QUANTIZE_THREADS));
        out.line("v_cmp_gt_u32_e32 vcc_lo, s25, v4");
        out.line("s_and_saveexec_b32 s27, vcc_lo");
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v3, s[6:7] offset:{}",
            value(pass, 0),
            value(pass, 3),
            32 * QUANTIZE_THREADS * pass
        ));
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v3, s[6:7] offset:{}",
            value(pass, 4),
            value(pass, 7),
            32 * QUANTIZE_THREADS * pass + 16
        ));
        out.line("s_mov_b32 exec_lo, s27");
        out.label(&format!(".Lloaded{pass}"));
    }
    out.line("s_waitcnt vmcnt(0)");
    for pass in 0..PASSES {
        out.line(&format!("s_cmp_le_u32 s25, {}", pass * QUANTIZE_THREADS));
        out.line(&format!("s_cbranch_scc1 .Lmeasured{pass}"));
        out.line(&format!("v_add_u32 v4, {}, v0", pass * QUANTIZE_THREADS));
        out.line("v_cmp_gt_u32_e32 vcc_lo, s25, v4");
        out.line("s_and_saveexec_b32 s27, vcc_lo");
        for e in 0..8 {
            out.line(&format!("v_maximum_f32 v5, |v{}|, v5", value(pass, e)));
        }
        out.line("s_mov_b32 exec_lo, s27");
        out.label(&format!(".Lmeasured{pass}"));
    }
    out.comment("the wave's largest by the xor butterfly, each wave's into the group segment, then the eight");
    for mask in [1, 2, 4, 8, 16] {
        out.line(&format!(
            "ds_swizzle_b32 v6, v5 offset:swizzle(SWAP,{mask})"
        ));
        out.line("s_wait_dscnt 0x0");
        out.line("v_maximum_f32 v5, v6, v5");
    }
    out.line("v_lshlrev_b32 v6, 2, v2");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v1");
    out.line("s_and_saveexec_b32 s27, vcc_lo");
    out.line("ds_store_b32 v6, v5");
    out.line("s_mov_b32 exec_lo, s27");
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line("v_mov_b32 v6, 0");
    for wave in 0..QUANTIZE_THREADS / 32 {
        out.line(&format!(
            "ds_load_b32 v{}, v6 offset:{}",
            7 + wave,
            4 * wave
        ));
    }
    out.line("s_wait_dscnt 0x0");
    out.line("v_mov_b32 v5, 0");
    for wave in 0..QUANTIZE_THREADS / 32 {
        out.line(&format!("v_maximum_f32 v5, v{}, v5", 7 + wave));
    }
    out.comment("s = f32(f16(max(m / 127, 2^-24))), the maximum keeping a NaN (an infinite m an infinite s); the codes' divisor v11 is s itself");
    out.line(&format!("v_mov_b32 v6, {:#010x}", 127.0f32.to_bits()));
    divide_f32(&mut out, 10, 5, 6, temps);
    out.line(&format!("v_maximum_f32 v10, {SCALE_FLOOR_BITS:#010x}, v10"));
    out.line("v_cvt_f16_f32 v10, v10");
    out.line("v_cvt_f32_f16 v10, v10");
    out.line("v_mov_b32 v11, v10");
    out.comment("lane zero stores the token's scale");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v0");
    out.line("s_and_saveexec_b32 s27, vcc_lo");
    out.line("s_lshl_b32 s26, s20, 2");
    out.line("v_mov_b32 v6, s26");
    out.line("global_store_dword v6, v10, s[8:9]");
    out.line("s_mov_b32 exec_lo, s27");
    out.line("s_mov_b32 s28, 0x01010101");
    out.line("s_movk_i32 s30, 0xff81");
    out.line("s_sext_i32_i16 s30, s30");
    out.line("s_movk_i32 s31, 0x7f");
    out.comment("v7 the lane's code place within its superblock's sixteen tiles: tile (lane >> 1), half (lane & 1), token");
    out.line("v_lshrrev_b32 v7, 1, v1");
    out.line("v_lshlrev_b32 v7, 8, v7");
    out.line("v_and_b32 v8, 1, v1");
    out.line("v_lshl_add_u32 v7, v8, 7, v7");
    out.line("s_lshl_b32 s26, s22, 3");
    out.line("v_add_u32 v7, s26, v7");
    for pass in 0..PASSES {
        out.line(&format!("s_cmp_le_u32 s25, {}", pass * QUANTIZE_THREADS));
        out.line("s_cbranch_scc1 .Ldone");
        out.comment(&format!(
            "pass {pass}: superblock 8 * {pass} + wave, wholly inside the row or wholly past it"
        ));
        out.line(&format!("s_add_u32 s29, s24, {}", 8 * pass));
        out.line("s_cmp_ge_u32 s29, s23");
        out.line(&format!("s_cbranch_scc1 .Lcoded{pass}"));
        for e in 0..8 {
            let v = value(pass, e);
            divide_f32(&mut out, v, v, 11, temps);
            out.line(&format!("v_rndne_f32 v{v}, v{v}"));
            out.line(&format!("v_cvt_i32_f32 v{v}, v{v}"));
            out.line(&format!("v_med3_i32 v{v}, v{v}, s30, s31"));
        }
        out.comment("bytes in contraction order 0 .. 7");
        let (a, b) = (value(pass, 0), value(pass, 4));
        out.line(&format!("v_cvt_pk_i16_i32 v17, v{}, v{}", a, a + 1));
        out.line(&format!("v_cvt_pk_i16_i32 v18, v{}, v{}", a + 2, a + 3));
        out.line("v_perm_b32 v20, v18, v17, 0x06040200");
        out.line(&format!("v_cvt_pk_i16_i32 v17, v{}, v{}", b, b + 1));
        out.line(&format!("v_cvt_pk_i16_i32 v18, v{}, v{}", b + 2, b + 3));
        out.line("v_perm_b32 v21, v18, v17, 0x06040200");
        out.line("v_mov_b32 v22, 0");
        out.line("v_dot4_i32_iu8 v22, v20, s28, v22 neg_lo:[1,1,0]");
        out.line("v_dot4_i32_iu8 v22, v21, s28, v22 neg_lo:[1,1,0]");
        out.comment("the superblock's tiles: (g * superblocks + b) * 16, 256 bytes a tile");
        out.line("s_mul_i32 s26, s21, s23");
        out.line("s_add_u32 s26, s26, s29");
        out.line("s_lshl_b32 s27, s26, 12");
        out.line("v_add_u32 v6, s27, v7");
        out.line("global_store_dwordx2 v6, v[20:21], s[4:5]");
        out.comment("the superblock's code sum: the wave's, stored by its lane zero as an f32");
        for mask in [1, 2, 4, 8, 16] {
            out.line(&format!(
                "ds_swizzle_b32 v23, v22 offset:swizzle(SWAP,{mask})"
            ));
            out.line("s_wait_dscnt 0x0");
            out.line("v_add_nc_u32 v22, v23, v22");
        }
        out.line("v_cvt_f32_i32 v22, v22");
        out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v1");
        out.line("s_and_saveexec_b32 s27, vcc_lo");
        out.line("s_lshl_b32 s26, s26, 4");
        out.line("s_add_u32 s26, s26, s22");
        out.line("s_lshl_b32 s26, s26, 2");
        out.line("v_mov_b32 v6, s26");
        out.line("global_store_dword v6, v22, s[10:11]");
        out.line("s_mov_b32 exec_lo, s27");
        out.label(&format!(".Lcoded{pass}"));
    }
    out.label(".Ldone");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// **The product at `tile`.** Arguments: `0x00` the output (`f32 [token][row]`), `0x08` the plane (`Q4_K`, 144 bytes a
/// superblock, row major or in groups of `1 << shift` rows), `0x10` the eight-bit tile ([`write_quantize`]'s), `0x18`
/// the superblocks a row holds, `0x1c` the output's row stride, `0x20` the pass's token tiles, `0x28` the plane's
/// row-group shift, `0x30` the token scales, `0x48` the superblock sums, `0x6c`/`0x70` the pair's mirror. Grid:
/// `rows / 128` times the token tiles.
#[allow(clippy::too_many_lines)]
pub fn write(tile: Tile, file: &str, compact: bool) -> String {
    let (tm, tn, rw) = (tile.tm, tile.tn, tile.row_waves);
    let n_acc = 8 * tm * tn;
    let acc = |i: usize, j: usize| 8 + 8 * (i * tn + j);
    let temp = |i: usize, j: usize| 8 + n_acc + 8 * (i * tn + j);
    let mut next = 8 + 2 * n_acc;
    let mut take = |count: usize| {
        let first = next;
        next += count;
        first
    };
    let sets = if tile.ahead { 4 } else { 1 };
    let afrag_at = take(8 * tm * sets);
    let afrag = |set: usize, k: usize, i: usize| afrag_at + 2 * ((set * 4 + k) * tm + i);
    let bfrag_at = take(8 * tn);
    let bfrag = |k: usize, j: usize| bfrag_at + 2 * (k * tn + j);
    let pairs_at = take(2 * tn);
    let pair = |j: usize| pairs_at + 2 * j;
    let sums_at = take(8 * tm);
    let sums = |i: usize| sums_at + 8 * i;
    let magic = take(8);
    let staged_pair = take(2);
    let raw_at = take(4 * sets + 3);
    // a set's four code registers, then the superblock's header (`d`, `dmin`, the scale bytes)
    let code = |set: usize, n: usize| raw_at + 4 * set + n;
    let header = |n: usize| raw_at + 4 * sets + n;
    let piece_at = take(8);
    let piece = |n: usize| piece_at + n;
    let (t0, t1, t2) = (take(1), take(1), take(1));
    let (a_off, b_read, ce_read, w_off, q_off, store_at, ce_at) = (
        take(1),
        take(1),
        take(1),
        take(1),
        take(1),
        take(1),
        take(1),
    );
    let sum_off_at = take(tm);
    let sum_off = |i: usize| sum_off_at + i;
    assert!(next <= 256, "{file}: {next} vector registers");

    let mut out = Source::new(
        file,
        &format!(
            "gfx1201 Q4_K product of one-run superblocks by per-token INT8 activations on v_wmma_i32_16x16x16_iu8 (Muse Glimmer 1.5's INT4w / INT8a, ADR-0050 amendment of 2026-12-19): eight waves multiply 128 rows by {} tokens, {tm} token tiles by {tn} row tiles a wave; a superblock's sixteen matrix steps one exact integer from the bits of 1.5 * 2^23, then acc = fma(wm, A_b, fma(ws, S_b, acc)) dual-issued over the row's superblocks in order and the token's scale applied once at the end (tenta_quant::token_int8).",
            tile.tokens
        ),
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    if compact {
        out.line(&format!(
            "s_load_dwordx2 s[12:13], s[0:1], {TOKEN_TILES_ARGUMENT:#x}"
        ));
    } else {
        out.line(&format!(
            "s_load_dword s12, s[0:1], {TOKEN_TILES_ARGUMENT:#x}"
        ));
    }
    out.line(&format!(
        "s_load_dword s14, s[0:1], {GROUP_SHIFT_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dwordx2 s[16:17], s[0:1], {TOKEN_SCALES_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dwordx2 s[64:65], s[0:1], {SUMS_ARGUMENT:#x}"
    ));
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
    out.line("s_mov_b32 s15, ttmp9");
    out.comment("the row's superblocks: s55 the first, s56 past the last (one chain, no split)");
    out.line("s_mov_b32 s55, 0");
    out.line("s_mov_b32 s56, s10");
    out.comment(
        "the workgroup: row group s18 (first row s19) and token tile s20 (first token s21)",
    );
    out.divide("s15", "s12", 5, 6, 7);
    out.line("v_readfirstlane_b32 s18, v5");
    out.line("v_readfirstlane_b32 s20, v6");
    out.line(&format!("s_mul_i32 s19, s18, {GROUP_ROWS}"));
    out.line(&format!("s_mul_i32 s21, s20, {}", tile.tokens));
    if compact {
        out.comment(
            "Compact staged product: code and factor offsets share one grouped block index",
        );
        out.line("s_mul_i32 s22, s10, s11");
        out.line("s_lshl_b32 s22, s22, 7");
        out.line("s_lshl_b32 s23, 8, s14");
        out.line("s_lshl_b32 s24, 1, s14");
        out.line("s_add_i32 s24, s24, -1");
        out.line("s_lshr_b32 s29, s28, 2");
        out.line("v_and_b32 v5, 127, v0");
        out.line("v_add_u32 v6, s19, v5");
        out.line("v_lshrrev_b32 v7, s14, v6");
        out.line("v_mul_lo_u32 v7, s10, v7");
        out.line("v_and_b32 v6, s24, v6");
        out.line("v_lshlrev_b32 v7, s14, v7");
        out.line("v_add_u32 v7, v6, v7");
        out.line(&format!("v_lshl_add_u32 v{w_off}, v7, 3, s22"));
        out.line("s_lshl_b32 s25, s29, 6");
        out.line(&format!("v_lshl_add_u32 v{q_off}, v7, 7, s25"));
    } else {
        out.comment(
            "the plane's strides: a group of 1 << shift rows holds its superblocks together",
        );
        out.line(&format!("s_mul_i32 s22, s10, {STEP_BYTES}"));
        out.line("s_lshl_b32 s22, s22, s14");
        out.line(&format!("s_lshl_b32 s23, {STEP_BYTES}, s14"));
        out.line("s_lshl_b32 s24, 1, s14");
        out.line("s_add_i32 s24, s24, -1");
        out.comment(
            "the staging thread: row t % 128, the chunk's half t / 128 (wave-uniform: s29)",
        );
        out.line("s_lshr_b32 s29, s28, 2");
        out.line("v_and_b32 v5, 127, v0");
        out.line("v_add_u32 v6, s19, v5");
        out.line("v_lshrrev_b32 v7, s14, v6");
        out.line(&format!("v_mul_lo_u32 v{w_off}, s22, v7"));
        out.line("v_and_b32 v7, s24, v6");
        out.line(&format!("v_mul_u32_u24 v7, {STEP_BYTES}, v7"));
        out.line(&format!("v_add_u32 v{w_off}, v7, v{w_off}"));
        out.comment("the part's first superblock; the half's codes 16 bytes on");
        out.line("s_mul_i32 s25, s55, s23");
        out.line(&format!("v_add_u32 v{w_off}, s25, v{w_off}"));
        out.line("s_lshl_b32 s25, s29, 4");
        out.line(&format!("s_add_u32 s25, s25, {CODES_AT}"));
        out.line(&format!("v_add_u32 v{q_off}, s25, v{w_off}"));
    }
    let mut queue = LoadQueue::default();
    if !tile.ahead {
        if compact {
            out.line(&format!(
                "global_load_dwordx2 v[{}:{}], v{w_off}, s[6:7]",
                header(0),
                header(1)
            ));
        } else {
            out.line(&format!(
                "global_load_dwordx3 v[{}:{}], v{w_off}, s[6:7]",
                header(0),
                header(2)
            ));
        }
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{q_off}, s[6:7]",
            code(0, 0),
            code(0, 3)
        ));
        queue.issue("raw0", 2);
    }
    if compact {
        out.comment("its fragment stores: row tile r / 16 at lane r % 16, matrix steps 0 and 1 at lane half h (2 and 3 for high nibbles)");
    } else {
        out.comment("its fragment stores: row tile r / 16 at lane r % 16, matrix step h (and 2 + h for the high nibbles)");
    }
    out.line("v_lshrrev_b32 v7, 4, v5");
    out.line("v_lshlrev_b32 v7, 8, v7");
    out.line("v_and_b32 v8, 15, v5");
    out.line(&format!("v_lshl_add_u32 v{store_at}, v8, 3, v7"));
    if compact {
        out.line("s_lshl_b32 s25, s29, 7");
    } else {
        out.line("s_lshl_b32 s25, s29, 11");
    }
    out.line(&format!("v_add_u32 v{store_at}, s25, v{store_at}"));
    out.comment("and its row's pair: PAIRS_AT + row * 8");
    out.line(&format!("v_lshl_add_u32 v{ce_at}, v5, 3, {PAIRS_AT}"));
    out.comment(&format!(
        "wave w: s30 = w % {rw} its rows' tiles, s31 = w / {rw} its tokens' tiles"
    ));
    out.line(&format!("s_and_b32 s30, s28, {}", rw - 1));
    out.line(&format!("s_lshr_b32 s31, s28, {}", rw.ilog2()));
    out.comment("the fragment reads: row tile tn * s30 + j at the lane, and its pairs at row 16 (tn * s30) + lane % 16");
    out.line(&format!("s_mul_i32 s25, s30, {}", 256 * tn));
    out.line(&format!("v_lshl_add_u32 v{b_read}, v1, 3, s25"));
    out.line(&format!("s_mul_i32 s25, s30, {}", 16 * tn));
    out.line("v_add_u32 v8, s25, v3");
    out.line(&format!("v_lshl_add_u32 v{ce_read}, v8, 3, {PAIRS_AT}"));
    out.comment("the wave's sixteen-token groups: g_i = s21 / 16 + s31 * tm + i; their tiles' bases, superblocks * 16 tiles a group");
    out.line(&format!(
        "s_lshl_b32 s25, s10, {}",
        (16 * TILE_BYTES).ilog2()
    ));
    out.line("s_lshr_b32 s26, s21, 4");
    out.line(&format!("s_mul_i32 s27, s31, {tm}"));
    out.line("s_add_u32 s26, s26, s27");
    out.line("s_mul_i32 s27, s26, s25");
    out.line("s_add_u32 s40, s8, s27");
    out.line("s_addc_u32 s41, s9, 0");
    for i in 1..tm {
        out.line(&format!("s_add_u32 s{}, s{}, s25", 40 + 2 * i, 38 + 2 * i));
        out.line(&format!("s_addc_u32 s{}, s{}, 0", 41 + 2 * i, 39 + 2 * i));
    }
    out.line(&format!("v_lshlrev_b32 v{a_off}, 3, v1"));
    out.line(&format!(
        "s_lshl_b32 s25, s55, {}",
        (16 * TILE_BYTES).ilog2()
    ));
    out.line(&format!("v_add_u32 v{a_off}, s25, v{a_off}"));
    out.comment("the sums: ((g_i * superblocks + b) * 16 + 8 (lane / 16)) * 4, from the part's first superblock");
    out.line("s_mul_i32 s27, s26, s10");
    out.line("s_add_u32 s27, s27, s55");
    out.line("s_lshl_b32 s27, s27, 6");
    out.line(&format!("v_lshl_add_u32 v{}, v4, 5, s27", sum_off(0)));
    for i in 1..tm {
        out.line("s_lshl_b32 s25, s10, 6");
        out.line(&format!(
            "v_add_u32 v{}, s25, v{}",
            sum_off(i),
            sum_off(i - 1)
        ));
    }
    out.comment("the walk over the part's superblocks");
    out.line("s_mov_b32 s10, s56");
    out.line("s_add_i32 s39, s10, -1");
    out.line("s_mov_b32 s37, 0x0f0f0f0f");
    out.line(&format!("s_mov_b32 s38, {MAGIC:#010x}"));
    for e in 0..8 {
        out.line(&format!("v_mov_b32 v{}, s38", magic + e));
    }
    for i in 0..tm {
        for j in 0..tn {
            for e in 0..8 {
                out.line(&format!("v_mov_b32 v{}, 0", acc(i, j) + e));
            }
        }
    }
    out.line("s_mov_b32 s27, s55");
    // a slab's bundle for the superblock the pointers name (`ahead`): the header with the first slab, the slab's codes
    // and activation fragments, the superblock's sums with the last; the loads it issued
    let bundle = |out: &mut Source, q: usize| -> usize {
        let mut loads = 0;
        if q == 0 {
            if compact {
                out.line(&format!(
                    "global_load_dwordx2 v[{}:{}], v{w_off}, s[6:7]",
                    header(0),
                    header(1)
                ));
            } else {
                out.line(&format!(
                    "global_load_dwordx3 v[{}:{}], v{w_off}, s[6:7]",
                    header(0),
                    header(2)
                ));
            }
            loads += 1;
        }
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{q_off}, s[6:7] offset:{}",
            code(q, 0),
            code(q, 3),
            (if compact { 16 } else { 32 }) * q
        ));
        loads += 1;
        for k in 0..4 {
            for i in 0..tm {
                out.line(&format!(
                    "global_load_dwordx2 v[{}:{}], v{a_off}, s[{}:{}] offset:{}",
                    afrag(q, k, i),
                    afrag(q, k, i) + 1,
                    40 + 2 * i,
                    41 + 2 * i,
                    (4 * q + k) * TILE_BYTES
                ));
                loads += 1;
            }
        }
        if q == 3 {
            for i in 0..tm {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{}, s[64:65]",
                    sums(i),
                    sums(i) + 3,
                    sum_off(i)
                ));
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{}, s[64:65] offset:16",
                    sums(i) + 4,
                    sums(i) + 7,
                    sum_off(i)
                ));
                loads += 2;
            }
        }
        loads
    };
    if tile.ahead {
        out.comment("the part's first superblock's four bundles");
        for q in 0..4 {
            let loads = bundle(&mut out, q);
            queue.issue(&format!("raw{q}"), loads);
        }
    }
    out.label(".Lstep");
    out.comment("s57 the superblock's pair buffer: (s27 & 1) * PAIRS_BYTES");
    out.line("s_and_b32 s57, s27, 1");
    out.line(&format!("s_mul_i32 s57, s57, {PAIRS_BYTES}"));
    for q in 0..4 {
        let buffer = (q % 2) * SLAB_BYTES;
        // the registers this slab reads: its bundle's set, or the one set
        let set = if tile.ahead { q } else { 0 };
        if !tile.ahead {
            out.comment(&format!("slab {q}: the wave's activation fragments"));
            for k in 0..4 {
                for i in 0..tm {
                    out.line(&format!(
                        "global_load_dwordx2 v[{}:{}], v{a_off}, s[{}:{}] offset:{}",
                        afrag(0, k, i),
                        afrag(0, k, i) + 1,
                        40 + 2 * i,
                        41 + 2 * i,
                        k * TILE_BYTES
                    ));
                }
            }
            queue.issue("a", 4 * tm);
            out.line(&format!("v_add_u32 v{a_off}, {}, v{a_off}", 4 * TILE_BYTES));
            if q == 0 {
                out.comment("the superblock's code sums of the wave's tokens");
                for i in 0..tm {
                    out.line(&format!(
                        "global_load_dwordx4 v[{}:{}], v{}, s[64:65]",
                        sums(i),
                        sums(i) + 3,
                        sum_off(i)
                    ));
                    out.line(&format!(
                        "global_load_dwordx4 v[{}:{}], v{}, s[64:65] offset:16",
                        sums(i) + 4,
                        sums(i) + 7,
                        sum_off(i)
                    ));
                    out.line(&format!("v_add_u32 v{0}, 64, v{0}", sum_off(i)));
                }
                queue.issue("sums", 2 * tm);
            }
        } else {
            out.comment(&format!("slab {q}: its bundle, issued a superblock ago"));
        }
        queue.wait(&mut out, &format!("raw{}", if tile.ahead { q } else { 0 }));
        if q == 0 {
            if compact {
                out.line(&format!("v_mov_b32 v{staged_pair}, v{}", header(0)));
                out.line(&format!("v_mov_b32 v{}, v{}", staged_pair + 1, header(1)));
            } else {
                out.comment("the row's ws = f32(d) * sc and wm = -(f32(dmin) * m) (sub-block 0's: the block is one run)");
                out.line(&format!("v_cvt_f32_f16 v{t0}, v{}", header(0)));
                out.line(&format!("v_and_b32 v{t1}, 63, v{}", header(1)));
                out.line(&format!("v_cvt_f32_u32 v{t1}, v{t1}"));
                out.line(&format!("v_mul_f32 v{staged_pair}, v{t0}, v{t1}"));
                out.line(&format!("v_lshrrev_b32 v{t0}, 16, v{}", header(0)));
                out.line(&format!("v_cvt_f32_f16 v{t0}, v{t0}"));
                out.line(&format!("v_and_b32 v{t1}, 63, v{}", header(2)));
                out.line(&format!("v_cvt_f32_u32 v{t1}, v{t1}"));
                out.line(&format!("v_mul_f32 v{}, -v{t0}, v{t1}", staged_pair + 1));
            }
            out.line("s_cmp_eq_u32 s29, 0");
            out.line(&format!("s_cbranch_scc0 .Lpaired{q}"));
            out.line(&format!("v_add_u32 v{t2}, s57, v{ce_at}"));
            out.line(&format!(
                "ds_store_b64 v{t2}, v[{staged_pair}:{}]",
                staged_pair + 1
            ));
            out.label(&format!(".Lpaired{q}"));
        }
        if compact {
            out.comment("the half's codes: low nibbles steps 0 and 1, high nibbles steps 2 and 3");
        } else {
            out.comment("the half's codes: low nibbles matrix step h, high nibbles step 2 + h");
        }
        for n in 0..4 {
            out.line(&format!("v_and_b32 v{}, s37, v{}", piece(n), code(set, n)));
            out.line(&format!(
                "v_lshrrev_b32 v{}, 4, v{}",
                piece(4 + n),
                code(set, n)
            ));
            out.line(&format!("v_and_b32 v{0}, s37, v{0}", piece(4 + n)));
        }
        if !tile.ahead {
            out.comment("the next slab's codes: this superblock's next chunk, or the next superblock's first (the last's again)");
            if q == 3 {
                out.line("s_cmp_lt_u32 s27, s39");
                out.line("s_cselect_b32 s25, s23, 0");
                out.line(&format!("v_add_u32 v{w_off}, s25, v{w_off}"));
                if compact {
                    out.line("s_lshl_b32 s25, s25, 4");
                }
                out.line(&format!("v_add_u32 v{q_off}, s25, v{q_off}"));
                if compact {
                    out.line(&format!(
                        "global_load_dwordx2 v[{}:{}], v{w_off}, s[6:7]",
                        header(0),
                        header(1)
                    ));
                } else {
                    out.line(&format!(
                        "global_load_dwordx3 v[{}:{}], v{w_off}, s[6:7]",
                        header(0),
                        header(2)
                    ));
                }
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{q_off}, s[6:7]",
                    code(0, 0),
                    code(0, 3)
                ));
                queue.issue("next raw0", 2);
            } else {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{q_off}, s[6:7] offset:{}",
                    code(0, 0),
                    code(0, 3),
                    (if compact { 16 } else { 32 }) * (q + 1)
                ));
                queue.issue("next raw0", 1);
            }
        }
        for (step, high) in [(0, false), (2, true)] {
            for lane_half in 0..2 {
                let first = piece(if high { 4 } else { 0 } + 2 * lane_half);
                out.line(&format!(
                    "ds_store_b64 v{store_at}, v[{first}:{}] offset:{}",
                    first + 1,
                    buffer + step * 8 * 256 + lane_half * if compact { 2048 } else { 128 }
                ));
            }
        }
        out.line("s_wait_dscnt 0x0");
        out.line("s_barrier_signal -1");
        out.line("s_barrier_wait -1");
        if !tile.ahead {
            queue.wait(&mut out, "a");
        }
        for k in 0..4 {
            for j in 0..tn {
                out.line(&format!(
                    "ds_load_b64 v[{}:{}], v{b_read} offset:{}",
                    bfrag(k, j),
                    bfrag(k, j) + 1,
                    buffer + k * 8 * 256 + j * 256
                ));
            }
        }
        out.line("s_wait_dscnt 0x0");
        for k in 0..4 {
            for j in 0..tn {
                for i in 0..tm {
                    let start = if q == 0 && k == 0 {
                        format!("v[{magic}:{}]", magic + 7)
                    } else {
                        format!("v[{}:{}]", temp(i, j), temp(i, j) + 7)
                    };
                    out.line(&format!(
                        "v_wmma_i32_16x16x16_iu8 v[{}:{}], v[{}:{}], v[{}:{}], {start} neg_lo:[1,1,0]",
                        temp(i, j),
                        temp(i, j) + 7,
                        afrag(set, k, i),
                        afrag(set, k, i) + 1,
                        bfrag(k, j),
                        bfrag(k, j) + 1
                    ));
                }
            }
        }
        if q == 3 {
            out.comment("the superblock's end: its rows' pairs, its tokens' sums, two fused multiply-adds a value");
            out.line(&format!("v_add_u32 v{t2}, s57, v{ce_read}"));
            for j in 0..tn {
                out.line(&format!(
                    "ds_load_b64 v[{}:{}], v{t2} offset:{}",
                    pair(j),
                    pair(j) + 1,
                    j * 16 * 8
                ));
            }
            if !tile.ahead {
                queue.wait(&mut out, "sums");
            }
            out.line("s_wait_dscnt 0x0");
            for j in 0..tn {
                for i in 0..tm {
                    let t = temp(i, j);
                    for e in (0..8).step_by(2) {
                        out.line(&format!(
                            "v_dual_sub_f32 v{}, v{}, v{magic} :: v_dual_sub_f32 v{}, v{}, v{magic}",
                            t + e,
                            t + e,
                            t + e + 1,
                            t + e + 1
                        ));
                    }
                    for e in (0..8).step_by(2) {
                        out.line(&format!(
                            "v_dual_fmac_f32 v{}, v{}, v{} :: v_dual_fmac_f32 v{}, v{}, v{}",
                            acc(i, j) + e,
                            t + e,
                            pair(j),
                            acc(i, j) + e + 1,
                            t + e + 1,
                            pair(j)
                        ));
                    }
                    for e in (0..8).step_by(2) {
                        out.line(&format!(
                            "v_dual_fmac_f32 v{}, v{}, v{} :: v_dual_fmac_f32 v{}, v{}, v{}",
                            acc(i, j) + e,
                            sums(i) + e,
                            pair(j) + 1,
                            acc(i, j) + e + 1,
                            sums(i) + e + 1,
                            pair(j) + 1
                        ));
                    }
                }
            }
        }
        if tile.ahead {
            if q == 0 {
                out.comment("the pointers on to the next superblock (the last's again)");
                out.line("s_cmp_lt_u32 s27, s39");
                out.line("s_cselect_b32 s25, s23, 0");
                out.line(&format!("s_cselect_b32 s32, {}, 0", 16 * TILE_BYTES));
                out.line("s_cselect_b32 s33, 64, 0");
                out.line(&format!("v_add_u32 v{w_off}, s25, v{w_off}"));
                if compact {
                    out.line("s_lshl_b32 s25, s25, 4");
                }
                out.line(&format!("v_add_u32 v{q_off}, s25, v{q_off}"));
                out.line(&format!("v_add_u32 v{a_off}, s32, v{a_off}"));
                for i in 0..tm {
                    out.line(&format!("v_add_u32 v{0}, s33, v{0}", sum_off(i)));
                }
            }
            out.comment(&format!("the next superblock's bundle {q}"));
            let loads = bundle(&mut out, q);
            queue.issue(&format!("next raw{q}"), loads);
        }
        out.line("s_wait_dscnt 0x0");
        queue.next_step();
    }
    out.line("s_add_u32 s27, s27, 1");
    out.line("s_cmp_lt_u32 s27, s10");
    out.line("s_cbranch_scc1 .Lstep");

    out.comment(
        "each value times its token's scale: a lane's eight values are tokens 8 * (lane / 16) + e",
    );
    out.line(&format!("s_mul_i32 s25, s31, {}", 16 * tm));
    out.line("s_add_u32 s25, s25, s21");
    out.line("v_lshlrev_b32 v5, 3, v4");
    out.line("v_add_u32 v5, s25, v5");
    out.line("v_lshlrev_b32 v6, 2, v5");
    // the products' registers, which no load writes: the superblock issued ahead of the last may still be landing in
    // the fragments' (loads may land out of order)
    let scale_at = temp(0, 0);
    for i in 0..tm {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v6, s[16:17] offset:{}",
            scale_at + 8 * i,
            scale_at + 8 * i + 3,
            64 * i
        ));
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v6, s[16:17] offset:{}",
            scale_at + 8 * i + 4,
            scale_at + 8 * i + 7,
            64 * i + 16
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    for i in 0..tm {
        for j in 0..tn {
            for e in 0..8 {
                let target = acc(i, j) + e;
                out.line(&format!(
                    "v_mul_f32 v{target}, v{}, v{target}",
                    scale_at + 8 * i + e
                ));
            }
        }
    }
    out.comment("the result, token major: a lane's row 16 (tn * s30 + j) + lane % 16, its tokens");
    out.line(&format!("s_mul_i32 s26, s30, {}", 16 * tn));
    out.line("s_add_u32 s26, s26, s19");
    out.line("v_add_u32 v7, s26, v3");
    if compact {
        out.line("s_mov_b32 s35, exec_lo");
        out.line("s_cmp_eq_u32 s13, 0");
        out.line("s_cselect_b32 s13, -1, s13");
    }
    for i in 0..tm {
        for e in 0..8 {
            if compact {
                out.line("s_mov_b32 exec_lo, s35");
            }
            out.line(&format!("v_add_u32 v{t0}, {}, v5", 16 * i + e));
            if compact {
                out.line(&format!("v_cmp_gt_u32 vcc_lo, s13, v{t0}"));
                out.line("s_and_b32 exec_lo, s35, vcc_lo");
            }
            out.line(&format!("v_mul_lo_u32 v{t0}, s11, v{t0}"));
            out.line(&format!("v_add_u32 v{t0}, v7, v{t0}"));
            out.line(&format!("v_lshlrev_b32 v{t0}, 2, v{t0}"));
            for j in 0..tn {
                out.line(&format!(
                    "global_store_dword v{t0}, v{}, s[4:5] offset:{}",
                    acc(i, j) + e,
                    64 * j
                ));
            }
        }
    }
    if compact {
        out.line("s_mov_b32 exec_lo, s35");
    }
    mirror(&mut out, tm, tn, &acc, (t0, t1, t2));
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// **The direct product**, sixteen tokens by sixteen rows a wave, [`DIRECT_WAVES`] waves a workgroup: each wave loads its
/// rows' codes straight into the matrix instruction's fragments, no group segment and no barrier. In a `Q4_K` chunk
/// of 64 values a matrix step's sixteen values are sixteen consecutive bytes' low nibbles (steps 0 and 1) or high
/// nibbles (steps 2 and 3), so the eight a lane holds (half `h` of the step, its row `lane % 16`) are eight consecutive
/// bytes' nibbles: one mask, or a shift and a mask, is the fragment. A superblock's loads (its header, its codes, its
/// sixteen activation fragments and its tokens' sums) are issued a superblock ahead into the other of two register
/// sets. The same definition as [`write`]'s tiles, so the same bits. Arguments as [`write`]'s; grid: `rows / 32` times
/// the sixteen-token tiles.
#[allow(clippy::too_many_lines)]
pub fn write_direct(file: &str, compact: bool) -> String {
    let mut next = 8;
    let mut take = |count: usize| {
        let first = next;
        next += count;
        first
    };
    let acc = take(8);
    let temp = take(8);
    let magic = take(8);
    // a set: the header (3), the codes (four chunks of two 8-byte pieces: 16), the activation fragments (16 steps of
    // 2: 32), the sums of the lane's eight tokens (8)
    const SET: usize = 3 + 16 + 32 + 8;
    let sets = take(DIRECT_DEPTH * SET);
    let header = |set: usize, n: usize| sets + SET * set + n;
    let code =
        |set: usize, chunk: usize, piece: usize| sets + SET * set + 3 + 4 * chunk + 2 * piece;
    let afrag = |set: usize, k: usize| sets + SET * set + 19 + 2 * k;
    let sums = |set: usize| sets + SET * set + 51;
    let frag_at = take(8);
    let frag = |k: usize| frag_at + 2 * (k % 4);
    let pair = take(2);
    let (w_off, q_off, a_off, sum_off) = (take(1), take(1), take(1), take(1));
    let (t0, t1, t2) = (take(1), take(1), take(1));
    assert!(next <= 256, "{file}: {next} vector registers");
    let loads = 1 + if compact { 4 } else { 8 } + 16 + 2;

    let mut out = Source::new(
        file,
        "gfx1201 Q4_K product of one-run superblocks by per-token INT8 activations on v_wmma_i32_16x16x16_iu8, a wave's sixteen rows by sixteen tokens loaded straight into the matrix fragments (Muse Glimmer 1.5's INT4w / INT8a, ADR-0050 amendment of 2026-12-19): a superblock's sixteen matrix steps one exact integer from the bits of 1.5 * 2^23, then acc = fma(wm, A_b, fma(ws, S_b, acc)) over the row's superblocks in order and the token's scale applied once at the end (tenta_quant::token_int8).",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    if compact {
        out.line(&format!(
            "s_load_dwordx2 s[12:13], s[0:1], {TOKEN_TILES_ARGUMENT:#x}"
        ));
    } else {
        out.line(&format!(
            "s_load_dword s12, s[0:1], {TOKEN_TILES_ARGUMENT:#x}"
        ));
    }
    out.line(&format!(
        "s_load_dword s13, s[0:1], {LIVE_TOKENS_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dword s14, s[0:1], {GROUP_SHIFT_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dwordx2 s[16:17], s[0:1], {TOKEN_SCALES_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dwordx2 s[64:65], s[0:1], {SUMS_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dwordx2 s[68:69], s[0:1], {:#x}",
        super::gemm_mxfp4::MIRROR_ARGUMENT
    ));
    out.line(&format!(
        "s_load_dword s70, s[0:1], {:#x}",
        super::gemm_mxfp4::MIRROR_ROWS_ARGUMENT
    ));
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("v1 the lane, v3 its row in the wave's sixteen, v4 its half; s28 the wave");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    out.line("v_readfirstlane_b32 s28, v2");
    out.comment("the workgroup: row group s18 and token tile s20 (first token s21); the wave's first row s19");
    out.line("s_mov_b32 s15, ttmp9");
    out.divide("s15", "s12", 5, 6, 7);
    out.line("v_readfirstlane_b32 s18, v5");
    out.line("v_readfirstlane_b32 s20, v6");
    out.line(&format!(
        "s_mul_i32 s19, s18, {}",
        DIRECT_ROWS * DIRECT_WAVES
    ));
    out.line(&format!("s_mul_i32 s25, s28, {DIRECT_ROWS}"));
    out.line("s_add_u32 s19, s19, s25");
    out.line("s_lshl_b32 s21, s20, 4");
    if compact {
        out.comment("Compact codes first, then exact factor pairs in the same grouped order");
        out.line("s_mul_i32 s22, s10, s11");
        out.line("s_lshl_b32 s22, s22, 7");
        out.line("s_lshl_b32 s23, 8, s14");
        out.line("s_lshl_b32 s24, 1, s14");
        out.line("s_add_i32 s24, s24, -1");
        out.line("v_add_u32 v6, s19, v3");
        out.line("v_lshrrev_b32 v7, s14, v6");
        out.line("v_mul_lo_u32 v7, s10, v7");
        out.line("v_and_b32 v6, s24, v6");
        out.line("v_lshlrev_b32 v7, s14, v7");
        out.line("v_add_u32 v7, v6, v7");
        out.line(&format!("v_lshl_add_u32 v{w_off}, v7, 3, s22"));
        out.line("v_lshlrev_b32 v7, 7, v7");
        out.line(&format!("v_lshl_add_u32 v{q_off}, v4, 6, v7"));
    } else {
        out.comment(
            "the plane's strides: a group of 1 << shift rows holds its superblocks together",
        );
        out.line(&format!("s_mul_i32 s22, s10, {STEP_BYTES}"));
        out.line("s_lshl_b32 s22, s22, s14");
        out.line(&format!("s_lshl_b32 s23, {STEP_BYTES}, s14"));
        out.line("s_lshl_b32 s24, 1, s14");
        out.line("s_add_i32 s24, s24, -1");
        out.comment(
        "the lane's row's first superblock (w_off) and its half's codes, 16 + 8h bytes on (q_off)",
    );
        out.line("v_add_u32 v6, s19, v3");
        out.line("v_lshrrev_b32 v7, s14, v6");
        out.line(&format!("v_mul_lo_u32 v{w_off}, s22, v7"));
        out.line("v_and_b32 v7, s24, v6");
        out.line(&format!("v_mul_u32_u24 v7, {STEP_BYTES}, v7"));
        out.line(&format!("v_add_u32 v{w_off}, v7, v{w_off}"));
        out.line("v_lshlrev_b32 v7, 3, v4");
        out.line(&format!("v_add3_u32 v{q_off}, v{w_off}, v7, {CODES_AT}"));
    }
    out.comment("the token group's fragments (s[40:41], superblocks * 16 tiles a group) at the lane's eight bytes");
    out.line(&format!(
        "s_lshl_b32 s25, s10, {}",
        (16 * TILE_BYTES).ilog2()
    ));
    out.line("s_mul_i32 s27, s20, s25");
    out.line("s_add_u32 s40, s8, s27");
    out.line("s_addc_u32 s41, s9, 0");
    out.line(&format!("v_lshlrev_b32 v{a_off}, 3, v1"));
    out.comment("the sums: ((g * superblocks + b) * 16 + 8h) * 4");
    out.line("s_mul_i32 s27, s20, s10");
    out.line("s_lshl_b32 s27, s27, 6");
    out.line(&format!("v_lshl_add_u32 v{sum_off}, v4, 5, s27"));
    out.line("s_mov_b32 s37, 0x0f0f0f0f");
    out.line(&format!("s_mov_b32 s38, {MAGIC:#010x}"));
    for e in 0..8 {
        out.line(&format!("v_mov_b32 v{}, s38", magic + e));
        out.line(&format!("v_mov_b32 v{}, 0", acc + e));
    }
    out.comment("s36 the lanes whose token is live (all where the live tokens are zero); the others' fragments stay zero");
    out.line("s_cmp_eq_u32 s13, 0");
    out.line("s_cselect_b32 s13, -1, s13");
    out.line("v_add_u32 v6, s21, v3");
    out.line("v_cmp_gt_u32 vcc_lo, s13, v6");
    out.line("s_mov_b32 s36, vcc_lo");
    for set in 0..2 {
        for k in 0..16 {
            out.line(&format!("v_mov_b32 v{}, 0", afrag(set, k)));
            out.line(&format!("v_mov_b32 v{}, 0", afrag(set, k) + 1));
        }
    }
    out.comment("s26 the superblock the next loads read, s39 the last");
    out.line("s_mov_b32 s26, 0");
    out.line("s_add_i32 s39, s10, -1");
    // a superblock's loads into `set`, then the pointers on to the next (the last's again)
    let issue = |out: &mut Source, set: usize| {
        if compact {
            out.line(&format!(
                "global_load_dwordx2 v[{}:{}], v{w_off}, s[6:7]",
                header(set, 0),
                header(set, 1)
            ));
            for chunk in 0..4 {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{q_off}, s[6:7] offset:{}",
                    code(set, chunk, 0),
                    code(set, chunk, 0) + 3,
                    16 * chunk
                ));
            }
        } else {
            out.line(&format!(
                "global_load_dwordx3 v[{}:{}], v{w_off}, s[6:7]",
                header(set, 0),
                header(set, 2)
            ));
            for chunk in 0..4 {
                for piece in 0..2 {
                    out.line(&format!(
                        "global_load_dwordx2 v[{}:{}], v{q_off}, s[6:7] offset:{}",
                        code(set, chunk, piece),
                        code(set, chunk, piece) + 1,
                        32 * chunk + 16 * piece
                    ));
                }
            }
        }
        out.line("s_mov_b32 s35, exec_lo");
        out.line("s_mov_b32 exec_lo, s36");
        for k in 0..16 {
            out.line(&format!(
                "global_load_dwordx2 v[{}:{}], v{a_off}, s[40:41] offset:{}",
                afrag(set, k),
                afrag(set, k) + 1,
                k * TILE_BYTES
            ));
        }
        out.line("s_mov_b32 exec_lo, s35");
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{sum_off}, s[64:65]",
            sums(set),
            sums(set) + 3
        ));
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{sum_off}, s[64:65] offset:16",
            sums(set) + 4,
            sums(set) + 7
        ));
        out.line("s_cmp_lt_u32 s26, s39");
        out.line("s_cselect_b32 s25, s23, 0");
        out.line(&format!("s_cselect_b32 s32, {}, 0", 16 * TILE_BYTES));
        out.line("s_cselect_b32 s33, 64, 0");
        out.line("s_cselect_b32 s34, 1, 0");
        out.line("s_add_u32 s26, s26, s34");
        out.line(&format!("v_add_u32 v{w_off}, s25, v{w_off}"));
        if compact {
            out.line("s_lshl_b32 s25, s25, 4");
        }
        out.line(&format!("v_add_u32 v{q_off}, s25, v{q_off}"));
        out.line(&format!("v_add_u32 v{a_off}, s32, v{a_off}"));
        out.line(&format!("v_add_u32 v{sum_off}, s33, v{sum_off}"));
    };
    // a superblock's sixteen matrix steps from `set` and its two fused multiply-adds
    let compute = |out: &mut Source, set: usize| {
        if compact {
            out.line(&format!("v_mov_b32 v{pair}, v{}", header(set, 0)));
            out.line(&format!("v_mov_b32 v{}, v{}", pair + 1, header(set, 1)));
        } else {
            out.comment("the row's ws = f32(d) * sc and wm = -(f32(dmin) * m) (sub-block 0's: the block is one run)");
            out.line(&format!("v_cvt_f32_f16 v{t0}, v{}", header(set, 0)));
            out.line(&format!("v_and_b32 v{t1}, 63, v{}", header(set, 1)));
            out.line(&format!("v_cvt_f32_u32 v{t1}, v{t1}"));
            out.line(&format!("v_mul_f32 v{pair}, v{t0}, v{t1}"));
            out.line(&format!("v_lshrrev_b32 v{t0}, 16, v{}", header(set, 0)));
            out.line(&format!("v_cvt_f32_f16 v{t0}, v{t0}"));
            out.line(&format!("v_and_b32 v{t1}, 63, v{}", header(set, 2)));
            out.line(&format!("v_cvt_f32_u32 v{t1}, v{t1}"));
            out.line(&format!("v_mul_f32 v{}, -v{t0}, v{t1}", pair + 1));
        }
        for k in 0..16 {
            let (chunk, step) = (k / 4, k % 4);
            let source = code(set, chunk, step % 2);
            let f = frag(k);
            if step < 2 {
                out.line(&format!("v_and_b32 v{f}, s37, v{source}"));
                out.line(&format!("v_and_b32 v{}, s37, v{}", f + 1, source + 1));
            } else {
                out.line(&format!("v_lshrrev_b32 v{f}, 4, v{source}"));
                out.line(&format!("v_lshrrev_b32 v{}, 4, v{}", f + 1, source + 1));
                out.line(&format!("v_and_b32 v{f}, s37, v{f}"));
                out.line(&format!("v_and_b32 v{0}, s37, v{0}", f + 1));
            }
            let start = if k == 0 {
                format!("v[{magic}:{}]", magic + 7)
            } else {
                format!("v[{temp}:{}]", temp + 7)
            };
            out.line(&format!(
                "v_wmma_i32_16x16x16_iu8 v[{temp}:{}], v[{}:{}], v[{f}:{}], {start} neg_lo:[1,1,0]",
                temp + 7,
                afrag(set, k),
                afrag(set, k) + 1,
                f + 1
            ));
        }
        for e in (0..8).step_by(2) {
            out.line(&format!(
                "v_dual_sub_f32 v{}, v{}, v{magic} :: v_dual_sub_f32 v{}, v{}, v{magic}",
                temp + e,
                temp + e,
                temp + e + 1,
                temp + e + 1
            ));
        }
        for e in (0..8).step_by(2) {
            out.line(&format!(
                "v_dual_fmac_f32 v{}, v{}, v{pair} :: v_dual_fmac_f32 v{}, v{}, v{pair}",
                acc + e,
                temp + e,
                acc + e + 1,
                temp + e + 1
            ));
        }
        for e in (0..8).step_by(2) {
            out.line(&format!(
                "v_dual_fmac_f32 v{}, v{}, v{} :: v_dual_fmac_f32 v{}, v{}, v{}",
                acc + e,
                sums(set) + e,
                pair + 1,
                acc + e + 1,
                sums(set) + e + 1,
                pair + 1
            ));
        }
    };
    out.comment(
        "the first superblocks' loads into the sets before the last; s27 the superblocks done",
    );
    for set in 0..DIRECT_DEPTH - 1 {
        issue(&mut out, set);
    }
    out.line("s_mov_b32 s27, 0");
    out.label(".Lsets");
    for set in 0..DIRECT_DEPTH {
        issue(&mut out, (set + DIRECT_DEPTH - 1) % DIRECT_DEPTH);
        out.line(&format!("s_waitcnt vmcnt({})", loads * (DIRECT_DEPTH - 1)));
        compute(&mut out, set);
        out.line("s_add_u32 s27, s27, 1");
        if set + 1 < DIRECT_DEPTH {
            out.line("s_cmp_eq_u32 s27, s10");
            out.line("s_cbranch_scc1 .Lend");
        } else {
            out.line("s_cmp_lt_u32 s27, s10");
            out.line("s_cbranch_scc1 .Lsets");
        }
    }
    out.label(".Lend");
    out.comment(
        "each value times its token's scale: a lane's eight values are tokens s21 + 8h + e",
    );
    out.line("v_lshlrev_b32 v5, 3, v4");
    out.line("v_add_u32 v5, s21, v5");
    out.line("v_lshlrev_b32 v6, 2, v5");
    out.line("s_waitcnt vmcnt(0)");
    out.line(&format!(
        "global_load_dwordx4 v[{}:{}], v6, s[16:17]",
        temp,
        temp + 3
    ));
    out.line(&format!(
        "global_load_dwordx4 v[{}:{}], v6, s[16:17] offset:16",
        temp + 4,
        temp + 7
    ));
    out.line("s_waitcnt vmcnt(0)");
    for e in 0..8 {
        out.line(&format!(
            "v_mul_f32 v{}, v{}, v{}",
            acc + e,
            temp + e,
            acc + e
        ));
    }
    out.comment(
        "the result, token major: the lane's row s19 + lane % 16, its live tokens only (s13)",
    );
    out.line("v_add_u32 v7, s19, v3");
    out.line("s_mov_b32 s35, exec_lo");
    for e in 0..8 {
        out.line("s_mov_b32 exec_lo, s35");
        out.line(&format!("v_add_u32 v{t1}, {e}, v5"));
        out.line(&format!("v_cmp_gt_u32 vcc_lo, s13, v{t1}"));
        out.line("s_and_b32 exec_lo, s35, vcc_lo");
        out.line(&format!("v_mul_lo_u32 v{t0}, s11, v{t1}"));
        out.line(&format!("v_add_u32 v{t0}, v7, v{t0}"));
        out.line(&format!("v_lshlrev_b32 v{t0}, 2, v{t0}"));
        out.line(&format!("global_store_dword v{t0}, v{}, s[4:5]", acc + e));
    }
    out.line("s_mov_b32 exec_lo, s35");
    mirror(&mut out, 1, 1, &|_, _| acc, (t0, t1, t2));
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// One lane per physical block. Both outputs are disjoint from the source.
/// The load already verified every sub-block against the first pair.
fn repack() -> String {
    let mut out = Source::new(
        "q4k_int8_repack_gfx1201_v1.s",
        "Muse Glimmer one-run Q4_K to compact codes and binary32 factor pairs in physical order.",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_mov_b32 s12, ttmp9");
    out.line("s_lshl_b32 s12, s12, 6");
    out.line("v_add_u32 v1, s12, v0");
    out.line("s_wait_kmcnt 0x0");
    out.line("v_cmp_gt_u32 vcc_lo, s10, v1");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("v_mul_lo_u32 v2, 144, v1");
    out.line("global_load_dwordx3 v[4:6], v2, s[6:7]");
    for i in 0..8 {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v2, s[6:7] offset:{}",
            8 + 4 * i,
            11 + 4 * i,
            16 + 16 * i
        ));
    }
    out.line("v_lshlrev_b32 v3, 7, v1");
    out.line("v_lshlrev_b32 v1, 3, v1");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_lshrrev_b32 v7, 16, v4");
    out.line("v_cvt_f32_f16 v4, v4");
    out.line("v_cvt_f32_f16 v7, v7");
    out.line("v_and_b32 v5, 63, v5");
    out.line("v_and_b32 v6, 63, v6");
    out.line("v_cvt_f32_u32 v5, v5");
    out.line("v_cvt_f32_u32 v6, v6");
    out.line("v_mul_f32 v4, v4, v5");
    out.line("v_mul_f32 v5, v7, v6");
    out.line("v_xor_b32 v5, 0x80000000, v5");
    out.line("global_store_dwordx2 v1, v[4:5], s[8:9]");
    for half in 0..2 {
        for piece in 0..8 {
            let v = 8 + 4 * piece + 2 * half;
            out.line(&format!(
                "global_store_dwordx2 v3, v[{v}:{}], s[4:5] offset:{}",
                v + 1,
                64 * half + 8 * piece
            ));
        }
    }
    out.line("s_wait_storecnt 0x0");
    out.line("s_endpgm");
    out.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Every tile assembles within 256 vector registers** and runs the integer instruction, never the float one.
    #[test]
    fn every_tile_stays_within_its_registers() {
        for (name, _, file, _) in PRODUCTS {
            let (text, _) = source(name).unwrap();
            assert!(!text.contains("v256"), "{file}");
            assert!(!text.contains("fp8_fp8"), "{file}");
            assert!(text.contains("s_endpgm"), "{file}");
        }
    }

    /// **The pack's selector puts a lane's four codes in contraction order**: `v_cvt_pk_i16_i32` of elements `(0, 1)`
    /// and `(2, 3)`, then `v_perm_b32` with `0x06040200` (`S1` the low word), modelled as the instructions compute
    /// them. Mutation (the selector's bytes swapped) fails it.
    #[test]
    fn the_pack_keeps_contraction_order() {
        let pk = |a: i32, b: i32| (a as u32 & 0xffff) | ((b as u32 & 0xffff) << 16);
        let perm = |s0: u32, s1: u32, sel: u32| -> u32 {
            let bytes = (u64::from(s0) << 32) | u64::from(s1);
            (0..4)
                .map(|k| (((bytes >> (8 * ((sel >> (8 * k)) & 7))) & 0xff) as u32) << (8 * k))
                .sum()
        };
        let codes = [-127, 5, 0, 127];
        let word = perm(pk(codes[2], codes[3]), pk(codes[0], codes[1]), 0x0604_0200);
        for (k, &q) in codes.iter().enumerate() {
            assert_eq!(((word >> (8 * k)) & 0xff) as u8 as i8, q as i8);
        }
    }

    /// **The magic start reads an integer exactly**: the bits of `1.5 · 2^23` plus `I` are the float `1.5 · 2^23 + I` for
    /// every `|I| < 2^22`, so the subtraction leaves `f32(I)`; a superblock's integer stays inside that.
    #[test]
    fn the_magic_start_reads_every_superblock_integer() {
        let largest = 256 * 15 * 127;
        assert!(largest < 1 << 22);
        for i in [-largest, -1, 0, 1, 12_345, largest] {
            let float = f32::from_bits(MAGIC.wrapping_add(i as u32));
            assert_eq!(float - f32::from_bits(MAGIC), i as f32);
        }
    }
}
