// =============================================================================
// File: kquant_gemm.rs
// Description: The GGUF K-quant weight products of the dense (llama) engine on sm_86 integer tensor cores:
//              the activation quantiser (int8 per 32-element block, its f32 scale and exact integer sum), the
//              Q4_K, Q5_K and Q6_K products over host-repacked tile-major weights (one `mma` per 32- or 16-element
//              sub-block, the block's exact integer sum scaled into one strictly ordered f32 chain), the same tiles
//              over Gemma 4's `Q4_0` weights and activation blocks (`q4_0_gemm`'s definition), their
//              chained form for narrow decode products (a tile's stages spread over a block's warps, the chain
//              handed from warp to warp), and the dequantising Q4_K and Q5_K embedding gathers.
// Example: let (rt, groups) = product_tiling(Target::Sm86, m); q4k_gemm(Target::Sm86, rt, groups)?
// =============================================================================

//! **Numerics** (the definition the CPU reference in `tests/sm86_kquant_gemm.rs` restates in plain f32 Rust).
//!
//! *Activations*, per 32-element block of an f32 row: `amax = max |x|`, `da = amax / 127` (f32, round to nearest
//! even); `amax == 0` gives `da = 0` and every `q = 0`, otherwise `q = clamp(rne(x / da), -127, 127)` (a zero `x`
//! is `q = 0` also when `da` underflowed to zero), and `asum` the exact sum of the block's 32 `q`.
//!
//! *Q4_K* (ggml `block_q4_K`): for an output `(row, token)`, `acc = 0`, then for every super-block in order and
//! every sub-block `j = 0..8` of 32 in order: `S` the exact integer sum of the 32 products `q * qa` (`q` 0..15),
//! `A` the activation block's `asum`, `t = (d * sc_j) * S`, `t = fma(-(dmin * m_j), A, t)`, `acc = fma(da, t, acc)`
//! (f32, each rounded once to nearest even; `d * sc_j` and `dmin * m_j` are exact). The kernels form the first `t`
//! as `fma(d * sc_j, bias + S, -(d * sc_j * bias))` from the integer accumulator's bits: the same one rounding.
//!
//! *Q5_K* (ggml `block_q5_K`): Q4_K's definition with `q` the five-bit code (0..31): the low nibble of sub-block
//! `j` (as Q4_K's) and bit `j` of `qh[l]` for element `l` of the sub-block as its bit 4.
//!
//! *Q6_K* (ggml `block_q6_K`): for every super-block and sub-block `k = 0..16` of 16 in order: `S` the exact sum
//! of the 16 products `(q - 32) * qa` (the activation block the 32-wide block holding them), `t = (d *
//! scales[k]) * S`, `acc = fma(da, t, acc)`.
//!
//! *Q4_0* ([`q40_gemm`], Gemma 4's products): `q4_0_gemm`'s definition, the CPU Gemma 4 oracle's, over that module's
//! activation codes and records: for every 32-element block in order `s` the exact integer `sum (q - 8) x`, and a step of
//! eight blocks `step = step + ((d * x_scale) * f32(s))` from `+0`, each super-block's step added to the output's total
//! (`.rn` throughout, nothing fused). Its tiles compute `s` as one `mma.m16n8k32.s8.s8` of the bytes `16 (q - 8)` by
//! the codes onto the bits of `1.5 * 2^19` ([`Q40_BIAS`]), whose unit in the last place is 1/16, so one f32 subtraction
//! gives `f32(s)` exactly, and every tiling answers that definition's bits, which the matrix-vector product
//! (`q4_0_gemm::q4_0_gemv`) answers too.
//!
//! The chain over a row's sub-blocks is one sequence from zero, never cut, so an output depends on its own row and
//! token only: a token's outputs are the same bits alone, in any batch and at any position (nothing is atomic and
//! every token is one column of an `mma` whose other columns cannot reach it).
//!
//! **Exact sums on the integer tensor cores.** A Q4_K sub-block is one `mma.m16n8k32.u8.s8` from a zero
//! accumulator: a code word's low nibbles masked (or its high nibbles shifted down and masked) are the bytes `q`,
//! and `cvt.rn.f32.s32` (an `I2FP` on sm_86) gives `S` exactly (`|S| <= 32 * 15 * 127`); a Q5_K sub-block the same
//! `mma` over bytes `q` (0..31) built by one `lop3` of the nibble and the shifted high bit (`|S| <= 32 * 31 * 127`).
//! A Q6_K sub-block is one
//! `mma.m16n8k16.s8` over bytes `4 (q - 32)` (the six-bit two's complement in a byte's top six bits) added to the
//! integer bits of `1.5 * 2^21`, whose unit in the last place is 1/4, so one f32 subtraction gives `S` exactly
//! (`|S| <= 16 * 32 * 127`).
//!
//! **Activation layout** (the quantiser's output, `K` a multiple of 256): `xq` int8, token `i`'s 64-element pair
//! `p` the 64 bytes at `i * K + 64 p`, lane `t` (0..3) of an `mma` quad the 16 bytes at `+ 16 t`: elements `4t ..
//! 4t+3` and `16+4t .. 16+4t+3` of block `2p`, then the same of block `2p + 1` (the B fragments of both blocks'
//! `m16n8k32`, and of the four 16-element halves' `m16n8k16`). `xd` the f32 `da` and `xa` the s32 `asum`, `[M][K /
//! 32]` row-major.
//!
//! **Weight layouts** (the same bytes as ggml's, 144, 176 and 210 a 256 elements, repacked once at load):
//! tile-major, for each 16-row tile and super-block a 2304-, 2816- or 3360-byte record whose first half super-block
//! (elements 0..127)
//! and second are each contiguous, so a stage of 128 elements is one contiguous copy a tile; every chunk is 512
//! bytes in lane order, so a warp's read of it is one 16-byte load a lane.
//!
//! *Q4_K* ([`repack_q4k`]): the sixteen rows' 16-byte headers (`d`, `dmin`, the 12 packed scale bytes, as stored),
//! then four code chunks `c` (sub-blocks `2c`, `2c + 1`), lane `(g, t)`'s 16 bytes the words `qs[32c + 4t ..]` of
//! rows `g` and `g + 8`, then `qs[32c + 16 + 4t ..]` of the same two rows (the A fragment of both sub-blocks).
//! Half 0 is the headers and chunks 0, 1 (1280 bytes); half 1 chunks 2, 3.
//!
//! *Q5_K* ([`repack_q5k`]): Q4_K's headers, then each half `h` its 256 high-bit bytes (eight a lane: rows `g` and
//! `g + 8`, byte `i` holding bits `4h .. 4h+3` of `qh[4t + i]` in its low nibble and of `qh[16 + 4t + i]` in its
//! high) and its two code chunks laid out as Q4_K's (from `qs`); half 0 1536 bytes, half 1 1280.
//!
//! *Q6_K* ([`repack_q6k`]): half `h` holds two nibble chunks `u = 2h, 2h + 1` (sub-blocks `4u .. 4u+3`), lane `(g,
//! t)`'s words `L(2u, g)`, `L(2u, g+8)`, `L(2u+1, g)`, `L(2u+1, g+8)`, where byte `i` of `L(kp, r)` holds the low
//! four bits of element `16 (2kp) + 4t + i` of row `r` in its low nibble and of element `16 (2kp+1) + 4t + i` in its
//! high; one high-bit chunk, the words `H(2h, g)`, `H(2h, g+8)`, `H(2h+1, g)`, `H(2h+1, g+8)`, byte `i` of `H(u, r)`
//! holding the two high bits of element `16 (4u + s) + 4t + i` (bit 1 flipped) at bits `6 - 2s`; the sixteen rows'
//! eight scale bytes of the half (each XOR 0x80); and in half 0 the rows' `d` (1696 and 1664 bytes). A lane builds
//! a byte `4 (q - 32)` from one shift of each word, one mask and one `lop3`.
//!
//! *Q4_0* reads the weights where the load split them (`q4_0_gemm::q4_0_split`: the nibbles row-major, the `f16` scales
//! row-major) and the activations as `q4_0_gemm`'s quantisers write them (the codes row-major, a block's eight-byte record
//! its `f32` scale and `i32` code sum): a stage copies each warp's 16 rows of 64 code bytes and four scales into rows of
//! [`Q40_ROW`] bytes, each token's 128 codes into 128 bytes whose 16-byte pieces are swizzled by the token (so the eight
//! rows of an `ldmatrix` fall in distinct banks), and only the records' scales (the code sums are not read) into rows of
//! [`q40_scale_row`] bytes, a lane quad's tokens' scales of a pair of blocks one 16-byte read. One `ldmatrix.x4` gives a
//! warp's A fragments of a pair of blocks and one its B fragments of a token group and a pair; a code word's low nibbles
//! are a block's codes `4t..`, its high ones `16 + 4t..`, so one word is two registers of the A fragment. A loop turn is a
//! super-block, its two stages in turn, so the step's fold into the total needs no predicate.
//!
//! **Products** (`kquant_{q4k,q5k,q6k,q40}_gemm_r{rt}_g{groups}`): a block is `rt` warps, a warp one 16-row tile of `8 *
//! groups` tokens, the block's tokens shared; the contraction walks the super-blocks in order, a stage half a
//! super-block: its activation fragments (only those of tokens below `M`) and every warp's raw tile arrive by
//! `cp.async` into a ring of stages (two for four or more token groups, otherwise as many as fit 48 KiB, up to four;
//! two of dynamic shared memory where two do not fit 48 KiB), its `da` and `asum` by ordinary loads that are
//! converted and stored before the stage's barrier. Each stage a warp turns its tile's scale bytes into f32 factors
//! (`d * sc`, `-dmin * m`; four a lane) in a warp-private area, keeping a Q4_K or Q5_K header (or a Q6_K `d`) in
//! registers from half 0 for half 1. Every token group is computed (a group past `M` from stale fragments, never
//! stored), so a stage is one basic block. [`product_tiling`] picks the tiling; the token tiles of a row block run
//! side by side in the grid so its weights are read from memory once. Launch: [`product_launch_config`] (and the
//! descriptor's dynamic shared memory); output `out[token][row]` f32.
//!
//! **Chained products** (`kquant_{q4k,q5k,q6k}_gemm_chain_w{warps}`): a narrow product (the 64 tiles of a 1024-row
//! decode product) gives the card one warp a tile, and that warp's walk over `K` sets the time. A block is
//! `warps` warps on one tile and eight tokens; warp `w` computes the stages `w, w + warps, ..` from its own ring of
//! stage buffers (no block barrier), collects each stage's f32 terms, then takes the accumulators from the warp of
//! the stage before through shared memory (named barrier `1 + w'` between warp `w'` and the next), adds its terms in
//! the definition's order and hands them on, so each output's chain is the same sequence of the same `fma`s as in
//! the product above. The last warp of the last round stores. Launch [`chain_launch_config`].
//!
//! **Gathers** (`q4k_embedding_gather`, `q5k_embedding_gather`): row `ids[r]` of a ggml Q4_K or Q5_K table (`K /
//! 256` blocks of 144 or 176 bytes a row) decoded to f32 as the repository's registered decode (`tenta_quant`)
//! does: `rn(d * sc * q - dmin * m)` with both products exact, so one rounding; an id at or above `vocab` writes a
//! NaN row.

use super::q4_0_gemm::BLOCK_RECORD_BYTES;
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Elements of a K-quant super-block.
const KQ_SUPER: usize = 256;
/// Bytes of a ggml Q4_K block, of a Q5_K block and of a Q6_K block.
const KQ_Q4K_RAW: usize = 144;
const KQ_Q5K_RAW: usize = 176;
const KQ_Q6K_RAW: usize = tenta_quant::Q6_K_BLOCK_BYTES;
/// Bytes of one 16-row tile's super-block in the repacked layouts.
const KQ_Q4K_TILE: u32 = 16 * KQ_Q4K_RAW as u32;
const KQ_Q5K_TILE: u32 = 16 * KQ_Q5K_RAW as u32;
const KQ_Q6K_TILE: u32 = 16 * KQ_Q6K_RAW as u32;
/// Static shared memory a kernel may declare.
const KQ_SHARED_LIMIT: u32 = 48 * 1024;
/// Bytes of a warp's factor area: one half super-block's factors of its 16 rows.
const KQ_FACTOR_BYTES: u32 = 512;
/// Bytes of half 0 of a tile's super-block in the repacked layouts (half 1 is the rest).
const KQ_Q4K_HALF0: u32 = 256 + 1024;
const KQ_Q5K_HALF0: u32 = 256 + 256 + 1024;
const KQ_Q6K_HALF0: u32 = 1024 + 512 + 128 + 32;

/// The formats of the products: the K-quants, and `Q4_0` over Gemma 4's activation blocks ([`q40_gemm`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Q4K,
    Q5K,
    Q6K,
    Q40,
    /// An MLX affine matrix of 4-bit codes in `Q4_0`'s block order ([`affine_gemm`]).
    Affine4,
    /// An MLX affine matrix of 8-bit codes, a byte a code ([`affine_gemm`]).
    Affine8,
}

impl Format {
    /// Whether the format takes `Q4_0`'s road: weights row-major with their scales where the load wrote them, against
    /// `q4_0_gemm`'s activation blocks.
    const fn q40_road(self) -> bool {
        matches!(self, Format::Q40 | Format::Affine4 | Format::Affine8)
    }

    /// Bytes of a weight row of a stage of `Q4_0`'s road in shared memory: its code bytes (128 elements), its scale
    /// bytes (four `f16` scales or two affine group words) and padding, so the eight rows of an `ldmatrix` (and a warp's
    /// scale words) fall in distinct banks.
    const fn q40_row(self) -> u32 {
        if matches!(self, Format::Affine8) {
            128 + 16
        } else {
            Q40_ROW
        }
    }

    const fn q6(self) -> bool {
        matches!(self, Format::Q6K)
    }

    /// The bytes of a tile's super-block and of its half 0 (`Q4_0`: a warp's tile of a stage in shared memory, 16 rows
    /// of [`Q40_ROW`] bytes, the same for both halves).
    const fn tile(self) -> (u32, u32) {
        match self {
            Format::Q4K => (KQ_Q4K_TILE, KQ_Q4K_HALF0),
            Format::Q5K => (KQ_Q5K_TILE, KQ_Q5K_HALF0),
            Format::Q6K => (KQ_Q6K_TILE, KQ_Q6K_HALF0),
            Format::Q40 | Format::Affine4 | Format::Affine8 => {
                (32 * self.q40_row(), 16 * self.q40_row())
            }
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Format::Q4K => "q4k",
            Format::Q5K => "q5k",
            Format::Q6K => "q6k",
            Format::Q40 => "q40",
            Format::Affine4 => "affine4",
            Format::Affine8 => "affine8",
        }
    }

    /// The bytes of a warp's factor area (`Q4_0` turns no scale bytes into factors: none).
    const fn factor_bytes(self) -> u32 {
        if self.q40_road() { 0 } else { KQ_FACTOR_BYTES }
    }
}

/// The bytes a token's activation codes of a stage take in shared memory, every format (`Q4_0`'s row-major, its 16-byte
/// pieces swizzled by the token, so the eight rows of an `ldmatrix` fall in distinct banks).
const KQ_TOKEN_CODES: u32 = 128;

/// Bytes of a weight row of a `Q4_0` stage in shared memory: its 64 code bytes (four blocks), its four `f16` scales,
/// and padding, so the eight rows of an `ldmatrix` (and a warp's scale words) fall in distinct banks.
const Q40_ROW: u32 = 80;

/// Bytes of a row of a `Q4_0` stage's activation scales for `groups` token groups: a pair of blocks and a lane quad `t`
/// hold, for each group `q`, the scales of its tokens `8 q + 2 t` and `8 q + 2 t + 1` in the pair's two blocks (`[x(2t, b),
/// x(2t + 1, b), x(2t, b + 1), x(2t + 1, b + 1)]`, one 16-byte read), and 16 bytes of padding, so the four quads' reads
/// fall in distinct banks. A stage holds eight rows: two pairs of four quads.
const fn q40_scale_row(groups: usize) -> u32 {
    16 * groups as u32 + 16
}
/// `prmt` source whose bytes 1..3 make `2^23 + byte` of byte 0.
const KQ_EXP23: &str = "0x4b000000";
/// The bits a Q4_K or Q5_K sub-block's sum is accumulated onto, those of `1.5 * 2^23`: with a sum below `2^22` in magnitude
/// (`32 * 31 * 127` at most) they stay a number of that binade, whose last place is one, so the sum is its difference to it.
const KQ_SUM_BIAS: &str = "0x4b400000";
/// [`KQ_SUM_BIAS`] as an `f32` constant.
const KQ_SUM_BIAS_F32: &str = "0f4B400000";
/// The bits of `1.5 * 2^19`, a `Q4_0` block's accumulator before its `mma`: the unit in its last place is 1/16, so the
/// integer `16 s` added to these bits is the f32 `1.5 * 2^19 + s` (`|16 s| <= 16 * 32 * 8 * 127 < 2^22`), and one exact
/// subtraction of [`Q40_BIAS_F32`] gives `f32(s)`.
const Q40_BIAS: &str = "0x49400000";
/// [`Q40_BIAS`] as a PTX f32 literal.
const Q40_BIAS_F32: &str = "0f49400000";

/// Why a K-quant shape is refused before any driver call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KQuantShapeRefusal {
    /// `K` is zero or not a multiple of 256 (a K-quant super-block).
    KNotAMultipleOf256(u32),
    /// `N` is zero or not a multiple of 16 (the kernels have no row guard inside a tile).
    NNotAMultipleOf16(u32),
    NoTokens,
    /// `M * K` or `M * N` overflows a 32-bit index.
    IndexOverflow,
    /// More row blocks (or token rows of the gather) than a grid's `y` extent holds.
    TooManyRowBlocks,
    /// `row_tiles` not 1, 2, 4 or 8, or `groups` not 1, 2, 4 or 8.
    BadTiling,
}

fn check_k(k: u32) -> Result<(), KQuantShapeRefusal> {
    if k == 0 || !k.is_multiple_of(KQ_SUPER as u32) {
        return Err(KQuantShapeRefusal::KNotAMultipleOf256(k));
    }
    Ok(())
}

/// Repacks `n` ggml Q4_K rows of `k` elements (`k / 256` blocks of 144 bytes a row) into the tile-major layout the
/// products read (see the module comment); the same number of bytes.
///
/// # Panics
/// For an `n` not a multiple of 16, a `k` not a multiple of 256, or `raw` of another size.
#[must_use]
pub fn repack_q4k(raw: &[u8], n: usize, k: usize) -> Vec<u8> {
    assert!(
        n.is_multiple_of(16) && k.is_multiple_of(KQ_SUPER),
        "n % 16 and k % 256"
    );
    let nb = k / KQ_SUPER;
    assert_eq!(raw.len(), n * nb * KQ_Q4K_RAW);
    let tile_bytes = KQ_Q4K_TILE as usize;
    let mut out = vec![0u8; raw.len()];
    for tile in 0..n / 16 {
        for b in 0..nb {
            let base = (tile * nb + b) * tile_bytes;
            let block = |r: usize| {
                let at = ((tile * 16 + r) * nb + b) * KQ_Q4K_RAW;
                &raw[at..at + KQ_Q4K_RAW]
            };
            for c in 0..4 {
                for lane in 0..32 {
                    let (g, t) = (lane / 4, lane % 4);
                    let dst = base + 256 + c * 512 + lane * 16;
                    for (w, (r, off)) in [(g, 0), (g + 8, 0), (g, 16), (g + 8, 16)]
                        .into_iter()
                        .enumerate()
                    {
                        let from = 16 + 32 * c + off + 4 * t;
                        out[dst + 4 * w..dst + 4 * w + 4]
                            .copy_from_slice(&block(r)[from..from + 4]);
                    }
                }
            }
            for r in 0..16 {
                out[base + 16 * r..base + 16 * r + 16].copy_from_slice(&block(r)[..16]);
            }
        }
    }
    out
}

/// Repacks `n` ggml Q5_K rows of `k` elements (`k / 256` blocks of 176 bytes a row) into the tile-major layout the
/// products read (see the module comment); the same number of bytes.
///
/// # Panics
/// For an `n` not a multiple of 16, a `k` not a multiple of 256, or `raw` of another size.
#[must_use]
pub fn repack_q5k(raw: &[u8], n: usize, k: usize) -> Vec<u8> {
    assert!(
        n.is_multiple_of(16) && k.is_multiple_of(KQ_SUPER),
        "n % 16 and k % 256"
    );
    let nb = k / KQ_SUPER;
    assert_eq!(raw.len(), n * nb * KQ_Q5K_RAW);
    let (tile_bytes, half0) = (KQ_Q5K_TILE as usize, KQ_Q5K_HALF0 as usize);
    let mut out = vec![0u8; raw.len()];
    for tile in 0..n / 16 {
        for b in 0..nb {
            let base = (tile * nb + b) * tile_bytes;
            let block = |r: usize| {
                let at = ((tile * 16 + r) * nb + b) * KQ_Q5K_RAW;
                &raw[at..at + KQ_Q5K_RAW]
            };
            for lane in 0..32 {
                let (g, t) = (lane / 4, lane % 4);
                // half h: its high-bit words, then its two code chunks
                for h in 0..2 {
                    let start = base + h * half0 + if h == 0 { 256 } else { 0 };
                    for (w, r) in [g, g + 8].into_iter().enumerate() {
                        let qh = &block(r)[16..48];
                        for i in 0..4 {
                            let (near, far) = (qh[4 * t + i], qh[16 + 4 * t + i]);
                            out[start + 8 * lane + 4 * w + i] =
                                ((near >> (4 * h)) & 15) | (((far >> (4 * h)) & 15) << 4);
                        }
                    }
                    for cl in 0..2 {
                        let c = 2 * h + cl;
                        let dst = start + 256 + 512 * cl + 16 * lane;
                        for (w, (r, off)) in [(g, 0), (g + 8, 0), (g, 16), (g + 8, 16)]
                            .into_iter()
                            .enumerate()
                        {
                            let from = 48 + 32 * c + off + 4 * t;
                            out[dst + 4 * w..dst + 4 * w + 4]
                                .copy_from_slice(&block(r)[from..from + 4]);
                        }
                    }
                }
            }
            for r in 0..16 {
                out[base + 16 * r..base + 16 * r + 16].copy_from_slice(&block(r)[..16]);
            }
        }
    }
    out
}

/// The six-bit codes `q` (0..63, value `q - 32`) of the 256 elements of a ggml Q6_K block.
fn q6k_codes(block: &[u8]) -> [u8; KQ_SUPER] {
    let mut q = [0u8; KQ_SUPER];
    for half in 0..2 {
        let (ql, qh) = (&block[64 * half..], &block[128 + 32 * half..]);
        for l in 0..32 {
            let y = 128 * half + l;
            q[y] = (ql[l] & 15) | ((qh[l] & 3) << 4);
            q[y + 32] = (ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4);
            q[y + 64] = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            q[y + 96] = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
        }
    }
    q
}

/// Repacks `n` ggml Q6_K rows of `k` elements (`k / 256` blocks of 210 bytes a row) into the tile-major layout the
/// products read (see the module comment); the same number of bytes.
///
/// # Panics
/// For an `n` not a multiple of 16, a `k` not a multiple of 256, or `raw` of another size.
#[must_use]
pub fn repack_q6k(raw: &[u8], n: usize, k: usize) -> Vec<u8> {
    assert!(
        n.is_multiple_of(16) && k.is_multiple_of(KQ_SUPER),
        "n % 16 and k % 256"
    );
    let nb = k / KQ_SUPER;
    assert_eq!(raw.len(), n * nb * KQ_Q6K_RAW);
    let tile_bytes = KQ_Q6K_TILE as usize;
    let mut out = vec![0u8; raw.len()];
    for tile in 0..n / 16 {
        for b in 0..nb {
            let base = (tile * nb + b) * tile_bytes;
            let block = |r: usize| {
                let at = ((tile * 16 + r) * nb + b) * KQ_Q6K_RAW;
                &raw[at..at + KQ_Q6K_RAW]
            };
            let codes: Vec<[u8; KQ_SUPER]> = (0..16).map(|r| q6k_codes(block(r))).collect();
            // byte i of the low-nibble word of sub-block pair kp, and of the high-bit word of quad u
            let low = |r: usize, kp: usize, t: usize, i: usize| {
                let q = &codes[r];
                (q[32 * kp + 4 * t + i] & 15) | ((q[32 * kp + 16 + 4 * t + i] & 15) << 4)
            };
            let high = |r: usize, u: usize, t: usize, i: usize| {
                (0..4).fold(0u8, |acc, s| {
                    acc | ((((codes[r][16 * (4 * u + s) + 4 * t + i] >> 4) ^ 2) & 3) << (6 - 2 * s))
                })
            };
            for lane in 0..32 {
                let (g, t) = (lane / 4, lane % 4);
                for u in 0..4 {
                    let dst = base + (u / 2) * KQ_Q6K_HALF0 as usize + (u % 2) * 512 + lane * 16;
                    for (w, (r, kp)) in [
                        (g, 2 * u),
                        (g + 8, 2 * u),
                        (g, 2 * u + 1),
                        (g + 8, 2 * u + 1),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        for i in 0..4 {
                            out[dst + 4 * w + i] = low(r, kp, t, i);
                        }
                    }
                }
                for h in 0..2 {
                    let dst = base + h * KQ_Q6K_HALF0 as usize + 1024 + lane * 16;
                    for (w, (r, u)) in [
                        (g, 2 * h),
                        (g + 8, 2 * h),
                        (g, 2 * h + 1),
                        (g + 8, 2 * h + 1),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        for i in 0..4 {
                            out[dst + 4 * w + i] = high(r, u, t, i);
                        }
                    }
                }
            }
            for r in 0..16 {
                for (s, &byte) in block(r)[192..208].iter().enumerate() {
                    let half = (s / 8) * KQ_Q6K_HALF0 as usize;
                    out[base + half + 1536 + 8 * r + s % 8] = byte ^ 0x80;
                }
                out[base + 1664 + 2 * r..base + 1664 + 2 * r + 2]
                    .copy_from_slice(&block(r)[208..210]);
            }
        }
    }
    out
}

/// The launch of `kquant_quantize_f32` for `M` rows of `K` elements: block `(128, 1, 1)` (32 blocks of 32
/// elements, four lanes each), grid `(ceil(M * K / 1024), 1, 1)`.
///
/// # Errors
/// [`KQuantShapeRefusal`] naming the violated part of the kernel's contract.
pub fn quantize_launch_config(k: u32, m: u32) -> Result<LaunchConfig, KQuantShapeRefusal> {
    check_k(k)?;
    if m == 0 {
        return Err(KQuantShapeRefusal::NoTokens);
    }
    if u64::from(m) * u64::from(k) > 1 << 32 {
        return Err(KQuantShapeRefusal::IndexOverflow);
    }
    let blocks = u64::from(m) * u64::from(k) / 32;
    Ok(LaunchConfig {
        grid: [
            u32::try_from(blocks.div_ceil(32)).expect("at most 2^22"),
            1,
            1,
        ],
        block: [128, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Builds `kquant_quantize_f32` for `target`: four lanes a 32-element block of `x` (`[M][K]` f32), each its eight
/// elements of the B fragment; writes `xq`, `xd` and `xa` in the layout of the module comment. Parameters `x, xq,
/// xd, xa, k, m`.
///
/// # Errors
/// A builder error.
pub fn kquant_quantize_activations(target: Target) -> Result<PtxKernel, EmitError> {
    quantize_kernel(target, false)
}

/// Builds `kquant_silu_quantize_f32` for `target`: the quantisation of `silu(gate) * up` (`[M][K]` f32 each, the
/// elements `silu_gate_f32` computes, its instructions), as [`kquant_quantize_activations`] of them. Parameters
/// `gate, up, xq, xd, xa, k, m`; launch [`quantize_launch_config`].
///
/// # Errors
/// A builder error.
pub fn kquant_silu_quantize_activations(target: Target) -> Result<PtxKernel, EmitError> {
    quantize_kernel(target, true)
}

fn quantize_kernel(target: Target, silu: bool) -> Result<PtxKernel, EmitError> {
    let name = if silu {
        "kquant_silu_quantize_f32"
    } else {
        "kquant_quantize_f32"
    };
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([128, 1, 1])?;
    let inputs: &[&str] = if silu { &["gate", "up"] } else { &["x"] };
    for name in inputs.iter().chain(&["xq", "xd", "xa"]) {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let x = k.ld_param(inputs[0])?;
    let up = if silu { Some(k.ld_param("up")?) } else { None };
    let xq = k.ld_param("xq")?;
    let (xd, xa) = (k.ld_param("xd")?, k.ld_param("xa")?);
    let (kk, m) = (k.ld_param("k")?, k.ld_param("m")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let (tid, blk, t, kb, total, token, j, tmp) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let valid = pr(&mut k);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {blk}, %ctaid.x;"));
    k.line(format!("shl.b32 {blk}, {blk}, 5;"));
    k.line(format!("shr.u32 {tmp}, {tid}, 2;"));
    k.line(format!("add.u32 {blk}, {blk}, {tmp};"));
    k.line(format!("and.b32 {t}, {tid}, 3;"));
    k.line(format!("shr.u32 {kb}, {kk}, 5;"));
    k.line(format!("mul.lo.u32 {total}, {m}, {kb};"));
    // a lane past the last block works on the last one and stores nothing, so the shuffles see whole quads
    k.line(format!("setp.lt.u32 {valid}, {blk}, {total};"));
    k.line(format!("sub.u32 {tmp}, {total}, 1;"));
    k.line(format!("min.u32 {blk}, {blk}, {tmp};"));
    k.line(format!("div.u32 {token}, {blk}, {kb};"));
    k.line(format!("mul.lo.u32 {tmp}, {token}, {kb};"));
    k.line(format!("sub.u32 {j}, {blk}, {tmp};"));
    // x + (blk * 32 + 4t) * 4: elements 4t..4t+3, then 16 + 4t..
    let src = rd(&mut k);
    k.line(format!("shl.b32 {tmp}, {blk}, 5;"));
    k.line(format!("mad.lo.u32 {tmp}, {t}, 4, {tmp};"));
    let element = rd(&mut k);
    k.line(format!("mul.wide.u32 {element}, {tmp}, 4;"));
    k.line(format!("add.u64 {src}, {element}, {x};"));
    let load = |k: &mut KernelBuilder, src: Reg| -> Vec<Reg> {
        let xs: Vec<Reg> = (0..8).map(|_| k.reg(RegClass::F32)).collect();
        k.line(format!(
            "ld.global.v4.f32 {{{}, {}, {}, {}}}, [{src}];",
            xs[0], xs[1], xs[2], xs[3]
        ));
        k.line(format!(
            "ld.global.v4.f32 {{{}, {}, {}, {}}}, [{src}+64];",
            xs[4], xs[5], xs[6], xs[7]
        ));
        xs
    };
    let mut xs = load(&mut k, src);
    if let Some(up) = up {
        k.line(format!("add.u64 {src}, {element}, {up};"));
        let us = load(&mut k, src);
        xs = xs
            .iter()
            .zip(&us)
            .map(|(&g, &u)| super::elementwise::emit_silu_gate(&mut k, g, u))
            .collect();
    }
    emit_quantize_quad(&mut k, &xs, [t, token, j, blk, kk], [xq, xd, xa], valid);
    k.line("ret;");
    k.finish()
}

/// Emits the tail of a kernel of block `(head_dim, 1, 1)` and grid `(q_heads, M, 1)` whose thread `tid` holds element
/// `tid` of head `head` of row `row` in `value`: the row's `head_dim` values go to the kernel's shared memory (at least
/// `head_dim * 4` bytes), then warp 0 quantises them for the K-quant products as `kquant_quantize_f32` does (four lanes a
/// block of 32; `K = q_heads * head_dim`), storing the head's blocks at their place in the token's row of `xq`, `xd` and
/// `xa`. The kernel returns afterwards.
pub(crate) fn emit_quantize_attention_row(
    k: &mut KernelBuilder,
    value: Reg,
    [head, row, qh]: [Reg; 3],
    head_dim: u32,
    [xq, xd, xa]: [Reg; 3],
) {
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let f = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (tid, saddr, a) = (r(k), rd(k), rd(k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u64 {saddr}, smem;"));
    k.line(format!("mul.wide.u32 {a}, {tid}, 4;"));
    k.line(format!("add.u64 {a}, {a}, {saddr};"));
    k.line(format!("st.shared.f32 [{a}], {value};"));
    k.line("bar.sync 0;");
    let past = k.reg(RegClass::Pred);
    k.line(format!("setp.ge.u32 {past}, {tid}, 32;"));
    k.line(format!("@{past} ret;"));
    let blocks = head_dim / 32;
    let (t, j, blk, kk, tmp, kb) = (r(k), r(k), r(k), r(k), r(k), r(k));
    let valid = k.reg(RegClass::Pred);
    k.line(format!("and.b32 {t}, {tid}, 3;"));
    k.line(format!("shr.u32 {j}, {tid}, 2;"));
    // a lane past the head's last block works on the last one and stores nothing, so the shuffles see whole quads
    k.line(format!("setp.lt.u32 {valid}, {j}, {blocks};"));
    k.line(format!("min.u32 {j}, {j}, {};", blocks - 1));
    let element = rd(k);
    k.line(format!("shl.b32 {tmp}, {j}, 5;"));
    k.line(format!("mad.lo.u32 {tmp}, {t}, 4, {tmp};"));
    k.line(format!("mul.wide.u32 {element}, {tmp}, 4;"));
    k.line(format!("add.u64 {element}, {element}, {saddr};"));
    let xs: Vec<Reg> = (0..8).map(|_| f(k)).collect();
    k.line(format!(
        "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{element}];",
        xs[0], xs[1], xs[2], xs[3]
    ));
    k.line(format!(
        "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{element}+64];",
        xs[4], xs[5], xs[6], xs[7]
    ));
    // the block's index in its token's row of K / 32 blocks
    k.line(format!("mul.lo.u32 {kk}, {qh}, {head_dim};"));
    k.line(format!("shr.u32 {kb}, {kk}, 5;"));
    k.line(format!("mad.lo.u32 {j}, {head}, {blocks}, {j};"));
    k.line(format!("mad.lo.u32 {blk}, {row}, {kb}, {j};"));
    emit_quantize_quad(k, &xs, [t, row, j, blk, kk], [xq, xd, xa], valid);
}

/// Emits the quantisation of one 32-element block by its quad lane `t` (0..3), whose eight elements (`4t .. 4t+3`
/// and `16 + 4t .. 16 + 4t + 3`) are in `xs`: the block's `da`, the codes and their exact sum, stored at block `j`
/// of token `token` (`blk` = `token * K / 32 + j`) of `xq`, `xd` and `xa` where `valid`. The four lanes of every
/// quad of the warp run it together (it shuffles within quads).
pub(crate) fn emit_quantize_quad(
    k: &mut KernelBuilder,
    xs: &[Reg],
    [t, token, j, blk, kk]: [Reg; 5],
    [xq, xd, xa]: [Reg; 3],
    valid: Reg,
) {
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let tmp = r(k);
    let (amax, a, other) = (fr(k), fr(k), fr(k));
    let (bits, other_bits) = (r(k), r(k));
    k.line(format!("abs.f32 {amax}, {};", xs[0]));
    for &v in &xs[1..] {
        k.line(format!("abs.f32 {a}, {v};"));
        k.line(format!("max.NaN.f32 {amax}, {amax}, {a};"));
    }
    for offset in [1, 2] {
        k.line(format!("mov.b32 {bits}, {amax};"));
        k.line(format!(
            "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("mov.b32 {other}, {other_bits};"));
        k.line(format!("max.NaN.f32 {amax}, {amax}, {other};"));
    }
    let da = fr(k);
    // 127.0; amax == 0 gives da = +0, and every element is then zero, whose code is zero below
    k.line(format!("div.rn.f32 {da}, {amax}, 0f42FE0000;"));
    let qs: Vec<Reg> = (0..8).map(|_| r(k)).collect();
    let (y, zero) = (fr(k), pr(k));
    let asum = r(k);
    k.line(format!("mov.u32 {asum}, 0;"));
    for (q, &v) in qs.iter().zip(xs) {
        k.line(format!("div.rn.f32 {y}, {v}, {da};"));
        k.line(format!("cvt.rni.s32.f32 {q}, {y};"));
        k.line(format!("max.s32 {q}, {q}, -127;"));
        k.line(format!("min.s32 {q}, {q}, 127;"));
        // a zero element (0 / 0 when da underflowed) is code zero
        k.line(format!("setp.eq.f32 {zero}, {v}, 0f00000000;"));
        k.line(format!("selp.b32 {q}, 0, {q}, {zero};"));
        k.line(format!("add.s32 {asum}, {asum}, {q};"));
    }
    for offset in [1, 2] {
        k.line(format!(
            "shfl.sync.bfly.b32 {other_bits}, {asum}, {offset}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("add.s32 {asum}, {asum}, {other_bits};"));
    }
    let (w0, w1, p01, p23) = (r(k), r(k), r(k), r(k));
    for (w, four) in [(w0, &qs[..4]), (w1, &qs[4..])] {
        k.line(format!("prmt.b32 {p01}, {}, {}, 0x0040;", four[0], four[1]));
        k.line(format!("prmt.b32 {p23}, {}, {}, 0x0040;", four[2], four[3]));
        k.line(format!("prmt.b32 {w}, {p01}, {p23}, 0x5410;"));
    }
    // xq + token * K + 64 (j / 2) + 16 t + 8 (j % 2)
    let dst = rd(k);
    let off = r(k);
    k.line(format!("mul.lo.u32 {off}, {token}, {kk};"));
    k.line(format!("shr.u32 {tmp}, {j}, 1;"));
    k.line(format!("mad.lo.u32 {off}, {tmp}, 64, {off};"));
    k.line(format!("mad.lo.u32 {off}, {t}, 16, {off};"));
    k.line(format!("and.b32 {tmp}, {j}, 1;"));
    k.line(format!("mad.lo.u32 {off}, {tmp}, 8, {off};"));
    k.line(format!("cvt.u64.u32 {dst}, {off};"));
    k.line(format!("add.u64 {dst}, {dst}, {xq};"));
    k.line(format!(
        "@{valid} st.global.v2.b32 [{dst}], {{{w0}, {w1}}};"
    ));
    let first = pr(k);
    k.line(format!("setp.eq.and.u32 {first}, {t}, 0, {valid};"));
    k.line(format!("mad.wide.u32 {dst}, {blk}, 4, {xd};"));
    k.line(format!("@{first} st.global.f32 [{dst}], {da};"));
    k.line(format!("mad.wide.u32 {dst}, {blk}, 4, {xa};"));
    k.line(format!("@{first} st.global.b32 [{dst}], {asum};"));
}

/// The `(row_tiles, groups)` of the product for `m` tokens on `target`: a decode step (`m <= 32`) one token tile of one group
/// up to 8 tokens, two up to 16 and four above, two row tiles a block up to eight tokens and four above; a prompt
/// pass 64 rows by 32 tokens a block (the fastest of the tilings measured on an RTX 3090,
/// `evidence/TF-P02-104/README.md`). On the GB10 a decode step of 17 to 32 tokens takes four row tiles and two token
/// groups (two token tiles of 16, the deeper ring of the narrower tile keeps more loads in flight on its 273 GB/s;
/// the same bits, every tiling of a product answers them: `the_q4k_product_is_the_definitions_bits_and_row_invariant` and its Q5_K and Q6_K siblings in `tests/sm86_kquant_gemm.rs`, which run every tiling of a product).
#[must_use]
pub const fn product_tiling(target: Target, m: u32) -> (u32, usize) {
    // the GB10's narrower tile reaches 32 tokens, every other card's 16
    let narrow_up_to = if matches!(target, Target::Sm121a) {
        32
    } else {
        16
    };
    if m <= 8 {
        (2, 1)
    } else if m <= narrow_up_to {
        (4, 2)
    } else {
        (4, 4)
    }
}

/// The launch of a K-quant product of `row_tiles` warps a block and `groups` token groups a warp for `K`, `N` and
/// `M`: block `(32 * row_tiles, 1, 1)`, grid `(ceil(M / (8 * groups)), ceil(N / (16 * row_tiles)), 1)`.
///
/// # Errors
/// [`KQuantShapeRefusal`] naming the violated part of the kernel's contract.
pub fn product_launch_config(
    k: u32,
    n: u32,
    m: u32,
    row_tiles: u32,
    groups: usize,
) -> Result<LaunchConfig, KQuantShapeRefusal> {
    if !matches!(row_tiles, 1 | 2 | 4 | 8) || !matches!(groups, 1 | 2 | 4 | 8) {
        return Err(KQuantShapeRefusal::BadTiling);
    }
    check_k(k)?;
    if n == 0 || !n.is_multiple_of(16) {
        return Err(KQuantShapeRefusal::NNotAMultipleOf16(n));
    }
    if m == 0 {
        return Err(KQuantShapeRefusal::NoTokens);
    }
    if u64::from(m) * u64::from(k) > 1 << 32 || u64::from(m) * u64::from(n) > 1 << 32 {
        return Err(KQuantShapeRefusal::IndexOverflow);
    }
    let row_blocks = (n / 16).div_ceil(row_tiles);
    if row_blocks > 65_535 {
        return Err(KQuantShapeRefusal::TooManyRowBlocks);
    }
    Ok(LaunchConfig {
        grid: [m.div_ceil(8 * groups as u32), row_blocks, 1],
        block: [32 * row_tiles, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Builds `kquant_q4k_gemm_r{row_tiles}_g{groups}` for `target`. Parameters `w, xq, xd, xa, out, k, n, m`: `w` the
/// [`repack_q4k`] weights, the activations of [`kquant_quantize_activations`], `out` `[M][N]` f32.
///
/// # Panics
/// For `row_tiles` not 1, 2, 4 or 8, or `groups` not 1, 2, 4 or 8.
///
/// # Errors
/// A builder error.
pub fn q4k_gemm(target: Target, row_tiles: u32, groups: usize) -> Result<PtxKernel, EmitError> {
    product(target, Format::Q4K, row_tiles, groups, ProductKind::Whole)
}

/// Builds `kquant_q4k_gemm_split_r{row_tiles}_g{groups}`: [`q4k_gemm`] over the rows of up to three matrices
/// repacked one after another (`n0`, `n1` and `n - n0 - n1` rows, each a multiple of 16), each output written to
/// its own `[M][rows]` buffer. Parameters `w, xq, xd, xa, out, out1, out2, k, n, m, n0, n1`; the launch of
/// [`product_launch_config`] for the `n` rows; every output the bits of the matrix's own product.
///
/// # Panics
/// As [`q4k_gemm`].
///
/// # Errors
/// A builder error.
pub fn q4k_gemm_split(
    target: Target,
    row_tiles: u32,
    groups: usize,
) -> Result<PtxKernel, EmitError> {
    product(target, Format::Q4K, row_tiles, groups, ProductKind::Split)
}

/// Builds `kquant_q5k_gemm_r{row_tiles}_g{groups}` for `target`: as [`q4k_gemm`] over [`repack_q5k`] weights.
///
/// # Panics
/// As [`q4k_gemm`].
///
/// # Errors
/// A builder error.
pub fn q5k_gemm(target: Target, row_tiles: u32, groups: usize) -> Result<PtxKernel, EmitError> {
    product(target, Format::Q5K, row_tiles, groups, ProductKind::Whole)
}

/// Builds `kquant_q5k_gemm_split_r{row_tiles}_g{groups}`: as [`q4k_gemm_split`] over [`repack_q5k`] weights.
///
/// # Panics
/// As [`q4k_gemm`].
///
/// # Errors
/// A builder error.
pub fn q5k_gemm_split(
    target: Target,
    row_tiles: u32,
    groups: usize,
) -> Result<PtxKernel, EmitError> {
    product(target, Format::Q5K, row_tiles, groups, ProductKind::Split)
}

/// Builds `kquant_q6k_gemm_split_r{row_tiles}_g{groups}`: as [`q4k_gemm_split`] over [`repack_q6k`] weights.
///
/// # Panics
/// As [`q4k_gemm`].
///
/// # Errors
/// A builder error.
pub fn q6k_gemm_split(
    target: Target,
    row_tiles: u32,
    groups: usize,
) -> Result<PtxKernel, EmitError> {
    product(target, Format::Q6K, row_tiles, groups, ProductKind::Split)
}

/// Builds `kquant_q6k_gemm_r{row_tiles}_g{groups}` for `target`: as [`q4k_gemm`] over [`repack_q6k`] weights (`xa`
/// is not read).
///
/// # Panics
/// As [`q4k_gemm`].
///
/// # Errors
/// A builder error.
pub fn q6k_gemm(target: Target, row_tiles: u32, groups: usize) -> Result<PtxKernel, EmitError> {
    product(target, Format::Q6K, row_tiles, groups, ProductKind::Whole)
}

/// Builds `kquant_{q4k,q6k}_gemm_window_r{row_tiles}_g{groups}` for `target`: [`q4k_gemm`] (`q6`: [`q6k_gemm`]) over a
/// window of a wider matrix's columns, `k` of them, whose tile rows hold `w_blocks` super-blocks each: `w` points at the
/// window's first super-block of tile 0 (`first_block * tile` bytes into the matrix), so row tile `t`'s super-block `b`
/// lies `(t * w_blocks + b) * tile` bytes past it. Parameters `w, xq, xd, xa, out, k, n, m, w_blocks`; the launch of
/// [`product_launch_config`]; the bits of the product of the window's columns as a matrix of its own.
///
/// # Panics
/// As [`q4k_gemm`].
///
/// # Errors
/// A builder error.
pub fn kquant_gemm_window(
    target: Target,
    q6: bool,
    row_tiles: u32,
    groups: usize,
) -> Result<PtxKernel, EmitError> {
    let fmt = if q6 { Format::Q6K } else { Format::Q4K };
    product(target, fmt, row_tiles, groups, ProductKind::Window)
}

/// **The bytes of one 16-row tile's super-block** of a repacked Q4_K (`q6`: Q6_K) matrix: a column window of
/// [`kquant_gemm_window`] begins `first_block` of them into its matrix.
#[must_use]
pub const fn tile_block_bytes(q6: bool) -> u32 {
    if q6 { KQ_Q6K_TILE } else { KQ_Q4K_TILE }
}

/// What a [`product`] writes and reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProductKind {
    /// One matrix into one output.
    Whole,
    /// Up to three matrices repacked one after another, each into its own output.
    Split,
    /// A window of a wider matrix's columns ([`kquant_gemm_window`]).
    Window,
    /// **A grouped product over a stack of experts** ([`q4k_gemm_grouped`]): a block takes one item of a work list, its
    /// weights that item's expert's (`split`: up to three matrices repacked one after another an expert, as
    /// [`ProductKind::Split`]), its tokens the item's sorted positions, each one's activations its own row's (`gather`:
    /// the row `order[position] / top_k` of the activations; otherwise the position's own).
    Grouped { split: bool, gather: bool },
}

impl ProductKind {
    const fn splits(self) -> bool {
        matches!(
            self,
            ProductKind::Split | ProductKind::Grouped { split: true, .. }
        )
    }
}

/// **The bytes a work list of a grouped product starts with** ([`q4k_gemm_grouped`]): word 0 the items' count, three
/// words of padding, then an item a 16 bytes, `[expert, first position, count, 0]`.
pub const GROUPED_WORK_HEADER_BYTES: u32 = 16;

/// Builds `kquant_q4k_gemm_grouped{_gather}{_split}_r{row_tiles}_g{groups}` for `target`: [`q4k_gemm`] (`split`:
/// [`q4k_gemm_split`]) over a stack of experts' matrices, each expert's `n` rows repacked by [`repack_q4k`] one after
/// another (an expert's `n / 16 * k / 256` tile records, so expert `e`'s first tile lies `e` times that many records
/// into `w`; repacking the whole stack as one matrix of `experts * n` rows gives the same bytes).
///
/// A block takes the item `%ctaid.x` of `work` (the layout of [`GROUPED_WORK_HEADER_BYTES`]; a block past the items'
/// count leaves at once): its expert's weights, and as its tokens the sorted positions `first .. first + count`
/// (`count` at most `8 * groups`). A position's activations are the row `order[position] / top_k` of `xq`, `xd` and
/// `xa` where `gather`, the position's own otherwise; its output is `out[position][row]` (`split`: in the part's own
/// buffer). Each output is computed by [`q4k_gemm`]'s chain of its own row and token, so it is the bits of the
/// ungrouped product of that expert's matrix and that row's activations.
///
/// Parameters `w, xq, xd, xa, out` (`split`: `out1, out2`), `work`, (`gather`: `order`), `k, n, m` (`m` the
/// positions), (`split`: `n0, n1`), (`gather`: `top_k`). The launch of [`product_launch_config`] for the `n` rows
/// with the grid's `x` the most items the list can hold.
///
/// # Panics
/// As [`q4k_gemm`].
///
/// # Errors
/// A builder error.
pub(crate) fn q4k_gemm_grouped(
    target: Target,
    row_tiles: u32,
    groups: usize,
    split: bool,
    gather: bool,
) -> Result<PtxKernel, EmitError> {
    product(
        target,
        Format::Q4K,
        row_tiles,
        groups,
        ProductKind::Grouped { split, gather },
    )
}

/// Builds `kquant_q40_gemm_r{row_tiles}_g{groups}` for `target`: the file's `Q4_0` weights against Gemma 4's activation
/// blocks, the bits of `q4_0_gemm`'s definition (the CPU Gemma 4 oracle's) at every tiling. Parameters `w, ws, xq, xr,
/// out, k, n, m`: `w` and `ws` the nibbles and the scales of [`super::q4_0_gemm::q4_0_split`], `xq` and `xr` the codes
/// and the records of `q4_0_gemm`'s quantisers, `out` `[M][N]` f32; `w`, `xq` and `xr` 16-byte aligned, `ws` 8-byte.
/// The launch of [`product_launch_config`].
///
/// # Panics
/// As [`q4k_gemm`].
///
/// # Errors
/// A builder error.
pub fn q40_gemm(target: Target, row_tiles: u32, groups: usize) -> Result<PtxKernel, EmitError> {
    product(target, Format::Q40, row_tiles, groups, ProductKind::Whole)
}

/// Builds `kquant_affine{bits}_gemm_r{row_tiles}_g{groups}` for `target`: an MLX affine matrix as the load packs it
/// (`q4_0_gemm::affine_gemv`'s weights: `w` the codes, `ws` a group word a 64 columns) against Gemma 4's activation
/// blocks, the bits of `q4_0_gemm::affine_gemv_reference` at every tiling, which the matrix-vector product answers too.
/// A block's exact `S = sum q x` is one `mma.m16n8k32.u8.s8` from zero (`|S| <= 32 * 255 * 127 < 2^24`, so its
/// conversion is exact), its term `x_scale * ((s * f32(S)) + (b * f32(sum x)))` added to the step in block order (`.rn`,
/// none fused). Parameters, layout and launch as [`q40_gemm`]'s, but `xr`'s code sums are read too.
///
/// # Panics
/// As [`q4k_gemm`], or a width of codes other than 4 or 8 bits.
///
/// # Errors
/// A builder error.
pub fn affine_gemm(
    target: Target,
    row_tiles: u32,
    groups: usize,
    bits: u32,
) -> Result<PtxKernel, EmitError> {
    let format = match bits {
        4 => Format::Affine4,
        8 => Format::Affine8,
        _ => panic!("an affine tile of 4- or 8-bit codes"),
    };
    product(target, format, row_tiles, groups, ProductKind::Whole)
}

/// Byte offsets within one stage buffer (a stage is half a super-block, 128 elements): activation fragments (`Q4_0`:
/// each token's codes row-major), activation scales (Q4_K `[da0, da1, A0, A1]`, Q6_K `[da0, da1]`, `Q4_0` eight rows of
/// [`q40_scale_row`] bytes, an affine format sixteen, its code sums past the scales), raw tiles; then the buffer's size
/// and the ring's depth (a prompt tile is compute-bound and takes two stages, so that more blocks share a
/// multiprocessor; a decode tile as many as fit, up to four, to keep loads in flight; a decode tile of the `Q4_0` road on
/// the GB10 up to sixteen, since a stage reads each row's 64 code bytes (an 8-bit affine row's 128) from row-major planes,
/// a row's length apart (2,688 bytes and more on Gemma 4 31B), and its LPDDR5x needs many of them in flight: 13 % faster
/// on the 31B's gate and up planes at 32 tokens, the affine tiles 18 % at 16 clients served,
/// `evidence/TF-P02-104/nvidia-gemma4-q4_0-decode-tiles-gb10-20261208.md`). A tile whose two stages do not fit 48 KiB
/// (Q6_K at eight row tiles and eight token groups) takes two stages of dynamic shared memory (the kernel's
/// `max_dynamic_shared_bytes`, which its launch passes).
const fn stage_layout(target: Target, format: Format, row_tiles: u32, groups: usize) -> [u32; 5] {
    let tokens = 8 * groups as u32;
    // an affine format's activation code sums lie in eight more rows, past the scales
    let scales = if matches!(format, Format::Q40) {
        8 * q40_scale_row(groups)
    } else if format.q40_road() {
        16 * q40_scale_row(groups)
    } else {
        tokens * 4 * if format.q6() { 4 } else { 8 }
    };
    let tile = format.tile().1;
    let codes = tokens * KQ_TOKEN_CODES;
    let weights = codes + scales;
    let size = weights + row_tiles * tile;
    let room = (KQ_SHARED_LIMIT - row_tiles * format.factor_bytes()) / size;
    let cap = if groups >= 4 {
        2
    } else if format.q40_road() && matches!(target, Target::Sm121a) {
        16
    } else {
        4
    };
    let depth = if room > cap {
        cap
    } else if room < 2 {
        2
    } else {
        room
    };
    [0, codes, weights, size, depth]
}

/// **The row tiles a warp of a block multiplies at once**, by measurement: one, with all the block's token groups, or two, with
/// half of them. The block, its shared memory and its bits are the same; a warp of two reads an activation fragment once for
/// both tiles, a third less of the shared memory a lane. RTX 3090 at 250 W, 256 tokens, eight row tiles by eight token
/// groups: Q4_K 17408 x 5120 671 -> 632 us; Q6_K 5120 x 17408 749 against 742 us and, short of the power limit, 474
/// against 520 us, so it stays at one. GB10, Q4_K: eight by eight 571 -> 554 us at 17408 x 5120, four by four 591 -> 555 us
/// there and 607 -> 573 us at 5120 x 17408, where it passes eight by eight (621 us); Q6_K 712 against 759 to 805 us, one.
/// No other card has measured it.
const fn warp_tiles(target: Target, fmt: Format, row_tiles: u32, groups: usize) -> u32 {
    match (target, fmt, row_tiles, groups) {
        (Target::Sm86, Format::Q4K, 8, 8)
        | (Target::Sm121a, Format::Q4K, 4, 4)
        | (Target::Sm121a, Format::Q4K, 8, 8) => 2,
        _ => 1,
    }
}

#[allow(clippy::too_many_lines)]
fn product(
    target: Target,
    fmt: Format,
    rt: u32,
    groups: usize,
    kind: ProductKind,
) -> Result<PtxKernel, EmitError> {
    let tall = warp_tiles(target, fmt, rt, groups);
    // the token groups a warp computes, of the block's
    let own = groups / tall as usize;
    let split = kind.splits();
    let window = kind == ProductKind::Window;
    let grouped = match kind {
        ProductKind::Grouped { gather, .. } => Some(gather),
        _ => None,
    };
    let q6 = fmt.q6();
    let q40 = fmt.q40_road();
    let affine = q40 && fmt != Format::Q40;
    // a weight row of a stage: its code bytes, then its scale bytes
    let (q_row, code_bytes) = (fmt.q40_row(), fmt.q40_row() - 16);
    assert!(
        !(q40 && kind != ProductKind::Whole),
        "no split or window Q4_0 product"
    );
    assert!(matches!(rt, 1 | 2 | 4 | 8), "1, 2, 4 or 8 row tiles");
    assert!(matches!(groups, 1 | 2 | 4 | 8), "1, 2, 4 or 8 token groups");
    let g_count = groups as u32;
    let tokens = 8 * g_count;
    let threads = 32 * rt;
    let [act_off, scale_off, w_off, buffer, depth] = stage_layout(target, fmt, rt, groups);
    assert!(depth >= 2, "two stages fit the shared memory");
    let (tile_bytes, half0) = fmt.tile();
    let half1 = tile_bytes - half0;
    let fact_base = depth * buffer;
    let format = fmt.name();
    let named = match kind {
        ProductKind::Whole => "",
        ProductKind::Split => "_split",
        ProductKind::Window => "_window",
        ProductKind::Grouped {
            split: false,
            gather: false,
        } => "_grouped",
        ProductKind::Grouped {
            split: false,
            gather: true,
        } => "_grouped_gather",
        ProductKind::Grouped {
            split: true,
            gather: false,
        } => "_grouped_split",
        ProductKind::Grouped {
            split: true,
            gather: true,
        } => "_grouped_gather_split",
    };
    let mut k = KernelBuilder::new(
        target,
        &format!("kquant_{format}_gemm{named}_r{rt}_g{groups}"),
    )?;
    k.exact_block([threads, 1, 1])?;
    let shared = fact_base + rt * fmt.factor_bytes();
    if shared > KQ_SHARED_LIMIT {
        k.shared(0, shared);
    } else {
        k.shared(shared, 0);
    }
    let outputs: &[&str] = if split {
        &["out", "out1", "out2"]
    } else {
        &["out"]
    };
    // `Q4_0` reads its weights' scales (`ws`) where the K-quants read the activation scales (`xd`), and its activations'
    // records (`xr`) where they read the code sums (`xa`)
    let inputs = if q40 {
        ["w", "ws", "xq", "xr"]
    } else {
        ["w", "xq", "xd", "xa"]
    };
    let (scales_in, sums_in) = if q40 { ("ws", "xr") } else { ("xd", "xa") };
    for name in inputs.iter().chain(outputs) {
        k.param(name, ArgKind::Ptr)?;
    }
    if let Some(gather) = grouped {
        k.param("work", ArgKind::Ptr)?;
        if gather {
            k.param("order", ArgKind::Ptr)?;
        }
    }
    let sizes: &[&str] = match kind {
        ProductKind::Whole | ProductKind::Grouped { split: false, .. } => &["k", "n", "m"],
        ProductKind::Split | ProductKind::Grouped { split: true, .. } => {
            &["k", "n", "m", "n0", "n1"]
        }
        ProductKind::Window => &["k", "n", "m", "w_blocks"],
    };
    for name in sizes {
        k.param(name, ArgKind::U32)?;
    }
    if grouped == Some(true) {
        k.param("top_k", ArgKind::U32)?;
    }
    let (w, xq) = (k.ld_param("w")?, k.ld_param("xq")?);
    let (xd, xa, out) = (
        k.ld_param(scales_in)?,
        k.ld_param(sums_in)?,
        k.ld_param("out")?,
    );
    let split_outputs = if split {
        Some((
            k.ld_param("out1")?,
            k.ld_param("out2")?,
            k.ld_param("n0")?,
            k.ld_param("n1")?,
        ))
    } else {
        None
    };
    let (kk, n, m) = (k.ld_param("k")?, k.ld_param("n")?, k.ld_param("m")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);

    let (tid, warp, lane, g, t) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {g}, {lane}, 2;"));
    k.line(format!("and.b32 {t}, {lane}, 3;"));
    let (nb, nst, kb, ntiles, tile, tilec, tok_base, one_less, tmp, tmp2) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let live = pr(&mut k);
    k.line(format!("shr.u32 {nb}, {kk}, 8;"));
    k.line(format!("shr.u32 {nst}, {kk}, 7;"));
    k.line(format!("shr.u32 {kb}, {kk}, 5;"));
    k.line(format!("shr.u32 {ntiles}, {n}, 4;"));
    // the rows of the activations a token's position reads (`gather`: through `order`)
    let mut gathered: Option<(Reg, Reg)> = None;
    if let Some(gather) = grouped {
        // the block's work item: its expert's weights, its positions as the tokens, `m` the end of its positions
        let work = k.ld_param("work")?;
        let (items, expert, first, count, pad) =
            (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        let (past, item, expert_off, wide) = (pr(&mut k), rd(&mut k), rd(&mut k), rd(&mut k));
        k.line(format!("ld.global.u32 {items}, [{work}];"));
        k.line(format!("mov.u32 {tmp}, %ctaid.x;"));
        k.line(format!("setp.ge.u32 {past}, {tmp}, {items};"));
        k.line(format!("@{past} ret;"));
        k.line(format!("mad.wide.u32 {item}, {tmp}, 16, {work};"));
        k.line(format!(
            "ld.global.v4.u32 {{{expert}, {first}, {count}, {pad}}}, [{item}+{GROUPED_WORK_HEADER_BYTES}];"
        ));
        k.line(format!("mov.u32 {tok_base}, {first};"));
        k.line(format!("add.u32 {m}, {first}, {count};"));
        // expert e's tiles: e * (n / 16) * (k / 256) records of a tile's super-block
        k.line(format!("mul.lo.u32 {tmp}, {ntiles}, {nb};"));
        k.line(format!("mul.wide.u32 {expert_off}, {tmp}, {tile_bytes};"));
        k.line(format!("cvt.u64.u32 {wide}, {expert};"));
        k.line(format!("mul.lo.u64 {expert_off}, {expert_off}, {wide};"));
        k.line(format!("add.u64 {w}, {w}, {expert_off};"));
        if gather {
            gathered = Some((k.ld_param("order")?, k.ld_param("top_k")?));
        }
    } else {
        k.line(format!("mov.u32 {tmp}, %ctaid.x;"));
        k.line(format!("mul.lo.u32 {tok_base}, {tmp}, {tokens};"));
    }
    // `row = order[position] / top_k` of a clamped position `tokc`, where the product gathers (else `tokc` itself)
    let row_of = |k: &mut KernelBuilder, tokc: Reg| -> Reg {
        let Some((order, top_k)) = gathered else {
            return tokc;
        };
        let (at, row) = (k.reg(RegClass::B64), k.reg(RegClass::B32));
        k.line(format!("mad.wide.u32 {at}, {tokc}, 4, {order};"));
        k.line(format!("ld.global.nc.u32 {row}, [{at}];"));
        k.line(format!("div.u32 {row}, {row}, {top_k};"));
        row
    };
    k.line(format!("mov.u32 {tmp}, %ctaid.y;"));
    k.line(format!("mad.lo.u32 {tile}, {tmp}, {rt}, {warp};"));
    k.line(format!("sub.u32 {one_less}, {m}, 1;"));
    // a warp past the last tile copies and computes the last one and stores nothing
    k.line(format!("setp.lt.u32 {live}, {tile}, {ntiles};"));
    k.line(format!("sub.u32 {tmp}, {ntiles}, 1;"));
    k.line(format!("min.u32 {tilec}, {tile}, {tmp};"));
    let sbase = r(&mut k);
    k.line(format!("mov.u32 {sbase}, smem;"));

    // The copies a thread queues for a stage, with their sources advanced a stage at a time: the warp's own
    // tile (chunk `lane + 32 i` of the half), and its share of the token tile's activation fragments.
    let w_src = rd(&mut k);
    if q40 {
        // `Q4_0`: the lane's 16 bytes `lane % 4` of the codes of row `lane / 4` of the tile (and of row `lane / 4 + 8`)
        k.line(format!("mad.lo.u32 {tmp}, {tilec}, 16, 0;"));
        k.line(format!("shr.u32 {tmp2}, {lane}, 2;"));
        k.line(format!("add.u32 {tmp}, {tmp}, {tmp2};"));
        // a row's bytes: `K / 2` nibble pairs, or `K` codes
        if fmt == Format::Affine8 {
            k.line(format!("mov.u32 {tmp2}, {kk};"));
        } else {
            k.line(format!("shr.u32 {tmp2}, {kk}, 1;"));
        }
        k.line(format!("mul.wide.u32 {w_src}, {tmp}, {tmp2};"));
        k.line(format!("add.u64 {w_src}, {w_src}, {w};"));
    } else {
        // a window's tile rows are its matrix's, `w_blocks` super-blocks each
        let row_blocks = if window { k.ld_param("w_blocks")? } else { nb };
        k.line(format!("mul.lo.u32 {tmp}, {tilec}, {row_blocks};"));
        k.line(format!("mul.wide.u32 {w_src}, {tmp}, {tile_bytes};"));
        k.line(format!("add.u64 {w_src}, {w_src}, {w};"));
    }
    let off64 = rd(&mut k);
    if q40 {
        k.line(format!("and.b32 {tmp}, {lane}, 3;"));
        k.line(format!("mul.wide.u32 {off64}, {tmp}, 16;"));
    } else {
        k.line(format!("mul.wide.u32 {off64}, {lane}, 16;"));
    }
    k.line(format!("add.u64 {w_src}, {w_src}, {off64};"));
    let w_dst = r(&mut k);
    k.line(format!("mad.lo.u32 {w_dst}, {warp}, {half0}, {w_off};"));
    if q40 {
        k.line(format!("shr.u32 {tmp}, {lane}, 2;"));
        k.line(format!("mad.lo.u32 {w_dst}, {tmp}, {q_row}, {w_dst};"));
        k.line(format!("and.b32 {tmp}, {lane}, 3;"));
        k.line(format!("mad.lo.u32 {w_dst}, {tmp}, 16, {w_dst};"));
    } else {
        k.line(format!("mad.lo.u32 {w_dst}, {lane}, 16, {w_dst};"));
    }
    let w_rounds = (half0 / 16).div_ceil(32);
    // `Q4_0`'s other copies of a warp's tile: row `lane / 4 + 8`'s codes (eight rows' codes past the lane's), and the
    // four `f16` scales of row `lane` of the stage (lanes 0..15), at its row's byte 64
    let q40_copies = q40.then(|| {
        let (row8, s_src, s_dst, s_ok) = (rd(&mut k), rd(&mut k), r(&mut k), pr(&mut k));
        k.line(format!(
            "mul.wide.u32 {row8}, {kk}, {};",
            if fmt == Format::Affine8 { 8 } else { 4 }
        ));
        k.line(format!("setp.lt.u32 {s_ok}, {lane}, 16;"));
        k.line(format!("min.u32 {tmp}, {lane}, 15;"));
        k.line(format!("mad.lo.u32 {tmp2}, {tilec}, 16, {tmp};"));
        k.line(format!("mul.lo.u32 {tmp2}, {tmp2}, {kb};"));
        k.line(format!("mad.wide.u32 {s_src}, {tmp2}, 2, {xd};"));
        k.line(format!("mad.lo.u32 {s_dst}, {warp}, {half0}, {w_off};"));
        k.line(format!("mad.lo.u32 {s_dst}, {tmp}, {q_row}, {s_dst};"));
        k.line(format!("add.u32 {s_dst}, {s_dst}, {code_bytes};"));
        (row8, s_src, s_dst, s_ok)
    });
    let mut act = Vec::new();
    for h in 0..(tokens * 8).div_ceil(threads) {
        let (ch, tok, piece, tokc, dst) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        let (src, ok) = (rd(&mut k), pr(&mut k));
        k.line(format!("add.u32 {ch}, {tid}, {};", threads * h));
        k.line(format!("shr.u32 {tok}, {ch}, 3;"));
        k.line(format!("and.b32 {piece}, {ch}, 7;"));
        k.line(format!("add.u32 {tokc}, {tok_base}, {tok};"));
        // only the fragments of tokens below M are copied; a slot of a later token holds what it held
        k.line(format!("setp.lt.u32 {ok}, {tokc}, {m};"));
        k.line(format!("setp.lt.and.u32 {ok}, {ch}, {}, {ok};", tokens * 8));
        k.line(format!("min.u32 {tokc}, {tokc}, {one_less};"));
        let row = row_of(&mut k, tokc);
        k.line(format!("mul.wide.u32 {src}, {row}, {kk};"));
        k.line(format!("add.u64 {src}, {src}, {xq};"));
        k.line(format!("mul.wide.u32 {off64}, {piece}, 16;"));
        k.line(format!("add.u64 {src}, {src}, {off64};"));
        if q40 {
            // `Q4_0`'s codes row-major: token `tok`'s piece at `128 tok + 16 (piece ^ (tok % 8))`
            k.line(format!("and.b32 {tmp}, {tok}, 7;"));
            k.line(format!("xor.b32 {tmp}, {tmp}, {piece};"));
            k.line(format!("shl.b32 {dst}, {tok}, 7;"));
            k.line(format!("mad.lo.u32 {dst}, {tmp}, 16, {dst};"));
        } else {
            k.line(format!("shr.u32 {tmp}, {piece}, 2;"));
            k.line(format!("mad.lo.u32 {tmp}, {tmp}, {tokens}, {tok};"));
            k.line(format!("shl.b32 {dst}, {tmp}, 6;"));
            k.line(format!("and.b32 {tmp}, {piece}, 3;"));
            k.line(format!("mad.lo.u32 {dst}, {tmp}, 16, {dst};"));
        }
        k.line(format!("add.u32 {dst}, {dst}, {act_off};"));
        act.push((src, dst, ok));
    }
    // The activation scales a thread loads, converts and stores for a stage: value v = (token, block j). `Q4_0`'s are the
    // first words of the blocks' eight-byte records, which the stage's copies place in the rows of [`q40_scale_row`].
    let scale_words = if q6 { 8 } else { 16 };
    let record = if q40 { BLOCK_RECORD_BYTES } else { 4 };
    let mut scales = Vec::new();
    for h in 0..(tokens * 4).div_ceil(threads) {
        let (v, tok, j, tokc, dst) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        let (src, ok) = (rd(&mut k), pr(&mut k));
        k.line(format!("add.u32 {v}, {tid}, {};", threads * h));
        k.line(format!("setp.lt.u32 {ok}, {v}, {};", tokens * 4));
        k.line(format!("min.u32 {v}, {v}, {};", tokens * 4 - 1));
        k.line(format!("shr.u32 {tok}, {v}, 2;"));
        k.line(format!("and.b32 {j}, {v}, 3;"));
        k.line(format!("add.u32 {tokc}, {tok_base}, {tok};"));
        k.line(format!("min.u32 {tokc}, {tokc}, {one_less};"));
        let row = row_of(&mut k, tokc);
        k.line(format!("mad.lo.u32 {tmp}, {row}, {kb}, {j};"));
        k.line(format!("mul.wide.u32 {src}, {tmp}, {record};"));
        if q40 {
            // shared: row (j / 2) * 4 + (tok % 8) / 2 of [`q40_scale_row`] bytes, then 16 (tok / 8) + 8 (j % 2) + 4 (tok % 2)
            k.line(format!("shr.u32 {tmp}, {j}, 1;"));
            k.line(format!("and.b32 {tmp2}, {tok}, 7;"));
            k.line(format!("shr.u32 {tmp2}, {tmp2}, 1;"));
            k.line(format!("mad.lo.u32 {tmp}, {tmp}, 4, {tmp2};"));
            k.line(format!(
                "mul.lo.u32 {dst}, {tmp}, {};",
                q40_scale_row(groups)
            ));
            k.line(format!("shr.u32 {tmp}, {tok}, 3;"));
            k.line(format!("mad.lo.u32 {dst}, {tmp}, 16, {dst};"));
            k.line(format!("and.b32 {tmp}, {j}, 1;"));
            k.line(format!("mad.lo.u32 {dst}, {tmp}, 8, {dst};"));
            k.line(format!("and.b32 {tmp}, {tok}, 1;"));
            k.line(format!("mad.lo.u32 {dst}, {tmp}, 4, {dst};"));
        } else {
            // shared: ((j * groups + tok / 8) * 4 + (tok % 8) / 2) * words + (tok % 2) * record
            k.line(format!("shr.u32 {tmp}, {tok}, 3;"));
            k.line(format!("mad.lo.u32 {tmp}, {j}, {g_count}, {tmp};"));
            k.line(format!("and.b32 {tmp2}, {tok}, 7;"));
            k.line(format!("shr.u32 {tmp2}, {tmp2}, 1;"));
            k.line(format!("mad.lo.u32 {tmp}, {tmp}, 4, {tmp2};"));
            k.line(format!("mul.lo.u32 {dst}, {tmp}, {scale_words};"));
            k.line(format!("and.b32 {tmp2}, {tok}, 1;"));
            k.line(format!("mad.lo.u32 {dst}, {tmp2}, {record}, {dst};"));
        }
        k.line(format!("add.u32 {dst}, {dst}, {scale_off};"));
        let (dv, av) = (fr(&mut k), r(&mut k));
        scales.push((src, dst, ok, dv, av));
    }

    let at = r(&mut k);
    let (ib, cb) = (r(&mut k), r(&mut k));
    // the half of a super-block the next queued stage is (0 or 1), and the half being computed
    let (ih, chh) = (r(&mut k), r(&mut k));
    k.line(format!("mov.u32 {ih}, 0;"));
    k.line(format!("mov.u32 {chh}, 0;"));
    // Queues the stage the pointers stand at into the buffer at `buf` (under `guard`) and advances the pointers.
    let issue = |k: &mut KernelBuilder, guard: Reg, buf: Reg| {
        if let Some((row8, s_src, s_dst, s_ok)) = q40_copies {
            // `Q4_0`: the lane's two code pieces and a scale row of the warp's tile, and the thread's activation scales
            let (p, both) = (k.reg(RegClass::B64), k.reg(RegClass::Pred));
            k.line(format!("add.u32 {at}, {buf}, {w_dst};"));
            k.line(format!("add.u64 {p}, {w_src}, {row8};"));
            // a row's 64 code bytes are four pieces, an 8-bit row's 128 eight: a lane copies piece `lane % 4` (and
            // `lane % 4 + 4`) of its two rows
            for piece in (0..code_bytes).step_by(64) {
                k.line(format!(
                    "@{guard} cp.async.cg.shared.global [{at}+{piece}], [{w_src}+{piece}], 16;"
                ));
                k.line(format!(
                    "@{guard} cp.async.cg.shared.global [{at}+{}], [{p}+{piece}], 16;",
                    8 * q_row + piece
                ));
            }
            k.line(format!("and.pred {both}, {guard}, {s_ok};"));
            k.line(format!("add.u32 {at}, {buf}, {s_dst};"));
            k.line(format!(
                "@{both} cp.async.ca.shared.global [{at}], [{s_src}], 8;"
            ));
            k.line(format!("add.u64 {w_src}, {w_src}, {code_bytes};"));
            k.line(format!("add.u64 {s_src}, {s_src}, 8;"));
            for &(src, dst, ok, _, _) in &scales {
                // a record's scale, its first word
                k.line(format!("and.pred {both}, {guard}, {ok};"));
                k.line(format!("add.u32 {at}, {buf}, {dst};"));
                k.line(format!("add.u64 {p}, {src}, {xa};"));
                k.line(format!(
                    "@{both} cp.async.ca.shared.global [{at}], [{p}], 4;"
                ));
                if affine {
                    // and its code sum, the second word, eight rows past
                    k.line(format!(
                        "@{both} cp.async.ca.shared.global [{at}+{}], [{p}+4], 4;",
                        8 * q40_scale_row(groups)
                    ));
                }
                k.line(format!("add.u64 {src}, {src}, {};", 4 * BLOCK_RECORD_BYTES));
            }
        } else {
            let (first, count, step, chunk) = (
                k.reg(RegClass::Pred),
                k.reg(RegClass::B32),
                k.reg(RegClass::B32),
                k.reg(RegClass::B32),
            );
            k.line(format!("setp.eq.u32 {first}, {ih}, 0;"));
            k.line(format!(
                "selp.b32 {count}, {}, {}, {first};",
                half0 / 16,
                half1 / 16
            ));
            k.line(format!("add.u32 {at}, {buf}, {w_dst};"));
            for i in 0..w_rounds {
                let both = k.reg(RegClass::Pred);
                k.line(format!("add.u32 {chunk}, {lane}, {};", 32 * i));
                k.line(format!(
                    "setp.lt.and.u32 {both}, {chunk}, {count}, {guard};"
                ));
                k.line(format!(
                    "@{both} cp.async.cg.shared.global [{at}+{}], [{w_src}+{}], 16;",
                    512 * i,
                    512 * i
                ));
            }
            let step64 = k.reg(RegClass::B64);
            k.line(format!("selp.b32 {step}, {half0}, {half1}, {first};"));
            k.line(format!("cvt.u64.u32 {step64}, {step};"));
            k.line(format!("add.u64 {w_src}, {w_src}, {step64};"));
            k.line(format!("xor.b32 {ih}, {ih}, 1;"));
        }
        for &(src, dst, ok) in &act {
            let both = k.reg(RegClass::Pred);
            k.line(format!("and.pred {both}, {guard}, {ok};"));
            k.line(format!("add.u32 {at}, {buf}, {dst};"));
            k.line(format!(
                "@{both} cp.async.cg.shared.global [{at}], [{src}], 16;"
            ));
            k.line(format!("add.u64 {src}, {src}, 128;"));
        }
        k.line("cp.async.commit_group;");
    };
    // Loads the activation scales of the stage the scale pointers stand at (under `guard`; `Q4_0`'s are copied by `issue`).
    let load_scales = |k: &mut KernelBuilder, guard: Reg| {
        if q40 {
            return;
        }
        for &(src, _, _, dv, av) in &scales {
            let p = k.reg(RegClass::B64);
            k.line(format!("add.u64 {p}, {src}, {xd};"));
            k.line(format!("@{guard} ld.global.nc.f32 {dv}, [{p}];"));
            if !q6 {
                k.line(format!("add.u64 {p}, {src}, {xa};"));
                k.line(format!("@{guard} ld.global.nc.b32 {av}, [{p}];"));
            }
            k.line(format!("add.u64 {src}, {src}, 16;"));
        }
    };
    // Stores the loaded scales (asum as its exact f32) into the buffer at `buf`.
    let store_scales = |k: &mut KernelBuilder, guard: Reg, buf: Reg| {
        if q40 {
            return;
        }
        for &(_, dst, ok, dv, av) in &scales {
            let both = k.reg(RegClass::Pred);
            k.line(format!("and.pred {both}, {guard}, {ok};"));
            k.line(format!("add.u32 {at}, {buf}, {dst};"));
            k.line(format!("@{both} st.shared.f32 [{at}], {dv};"));
            if !q6 {
                let af = k.reg(RegClass::F32);
                k.line(format!("cvt.rn.f32.s32 {af}, {av};"));
                k.line(format!("@{both} st.shared.f32 [{at}+8], {af};"));
            }
        }
    };

    // Prologue: stages 0 .. depth - 2.
    let guard = pr(&mut k);
    for s in 0..depth - 1 {
        k.line(format!("setp.lt.u32 {guard}, {s}, {nst};"));
        k.line(format!("add.u32 {ib}, {sbase}, {};", s * buffer));
        issue(&mut k, guard, ib);
        load_scales(&mut k, guard);
        store_scales(&mut k, guard, ib);
    }
    // the ring's offsets (from `smem`) of the buffer the next stage is queued into and of the one computed
    let (ibo, cbo) = (r(&mut k), r(&mut k));
    k.line(format!("mov.u32 {ibo}, {};", (depth - 1) * buffer));
    k.line(format!("mov.u32 {cbo}, 0;"));

    let acc: Vec<[Reg; 4]> = (0..groups)
        .map(|_| [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)])
        .collect();
    // `Q4_0`: `acc` holds each output's total, `steps` the sum of its current super-block's blocks
    let steps: Vec<[Reg; 4]> = if q40 {
        (0..groups)
            .map(|_| [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)])
            .collect()
    } else {
        Vec::new()
    };
    for a in acc.iter().chain(&steps) {
        for reg in a {
            k.line(format!("mov.b32 {reg}, 0f00000000;"));
        }
    }
    let consts = |k: &mut KernelBuilder, value: &str| {
        let reg = k.reg(RegClass::B32);
        k.line(format!("mov.b32 {reg}, {value};"));
        reg
    };
    let exp23 = consts(&mut k, KQ_EXP23);
    let magic = [0; 4].map(|_| consts(&mut k, KQ_SUM_BIAS));
    let magic6 = [0; 4].map(|_| consts(&mut k, "0x4a400000"));
    let nib_mask = consts(&mut k, "0x3c3c3c3c");
    let q40_bias = q40.then(|| [0; 4].map(|_| consts(&mut k, Q40_BIAS)));
    // the warp's factor area, where this lane writes (row rho = lane / 2, half s = lane % 2) and reads (row g)
    let (fa, fa_w, fa_r, rho, s) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!(
        "mad.lo.u32 {fa}, {warp}, {KQ_FACTOR_BYTES}, {fact_base};"
    ));
    k.line(format!("add.u32 {fa}, {fa}, {sbase};"));
    k.line(format!("shr.u32 {rho}, {lane}, 1;"));
    k.line(format!("and.b32 {s}, {lane}, 1;"));
    let odd = pr(&mut k);
    k.line(format!("setp.ne.u32 {odd}, {s}, 0;"));
    if q6 {
        // [(4s + i) * 8 + rho % 8] * 8 + (rho / 8) * 4; reads [k * 8 + g] * 8
        k.line(format!("and.b32 {tmp}, {rho}, 7;"));
        k.line(format!("mad.lo.u32 {tmp}, {s}, 32, {tmp};"));
        k.line(format!("shr.u32 {tmp2}, {rho}, 3;"));
        k.line(format!("shl.b32 {tmp2}, {tmp2}, 2;"));
        k.line(format!("mad.lo.u32 {fa_w}, {tmp}, 8, {tmp2};"));
        k.line(format!("mad.lo.u32 {fa_r}, {g}, 8, {fa};"));
    } else {
        // [(i * 8 + rho % 8) * 4 + 2s + rho / 8] * 4; reads [jl * 8 + g] * 16
        k.line(format!("and.b32 {tmp}, {rho}, 7;"));
        k.line(format!("shr.u32 {tmp2}, {rho}, 3;"));
        k.line(format!("mad.lo.u32 {tmp2}, {s}, 2, {tmp2};"));
        k.line(format!("mad.lo.u32 {tmp}, {tmp}, 4, {tmp2};"));
        k.line(format!("shl.b32 {fa_w}, {tmp}, 2;"));
        k.line(format!("mad.lo.u32 {fa_r}, {g}, 16, {fa};"));
    }
    k.line(format!("add.u32 {fa_w}, {fa_w}, {fa};"));
    // where a lane reads its tile, its B fragments and its activation scales within a buffer
    let (w_rd, b_rd, s_rd, row_rd, d_rd) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("mad.lo.u32 {w_rd}, {warp}, {half0}, {w_off};"));
    if q40 {
        // `Q4_0`: row g's scales; the row the lane gives the tile's `ldmatrix` (row `lane % 16`, block `lane / 16` of a
        // pair); and the token row the lane gives a group's `ldmatrix` (token `lane % 8`, piece `lane / 8` of a pair's
        // four, swizzled by the token) for the first pair of blocks (`b_rd`) and the second (`d_rd`)
        k.line(format!("mad.lo.u32 {row_rd}, {g}, {q_row}, {w_rd};"));
        k.line(format!("add.u32 {row_rd}, {row_rd}, {code_bytes};"));
        k.line(format!("and.b32 {tmp}, {lane}, 15;"));
        k.line(format!("mad.lo.u32 {w_rd}, {tmp}, {q_row}, {w_rd};"));
        k.line(format!("shr.u32 {tmp}, {lane}, 4;"));
        k.line(format!("mad.lo.u32 {w_rd}, {tmp}, 16, {w_rd};"));
        k.line(format!("and.b32 {tmp}, {lane}, 7;"));
        k.line(format!("shr.u32 {tmp2}, {lane}, 3;"));
        k.line(format!("xor.b32 {tmp2}, {tmp2}, {tmp};"));
        k.line(format!("shl.b32 {tmp}, {tmp}, 7;"));
        k.line(format!("add.u32 {tmp}, {tmp}, {act_off};"));
        k.line(format!("mad.lo.u32 {b_rd}, {tmp2}, 16, {tmp};"));
        k.line(format!("xor.b32 {tmp2}, {tmp2}, 4;"));
        k.line(format!("mad.lo.u32 {d_rd}, {tmp2}, 16, {tmp};"));
    } else {
        k.line(format!("mad.lo.u32 {d_rd}, {rho}, 2, {w_rd};"));
        if q6 {
            // row rho's scale bytes of the half, then (half 0) its d
            k.line(format!("mad.lo.u32 {row_rd}, {rho}, 8, {w_rd};"));
            k.line(format!("mad.lo.u32 {row_rd}, {s}, 4, {row_rd};"));
        } else {
            // row rho's header (half 0)
            k.line(format!("mad.lo.u32 {row_rd}, {rho}, 16, {w_rd};"));
        }
        k.line(format!("mad.lo.u32 {w_rd}, {lane}, 16, {w_rd};"));
        k.line(format!("mad.lo.u32 {b_rd}, {g}, 64, {act_off};"));
        k.line(format!("mad.lo.u32 {b_rd}, {t}, 16, {b_rd};"));
    }
    let scale_row = if q40 {
        q40_scale_row(groups)
    } else {
        scale_words
    };
    k.line(format!("mad.lo.u32 {s_rd}, {t}, {scale_row}, {scale_off};"));
    if tall == 2 {
        // the warp's tiles are its pair's, each copied and its factors decoded by one warp of the pair; its token groups the
        // half of the block's that its place in the pair names
        let (pair, part) = (r(&mut k), r(&mut k));
        k.line(format!("and.b32 {pair}, {warp}, 0xfffffffe;"));
        k.line(format!("and.b32 {part}, {warp}, 1;"));
        k.line(format!("mad.lo.u32 {w_rd}, {pair}, {half0}, {w_off};"));
        k.line(format!("mad.lo.u32 {w_rd}, {lane}, 16, {w_rd};"));
        k.line(format!(
            "mad.lo.u32 {fa_r}, {pair}, {KQ_FACTOR_BYTES}, {fact_base};"
        ));
        k.line(format!("add.u32 {fa_r}, {fa_r}, {sbase};"));
        // a row's factors of a sub-block: Q4_K and Q5_K two of a scale and two of a minimum, Q6_K two of a scale
        let row_factors = if q6 { 8 } else { 16 };
        k.line(format!("mad.lo.u32 {fa_r}, {g}, {row_factors}, {fa_r};"));
        k.line(format!("mad.lo.u32 {b_rd}, {part}, {}, {b_rd};", 512 * own));
        k.line(format!(
            "mad.lo.u32 {s_rd}, {part}, {}, {s_rd};",
            4 * scale_words as usize * own
        ));
    }
    // what a lane keeps of a super-block's half 0 for its half 1: row rho's header (Q4_K) or d (Q6_K)
    let hdr = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
    let d16 = k.reg(RegClass::B16);

    let (i_reg, more, first) = (r(&mut k), pr(&mut k), pr(&mut k));
    k.line(format!("mov.u32 {i_reg}, 0;"));
    k.label("STAGE")?;
    if let Some(bias) = &q40_bias {
        // `Q4_0`: a turn is a super-block, the stages of its two halves in turn; then each total takes its step and the
        // step starts again from +0 (`K` is a whole number of super-blocks)
        for _ in 0..2 {
            k.line(format!("cp.async.wait_group {};", depth - 2));
            k.line("bar.sync 0;");
            k.line(format!("add.u32 {tmp}, {i_reg}, {};", depth - 1));
            k.line(format!("setp.lt.u32 {more}, {tmp}, {nst};"));
            k.line(format!("add.u32 {ib}, {sbase}, {ibo};"));
            k.line(format!("add.u32 {cb}, {sbase}, {cbo};"));
            issue(&mut k, more, ib);
            let [wa, ra, ba, ba1, sa] = [0; 5].map(|_| r(&mut k));
            for (reg, offset) in [
                (wa, w_rd),
                (ra, row_rd),
                (ba, b_rd),
                (ba1, d_rd),
                (sa, s_rd),
            ] {
                k.line(format!("add.u32 {reg}, {cb}, {offset};"));
            }
            q40_half(&mut k, fmt, [wa, ra, ba, ba1, sa], &steps, bias)?;
            let wrap = pr(&mut k);
            for reg in [ibo, cbo] {
                k.line(format!("add.u32 {reg}, {reg}, {buffer};"));
                k.line(format!("setp.ge.u32 {wrap}, {reg}, {};", depth * buffer));
                k.line(format!("sub.u32 {tmp}, {reg}, {};", depth * buffer));
                k.line(format!("selp.b32 {reg}, {tmp}, {reg}, {wrap};"));
            }
            k.line(format!("add.u32 {i_reg}, {i_reg}, 1;"));
        }
        for (step, total) in steps.iter().flatten().zip(acc.iter().flatten()) {
            k.line(format!("add.rn.f32 {total}, {total}, {step};"));
            k.line(format!("mov.b32 {step}, 0f00000000;"));
        }
        k.line(format!("setp.lt.u32 {more}, {i_reg}, {nst};"));
        k.line(format!("@{more} bra STAGE;"));
    } else {
        k.line(format!("cp.async.wait_group {};", depth - 2));
        k.line("bar.sync 0;");
        k.line(format!("add.u32 {tmp}, {i_reg}, {};", depth - 1));
        k.line(format!("setp.lt.u32 {more}, {tmp}, {nst};"));
        k.line(format!("add.u32 {ib}, {sbase}, {ibo};"));
        k.line(format!("add.u32 {cb}, {sbase}, {cbo};"));
        issue(&mut k, more, ib);
        load_scales(&mut k, more);

        // ---- the stage at `cb`, half `chh` of its super-block ----
        k.line(format!("setp.eq.u32 {first}, {chh}, 0;"));
        let (wa, ba, sa, ra) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        k.line(format!("add.u32 {wa}, {cb}, {w_rd};"));
        k.line(format!("add.u32 {ba}, {cb}, {b_rd};"));
        k.line(format!("add.u32 {sa}, {cb}, {s_rd};"));
        k.line(format!("add.u32 {ra}, {cb}, {row_rd};"));
        if q6 {
            k.line("bar.warp.sync 0xffffffff;");
            emit_factors(
                &mut k,
                q6,
                Some(first),
                [first, odd],
                [ra, cb, d_rd, fa_w, exp23, tmp],
                hdr,
                d16,
            );
            if tall == 2 {
                k.line("bar.sync 0;");
            }
            q6_half(
                &mut k,
                wa,
                ba,
                sa,
                fa_r,
                &mut Terms::Chain(&acc),
                &magic6,
                nib_mask,
                (tokens, own, half0),
            )?;
        } else {
            k.line("bar.warp.sync 0xffffffff;");
            emit_factors(
                &mut k,
                q6,
                Some(first),
                [first, odd],
                [ra, cb, d_rd, fa_w, exp23, tmp],
                hdr,
                d16,
            );
            if tall == 2 {
                k.line("bar.sync 0;");
            }
            // half 0 of a tile starts with the sixteen headers
            let wsel = r(&mut k);
            k.line(format!("selp.b32 {wsel}, 256, 0, {first};"));
            k.line(format!("add.u32 {wsel}, {wsel}, {wa};"));
            if fmt == Format::Q5K {
                q5_half(
                    &mut k,
                    wsel,
                    lane,
                    ba,
                    sa,
                    fa_r,
                    &mut Terms::Chain(&acc),
                    &magic,
                    (tokens, own, half0),
                )?;
            } else {
                q4_half(
                    &mut k,
                    wsel,
                    ba,
                    sa,
                    fa_r,
                    &mut Terms::Chain(&acc),
                    &magic,
                    (tokens, own, half0),
                )?;
            }
        }
        k.line(format!("xor.b32 {chh}, {chh}, 1;"));

        store_scales(&mut k, more, ib);
        // next buffers
        let wrap = pr(&mut k);
        for reg in [ibo, cbo] {
            k.line(format!("add.u32 {reg}, {reg}, {buffer};"));
            k.line(format!("setp.ge.u32 {wrap}, {reg}, {};", depth * buffer));
            k.line(format!("sub.u32 {tmp}, {reg}, {};", depth * buffer));
            k.line(format!("selp.b32 {reg}, {tmp}, {reg}, {wrap};"));
        }
        k.line(format!("add.u32 {i_reg}, {i_reg}, 1;"));
        k.line(format!("setp.lt.u32 {more}, {i_reg}, {nst};"));
        k.line(format!("@{more} bra STAGE;"));
    }

    for of_warp in 0..tall as usize {
        // out[token][row]: c0, c1 row g, tokens 2t, 2t + 1; c2, c3 row g + 8.
        let (row0, row1, tok0, tok1, idx) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        let (ok0, ok1) = (pr(&mut k), pr(&mut k));
        let addr = rd(&mut k);
        let at_tile = r(&mut k);
        if tall == 2 {
            // its second token groups, and its pair's tile `of_warp`
            k.line(format!("and.b32 {tmp}, {warp}, 1;"));
            if of_warp == 0 {
                k.line(format!(
                    "mad.lo.u32 {tok_base}, {tmp}, {}, {tok_base};",
                    8 * own
                ));
            }
            k.line(format!("sub.u32 {tmp2}, {tile}, {tmp};"));
            k.line(format!("add.u32 {tmp2}, {tmp2}, {of_warp};"));
            k.line(format!("mov.u32 {at_tile}, {tmp2};"));
            k.line(format!("setp.lt.u32 {live}, {at_tile}, {ntiles};"));
        } else {
            k.line(format!("mov.u32 {at_tile}, {tile};"));
        }
        k.line(format!("mad.lo.u32 {row0}, {at_tile}, 16, {g};"));
        let (out, n) = match split_outputs {
            None => (out, n),
            Some((out1, out2, n0, n1)) => {
                // the warp's tile lies in one matrix (each a whole number of tiles): its buffer, width and first row
                let (base, width, first, upto) = (rd(&mut k), r(&mut k), r(&mut k), r(&mut k));
                let (past0, past1) = (pr(&mut k), pr(&mut k));
                k.line(format!("mul.lo.u32 {tmp}, {at_tile}, 16;"));
                k.line(format!("add.u32 {upto}, {n0}, {n1};"));
                k.line(format!("setp.ge.u32 {past0}, {tmp}, {n0};"));
                k.line(format!("setp.ge.u32 {past1}, {tmp}, {upto};"));
                k.line(format!("selp.b64 {base}, {out1}, {out}, {past0};"));
                k.line(format!("selp.b64 {base}, {out2}, {base}, {past1};"));
                k.line(format!("selp.b32 {width}, {n1}, {n0}, {past0};"));
                k.line(format!("sub.u32 {tmp2}, {n}, {upto};"));
                k.line(format!("selp.b32 {width}, {tmp2}, {width}, {past1};"));
                k.line(format!("selp.b32 {first}, {n0}, 0, {past0};"));
                k.line(format!("selp.b32 {first}, {upto}, {first}, {past1};"));
                k.line(format!("sub.u32 {row0}, {row0}, {first};"));
                (base, width)
            }
        };
        k.line(format!("add.u32 {row1}, {row0}, 8;"));
        for (q, a) in acc[of_warp * own..][..own].iter().enumerate() {
            k.line(format!("add.u32 {tok0}, {tok_base}, {};", 8 * q));
            k.line(format!("mad.lo.u32 {tok0}, {t}, 2, {tok0};"));
            k.line(format!("add.u32 {tok1}, {tok0}, 1;"));
            k.line(format!("setp.lt.and.u32 {ok0}, {tok0}, {m}, {live};"));
            k.line(format!("setp.lt.and.u32 {ok1}, {tok1}, {m}, {live};"));
            for (value, token, row, ok) in [
                (a[0], tok0, row0, ok0),
                (a[1], tok1, row0, ok1),
                (a[2], tok0, row1, ok0),
                (a[3], tok1, row1, ok1),
            ] {
                k.line(format!("mad.lo.u32 {idx}, {token}, {n}, {row};"));
                k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
                k.line(format!("@{ok} st.global.f32 [{addr}], {value};"));
            }
        }
    }
    k.line("ret;");
    k.finish()
}

/// The launch of a chained K-quant product of `warps` warps for `K`, `N` and `M`: block `(32 * warps, 1, 1)`, grid
/// `(ceil(M / 8), N / 16, 1)`.
///
/// # Errors
/// [`KQuantShapeRefusal`] naming the violated part of the kernel's contract.
pub fn chain_launch_config(
    k: u32,
    n: u32,
    m: u32,
    warps: u32,
) -> Result<LaunchConfig, KQuantShapeRefusal> {
    if !matches!(warps, 2 | 4) {
        return Err(KQuantShapeRefusal::BadTiling);
    }
    let one = product_launch_config(k, n, m, 1, 1)?;
    Ok(LaunchConfig {
        block: [32 * warps, 1, 1],
        ..one
    })
}

/// Builds `kquant_q4k_gemm_chain_w{warps}` for `target`: the [`q4k_gemm`] product of up to eight tokens a block
/// with the block's `warps` warps on one 16-row tile, warp `w` computing the stages `w, w + warps, ..` and the
/// chain handed from warp to warp in stage order (the same bits). Parameters as [`q4k_gemm`], launch
/// [`chain_launch_config`].
///
/// # Panics
/// For `warps` not 2 or 4.
///
/// # Errors
/// A builder error.
pub fn q4k_gemm_chain(target: Target, warps: u32) -> Result<PtxKernel, EmitError> {
    chain_product(target, Format::Q4K, warps)
}

/// Builds `kquant_q5k_gemm_chain_w{warps}`: as [`q4k_gemm_chain`] over [`repack_q5k`] weights.
///
/// # Panics
/// For `warps` not 2 or 4.
///
/// # Errors
/// A builder error.
pub fn q5k_gemm_chain(target: Target, warps: u32) -> Result<PtxKernel, EmitError> {
    chain_product(target, Format::Q5K, warps)
}

/// Builds `kquant_q6k_gemm_chain_w{warps}`: as [`q4k_gemm_chain`] over [`repack_q6k`] weights (`xa` is not read).
///
/// # Panics
/// For `warps` not 2 or 4.
///
/// # Errors
/// A builder error.
pub fn q6k_gemm_chain(target: Target, warps: u32) -> Result<PtxKernel, EmitError> {
    chain_product(target, Format::Q6K, warps)
}

/// The chained product: a narrow product (few row tiles) is as slow as one warp walking all of `K`, so the stages
/// of one tile are spread over the block's warps, each with its own ring of stage buffers. A warp computes its
/// stage's terms, then takes the accumulators from the warp of the stage before (named barrier `1 + w` between
/// warp `w` and the next), adds its terms in the definition's order and hands them on; the last warp of the last
/// round stores. A warp of a half-1 stage copies the half-0 bytes the stage needs (the Q4_K and Q5_K headers, the
/// Q6_K `d`) in front of (Q4_K, Q5_K) or after (Q6_K) the half, so both halves share half 0's buffer layout.
#[allow(clippy::too_many_lines)]
fn chain_product(target: Target, fmt: Format, warps: u32) -> Result<PtxKernel, EmitError> {
    assert!(matches!(warps, 2 | 4), "2 or 4 warps");
    let q6 = fmt.q6();
    let tokens = 8u32;
    let [act_off, scale_off, w_off, buffer, _] = stage_layout(target, fmt, 1, 1);
    let (tile_bytes, half0) = fmt.tile();
    let room = KQ_SHARED_LIMIT / warps - 2 * KQ_FACTOR_BYTES;
    let depth = (room / buffer).min(4);
    assert!(depth >= 2, "two stages fit the shared memory");
    let warp_bytes = depth * buffer + 2 * KQ_FACTOR_BYTES;
    let format = fmt.name();
    let mut k = KernelBuilder::new(target, &format!("kquant_{format}_gemm_chain_w{warps}"))?;
    k.exact_block([32 * warps, 1, 1])?;
    k.shared(warps * warp_bytes, 0);
    for name in ["w", "xq", "xd", "xa", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (w, xq) = (k.ld_param("w")?, k.ld_param("xq")?);
    let (xd, xa, out) = (k.ld_param("xd")?, k.ld_param("xa")?, k.ld_param("out")?);
    let (kk, n, m) = (k.ld_param("k")?, k.ld_param("n")?, k.ld_param("m")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);

    let (tid, warp, lane, g, t) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {g}, {lane}, 2;"));
    k.line(format!("and.b32 {t}, {lane}, 3;"));
    let (nb, nst, kb, tile, tok_base, one_less, tmp, tmp2, rounds) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    k.line(format!("shr.u32 {nb}, {kk}, 8;"));
    k.line(format!("shr.u32 {nst}, {kk}, 7;"));
    k.line(format!("shr.u32 {kb}, {kk}, 5;"));
    k.line(format!("mov.u32 {tmp}, %ctaid.x;"));
    k.line(format!("mul.lo.u32 {tok_base}, {tmp}, {tokens};"));
    k.line(format!("mov.u32 {tile}, %ctaid.y;"));
    k.line(format!("sub.u32 {one_less}, {m}, 1;"));
    k.line(format!("add.u32 {rounds}, {nst}, {};", warps - 1));
    k.line(format!("div.u32 {rounds}, {rounds}, {warps};"));
    // the warp's area: its ring of stage buffers, its factor area, its accumulator slot
    let wbase = r(&mut k);
    k.line(format!("mov.u32 {wbase}, smem;"));
    k.line(format!(
        "mad.lo.u32 {wbase}, {warp}, {warp_bytes}, {wbase};"
    ));
    let (first, odd_warp) = (pr(&mut k), pr(&mut k));
    k.line(format!("and.b32 {tmp}, {warp}, 1;"));
    k.line(format!("setp.eq.u32 {first}, {tmp}, 0;"));
    k.line(format!("setp.ne.u32 {odd_warp}, {tmp}, 0;"));

    // Weights: stage `warp + rounds_done * warps` is half `warp % 2` of super-block `warp / 2 + rounds_done *
    // warps / 2`; chunk `c` of the buffer comes from the tile's super-block at `c * 16` plus, for half 1, the
    // half's offset (Q4_K: chunks past the 16 header chunks; Q6_K: chunks before the two of `d`).
    let w_src = rd(&mut k);
    k.line(format!("mul.lo.u32 {tmp}, {tile}, {nb};"));
    k.line(format!("shr.u32 {tmp2}, {warp}, 1;"));
    k.line(format!("add.u32 {tmp}, {tmp}, {tmp2};"));
    k.line(format!("mul.wide.u32 {w_src}, {tmp}, {tile_bytes};"));
    k.line(format!("add.u64 {w_src}, {w_src}, {w};"));
    let chunks = half0 / 16;
    let mut w_chunks = Vec::new();
    for i in 0..chunks.div_ceil(32) {
        let (c, off, ok) = (r(&mut k), rd(&mut k), pr(&mut k));
        let shifted = pr(&mut k);
        k.line(format!("add.u32 {c}, {lane}, {};", 32 * i));
        k.line(format!("setp.lt.u32 {ok}, {c}, {chunks};"));
        if q6 {
            k.line(format!("setp.lt.and.u32 {shifted}, {c}, 104, {odd_warp};"));
            k.line(format!("selp.b32 {tmp}, {half0}, 0, {shifted};"));
        } else {
            k.line(format!("setp.ge.and.u32 {shifted}, {c}, 16, {odd_warp};"));
            k.line(format!("selp.b32 {tmp}, {}, 0, {shifted};", half0 - 256));
        }
        k.line(format!("mad.lo.u32 {tmp}, {c}, 16, {tmp};"));
        k.line(format!("cvt.u64.u32 {off}, {tmp};"));
        let dst = r(&mut k);
        k.line(format!("mad.lo.u32 {dst}, {c}, 16, {w_off};"));
        w_chunks.push((off, dst, ok));
    }
    // Activations: token `ch / 8`'s piece `ch % 8` of the stage, two a lane.
    let mut act = Vec::new();
    for h in 0..2u32 {
        let (ch, tok, piece, tokc, dst) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        let (src, ok, off64) = (rd(&mut k), pr(&mut k), rd(&mut k));
        k.line(format!("add.u32 {ch}, {lane}, {};", 32 * h));
        k.line(format!("shr.u32 {tok}, {ch}, 3;"));
        k.line(format!("and.b32 {piece}, {ch}, 7;"));
        k.line(format!("add.u32 {tokc}, {tok_base}, {tok};"));
        k.line(format!("setp.lt.u32 {ok}, {tokc}, {m};"));
        k.line(format!("min.u32 {tokc}, {tokc}, {one_less};"));
        k.line(format!("mul.wide.u32 {src}, {tokc}, {kk};"));
        k.line(format!("add.u64 {src}, {src}, {xq};"));
        k.line(format!("mad.lo.u32 {tmp}, {warp}, 128, 0;"));
        k.line(format!("mad.lo.u32 {tmp}, {piece}, 16, {tmp};"));
        k.line(format!("cvt.u64.u32 {off64}, {tmp};"));
        k.line(format!("add.u64 {src}, {src}, {off64};"));
        k.line(format!("shr.u32 {tmp}, {piece}, 2;"));
        k.line(format!("mad.lo.u32 {tmp}, {tmp}, {tokens}, {tok};"));
        k.line(format!("shl.b32 {dst}, {tmp}, 6;"));
        k.line(format!("and.b32 {tmp}, {piece}, 3;"));
        k.line(format!("mad.lo.u32 {dst}, {tmp}, 16, {dst};"));
        k.line(format!("add.u32 {dst}, {dst}, {act_off};"));
        act.push((src, dst, ok));
    }
    // Activation scales: lane v the value (token v / 4, block v % 4) of the stage.
    let scale_words = if q6 { 8 } else { 16 };
    let (s_src, s_dst, dv, av) = (rd(&mut k), r(&mut k), fr(&mut k), r(&mut k));
    {
        let (tok, j, tokc) = (r(&mut k), r(&mut k), r(&mut k));
        k.line(format!("shr.u32 {tok}, {lane}, 2;"));
        k.line(format!("and.b32 {j}, {lane}, 3;"));
        k.line(format!("add.u32 {tokc}, {tok_base}, {tok};"));
        k.line(format!("min.u32 {tokc}, {tokc}, {one_less};"));
        k.line(format!("mad.lo.u32 {tmp}, {tokc}, {kb}, {j};"));
        k.line(format!("mad.lo.u32 {tmp}, {warp}, 4, {tmp};"));
        k.line(format!("mul.wide.u32 {s_src}, {tmp}, 4;"));
        // ((j * 4 + tok / 2) * words + (tok % 2) * 4
        k.line(format!("shr.u32 {tmp2}, {tok}, 1;"));
        k.line(format!("mad.lo.u32 {tmp}, {j}, 4, {tmp2};"));
        k.line(format!("mul.lo.u32 {s_dst}, {tmp}, {scale_words};"));
        k.line(format!("and.b32 {tmp2}, {tok}, 1;"));
        k.line(format!("mad.lo.u32 {s_dst}, {tmp2}, 4, {s_dst};"));
        k.line(format!("add.u32 {s_dst}, {s_dst}, {scale_off};"));
    }

    let at = r(&mut k);
    // Queues the stage the pointers stand at into the buffer at `buf` (under `guard`) and advances the pointers.
    let issue = |k: &mut KernelBuilder, guard: Reg, buf: Reg| {
        for &(off, dst, ok) in &w_chunks {
            let (both, src) = (k.reg(RegClass::Pred), k.reg(RegClass::B64));
            k.line(format!("and.pred {both}, {guard}, {ok};"));
            k.line(format!("add.u32 {at}, {buf}, {dst};"));
            k.line(format!("add.u64 {src}, {w_src}, {off};"));
            k.line(format!(
                "@{both} cp.async.cg.shared.global [{at}], [{src}], 16;"
            ));
        }
        k.line(format!(
            "add.u64 {w_src}, {w_src}, {};",
            warps / 2 * tile_bytes
        ));
        for &(src, dst, ok) in &act {
            let both = k.reg(RegClass::Pred);
            k.line(format!("and.pred {both}, {guard}, {ok};"));
            k.line(format!("add.u32 {at}, {buf}, {dst};"));
            k.line(format!(
                "@{both} cp.async.cg.shared.global [{at}], [{src}], 16;"
            ));
            k.line(format!("add.u64 {src}, {src}, {};", 128 * warps));
        }
        k.line("cp.async.commit_group;");
    };
    let load_scales = |k: &mut KernelBuilder, guard: Reg| {
        let p = k.reg(RegClass::B64);
        k.line(format!("add.u64 {p}, {s_src}, {xd};"));
        k.line(format!("@{guard} ld.global.nc.f32 {dv}, [{p}];"));
        if !q6 {
            k.line(format!("add.u64 {p}, {s_src}, {xa};"));
            k.line(format!("@{guard} ld.global.nc.b32 {av}, [{p}];"));
        }
        k.line(format!("add.u64 {s_src}, {s_src}, {};", 16 * warps));
    };
    let store_scales = |k: &mut KernelBuilder, guard: Reg, buf: Reg| {
        k.line(format!("add.u32 {at}, {buf}, {s_dst};"));
        k.line(format!("@{guard} st.shared.f32 [{at}], {dv};"));
        if !q6 {
            let af = k.reg(RegClass::F32);
            k.line(format!("cvt.rn.f32.s32 {af}, {av};"));
            k.line(format!("@{guard} st.shared.f32 [{at}+8], {af};"));
        }
    };

    // Prologue: the warp's rounds 0 .. depth - 2.
    let (guard, ib, cb) = (pr(&mut k), r(&mut k), r(&mut k));
    for s in 0..depth - 1 {
        k.line(format!("mad.lo.u32 {tmp}, {s}, {warps}, {warp};"));
        k.line(format!("setp.lt.u32 {guard}, {tmp}, {nst};"));
        k.line(format!("add.u32 {ib}, {wbase}, {};", s * buffer));
        issue(&mut k, guard, ib);
        load_scales(&mut k, guard);
        store_scales(&mut k, guard, ib);
    }
    let (ibo, cbo) = (r(&mut k), r(&mut k));
    k.line(format!("mov.u32 {ibo}, {};", (depth - 1) * buffer));
    k.line(format!("mov.u32 {cbo}, 0;"));

    let acc = [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)];
    for reg in acc {
        k.line(format!("mov.b32 {reg}, 0f00000000;"));
    }
    let consts = |k: &mut KernelBuilder, value: &str| {
        let reg = k.reg(RegClass::B32);
        k.line(format!("mov.b32 {reg}, {value};"));
        reg
    };
    let exp23 = consts(&mut k, KQ_EXP23);
    let magic = [0; 4].map(|_| consts(&mut k, KQ_SUM_BIAS));
    let magic6 = [0; 4].map(|_| consts(&mut k, "0x4a400000"));
    let nib_mask = consts(&mut k, "0x3c3c3c3c");
    // factor area (written by row rho = lane / 2, half s = lane % 2; read by row g) and accumulator slots
    let (fa, fa_w, fa_r, rho, s) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("add.u32 {fa}, {wbase}, {};", depth * buffer));
    k.line(format!("shr.u32 {rho}, {lane}, 1;"));
    k.line(format!("and.b32 {s}, {lane}, 1;"));
    let odd = pr(&mut k);
    k.line(format!("setp.ne.u32 {odd}, {s}, 0;"));
    if q6 {
        k.line(format!("and.b32 {tmp}, {rho}, 7;"));
        k.line(format!("mad.lo.u32 {tmp}, {s}, 32, {tmp};"));
        k.line(format!("shr.u32 {tmp2}, {rho}, 3;"));
        k.line(format!("shl.b32 {tmp2}, {tmp2}, 2;"));
        k.line(format!("mad.lo.u32 {fa_w}, {tmp}, 8, {tmp2};"));
        k.line(format!("mad.lo.u32 {fa_r}, {g}, 8, {fa};"));
    } else {
        k.line(format!("and.b32 {tmp}, {rho}, 7;"));
        k.line(format!("shr.u32 {tmp2}, {rho}, 3;"));
        k.line(format!("mad.lo.u32 {tmp2}, {s}, 2, {tmp2};"));
        k.line(format!("mad.lo.u32 {tmp}, {tmp}, 4, {tmp2};"));
        k.line(format!("shl.b32 {fa_w}, {tmp}, 2;"));
        k.line(format!("mad.lo.u32 {fa_r}, {g}, 16, {fa};"));
    }
    k.line(format!("add.u32 {fa_w}, {fa_w}, {fa};"));
    // this lane's accumulators in the slot of warp `w` are at `slots + w * 512 + lane * 16`
    let (slots, own_slot, prev_slot, prev, own_bar, prev_bar) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    k.line(format!("mov.u32 {slots}, smem;"));
    k.line(format!(
        "add.u32 {slots}, {slots}, {};",
        depth * buffer + KQ_FACTOR_BYTES
    ));
    k.line(format!("mad.lo.u32 {slots}, {lane}, 16, {slots};"));
    k.line(format!(
        "mad.lo.u32 {own_slot}, {warp}, {warp_bytes}, {slots};"
    ));
    k.line(format!("add.u32 {prev}, {warp}, {};", warps - 1));
    k.line(format!("rem.u32 {prev}, {prev}, {warps};"));
    k.line(format!(
        "mad.lo.u32 {prev_slot}, {prev}, {warp_bytes}, {slots};"
    ));
    k.line(format!("add.u32 {own_bar}, {warp}, 1;"));
    k.line(format!("add.u32 {prev_bar}, {prev}, 1;"));
    let (w_rd, b_rd, s_rd, row_rd, d_rd) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("mov.u32 {w_rd}, {w_off};"));
    k.line(format!("mad.lo.u32 {d_rd}, {rho}, 2, {w_rd};"));
    if q6 {
        k.line(format!("mad.lo.u32 {row_rd}, {rho}, 8, {w_rd};"));
        k.line(format!("mad.lo.u32 {row_rd}, {s}, 4, {row_rd};"));
    } else {
        k.line(format!("mad.lo.u32 {row_rd}, {rho}, 16, {w_rd};"));
    }
    k.line(format!("mad.lo.u32 {w_rd}, {lane}, 16, {w_rd};"));
    k.line(format!("mad.lo.u32 {b_rd}, {g}, 64, {act_off};"));
    k.line(format!("mad.lo.u32 {b_rd}, {t}, 16, {b_rd};"));
    k.line(format!(
        "mad.lo.u32 {s_rd}, {t}, {scale_words}, {scale_off};"
    ));
    let hdr = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
    let d16 = k.reg(RegClass::B16);

    let (i_reg, more, valid, wait, post, last) = (
        r(&mut k),
        pr(&mut k),
        pr(&mut k),
        pr(&mut k),
        pr(&mut k),
        pr(&mut k),
    );
    k.line(format!("mov.u32 {i_reg}, 0;"));
    k.label("ROUND")?;
    k.line(format!("cp.async.wait_group {};", depth - 2));
    k.line("bar.warp.sync 0xffffffff;");
    k.line(format!("add.u32 {tmp}, {i_reg}, {};", depth - 1));
    k.line(format!("mad.lo.u32 {tmp}, {tmp}, {warps}, {warp};"));
    k.line(format!("setp.lt.u32 {more}, {tmp}, {nst};"));
    k.line(format!("add.u32 {ib}, {wbase}, {ibo};"));
    k.line(format!("add.u32 {cb}, {wbase}, {cbo};"));
    issue(&mut k, more, ib);
    load_scales(&mut k, more);

    let (wa, ba, sa, ra) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("add.u32 {wa}, {cb}, {w_rd};"));
    k.line(format!("add.u32 {ba}, {cb}, {b_rd};"));
    k.line(format!("add.u32 {sa}, {cb}, {s_rd};"));
    k.line(format!("add.u32 {ra}, {cb}, {row_rd};"));
    emit_factors(
        &mut k,
        q6,
        None,
        [first, odd],
        [ra, cb, d_rd, fa_w, exp23, tmp],
        hdr,
        d16,
    );
    let mut terms = Terms::Collect(1, Vec::new());
    if q6 {
        q6_half(
            &mut k,
            wa,
            ba,
            sa,
            fa_r,
            &mut terms,
            &magic6,
            nib_mask,
            (tokens, 1, 0),
        )?;
    } else {
        let codes = r(&mut k);
        k.line(format!("add.u32 {codes}, {wa}, 256;"));
        if fmt == Format::Q5K {
            q5_half(
                &mut k,
                codes,
                lane,
                ba,
                sa,
                fa_r,
                &mut terms,
                &magic,
                (tokens, 1, 0),
            )?;
        } else {
            q4_half(
                &mut k,
                codes,
                ba,
                sa,
                fa_r,
                &mut terms,
                &magic,
                (tokens, 1, 0),
            )?;
        }
    }
    store_scales(&mut k, more, ib);

    // the chain: stage warp + i * warps after the one before it
    k.line(format!("mad.lo.u32 {tmp}, {i_reg}, {warps}, {warp};"));
    k.line(format!("setp.lt.u32 {valid}, {tmp}, {nst};"));
    k.line(format!("setp.ne.u32 {wait}, {tmp}, 0;"));
    k.line(format!("sub.u32 {tmp2}, {rounds}, 1;"));
    k.line(format!("setp.eq.u32 {last}, {i_reg}, {tmp2};"));
    k.line(format!(
        "setp.eq.and.u32 {last}, {warp}, {}, {last};",
        warps - 1
    ));
    k.line(format!("not.pred {post}, {last};"));
    k.line(format!("@{wait} bar.sync {prev_bar}, 64;"));
    k.line(format!(
        "@{wait} ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{prev_slot}];",
        acc[0], acc[1], acc[2], acc[3]
    ));
    let Terms::Collect(_, list) = terms else {
        unreachable!("collected above")
    };
    for (_, i, wv, x) in list {
        let a = acc[i];
        k.line(format!("@{valid} fma.rn.f32 {a}, {wv}, {x}, {a};"));
    }
    k.line(format!(
        "st.shared.v4.f32 [{own_slot}], {{{}, {}, {}, {}}};",
        acc[0], acc[1], acc[2], acc[3]
    ));
    k.line(format!("@{post} bar.arrive {own_bar}, 64;"));

    let wrap = pr(&mut k);
    for reg in [ibo, cbo] {
        k.line(format!("add.u32 {reg}, {reg}, {buffer};"));
        k.line(format!("setp.ge.u32 {wrap}, {reg}, {};", depth * buffer));
        k.line(format!("sub.u32 {tmp}, {reg}, {};", depth * buffer));
        k.line(format!("selp.b32 {reg}, {tmp}, {reg}, {wrap};"));
    }
    k.line(format!("add.u32 {i_reg}, {i_reg}, 1;"));
    k.line(format!("setp.lt.u32 {more}, {i_reg}, {rounds};"));
    k.line(format!("@{more} bra ROUND;"));

    // the last warp holds the outputs: c0, c1 row g, tokens 2t, 2t + 1; c2, c3 row g + 8
    let (row0, row1, tok0, tok1, idx) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (mine, ok0, ok1) = (pr(&mut k), pr(&mut k), pr(&mut k));
    let addr = rd(&mut k);
    k.line(format!("setp.eq.u32 {mine}, {warp}, {};", warps - 1));
    k.line(format!("mad.lo.u32 {row0}, {tile}, 16, {g};"));
    k.line(format!("add.u32 {row1}, {row0}, 8;"));
    k.line(format!("mad.lo.u32 {tok0}, {t}, 2, {tok_base};"));
    k.line(format!("add.u32 {tok1}, {tok0}, 1;"));
    k.line(format!("setp.lt.and.u32 {ok0}, {tok0}, {m}, {mine};"));
    k.line(format!("setp.lt.and.u32 {ok1}, {tok1}, {m}, {mine};"));
    for (value, token, row, ok) in [
        (acc[0], tok0, row0, ok0),
        (acc[1], tok1, row0, ok1),
        (acc[2], tok0, row1, ok0),
        (acc[3], tok1, row1, ok1),
    ] {
        k.line(format!("mad.lo.u32 {idx}, {token}, {n}, {row};"));
        k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
        k.line(format!("@{ok} st.global.f32 [{addr}], {value};"));
    }
    k.line("ret;");
    k.finish()
}

/// Emits a warp's factors of the stage at `cb` into its factor area at `fa_w` (lane: row `rho = lane / 2`, half `s
/// = lane % 2`): Q4_K `d * sc` (even lanes) and `-dmin * m` (odd lanes) of the half's four sub-blocks from the
/// row's header at `ra` (into `hdr`), Q6_K `d * scales[k]` of its four from the scale bytes at `ra + 1536` and `d`
/// at `cb + d_rd + 1664` (into `d16`); the header and `d` loads under `load` when given. `first`: the stage is half
/// 0 of its super-block; `odd`: the lane's `s`.
fn emit_factors(
    k: &mut KernelBuilder,
    q6: bool,
    load: Option<Reg>,
    [first, odd]: [Reg; 2],
    [ra, cb, d_rd, fa_w, exp23, tmp]: [Reg; 6],
    hdr: [Reg; 4],
    d16: Reg,
) {
    let guard = load.map_or(String::new(), |p| format!("@{p} "));
    let (factor, fval, word) = (
        k.reg(RegClass::F32),
        k.reg(RegClass::F32),
        k.reg(RegClass::B32),
    );
    if q6 {
        let dad = k.reg(RegClass::B32);
        k.line(format!("add.u32 {dad}, {cb}, {d_rd};"));
        k.line(format!("{guard}ld.shared.u16 {d16}, [{dad}+1664];"));
        k.line(format!("cvt.f32.f16 {factor}, {d16};"));
        k.line(format!("ld.shared.u32 {word}, [{ra}+1536];"));
    } else {
        k.line(format!(
            "{guard}ld.shared.v4.u32 {{{}, {}, {}, {}}}, [{ra}];",
            hdr[0], hdr[1], hdr[2], hdr[3]
        ));
        // d for the scale lanes, -dmin for the minimum lanes
        let (h16, half) = (k.reg(RegClass::B16), k.reg(RegClass::B32));
        let neg = k.reg(RegClass::F32);
        k.line(format!("shr.u32 {half}, {}, 16;", hdr[0]));
        k.line(format!("selp.b32 {half}, {half}, {}, {odd};", hdr[0]));
        k.line(format!("cvt.u16.u32 {h16}, {half};"));
        k.line(format!("cvt.f32.f16 {factor}, {h16};"));
        k.line(format!("neg.f32 {neg}, {factor};"));
        k.line(format!("selp.f32 {factor}, {neg}, {factor}, {odd};"));
        // the six-bit scales (or minima) of sub-blocks 0..3 (half 0) or 4..7 (half 1), ggml's get_scale_min_k4
        let (pick, low, high) = (
            k.reg(RegClass::B32),
            k.reg(RegClass::B32),
            k.reg(RegClass::B32),
        );
        k.line(format!("selp.b32 {pick}, {}, {}, {odd};", hdr[2], hdr[1]));
        k.line(format!("and.b32 {low}, {pick}, 0x3f3f3f3f;"));
        k.line(format!("shr.u32 {tmp}, {}, 4;", hdr[3]));
        k.line(format!("selp.b32 {tmp}, {tmp}, {}, {odd};", hdr[3]));
        k.line(format!("and.b32 {tmp}, {tmp}, 0x0f0f0f0f;"));
        k.line(format!("shr.u32 {high}, {pick}, 2;"));
        k.line(format!("and.b32 {high}, {high}, 0x30303030;"));
        k.line(format!("or.b32 {high}, {high}, {tmp};"));
        k.line(format!("selp.b32 {word}, {low}, {high}, {first};"));
    }
    for i in 0..4u32 {
        k.line(format!(
            "prmt.b32 {tmp}, {word}, {exp23}, 0x{:x};",
            0x7650 + i
        ));
        k.line(format!("mov.b32 {fval}, {tmp};"));
        if q6 {
            // 2^23 + (sc + 128) - (2^23 + 128): the signed scale, exact
            k.line(format!("sub.rn.f32 {fval}, {fval}, 0f4B000080;"));
        } else {
            k.line(format!("sub.rn.f32 {fval}, {fval}, 0f4B000000;"));
        }
        k.line(format!("mul.rn.f32 {fval}, {factor}, {fval};"));
        let stride = if q6 { 64 } else { 128 };
        k.line(format!("st.shared.f32 [{fa_w}+{}], {fval};", stride * i));
    }
    k.line("bar.warp.sync 0xffffffff;");
}

/// Where a stage's f32 terms `(w, x)` of output `i` of token group `q` go: straight into the chain `acc[q][i] =
/// fma(w, x, acc[q][i])`, or collected in emission order (each output's terms in the definition's order) for a
/// chain run later.
enum Terms<'a> {
    Chain(&'a [[Reg; 4]]),
    Collect(usize, Vec<(usize, usize, Reg, Reg)>),
}

impl Terms<'_> {
    fn groups(&self) -> u32 {
        match self {
            Terms::Chain(acc) => acc.len() as u32,
            Terms::Collect(groups, _) => *groups as u32,
        }
    }

    fn add(&mut self, k: &mut KernelBuilder, q: usize, i: usize, w: Reg, x: Reg) {
        match self {
            Terms::Chain(acc) => {
                let a = acc[q][i];
                k.line(format!("fma.rn.f32 {a}, {w}, {x}, {a};"));
            }
            Terms::Collect(_, list) => list.push((q, i, w, x)),
        }
    }
}

/// `-(f * bias)` of a row's two block scales: exact, for a scale has at most 19 significant bits and `bias` two.
fn less_bias(k: &mut KernelBuilder, f: [Reg; 2], bias: &str) -> [Reg; 2] {
    f.map(|f| {
        let less = k.reg(RegClass::F32);
        k.line(format!("mul.rn.f32 {less}, {f}, {bias};"));
        k.line(format!("neg.f32 {less}, {less};"));
        less
    })
}

/// `rn(f * S)` of the `mma` result `d`, whose bits are the f32 `bias + S`, in one operation: `f * (bias + S) - f * bias`
/// is `f * S` before its one rounding, `less` ([`less_bias`]) being exact.
fn scaled_sum(k: &mut KernelBuilder, d: Reg, f: Reg, less: Reg) -> Reg {
    let (s, t) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    k.line(format!("mov.b32 {s}, {d};"));
    k.line(format!("fma.rn.f32 {t}, {f}, {s}, {less};"));
    t
}

/// A Q4_K stage (half a super-block): its two code chunks at `wa` (sub-blocks `0..3` of the half) for every
/// token group (a group past `M` computes what its stale fragments give and stores nothing).
#[allow(clippy::too_many_arguments)]
fn q4_half(
    k: &mut KernelBuilder,
    wa: Reg,
    ba: Reg,
    sa: Reg,
    fa_r: Reg,
    terms: &mut Terms<'_>,
    magic: &[Reg; 4],
    (tokens, own, half0): (u32, usize, u32),
) -> Result<(), EmitError> {
    let (groups, tiles) = (tokens / 8, terms.groups() / own as u32);
    for c in 0..2u32 {
        let mut of_tiles = Vec::new();
        let mut biases: Vec<[[Reg; 2]; 2]> = Vec::new();
        for tile in 0..tiles {
            let words = [0; 4].map(|_| k.reg(RegClass::B32));
            k.line(format!(
                "ld.shared.v4.u32 {{{}, {}, {}, {}}}, [{wa}+{}];",
                words[0],
                words[1],
                words[2],
                words[3],
                512 * c + tile * half0
            ));
            let lo = words.map(|w| {
                let x = k.reg(RegClass::B32);
                k.line(format!("and.b32 {x}, {w}, 0x0f0f0f0f;"));
                x
            });
            let hi = words.map(|w| {
                let x = k.reg(RegClass::B32);
                k.line(format!("shr.u32 {x}, {w}, 4;"));
                k.line(format!("and.b32 {x}, {x}, 0x0f0f0f0f;"));
                x
            });
            // factors of the two sub-blocks: [d sc (g), d sc (g + 8), -dmin m (g), -dmin m (g + 8)]
            let factors: Vec<[Reg; 4]> = (0..2)
                .map(|e| {
                    let f = [0; 4].map(|_| k.reg(RegClass::F32));
                    k.line(format!(
                        "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{fa_r}+{}];",
                        f[0],
                        f[1],
                        f[2],
                        f[3],
                        128 * (2 * c + e) + tile * KQ_FACTOR_BYTES
                    ));
                    f
                })
                .collect();
            biases.push(
                [0, 1]
                    .map(|e: usize| less_bias(k, [factors[e][0], factors[e][1]], KQ_SUM_BIAS_F32)),
            );
            of_tiles.push((lo, hi, factors));
        }
        for q in 0..own {
            let b = [0; 4].map(|_| k.reg(RegClass::B32));
            k.line(format!(
                "ld.shared.v4.u32 {{{}, {}, {}, {}}}, [{ba}+{}];",
                b[0],
                b[1],
                b[2],
                b[3],
                64 * (c * tokens + 8 * q as u32)
            ));
            for e in 0..2u32 {
                let j = 2 * c + e;
                let sc = [0; 4].map(|_| k.reg(RegClass::F32));
                k.line(format!(
                    "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{sa}+{}];",
                    sc[0],
                    sc[1],
                    sc[2],
                    sc[3],
                    16 * 4 * (j * groups + q as u32)
                ));
                for (tile, (lo, hi, factors)) in of_tiles.iter().enumerate() {
                    let d = [0; 4].map(|_| k.reg(RegClass::B32));
                    let wregs = if e == 0 { *lo } else { *hi };
                    k.mma_u8s8_m16n8k32_to(
                        d,
                        wregs,
                        [b[2 * e as usize], b[2 * e as usize + 1]],
                        *magic,
                    )?;
                    let (f, at) = (factors[e as usize], tile * own + q);
                    let less = biases[tile][e as usize];
                    for (i, rf, nb, nf, da, asum) in [
                        (0, f[0], less[0], f[2], sc[0], sc[2]),
                        (1, f[0], less[0], f[2], sc[1], sc[3]),
                        (2, f[1], less[1], f[3], sc[0], sc[2]),
                        (3, f[1], less[1], f[3], sc[1], sc[3]),
                    ] {
                        let t = scaled_sum(k, d[i], rf, nb);
                        k.line(format!("fma.rn.f32 {t}, {nf}, {asum}, {t};"));
                        terms.add(k, at, i, da, t);
                    }
                }
            }
        }
    }
    Ok(())
}

/// A `Q4_0` stage (half a super-block: four blocks of 32) of a warp's tile for every token group (a group past `M`
/// computes what its stale fragments give and stores nothing): `[wa, ra, ba0, ba1, sa]` the row the lane gives the tile's
/// `ldmatrix` of a pair of blocks, row `g`'s four `f16` scales, the token row the lane gives a group's `ldmatrix` of the
/// first pair of blocks and of the second, and its quad's scale row.
///
/// One `ldmatrix.x4` a pair of blocks gives the rows' code words (rows `g` and `g + 8` of both blocks) and one a group
/// and a pair the tokens' (both halves of both blocks), so a warp's fragments take a shared read a pair, not a word a
/// register. A block's dot is one `mma.m16n8k32.s8.s8` of the bytes `16 (q - 8)` by the signed codes onto the bits of
/// `bias` ([`Q40_BIAS`]), so the result's bits are the f32 `1.5 * 2^19 + s` and one exact subtraction gives `f32(s)`: the
/// same value as converting the integer `s`. Each output's step takes `(d * x_scale) * f32(s)` in block order, every
/// operation `.rn` and none fused: the definition in `q4_0_gemm.rs`.
///
/// An affine stage (`fmt` [`Format::Affine4`] or [`Format::Affine8`]) reads a group word a pair where `Q4_0` reads two
/// scales, its 4-bit codes' nibbles as bytes `q` as they are (an 8-bit block one `ldmatrix.x4` of its own), and its
/// quad's code sums eight scale rows past its scales: a block's dot is one `mma.m16n8k32.u8.s8` from zero, and its term
/// `x_scale * ((s * f32(S)) + (b * f32(sum x)))`, the definition in `q4_0_gemm.rs`.
#[allow(clippy::too_many_lines)]
fn q40_half(
    k: &mut KernelBuilder,
    fmt: Format,
    [wa, ra, ba0, ba1, sa]: [Reg; 5],
    steps: &[[Reg; 4]],
    bias: &[Reg; 4],
) -> Result<(), EmitError> {
    let affine = fmt != Format::Q40;
    let row8 = 8 * fmt.q40_row();
    let zero = affine.then(|| {
        [0; 4].map(|_| {
            let reg = k.reg(RegClass::B32);
            k.line(format!("mov.b32 {reg}, 0;"));
            reg
        })
    });
    let quad_row = q40_scale_row(steps.len());
    // rows g and g + 8's scales of the four blocks, two a word
    let sc = [0; 4].map(|_| k.reg(RegClass::B32));
    k.line(format!(
        "ld.shared.v2.u32 {{{}, {}}}, [{ra}];",
        sc[0], sc[1]
    ));
    k.line(format!(
        "ld.shared.v2.u32 {{{}, {}}}, [{ra}+{row8}];",
        sc[2], sc[3]
    ));
    // A pair's fragments: the A fragments of its two blocks and their rows' scales (each pair's ahead of its first `mma`)
    let mut tiles = Vec::new();
    for pair in 0..2usize {
        if affine {
            // the pair's group word of rows g and g + 8: its scale the low half, its bias the high
            let [s0, b0, s8, b8] = [0; 4].map(|_| k.reg(RegClass::F32));
            let bits = k.reg(RegClass::B32);
            for (scale, bias, word) in [(s0, b0, sc[pair]), (s8, b8, sc[2 + pair])] {
                k.line(format!("shl.b32 {bits}, {word}, 16;"));
                k.line(format!("mov.b32 {scale}, {bits};"));
                k.line(format!("and.b32 {bits}, {word}, 0xffff0000;"));
                k.line(format!("mov.b32 {bias}, {bits};"));
            }
            let mut fragments = Vec::new();
            if fmt == Format::Affine8 {
                // a block's codes are its A fragment as they lie: one `ldmatrix.x4` a block
                for half in 0..2usize {
                    let a = [0; 4].map(|_| k.reg(RegClass::B32));
                    k.line(format!(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{}, {}, {}, {}}}, [{wa}+{}];",
                        a[0],
                        a[1],
                        a[2],
                        a[3],
                        32 * (2 * pair + half)
                    ));
                    fragments.push((a, s0, s8, Some((b0, b8))));
                }
            } else {
                let words = [0; 4].map(|_| k.reg(RegClass::B32));
                k.line(format!(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{}, {}, {}, {}}}, [{wa}+{}];",
                    words[0],
                    words[1],
                    words[2],
                    words[3],
                    32 * pair
                ));
                // a nibble is the byte `q` as it is: the low nibbles codes `4 t..`, the high `16 + 4 t..`
                for half in 0..2usize {
                    let (word0, word8) = (words[2 * half], words[2 * half + 1]);
                    let a = [0; 4].map(|_| k.reg(RegClass::B32));
                    k.line(format!("and.b32 {}, {word0}, 0x0f0f0f0f;", a[0]));
                    k.line(format!("and.b32 {}, {word8}, 0x0f0f0f0f;", a[1]));
                    k.line(format!("shr.u32 {}, {word0}, 4;", a[2]));
                    k.line(format!("shr.u32 {}, {word8}, 4;", a[3]));
                    k.line(format!("and.b32 {0}, {0}, 0x0f0f0f0f;", a[2]));
                    k.line(format!("and.b32 {0}, {0}, 0x0f0f0f0f;", a[3]));
                    fragments.push((a, s0, s8, Some((b0, b8))));
                }
            }
            tiles.push(fragments);
            continue;
        }
        // rows g and g + 8's code word t of blocks 2 pair and 2 pair + 1: its low nibbles are codes `4 t..`, its high
        // `16 + 4 t..`
        let words = [0; 4].map(|_| k.reg(RegClass::B32));
        k.line(format!(
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{}, {}, {}, {}}}, [{wa}+{}];",
            words[0],
            words[1],
            words[2],
            words[3],
            32 * pair
        ));
        // each nibble `q` in a byte's top four bits with its top bit flipped, `(q ^ 8) << 4`: as `s8` the byte is
        // `16 (q - 8)`, so the `mma` adds `16 s` (one `lop3` `(x & 0xf0f0f0f0) ^ 0x80808080` a register)
        let mut fragments = Vec::new();
        for half in 0..2usize {
            let (word0, word8) = (words[2 * half], words[2 * half + 1]);
            let a = [0; 4].map(|_| k.reg(RegClass::B32));
            k.line(format!("shl.b32 {}, {word0}, 4;", a[0]));
            k.line(format!("shl.b32 {}, {word8}, 4;", a[1]));
            for (reg, from) in [(a[0], a[0]), (a[1], a[1]), (a[2], word0), (a[3], word8)] {
                k.line(format!(
                    "lop3.b32 {reg}, {from}, 0xf0f0f0f0, 0x80808080, 0x6a;"
                ));
            }
            // block b's scale is half b % 2 of word b / 2: here word `pair`, half `half`
            let halves = [0; 4].map(|_| k.reg(RegClass::B16));
            k.line(format!(
                "mov.b32 {{{}, {}}}, {};",
                halves[0], halves[1], sc[pair]
            ));
            k.line(format!(
                "mov.b32 {{{}, {}}}, {};",
                halves[2],
                halves[3],
                sc[2 + pair]
            ));
            let (d0, d8) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
            k.line(format!("cvt.f32.f16 {d0}, {};", halves[half]));
            k.line(format!("cvt.f32.f16 {d8}, {};", halves[2 + half]));
            fragments.push((a, d0, d8, None));
        }
        tiles.push(fragments);
    }
    // The pairs' groups in order, each item's `mma`s issued one item ahead of the steps they feed, so a warp's tensor
    // and float work interleave; each output still takes its blocks' terms in block order.
    let items: Vec<(usize, usize)> = (0..2usize)
        .flat_map(|pair| (0..steps.len()).map(move |q| (pair, q)))
        .collect();
    // an item's pair, group, its tokens' scales and its two `mma`s' results
    type Issued = (usize, usize, [Reg; 4], Option<[Reg; 4]>, [[Reg; 4]; 2]);
    let mut pending: Option<Issued> = None;
    for index in 0..=items.len() {
        let issued = items.get(index).map(|&(pair, q)| {
            let ba = if pair == 0 { ba0 } else { ba1 };
            // token g's code words t of both blocks' two halves: the B fragments of the pair's two `mma`s
            let b = [0; 4].map(|_| k.reg(RegClass::B32));
            k.line(format!(
                "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{}, {}, {}, {}}}, [{ba}+{}];",
                b[0],
                b[1],
                b[2],
                b[3],
                1024 * q
            ));
            // tokens 2t and 2t + 1's scales of both blocks
            let xs = [0; 4].map(|_| k.reg(RegClass::F32));
            k.line(format!(
                "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{sa}+{}];",
                xs[0],
                xs[1],
                xs[2],
                xs[3],
                4 * quad_row * pair as u32 + 16 * q as u32
            ));
            // an affine stage's: their code sums too, eight rows past
            let sums = zero.map(|_| {
                let sums = [0; 4].map(|_| k.reg(RegClass::B32));
                k.line(format!(
                    "ld.shared.v4.u32 {{{}, {}, {}, {}}}, [{sa}+{}];",
                    sums[0],
                    sums[1],
                    sums[2],
                    sums[3],
                    8 * quad_row + 4 * quad_row * pair as u32 + 16 * q as u32
                ));
                sums
            });
            let mut dots = Vec::with_capacity(2);
            for half in 0..2usize {
                let d = [0; 4].map(|_| k.reg(RegClass::B32));
                let b_half = [b[2 * half], b[2 * half + 1]];
                if let Some(zero) = zero {
                    k.mma_u8s8_m16n8k32_to(d, tiles[pair][half].0, b_half, zero)?;
                } else {
                    k.mma_s8_m16n8k32_to(d, tiles[pair][half].0, b_half, *bias)?;
                }
                dots.push(d);
            }
            Ok::<_, EmitError>((pair, q, xs, sums, [dots[0], dots[1]]))
        });
        let issued = issued.transpose()?;
        if let Some((pair, q, xs, sums, dots)) = pending.take() {
            for (half, d) in dots.iter().enumerate() {
                let (_, d0, d8, biases) = tiles[pair][half];
                if let (Some((b0, b8)), Some(sums)) = (biases, sums) {
                    // c0 (row g, token 2t), c1 (row g, 2t + 1), c2 (row g + 8, 2t), c3 (row g + 8, 2t + 1)
                    for (i, (scale, row_bias, token)) in
                        [(d0, b0, 0usize), (d0, b0, 1), (d8, b8, 0), (d8, b8, 1)]
                            .into_iter()
                            .enumerate()
                    {
                        let (fd, product) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
                        let at = 2 * half + token;
                        k.line(format!("cvt.rn.f32.s32 {fd}, {};", d[i]));
                        k.line(format!("mul.rn.f32 {product}, {scale}, {fd};"));
                        k.line(format!("cvt.rn.f32.s32 {fd}, {};", sums[at]));
                        k.line(format!("mul.rn.f32 {fd}, {row_bias}, {fd};"));
                        k.line(format!("add.rn.f32 {product}, {product}, {fd};"));
                        k.line(format!("mul.rn.f32 {product}, {}, {product};", xs[at]));
                        k.line(format!("add.rn.f32 {0}, {0}, {product};", steps[q][i]));
                    }
                    continue;
                }
                // c0 (row g, token 2t), c1 (row g, 2t + 1), c2 (row g + 8, 2t), c3 (row g + 8, 2t + 1)
                for (i, (weight, token)) in [(d0, 0usize), (d0, 1), (d8, 0), (d8, 1)]
                    .into_iter()
                    .enumerate()
                {
                    let (fd, product) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
                    k.line(format!("mov.b32 {fd}, {};", d[i]));
                    k.line(format!("sub.rn.f32 {fd}, {fd}, {Q40_BIAS_F32};"));
                    k.line(format!(
                        "mul.rn.f32 {product}, {weight}, {};",
                        xs[2 * half + token]
                    ));
                    k.line(format!("mul.rn.f32 {product}, {product}, {fd};"));
                    k.line(format!("add.rn.f32 {0}, {0}, {product};", steps[q][i]));
                }
            }
        }
        pending = issued;
    }
    Ok(())
}

/// A Q5_K stage (half a super-block): its two code chunks at `wa + 256` (sub-blocks `0..3` of the half, `wa` the
/// lane's 16 bytes of the half's data) and its high-bit words, eight bytes a lane at `wa - 8 lane`, for every token
/// group (a group past `M` computes what its stale fragments give and stores nothing). The bytes `q` (0..31) are a
/// nibble with its high bit at bit 4; the rest is [`q4_half`]'s.
#[allow(clippy::too_many_arguments)]
fn q5_half(
    k: &mut KernelBuilder,
    wa: Reg,
    lane: Reg,
    ba: Reg,
    sa: Reg,
    fa_r: Reg,
    terms: &mut Terms<'_>,
    magic: &[Reg; 4],
    (tokens, own, half0): (u32, usize, u32),
) -> Result<(), EmitError> {
    let (groups, tiles) = (tokens / 8, terms.groups() / own as u32);
    // rows g and g + 8: bits 0..3 of a byte the elements 4t + i, bits 4..7 the elements 16 + 4t + i
    let qa = k.reg(RegClass::B32);
    k.line(format!("shl.b32 {qa}, {lane}, 3;"));
    k.line(format!("sub.u32 {qa}, {wa}, {qa};"));
    let highs: Vec<[Reg; 2]> = (0..tiles)
        .map(|tile| {
            let high = [k.reg(RegClass::B32), k.reg(RegClass::B32)];
            k.line(format!(
                "ld.shared.v2.u32 {{{}, {}}}, [{qa}+{}];",
                high[0],
                high[1],
                tile * half0
            ));
            high
        })
        .collect();
    for c in 0..2u32 {
        let mut of_tiles = Vec::new();
        let mut biases: Vec<[[Reg; 2]; 2]> = Vec::new();
        for (tile, &high) in (0..tiles).zip(&highs) {
            let words = [0; 4].map(|_| k.reg(RegClass::B32));
            k.line(format!(
                "ld.shared.v4.u32 {{{}, {}, {}, {}}}, [{wa}+{}];",
                words[0],
                words[1],
                words[2],
                words[3],
                256 + 512 * c + tile * half0
            ));
            // the A registers of sub-blocks 2c (low nibbles) and 2c + 1 (high): words (g, 4t), (g + 8, 4t), (g, 16 +
            // 4t), (g + 8, 16 + 4t)
            let codes: Vec<[Reg; 4]> = (0..2u32)
                .map(|e| {
                    let j = 2 * c + e;
                    let mut out = words;
                    for (w, slot) in out.iter_mut().enumerate() {
                        let (nib, bit, a) = (
                            k.reg(RegClass::B32),
                            k.reg(RegClass::B32),
                            k.reg(RegClass::B32),
                        );
                        if e == 0 {
                            k.line(format!("mov.b32 {nib}, {};", words[w]));
                        } else {
                            k.line(format!("shr.u32 {nib}, {}, 4;", words[w]));
                        }
                        let h = high[w % 2];
                        if w < 2 {
                            k.line(format!("shl.b32 {bit}, {h}, {};", 4 - j));
                        } else if j == 0 {
                            k.line(format!("mov.b32 {bit}, {h};"));
                        } else {
                            k.line(format!("shr.u32 {bit}, {h}, {j};"));
                        }
                        k.line(format!("and.b32 {bit}, {bit}, 0x10101010;"));
                        // (nib & 0x0f0f0f0f) | bit
                        k.line(format!("lop3.b32 {a}, {nib}, 0x0f0f0f0f, {bit}, 0xea;"));
                        *slot = a;
                    }
                    out
                })
                .collect();
            let factors: Vec<[Reg; 4]> = (0..2)
                .map(|e| {
                    let f = [0; 4].map(|_| k.reg(RegClass::F32));
                    k.line(format!(
                        "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{fa_r}+{}];",
                        f[0],
                        f[1],
                        f[2],
                        f[3],
                        128 * (2 * c + e) + tile * KQ_FACTOR_BYTES
                    ));
                    f
                })
                .collect();
            biases.push(
                [0, 1]
                    .map(|e: usize| less_bias(k, [factors[e][0], factors[e][1]], KQ_SUM_BIAS_F32)),
            );
            of_tiles.push((codes, factors));
        }
        for q in 0..own {
            let b = [0; 4].map(|_| k.reg(RegClass::B32));
            k.line(format!(
                "ld.shared.v4.u32 {{{}, {}, {}, {}}}, [{ba}+{}];",
                b[0],
                b[1],
                b[2],
                b[3],
                64 * (c * tokens + 8 * q as u32)
            ));
            for e in 0..2u32 {
                let j = 2 * c + e;
                let sc = [0; 4].map(|_| k.reg(RegClass::F32));
                k.line(format!(
                    "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{sa}+{}];",
                    sc[0],
                    sc[1],
                    sc[2],
                    sc[3],
                    16 * 4 * (j * groups + q as u32)
                ));
                for (tile, (codes, factors)) in of_tiles.iter().enumerate() {
                    let d = [0; 4].map(|_| k.reg(RegClass::B32));
                    k.mma_u8s8_m16n8k32_to(
                        d,
                        codes[e as usize],
                        [b[2 * e as usize], b[2 * e as usize + 1]],
                        *magic,
                    )?;
                    let (f, at) = (factors[e as usize], tile * own + q);
                    let less = biases[tile][e as usize];
                    for (i, rf, nb, nf, da, asum) in [
                        (0, f[0], less[0], f[2], sc[0], sc[2]),
                        (1, f[0], less[0], f[2], sc[1], sc[3]),
                        (2, f[1], less[1], f[3], sc[0], sc[2]),
                        (3, f[1], less[1], f[3], sc[1], sc[3]),
                    ] {
                        let t = scaled_sum(k, d[i], rf, nb);
                        k.line(format!("fma.rn.f32 {t}, {nf}, {asum}, {t};"));
                        terms.add(k, at, i, da, t);
                    }
                }
            }
        }
    }
    Ok(())
}

/// A Q6_K stage (half a super-block): its two nibble chunks and high-bit chunk at `wa` (sub-blocks `0..7` of the
/// half) for every token group (a group past `M` computes what its stale fragments give and stores nothing).
#[allow(clippy::too_many_arguments)]
fn q6_half(
    k: &mut KernelBuilder,
    wa: Reg,
    ba: Reg,
    sa: Reg,
    fa_r: Reg,
    terms: &mut Terms<'_>,
    magic: &[Reg; 4],
    nib_mask: Reg,
    (tokens, own, half0): (u32, usize, u32),
) -> Result<(), EmitError> {
    let (groups, tiles) = (tokens / 8, terms.groups() / own as u32);
    let highs: Vec<[Reg; 4]> = (0..tiles)
        .map(|tile| {
            let high = [0; 4].map(|_| k.reg(RegClass::B32));
            k.line(format!(
                "ld.shared.v4.u32 {{{}, {}, {}, {}}}, [{wa}+{}];",
                high[0],
                high[1],
                high[2],
                high[3],
                1024 + tile * half0
            ));
            high
        })
        .collect();
    for u in 0..2u32 {
        let mut of_tiles = Vec::new();
        let mut biases: Vec<Vec<[Reg; 2]>> = Vec::new();
        for (tile, high) in (0..tiles).zip(&highs) {
            let low = [0; 4].map(|_| k.reg(RegClass::B32));
            k.line(format!(
                "ld.shared.v4.u32 {{{}, {}, {}, {}}}, [{wa}+{}];",
                low[0],
                low[1],
                low[2],
                low[3],
                512 * u + tile * half0
            ));
            let hw = if u == 0 {
                [high[0], high[1]]
            } else {
                [high[2], high[3]]
            };
            // the A registers of sub-blocks 4u + s, rows g and g + 8: bytes 4 (q - 32)
            let mut a_regs = Vec::new();
            for s in 0..4u32 {
                let mut pair = [hw[0]; 2];
                for (row, slot) in pair.iter_mut().enumerate() {
                    let l = low[(s as usize / 2) * 2 + row];
                    let (ls, hs, out) = (
                        k.reg(RegClass::B32),
                        k.reg(RegClass::B32),
                        k.reg(RegClass::B32),
                    );
                    if s % 2 == 0 {
                        k.line(format!("shl.b32 {ls}, {l}, 2;"));
                    } else {
                        k.line(format!("shr.u32 {ls}, {l}, 2;"));
                    }
                    if s == 0 {
                        k.line(format!("and.b32 {hs}, {}, 0xc0c0c0c0;", hw[row]));
                    } else {
                        k.line(format!("shl.b32 {hs}, {}, {};", hw[row], 2 * s));
                        k.line(format!("and.b32 {hs}, {hs}, 0xc0c0c0c0;"));
                    }
                    // (ls & 0x3c3c3c3c) | hs
                    k.line(format!("lop3.b32 {out}, {ls}, {nib_mask}, {hs}, 0xea;"));
                    *slot = out;
                }
                a_regs.push(pair);
            }
            let factors: Vec<[Reg; 2]> = (0..4u32)
                .map(|s| {
                    let f = [k.reg(RegClass::F32), k.reg(RegClass::F32)];
                    k.line(format!(
                        "ld.shared.v2.f32 {{{}, {}}}, [{fa_r}+{}];",
                        f[0],
                        f[1],
                        64 * (4 * u + s) + tile * KQ_FACTOR_BYTES
                    ));
                    f
                })
                .collect();
            biases.push(
                factors
                    .iter()
                    .map(|f| less_bias(k, *f, "0f4A400000"))
                    .collect(),
            );
            of_tiles.push((a_regs, factors));
        }
        for q in 0..own {
            let b = [0; 4].map(|_| k.reg(RegClass::B32));
            k.line(format!(
                "ld.shared.v4.u32 {{{}, {}, {}, {}}}, [{ba}+{}];",
                b[0],
                b[1],
                b[2],
                b[3],
                64 * (u * tokens + 8 * q as u32)
            ));
            for half_block in 0..2u32 {
                let j = 2 * u + half_block;
                let da = [k.reg(RegClass::F32), k.reg(RegClass::F32)];
                k.line(format!(
                    "ld.shared.v2.f32 {{{}, {}}}, [{sa}+{}];",
                    da[0],
                    da[1],
                    8 * 4 * (j * groups + q as u32)
                ));
                for e in 0..2u32 {
                    let s = 2 * half_block + e;
                    for (tile, (a_regs, factors)) in of_tiles.iter().enumerate() {
                        let d = [0; 4].map(|_| k.reg(RegClass::B32));
                        k.mma_s8_m16n8k16_to(d, a_regs[s as usize], b[s as usize], *magic)?;
                        let (f, at) = (factors[s as usize], tile * own + q);
                        let less = biases[tile][s as usize];
                        for (i, rf, nb, dav) in [
                            (0, f[0], less[0], da[0]),
                            (1, f[0], less[0], da[1]),
                            (2, f[1], less[1], da[0]),
                            (3, f[1], less[1], da[1]),
                        ] {
                            let t = scaled_sum(k, d[i], rf, nb);
                            terms.add(k, at, i, dav, t);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// The launch of `kquant_q4k_gather_f32` for `rows` ids of `K` elements: block `(256, 1, 1)` (a warp a
/// super-block), grid `(ceil(K / 2048), rows, 1)`.
///
/// # Errors
/// [`KQuantShapeRefusal`] for a `K` that is not whole super-blocks, no rows, or more than 65,535.
pub fn gather_launch_config(rows: u32, k: u32) -> Result<LaunchConfig, KQuantShapeRefusal> {
    check_k(k)?;
    if rows == 0 {
        return Err(KQuantShapeRefusal::NoTokens);
    }
    if rows > 65_535 {
        return Err(KQuantShapeRefusal::TooManyRowBlocks);
    }
    if u64::from(rows) * u64::from(k) > 1 << 32 {
        return Err(KQuantShapeRefusal::IndexOverflow);
    }
    Ok(LaunchConfig {
        grid: [k.div_ceil(2048), rows, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Builds `kquant_q4k_gather_f32` for `target`. Parameters `table, ids, y, k, vocab`: `table` ggml Q4_K rows (16-byte
/// aligned), `ids` `u32`, `y` `[rows][K]` f32; launch [`gather_launch_config`].
///
/// # Errors
/// A builder error.
pub fn q4k_embedding_gather(target: Target) -> Result<PtxKernel, EmitError> {
    gather(target, false)
}

/// Builds `kquant_q5k_gather_f32` for `target`: as [`q4k_embedding_gather`] over ggml Q5_K rows (176 bytes a block,
/// 16-byte aligned), each code's high bit from the block's `qh`.
///
/// # Errors
/// A builder error.
pub fn q5k_embedding_gather(target: Target) -> Result<PtxKernel, EmitError> {
    gather(target, true)
}

/// Builds `kquant_q6k_gather_f32` for `target`: as [`q4k_embedding_gather`] over ggml Q6_K rows (210 bytes a block, so only 2-byte aligned: every
/// field is read as bytes). Parameters `table, ids, y, k, vocab`; launch [`gather_launch_config`] (a warp a super-block). A lane reads the bytes of
/// two (half, lane) pairs and writes eight elements: `d * scale * (q - 32)`, the product of `d` and the signed 8-bit scale rounded once, then times the
/// exact 6-bit value, as the CPU encoder and the registered decode compute it.
///
/// # Errors
/// A builder error.
pub fn q6k_embedding_gather(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "kquant_q6k_gather_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["table", "ids", "y"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "vocab"] {
        k.param(name, ArgKind::U32)?;
    }
    let (table, ids, y) = (k.ld_param("table")?, k.ld_param("ids")?, k.ld_param("y")?);
    let (kk, vocab) = (k.ld_param("k")?, k.ld_param("vocab")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (tid, lane, sb, nsb, row, id, tmp, sub) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (past, bad) = (pr(&mut k), pr(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {sub}, {lane}, 4;"));
    k.line(format!("mov.u32 {sb}, %ctaid.x;"));
    k.line(format!("shr.u32 {tmp}, {tid}, 5;"));
    k.line(format!("mad.lo.u32 {sb}, {sb}, 8, {tmp};"));
    k.line(format!("shr.u32 {nsb}, {kk}, 8;"));
    k.line(format!("setp.ge.u32 {past}, {sb}, {nsb};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    let (addr, base, al, asc) = (rd(&mut k), rd(&mut k), rd(&mut k), rd(&mut k));
    k.line(format!("mad.wide.u32 {addr}, {row}, 4, {ids};"));
    k.line(format!("ld.global.u32 {id}, [{addr}];"));
    k.line(format!("setp.ge.u32 {bad}, {id}, {vocab};"));
    k.line(format!("min.u32 {id}, {id}, {vocab};"));
    k.line(format!("mad.lo.u32 {tmp}, {id}, {nsb}, {sb};"));
    k.line(format!("mad.wide.u32 {base}, {tmp}, 210, {table};"));
    // al: the block's byte `lane`; asc: the scales (192) of this lane's 16-element sub-block
    k.line(format!("cvt.u64.u32 {al}, {lane};"));
    k.line(format!("add.u64 {al}, {al}, {base};"));
    k.line(format!("cvt.u64.u32 {asc}, {sub};"));
    k.line(format!("add.u64 {asc}, {asc}, {base};"));
    let (word, h16, d) = (r(&mut k), k.reg(RegClass::B16), fr(&mut k));
    k.line(format!("@!{bad} ld.global.nc.u16 {word}, [{base}+208];"));
    k.line(format!("cvt.u16.u32 {h16}, {word};"));
    k.line(format!("cvt.f32.f16 {d}, {h16};"));
    // y + (row * K + sb * 256 + lane) * 4
    let out = rd(&mut k);
    k.line(format!("mul.lo.u32 {tmp}, {row}, {kk};"));
    k.line(format!("mad.lo.u32 {tmp}, {sb}, 256, {tmp};"));
    k.line(format!("add.u32 {tmp}, {tmp}, {lane};"));
    k.line(format!("mad.wide.u32 {out}, {tmp}, 4, {y};"));
    let (ql0, ql1, qh) = (r(&mut k), r(&mut k), r(&mut k));
    let (lo, hi, extra) = (r(&mut k), r(&mut k), r(&mut k));
    let (sc, scf, qf, value) = (r(&mut k), fr(&mut k), fr(&mut k), fr(&mut k));
    for half in 0..2u32 {
        k.line(format!(
            "@!{bad} ld.global.nc.u8 {ql0}, [{al}+{}];",
            64 * half
        ));
        k.line(format!(
            "@!{bad} ld.global.nc.u8 {ql1}, [{al}+{}];",
            64 * half + 32
        ));
        k.line(format!(
            "@!{bad} ld.global.nc.u8 {qh}, [{al}+{}];",
            128 + 32 * half
        ));
        for part in 0..4u32 {
            // the 6-bit code: this part's nibble of ql0 (parts 0 and 2) or ql1 (1 and 3), low for parts 0 and 1, high for 2 and 3, and the two bits of qh
            let source = if part % 2 == 0 { ql0 } else { ql1 };
            if part < 2 {
                k.line(format!("and.b32 {lo}, {source}, 15;"));
            } else {
                k.line(format!("shr.u32 {lo}, {source}, 4;"));
            }
            k.line(format!("shr.u32 {hi}, {qh}, {};", 2 * part));
            k.line(format!("and.b32 {hi}, {hi}, 3;"));
            k.line(format!("shl.b32 {extra}, {hi}, 4;"));
            k.line(format!("or.b32 {lo}, {lo}, {extra};"));
            k.line(format!("sub.s32 {lo}, {lo}, 32;"));
            k.line(format!("cvt.rn.f32.s32 {qf}, {lo};"));
            k.line(format!(
                "@!{bad} ld.global.nc.s8 {sc}, [{asc}+{}];",
                192 + 8 * half + 2 * part
            ));
            k.line(format!("cvt.rn.f32.s32 {scf}, {sc};"));
            k.line(format!("mul.rn.f32 {scf}, {d}, {scf};"));
            k.line(format!("mul.rn.f32 {value}, {scf}, {qf};"));
            k.line(format!("@{bad} mov.b32 {value}, 0x7fc00000;"));
            k.line(format!(
                "st.global.f32 [{out}+{}], {value};",
                4 * (128 * half + 32 * part)
            ));
        }
    }
    k.line("ret;");
    k.finish()
}

fn gather(target: Target, q5: bool) -> Result<PtxKernel, EmitError> {
    let (name, raw) = if q5 {
        ("kquant_q5k_gather_f32", KQ_Q5K_RAW)
    } else {
        ("kquant_q4k_gather_f32", KQ_Q4K_RAW)
    };
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([256, 1, 1])?;
    for name in ["table", "ids", "y"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "vocab"] {
        k.param(name, ArgKind::U32)?;
    }
    let (table, ids, y) = (k.ld_param("table")?, k.ld_param("ids")?, k.ld_param("y")?);
    let (kk, vocab) = (k.ld_param("k")?, k.ld_param("vocab")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let (tid, lane, c, u, sb, nsb, row, id, tmp) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (past, bad) = (pr(&mut k), pr(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {c}, {lane}, 3;"));
    k.line(format!("and.b32 {u}, {lane}, 7;"));
    k.line(format!("mov.u32 {sb}, %ctaid.x;"));
    k.line(format!("shr.u32 {tmp}, {tid}, 5;"));
    k.line(format!("mad.lo.u32 {sb}, {sb}, 8, {tmp};"));
    k.line(format!("shr.u32 {nsb}, {kk}, 8;"));
    k.line(format!("setp.ge.u32 {past}, {sb}, {nsb};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    let addr = rd(&mut k);
    k.line(format!("mad.wide.u32 {addr}, {row}, 4, {ids};"));
    k.line(format!("ld.global.u32 {id}, [{addr}];"));
    k.line(format!("setp.ge.u32 {bad}, {id}, {vocab};"));
    // the block: table + (id * nsb + sb) * 144 (Q5_K 176)
    let hdr = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
    let qw = r(&mut k);
    let base = rd(&mut k);
    k.line(format!("min.u32 {id}, {id}, {vocab};"));
    k.line(format!("mad.lo.u32 {tmp}, {id}, {nsb}, {sb};"));
    k.line(format!("mad.wide.u32 {base}, {tmp}, {raw}, {table};"));
    k.line(format!(
        "@!{bad} ld.global.nc.v4.u32 {{{}, {}, {}, {}}}, [{base}];",
        hdr[0], hdr[1], hdr[2], hdr[3]
    ));
    // the codes start at byte 16 (Q5_K: 48, after the 32 bytes of qh)
    let codes_at = if q5 { 48 } else { 16 };
    k.line(format!("mad.lo.u32 {tmp}, {c}, 32, {codes_at};"));
    k.line(format!("mad.lo.u32 {tmp}, {u}, 4, {tmp};"));
    k.line(format!("cvt.u64.u32 {addr}, {tmp};"));
    k.line(format!("add.u64 {addr}, {addr}, {base};"));
    k.line(format!("@!{bad} ld.global.nc.u32 {qw}, [{addr}];"));
    // Q5_K: qh[4u .. 4u + 3], whose bits 2c and 2c + 1 are the high bits of this lane's elements
    let qh = q5.then(|| {
        let qh = r(&mut k);
        k.line(format!("mad.lo.u32 {tmp}, {u}, 4, 16;"));
        k.line(format!("cvt.u64.u32 {addr}, {tmp};"));
        k.line(format!("add.u64 {addr}, {addr}, {base};"));
        k.line(format!("@!{bad} ld.global.nc.u32 {qh}, [{addr}];"));
        qh
    });
    let (h16, half) = (k.reg(RegClass::B16), r(&mut k));
    let (d, ndmin) = (fr(&mut k), fr(&mut k));
    k.line(format!("cvt.u16.u32 {h16}, {};", hdr[0]));
    k.line(format!("cvt.f32.f16 {d}, {h16};"));
    k.line(format!("shr.u32 {half}, {}, 16;", hdr[0]));
    k.line(format!("cvt.u16.u32 {h16}, {half};"));
    k.line(format!("cvt.f32.f16 {ndmin}, {h16};"));
    k.line(format!("neg.f32 {ndmin}, {ndmin};"));
    // sub-blocks 2c (low nibbles) and 2c + 1 (high): ggml's get_scale_min_k4
    let (scw, mw, hi_part, upper) = (r(&mut k), r(&mut k), r(&mut k), pr(&mut k));
    k.line(format!("setp.ge.u32 {upper}, {c}, 2;"));
    k.line(format!("and.b32 {scw}, {}, 0x3f3f3f3f;", hdr[1]));
    k.line(format!("and.b32 {mw}, {}, 0x3f3f3f3f;", hdr[2]));
    k.line(format!("shr.u32 {hi_part}, {}, 2;", hdr[1]));
    k.line(format!("and.b32 {hi_part}, {hi_part}, 0x30303030;"));
    k.line(format!("and.b32 {tmp}, {}, 0x0f0f0f0f;", hdr[3]));
    k.line(format!("or.b32 {hi_part}, {hi_part}, {tmp};"));
    k.line(format!("selp.b32 {scw}, {hi_part}, {scw}, {upper};"));
    k.line(format!("shr.u32 {hi_part}, {}, 2;", hdr[2]));
    k.line(format!("and.b32 {hi_part}, {hi_part}, 0x30303030;"));
    k.line(format!("shr.u32 {tmp}, {}, 4;", hdr[3]));
    k.line(format!("and.b32 {tmp}, {tmp}, 0x0f0f0f0f;"));
    k.line(format!("or.b32 {hi_part}, {hi_part}, {tmp};"));
    k.line(format!("selp.b32 {mw}, {hi_part}, {mw}, {upper};"));
    let exp23 = r(&mut k);
    k.line(format!("mov.b32 {exp23}, {KQ_EXP23};"));
    // selector of byte 2 (c % 2) of a word as 2^23 + byte
    let sel = r(&mut k);
    k.line(format!("and.b32 {sel}, {c}, 1;"));
    k.line(format!("shl.b32 {sel}, {sel}, 1;"));
    k.line(format!("or.b32 {sel}, {sel}, 0x7650;"));
    let value = |k: &mut KernelBuilder, word: Reg, selector: &str| {
        let (bits, f) = (k.reg(RegClass::B32), k.reg(RegClass::F32));
        k.line(format!("prmt.b32 {bits}, {word}, {exp23}, {selector};"));
        k.line(format!("mov.b32 {f}, {bits};"));
        k.line(format!("sub.rn.f32 {f}, {f}, 0f4B000000;"));
        f
    };
    let sel1 = r(&mut k);
    k.line(format!("add.u32 {sel1}, {sel}, 1;"));
    let (lo, hi) = (r(&mut k), r(&mut k));
    k.line(format!("and.b32 {lo}, {qw}, 0x0f0f0f0f;"));
    k.line(format!("shr.u32 {hi}, {qw}, 4;"));
    k.line(format!("and.b32 {hi}, {hi}, 0x0f0f0f0f;"));
    if let Some(qh) = qh {
        // bit 2c of each byte to bit 4 for the low nibbles, bit 2c + 1 for the high ones
        let (shift, bits) = (r(&mut k), r(&mut k));
        k.line(format!("shl.b32 {shift}, {c}, 1;"));
        for (codes, extra) in [(lo, 0), (hi, 1)] {
            k.line(format!("add.u32 {tmp}, {shift}, {extra};"));
            k.line(format!("shr.u32 {bits}, {qh}, {tmp};"));
            k.line(format!("shl.b32 {bits}, {bits}, 4;"));
            k.line(format!("and.b32 {bits}, {bits}, 0x10101010;"));
            k.line(format!("or.b32 {codes}, {codes}, {bits};"));
        }
    }
    let mut outs = Vec::new();
    for (selector, codes) in [(sel, lo), (sel1, hi)] {
        let scf = value(&mut k, scw, &selector.to_string());
        let mf = value(&mut k, mw, &selector.to_string());
        let (dsc, nmin) = (fr(&mut k), fr(&mut k));
        k.line(format!("mul.rn.f32 {dsc}, {d}, {scf};"));
        k.line(format!("mul.rn.f32 {nmin}, {ndmin}, {mf};"));
        let four: Vec<Reg> = (0..4)
            .map(|i| {
                let qf = value(&mut k, codes, &format!("0x{:x}", 0x7650 + i));
                // both products exact (q < 32): d * sc * q - dmin * m rounded once
                k.line(format!("fma.rn.f32 {qf}, {dsc}, {qf}, {nmin};"));
                k.line(format!("@{bad} mov.b32 {qf}, 0x7fc00000;"));
                qf
            })
            .collect();
        outs.push(four);
    }
    // y + (row * K + sb * 256 + 64 c + 4 u) * 4, and 32 elements on for the high nibbles
    k.line(format!("mul.lo.u32 {tmp}, {row}, {kk};"));
    k.line(format!("mad.lo.u32 {tmp}, {sb}, 256, {tmp};"));
    k.line(format!("mad.lo.u32 {tmp}, {c}, 64, {tmp};"));
    k.line(format!("mad.lo.u32 {tmp}, {u}, 4, {tmp};"));
    k.line(format!("mad.wide.u32 {addr}, {tmp}, 4, {y};"));
    for (h, four) in outs.iter().enumerate() {
        k.line(format!(
            "st.global.v4.f32 [{addr}+{}], {{{}, {}, {}, {}}};",
            128 * h,
            four[0],
            four[1],
            four[2],
            four[3]
        ));
    }
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kernels_build_for_both_targets_within_the_shared_memory() {
        for target in [Target::Sm86, Target::Sm121a] {
            for q6 in [false, true] {
                for (rt, groups) in [(1, 1), (2, 1), (2, 2), (2, 4), (4, 4), (4, 8), (8, 4)] {
                    let kernel = if q6 {
                        q6k_gemm(target, rt, groups)
                    } else {
                        q4k_gemm(target, rt, groups)
                    }
                    .unwrap();
                    let text = kernel.image.text();
                    let mmas = if q6 { 8 } else { 4 } * groups;
                    assert_eq!(text.matches("mma.sync.aligned").count(), mmas);
                    assert_eq!(text.matches("STAGE:").count(), 1);
                    assert!(kernel.descriptor.bounds.static_shared_bytes <= KQ_SHARED_LIMIT);
                    assert_eq!(kernel.descriptor.bounds.max_local_bytes, 0);
                    assert!(
                        stage_layout(
                            target,
                            if q6 { Format::Q6K } else { Format::Q4K },
                            rt,
                            groups
                        )[4] >= 2
                    );
                }
            }
            for (rt, groups) in [(1, 1), (2, 1), (4, 2), (4, 4)] {
                for q6 in [false, true] {
                    let kernel = if q6 {
                        q6k_gemm_split(target, rt, groups)
                    } else {
                        q4k_gemm_split(target, rt, groups)
                    }
                    .unwrap();
                    assert!(kernel.descriptor.name.contains("_split_"));
                    assert_eq!(kernel.descriptor.args.len(), 12);
                }
            }
            assert!(
                kquant_quantize_activations(target)
                    .unwrap()
                    .image
                    .text()
                    .contains("cvt.rni.s32.f32")
            );
            let silu = kquant_silu_quantize_activations(target).unwrap();
            assert_eq!(silu.descriptor.args.len(), 7);
            assert!(silu.image.text().contains("cvt.rni.s32.f32"));
            assert!(
                q4k_embedding_gather(target)
                    .unwrap()
                    .image
                    .text()
                    .contains("st.global.v4.f32")
            );
        }
    }

    /// The SHA-256 of the PTX text of every Q4_K, Q5_K and Q6_K kernel for `target`, in a fixed order: the plain and split
    /// products at every tiling of one to eight row tiles and token groups, the chained products of two and four warps, the
    /// two activation quantisers and the three gathers.
    fn kquant_text_digest(target: Target) -> String {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        let mut add = |kernel: Result<PtxKernel, EmitError>| {
            hash.update(kernel.expect("the kernel builds").image.text().as_bytes());
        };
        for rt in [1, 2, 4, 8] {
            for groups in [1, 2, 4, 8] {
                add(q4k_gemm(target, rt, groups));
                add(q4k_gemm_split(target, rt, groups));
                add(q5k_gemm(target, rt, groups));
                add(q5k_gemm_split(target, rt, groups));
                add(q6k_gemm(target, rt, groups));
                add(q6k_gemm_split(target, rt, groups));
            }
        }
        for warps in [2, 4] {
            add(q4k_gemm_chain(target, warps));
            add(q5k_gemm_chain(target, warps));
            add(q6k_gemm_chain(target, warps));
        }
        add(kquant_quantize_activations(target));
        add(kquant_silu_quantize_activations(target));
        add(q4k_embedding_gather(target));
        add(q5k_embedding_gather(target));
        add(q6k_embedding_gather(target));
        hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }

    /// The text of every Q4_K, Q5_K and Q6_K kernel is the one its card tests and golden files were measured on: the block in
    /// three operations (ADR-0050 amendment of 2026-12-25). A change to one of those kernels changes a digest and is measured
    /// before the digests move.
    #[test]
    fn the_kquant_kernels_are_the_same_text() {
        assert_eq!(
            (
                kquant_text_digest(Target::Sm86),
                kquant_text_digest(Target::Sm121a)
            ),
            (
                "483e6b3f6832e87ab1b48ddbad554e2a4c73ae82fcaa9408f1096a1c90d0e6a7".to_owned(),
                "8ad1698090d04bcc7ddc32434f17523a57c806e36ecc2b604e99f63fb0637809".to_owned()
            )
        );
    }

    #[test]
    fn every_shape_outside_the_contract_is_refused_by_name() {
        assert_eq!(
            product_launch_config(4000, 16, 1, 2, 1),
            Err(KQuantShapeRefusal::KNotAMultipleOf256(4000))
        );
        assert_eq!(
            product_launch_config(4096, 24, 1, 2, 1),
            Err(KQuantShapeRefusal::NNotAMultipleOf16(24))
        );
        assert_eq!(
            product_launch_config(4096, 16, 0, 2, 1),
            Err(KQuantShapeRefusal::NoTokens)
        );
        assert_eq!(
            product_launch_config(4096, 16, 1, 3, 1),
            Err(KQuantShapeRefusal::BadTiling)
        );
        assert_eq!(
            product_launch_config(4096, 1 << 20, 1 << 13, 2, 4),
            Err(KQuantShapeRefusal::IndexOverflow)
        );
        assert_eq!(
            quantize_launch_config(128, 1),
            Err(KQuantShapeRefusal::KNotAMultipleOf256(128))
        );
        assert_eq!(
            gather_launch_config(0, 4096),
            Err(KQuantShapeRefusal::NoTokens)
        );
        let decode = product_launch_config(4096, 11264, 7, 2, 1).unwrap();
        assert_eq!((decode.grid, decode.block), ([1, 352, 1], [64, 1, 1]));
        // 2008 row tiles: the last block of four holds two
        assert_eq!(
            product_launch_config(4096, 32128, 100, 4, 4).unwrap().grid,
            [4, 502, 1]
        );
        assert_eq!(quantize_launch_config(4096, 3).unwrap().grid, [12, 1, 1]);
        assert_eq!(gather_launch_config(5, 4096).unwrap().grid, [2, 5, 1]);
        assert_eq!(product_tiling(Target::Sm86, 1), (2, 1));
        assert_eq!(product_tiling(Target::Sm86, 17), (4, 4));
        assert_eq!(product_tiling(Target::Sm121a, 17), (4, 2));
        assert_eq!(product_tiling(Target::Sm121a, 32), (4, 2));
        assert_eq!(product_tiling(Target::Sm121a, 33), (4, 4));
        assert_eq!(product_tiling(Target::Sm86, 33), (4, 4));
    }

    #[test]
    fn the_q4k_repack_puts_every_byte_where_the_kernel_reads_it() {
        let mut raw = vec![0u8; 32 * 2 * KQ_Q4K_RAW];
        for (i, byte) in raw.iter_mut().enumerate() {
            *byte = (i * 131 + i / 144) as u8;
        }
        let packed = repack_q4k(&raw, 32, 512);
        for row in 0..32 {
            for b in 0..2 {
                let block = &raw[(row * 2 + b) * KQ_Q4K_RAW..(row * 2 + b + 1) * KQ_Q4K_RAW];
                let base = ((row / 16) * 2 + b) * KQ_Q4K_TILE as usize;
                let (r, g, upper) = (row % 16, row % 8, row / 8 % 2);
                assert_eq!(&packed[base + 16 * r..base + 16 * r + 16], &block[..16]);
                for c in 0..4 {
                    for t in 0..4 {
                        let lane = base + 256 + 512 * c + 16 * (4 * g + t);
                        for (half, word) in [(0, upper), (16, 2 + upper)] {
                            let from = 16 + 32 * c + half + 4 * t;
                            assert_eq!(
                                &packed[lane + 4 * word..lane + 4 * word + 4],
                                &block[from..from + 4],
                                "row {row} block {b} chunk {c} lane quad {t}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_q5k_kernels_build_for_both_targets_within_the_shared_memory() {
        for target in [Target::Sm86, Target::Sm121a] {
            for (rt, groups) in [
                (1, 1),
                (2, 1),
                (2, 2),
                (2, 4),
                (4, 1),
                (4, 2),
                (4, 4),
                (4, 8),
                (8, 4),
                (8, 8),
            ] {
                assert!(stage_layout(target, Format::Q5K, rt, groups)[4] >= 2);
                for split in [false, true] {
                    let kernel = if split {
                        q5k_gemm_split(target, rt, groups)
                    } else {
                        q5k_gemm(target, rt, groups)
                    }
                    .unwrap();
                    let text = kernel.image.text();
                    assert_eq!(text.matches("mma.sync.aligned").count(), 4 * groups);
                    assert_eq!(text.matches("lop3.b32").count(), 16);
                    assert!(kernel.descriptor.bounds.static_shared_bytes <= KQ_SHARED_LIMIT);
                    assert_eq!(kernel.descriptor.bounds.max_local_bytes, 0);
                    assert_eq!(kernel.descriptor.args.len(), if split { 12 } else { 8 });
                }
            }
            for warps in [2, 4] {
                let kernel = q5k_gemm_chain(target, warps).unwrap();
                assert_eq!(kernel.image.text().matches("mma.sync.aligned").count(), 4);
                assert!(kernel.descriptor.bounds.static_shared_bytes <= KQ_SHARED_LIMIT);
            }
            let gather = q5k_embedding_gather(target).unwrap();
            assert!(gather.image.text().contains(", 176, "));
        }
    }

    /// The 256 codes (0..31) of a ggml Q5_K block in element order (`dequantize_row_q5_K`).
    fn q5k_codes(block: &[u8]) -> Vec<u8> {
        let (qh, qs) = (&block[16..48], &block[48..176]);
        (0..256)
            .map(|e| {
                let (c, within) = (e / 64, e % 64);
                let (l, j) = (within % 32, 2 * c + within / 32);
                let byte = qs[32 * c + l];
                let nib = if within < 32 { byte & 15 } else { byte >> 4 };
                nib | (((qh[l] >> j) & 1) << 4)
            })
            .collect()
    }

    #[test]
    fn the_q5k_repack_round_trips_every_code() {
        let (n, k) = (32, 512);
        let mut raw = vec![0u8; n * k / 256 * KQ_Q5K_RAW];
        for (i, byte) in raw.iter_mut().enumerate() {
            *byte = (i * 37 + i / 176 * 11 + i / 7) as u8;
        }
        let packed = repack_q5k(&raw, n, k);
        let half0 = KQ_Q5K_HALF0 as usize;
        for row in 0..n {
            for b in 0..2 {
                let at = (row * 2 + b) * KQ_Q5K_RAW;
                let block = &raw[at..at + KQ_Q5K_RAW];
                let base = ((row / 16) * 2 + b) * KQ_Q5K_TILE as usize;
                let (r, g, upper) = (row % 16, row % 8, row / 8 % 2);
                assert_eq!(&packed[base + 16 * r..base + 16 * r + 16], &block[..16]);
                for (e, &code) in q5k_codes(block).iter().enumerate() {
                    // sub-block j (chunk c = j / 2, low or high nibble), element l = off + 4t + i of the chunk
                    let (j, l) = (e / 32, e % 32);
                    let (c, (off, t, i)) = (j / 2, (l / 16, l % 16 / 4, l % 4));
                    let (h, jl) = (c / 2, j % 4);
                    let start = base + h * half0 + if h == 0 { 256 } else { 0 };
                    let lane = 4 * g + t;
                    // the kernel's word `w = 2 off + upper` of the chunk and its high-bit word `upper`
                    let word = start + 256 + 512 * (c % 2) + 16 * lane + 4 * (2 * off + upper);
                    let hw = start + 8 * lane + 4 * upper;
                    let (cw, hb) = (packed[word + i], packed[hw + i]);
                    let nib = if j % 2 == 0 { cw & 15 } else { cw >> 4 };
                    let top = if off == 0 {
                        (hb >> jl) & 1
                    } else {
                        (hb >> (4 + jl)) & 1
                    };
                    assert_eq!(nib | (top << 4), code, "row {row} block {b} element {e}");
                }
            }
        }
    }

    /// **Every tile of the `Q4_0` road keeps a ring of at least two stages on every target**, and a decode tile on the
    /// GB10 at least as deep as elsewhere. **Mutation.** A cap of one stage, or the GB10's cap below four: this fails.
    #[test]
    fn every_tile_of_the_q40_road_keeps_a_ring_of_two_stages_or_more() {
        for format in [Format::Q40, Format::Affine4, Format::Affine8] {
            for rt in [1, 2, 4, 8] {
                for groups in [1, 2, 4, 8] {
                    let depths =
                        Target::ALL.map(|target| stage_layout(target, format, rt, groups)[4]);
                    assert!(
                        depths.iter().all(|&depth| depth >= 2),
                        "{rt}x{groups}: {depths:?}"
                    );
                    assert!(depths[2] >= depths[0], "{rt}x{groups}: {depths:?}");
                }
            }
        }
    }

    #[test]
    fn the_q6k_repack_round_trips_every_code() {
        // a block whose codes are distinct functions of the element: every bit of the layout is checked
        let mut raw = vec![0u8; 16 * KQ_Q6K_RAW];
        for (i, byte) in raw.iter_mut().enumerate() {
            *byte = (i * 37 + i / 210 * 11) as u8;
        }
        let packed = repack_q6k(&raw, 16, 256);
        for row in 0..16 {
            let codes = q6k_codes(&raw[row * KQ_Q6K_RAW..]);
            for (e, &code) in codes.iter().enumerate() {
                let (kblk, within) = (e / 16, e % 16);
                let (t, i) = (within / 4, within % 4);
                let (u, s) = (kblk / 4, kblk % 4);
                let (g, upper) = (row % 8, row / 8);
                let lane = 4 * g + t;
                let half = (u / 2) * KQ_Q6K_HALF0 as usize;
                let lw = packed[half + (u % 2) * 512 + lane * 16 + 4 * ((s / 2) * 2 + upper) + i];
                let nib = if s % 2 == 0 { lw & 15 } else { lw >> 4 };
                let hw = packed[half + 1024 + lane * 16 + 4 * ((u % 2) * 2 + upper) + i];
                let top = ((hw >> (6 - 2 * s)) & 3) ^ 2;
                assert_eq!(nib | (top << 4), code, "row {row} element {e}");
                // the byte the kernel builds is 4 (q - 32)
                let byte = (nib << 2) | ((hw << (2 * s)) & 0xc0);
                assert_eq!(i32::from(byte as i8), 4 * (i32::from(code) - 32));
            }
            let block = &raw[row * KQ_Q6K_RAW..(row + 1) * KQ_Q6K_RAW];
            for (sc, &byte) in block[192..208].iter().enumerate() {
                let at = (sc / 8) * KQ_Q6K_HALF0 as usize + 1536 + 8 * row + sc % 8;
                assert_eq!(packed[at], byte ^ 0x80, "row {row} scale {sc}");
            }
            assert_eq!(&packed[1664 + 2 * row..1666 + 2 * row], &block[208..210]);
        }
    }
}
