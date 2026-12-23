// =============================================================================
// File: mxfp4_gemm_s8.rs
// Description: The W4A4 MXFP4 matrix product for cards without a block-scaled FP4 `mma` (sm_86), in two
//              kernels: `mxfp4_decode_activations` turns the quantised activations' E2M1 codes into `s8` `mma`
//              B fragments once (and their E8M0 scales into f32 factors), and `mxfp4_w4a4_gemm_s8` decodes each
//              weight code once per 32-token tile, runs one integer `mma` per 32-element block and applies the
//              two E8M0 scales to the block's exact sum. Resident layout and `out[token][row]` f32 output as
//              `mxfp4_gemm`. The engine runs `mxfp4_w4a4_gemm_s8_paired` (the same bits) or, for wide products,
//              `mxfp4_w4a4_gemm_s8_tiled` (shared-memory stages, 128 or 64 rows by 32 tokens a block):
//              `engine::s8_product` chooses.
// Example: mxfp4_w4a4_gemm_s8(Target::Sm86, 1)?
// =============================================================================

//! **Layout** is that of [`super::mxfp4_gemm`]: code bytes `K / 2` and scale bytes `K / 32` a row, block `b` of a
//! row the sixteen bytes `b * 16 ..` with element `j` in the low nibble of byte `j` and element `j + 16` in the high
//! nibble.
//!
//! **Integer products.** An E2M1 value is 0, 0.5, 1, 1.5, 2, 3, 4 or 6 (times a sign); twice it is the integer
//! 0, 1, 2, 3, 4, 6, 8, 12. A block's 32 elements are one `mma.m16n8k32.s8`: the sum of 32 products of such
//! integers is exact in `s32` whatever the order, and a quarter of it is the block's partial sum. Lane `t` of a
//! group supplies the elements `4t .. 4t+3` (the low nibbles of bytes `4t .. 4t+3` of the block, one `s8` register)
//! and `4t+16 .. 4t+19` (their high nibbles, the other), weights and activations alike, which is the fragment
//! layout of the instruction.
//!
//! **Tile-major weights.** The kernel reads weights in a layout built for it, [`repack_weights`] of the resident
//! one: for each 16-row tile and block, the 256 bytes of the 32 lanes in lane order, lane `(g, t)` holding the
//! eight bytes `row g word t` then `row g+8 word t` (word `t` the bytes `4t .. 4t+3` of the row's block), so a
//! warp's weight load is one contiguous 256-byte read; the scale bytes of a (tile, block) are its sixteen rows'
//! in row order. Activations keep the resident layout; their scales reach the product as the f32 factors `xsf`
//! that the decode kernel writes (a factor per token and block).
//!
//! **Activations** are decoded once: `xb` holds, for token `i`, block `b`, lane `t`, the eight bytes (low-nibble
//! register, high-nibble register) at byte `((i * K/32 + b) * 4 + t) * 8`, `M * K` bytes in all, unscaled.
//!
//! **Scales.** `partial * 2^(ea-127) * 2^(eb-127)` is exact (a power of two), added to the running f32 sum in
//! block order with one fused multiply-add. An E8M0 byte of 255 is NaN (poisoning every product that reads it,
//! as the quantiser intends); byte 0 is `2^-127`.
//!
//! **Numerics against the block-scaled kernel.** The products are exact in both; what differs is the
//! accumulation inside the `mma` and the order in which the block partials meet the running sum, so the two
//! agree bit for bit where every partial sum is exactly representable in f32 and are otherwise compared
//! with the exact f64 sum under a bound relative to the sum of term magnitudes. (Here the block sum is an
//! integer, so only the f32 chain over blocks rounds.)
//!
//! **Canonical depth 3 (ADR-0049).** The contraction is cut into eight pieces of `K / 8` elements, one warp of
//! the block each, so a tile of 16 rows is 256 threads; each warp sums its piece from zero in block order, and
//! the eight sums meet through shared memory in the balanced tree `((p0 + p1) + (p2 + p3)) + ((p4 + p5) +
//! (p6 + p7))`, which is what `rank_tree_adds(8)` names. A tensor group of 2, 4 or 8 cards that gives each card
//! 4, 2 or 1 whole pieces and adds their sums by the same tree therefore answers one card's bits.
//!
//! **Row invariance.** A token is one column of the B operand of one of a tile's token groups, and its sum is
//! a fixed function of its own data whatever the other columns hold; nothing is atomic and the cut is fixed.
//!
//! Launch of the product: block `(256, 1, 1)`, a 16-row tile of `8 * groups` tokens per block, grid `(N / 16, ceil(M / (8 * groups)), 1)`;
//! `N` a multiple of 16, `K` a multiple of 1024, `M >= 1`, `M * N <= 2^32` and `M * K <= 2^32`;
//! [`launch_config`] refuses every other shape. Launch of the decode: block `(128, 1, 1)`, grid
//! `(ceil(M * K / 8 / 128), 1, 1)`; [`decode_launch_config`].

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// One card's contraction is cut into this many pieces (ADR-0049's canonical depth 3), one per warp of a block.
pub const CANONICAL_PIECES: u32 = 8;
/// Blocks of 32 a piece is a multiple of: the loop's four-block turn.
const PIECE_GRANULE_BLOCKS: u32 = 4;
/// Repacks `n` rows of the resident layout (`data` `K / 2` bytes a row, `scales` `K / 32` a row) into the
/// tile-major layout [`mxfp4_w4a4_gemm_s8`] reads. Returns `(data, scales)` of the same sizes.
///
/// # Panics
/// For an `n` that is not a multiple of 16, a `k` that is not a multiple of 32, or slices of other sizes.
#[must_use]
pub fn repack_weights(data: &[u8], scales: &[u8], n: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    assert!(
        n.is_multiple_of(16) && k.is_multiple_of(32),
        "n % 16 and k % 32"
    );
    let blocks = k / 32;
    assert_eq!((data.len(), scales.len()), (n * k / 2, n * blocks));
    let (mut packed, mut packed_scales) = (vec![0u8; data.len()], vec![0u8; scales.len()]);
    for tile in 0..n / 16 {
        for block in 0..blocks {
            let at = (tile * blocks + block) * 256;
            for lane in 0..32 {
                let (g, t) = (lane / 4, lane % 4);
                for (half, row) in [(0, tile * 16 + g), (4, tile * 16 + g + 8)] {
                    let from = row * (k / 2) + block * 16 + 4 * t;
                    packed[at + lane * 8 + half..at + lane * 8 + half + 4]
                        .copy_from_slice(&data[from..from + 4]);
                }
            }
            for r in 0..16 {
                packed_scales[(tile * blocks + block) * 16 + r] =
                    scales[(tile * 16 + r) * blocks + block];
            }
        }
    }
    (packed, packed_scales)
}

/// The token groups of eight a warp's tile holds for `m` tokens: one for up to 8 tokens, two up to 16, three up to
/// 24, else four. More groups reuse each decoded weight for more tokens but cost registers, which cost occupancy;
/// three for 17..24 tokens computes no dead fourth group and keeps the four-block loop turn.
#[must_use]
pub const fn token_groups(m: u32) -> usize {
    if m <= 8 {
        1
    } else if m <= 16 {
        2
    } else if m <= 24 {
        3
    } else {
        4
    }
}

/// Why a shape is refused before any driver call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bf16MxShapeRefusal {
    /// `K` is zero or not a multiple of 1024 (eight pieces of whole four-block turns).
    KNotAMultipleOf1024(u32),
    /// A product of fewer than eight pieces: `K` is zero or not `pieces` whole four-block turns, or `pieces` is
    /// not 1, 2, 4 or 8.
    KNotWholePieces {
        k: u32,
        pieces: u32,
    },
    /// `N` is zero or not a multiple of 16 (the kernel has no row guard).
    NNotAMultipleOf16(u32),
    NoTokens,
    /// `M * N` outputs or `M * K` activations overflow a 32-bit index.
    IndexOverflow,
    /// More token tiles (or, for the tiled product, row blocks) than a grid's y extent holds.
    TooManyTokenTiles,
}

fn check_k_and_m(k: u32, m: u32, pieces: u32) -> Result<(), Bf16MxShapeRefusal> {
    let granule = 32 * PIECE_GRANULE_BLOCKS * pieces;
    if !matches!(pieces, 1 | 2 | 4 | 8) || k == 0 || !k.is_multiple_of(granule) {
        return Err(if pieces == CANONICAL_PIECES {
            Bf16MxShapeRefusal::KNotAMultipleOf1024(k)
        } else {
            Bf16MxShapeRefusal::KNotWholePieces { k, pieces }
        });
    }
    if m == 0 {
        return Err(Bf16MxShapeRefusal::NoTokens);
    }
    if u64::from(m) * u64::from(k) > 1 << 32 {
        return Err(Bf16MxShapeRefusal::IndexOverflow);
    }
    Ok(())
}

/// The launch of `mxfp4_w4a4_gemm_s8` for `K`, `N` and `M` (tokens), or the reason the shape is refused.
///
/// # Errors
/// [`Bf16MxShapeRefusal`] naming the violated part of the kernel's contract.
pub fn launch_config(k: u32, n: u32, m: u32) -> Result<LaunchConfig, Bf16MxShapeRefusal> {
    launch_config_pieces(k, n, m, CANONICAL_PIECES)
}

/// The launch of `mxfp4_w4a4_gemm_s8_pieces` of `pieces` warps for `K`, `N` and `M`: block `(32 * pieces, 1, 1)`,
/// `K` a multiple of `128 * pieces`, the rest as [`launch_config`].
///
/// # Errors
/// [`Bf16MxShapeRefusal`] naming the violated part of the kernel's contract.
pub fn launch_config_pieces(
    k: u32,
    n: u32,
    m: u32,
    pieces: u32,
) -> Result<LaunchConfig, Bf16MxShapeRefusal> {
    check_k_and_m(k, m, pieces)?;
    if n == 0 || !n.is_multiple_of(16) {
        return Err(Bf16MxShapeRefusal::NNotAMultipleOf16(n));
    }
    if u64::from(m) * u64::from(n) > 1 << 32 {
        return Err(Bf16MxShapeRefusal::IndexOverflow);
    }
    let tiles = m.div_ceil(8 * token_groups(m) as u32);
    if tiles > 65_535 {
        return Err(Bf16MxShapeRefusal::TooManyTokenTiles);
    }
    Ok(LaunchConfig {
        grid: [n / 16, tiles, 1],
        block: [32 * pieces, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The launch of `mxfp4_decode_activations` for `K` and `M`.
///
/// # Errors
/// [`Bf16MxShapeRefusal`] for a `K` or `M` outside the contract.
pub fn decode_launch_config(k: u32, m: u32) -> Result<LaunchConfig, Bf16MxShapeRefusal> {
    decode_launch_config_pieces(k, m, CANONICAL_PIECES)
}

/// The launch of `mxfp4_decode_activations` for the `K` of a product of `pieces` pieces.
///
/// # Errors
/// [`Bf16MxShapeRefusal`] for a `K` or `M` outside the contract.
pub fn decode_launch_config_pieces(
    k: u32,
    m: u32,
    pieces: u32,
) -> Result<LaunchConfig, Bf16MxShapeRefusal> {
    check_k_and_m(k, m, pieces)?;
    let lanes = u64::from(m) * u64::from(k) / 8;
    Ok(LaunchConfig {
        grid: [
            u32::try_from(lanes.div_ceil(128)).expect("at most 2^29 blocks"),
            1,
            1,
        ],
        block: [128, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The four `s8` registers of the lookup tables: magnitudes 0..3, 4..7, and their negations, as `prmt` sources.
pub(super) fn int8_tables(k: &mut KernelBuilder) -> [Reg; 4] {
    let tables = [
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    ];
    for (reg, value) in tables
        .iter()
        .zip([0x0302_0100_u32, 0x0C08_0604, 0xFDFE_FF00, 0xF4F8_FAFC])
    {
        k.line(format!("mov.b32 {reg}, 0x{value:08x};"));
    }
    tables
}

/// The `s8` register of the four E2M1 nibbles in byte lanes 0..3 of `word >> shift`, each as twice its value
/// (0, 1, 2, 3, 4, 6, 8, 12 and their negatives), looked up with `prmt` on the magnitude and selected by the sign.
fn decode(
    k: &mut KernelBuilder,
    word: Reg,
    shift: u32,
    tables: &[Reg; 4],
) -> Result<Reg, EmitError> {
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (x, m, sel, t, pos, neg, sign, out) = (r(k), r(k), r(k), r(k), r(k), r(k), r(k), r(k));
    k.line(format!("shr.u32 {x}, {word}, {shift};"));
    k.line(format!("and.b32 {x}, {x}, 0x0f0f0f0f;"));
    k.line(format!("and.b32 {m}, {x}, 0x07070707;"));
    // the four 3-bit magnitudes into the four selector nibbles of `prmt`
    k.line(format!("and.b32 {sel}, {m}, 0x0007;"));
    for (shift, mask) in [(4, "0x0070"), (8, "0x0700"), (12, "0x7000")] {
        k.line(format!("shr.u32 {t}, {m}, {shift};"));
        k.line(format!("and.b32 {t}, {t}, {mask};"));
        k.line(format!("or.b32 {sel}, {sel}, {t};"));
    }
    k.line(format!(
        "prmt.b32 {pos}, {}, {}, {sel};",
        tables[0], tables[1]
    ));
    k.line(format!(
        "prmt.b32 {neg}, {}, {}, {sel};",
        tables[2], tables[3]
    ));
    // bytes of 0xff where the nibble's sign bit is set
    k.line(format!("shr.u32 {sign}, {x}, 3;"));
    k.line(format!("and.b32 {sign}, {sign}, 0x01010101;"));
    k.line(format!("mul.lo.u32 {sign}, {sign}, 255;"));
    k.line(format!("lop3.b32 {out}, {pos}, {neg}, {sign}, 0xd8;"));
    Ok(out)
}

/// The two `prmt` sources of [`decode_paired`]'s sign masks: byte 0 of the pair is 0, byte 4 is 0xff.
pub(super) fn mask_sources(k: &mut KernelBuilder) -> [Reg; 2] {
    let (zero, ones) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    k.line(format!("mov.b32 {zero}, 0;"));
    k.line(format!("mov.b32 {ones}, 255;"));
    [zero, ones]
}

/// The two `s8` registers of the eight E2M1 nibbles of `word` in nibble order (nibbles 0..3, then 4..7), each as
/// twice its value: the magnitudes looked up with `prmt` straight from the nibbles, the sign of each selecting the
/// negated table through a byte mask that a second `prmt` makes of the sign bits.
pub(super) fn decode_paired(
    k: &mut KernelBuilder,
    word: Reg,
    tables: &[Reg; 4],
    masks: [Reg; 2],
) -> (Reg, Reg) {
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let (m, mh, s, sh) = (r(k), r(k), r(k), r(k));
    k.line(format!("and.b32 {m}, {word}, 0x77777777;"));
    k.line(format!("shr.u32 {mh}, {m}, 16;"));
    // a sign bit (bit 3 of its nibble) as selector 4, which picks the 0xff byte, against selector 0, the zero
    k.line(format!("shr.u32 {s}, {word}, 1;"));
    k.line(format!("and.b32 {s}, {s}, 0x44444444;"));
    k.line(format!("shr.u32 {sh}, {s}, 16;"));
    let mut out = [m, m];
    for (half, (sel, sign)) in [(m, s), (mh, sh)].into_iter().enumerate() {
        let (pos, neg, mask, value) = (r(k), r(k), r(k), r(k));
        k.line(format!(
            "prmt.b32 {pos}, {}, {}, {sel};",
            tables[0], tables[1]
        ));
        k.line(format!(
            "prmt.b32 {neg}, {}, {}, {sel};",
            tables[2], tables[3]
        ));
        k.line(format!(
            "prmt.b32 {mask}, {}, {}, {sign};",
            masks[0], masks[1]
        ));
        k.line(format!("lop3.b32 {value}, {pos}, {neg}, {mask}, 0xd8;"));
        out[half] = value;
    }
    (out[0], out[1])
}

/// The f32 `2^(e-127)` of an E8M0 byte in `byte`: 0 is `2^-127`, 255 is NaN.
pub(super) fn scale_factor(k: &mut KernelBuilder, byte: Reg) -> Reg {
    let bits = k.reg(RegClass::B32);
    let (zero, nan) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    let factor = k.reg(RegClass::F32);
    k.line(format!("shl.b32 {bits}, {byte}, 23;"));
    k.line(format!("setp.eq.u32 {zero}, {byte}, 0;"));
    k.line(format!("selp.b32 {bits}, 0x00400000, {bits}, {zero};"));
    k.line(format!("setp.eq.u32 {nan}, {byte}, 255;"));
    k.line(format!("selp.b32 {bits}, 0x7fc00000, {bits}, {nan};"));
    k.line(format!("mov.b32 {factor}, {bits};"));
    factor
}

/// Emits [`mxfp4_decode_activations_paired`]'s work for the block a warp has just quantised, so the operands of the
/// products need no kernel of their own: `byte` is lane `l`'s code byte of lanes `0..16` (the bytes the quantiser stores
/// at `x_data + 16 w + l`), `eb` the block's scale byte, `w` the block's index; lanes 0..4 store their eight decoded
/// bytes at `xb + 8 (4 w + lane)` and lane 0 the scale's `f32` factor at `xsf + 4 w`, the bits the decode kernel
/// stores. Every lane of the warp must call it.
pub(crate) fn emit_block_decode(
    k: &mut KernelBuilder,
    byte: Reg,
    eb: Reg,
    lane: Reg,
    w: Reg,
    xb: Reg,
    xsf: Reg,
) -> Result<(), EmitError> {
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    // lane `t` of the block's first four assembles the little-endian word of bytes `4t..4t+3`
    let (t, source, clean, word, part, shifted) = (r(k), r(k), r(k), r(k), r(k), r(k));
    k.line(format!("and.b32 {clean}, {byte}, 255;"));
    k.line(format!("and.b32 {t}, {lane}, 3;"));
    k.line(format!("shl.b32 {source}, {t}, 2;"));
    k.line(format!("mov.b32 {word}, 0;"));
    for i in 0..4u32 {
        k.line(format!("add.u32 {shifted}, {source}, {i};"));
        k.line(format!(
            "shfl.sync.idx.b32 {part}, {clean}, {shifted}, 0x1f, 0xffffffff;"
        ));
        k.line(format!("shl.b32 {part}, {part}, {};", 8 * i));
        k.line(format!("or.b32 {word}, {word}, {part};"));
    }
    let tables = int8_tables(k);
    let masks = mask_sources(k);
    let (s0, s1) = decode_paired(k, word, &tables, masks);
    let (low4, first) = (p(k), p(k));
    let (dst, slot) = (rd(k), r(k));
    k.line(format!("setp.lt.u32 {low4}, {lane}, 4;"));
    k.line(format!("mad.lo.u32 {slot}, {w}, 4, {t};"));
    k.line(format!("mul.wide.u32 {dst}, {slot}, 8;"));
    k.line(format!("add.u64 {dst}, {dst}, {xb};"));
    k.line(format!("@{low4} st.global.v2.u32 [{dst}], {{{s0}, {s1}}};"));
    let scale_byte = r(k);
    k.line(format!("and.b32 {scale_byte}, {eb}, 255;"));
    let factor = scale_factor(k, scale_byte);
    k.line(format!("setp.eq.u32 {first}, {lane}, 0;"));
    k.line(format!("mul.wide.u32 {dst}, {w}, 4;"));
    k.line(format!("add.u64 {dst}, {dst}, {xsf};"));
    k.line(format!("@{first} st.global.f32 [{dst}], {factor};"));
    Ok(())
}

/// Builds `mxfp4_decode_activations` for `target`: one thread a (token, block, lane `t`) decodes its word of
/// the quantised activations into the sixteen bytes of BF16 fragment registers `xb` holds.
///
/// # Errors
/// A builder error.
pub fn mxfp4_decode_activations(target: Target) -> Result<PtxKernel, EmitError> {
    decode_activations(target, false)
}

/// Builds `mxfp4_decode_activations_paired` for `target`: [`mxfp4_decode_activations`] with each lane's eight
/// bytes in the nibble order of its code word (see [`mxfp4_w4a4_gemm_s8_tiled`]), the operands that product reads.
///
/// # Errors
/// A builder error.
pub fn mxfp4_decode_activations_paired(target: Target) -> Result<PtxKernel, EmitError> {
    decode_activations(target, true)
}

fn decode_activations(target: Target, paired: bool) -> Result<PtxKernel, EmitError> {
    let name = if paired {
        "mxfp4_decode_activations_paired"
    } else {
        "mxfp4_decode_activations"
    };
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([128, 1, 1])?;
    for name in ["x_data", "x_scale", "xb", "xsf"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (x_data, x_scale) = (k.ld_param("x_data")?, k.ld_param("x_scale")?);
    let (xb, xsf) = (k.ld_param("xb")?, k.ld_param("xsf")?);
    let (kk, m) = (k.ld_param("k")?, k.ld_param("m")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let (gid, total, t, lin) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let past = k.reg(RegClass::Pred);
    let (cta, tid) = (r(&mut k), r(&mut k));
    k.line(format!("mov.u32 {cta}, %ctaid.x;"));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mad.lo.u32 {gid}, {cta}, 128, {tid};"));
    k.line(format!("mul.lo.u32 {total}, {m}, {kk};"));
    k.line(format!("shr.u32 {total}, {total}, 3;"));
    k.line(format!("setp.ge.u32 {past}, {gid}, {total};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("and.b32 {t}, {gid}, 3;"));
    k.line(format!("shr.u32 {lin}, {gid}, 2;"));
    let (src, dst, off) = (rd(&mut k), rd(&mut k), rd(&mut k));
    let word = r(&mut k);
    k.line(format!("mul.wide.u32 {src}, {lin}, 16;"));
    k.line(format!("add.u64 {src}, {src}, {x_data};"));
    k.line(format!("mul.wide.u32 {off}, {t}, 4;"));
    k.line(format!("add.u64 {src}, {src}, {off};"));
    k.line(format!("ld.global.u32 {word}, [{src}];"));
    let tables = int8_tables(&mut k);
    let (s0, s1) = if paired {
        let masks = mask_sources(&mut k);
        decode_paired(&mut k, word, &tables, masks)
    } else {
        (
            decode(&mut k, word, 0, &tables)?,
            decode(&mut k, word, 4, &tables)?,
        )
    };
    k.line(format!("mul.wide.u32 {dst}, {gid}, 8;"));
    k.line(format!("add.u64 {dst}, {dst}, {xb};"));
    k.line(format!("st.global.v2.u32 [{dst}], {{{s0}, {s1}}};"));
    // lane 0 of a (token, block) also turns the block's E8M0 scale into its f32 factor
    let (lane_other, byte) = (k.reg(RegClass::Pred), r(&mut k));
    k.line(format!("setp.ne.u32 {lane_other}, {t}, 0;"));
    k.line(format!("@{lane_other} ret;"));
    k.line(format!("cvt.u64.u32 {off}, {lin};"));
    k.line(format!("add.u64 {src}, {x_scale}, {off};"));
    k.line(format!("ld.global.u8 {byte}, [{src}];"));
    let factor = scale_factor(&mut k, byte);
    k.line(format!("mul.wide.u32 {dst}, {lin}, 4;"));
    k.line(format!("add.u64 {dst}, {dst}, {xsf};"));
    k.line(format!("st.global.f32 [{dst}], {factor};"));
    k.line("ret;");
    k.finish()
}

/// Builds `mxfp4_w4a4_gemm_s8_g{groups}` for `target`: a warp's tile is 16 rows by `8 * groups` tokens
/// (`groups` from [`token_groups`] for the batch the launch serves). The engine runs the `_paired` form of it
/// ([`mxfp4_w4a4_gemm_s8_paired`], the same bits); this one is the tests' reference in the other operand order.
///
/// # Panics
/// For `groups` outside `1..=4`.
///
/// # Errors
/// A builder error (the integer `mma` exists on every target of this backend).
pub fn mxfp4_w4a4_gemm_s8(target: Target, groups: usize) -> Result<PtxKernel, EmitError> {
    mxfp4_w4a4_gemm_s8_pieces(target, groups, CANONICAL_PIECES as usize)
}

/// Builds the product of `groups` token groups cut into `pieces` warps (1, 2, 4 or 8) over its `K`, joined by
/// the balanced tree of `pieces`: `mxfp4_w4a4_gemm_s8_g{groups}` for eight, else `.._g{groups}_p{pieces}`.
///
/// # Panics
/// For `groups` outside `1..=4` or `pieces` not 1, 2, 4 or 8.
///
/// # Errors
/// A builder error.
pub fn mxfp4_w4a4_gemm_s8_pieces(
    target: Target,
    groups: usize,
    pieces: usize,
) -> Result<PtxKernel, EmitError> {
    gemm_s8(target, groups, pieces, false, 1)
}

/// Builds `mxfp4_w4a4_gemm_s8_g{groups}_paired` (of `pieces` warps, `.._g{groups}_p{pieces}_paired` for fewer
/// than eight): [`mxfp4_w4a4_gemm_s8_pieces`] over activations decoded by [`mxfp4_decode_activations_paired`], its
/// weights decoded in the same nibble order; the same bits. A prompt pass runs it for products too narrow to fill
/// the card with [`mxfp4_w4a4_gemm_s8_tiled`]'s blocks.
///
/// # Panics
/// For `groups` outside `1..=4` or `pieces` not 1, 2, 4 or 8.
///
/// # Errors
/// A builder error.
pub fn mxfp4_w4a4_gemm_s8_paired(
    target: Target,
    groups: usize,
    pieces: usize,
) -> Result<PtxKernel, EmitError> {
    gemm_s8(target, groups, pieces, true, 1)
}

/// Builds `mxfp4_w4a4_gemm_s8_g1_x{parts}_paired` for `target`: `parts` (2 to 4) products of one activation input, each its
/// own weights, output and `N` (parameters `w_data{i}`, `w_scale{i}`, `out{i}` for each, then `xb`, `xsf`, `k`, `m`, `n{i}`
/// for each), launched as one grid of the products' row tiles one after the other ([`grouped_launch_config`]). A block
/// is a block of [`mxfp4_w4a4_gemm_s8_paired`] of eight pieces and one token group on its own product's tile, so every
/// output has the bits of that product launched alone; the small products of a layer ride in the big one's launch.
///
/// # Panics
/// For `parts` outside `2..=4`.
///
/// # Errors
/// A builder error.
pub fn mxfp4_w4a4_gemm_s8_grouped(target: Target, parts: usize) -> Result<PtxKernel, EmitError> {
    assert!((2..=4).contains(&parts), "two to four products");
    gemm_s8(target, 1, CANONICAL_PIECES as usize, true, parts)
}

/// The launch of [`mxfp4_w4a4_gemm_s8_grouped`] for products of `K` contraction and the row counts `ns`, over `M` (at
/// most one token group of eight) tokens: the sum of the row tiles in the grid's first extent.
///
/// # Errors
/// [`Bf16MxShapeRefusal`] naming the violated part of the kernel's contract.
pub fn grouped_launch_config(
    k: u32,
    ns: &[u32],
    m: u32,
) -> Result<LaunchConfig, Bf16MxShapeRefusal> {
    check_k_and_m(k, m, CANONICAL_PIECES)?;
    if m > 8 {
        return Err(Bf16MxShapeRefusal::TooManyTokenTiles);
    }
    let mut tiles = 0u32;
    for &n in ns {
        if n == 0 || !n.is_multiple_of(16) {
            return Err(Bf16MxShapeRefusal::NNotAMultipleOf16(n));
        }
        tiles = tiles
            .checked_add(n / 16)
            .ok_or(Bf16MxShapeRefusal::IndexOverflow)?;
    }
    Ok(LaunchConfig {
        grid: [tiles, 1, 1],
        block: [32 * CANONICAL_PIECES, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// `parts` products sharing the input (1: the ordinary product).
fn gemm_s8(
    target: Target,
    groups: usize,
    pieces: usize,
    paired: bool,
    parts: usize,
) -> Result<PtxKernel, EmitError> {
    assert!((1..=4).contains(&groups), "one to four token groups");
    assert!(matches!(pieces, 1 | 2 | 4 | 8), "1, 2, 4 or 8 pieces");
    // A wider tile holds more fragments a block, so it takes fewer blocks a turn to stay within the registers.
    let turn: usize = if groups == 4 { 2 } else { 4 };
    let name = match (pieces == CANONICAL_PIECES as usize, paired) {
        _ if parts > 1 => format!("mxfp4_w4a4_gemm_s8_g{groups}_x{parts}_paired"),
        (true, false) => format!("mxfp4_w4a4_gemm_s8_g{groups}"),
        (true, true) => format!("mxfp4_w4a4_gemm_s8_g{groups}_paired"),
        (false, false) => format!("mxfp4_w4a4_gemm_s8_g{groups}_p{pieces}"),
        (false, true) => format!("mxfp4_w4a4_gemm_s8_g{groups}_p{pieces}_paired"),
    };
    let mut k = KernelBuilder::new(target, &name)?;
    let threads = 32 * pieces as u32;
    k.exact_block([threads, 1, 1])?;
    k.shared(512 * pieces as u32 * groups as u32, 0);
    if parts == 1 {
        for name in ["w_data", "w_scale", "xb", "xsf", "out"] {
            k.param(name, ArgKind::Ptr)?;
        }
        for name in ["k", "n", "m"] {
            k.param(name, ArgKind::U32)?;
        }
    } else {
        for i in 0..parts {
            for name in ["w_data", "w_scale", "out"] {
                k.param(&format!("{name}{i}"), ArgKind::Ptr)?;
            }
        }
        for name in ["xb", "xsf"] {
            k.param(name, ArgKind::Ptr)?;
        }
        for name in ["k", "m"] {
            k.param(name, ArgKind::U32)?;
        }
        for i in 0..parts {
            k.param(&format!("n{i}"), ArgKind::U32)?;
        }
    }
    let (w_data, w_scale, xb, xsf, out, kk, n, m);
    if parts == 1 {
        (w_data, w_scale) = (k.ld_param("w_data")?, k.ld_param("w_scale")?);
        (xb, xsf, out) = (k.ld_param("xb")?, k.ld_param("xsf")?, k.ld_param("out")?);
        (kk, n, m) = (k.ld_param("k")?, k.ld_param("n")?, k.ld_param("m")?);
    } else {
        (xb, xsf) = (k.ld_param("xb")?, k.ld_param("xsf")?);
        (kk, m) = (k.ld_param("k")?, k.ld_param("m")?);
        (w_data, w_scale, out) = (
            k.reg(RegClass::B64),
            k.reg(RegClass::B64),
            k.reg(RegClass::B64),
        );
        n = k.reg(RegClass::B32);
    }
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let empty = pr(&mut k);
    k.line(format!("setp.eq.u32 {empty}, {m}, 0;"));
    k.line(format!("@{empty} ret;"));
    let (tid, g, t, bx, by, tmp) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (row0, row1, half_k, blocks, one_less, base) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (piece, piece_blocks, tile_blocks, piece_off) =
        (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("shr.u32 {piece}, {tid}, 5;"));
    k.line(format!("and.b32 {tid}, {tid}, 31;"));
    k.line(format!("shr.u32 {g}, {tid}, 2;"));
    k.line(format!("and.b32 {t}, {tid}, 3;"));
    k.line(format!("mov.u32 {bx}, %ctaid.x;"));
    k.line(format!("mov.u32 {by}, %ctaid.y;"));
    if parts > 1 {
        // the product this block's row tile belongs to: the first whose tiles end past it; `bx` then counts from the
        // product's own first tile
        let (first, tiles, taken) = (r(&mut k), r(&mut k), pr(&mut k));
        for (reg, name) in [(w_data, "w_data"), (w_scale, "w_scale"), (out, "out")] {
            let source = k.ld_param(&format!("{name}0"))?;
            k.line(format!("mov.b64 {reg}, {source};"));
        }
        let n0 = k.ld_param("n0")?;
        k.line(format!("mov.b32 {n}, {n0};"));
        k.line(format!("mov.u32 {first}, 0;"));
        let end = r(&mut k);
        k.line(format!("shr.u32 {end}, {n0}, 4;"));
        for i in 1..parts {
            k.line(format!("setp.ge.u32 {taken}, {bx}, {end};"));
            for (reg, name) in [(w_data, "w_data"), (w_scale, "w_scale"), (out, "out")] {
                let source = k.ld_param(&format!("{name}{i}"))?;
                k.line(format!("@{taken} mov.b64 {reg}, {source};"));
            }
            let ni = k.ld_param(&format!("n{i}"))?;
            k.line(format!("@{taken} mov.b32 {n}, {ni};"));
            k.line(format!("@{taken} mov.u32 {first}, {end};"));
            k.line(format!("shr.u32 {tiles}, {ni}, 4;"));
            k.line(format!("add.u32 {end}, {end}, {tiles};"));
        }
        k.line(format!("sub.u32 {bx}, {bx}, {first};"));
    }
    // a block a 16-row tile, a warp a piece of the contraction; a tile past the last row has nothing to do
    k.line(format!("mul.lo.u32 {tmp}, {bx}, 16;"));
    k.line(format!("setp.ge.u32 {empty}, {tmp}, {n};"));
    k.line(format!("@{empty} ret;"));
    k.line(format!("mad.lo.u32 {row0}, {bx}, 16, {g};"));
    k.line(format!("add.u32 {row1}, {row0}, 8;"));
    k.line(format!("shr.u32 {half_k}, {kk}, 1;"));
    k.line(format!("shr.u32 {blocks}, {kk}, 5;"));
    k.line(format!(
        "shr.u32 {piece_blocks}, {blocks}, {};",
        pieces.trailing_zeros()
    ));
    k.line(format!("setp.eq.u32 {empty}, {piece_blocks}, 0;"));
    k.line(format!("@{empty} ret;"));
    k.line(format!("mul.lo.u32 {piece_off}, {piece}, {piece_blocks};"));
    k.line(format!(
        "mad.lo.u32 {tile_blocks}, {bx}, {blocks}, {piece_off};"
    ));
    k.line(format!("sub.u32 {one_less}, {m}, 1;"));
    k.line(format!("mul.lo.u32 {base}, {by}, {};", 8 * groups));
    k.line(format!("add.u32 {tmp}, {t}, {t};"));

    // Weight pointers in the tile-major layout (see the module comment): this warp's tile starts at
    // `tile * blocks * 256` bytes of data and `tile * blocks * 16` bytes of scales.
    let (wp, sp0, sp1) = (rd(&mut k), rd(&mut k), rd(&mut k));
    let (lane8, gx) = (rd(&mut k), rd(&mut k));
    k.line(format!("mul.wide.u32 {lane8}, {tid}, 8;"));
    k.line(format!("mul.wide.u32 {wp}, {tile_blocks}, 256;"));
    k.line(format!("add.u64 {wp}, {wp}, {w_data};"));
    k.line(format!("add.u64 {wp}, {wp}, {lane8};"));
    k.line(format!("mul.wide.u32 {sp0}, {tile_blocks}, 16;"));
    k.line(format!("add.u64 {sp0}, {sp0}, {w_scale};"));
    k.line(format!("cvt.u64.u32 {gx}, {g};"));
    k.line(format!("add.u64 {sp0}, {sp0}, {gx};"));
    k.line(format!("add.u64 {sp1}, {sp0}, 8;"));
    // Per token group: B fragments of the column g's token, scales of the C columns' tokens 2t and 2t+1.
    let mut xp = Vec::new();
    let mut sx = Vec::new();
    let mut tok0 = Vec::new();
    let mut tok1 = Vec::new();
    let t8 = rd(&mut k);
    k.line(format!("mul.wide.u32 {t8}, {t}, 8;"));
    for q in 0..groups {
        let (tok, tokc, c0, c1, c0c, c1c) = (
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
            r(&mut k),
        );
        k.line(format!("add.u32 {tok}, {base}, {};", 8 * q));
        k.line(format!("add.u32 {tok}, {tok}, {g};"));
        k.line(format!("min.u32 {tokc}, {tok}, {one_less};"));
        k.line(format!("add.u32 {c0}, {base}, {};", 8 * q));
        k.line(format!("add.u32 {c0}, {c0}, {tmp};"));
        k.line(format!("add.u32 {c1}, {c0}, 1;"));
        k.line(format!("min.u32 {c0c}, {c0}, {one_less};"));
        k.line(format!("min.u32 {c1c}, {c1}, {one_less};"));
        let (xq, s0, s1) = (rd(&mut k), rd(&mut k), rd(&mut k));
        // xb: ((token * blocks) * 4 + t) * 8 + block * 32
        k.line(format!("mul.lo.u32 {tok}, {tokc}, {blocks};"));
        k.line(format!("mul.wide.u32 {xq}, {tok}, 32;"));
        k.line(format!("add.u64 {xq}, {xq}, {xb};"));
        k.line(format!("add.u64 {xq}, {xq}, {t8};"));
        k.line(format!("mul.lo.u32 {tok}, {c0c}, {blocks};"));
        k.line(format!("mad.wide.u32 {s0}, {tok}, 4, {xsf};"));
        k.line(format!("mul.lo.u32 {tok}, {c1c}, {blocks};"));
        k.line(format!("mad.wide.u32 {s1}, {tok}, 4, {xsf};"));
        // this warp's piece of the contraction
        k.line(format!("mad.wide.u32 {xq}, {piece_off}, 32, {xq};"));
        k.line(format!("mad.wide.u32 {s0}, {piece_off}, 4, {s0};"));
        k.line(format!("mad.wide.u32 {s1}, {piece_off}, 4, {s1};"));
        xp.push(xq);
        sx.push((s0, s1));
        tok0.push(c0);
        tok1.push(c1);
    }

    let mut c = Vec::new();
    for _ in 0..groups {
        let acc = [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)];
        for reg in acc {
            k.line(format!("mov.b32 {reg}, 0f00000000;"));
        }
        c.push(acc);
    }
    let cb = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
    let cf = fr(&mut k);
    let tables = int8_tables(&mut k);
    let masks = paired.then(|| mask_sources(&mut k));
    let again = pr(&mut k);
    let scaled = fr(&mut k);
    // Everything a chunk of `turn` blocks reads is requested before the first is used, so a warp has
    // that many loads in flight instead of one: the weight words and scale bytes, and for each live token
    // group the activation fragments and scale bytes.
    let words: Vec<[Reg; 2]> = (0..turn).map(|_| [r(&mut k), r(&mut k)]).collect();
    let bytes: Vec<[Reg; 2]> = (0..turn).map(|_| [r(&mut k), r(&mut k)]).collect();
    let frags: Vec<Vec<[Reg; 2]>> = (0..turn)
        .map(|_| (0..groups).map(|_| [r(&mut k), r(&mut k)]).collect())
        .collect();
    let xfactors: Vec<Vec<[Reg; 2]>> = (0..turn)
        .map(|_| (0..groups).map(|_| [fr(&mut k), fr(&mut k)]).collect())
        .collect();
    // Loop-invariant: a group whose first token is past the end has nothing to compute.
    let alive: Vec<_> = (0..groups).map(|_| pr(&mut k)).collect();
    for (q, live) in alive.iter().enumerate() {
        k.line(format!("add.u32 {tmp}, {base}, {};", 8 * q));
        k.line(format!("setp.lt.u32 {live}, {tmp}, {m};"));
    }
    k.line(format!(
        "shr.u32 {blocks}, {piece_blocks}, {};",
        turn.trailing_zeros()
    ));
    k.label("LOOP")?;
    for u in 0..turn {
        k.line(format!(
            "ld.global.v2.u32 {{{}, {}}}, [{wp}+{}];",
            words[u][0],
            words[u][1],
            256 * u
        ));
        k.line(format!("ld.global.u8 {}, [{sp0}+{}];", bytes[u][0], 16 * u));
        k.line(format!("ld.global.u8 {}, [{sp1}+{}];", bytes[u][1], 16 * u));
        for q in 0..groups {
            let f = frags[u][q];
            k.line(format!(
                "@{} ld.global.v2.u32 {{{}, {}}}, [{}+{}];",
                alive[q],
                f[0],
                f[1],
                xp[q],
                32 * u
            ));
            k.line(format!(
                "@{} ld.global.f32 {}, [{}+{}];",
                alive[q],
                xfactors[u][q][0],
                sx[q].0,
                4 * u
            ));
            k.line(format!(
                "@{} ld.global.f32 {}, [{}+{}];",
                alive[q],
                xfactors[u][q][1],
                sx[q].1,
                4 * u
            ));
        }
    }
    for u in 0..turn {
        // row g and row g + 8: the s8 registers of the block's low-nibble and high-nibble elements
        let (wa, wb) = if let Some(masks) = masks {
            let (a0, a1) = decode_paired(&mut k, words[u][0], &tables, masks);
            let (b0, b1) = decode_paired(&mut k, words[u][1], &tables, masks);
            ([a0, a1], [b0, b1])
        } else {
            (
                [
                    decode(&mut k, words[u][0], 0, &tables)?,
                    decode(&mut k, words[u][0], 4, &tables)?,
                ],
                [
                    decode(&mut k, words[u][1], 0, &tables)?,
                    decode(&mut k, words[u][1], 4, &tables)?,
                ],
            )
        };
        // the operands are twice the E2M1 values, so a block's integer sum is four times the partial: the
        // quarter is folded into the weight factor (a power of two, exact)
        let (fa0, fa1) = (
            scale_factor(&mut k, bytes[u][0]),
            scale_factor(&mut k, bytes[u][1]),
        );
        k.line(format!("mul.rn.f32 {fa0}, {fa0}, 0f3E800000;"));
        k.line(format!("mul.rn.f32 {fa1}, {fa1}, 0f3E800000;"));
        for q in 0..groups {
            let skip = format!("SKIP{u}_{q}");
            k.line(format!("@!{} bra {skip};", alive[q]));
            let f = frags[u][q];
            for reg in cb {
                k.line(format!("mov.b32 {reg}, 0;"));
            }
            k.mma_s8_m16n8k32(cb, [wa[0], wb[0], wa[1], wb[1]], [f[0], f[1]])?;
            let (fb0, fb1) = (xfactors[u][q][0], xfactors[u][q][1]);
            for (i, fa, fb) in [(0, fa0, fb0), (1, fa0, fb1), (2, fa1, fb0), (3, fa1, fb1)] {
                // both factors are powers of two, so the product and the scaling of the partial are exact
                k.line(format!("mul.rn.f32 {scaled}, {fa}, {fb};"));
                k.line(format!("cvt.rn.f32.s32 {cf}, {};", cb[i]));
                k.line(format!(
                    "fma.rn.f32 {}, {cf}, {scaled}, {};",
                    c[q][i], c[q][i]
                ));
            }
            k.label(&skip)?;
        }
    }
    for q in 0..groups {
        k.line(format!("add.u64 {}, {}, {};", xp[q], xp[q], 32 * turn));
        k.line(format!("add.u64 {}, {}, {};", sx[q].0, sx[q].0, 4 * turn));
        k.line(format!("add.u64 {}, {}, {};", sx[q].1, sx[q].1, 4 * turn));
    }
    k.line(format!("add.u64 {wp}, {wp}, {};", 256 * turn));
    k.line(format!("add.u64 {sp0}, {sp0}, {};", 16 * turn));
    k.line(format!("add.u64 {sp1}, {sp1}, {};", 16 * turn));
    k.line(format!("sub.u32 {blocks}, {blocks}, 1;"));
    k.line(format!("setp.ne.u32 {again}, {blocks}, 0;"));
    k.line(format!("@{again} bra LOOP;"));

    // The pieces' sums meet in the balanced tree, for eight ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)),
    // the rank tree of eight, summed by the warp of piece zero.
    let at = rd(&mut k);
    let lane_slot = r(&mut k);
    k.line(format!("mad.lo.u32 {lane_slot}, {piece}, 32, {tid};"));
    k.line(format!("mul.wide.u32 {at}, {lane_slot}, {};", 16 * groups));
    for (q, acc) in c.iter().enumerate() {
        k.line(format!(
            "st.shared.v4.f32 [{at}+{}], {{{}, {}, {}, {}}};",
            16 * q,
            acc[0],
            acc[1],
            acc[2],
            acc[3]
        ));
    }
    k.line("bar.sync 0;");
    k.line(format!("setp.ne.u32 {empty}, {piece}, 0;"));
    k.line(format!("@{empty} ret;"));
    k.line(format!("mul.wide.u32 {at}, {tid}, {};", 16 * groups));
    for (q, acc) in c.iter().enumerate() {
        let parts: Vec<[Reg; 4]> = (0..pieces)
            .map(|_| [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)])
            .collect();
        for (p, part) in parts.iter().enumerate() {
            k.line(format!(
                "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{at}+{}];",
                part[0],
                part[1],
                part[2],
                part[3],
                p * 32 * 16 * groups + 16 * q
            ));
        }
        for i in 0..4 {
            let leaves: Vec<Reg> = parts.iter().map(|part| part[i]).collect();
            if let [only] = leaves[..] {
                k.line(format!("mov.b32 {}, {only};", acc[i]));
            } else {
                let half = leaves.len() / 2;
                let low = tree_sum(&mut k, &leaves[..half]);
                let high = tree_sum(&mut k, &leaves[half..]);
                k.line(format!("add.rn.f32 {}, {low}, {high};", acc[i]));
            }
        }
    }

    // out[token][row] = c: c0,c1 row g, tokens 2t, 2t+1; c2,c3 row g+8.
    let (idx, ok0, ok1) = (r(&mut k), pr(&mut k), pr(&mut k));
    let addr = rd(&mut k);
    for q in 0..groups {
        k.line(format!("setp.lt.u32 {ok0}, {}, {m};", tok0[q]));
        k.line(format!("setp.lt.u32 {ok1}, {}, {m};", tok1[q]));
        for (value, token, row, ok) in [
            (c[q][0], tok0[q], row0, ok0),
            (c[q][1], tok1[q], row0, ok1),
            (c[q][2], tok0[q], row1, ok0),
            (c[q][3], tok1[q], row1, ok1),
        ] {
            k.line(format!("mad.lo.u32 {idx}, {token}, {n}, {row};"));
            k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
            k.line(format!("@{ok} st.global.f32 [{addr}], {value};"));
        }
    }
    k.line("ret;");
    k.finish()
}

/// The row tiles (warps) of the tiled product a prompt pass runs: 128 rows a block.
pub const TILED_S8_ROW_TILES: u32 = 8;
/// Whether a prompt pass of `m` tokens (past 32) runs a product of `n` rows tiled: when it has at least 64 blocks
/// of [`TILED_S8_ROW_TILES`] warps. A narrower one cannot fill the card with blocks that each walk the whole
/// contraction, and [`mxfp4_w4a4_gemm_s8_paired`] (eight warps a 16-row tile, one a piece) is faster: on an RTX
/// 3090, `K = 5120`, 11 against 37 us for `N = 48`, 35 against 38 us for `N = 1024` and `M = 128`; 38 against
/// 65 us for `N = 1024` and `M = 256`.
#[must_use]
pub const fn prompt_product_is_tiled(n: u32, m: u32) -> bool {
    m.div_ceil(TILED_S8_TOKENS) as u64 * (n / 16).div_ceil(TILED_S8_ROW_TILES) as u64 >= 64
}

/// Tokens of a block of [`mxfp4_w4a4_gemm_s8_tiled`]: four token groups of eight, every warp's tile.
pub const TILED_S8_TOKENS: u32 = 32;
/// Tokens of a block of the wide tiled product (eight token groups), which a prompt pass of at least
/// [`TILED_S8_WIDE_FROM`] tokens runs: each weight fragment a warp decodes serves twice the tokens, the same bits.
pub const TILED_S8_WIDE_TOKENS: u32 = 64;
/// Tokens from which a prompt pass's tiled products are the wide ones. RTX 3090, Qwen 3.8 27B on one card, a chunk
/// (ms, before / after): 128 rows 88.6 / 87.3-90.3 (no gain), 256 rows 168.2-172.5 / 161.2-162.7, 512 rows
/// 330.7-339.1 / 318.7-322.9.
pub const TILED_S8_WIDE_FROM: u32 = 256;
/// The most multiprocessors of a card that runs the wide tiled product: on a card of more, the grid of 64-token blocks
/// is a fraction of a wave too short (RTX 4090, 128 multiprocessors, Qwen 3.8 27B shapes, a 256-row pass, microseconds
/// 32 / 64 tokens: `K = 5120, N = 17408` 207 / 224, `K = 17408, N = 5120` 239 / 292, `K = 5120, N = 6144` 75 / 92,
/// `K = 6144, N = 5120` 89 / 109, `K = 5120, N = 10240` 120 / 137; at 512 rows 392 / 411, 383 / 434, 142 / 138), so it
/// keeps the 32-token blocks, the same bits.
pub const TILED_S8_WIDE_MAX_MULTIPROCESSORS: u32 = 96;
/// Tokens from which a card of more multiprocessors runs the wide tiled product too: a 512-row pass of the 4090 is
/// 1.7 % faster with it (profiled prompt of 32k, whole model), the same bits.
pub const TILED_S8_WIDE_FROM_MANY_MULTIPROCESSORS: u32 = 512;
/// Blocks of 32 one stage of [`mxfp4_w4a4_gemm_s8_tiled`] holds; a piece is a whole number of stages.
const TILED_S8_STAGE_BLOCKS: u32 = 4;

/// Byte offsets within one stage buffer of the tiled product of `row_tiles` warps: the activation fragments, their
/// f32 factors, the weight factors (the quarter folded in), the raw tile-major weights; then the buffer's size.
const fn tiled_stage(row_tiles: u32, tokens: u32) -> [u32; 5] {
    let blocks = TILED_S8_STAGE_BLOCKS;
    let fb = blocks * tokens * 32;
    let fa = fb + blocks * tokens * 4;
    let w = fa + row_tiles * blocks * 16 * 4;
    [0, fb, fa, w, w + row_tiles * blocks * 256]
}

/// The launch of the tiled product of `row_tiles` warps, `pieces` pieces and `tokens` tokens a block
/// ([`TILED_S8_TOKENS`] or [`TILED_S8_WIDE_TOKENS`]) for `K`, `N` and `M`: block `(32 * row_tiles, 1, 1)`, grid
/// `(ceil(M / tokens), ceil(N / (16 * row_tiles)), 1)` (the token tiles of one row block
/// run side by side, so its weights are read from memory once), the shapes of [`launch_config_pieces`].
///
/// # Errors
/// [`Bf16MxShapeRefusal`] naming the violated part of the kernel's contract.
pub fn tiled_launch_config(
    k: u32,
    n: u32,
    m: u32,
    row_tiles: u32,
    pieces: u32,
    tokens: u32,
) -> Result<LaunchConfig, Bf16MxShapeRefusal> {
    check_k_and_m(k, m, pieces)?;
    if n == 0 || !n.is_multiple_of(16) {
        return Err(Bf16MxShapeRefusal::NNotAMultipleOf16(n));
    }
    if u64::from(m) * u64::from(n) > 1 << 32 {
        return Err(Bf16MxShapeRefusal::IndexOverflow);
    }
    let row_blocks = (n / 16).div_ceil(row_tiles);
    if row_blocks > 65_535 {
        return Err(Bf16MxShapeRefusal::TooManyTokenTiles);
    }
    Ok(LaunchConfig {
        grid: [m.div_ceil(tokens), row_blocks, 1],
        block: [32 * row_tiles, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The launch of [`mxfp4_w4a4_gemm_s8_tiled_parts`] of `row_tiles` warps and `parts` parts of `pieces` pieces for
/// `K`, `N` and `M`: [`tiled_launch_config`]'s with `parts` in the grid's third extent; `parts * M * N` outputs must
/// have a 32-bit index.
///
/// # Errors
/// [`Bf16MxShapeRefusal`] naming the violated part of the kernel's contract.
pub fn tiled_parts_launch_config(
    k: u32,
    n: u32,
    m: u32,
    row_tiles: u32,
    pieces: u32,
    parts: u32,
) -> Result<LaunchConfig, Bf16MxShapeRefusal> {
    let mut config = tiled_launch_config(k, n, m, row_tiles, pieces, TILED_S8_TOKENS)?;
    if u64::from(parts) * u64::from(m) * u64::from(n) > 1 << 32 {
        return Err(Bf16MxShapeRefusal::IndexOverflow);
    }
    config.grid[2] = parts;
    Ok(config)
}

/// Builds `mxfp4_w4a4_gemm_s8_tiled_r{row_tiles}` (`.._r{row_tiles}_p{pieces}` for fewer than eight pieces) for
/// `target` (`.._t64` for [`TILED_S8_WIDE_TOKENS`]), the product of a prompt pass and of a wide decode step
/// (`engine::s8_product`): a block is `row_tiles` warps over `16 * row_tiles` rows and `tokens` tokens, each warp one
/// 16-row tile of the `tokens / 8` token groups, and runs the
/// whole contraction (a tensor-parallel rank: its `pieces` of the canonical eight) in block order, a stage of four
/// blocks at a time. The stage's activation fragments and factors are copied once (`cp.async`) into shared memory
/// for all the block's warps, with the raw weights and the weight factors, double-buffered so the next stage
/// arrives while this one is computed.
///
/// **Its bits are those of [`mxfp4_w4a4_gemm_s8`].** Each output's chain is the same: per piece, from zero and in
/// block order, `c = fma(float(block sum), rn(rn(fa / 4) * fb), c)`, and the pieces' sums joined by the same
/// balanced tree (of [`mxfp4_w4a4_gemm_s8_pieces`] for fewer than eight). A warp holds the finished pieces it still
/// has to add (at most three sets beside the running one): `p0 + p1`, then `p2 + p3` and their sum, and so on. The block sum is an exact integer either way; the
/// `mma` adds it to `0x4B400000` (the bits of `1.5 * 2^23`), so the f32 subtraction of `1.5 * 2^23` from those
/// bits is the sum exactly (`|sum| <= 4608`) without a conversion. The activations must be decoded by
/// [`mxfp4_decode_activations_paired`], the weights are decoded in the same nibble order (any order of the 32
/// products of a block gives its exact sum, so long as weights and activations agree).
///
/// **Row invariance** holds as for the other kernel: a token's outputs are a function of its own data, the cut is
/// fixed and nothing is atomic. Launch: [`tiled_launch_config`].
///
/// # Panics
/// For `row_tiles` not 2, 4 or 8, or `pieces` not 1, 2, 4 or 8.
///
/// # Errors
/// A builder error.
pub fn mxfp4_w4a4_gemm_s8_tiled(
    target: Target,
    row_tiles: usize,
    pieces: usize,
    tokens: u32,
) -> Result<PtxKernel, EmitError> {
    tiled(target, row_tiles, pieces, 1, tokens)
}

/// Builds `mxfp4_w4a4_gemm_s8_tiled_r{row_tiles}_k{parts}` (`.._r{row_tiles}_p{pieces}_k{parts}` for a rank of
/// fewer than eight pieces): the tiled product of a contraction of `pieces` canonical pieces cut across `parts`
/// blocks instead of walked by one. Block `z` of the grid's third extent runs the pieces `z * pieces / parts ..` (each
/// from zero in block order, joined by their subtree of the balanced tree exactly as [`mxfp4_w4a4_gemm_s8_tiled`]
/// of `pieces / parts` pieces) and writes that subtree's sums to part `z` of `out` (`M * N` f32 a part);
/// [`tree_parts_f32`] then joins the parts by the rest of the tree, so the sum is the whole product's bits. A decode
/// step's product of few row blocks (`N = 5120` at 32 tokens: 80 blocks of four warps on 82 multiprocessors, each
/// walking the whole contraction) runs `parts` times the blocks, each a `parts`-th of the walk. Launch:
/// [`tiled_parts_launch_config`].
///
/// # Panics
/// For `row_tiles` not 2, 4 or 8, `pieces` not 2, 4 or 8, or `parts` not 2, 4 or 8 or more than `pieces`.
///
/// # Errors
/// A builder error.
pub fn mxfp4_w4a4_gemm_s8_tiled_parts(
    target: Target,
    row_tiles: usize,
    pieces: usize,
    parts: usize,
) -> Result<PtxKernel, EmitError> {
    assert!(
        matches!(parts, 2 | 4 | 8) && matches!(pieces, 2 | 4 | 8) && parts <= pieces,
        "2, 4 or 8 parts of 2, 4 or 8 pieces"
    );
    tiled(target, row_tiles, pieces / parts, parts, TILED_S8_TOKENS)
}

#[allow(clippy::too_many_lines)]
fn tiled(
    target: Target,
    row_tiles: usize,
    pieces: usize,
    parts: usize,
    tokens: u32,
) -> Result<PtxKernel, EmitError> {
    assert!(matches!(row_tiles, 2 | 4 | 8), "2, 4 or 8 row tiles");
    assert!(
        matches!(tokens, TILED_S8_TOKENS | TILED_S8_WIDE_TOKENS),
        "32 or 64 tokens"
    );
    assert!(matches!(pieces, 1 | 2 | 4 | 8), "1, 2, 4 or 8 pieces");
    let rt = row_tiles as u32;
    let threads = 32 * rt;
    let stage_blocks = TILED_S8_STAGE_BLOCKS;
    let [act_off, fb_off, fa_off, w_off, buffer] = tiled_stage(rt, tokens);
    let groups = (tokens / 8) as usize;
    let wide = if tokens == TILED_S8_WIDE_TOKENS {
        "_t64"
    } else {
        ""
    };
    let name = if parts > 1 && pieces * parts == CANONICAL_PIECES as usize {
        format!("mxfp4_w4a4_gemm_s8_tiled_r{row_tiles}_k{parts}{wide}")
    } else if parts > 1 {
        format!(
            "mxfp4_w4a4_gemm_s8_tiled_r{row_tiles}_p{}_k{parts}{wide}",
            pieces * parts
        )
    } else if pieces == CANONICAL_PIECES as usize {
        format!("mxfp4_w4a4_gemm_s8_tiled_r{row_tiles}{wide}")
    } else {
        format!("mxfp4_w4a4_gemm_s8_tiled_r{row_tiles}_p{pieces}{wide}")
    };
    let mut k = KernelBuilder::new(target, &name)?;
    k.exact_block([threads, 1, 1])?;
    k.shared(2 * buffer, 0);
    for name in ["w_data", "w_scale", "xb", "xsf", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (w_data, w_scale) = (k.ld_param("w_data")?, k.ld_param("w_scale")?);
    let (xb, xsf, out) = (k.ld_param("xb")?, k.ld_param("xsf")?, k.ld_param("out")?);
    let (kk, n, m) = (k.ld_param("k")?, k.ld_param("n")?, k.ld_param("m")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let pr = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let empty = pr(&mut k);
    k.line(format!("setp.eq.u32 {empty}, {m}, 0;"));
    k.line(format!("@{empty} ret;"));

    let (tid, warp, lane, g, t) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("shr.u32 {warp}, {tid}, 5;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {g}, {lane}, 2;"));
    k.line(format!("and.b32 {t}, {lane}, 3;"));
    let (blocks, ntiles, one_less, tok_base, tile, tilec) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (chunks, per_piece, sbase, tmp, tmp2) =
        (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let live = pr(&mut k);
    k.line(format!("mov.u32 {tmp}, %ctaid.x;"));
    k.line(format!("mul.lo.u32 {tok_base}, {tmp}, {tokens};"));
    k.line(format!("mov.u32 {tmp}, %ctaid.y;"));
    k.line(format!("mad.lo.u32 {tile}, {tmp}, {rt}, {warp};"));
    k.line(format!("shr.u32 {blocks}, {kk}, 5;"));
    k.line(format!("shr.u32 {ntiles}, {n}, 4;"));
    k.line(format!("sub.u32 {one_less}, {m}, 1;"));
    // a warp past the last row tile loads the last one's weights and stores nothing
    k.line(format!("setp.lt.u32 {live}, {tile}, {ntiles};"));
    k.line(format!("sub.u32 {tmp}, {ntiles}, 1;"));
    k.line(format!("min.u32 {tilec}, {tile}, {tmp};"));
    let parts = parts as u32;
    k.line(format!(
        "shr.u32 {chunks}, {blocks}, {};",
        (stage_blocks * parts).trailing_zeros()
    ));
    k.line(format!(
        "shr.u32 {per_piece}, {blocks}, {};",
        (stage_blocks * pieces as u32 * parts).trailing_zeros()
    ));
    k.line(format!("mov.u32 {sbase}, smem;"));
    // a part's first block of the contraction and its slice of the output
    let first_block = (parts > 1).then(|| {
        let (z, at) = (r(&mut k), r(&mut k));
        let shift = rd(&mut k);
        k.line(format!("mov.u32 {z}, %ctaid.z;"));
        k.line(format!(
            "shr.u32 {at}, {blocks}, {};",
            parts.trailing_zeros()
        ));
        k.line(format!("mul.lo.u32 {at}, {at}, {z};"));
        k.line(format!("mul.lo.u32 {tmp}, {m}, {n};"));
        k.line(format!("mul.wide.u32 {shift}, {tmp}, {z};"));
        k.line(format!("shl.b64 {shift}, {shift}, 2;"));
        k.line(format!("add.u64 {out}, {out}, {shift};"));
        at
    });
    let skip = |k: &mut KernelBuilder, to: Reg| {
        if let Some(at) = first_block {
            k.line(format!("add.u32 {to}, {to}, {at};"));
        }
    };

    // What a thread copies into a stage: its share of the 256 sixteen-byte pieces of activation fragments (32
    // tokens, four blocks of 32 bytes), of the 128 activation factors, the two pieces of its warp's raw weights
    // and two of its weight scale bytes. A token past the last is filled with zeros, reading nothing: its columns
    // are never stored, and a copy of the last token's bytes instead sends every such request to one address,
    // which made a tile of one token cost twice a full one. The factors of token groups `2j` and `2j + 1` lie side
    // by side for each lane, so one 16-byte read gives a lane both groups' factors: token `8q + 2t + w` of block `u`
    // at `128 u + 64 (q / 2) + 16 t + 8 (q % 2) + 4 w`.
    let mut act = Vec::new();
    for h in 0..(tokens * 8).div_ceil(threads) {
        let (s, tok, tokc, p, size) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        let (src, off, dst) = (rd(&mut k), rd(&mut k), r(&mut k));
        let past = pr(&mut k);
        k.line(format!("add.u32 {s}, {tid}, {};", threads * h));
        k.line(format!("shr.u32 {tok}, {s}, 3;"));
        k.line(format!("add.u32 {tokc}, {tok_base}, {tok};"));
        k.line(format!("setp.ge.u32 {past}, {tokc}, {m};"));
        k.line(format!("selp.u32 {size}, 0, 16, {past};"));
        k.line(format!("min.u32 {tokc}, {tokc}, {one_less};"));
        k.line(format!("and.b32 {p}, {s}, 7;"));
        k.line(format!("mul.lo.u32 {tmp}, {tokc}, {blocks};"));
        skip(&mut k, tmp);
        k.line(format!("mul.wide.u32 {src}, {tmp}, 32;"));
        k.line(format!("add.u64 {src}, {src}, {xb};"));
        k.line(format!("mul.wide.u32 {off}, {p}, 16;"));
        k.line(format!("add.u64 {src}, {src}, {off};"));
        // shared: block p / 2, token, half p % 2
        k.line(format!("shr.u32 {tmp}, {p}, 1;"));
        k.line(format!("mad.lo.u32 {tmp}, {tmp}, {tokens}, {tok};"));
        k.line(format!("shl.b32 {tmp}, {tmp}, 5;"));
        k.line(format!("and.b32 {tmp2}, {p}, 1;"));
        k.line(format!("mad.lo.u32 {dst}, {tmp2}, 16, {tmp};"));
        k.line(format!("add.u32 {dst}, {dst}, {act_off};"));
        act.push((src, dst, size));
    }
    let mut factors = Vec::new();
    for h in 0..(tokens * stage_blocks).div_ceil(threads) {
        let (s, tok, tokc, u, size) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        let (src, dst, ok, past) = (rd(&mut k), r(&mut k), pr(&mut k), pr(&mut k));
        k.line(format!("add.u32 {s}, {tid}, {};", threads * h));
        k.line(format!("setp.lt.u32 {ok}, {s}, {};", tokens * stage_blocks));
        k.line(format!("shr.u32 {tok}, {s}, 2;"));
        k.line(format!("min.u32 {tok}, {tok}, {};", tokens - 1));
        k.line(format!("and.b32 {u}, {s}, 3;"));
        k.line(format!("add.u32 {tokc}, {tok_base}, {tok};"));
        k.line(format!("setp.ge.u32 {past}, {tokc}, {m};"));
        k.line(format!("selp.u32 {size}, 0, 4, {past};"));
        k.line(format!("min.u32 {tokc}, {tokc}, {one_less};"));
        k.line(format!("mad.lo.u32 {tmp}, {tokc}, {blocks}, {u};"));
        skip(&mut k, tmp);
        k.line(format!("mad.wide.u32 {src}, {tmp}, 4, {xsf};"));
        k.line(format!(
            "shl.b32 {dst}, {u}, {};",
            (tokens * 4).trailing_zeros()
        ));
        k.line(format!("shr.u32 {tmp}, {tok}, 4;"));
        k.line(format!("mad.lo.u32 {dst}, {tmp}, 64, {dst};"));
        k.line(format!("bfe.u32 {tmp}, {tok}, 1, 2;"));
        k.line(format!("mad.lo.u32 {dst}, {tmp}, 16, {dst};"));
        k.line(format!("bfe.u32 {tmp}, {tok}, 3, 1;"));
        k.line(format!("mad.lo.u32 {dst}, {tmp}, 8, {dst};"));
        k.line(format!("and.b32 {tmp}, {tok}, 1;"));
        k.line(format!("mad.lo.u32 {dst}, {tmp}, 4, {dst};"));
        k.line(format!("add.u32 {dst}, {dst}, {fb_off};"));
        factors.push((src, dst, ok, size));
    }
    let (w_src, sa_src, off) = (rd(&mut k), rd(&mut k), rd(&mut k));
    let (w_dst, fa_dst) = (r(&mut k), r(&mut k));
    k.line(format!("mul.lo.u32 {tmp}, {tilec}, {blocks};"));
    skip(&mut k, tmp);
    k.line(format!("mul.wide.u32 {w_src}, {tmp}, 256;"));
    k.line(format!("add.u64 {w_src}, {w_src}, {w_data};"));
    k.line(format!("mul.wide.u32 {off}, {lane}, 16;"));
    k.line(format!("add.u64 {w_src}, {w_src}, {off};"));
    k.line(format!("mul.wide.u32 {sa_src}, {tmp}, 16;"));
    k.line(format!("add.u64 {sa_src}, {sa_src}, {w_scale};"));
    k.line(format!("mul.wide.u32 {off}, {lane}, 2;"));
    k.line(format!("add.u64 {sa_src}, {sa_src}, {off};"));
    k.line(format!(
        "mad.lo.u32 {w_dst}, {warp}, {}, {w_off};",
        stage_blocks * 256
    ));
    k.line(format!("mad.lo.u32 {w_dst}, {lane}, 16, {w_dst};"));
    // the scale bytes of lane l: block l / 8, rows r = 2 (l % 8) and r + 1, kept at (r % 8) * 2 + r / 8 so that
    // rows g and g + 8 of a block are one 8-byte read
    k.line(format!("and.b32 {tmp}, {lane}, 7;"));
    k.line(format!("shr.u32 {tmp2}, {tmp}, 2;"));
    k.line(format!("shl.b32 {tmp}, {tmp}, 1;"));
    k.line(format!("and.b32 {tmp}, {tmp}, 7;"));
    k.line(format!("mad.lo.u32 {tmp}, {tmp}, 2, {tmp2};"));
    k.line(format!("shr.u32 {tmp2}, {lane}, 3;"));
    k.line(format!(
        "mad.lo.u32 {tmp2}, {warp}, {stage_blocks}, {tmp2};"
    ));
    k.line(format!("mad.lo.u32 {tmp}, {tmp2}, 16, {tmp};"));
    k.line(format!("mad.lo.u32 {fa_dst}, {tmp}, 4, {fa_off};"));
    // and where a lane reads within a stage
    let (w_rd, fa_rd, act_rd, fb_rd) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!(
        "mad.lo.u32 {w_rd}, {warp}, {}, {w_off};",
        stage_blocks * 256
    ));
    k.line(format!("mad.lo.u32 {w_rd}, {lane}, 8, {w_rd};"));
    k.line(format!(
        "mad.lo.u32 {fa_rd}, {warp}, {}, {fa_off};",
        stage_blocks * 64
    ));
    k.line(format!("mad.lo.u32 {fa_rd}, {g}, 8, {fa_rd};"));
    k.line(format!("mad.lo.u32 {act_rd}, {g}, 32, {act_off};"));
    k.line(format!("mad.lo.u32 {act_rd}, {t}, 8, {act_rd};"));
    k.line(format!("mad.lo.u32 {fb_rd}, {t}, 16, {fb_off};"));

    let scale_bytes = r(&mut k);
    let at = r(&mut k);
    // Queues the copies of the stage `ahead` stages past the pointers into the buffer at `buf`, and loads the
    // stage's weight scale bytes.
    let stage = |k: &mut KernelBuilder, guard: Option<Reg>, buf: Reg, ahead: u32| {
        let when = guard.map(|p| format!("@{p} ")).unwrap_or_default();
        for &(src, dst, size) in &act {
            k.line(format!("add.u32 {at}, {buf}, {dst};"));
            k.line(format!(
                "{when}cp.async.cg.shared.global [{at}], [{src}+{}], 16, {size};",
                128 * ahead
            ));
        }
        for &(src, dst, ok, size) in &factors {
            let both = k.reg(RegClass::Pred);
            match guard {
                Some(p) => k.line(format!("and.pred {both}, {p}, {ok};")),
                None => k.line(format!("mov.pred {both}, {ok};")),
            };
            k.line(format!("add.u32 {at}, {buf}, {dst};"));
            k.line(format!(
                "@{both} cp.async.ca.shared.global [{at}], [{src}+{}], 4, {size};",
                16 * ahead
            ));
        }
        k.line(format!("add.u32 {at}, {buf}, {w_dst};"));
        for h in 0..2 {
            k.line(format!(
                "{when}cp.async.cg.shared.global [{at}+{}], [{w_src}+{}], 16;",
                512 * h,
                1024 * ahead + 512 * h
            ));
        }
        k.line("cp.async.commit_group;");
        k.line(format!(
            "{when}ld.global.nc.u16 {scale_bytes}, [{sa_src}+{}];",
            64 * ahead
        ));
    };
    // Writes the weight factors of the loaded scale bytes into the buffer at `buf`.
    let weight_factors = |k: &mut KernelBuilder, guard: Option<Reg>, buf: Reg| {
        let when = guard.map(|p| format!("@{p} ")).unwrap_or_default();
        let (low, high) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
        k.line(format!("and.b32 {low}, {scale_bytes}, 255;"));
        k.line(format!("shr.u32 {high}, {scale_bytes}, 8;"));
        let (f0, f1) = (scale_factor(k, low), scale_factor(k, high));
        k.line(format!("mul.rn.f32 {f0}, {f0}, 0f3E800000;"));
        k.line(format!("mul.rn.f32 {f1}, {f1}, 0f3E800000;"));
        k.line(format!("add.u32 {at}, {buf}, {fa_dst};"));
        k.line(format!("{when}st.shared.f32 [{at}], {f0};"));
        k.line(format!("{when}st.shared.f32 [{at}+8], {f1};"));
    };
    stage(&mut k, None, sbase, 0);
    weight_factors(&mut k, None, sbase);
    k.line("cp.async.wait_all;");
    k.line("bar.sync 0;");

    // The running piece and the finished pieces still to be added, four token groups of four each.
    let set = |k: &mut KernelBuilder| -> Vec<Reg> { (0..4 * groups).map(|_| fr(k)).collect() };
    let (cur, first, second, third) = (set(&mut k), set(&mut k), set(&mut k), set(&mut k));
    for &reg in &cur {
        k.line(format!("mov.b32 {reg}, 0f00000000;"));
    }
    let magic = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
    for reg in magic {
        k.line(format!("mov.b32 {reg}, 0x4b400000;"));
    }
    let tables = int8_tables(&mut k);
    let masks = mask_sources(&mut k);
    let (ch, next, left, piece, cbuf, nbuf) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (more, again) = (pr(&mut k), pr(&mut k));
    k.line(format!("mov.u32 {ch}, 0;"));
    k.line(format!("mov.u32 {left}, {per_piece};"));
    k.line(format!("mov.u32 {piece}, 0;"));
    k.label("STAGE")?;
    k.line(format!("add.u32 {next}, {ch}, 1;"));
    k.line(format!("setp.lt.u32 {more}, {next}, {chunks};"));
    k.line(format!("and.b32 {tmp}, {next}, 1;"));
    k.line(format!("mad.lo.u32 {nbuf}, {tmp}, {buffer}, {sbase};"));
    k.line(format!("and.b32 {tmp}, {ch}, 1;"));
    k.line(format!("mad.lo.u32 {cbuf}, {tmp}, {buffer}, {sbase};"));
    stage(&mut k, Some(more), nbuf, 1);
    let (wa, faa, aa, fba) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("add.u32 {wa}, {cbuf}, {w_rd};"));
    k.line(format!("add.u32 {faa}, {cbuf}, {fa_rd};"));
    k.line(format!("add.u32 {aa}, {cbuf}, {act_rd};"));
    k.line(format!("add.u32 {fba}, {cbuf}, {fb_rd};"));
    for u in 0..stage_blocks {
        let (w0, w1) = (r(&mut k), r(&mut k));
        k.line(format!(
            "ld.shared.v2.u32 {{{w0}, {w1}}}, [{wa}+{}];",
            256 * u
        ));
        // rows g and g + 8, nibbles 0..3 and 4..7 of the lane's word: A as the instruction takes it
        let (g0, g1) = decode_paired(&mut k, w0, &tables, masks);
        let (h0, h1) = decode_paired(&mut k, w1, &tables, masks);
        let (fa0, fa1) = (fr(&mut k), fr(&mut k));
        k.line(format!(
            "ld.shared.v2.f32 {{{fa0}, {fa1}}}, [{faa}+{}];",
            64 * u
        ));
        let mut pair = None;
        for q in 0..groups {
            let (b0, b1) = (r(&mut k), r(&mut k));
            k.line(format!(
                "ld.shared.v2.u32 {{{b0}, {b1}}}, [{aa}+{}];",
                tokens * 32 * u + 256 * q as u32
            ));
            // an even token group reads its own and the next group's factors
            if q % 2 == 0 {
                let f = [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)];
                k.line(format!(
                    "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{fba}+{}];",
                    f[0],
                    f[1],
                    f[2],
                    f[3],
                    tokens * 4 * u + 32 * q as u32
                ));
                pair = Some(f);
            }
            let f = pair.expect("an even token group reads the pair first");
            let (fb0, fb1) = (f[2 * (q % 2)], f[2 * (q % 2) + 1]);
            let d = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
            k.mma_s8_m16n8k32_to(d, [g0, h0, g1, h1], [b0, b1], magic)?;
            for (i, fa, fb) in [(0, fa0, fb0), (1, fa0, fb1), (2, fa1, fb0), (3, fa1, fb1)] {
                let (scaled, sum) = (fr(&mut k), fr(&mut k));
                // both factors are powers of two, so the product and the scaling of the partial are exact
                k.line(format!("mul.rn.f32 {scaled}, {fa}, {fb};"));
                k.line(format!("mov.b32 {sum}, {};", d[i]));
                k.line(format!("sub.rn.f32 {sum}, {sum}, 0f4B400000;"));
                let acc = cur[4 * q + i];
                k.line(format!("fma.rn.f32 {acc}, {sum}, {scaled}, {acc};"));
            }
        }
    }
    weight_factors(&mut k, Some(more), nbuf);
    k.line("cp.async.wait_all;");
    k.line("bar.sync 0;");
    // the end of a piece: fold it into the tree ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)), or its first
    // `pieces` leaves' subtree
    k.line(format!("sub.u32 {left}, {left}, 1;"));
    k.line(format!("setp.ne.u32 {again}, {left}, 0;"));
    k.line(format!("@{again} bra ADVANCE;"));
    for p in 0..pieces {
        k.line(format!("setp.eq.u32 {again}, {piece}, {p};"));
        k.line(format!("@{again} bra FOLD{p};"));
    }
    let copy = |k: &mut KernelBuilder, to: &[Reg], from: &[Reg]| {
        for (a, b) in to.iter().zip(from) {
            k.line(format!("mov.b32 {a}, {b};"));
        }
    };
    let add = |k: &mut KernelBuilder, to: &[Reg], from: &[Reg]| {
        for (a, b) in to.iter().zip(from) {
            k.line(format!("add.rn.f32 {a}, {a}, {b};"));
        }
    };
    for p in 0..pieces {
        k.label(&format!("FOLD{p}"))?;
        match p {
            0 => copy(&mut k, &first, &cur),
            1 => add(&mut k, &first, &cur),
            2 | 4 => copy(&mut k, &second, &cur),
            3 => {
                add(&mut k, &second, &cur);
                add(&mut k, &first, &second);
            }
            5 => add(&mut k, &second, &cur),
            6 => copy(&mut k, &third, &cur),
            _ => {
                add(&mut k, &third, &cur);
                add(&mut k, &second, &third);
                add(&mut k, &first, &second);
            }
        }
        k.line("bra.uni FOLDED;");
    }
    k.label("FOLDED")?;
    for &reg in &cur {
        k.line(format!("mov.b32 {reg}, 0f00000000;"));
    }
    k.line(format!("mov.u32 {left}, {per_piece};"));
    k.line(format!("add.u32 {piece}, {piece}, 1;"));
    k.label("ADVANCE")?;
    for &(src, _, _) in &act {
        k.line(format!("add.u64 {src}, {src}, 128;"));
    }
    for &(src, _, _, _) in &factors {
        k.line(format!("add.u64 {src}, {src}, 16;"));
    }
    k.line(format!("add.u64 {w_src}, {w_src}, 1024;"));
    k.line(format!("add.u64 {sa_src}, {sa_src}, 64;"));
    k.line(format!("mov.u32 {ch}, {next};"));
    k.line(format!("@{more} bra STAGE;"));

    // out[token][row]: c0, c1 row g, tokens 2t, 2t + 1; c2, c3 row g + 8.
    let (row0, row1, tok0, tok1, idx) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (ok0, ok1) = (pr(&mut k), pr(&mut k));
    let addr = rd(&mut k);
    k.line(format!("mad.lo.u32 {row0}, {tile}, 16, {g};"));
    k.line(format!("add.u32 {row1}, {row0}, 8;"));
    for q in 0..groups {
        k.line(format!("add.u32 {tok0}, {tok_base}, {};", 8 * q));
        k.line(format!("mad.lo.u32 {tok0}, {t}, 2, {tok0};"));
        k.line(format!("add.u32 {tok1}, {tok0}, 1;"));
        k.line(format!("setp.lt.u32 {ok0}, {tok0}, {m};"));
        k.line(format!("setp.lt.u32 {ok1}, {tok1}, {m};"));
        k.line(format!("and.pred {ok0}, {ok0}, {live};"));
        k.line(format!("and.pred {ok1}, {ok1}, {live};"));
        for (i, token, row, ok) in [
            (0, tok0, row0, ok0),
            (1, tok1, row0, ok1),
            (2, tok0, row1, ok0),
            (3, tok1, row1, ok1),
        ] {
            k.line(format!("mad.lo.u32 {idx}, {token}, {n}, {row};"));
            k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
            k.line(format!(
                "@{ok} st.global.f32 [{addr}], {};",
                first[4 * q + i]
            ));
        }
    }
    k.line("ret;");
    k.finish()
}

/// The balanced tree over `leaves` (a power of two of them), summed into the first leaf's register in place,
/// lower half first.
fn tree_sum(k: &mut KernelBuilder, leaves: &[Reg]) -> Reg {
    if let [only] = leaves {
        return *only;
    }
    let half = leaves.len() / 2;
    let low = tree_sum(k, &leaves[..half]);
    let high = tree_sum(k, &leaves[half..]);
    k.line(format!("add.rn.f32 {low}, {low}, {high};"));
    low
}

/// Builds `tree_parts_f32_k{parts}`: `out[i]` is the balanced tree (lower half first) over `parts[z * len + i]`,
/// `z = 0 .. parts`: the rest of the canonical tree over the parts of [`mxfp4_w4a4_gemm_s8_tiled_parts`]. `out`
/// may not be `parts`. Launch: [`tree_parts_launch_config`].
///
/// # Panics
/// For `parts` not 2, 4 or 8.
///
/// # Errors
/// A builder error.
pub fn tree_parts_f32(target: Target, parts: usize) -> Result<PtxKernel, EmitError> {
    assert!(matches!(parts, 2 | 4 | 8), "2, 4 or 8 parts");
    let mut k = KernelBuilder::new(target, &format!("tree_parts_f32_k{parts}"))?;
    k.exact_block([256, 1, 1])?;
    for name in ["parts", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("len", ArgKind::U32)?;
    let (src, out, len) = (k.ld_param("parts")?, k.ld_param("out")?, k.ld_param("len")?);
    let (tid, idx) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    let (past, addr, step) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, 256, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {len};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mul.wide.u32 {step}, {len}, 4;"));
    k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {src};"));
    let leaves: Vec<Reg> = (0..parts).map(|_| k.reg(RegClass::F32)).collect();
    for (z, leaf) in leaves.iter().enumerate() {
        if z > 0 {
            k.line(format!("add.u64 {addr}, {addr}, {step};"));
        }
        k.line(format!("ld.global.f32 {leaf}, [{addr}];"));
    }
    let sum = tree_sum(&mut k, &leaves);
    k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
    k.line(format!("st.global.f32 [{addr}], {sum};"));
    k.line("ret;");
    k.finish()
}

/// The launch of [`tree_parts_f32`] for `len` outputs.
#[must_use]
pub fn tree_parts_launch_config(len: u32) -> Option<LaunchConfig> {
    (len > 0).then_some(LaunchConfig {
        grid: [len.div_ceil(256), 1, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_grouped_product_takes_each_products_pointers_and_rows_and_one_grid() {
        for target in [Target::Sm86, Target::Sm121a] {
            for parts in 2..=4usize {
                let kernel = mxfp4_w4a4_gemm_s8_grouped(target, parts).unwrap();
                assert_eq!(
                    kernel.descriptor.name,
                    format!("mxfp4_w4a4_gemm_s8_g1_x{parts}_paired")
                );
                assert_eq!(kernel.descriptor.args.len(), 3 * parts + 4 + parts);
                assert_eq!(kernel.descriptor.bounds.exact_block, Some([256, 1, 1]));
            }
        }
        let launch = grouped_launch_config(5120, &[4608, 1536, 16, 16], 1).unwrap();
        assert_eq!(launch.grid, [288 + 96 + 1 + 1, 1, 1]);
        assert_eq!(launch.block, [256, 1, 1]);
        assert!(grouped_launch_config(5120, &[64, 24], 1).is_err());
        assert!(grouped_launch_config(5120, &[64, 64], 9).is_err());
        assert!(grouped_launch_config(5000, &[64, 64], 1).is_err());
    }

    #[test]
    fn the_parts_products_and_their_trees_build_and_launch() {
        for target in [Target::Sm86, Target::Sm121a] {
            for (pieces, parts, name) in [
                (8, 4, "mxfp4_w4a4_gemm_s8_tiled_r4_k4"),
                (8, 8, "mxfp4_w4a4_gemm_s8_tiled_r4_k8"),
                (4, 2, "mxfp4_w4a4_gemm_s8_tiled_r4_p4_k2"),
            ] {
                let kernel = mxfp4_w4a4_gemm_s8_tiled_parts(target, 4, pieces, parts).unwrap();
                assert_eq!(kernel.descriptor.name, name);
                assert!(kernel.image.text().contains("%ctaid.z"));
            }
            for parts in [2, 4, 8] {
                let tree = tree_parts_f32(target, parts).unwrap();
                assert_eq!(tree.image.text().matches("add.rn.f32").count(), parts - 1);
            }
            // the whole kernel stays as it was: no third grid extent
            let whole = mxfp4_w4a4_gemm_s8_tiled(target, 4, 8, TILED_S8_TOKENS).unwrap();
            assert!(!whole.image.text().contains("%ctaid.z"));
        }
        let c = tiled_parts_launch_config(17_408, 5120, 32, 4, 8, 4).unwrap();
        assert_eq!((c.grid, c.block), ([1, 80, 4], [128, 1, 1]));
        assert!(tiled_parts_launch_config(1000, 5120, 32, 4, 8, 4).is_err());
        assert_eq!(
            tree_parts_launch_config(32 * 5120).unwrap().grid,
            [640, 1, 1]
        );
    }

    #[test]
    fn the_kernels_build_for_both_targets_with_the_mmas_in_one_loop() {
        for target in [Target::Sm86, Target::Sm121a] {
            for groups in 1..=4 {
                let kernel = mxfp4_w4a4_gemm_s8(target, groups).unwrap();
                let text = kernel.image.text();
                assert_eq!(
                    text.matches("mma.sync.aligned.m16n8k32").count(),
                    (if groups == 4 { 2 } else { 4 }) * groups
                );
                assert_eq!(text.matches("LOOP:").count(), 1);
                assert!(text.contains(".maxntid 256, 1, 1"));
                assert_eq!(kernel.descriptor.bounds.max_local_bytes, 0);
            }
            let decode = mxfp4_decode_activations(target).unwrap();
            assert!(decode.image.text().contains("st.global.v2.u32"));
        }
        let a = mxfp4_w4a4_gemm_s8(Target::Sm86, 4)
            .unwrap()
            .descriptor
            .fingerprint();
        let b = mxfp4_w4a4_gemm_s8(Target::Sm121a, 4)
            .unwrap()
            .descriptor
            .fingerprint();
        assert_ne!(a, b);
    }

    #[test]
    fn every_shape_outside_the_contract_is_refused() {
        assert_eq!(
            launch_config(0, 16, 1),
            Err(Bf16MxShapeRefusal::KNotAMultipleOf1024(0))
        );
        assert_eq!(
            launch_config(96, 16, 1),
            Err(Bf16MxShapeRefusal::KNotAMultipleOf1024(96))
        );
        assert_eq!(
            decode_launch_config(48, 1),
            Err(Bf16MxShapeRefusal::KNotAMultipleOf1024(48))
        );
        assert_eq!(
            launch_config(1024, 8, 1),
            Err(Bf16MxShapeRefusal::NNotAMultipleOf16(8))
        );
        assert_eq!(
            launch_config(1024, 16, 0),
            Err(Bf16MxShapeRefusal::NoTokens)
        );
        assert_eq!(
            launch_config(1024, 1 << 20, 1 << 13),
            Err(Bf16MxShapeRefusal::IndexOverflow)
        );
        assert_eq!(
            launch_config(1024, 16, 32 * 65_536),
            Err(Bf16MxShapeRefusal::TooManyTokenTiles)
        );
        let config = launch_config(5120, 48, 9).unwrap();
        assert_eq!((config.grid, config.block), ([3, 1, 1], [256, 1, 1]));
        assert_eq!(launch_config(5120, 48, 33).unwrap().grid, [3, 2, 1]);
        assert_eq!(launch_config(5120, 48, 12).unwrap().grid, [3, 1, 1]);
        assert_eq!(launch_config(5120, 48, 17).unwrap().grid, [3, 1, 1]);
        assert_eq!(launch_config(5120, 48, 33).unwrap().grid, [3, 2, 1]);
        assert_eq!(
            (
                token_groups(1),
                token_groups(8),
                token_groups(9),
                token_groups(16),
                token_groups(17),
                token_groups(24),
                token_groups(25)
            ),
            (1, 1, 2, 2, 3, 3, 4)
        );
        assert_eq!(launch_config(5120, 48, 24).unwrap().grid, [3, 1, 1]);
        assert_eq!(launch_config(5120, 48, 25).unwrap().grid, [3, 1, 1]);
        assert_eq!(launch_config(5120, 17408, 1).unwrap().grid, [1088, 1, 1]);
        assert_eq!(decode_launch_config(5120, 9).unwrap().grid, [45, 1, 1]);
    }

    #[test]
    fn the_prompt_products_build_and_take_their_shapes() {
        for target in [Target::Sm86, Target::Sm121a] {
            for (rt, tokens) in [2usize, 4, 8]
                .into_iter()
                .flat_map(|rt| [(rt, TILED_S8_TOKENS), (rt, TILED_S8_WIDE_TOKENS)])
            {
                let kernel = mxfp4_w4a4_gemm_s8_tiled(target, rt, 8, tokens).unwrap();
                let text = kernel.image.text();
                let groups = (tokens / 8) as usize;
                // four blocks a stage, a token group's `mma` a block: in the one stage loop, no conversion
                assert_eq!(
                    text.matches("mma.sync.aligned.m16n8k32").count(),
                    4 * groups
                );
                assert_eq!(text.matches("STAGE:").count(), 1);
                assert!(!text.contains("cvt.rn.f32.s32"));
                // the tree: 4 accumulators a group, adds at the ends of pieces 1, 3 (two), 5 and 7 (three)
                assert_eq!(text.matches("add.rn.f32").count(), 4 * groups * 7);
                assert!(text.contains(&format!(".maxntid {}, 1, 1", 32 * rt)));
                assert_eq!(
                    kernel.descriptor.bounds.static_shared_bytes,
                    2 * tiled_stage(rt as u32, tokens)[4]
                );
                assert_eq!(kernel.descriptor.bounds.max_local_bytes, 0);
            }
            let paired = mxfp4_w4a4_gemm_s8_paired(target, 4, 8).unwrap();
            assert_eq!(paired.descriptor.name, "mxfp4_w4a4_gemm_s8_g4_paired");
            assert_ne!(
                paired.image.text(),
                mxfp4_w4a4_gemm_s8(target, 4).unwrap().image.text()
            );
            let decode = mxfp4_decode_activations_paired(target).unwrap();
            assert_eq!(decode.descriptor.name, "mxfp4_decode_activations_paired");
        }
        assert_eq!(
            tiled_launch_config(5120, 17408, 128, 8, 8, TILED_S8_TOKENS).map(|c| (c.grid, c.block)),
            Ok(([4, 136, 1], [256, 1, 1]))
        );
        // 65 row tiles: the last block holds one
        assert_eq!(
            tiled_launch_config(5120, 1040, 33, 8, 8, TILED_S8_TOKENS)
                .unwrap()
                .grid,
            [2, 9, 1]
        );
        assert_eq!(
            tiled_launch_config(5120, 8, 33, 8, 8, TILED_S8_TOKENS),
            Err(Bf16MxShapeRefusal::NNotAMultipleOf16(8))
        );
        assert_eq!(
            tiled_launch_config(1536, 64, 33, 8, 8, TILED_S8_TOKENS),
            Err(Bf16MxShapeRefusal::KNotAMultipleOf1024(1536))
        );
        assert_eq!(
            tiled_launch_config(1024, 16, 0, 8, 8, TILED_S8_TOKENS),
            Err(Bf16MxShapeRefusal::NoTokens)
        );
        assert!(prompt_product_is_tiled(17408, 33) && prompt_product_is_tiled(1024, 256));
        assert!(!prompt_product_is_tiled(48, 256) && !prompt_product_is_tiled(1024, 128));
    }

    #[test]
    fn a_ranks_pieces_build_with_their_own_block_and_granule() {
        for pieces in [1usize, 2, 4] {
            for groups in 1..=4 {
                let kernel = mxfp4_w4a4_gemm_s8_pieces(Target::Sm86, groups, pieces).unwrap();
                let text = kernel.image.text();
                assert!(text.contains(&format!(".maxntid {}, 1, 1", 32 * pieces)));
                assert_eq!(
                    text.matches("add.rn.f32").count(),
                    4 * groups * (pieces - 1)
                );
                assert_eq!(
                    kernel.descriptor.name,
                    format!("mxfp4_w4a4_gemm_s8_g{groups}_p{pieces}")
                );
            }
        }
        assert_eq!(
            mxfp4_w4a4_gemm_s8_pieces(Target::Sm86, 2, 8)
                .unwrap()
                .image
                .text(),
            mxfp4_w4a4_gemm_s8(Target::Sm86, 2).unwrap().image.text()
        );
        // the prompt products of a rank's pieces: the tiled one folds its own subtree, one add a leaf past the first
        for pieces in [1usize, 2, 4] {
            let tiled = mxfp4_w4a4_gemm_s8_tiled(Target::Sm86, 8, pieces, TILED_S8_TOKENS).unwrap();
            assert_eq!(
                tiled.descriptor.name,
                format!("mxfp4_w4a4_gemm_s8_tiled_r8_p{pieces}")
            );
            assert_eq!(
                tiled.image.text().matches("add.rn.f32").count(),
                16 * (pieces - 1)
            );
            let paired = mxfp4_w4a4_gemm_s8_paired(Target::Sm86, 4, pieces).unwrap();
            assert_eq!(
                paired.descriptor.name,
                format!("mxfp4_w4a4_gemm_s8_g4_p{pieces}_paired")
            );
            assert!(
                paired
                    .image
                    .text()
                    .contains(&format!(".maxntid {}, 1, 1", 32 * pieces))
            );
        }
        // a quarter of the feed-forward's 17408 as two pieces: 17 stages a piece
        assert_eq!(
            tiled_launch_config(4352, 5120, 256, 8, 2, TILED_S8_TOKENS).map(|c| (c.grid, c.block)),
            Ok(([8, 40, 1], [256, 1, 1]))
        );
        assert_eq!(
            tiled_launch_config(1600, 5120, 256, 8, 2, TILED_S8_TOKENS),
            Err(Bf16MxShapeRefusal::KNotWholePieces { k: 1600, pieces: 2 })
        );
        // a quarter of the feed-forward's 17408 and of the 6144 inner width, as two pieces each
        assert_eq!(
            launch_config_pieces(4352, 5120, 1, 2).unwrap().block,
            [64, 1, 1]
        );
        assert_eq!(
            launch_config_pieces(1536, 5120, 16, 2).unwrap().grid,
            [320, 1, 1]
        );
        assert_eq!(
            decode_launch_config_pieces(1536, 1, 2).unwrap().grid,
            [2, 1, 1]
        );
        assert_eq!(
            launch_config_pieces(1600, 16, 1, 2),
            Err(Bf16MxShapeRefusal::KNotWholePieces { k: 1600, pieces: 2 })
        );
        assert_eq!(
            launch_config_pieces(1024, 16, 1, 3),
            Err(Bf16MxShapeRefusal::KNotWholePieces { k: 1024, pieces: 3 })
        );
    }
}
